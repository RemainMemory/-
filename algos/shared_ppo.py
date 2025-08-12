from __future__ import annotations
import os, random
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical


# ------------------- utils -------------------
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int], out_dim: int):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # type: ignore
        return self.net(x)


# ------------------- networks -------------------
class SharedActorCritic(nn.Module):
    """
    共享参数（本地 critic）版本：
      actor(obs_local) -> logits
      critic(obs_local) -> V
    """
    def __init__(self, obs_dim: int, act_dim: int, hidden: List[int]):
        super().__init__()
        self.actor = MLP(obs_dim, hidden, act_dim)
        self.critic = MLP(obs_dim, hidden, 1)

    def act(self, obs_local: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs_local)
        dist = Categorical(logits=logits)
        a = dist.sample()
        logp = dist.log_prob(a)
        v = self.critic(obs_local).squeeze(-1)
        return a, logp, v

    def evaluate(self, obs_local: torch.Tensor, act: torch.Tensor):
        logits = self.actor(obs_local)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(act)
        entropy = dist.entropy()
        v = self.critic(obs_local).squeeze(-1)
        return logp, entropy, v


class SharedActorCentralCritic(nn.Module):
    """
    集中式 Critic（CTDE）版本：
      actor(obs_local) -> logits
      critic(obs_global) -> V
    obs_global 的维度为 [B, n_agents * obs_dim]（固定长度），
    训练时为每个存活 agent 复制同一份全局向量（固定拼接顺序）。
    """
    def __init__(self, obs_dim: int, act_dim: int, hidden: List[int], global_dim: int):
        super().__init__()
        # actor: local
        a_layers = []
        last = obs_dim
        for h in hidden:
            a_layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        a_layers += [nn.Linear(last, act_dim)]
        self.actor = nn.Sequential(*a_layers)

        # critic: global
        c_layers = []
        last = global_dim
        for h in hidden:
            c_layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        c_layers += [nn.Linear(last, 1)]
        self.critic = nn.Sequential(*c_layers)

    def act(self, obs_local: torch.Tensor, obs_global: torch.Tensor):
        logits = self.actor(obs_local)
        dist = Categorical(logits=logits)
        a = dist.sample()
        logp = dist.log_prob(a)
        v = self.critic(obs_global).squeeze(-1)
        return a, logp, v

    def evaluate(self, obs_local: torch.Tensor, obs_global: torch.Tensor, act: torch.Tensor):
        logits = self.actor(obs_local)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(act)
        entropy = dist.entropy()
        v = self.critic(obs_global).squeeze(-1)
        return logp, entropy, v


# ------------------- config -------------------
@dataclass
class PPOCfg:
    gamma: float
    gae_lambda: float
    clip_ratio: float
    lr: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    steps_per_epoch: int
    minibatch_size: int
    update_epochs: int
    epochs: int
    hidden: List[int]
    save_dir: str
    save_every: int
    eval_episodes: int
    seed: int
    # 新增字段（可由外部在创建后直接赋值）
    central_critic: bool = False
    n_agents: int = 1


# ------------------- buffer -------------------
class RolloutBuffer:
    """
    存储 (obs_local, obs_global, act, logp, rew, val, done)
    - 当非集中式 critic 时，obs_global 留空（不会参与计算）
    - 末尾会 push 一条 bootstrap 样本，compute_gae 时会砍掉
    """
    def __init__(self, obs_dim: int, device: torch.device, global_dim: Optional[int] = None):
        self.device = device
        self.obs_dim = obs_dim
        self.global_dim = global_dim

        self.obs_local: List[np.ndarray] = []
        self.obs_global: List[np.ndarray] = []  # 可能为空
        self.act: List[np.ndarray] = []
        self.logp: List[np.ndarray] = []
        self.rew: List[float] = []
        self.val: List[np.ndarray] = []
        self.done: List[float] = []

    def add(self, o_local, o_global, a, lp, r, v, d):
        self.obs_local.append(o_local)
        if o_global is not None:
            self.obs_global.append(o_global)
        self.act.append(a)
        self.logp.append(lp)
        self.rew.append(r)
        self.val.append(v)
        self.done.append(d)

    def compute_gae(self, gamma: float, lam: float):
        obs_local = torch.tensor(np.array(self.obs_local), dtype=torch.float32)
        act = torch.tensor(np.array(self.act), dtype=torch.long)
        logp = torch.tensor(np.array(self.logp), dtype=torch.float32)
        rew = torch.tensor(np.array(self.rew), dtype=torch.float32)
        val = torch.tensor(np.array(self.val), dtype=torch.float32)
        done = torch.tensor(np.array(self.done), dtype=torch.float32)

        # GAE(lambda)
        adv = torch.zeros_like(rew)
        lastgaelam = 0.0
        for t in reversed(range(len(rew) - 1)):
            nonterminal = 1.0 - done[t + 1]
            delta = rew[t] + gamma * val[t + 1] * nonterminal - val[t]
            lastgaelam = delta + gamma * lam * nonterminal * lastgaelam
            adv[t] = lastgaelam
        ret = adv + val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # 去掉最后一个 bootstrap
        obs_local = obs_local[:-1]
        act = act[:-1]
        logp = logp[:-1]
        val = val[:-1]
        adv = adv[:-1]
        ret = ret[:-1]

        ds: Dict[str, torch.Tensor] = {
            "obs_local": obs_local.to(self.device),
            "act": act.to(self.device),
            "logp": logp.to(self.device),
            "val": val.to(self.device),
            "adv": adv.to(self.device),
            "ret": ret.to(self.device),
        }

        if len(self.obs_global) > 0:
            obs_global = torch.tensor(np.array(self.obs_global), dtype=torch.float32)
            obs_global = obs_global[:-1]
            ds["obs_global"] = obs_global.to(self.device)

        return ds


# ------------------- PPO -------------------
class SharedPPO:
    def __init__(self, cfg: PPOCfg, obs_dim: int, act_dim: int, device: str = "cpu"):
        self.cfg = cfg
        self.device = torch.device(device)

        if getattr(cfg, "central_critic", False):
            global_dim = obs_dim * int(getattr(cfg, "n_agents", 1))
            self.net = SharedActorCentralCritic(obs_dim, act_dim, cfg.hidden, global_dim).to(self.device)
        else:
            self.net = SharedActorCritic(obs_dim, act_dim, cfg.hidden).to(self.device)

        self.opt = optim.Adam(self.net.parameters(), lr=cfg.lr)

    def act(self, obs_local: np.ndarray, obs_global: Optional[np.ndarray] = None):
        with torch.no_grad():
            o_loc = torch.tensor(obs_local, dtype=torch.float32, device=self.device)
            if getattr(self.cfg, "central_critic", False):
                assert obs_global is not None, "central_critic=True 需要提供 obs_global"
                o_glb = torch.tensor(obs_global, dtype=torch.float32, device=self.device)
                a, logp, v = self.net.act(o_loc, o_glb)
            else:
                a, logp, v = self.net.act(o_loc)
        return a.cpu().numpy(), logp.cpu().numpy(), v.cpu().numpy()

    def update(self, batch: Dict[str, torch.Tensor]):
        clip = self.cfg.clip_ratio
        ent_c = self.cfg.ent_coef
        vf_c = self.cfg.vf_coef
        maxgn = self.cfg.max_grad_norm

        N = batch["obs_local"].shape[0]
        idx = np.arange(N)
        for _ in range(self.cfg.update_epochs):
            np.random.shuffle(idx)
            for start in range(0, N, self.cfg.minibatch_size):
                mb = idx[start:start + self.cfg.minibatch_size]
                obs_local = batch["obs_local"][mb]
                act = batch["act"][mb]
                old_logp = batch["logp"][mb]
                adv = batch["adv"][mb]
                ret = batch["ret"][mb]

                if getattr(self.cfg, "central_critic", False):
                    obs_global = batch["obs_global"][mb]
                    logp, entropy, v = self.net.evaluate(obs_local, obs_global, act)
                else:
                    logp, entropy, v = self.net.evaluate(obs_local, act)

                ratio = (logp - old_logp).exp()
                p1 = ratio * adv
                p2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv
                pg_loss = -torch.min(p1, p2).mean()

                v_loss = ((v - ret) ** 2).mean()
                ent = entropy.mean()
                loss = pg_loss + vf_c * v_loss - ent_c * ent

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), maxgn)
                self.opt.step()

        return {
            "pg_loss": float(pg_loss.item()),
            "v_loss": float(v_loss.item()),
            "entropy": float(ent.item()),
        }

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.net.state_dict(), path)

    def load(self, path: str, map_location=None):
        sd = torch.load(path, map_location=map_location or self.device)
        self.net.load_state_dict(sd)
