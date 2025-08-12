import os, yaml, argparse, numpy as np, torch
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from collections import defaultdict

from envs.reward_shaping import make_shaped_env
from algos.shared_ppo import set_seed, SharedPPO, RolloutBuffer, PPOCfg


# ========== helpers ==========
def flatten_obs_safe(obs_dict, agents, obs_dim):
    """把 {agent: obs} -> [n_alive, obs_dim]；若无 agent 返回 (0, obs_dim)"""
    if len(agents) == 0:
        return np.zeros((0, obs_dim), dtype=np.float32)
    return np.stack([obs_dict[a] for a in agents], axis=0)


def build_global_full(obs_dict, possible_agents, obs_dim):
    """
    固定顺序（possible_agents）把全局观测拼成 [n_agents * obs_dim] 的向量，
    对于不在 obs_dict 的 agent（已终止），用 0 填充。
    """
    blocks = []
    for ag in possible_agents:
        if ag in obs_dict:
            blocks.append(np.asarray(obs_dict[ag], dtype=np.float32))
        else:
            blocks.append(np.zeros((obs_dim,), dtype=np.float32))
    full = np.concatenate(blocks, axis=0)  # [n_agents*obs_dim]
    return full


# ========== inline strict eval (deterministic) ==========
def evaluate_strict_inline_deterministic(env, agent, eps=10, arrive_eps=0.05, obs_dim=None):
    import numpy as np

    def _world(e):
        visited = set()
        cur = e
        for _ in range(8):
            if cur is None or id(cur) in visited:
                break
            visited.add(id(cur))
            w = getattr(cur, "world", None)
            if w is not None:
                return w
            for attr in ("env", "aec_env", "unwrapped", "_env"):
                nxt = getattr(cur, attr, None)
                if nxt is not None and nxt is not cur:
                    cur = nxt
                    break
            else:
                break
        return None

    def _poses(e):
        w = _world(e)
        if w is None:
            raise RuntimeError("cannot access world")
        agents = np.stack([np.array(a.state.p_pos, dtype=np.float32) for a in w.agents], axis=0)
        goals = np.stack([np.array(l.state.p_pos, dtype=np.float32) for l in w.landmarks], axis=0)
        return agents, goals

    def _assign(a, g):
        try:
            from scipy.optimize import linear_sum_assignment
            cost = np.linalg.norm(a[:, None, :] - g[None, :, :], axis=-1)
            ri, cj = linear_sum_assignment(cost)
            perm = np.zeros(a.shape[0], dtype=int)
            for i, r in enumerate(ri):
                perm[r] = cj[i]
            return g[perm]
        except Exception:
            import itertools
            best = None; bests = 1e9
            for p in itertools.permutations(range(g.shape[0])):
                s = float(np.linalg.norm(a - g[list(p)], axis=-1).sum())
                if s < bests:
                    bests = s; best = np.array(p, dtype=int)
            return g[best]

    succ = 0
    for _ in range(eps):
        obs, _ = env.reset()
        starts, goals = _poses(env)
        goals_assigned = _assign(starts, goals)
        reached = np.zeros(starts.shape[0], dtype=bool)

        T = env.max_cycles if hasattr(env, "max_cycles") else 200
        for t in range(T):
            if len(env.agents) == 0:
                break
            # local
            o = np.stack([obs[a] for a in env.agents], axis=0)
            # global (固定长度)
            g_full = build_global_full(obs, env.possible_agents, obs_dim)
            g = np.repeat(g_full[None, :], o.shape[0], axis=0)

            with torch.no_grad():
                logits = agent.net.actor(torch.tensor(o, dtype=torch.float32, device=agent.device))
                a = logits.argmax(dim=-1).cpu().numpy()
            obs, _, terms, truncs, _ = env.step({ag: int(a[i]) for i, ag in enumerate(env.agents)})

            ag_pos, _ = _poses(env)
            d = np.linalg.norm(ag_pos - goals_assigned, axis=-1)
            reached |= (d <= arrive_eps)
            if reached.all():
                break
        succ += int(reached.all())
    return succ / max(1, eps)


# ========== main training ==========
def main(task_cfg="cfg/task.yaml", ppo_cfg="cfg/ppo.yaml", device="cpu"):
    # 读取配置
    with open(task_cfg, "r") as f:
        task_all = yaml.safe_load(f)
    task = task_all["env"]

    with open(ppo_cfg, "r") as f:
        p = yaml.safe_load(f)

    with open("cfg/reward.yaml", "r") as f:
        rwd = yaml.safe_load(f)
    alpha = float(rwd["shaping"]["alpha"])
    beta = float(rwd["shaping"]["beta"])
    col_r = float(rwd["shaping"]["collision_radius"])

    cfg = PPOCfg(
        gamma=float(p["algo"]["gamma"]),
        gae_lambda=float(p["algo"]["gae_lambda"]),
        clip_ratio=float(p["algo"]["clip_ratio"]),
        lr=float(p["algo"]["lr"]),
        ent_coef=float(p["algo"]["ent_coef"]),
        vf_coef=float(p["algo"]["vf_coef"]),
        max_grad_norm=float(p["algo"]["max_grad_norm"]),
        steps_per_epoch=int(p["rollout"]["steps_per_epoch"]),
        minibatch_size=int(p["rollout"]["minibatch_size"]),
        update_epochs=int(p["rollout"]["update_epochs"]),
        epochs=int(p["rollout"]["epochs"]),
        hidden=list(p["net"]["hidden_sizes"]),
        save_dir=str(p["log"]["save_dir"]),
        save_every=int(p["log"]["save_every"]),
        eval_episodes=int(p["log"]["eval_episodes"]),
        seed=int(p["rollout"]["seed"]),
        central_critic=True,                         # ★ 开启集中式 critic
        n_agents=int(task["n_agents"]),              # ★ 用于固定 global 维度
    )
    set_seed(cfg.seed)

    # 训练环境（带奖励塑形）
    env = make_shaped_env(
        task_env_cfg=task,
        gamma=cfg.gamma, alpha=alpha, beta=beta, collision_radius=col_r
    )
    agents = env.possible_agents
    obs_dim = env.observation_space(agents[0]).shape[0]
    act_dim = env.action_space(agents[0]).n

    # 算法
    agent = SharedPPO(cfg, obs_dim, act_dim, device=device)

    os.makedirs(cfg.save_dir, exist_ok=True)
    best_sr, best_path = -1.0, os.path.join(cfg.save_dir, "ckpt_best.pt")

    print(f"Training on device={device}, obs_dim={obs_dim}, act_dim={act_dim}, agents={len(agents)}")
    total_steps = 0

    for epoch in range(1, cfg.epochs + 1):
        buf = RolloutBuffer(obs_dim, torch.device(device), global_dim=obs_dim * cfg.n_agents)
        steps_collected = 0

        while steps_collected < cfg.steps_per_epoch:
            obs, _ = env.reset(seed=cfg.seed + epoch)

            for t in range(task["max_cycles"]):
                if len(env.agents) == 0:
                    break

                # 局部 & 全局观测
                o_mat = flatten_obs_safe(obs, env.agents, obs_dim)          # [n_alive, obs_dim]
                g_full = build_global_full(obs, env.possible_agents, obs_dim)  # [n_agents*obs_dim]
                g_mat = np.repeat(g_full[None, :], o_mat.shape[0], axis=0)  # [n_alive, n_agents*obs_dim]

                # 动作
                a, logp, v = agent.act(o_mat, g_mat)
                act_dict = {ag: int(a[i]) for i, ag in enumerate(env.agents)}
                next_obs, rews, terms, truncs, infos = env.step(act_dict)

                # 存入 buffer
                for i, ag in enumerate(env.agents):
                    buf.add(
                        o_mat[i], g_mat[i],
                        a[i], logp[i],
                        float(rews.get(ag, 0.0)),
                        v[i],
                        float(terms.get(ag, False) or truncs.get(ag, False)),
                    )

                steps_collected += len(env.agents)
                total_steps += len(env.agents)
                obs = next_obs

                if steps_collected >= cfg.steps_per_epoch:
                    break

            # bootstrap：统一追加一次
            if len(env.agents) == 0:
                last_v_scalar = 0.0
            else:
                last_o = flatten_obs_safe(obs, env.agents, obs_dim)
                last_g_full = build_global_full(obs, env.possible_agents, obs_dim)
                last_g = np.repeat(last_g_full[None, :], last_o.shape[0], axis=0)
                _, _, last_v = agent.act(last_o, last_g)
                last_v_scalar = float(np.mean(last_v))

            dummy_local = np.zeros((obs_dim,), dtype=np.float32)
            dummy_global = np.zeros((obs_dim * cfg.n_agents,), dtype=np.float32)
            buf.add(dummy_local, dummy_global, 0, 0.0, 0.0, last_v_scalar, 1.0)

        # 更新
        batch = buf.compute_gae(cfg.gamma, cfg.gae_lambda)
        metrics = agent.update(batch)

        # 在线严格评测（确定性）
        sr = evaluate_strict_inline_deterministic(env, agent, eps=5, arrive_eps=0.05, obs_dim=obs_dim)

        if sr > best_sr:
            best_sr = sr
            agent.save(best_path)
        if (epoch % cfg.save_every) == 0:
            agent.save(os.path.join(cfg.save_dir, f"ckpt_epoch{epoch}.pt"))

        print(f"[Epoch {epoch:02d}] steps={total_steps} SR={sr:.3f} "
              f"pg={metrics['pg_loss']:.3f} v={metrics['v_loss']:.3f} ent={metrics['entropy']:.3f} bestSR={best_sr:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="cfg/task.yaml")
    parser.add_argument("--ppo", default="cfg/ppo.yaml")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    main(args.task, args.ppo, args.device)
