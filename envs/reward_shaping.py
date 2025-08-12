# Potential-based reward shaping wrapper (self-contained)
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
from envs.simple_spread_wrapped import make_env

# ---------- local helpers (no external deps) ----------
def _try_get_world(env):
    for root_name in ["aec_env", "unwrapped", "_env"]:
        root = getattr(env, root_name, None)
        if root is None:
            continue
        node = getattr(root, "env", root)
        world = getattr(node, "world", None)
        if world is not None:
            return world
    return getattr(env, "world", None)

def _extract_positions(env) -> Tuple[np.ndarray, np.ndarray]:
    world = _try_get_world(env)
    if world is None:
        raise RuntimeError("Cannot access MPE world from env.")
    agent_pos = np.stack([np.array(a.state.p_pos, dtype=np.float32) for a in world.agents], axis=0)
    lm_pos    = np.stack([np.array(l.state.p_pos, dtype=np.float32) for l in world.landmarks], axis=0)
    return agent_pos, lm_pos

def _best_assignment(agents_xy: np.ndarray, goals_xy: np.ndarray):
    """Hungarian if available; fallback to brute force for N<=6."""
    N = agents_xy.shape[0]
    try:
        from scipy.optimize import linear_sum_assignment
        cost = np.linalg.norm(agents_xy[:, None, :] - goals_xy[None, :, :], axis=-1)  # [N,N]
        ri, cj = linear_sum_assignment(cost)
        perm = np.zeros(N, dtype=int)
        for i, r in enumerate(ri):
            perm[r] = cj[i]
        d = cost[np.arange(N), perm]
        return perm, d
    except Exception:
        import itertools
        best_perm, best_sum, best_d = None, float("inf"), None
        for perm in itertools.permutations(range(N)):
            d = np.linalg.norm(agents_xy - goals_xy[list(perm)], axis=-1)
            s = float(d.sum())
            if s < best_sum:
                best_sum, best_perm, best_d = s, np.array(perm, dtype=int), d
        return best_perm, best_d

def _pairwise_collisions(agent_pos: np.ndarray, radius: float) -> int:
    N = agent_pos.shape[0]
    if N <= 1: return 0
    cnt = 0
    for i in range(N):
        for j in range(i+1, N):
            if np.linalg.norm(agent_pos[i] - agent_pos[j]) < radius:
                cnt += 1
    return cnt

# ---------- shaping wrapper ----------
class ShapingWrapper:
    """
    训练时添加潜在函数塑形：F_i = alpha * (d_prev - gamma * d_now)，
    其中 d = ||p_i - g_i|| ，g_i 为本回合固定的最优匹配目标。
    另可选加入碰撞惩罚：每对碰撞扣 beta（平均分摊到每个 agent）。
    """
    def __init__(
        self,
        n_agents: int = 3,
        max_cycles: int = 200,
        local_ratio: float = 0.5,
        continuous_actions: bool = False,
        seed: int | None = 42,
        gamma: float = 0.99,
        alpha: float = 0.8,
        beta: float = 0.5,
        collision_radius: float = 0.05,
    ):
        self.env = make_env(n_agents, max_cycles, local_ratio, continuous_actions, seed)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.collision_radius = float(collision_radius)
        self.goals_assigned = None
        self.prev_dists = None  # [N]

    # --- mirror basic API of parallel_env ---
    @property
    def agents(self): return self.env.agents
    @property
    def possible_agents(self): return self.env.possible_agents
    def observation_space(self, a): return self.env.observation_space(a)
    def action_space(self, a): return self.env.action_space(a)
    @property
    def max_cycles(self): return getattr(self.env, "max_cycles", 200)

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        start_pos, goals = _extract_positions(self.env)
        perm0, _ = _best_assignment(start_pos, goals)
        self.goals_assigned = goals[perm0]  # [N,2]
        self.prev_dists = np.linalg.norm(start_pos - self.goals_assigned, axis=-1)  # [N]
        return obs, info

    def step(self, action_dict: Dict[str, int]):
        obs, rews, terms, truncs, infos = self.env.step(action_dict)

        agent_pos, _ = _extract_positions(self.env)
        d_now = np.linalg.norm(agent_pos - self.goals_assigned, axis=-1)  # [N]

        # potential shaping (Ng et al. form equivalently with Phi = -d)
        F = self.alpha * (self.prev_dists - self.gamma * d_now)

        # collision penalty (pairwise)
        shaped_rews = {}
        col_pairs = _pairwise_collisions(agent_pos, self.collision_radius)
        col_pen = 0.0
        if col_pairs > 0 and self.beta > 0:
            col_pen = (self.beta * col_pairs) / max(len(self.env.agents), 1)

        for i, ag in enumerate(self.env.agents):
            base = rews.get(ag, 0.0)
            shaped_rews[ag] = float(base + F[i] - col_pen)

        self.prev_dists = d_now
        return obs, shaped_rews, terms, truncs, infos

def make_shaped_env(task_env_cfg: dict, gamma: float, alpha: float, beta: float, collision_radius: float):
    return ShapingWrapper(
        n_agents=int(task_env_cfg["n_agents"]),
        max_cycles=int(task_env_cfg["max_cycles"]),
        local_ratio=float(task_env_cfg["local_ratio"]),
        continuous_actions=bool(task_env_cfg["continuous_actions"]),
        seed=task_env_cfg.get("seed", None),
        gamma=gamma, alpha=alpha, beta=beta, collision_radius=collision_radius,
    )
