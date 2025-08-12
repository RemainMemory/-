from __future__ import annotations
import os, argparse, yaml, numpy as np, torch, json
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from typing import Tuple, List, Dict
from envs.simple_spread_wrapped import make_env
from algos.shared_ppo import SharedPPO, PPOCfg

# ---------- 工具函数 ----------

def try_get_world(env):
    """
    兼容 PettingZoo parallel_env 的内部层级，尽量拿到 world。
    """
    for root_name in ["aec_env", "unwrapped", "_env"]:
        root = getattr(env, root_name, None)
        if root is None:
            continue
        node = getattr(root, "env", root)
        world = getattr(node, "world", None)
        if world is not None:
            return world
    return getattr(env, "world", None)

def extract_positions(env) -> Tuple[np.ndarray, np.ndarray]:
    """
    读取 world 中的 agent/landmark 的绝对坐标。
    return:
      agent_pos: [N, 2]
      landmark_pos: [L, 2]
    """
    world = try_get_world(env)
    if world is None:
        raise RuntimeError("Cannot access MPE world from env; please check PettingZoo version.")
    agent_pos = np.stack([np.array(a.state.p_pos, dtype=np.float32) for a in world.agents], axis=0)
    lm_pos    = np.stack([np.array(l.state.p_pos, dtype=np.float32) for l in world.landmarks], axis=0)
    return agent_pos, lm_pos

def pairwise_collisions(agent_pos: np.ndarray, radius: float) -> int:
    """
    统计本步中 agent 两两碰撞对数（距离 < radius）。
    """
    N = agent_pos.shape[0]
    if N <= 1: return 0
    cnt = 0
    for i in range(N):
        for j in range(i+1, N):
            if np.linalg.norm(agent_pos[i] - agent_pos[j]) < radius:
                cnt += 1
    return cnt

def path_lengths(traj: np.ndarray) -> np.ndarray:
    """
    traj: [T, N, 2] -> per-agent 实际路径长度 [N]
    """
    diffs = traj[1:] - traj[:-1]                # [T-1, N, 2]
    step_len = np.linalg.norm(diffs, axis=-1)   # [T-1, N]
    return step_len.sum(axis=0)                 # [N]

def shortest_lengths(starts: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """
    直线最短路径长度（无障碍） per-agent
    """
    return np.linalg.norm(goals - starts, axis=-1)

def load_cfgs(task_cfg: str, ppo_cfg: str):
    with open(task_cfg, "r") as f:
        task = yaml.safe_load(f)
    with open(ppo_cfg, "r") as f:
        ppo = yaml.safe_load(f)
    return task, ppo

def build_agent(ppo: dict, obs_dim: int, act_dim: int, device: str) -> SharedPPO:
    cfg = PPOCfg(
        gamma=float(ppo["algo"]["gamma"]),
        gae_lambda=float(ppo["algo"]["gae_lambda"]),
        clip_ratio=float(ppo["algo"]["clip_ratio"]),
        lr=float(ppo["algo"]["lr"]),
        ent_coef=float(ppo["algo"]["ent_coef"]),
        vf_coef=float(ppo["algo"]["vf_coef"]),
        max_grad_norm=float(ppo["algo"]["max_grad_norm"]),
        steps_per_epoch=int(ppo["rollout"]["steps_per_epoch"]),
        minibatch_size=int(ppo["rollout"]["minibatch_size"]),
        update_epochs=int(ppo["rollout"]["update_epochs"]),
        epochs=int(ppo["rollout"]["epochs"]),
        hidden=list(ppo["net"]["hidden_sizes"]),
        save_dir=str(ppo["log"]["save_dir"]),
        save_every=int(ppo["log"]["save_every"]),
        eval_episodes=int(ppo["log"]["eval_episodes"]),
        seed=int(ppo["rollout"]["seed"]),
    )
    return SharedPPO(cfg, obs_dim, act_dim, device=device)

# --- 最优匹配（优先 SciPy；否则 N<=6 用穷举） ---
def best_assignment(agents_xy: np.ndarray, goals_xy: np.ndarray):
    """
    返回 (perm, dists)：
       perm: 长度N的整型数组，perm[i] = 分配给 agent_i 的目标索引
       dists: 对应的距离数组
    """
    N = agents_xy.shape[0]
    try:
        from scipy.optimize import linear_sum_assignment
        cost = np.linalg.norm(agents_xy[:, None, :] - goals_xy[None, :, :], axis=-1)  # [N,N]
        ri, cj = linear_sum_assignment(cost)
        perm = np.zeros(N, dtype=int)
        for i, r in enumerate(ri):
            perm[r] = cj[i]
        dists = cost[np.arange(N), perm]
        return perm, dists
    except Exception:
        import itertools
        best_perm, best_sum, best_d = None, float("inf"), None
        for perm in itertools.permutations(range(N)):
            d = np.linalg.norm(agents_xy - goals_xy[list(perm)], axis=-1)
            s = float(d.sum())
            if s < best_sum:
                best_sum, best_perm, best_d = s, np.array(perm, dtype=int), d
        return best_perm, best_d

# ---------- 严格评测 ----------

def evaluate_strict(
    ckpt_path: str,
    task_cfg: str,
    ppo_cfg: str,
    episodes: int = 50,
    arrive_epsilon: float = 0.05,
    collision_radius: float = 0.05,
    save_dir: str = "outputs/eval_strict",
    device: str = "cpu",
):
    os.makedirs(save_dir, exist_ok=True)

    # 加载配置 & 环境
    task, ppo = load_cfgs(task_cfg, ppo_cfg)
    e = task["env"]
    env = make_env(
        n_agents=int(e["n_agents"]),
        max_cycles=int(e["max_cycles"]),
        local_ratio=float(e["local_ratio"]),
        continuous_actions=bool(e["continuous_actions"]),
        seed=e.get("seed", None),
    )
    agents = env.possible_agents
    obs_dim = env.observation_space(agents[0]).shape[0]
    act_dim = env.action_space(agents[0]).n

    # 构建并加载策略
    pol = build_agent(ppo, obs_dim, act_dim, device)
    pol.load(ckpt_path, map_location=device)

    # 指标累计
    succs, coll_cnt, ep_steps_sum = 0, 0, 0
    path_eff_list: List[float] = []
    avg_arrival_steps_list: List[float] = []

    for ep in range(episodes):
        obs, _ = env.reset()

        # 初始与目标
        start_pos, goals = extract_positions(env)   # [N,2], [N,2]
        N = start_pos.shape[0]
        reached = np.zeros(N, dtype=bool)
        first_hit_step = np.full(N, -1, dtype=int)

        # ★ 初始最优匹配：固定本回合一一对应（更符合任务“任意占满即可”的语义）
        perm0, _ = best_assignment(start_pos, goals)
        goals_assigned = goals[perm0]  # 与 agent_i 对齐的目标

        # 轨迹缓存
        traj = [start_pos.copy()]

        # 推进
        for t in range(int(e["max_cycles"])):
            # 动作
            o_mat = np.stack([obs[a] for a in env.agents], axis=0)
            a, _, _ = pol.act(o_mat)
            act_dict = {ag: int(a[i]) for i, ag in enumerate(env.agents)}
            obs, rews, terms, truncs, infos = env.step(act_dict)

            # 位姿
            ag_pos, lm_pos = extract_positions(env)
            traj.append(ag_pos.copy())

            # ★ 到达检测：使用“固定分配”的目标
            dists = np.linalg.norm(ag_pos - goals_assigned, axis=-1)
            newly = (dists <= arrive_epsilon) & (~reached)
            first_hit_step[newly] = t + 1
            reached |= (dists <= arrive_epsilon)

            # 碰撞计数
            coll_cnt += pairwise_collisions(ag_pos, collision_radius)

            # 终止
            if all(terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents):
                break
            if reached.all():
                break

        # 轨迹数组化
        traj = np.stack(traj, axis=0)  # [T, N, 2]
        T = traj.shape[0]
        ep_steps_sum += T

        # 成功统计
        success = bool(reached.all())
        succs += int(success)

        # 路径效率
        total_path = path_lengths(traj)                 # [N]
        shortest = shortest_lengths(start_pos, goals_assigned)  # [N]
        shortest = np.maximum(shortest, 1e-6)
        path_eff = float(np.clip(shortest.sum() / max(total_path.sum(), 1e-6), 0.0, 1.0))
        path_eff_list.append(path_eff)

        # 平均到达步数（仅已到达）
        valid_hits = first_hit_step[first_hit_step >= 0]
        avg_arrival = float(valid_hits.mean()) if valid_hits.size > 0 else float(T)
        avg_arrival_steps_list.append(avg_arrival)

        # 保存单回合结果（使用“对齐后的目标”）
        np.savez_compressed(
            os.path.join(save_dir, f"traj_ep{ep+1:03d}.npz"),
            traj=traj, starts=start_pos, goals=goals_assigned,
            reached=reached, first_hit_step=first_hit_step,
            arrive_epsilon=arrive_epsilon, collision_radius=collision_radius,
            perm=perm0
        )

    # 汇总
    SR = succs / max(1, episodes)
    mean_steps = ep_steps_sum / max(1, episodes)
    mean_coll = coll_cnt / max(1, episodes)
    mean_eff = float(np.mean(path_eff_list))
    mean_arrival = float(np.mean(avg_arrival_steps_list))

    summary = {
        "episodes": episodes,
        "success_rate": round(SR, 4),
        "avg_episode_steps": round(mean_steps, 2),
        "avg_collisions_per_ep": round(mean_coll, 2),
        "avg_path_efficiency": round(mean_eff, 4),
        "avg_arrival_steps": round(mean_arrival, 2),
        "arrive_epsilon": arrive_epsilon,
        "collision_radius": collision_radius,
        "note": "Per-episode fixed optimal assignment; goals saved aligned to agent_i."
    }
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("== Strict Evaluation Summary ==")
    for k, v in summary.items():
        print(f"{k}: {v}")

# ---------- CLI ----------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="cfg/task.yaml")
    parser.add_argument("--ppo", default="cfg/ppo.yaml")
    parser.add_argument("--ckpt", default="runs/ppo_shared/ckpt_best.pt")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--arrive_eps", type=float, default=None)   # 若不填则从 task.yaml 读
    parser.add_argument("--col_radius", type=float, default=None)
    parser.add_argument("--save_dir", default="outputs/eval_strict")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # 从 task.yaml 读取阈值，允许命令行覆盖
    with open(args.task, "r") as f:
        task_yaml = yaml.safe_load(f)
    default_eps = task_yaml.get("task", {}).get("arrive_epsilon", 0.05)
    default_col = task_yaml.get("task", {}).get("collision_radius", 0.05)
    arrive_eps = args.arrive_eps if args.arrive_eps is not None else float(default_eps)
    col_radius = args.col_radius if args.col_radius is not None else float(default_col)

    evaluate_strict(
        ckpt_path=args.ckpt,
        task_cfg=args.task,
        ppo_cfg=args.ppo,
        episodes=args.episodes,
        arrive_epsilon=arrive_eps,
        collision_radius=col_radius,
        save_dir=args.save_dir,
        device=args.device,
    )
