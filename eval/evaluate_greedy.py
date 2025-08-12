from __future__ import annotations
import os, sys, argparse, yaml, numpy as np, json
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from envs.simple_spread_wrapped import make_env

# --- helpers (复制自严格评测简化版) ---
def try_get_world(env):
    for root_name in ["aec_env", "unwrapped", "_env"]:
        root = getattr(env, root_name, None)
        if root is None:
            continue
        node = getattr(root, "env", root)
        world = getattr(node, "world", None)
        if world is not None:
            return world
    return getattr(env, "world", None)

def extract_positions(env):
    world = try_get_world(env)
    if world is None:
        raise RuntimeError("Cannot access MPE world.")
    agent_pos = np.stack([np.array(a.state.p_pos, dtype=np.float32) for a in world.agents], axis=0)
    lm_pos    = np.stack([np.array(l.state.p_pos, dtype=np.float32) for l in world.landmarks], axis=0)
    return agent_pos, lm_pos

def best_assignment(agents_xy, goals_xy):
    N = agents_xy.shape[0]
    try:
        from scipy.optimize import linear_sum_assignment
        cost = np.linalg.norm(agents_xy[:, None, :] - goals_xy[None, :, :], axis=-1)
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

def pairwise_collisions(agent_pos, radius):
    N = agent_pos.shape[0]
    if N <= 1: return 0
    cnt = 0
    for i in range(N):
        for j in range(i+1, N):
            if np.linalg.norm(agent_pos[i] - agent_pos[j]) < radius:
                cnt += 1
    return cnt

def path_lengths(traj):
    diffs = traj[1:] - traj[:-1]
    step_len = np.linalg.norm(diffs, axis=-1)
    return step_len.sum(axis=0)

def shortest_lengths(starts, goals):
    return np.linalg.norm(goals - starts, axis=-1)

# --- 简单贪心策略 ---
def greedy_action(ag_pos, goal_pos):
    probes = {
        0: np.array([0.0, 0.0]),   # noop
        1: np.array([-0.1, 0.0]),  # left
        2: np.array([ 0.1, 0.0]),  # right
        3: np.array([ 0.0, 0.1]),  # up
        4: np.array([ 0.0,-0.1]),  # down
    }
    dx, dy = goal_pos[0]-ag_pos[0], goal_pos[1]-ag_pos[1]
    dist0 = np.hypot(dx, dy)
    best_a, best_delta = 0, 0.0
    for a, dv in probes.items():
        d1 = np.hypot(dx - dv[0], dy - dv[1])
        delta = dist0 - d1
        if delta > best_delta:
            best_delta, best_a = delta, a
    return best_a

def main(task_cfg="cfg/task.yaml", episodes=50, arrive_epsilon=0.05, collision_radius=0.05, save_dir="outputs/eval_greedy"):
    os.makedirs(save_dir, exist_ok=True)
    with open(task_cfg, "r") as f:
        task = yaml.safe_load(f)["env"]

    env = make_env(
        n_agents=int(task["n_agents"]),
        max_cycles=int(task["max_cycles"]),
        local_ratio=float(task["local_ratio"]),
        continuous_actions=False,
        seed=task.get("seed", None),
    )

    succs, coll_cnt, ep_steps_sum = 0, 0, 0
    effs, arrs = [], []

    for ep in range(episodes):
        obs, _ = env.reset()
        starts, goals = extract_positions(env)
        perm0, _ = best_assignment(starts, goals)
        goals_assigned = goals[perm0]

        reached = np.zeros(starts.shape[0], dtype=bool)
        first_hit = np.full(starts.shape[0], -1, dtype=int)
        traj = [starts.copy()]

        for t in range(env.max_cycles if hasattr(env, "max_cycles") else 200):
            ag_pos, _ = extract_positions(env)
            acts = {ag: greedy_action(ag_pos[i], goals_assigned[i]) for i, ag in enumerate(env.agents)}
            obs, rews, terms, truncs, infos = env.step(acts)

            ag_pos, _ = extract_positions(env)
            traj.append(ag_pos.copy())

            d = np.linalg.norm(ag_pos - goals_assigned, axis=-1)
            newly = (d <= arrive_epsilon) & (~reached)
            first_hit[newly] = t + 1
            reached |= (d <= arrive_epsilon)

            coll_cnt += pairwise_collisions(ag_pos, collision_radius)

            if all(terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents):
                break
            if reached.all():
                break

        traj = np.stack(traj, axis=0)
        T = traj.shape[0]
        ep_steps_sum += T
        succs += int(reached.all())

        total_path = path_lengths(traj)
        shortest = shortest_lengths(starts, goals_assigned)
        shortest = np.maximum(shortest, 1e-6)
        effs.append(float(np.clip(shortest.sum()/max(total_path.sum(),1e-6),0.0,1.0)))
        hits = first_hit[first_hit>=0]
        arrs.append(float(hits.mean()) if hits.size>0 else float(T))

    summary = {
        "episodes": episodes,
        "success_rate": round(succs/max(1,episodes),4),
        "avg_episode_steps": round(ep_steps_sum/max(1,episodes),2),
        "avg_collisions_per_ep": round(coll_cnt/max(1,episodes),2),
        "avg_path_efficiency": round(float(np.mean(effs)),4),
        "avg_arrival_steps": round(float(np.mean(arrs)),2),
        "arrive_epsilon": arrive_epsilon,
        "collision_radius": collision_radius,
        "note": "Greedy baseline with per-episode fixed optimal assignment."
    }
    with open(os.path.join(save_dir,"summary.json"),"w") as f:
        json.dump(summary,f,indent=2)
    print("== Greedy Evaluation Summary ==")
    for k,v in summary.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="cfg/task.yaml")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--arrive_eps", type=float, default=None)
    p.add_argument("--col_radius", type=float, default=None)
    p.add_argument("--save_dir", default="outputs/eval_greedy")
    args = p.parse_args()

    with open(args.task,"r") as f:
        task_yaml = yaml.safe_load(f)
    arrive = args.arrive_eps if args.arrive_eps is not None else float(task_yaml.get("task",{}).get("arrive_epsilon",0.05))
    colr   = args.col_radius if args.col_radius is not None else float(task_yaml.get("task",{}).get("collision_radius",0.05))
    main(args.task, episodes=args.episodes, arrive_epsilon=arrive, collision_radius=colr, save_dir=args.save_dir)
