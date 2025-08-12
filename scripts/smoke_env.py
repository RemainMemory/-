import argparse, yaml, numpy as np, time
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# 从自己封装的 simple_spread 环境中导入构建函数和规格查询函数
from envs.simple_spread_wrapped import make_env, space_specs


def main(cfg_path: str):
    # =======================
    # 1. 读取配置文件
    # =======================
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)  # 用 yaml 解析配置文件

    # 从配置中读取环境参数
    e_cfg = cfg["env"]

    # =======================
    # 2. 创建并行环境实例
    # =======================
    env = make_env(
        n_agents=e_cfg["n_agents"],                    # 智能体数量
        max_cycles=e_cfg["max_cycles"],                # 每局最大步数
        local_ratio=e_cfg["local_ratio"],              # 局部奖励比例
        continuous_actions=e_cfg["continuous_actions"],# 是否连续动作
        seed=e_cfg.get("seed", None),                  # 随机种子
    )

    # =======================
    # 3. 打印环境关键信息
    # =======================
    specs = space_specs(env)  # 获取环境规格
    print("== Environment Specs ==")
    print("agents:", specs["agents"])          # 智能体名称列表
    print("obs_dim:", specs["obs_dim"])        # 观测空间维度
    print("act_dim:", specs["act_dim"])        # 动作空间维度
    print("is_discrete:", specs["is_discrete"])# 动作空间是否离散

    # =======================
    # 4. 随机策略 smoke test
    #    目的：确认 reset / step / 终止机制可正常运行
    # =======================
    EPISODES = 5         # 运行的回合数
    total_steps = 0      # 全部回合的总步数
    t0 = time.time()     # 计时开始

    for ep in range(EPISODES):
        # 重置环境（可设置随机种子）
        obs, _ = env.reset(seed=e_cfg.get("seed", None))

        # 标记每个智能体是否结束（此处其实没用到）
        done_any = {a: False for a in env.agents}

        ep_steps = 0     # 当前回合步数
        ep_rews = {a: 0.0 for a in env.agents}  # 当前回合每个智能体的累计奖励

        # 在环境中不断执行动作，直到所有智能体都结束或达到最大步数
        while env.agents:
            acts = {}
            for a in env.agents:
                space = env.action_space(a)
                if hasattr(space, "n"):
                    # 离散动作空间 -> 随机采样一个整数动作
                    acts[a] = space.sample()
                else:
                    # 连续动作空间（当前项目默认不启用）-> 随机采样动作向量
                    acts[a] = space.sample()

            # 执行动作并获得下一步结果
            obs, rews, terms, truncs, infos = env.step(acts)

            # 累加每个智能体的奖励
            for a, r in rews.items():
                ep_rews[a] += float(r)

            ep_steps += 1       # 本回合步数 +1
            total_steps += 1    # 全局步数 +1

            # 如果所有智能体都终止（terms）或被截断（truncs），则结束回合
            if all(terms.get(a, False) or truncs.get(a, False) for a in done_any.keys()):
                break

        # 打印当前回合统计信息
        print(f"[Episode {ep+1}] steps={ep_steps} sum_return={round(sum(ep_rews.values()),3)}")

    # =======================
    # 5. 输出整体运行速度
    # =======================
    dt = time.time() - t0
    print(f"Ran {EPISODES} episodes, {total_steps} env-steps in {dt:.2f}s "
          f"({total_steps/max(dt,1e-6):.1f} steps/s).")


if __name__ == "__main__":
    # 命令行参数解析
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="cfg/task.yaml")  # 配置文件路径
    args = parser.parse_args()

    # 主流程
    main(args.cfg)
