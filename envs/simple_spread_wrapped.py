# 允许 Python 未来版本的一些新特性（如更严格的类型注解语法）
from __future__ import annotations

# 类型提示相关：Dict、List 用于定义返回值和参数类型
from typing import Dict, List

# 数值计算库
import numpy as np

# 导入 PettingZoo 中的多智能体粒子环境 simple_spread_v3
from pettingzoo.mpe import simple_spread_v3


# =========================
# 构建并行环境的便捷函数
# =========================
def make_env(
    n_agents: int = 3,             # 智能体数量（默认 3 个）
    max_cycles: int = 200,         # 每局最大交互步数
    local_ratio: float = 0.5,      # 奖励中“局部奖励”所占比例
    continuous_actions: bool = False, # 是否使用连续动作（默认 False 即离散动作）
    seed: int | None = 42,         # 随机种子（方便复现）
):
    """
    创建并返回 simple_spread 并行环境（parallel_env）。
    
    - 默认 continuous_actions=False，即离散动作模式。
    - 动作含义由 MPE 预置：
        0: 停止（stop）
        1: 左移（left）
        2: 右移（right）
        3: 前进（forward）
        4: 后退（backward）
    - 这里只做最小可运行版本，后续可扩展动作定义、奖励机制等。
    """

    env = simple_spread_v3.parallel_env(
        N=n_agents,                      # 智能体数量
        max_cycles=max_cycles,           # 每局最大步数
        local_ratio=local_ratio,         # 局部奖励比例
        continuous_actions=continuous_actions,  # 是否连续动作
        render_mode=None,                # 渲染模式（评测或可视化时可改为 "rgb_array"）
    )

    # 如果指定了随机种子，则在 reset 时固定随机性
    if seed is not None:
        env.reset(seed=seed)

    return env


# =========================
# 提取环境的关键规格信息
# =========================
def space_specs(env) -> Dict:
    """
    获取并返回环境的关键信息：
    - agents: 智能体名称列表
    - obs_dim: 每个智能体的观测空间维度
    - act_dim: 每个智能体的动作空间维度（离散则返回 n，连续则返回 shape）
    - is_discrete: 每个智能体的动作空间是否为离散
    """

    # 可能的智能体列表（如 ["agent_0", "agent_1", "agent_2"]）
    agents: List[str] = env.possible_agents

    # 每个智能体的观测空间 shape，例如 (18,) 表示 18 维观测向量
    obs_dim = {a: env.observation_space(a).shape for a in agents}

    # 每个智能体的动作空间对象（可能是 Discrete 或 Box）
    act_space = {a: env.action_space(a) for a in agents}

    # 判断是否为离散动作（Discrete 类有 n 属性）
    is_discrete = {a: hasattr(act_space[a], "n") for a in agents}

    # 获取动作空间的维度：
    #   离散 -> act_space.n（可选动作数）
    #   连续 -> act_space.shape（动作向量形状）
    act_dim = {
        a: (act_space[a].n if is_discrete[a] else act_space[a].shape)
        for a in agents
    }

    # 汇总成字典返回
    return {
        "agents": agents,         # 智能体名称列表
        "obs_dim": obs_dim,       # 观测空间维度
        "act_dim": act_dim,       # 动作空间维度
        "is_discrete": is_discrete, # 动作是否离散
    }
