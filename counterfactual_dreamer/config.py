"""
配置参数
"""

# 环境参数
ENV_CONFIG = {
    'obs_dim': 3,  # 观测维度
    'action_dim': 1,  # 动作维度
    'max_steps': 200  # 最大步数
}

# 模型参数
MODEL_CONFIG = {
    'state_dim': 20,  # 状态维度
    'hidden_dim': 256,  # 隐藏层维度
    'temperature': 1.0  # 因果矩阵温度参数
}

# 训练参数
TRAIN_CONFIG = {
    'learning_starts': 2000,  # 开始学习前的经验收集步数
    'batch_size': 64,  # 批量大小
    'buffer_capacity': 100000,  # 回放缓冲区容量
    'train_freq': 1,  # 训练频率
    'gradient_steps': 50,  # 梯度步数
    'gamma': 0.99,  # 折扣因子
    'tau': 0.005,  # 目标网络更新系数

    # 学习率
    'wm_lr': 1e-4,
    'actor_lr': 3e-5,
    'critic_lr': 3e-4,

    # 训练总步数
    'total_episodes': 2000,
    'eval_interval': 50,

    # 随机种子
    'seed': 42
}

# Actor-Critic 参数
AC_CONFIG = {
    'min_log_std': -5,
    'max_log_std': 2,
    'action_clip': 0.999
}