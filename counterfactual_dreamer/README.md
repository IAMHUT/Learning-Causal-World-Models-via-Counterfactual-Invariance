# Counterfactual Dreamer: 反事实因果世界模型的强化学习

基于 DreamerV2 架构的反事实因果世界模型实现，用于钟摆控制任务。

## 特点

- **反事实因果学习器**: 学习状态变量之间的因果结构
- **简化的RSSM**: 改进的循环状态空间模型
- **稳定的Actor-Critic**: 带LayerNorm的稳定策略和价值网络
- **完美钟摆环境**: 自定义的物理仿真环境

## 安装

```bash
pip install -r requirements.txt