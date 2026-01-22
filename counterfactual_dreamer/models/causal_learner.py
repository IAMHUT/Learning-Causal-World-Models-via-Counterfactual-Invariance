"""
反事实因果矩阵学习器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CounterfactualCausalLearner(nn.Module):
    def __init__(self, state_dim: int, temperature: float = 1.0):
        super().__init__()
        self.state_dim = state_dim
        self.temperature = temperature

        # 初始化更小的权重
        self.weight = nn.Parameter(torch.zeros(state_dim, state_dim) * 0.001)
        self.register_buffer('eye', torch.eye(state_dim))

        # 简化的干预生成器
        self.intervention_selector = nn.Sequential(
            nn.Linear(state_dim, 32),
            nn.ReLU(),
            nn.Linear(32, state_dim),
            nn.Sigmoid()
        )

    def forward(self, s: torch.Tensor = None) -> torch.Tensor:
        logits = self.weight / self.temperature
        M = torch.sigmoid(logits) * 0.1
        M = M * (1 - self.eye)
        return M

    def generate_intervention_mask(self, s: torch.Tensor) -> torch.Tensor:
        return self.intervention_selector(s.detach())

    def generate_counterfactual_states(self, s: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if mask is None:
            mask = torch.bernoulli(torch.ones_like(s) * 0.05)  # 进一步降低干预概率

        perturbation = torch.randn_like(s) * 0.03  # 更小的扰动
        s_counterfactual = s * (1 - mask) + (s + perturbation) * mask

        return s_counterfactual, mask

    def acyclic_loss(self, M: torch.Tensor) -> torch.Tensor:
        d = self.state_dim
        exp_M = torch.matrix_exp(M * M)
        h = torch.trace(exp_M) - d
        return h * h * 0.0001