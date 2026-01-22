"""
改进的Actor-Critic网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist


class StableActor(nn.Module):
    def __init__(self, latent_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2)
        )

        # 更稳定的初始化
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=0.1)
                nn.init.constant_(layer.bias, 0.0)

        self.min_log_std = -5
        self.max_log_std = 2

    def forward(self, latent):
        output = self.net(latent)
        mean, log_std = torch.chunk(output, 2, -1)
        log_std = torch.clamp(log_std, self.min_log_std, self.max_log_std)
        return mean, log_std

    def sample(self, latent, deterministic=False):
        mean, log_std = self.forward(latent)
        if deterministic:
            return torch.tanh(mean)
        std = torch.exp(log_std)
        normal = dist.Normal(mean, std)
        action = normal.rsample()
        return torch.tanh(action)

    def log_prob(self, latent, action):
        mean, log_std = self.forward(latent)
        std = torch.exp(log_std)
        normal = dist.Normal(mean, std)

        # 计算log prob，考虑tanh变换
        log_prob = normal.log_prob(torch.atanh(torch.clamp(action, -0.999, 0.999)))
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        return log_prob.sum(-1, keepdim=True)


class StableCritic(nn.Module):
    def __init__(self, latent_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=0.1)
                nn.init.constant_(layer.bias, 0.0)

    def forward(self, latent):
        return self.net(latent)