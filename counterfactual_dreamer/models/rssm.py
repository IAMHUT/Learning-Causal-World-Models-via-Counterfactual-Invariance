"""
简化的反事实因果RSSM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .causal_learner import CounterfactualCausalLearner


class CounterfactualCausalRSSM(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        self.rnn = nn.GRUCell(state_dim, hidden_dim)
        self.prior = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * state_dim)
        )
        self.posterior = nn.Sequential(
            nn.Linear(hidden_dim + action_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * state_dim)
        )

        self.transition = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * state_dim)
        )

        self.causal_learner = CounterfactualCausalLearner(state_dim)
        self.min_std = 0.01

    def get_initial_state(self, batch_size: int, device: torch.device):
        return {
            'h': torch.zeros(batch_size, self.hidden_dim, device=device),
            's': torch.zeros(batch_size, self.state_dim, device=device),
        }

    def forward(self, prev_state, a, obs_enc=None, use_obs_enc=True):
        h = self.rnn(prev_state['s'], prev_state['h'])

        if use_obs_enc and obs_enc is not None:
            x = torch.cat([h, a, obs_enc], -1)
            posterior_out = self.posterior(x)
            s_mean, s_log_std = torch.chunk(posterior_out, 2, -1)
            s_std = F.softplus(s_log_std) + self.min_std
            s = s_mean + torch.randn_like(s_std) * s_std
        else:
            x = torch.cat([h, a], -1)
            prior_out = self.prior(x)
            s_mean, s_log_std = torch.chunk(prior_out, 2, -1)
            s_std = F.softplus(s_log_std) + self.min_std
            s = s_mean + torch.randn_like(s_std) * s_std

        # 简化的转移
        transition_in = torch.cat([s, a], -1)
        transition_out = self.transition(transition_in)
        next_mean, next_log_std = torch.chunk(transition_out, 2, -1)
        next_std = F.softplus(next_log_std) + self.min_std

        result = {
            'h': h,
            's': s,
            's_mean': s_mean,
            's_std': s_std,
            'next_mean': next_mean,
            'next_std': next_std
        }

        return result