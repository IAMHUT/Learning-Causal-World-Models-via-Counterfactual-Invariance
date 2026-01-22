"""
简化的世界模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rssm import CounterfactualCausalRSSM


class CounterfactualWorldModel(nn.Module):
    def __init__(self, obs_dim, action_dim, state_dim=20, hidden_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.rssm = CounterfactualCausalRSSM(state_dim, action_dim, hidden_dim)

        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, obs_dim)
        )

        self.reward_predictor = nn.Sequential(
            nn.Linear(hidden_dim + state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def encode(self, obs):
        return self.encoder(obs)

    def forward(self, obs, a, prev_state=None):
        batch_size, device = obs.shape[0], obs.device

        if prev_state is None:
            prev_state = self.rssm.get_initial_state(batch_size, device)

        obs_enc = self.encode(obs)
        rssm_out = self.rssm(prev_state, a, obs_enc, True)

        obs_pred = self.decoder(torch.cat([rssm_out['h'], rssm_out['s']], -1))
        reward_pred = self.reward_predictor(torch.cat([rssm_out['h'], rssm_out['s']], -1))

        result = {
            'obs_pred': obs_pred,
            'reward_pred': reward_pred,
            'state': rssm_out,
            's_mean': rssm_out['s_mean'],
            's_std': rssm_out['s_std'],
            'next_mean': rssm_out['next_mean'],
            'next_std': rssm_out['next_std']
        }

        return result

    def compute_loss(self, obs, a, r, next_obs):
        pred = self(obs, a)

        # 基础损失
        rec_loss = F.mse_loss(pred['obs_pred'], next_obs)
        rew_loss = F.mse_loss(pred['reward_pred'], r)

        # 简化的KL损失
        kl_loss = 0.5 * torch.mean(
            pred['s_std'] ** 2 + pred['s_mean'] ** 2 -
            torch.log(pred['s_std'] ** 2) - 1
        )

        total_loss = rec_loss + 0.5 * rew_loss + 0.1 * kl_loss

        loss_dict = {
            'total': total_loss.item(),
            'rec': rec_loss.item(),
            'rew': rew_loss.item(),
            'kl': kl_loss.item()
        }

        return total_loss, loss_dict