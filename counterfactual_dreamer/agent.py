"""
稳定的Dreamer智能体
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from config import TRAIN_CONFIG, MODEL_CONFIG, ENV_CONFIG, AC_CONFIG
from models.world_model import CounterfactualWorldModel
from models.actor_critic import StableActor, StableCritic
from utils.buffer import SimpleReplayBuffer


class StableDreamerAgent:
    def __init__(self, obs_dim=ENV_CONFIG['obs_dim'], action_dim=ENV_CONFIG['action_dim'],
                 state_dim=MODEL_CONFIG['state_dim'], hidden_dim=MODEL_CONFIG['hidden_dim'],
                 device='cpu'):

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device

        # 初始化模型
        self.world_model = CounterfactualWorldModel(obs_dim, action_dim, state_dim, hidden_dim).to(device)
        self.actor = StableActor(hidden_dim + state_dim, action_dim, hidden_dim).to(device)
        self.critic = StableCritic(hidden_dim + state_dim, hidden_dim).to(device)
        self.target_critic = StableCritic(hidden_dim + state_dim, hidden_dim).to(device)
        self.target_critic.load_state_dict(self.critic.state_dict())

        # 优化器
        self.wm_optimizer = torch.optim.Adam(self.world_model.parameters(), lr=TRAIN_CONFIG['wm_lr'])
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=TRAIN_CONFIG['actor_lr'])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=TRAIN_CONFIG['critic_lr'])

        # 经验回放缓冲区
        self.buffer = SimpleReplayBuffer(TRAIN_CONFIG['buffer_capacity'])

        # 训练参数
        self.gamma = TRAIN_CONFIG['gamma']
        self.tau = TRAIN_CONFIG['tau']
        self.batch_size = TRAIN_CONFIG['batch_size']
        self.horizon = 15
        self.learning_starts = TRAIN_CONFIG['learning_starts']
        self.train_freq = TRAIN_CONFIG['train_freq']
        self.gradient_steps = TRAIN_CONFIG['gradient_steps']

        # 记录训练过程
        self.episode_rewards = []
        self.eval_rewards = []
        self.train_step = 0
        self.actor_losses = []
        self.critic_losses = []
        self.wm_losses = []

    def select_action(self, obs, deterministic=False):
        """选择动作"""
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            enc = self.world_model.encode(obs_t)
            state = self.world_model.rssm.get_initial_state(1, self.device)
            rssm_out = self.world_model.rssm(state, torch.zeros(1, self.action_dim, device=self.device), enc, True)
            latent = torch.cat([rssm_out['h'], rssm_out['s']], -1)
            action = self.actor.sample(latent, deterministic)
            return action.cpu().numpy()[0]

    def update_world_model(self):
        """更新世界模型"""
        batch = self.buffer.sample(self.batch_size)
        if batch is None:
            return {'total': 0, 'rec': 0, 'rew': 0, 'kl': 0}

        obs, a, r, next_obs, _ = batch
        obs, a, r, next_obs = obs.to(self.device), a.to(self.device), r.to(self.device), next_obs.to(self.device)

        total_loss, loss_dict = self.world_model.compute_loss(obs, a, r, next_obs)

        self.wm_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), 1.0)
        self.wm_optimizer.step()

        self.wm_losses.append(loss_dict['total'])
        return loss_dict

    def update_actor_critic(self):
        """更新Actor-Critic网络"""
        if len(self.buffer) < self.learning_starts:
            return 0.0, 0.0

        # 从缓冲区采样
        batch = self.buffer.sample(self.batch_size)
        if batch is None:
            return 0.0, 0.0

        obs, a, r, next_obs, done = batch
        obs, a, r, next_obs, done = (
            obs.to(self.device), a.to(self.device), r.to(self.device),
            next_obs.to(self.device), done.to(self.device)
        )

        # 编码观测
        with torch.no_grad():
            enc = self.world_model.encode(obs)
            state = self.world_model.rssm.get_initial_state(self.batch_size, self.device)
            state_out = self.world_model.rssm(state, a, enc, True)
            latent = torch.cat([state_out['h'], state_out['s']], -1)

            next_enc = self.world_model.encode(next_obs)
            next_state = self.world_model.rssm(state_out, torch.zeros_like(a), next_enc, True)
            next_latent = torch.cat([next_state['h'], next_state['s']], -1)

        # 更新Critic
        with torch.no_grad():
            next_q = self.target_critic(next_latent)
            target_q = r + self.gamma * (1 - done) * next_q

        current_q = self.critic(latent)
        critic_loss = F.mse_loss(current_q, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # 更新Actor
        actor_loss = -self.critic(latent).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        # 软更新目标网络
        for param, target_param in zip(self.critic.parameters(), self.target_critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        self.actor_losses.append(actor_loss.item())
        self.critic_losses.append(critic_loss.item())

        return actor_loss.item(), critic_loss.item()

    def train(self, env, episodes=None, eval_interval=None):
        """训练智能体"""
        if episodes is None:
            episodes = TRAIN_CONFIG['total_episodes']
        if eval_interval is None:
            eval_interval = TRAIN_CONFIG['eval_interval']

        print(f"Starting training on {self.device}")
        best_eval = -float('inf')

        for episode in range(episodes):
            obs = env.reset()
            episode_reward = 0
            done = False

            while not done:
                # 选择动作
                if episode < 300:
                    if np.random.random() < 0.5:
                        action = np.random.uniform(-2, 2, (1,))
                    else:
                        action = self.select_action(obs)
                elif episode < 500:
                    action = self.select_action(obs, np.random.random() > 0.2)
                else:
                    action = self.select_action(obs, deterministic=True)

                # 执行动作
                next_obs, reward, done, _ = env.step(action)

                # 存储经验
                self.buffer.push(obs, action, reward, next_obs, done)

                obs = next_obs
                episode_reward += reward

                # 更新模型
                if len(self.buffer) >= self.learning_starts:
                    if self.train_step % self.train_freq == 0:
                        # 多次更新以提高稳定性
                        for _ in range(min(5, self.gradient_steps)):
                            self.update_world_model()
                            actor_loss, critic_loss = self.update_actor_critic()

                self.train_step += 1

            self.episode_rewards.append(episode_reward)

            # 评估
            if episode % eval_interval == 0 or episode == episodes - 1:
                eval_reward = self.evaluate(env, 3)
                self.eval_rewards.append(eval_reward)

                avg_100 = np.mean(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else -1200

                print(
                    f"Ep {episode:4d} | Reward:{episode_reward:7.2f} | Eval:{eval_reward:7.2f} | Avg100:{avg_100:7.2f}")

                if eval_reward > best_eval:
                    best_eval = eval_reward
                    self.save_best_model()

            # 每100轮打印详细信息
            if episode % 100 == 0 and episode > 0:
                self._print_progress(episode, best_eval)

        return self.episode_rewards, self.eval_rewards

    def evaluate(self, env, n_episodes=5):
        """评估智能体"""
        total_reward = 0
        for _ in range(n_episodes):
            obs = env.reset()
            episode_reward = 0
            done = False

            while not done:
                action = self.select_action(obs, deterministic=True)
                obs, reward, done, _ = env.step(action)
                episode_reward += reward

            total_reward += episode_reward

        return total_reward / n_episodes

    def _print_progress(self, episode, best_eval):
        """打印训练进度"""
        avg_reward = np.mean(self.episode_rewards[-100:])
        print(f"\nProgress at episode {episode}:")
        print(f"  Average reward (last 100): {avg_reward:.2f}")
        print(f"  Best evaluation: {best_eval:.2f}")
        print(f"  Buffer size: {len(self.buffer)}")

        if len(self.actor_losses) > 0:
            avg_actor_loss = np.mean(self.actor_losses[-100:]) if len(self.actor_losses) >= 100 else np.mean(
                self.actor_losses)
            avg_critic_loss = np.mean(self.critic_losses[-100:]) if len(self.critic_losses) >= 100 else np.mean(
                self.critic_losses)
            print(f"  Avg actor loss: {avg_actor_loss:.4f}")
            print(f"  Avg critic loss: {avg_critic_loss:.4f}")

    def save_best_model(self):
        """保存最佳模型"""
        torch.save({
            'world_model': self.world_model.state_dict(),
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict()
        }, 'best_model.pth')

    def save_models(self):
        """保存所有模型"""
        torch.save(self.world_model.state_dict(), 'final_world_model.pth')
        torch.save(self.actor.state_dict(), 'final_actor.pth')
        torch.save(self.critic.state_dict(), 'final_critic.pth')
        print("Models saved to disk.")

    def load_models(self, path='best_model.pth'):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.world_model.load_state_dict(checkpoint['world_model'])
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.target_critic.load_state_dict(self.critic.state_dict())
        print(f"Models loaded from {path}")