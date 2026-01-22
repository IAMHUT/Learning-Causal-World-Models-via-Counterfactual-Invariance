"""
经验回放缓冲区
"""

import collections
import random
import numpy as np
import torch


class SimpleReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, done):
        self.buffer.append(
            (obs.copy(), action.copy(), np.array([reward], np.float32),
             next_obs.copy(), np.array([done], np.float32)))

    def sample(self, batch_size):
        if len(self.buffer) < batch_size:
            return None
        b = random.sample(self.buffer, batch_size)
        return (torch.FloatTensor(np.array([x[0] for x in b])),
                torch.FloatTensor(np.array([x[1] for x in b])),
                torch.FloatTensor(np.array([x[2] for x in b])),
                torch.FloatTensor(np.array([x[3] for x in b])),
                torch.FloatTensor(np.array([x[4] for x in b])))

    def __len__(self):
        return len(self.buffer)