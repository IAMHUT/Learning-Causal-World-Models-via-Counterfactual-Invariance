"""
绘图工具
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def setup_plotting():
    """设置绘图环境"""
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']
    matplotlib.rcParams['axes.unicode_minus'] = False
    matplotlib.use('Agg')


def plot_loss_convergence(actor_losses, critic_losses, wm_losses, save_path='loss_convergence.png'):
    """
    绘制损失收敛图
    """
    setup_plotting()

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    # Actor损失
    axes[0].plot(actor_losses, alpha=0.6, label='Raw')
    if len(actor_losses) > 100:
        smooth = np.convolve(actor_losses, np.ones(100) / 100, mode='valid')
        axes[0].plot(range(99, len(actor_losses)), smooth, 'r-', linewidth=2, label='Smoothed (100)')
    axes[0].set_ylabel('Actor Loss')
    axes[0].set_title('Actor Loss Convergence')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Critic损失
    axes[1].plot(critic_losses, alpha=0.6, label='Raw')
    if len(critic_losses) > 100:
        smooth = np.convolve(critic_losses, np.ones(100) / 100, mode='valid')
        axes[1].plot(range(99, len(critic_losses)), smooth, 'r-', linewidth=2, label='Smoothed (100)')
    axes[1].set_ylabel('Critic Loss')
    axes[1].set_title('Critic Loss Convergence')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # World Model损失
    axes[2].plot(wm_losses, alpha=0.6, label='Raw')
    if len(wm_losses) > 100:
        smooth = np.convolve(wm_losses, np.ones(100) / 100, mode='valid')
        axes[2].plot(range(99, len(wm_losses)), smooth, 'r-', linewidth=2, label='Smoothed (100)')
    axes[2].set_ylabel('World Model Loss')
    axes[2].set_xlabel('Training Steps')
    axes[2].set_title('World Model Loss Convergence')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()