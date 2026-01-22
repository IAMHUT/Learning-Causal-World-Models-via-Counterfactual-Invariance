"""
主训练脚本
"""

import torch
import numpy as np
import random
import os

from agent import StableDreamerAgent
from envs.pendulum_env import PerfectPendulumEnv
from utils.plot_utils import plot_loss_convergence


def setup_environment():
    """设置运行环境"""
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

    # 设置matplotlib为非交互模式
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']
    matplotlib.rcParams['axes.unicode_minus'] = False

    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed=42):
    """设置随机种子"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def demo_agent(agent, env, n_episodes=5):
    """演示训练好的智能体"""
    demo_rewards = []
    print("\n" + "=" * 50)
    print("Demonstration Phase")
    print("=" * 50)

    for i in range(n_episodes):
        obs = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.select_action(obs, deterministic=True)
            obs, reward, done, _ = env.step(action)
            episode_reward += reward

        demo_rewards.append(episode_reward)
        print(f"Demo episode {i + 1}: {episode_reward:.2f}")

    print(f"\nDemonstration average reward: {np.mean(demo_rewards):.2f}")
    print(f"Demonstration std: {np.std(demo_rewards):.2f}")

    return demo_rewards


def analyze_convergence(agent):
    """分析损失收敛情况"""
    if len(agent.actor_losses) > 100 and len(agent.critic_losses) > 100:
        final_actor_loss = np.mean(agent.actor_losses[-100:])
        final_critic_loss = np.mean(agent.critic_losses[-100:])

        print(f"\n" + "=" * 50)
        print("Loss Convergence Analysis")
        print("=" * 50)
        print(f"  Final Actor Loss (last 100): {final_actor_loss:.4f}")
        print(f"  Final Critic Loss (last 100): {final_critic_loss:.4f}")

        actor_converged = abs(final_actor_loss) < 1.0
        critic_converged = final_critic_loss < 10.0

        if actor_converged:
            print("  ✓ Actor loss has converged!")
        else:
            print("  ✗ Actor loss still fluctuating")

        if critic_converged:
            print("  ✓ Critic loss has converged!")
        else:
            print("  ✗ Critic loss still high")


def main():
    """主训练函数"""
    # 设置环境
    device = setup_environment()
    print(f"Using device: {device}")

    # 设置随机种子
    set_seed(42)

    # 创建环境
    env = PerfectPendulumEnv()

    # 创建智能体
    agent = StableDreamerAgent(device=device)

    try:
        print("\n" + "=" * 50)
        print("Starting Training")
        print("=" * 50)

        # 训练
        episode_rewards, eval_rewards = agent.train(env, episodes=2000, eval_interval=50)

        # 最终评估
        print("\n" + "=" * 50)
        print("Final Evaluation")
        print("=" * 50)
        final_eval = agent.evaluate(env, 10)
        print(f"Final evaluation average reward: {final_eval:.2f}")

        # 保存模型
        agent.save_models()

        # 演示
        demo_rewards = demo_agent(agent, env)

        # 绘制损失图
        print("\n" + "=" * 50)
        print("Plotting Loss Convergence")
        print("=" * 50)
        plot_loss_convergence(agent.actor_losses, agent.critic_losses, agent.wm_losses)
        print("Loss convergence plot saved as 'loss_convergence.png'")

        # 分析收敛
        analyze_convergence(agent)

        # 整体性能评估
        print("\n" + "=" * 50)
        print("Overall Performance Assessment")
        print("=" * 50)
        if final_eval > 0:
            print("✅ Success! Model has learned to control the pendulum.")
        else:
            print("❌ Training may need more time or hyperparameter tuning.")

    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()