"""
LunarLander Evaluation Script
------------------------------
Loads a trained PPO model and runs it for several episodes without
rendering, reporting average reward and success rate.

Usage:
    python src/evaluate.py
"""

import gymnasium as gym
from stable_baselines3 import PPO
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "ppo_lunarlander"
ENV_NAME = "LunarLander-v3"
N_EPISODES = 20


def main():
    if not CHECKPOINT_PATH.with_suffix(".zip").exists():
        print(f"No trained model found at {CHECKPOINT_PATH}.zip. Run train.py first.")
        return

    env = gym.make(ENV_NAME)
    model = PPO.load(str(CHECKPOINT_PATH))

    rewards = []
    successes = 0

    for ep in range(N_EPISODES):
        obs, info = env.reset()
        total_reward = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)
        # LunarLander gives reward >= 200 roughly for a clean successful landing
        if total_reward >= 200:
            successes += 1

        print(f"Episode {ep + 1}: reward = {total_reward:.1f}")

    avg_reward = sum(rewards) / len(rewards)
    print(f"\nAverage reward over {N_EPISODES} episodes: {avg_reward:.1f}")
    print(f"Successful landings: {successes}/{N_EPISODES}")


if __name__ == "__main__":
    main()
