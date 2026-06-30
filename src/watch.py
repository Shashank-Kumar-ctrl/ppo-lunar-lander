"""
LunarLander Watch Script
-------------------------
Loads a trained PPO model and renders it visually so you can watch
the agent attempt landings in real time.

Usage:
    python src/watch.py
"""

import gymnasium as gym
from stable_baselines3 import PPO
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "ppo_lunarlander"
ENV_NAME = "LunarLander-v3"
N_EPISODES = 5


def main():
    if not CHECKPOINT_PATH.with_suffix(".zip").exists():
        print(f"No trained model found at {CHECKPOINT_PATH}.zip. Run train.py first.")
        return

    env = gym.make(ENV_NAME, render_mode="human")
    model = PPO.load(str(CHECKPOINT_PATH))

    for ep in range(N_EPISODES):
        obs, info = env.reset()
        done = False
        total_reward = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        print(f"Episode {ep + 1} finished with reward: {total_reward:.1f}")

    env.close()


if __name__ == "__main__":
    main()
