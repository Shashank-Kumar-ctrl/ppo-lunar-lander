"""
LunarLander Training Script
----------------------------
Trains a PPO (Proximal Policy Optimization) agent to land the lunar
lander craft using the Gymnasium LunarLander-v3 environment.

Usage:
    python src/train.py
"""

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pathlib import Path

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "ppo_lunarlander"
LOG_DIR = PROJECT_ROOT / "logs"

TOTAL_TIMESTEPS = 800_000   # additional timesteps to train for this run
ENV_NAME = "LunarLander-v3"


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Create the environment. Monitor wraps it to log episode rewards.
    env = gym.make(ENV_NAME)
    env = Monitor(env, str(LOG_DIR))

    existing_model_file = CHECKPOINT_PATH.with_suffix(".zip")
    if existing_model_file.exists():
        print(f"Found existing model at {existing_model_file}. Resuming training...")
        model = PPO.load(str(CHECKPOINT_PATH), env=env)
    else:
        print("No existing model found. Starting fresh...")
        # "MlpPolicy" = a simple feedforward neural network policy
        # (appropriate since LunarLander's state is just a small vector of
        # numbers - position, velocity, angle - not an image)
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
        )

    print(f"Training for {TOTAL_TIMESTEPS} more timesteps...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS, reset_num_timesteps=False)

    model.save(str(CHECKPOINT_PATH))
    print(f"Training complete. Model saved to {CHECKPOINT_PATH}.zip")


if __name__ == "__main__":
    main()
