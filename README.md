# LunarLander RL Project

Training a PPO (Proximal Policy Optimization) agent to land a simulated
lunar lander craft, using Gymnasium's `LunarLander-v3` environment and
Stable-Baselines3.

## What This Project Is

Unlike supervised learning projects (image classification, segmentation),
this is a **reinforcement learning** problem — there's no labeled dataset.
The agent learns entirely through trial and error: it takes actions in a
physics-simulated environment (adjusting thrust and orientation), receives
a reward signal (positive for controlled descent and a safe landing,
negative for crashing or wasting fuel), and gradually improves its
decision-making policy over hundreds of thousands of simulated attempts.

## Environment

`LunarLander-v3` simulates a 2D lander craft attempting to touch down
safely on a landing pad under gravity, with limited fuel and engine
control. The agent observes an 8-dimensional state vector (position,
velocity, angle, angular velocity, leg contact) and chooses one of four
discrete actions (fire main engine, fire left/right orientation engines,
or do nothing) at each timestep.

## Method

- **Algorithm:** PPO (Proximal Policy Optimization), via Stable-Baselines3
- **Policy:** `MlpPolicy` — a simple feedforward neural network, appropriate
  since the environment's state is a small numeric vector rather than an
  image
- **Training:** done in two stages, training the same model checkpoint
  incrementally rather than restarting from scratch each time

## Results

| Training stage | Total timesteps | Avg. reward (20 eval episodes) | Successful landings |
|---|---|---|---|
| Initial run | 200,000 | -25.4 | 0/20 |
| Continued training | 1,000,000 | **253.0** | **19/20** |

A reward of 200+ is generally considered "solved" for this environment.
The agent went from essentially crashing on every attempt to landing
successfully 95% of the time, purely from additional training time on the
same architecture and hyperparameters — no tuning was needed, just more
timesteps.

This is a useful illustration of how reinforcement learning training
curves often behave: long stretches of inconsistent, low-reward
performance before the policy converges into something reliable. The high
variance in the first evaluation run (individual episode rewards ranging
from -171 to +190) was an early signal that the agent had partially
learned the right behavior but hadn't yet converged — which is what
motivated continuing training rather than tuning hyperparameters or
restarting.

## Scripts

- `src/train.py` — trains the agent. Automatically resumes from an
  existing checkpoint if one is found, rather than starting over.
- `src/evaluate.py` — runs the trained agent for 20 episodes (no
  rendering), reports average reward and success count.
- `src/watch.py` — runs the trained agent for 5 episodes with a visual
  window, to watch it land.

## Usage

```bash
pip install -r requirements.txt
python src/train.py        # trains or resumes training
python src/evaluate.py     # reports average reward + success rate
python src/watch.py        # visual demo of trained agent
```

## Status
- [x] Project structure
- [x] First training run (200K timesteps)
- [x] Diagnosed undertraining from evaluation variance
- [x] Continued training (800K more timesteps, 1M total)
- [x] Evaluation: 253.0 avg reward, 19/20 successful landings
- [x] Visual demo confirmed
