#!/usr/bin/env python3
"""Example: creating a custom environment variant with a different reward function.

Shows how to modify the base GridWorldEnv to use distance-based reward
shaping instead of sparse binary rewards.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

import gymnasium as gym
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environments.grid_world import GridWorldEnv


class DenseRewardGridWorld(GridWorldEnv):
    """GridWorld variant with a dense, distance-based reward.

    Instead of only rewarding the agent when it reaches the target,
    this variant gives a small negative reward proportional to the
    Manhattan distance at each step, encouraging efficient navigation.

    Args:
        render_mode: Render mode.
        size: Grid side length.
        step_penalty: Base per-step penalty.
        goal_reward: Reward for reaching the target.
    """

    def __init__(
        self,
        render_mode: Optional[str] = None,
        size: int = 5,
        step_penalty: float = 0.01,
        goal_reward: float = 1.0,
    ) -> None:
        super().__init__(render_mode=render_mode, size=size)
        self.step_penalty = step_penalty
        self.goal_reward = goal_reward

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Step with distance-based reward shaping."""
        observation, _, terminated, truncated, info = super().step(action)

        if terminated:
            reward = self.goal_reward
        else:
            distance = info["distance"]
            reward = -self.step_penalty * distance

        return observation, reward, terminated, truncated, info


def main() -> None:
    print("Dense Reward GridWorld Example")
    print("=" * 40)

    # Register the variant
    gym.register(
        id="custom/DenseGridWorld-v0",
        entry_point=f"{__name__}:DenseRewardGridWorld",
        max_episode_steps=200,
    )

    env = DenseRewardGridWorld(size=5, step_penalty=0.05, goal_reward=10.0)
    obs, info = env.reset(seed=42)

    total_reward = 0.0
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if step < 5:
            print(f"  Step {step + 1}: reward={reward:.3f}, distance={info['distance']:.0f}")
        if terminated or truncated:
            print(f"\nEpisode ended at step {step + 1}")
            print(f"Total reward: {total_reward:.2f}")
            break

    env.close()
    print("Done!")


if __name__ == "__main__":
    main()
