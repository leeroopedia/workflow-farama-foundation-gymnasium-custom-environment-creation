#!/usr/bin/env python3
"""Quickstart example: create, register, and use a custom GridWorld environment.

This minimal example walks through the five steps of the custom
environment creation workflow in a single script.
"""

import sys
from pathlib import Path

import numpy as np

import gymnasium as gym

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environments.grid_world import GridWorldEnv


def main() -> None:
    # ------------------------------------------------------------------
    # Step 1 & 2: Environment Design and Implementation
    # The GridWorldEnv class (src/environments/grid_world.py) defines:
    #   - observation_space: Dict{"agent": Box, "target": Box}
    #   - action_space: Discrete(4) (right, up, left, down)
    #   - reward: +1 on reaching target, 0 otherwise
    # ------------------------------------------------------------------
    print("Step 1-2: Environment designed and implemented in src/environments/grid_world.py")

    # ------------------------------------------------------------------
    # Step 3: Registration
    # ------------------------------------------------------------------
    gym.register(
        id="custom/GridWorld-v0",
        entry_point="src.environments.grid_world:GridWorldEnv",
        max_episode_steps=300,
    )
    env = gym.make("custom/GridWorld-v0", size=5)
    print(f"Step 3: Registered and created: {env}")
    print(f"  Observation space: {env.observation_space}")
    print(f"  Action space: {env.action_space}")

    # ------------------------------------------------------------------
    # Step 4: Validation
    # ------------------------------------------------------------------
    from gymnasium.utils.env_checker import check_env

    raw_env = GridWorldEnv(size=5)
    check_env(raw_env, skip_render_check=True)
    raw_env.close()
    print("Step 4: Environment passed check_env validation")

    # ------------------------------------------------------------------
    # Step 5: Wrapper Application
    # ------------------------------------------------------------------
    flat_env = gym.wrappers.FlattenObservation(gym.make("custom/GridWorld-v0"))
    obs, info = flat_env.reset(seed=42)
    print(f"Step 5: FlattenObservation applied -> obs shape: {obs.shape}, value: {obs}")
    flat_env.close()

    # ------------------------------------------------------------------
    # Run a short episode
    # ------------------------------------------------------------------
    print("\n--- Running a sample episode ---")
    obs, info = env.reset(seed=0)
    print(f"Start: agent={obs['agent']}, target={obs['target']}, distance={info['distance']}")

    total_reward = 0.0
    for step in range(50):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            print(f"Episode ended at step {step + 1}: reward={total_reward}, distance={info['distance']}")
            break
    else:
        print(f"Episode did not finish in 50 steps: reward={total_reward}")

    env.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
