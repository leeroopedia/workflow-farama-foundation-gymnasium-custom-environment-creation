#!/usr/bin/env python3
"""Create and run a custom Gymnasium environment.

Demonstrates the full workflow: environment design, implementation,
registration, validation, and wrapper application.

Usage:
    python scripts/create_environment.py
    python scripts/create_environment.py --size 10 --max-steps 200
    python scripts/create_environment.py --validate
    python scripts/create_environment.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environments.grid_world import GridWorldEnv
from src.validation.checker import validate_environment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def register_environment(env_id: str, max_episode_steps: int = 300) -> None:
    """Register the GridWorld environment with Gymnasium.

    Args:
        env_id: Environment identifier (e.g. "custom/GridWorld-v0").
        max_episode_steps: Maximum steps before truncation.
    """
    gym.register(
        id=env_id,
        entry_point="src.environments.grid_world:GridWorldEnv",
        max_episode_steps=max_episode_steps,
    )
    logger.info("Registered environment: %s (max_episode_steps=%d)", env_id, max_episode_steps)


def run_random_episode(env: gym.Env, seed: int = 42) -> dict:
    """Run a single episode with random actions.

    Args:
        env: A Gymnasium environment instance.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary with episode statistics.
    """
    obs, info = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0

    logger.info("Episode start | Agent: %s, Target: %s", obs.get("agent", "N/A"), obs.get("target", "N/A"))

    while True:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1

        if terminated or truncated:
            break

    logger.info(
        "Episode end   | Steps: %d, Reward: %.1f, Terminated: %s, Truncated: %s",
        steps, total_reward, terminated, truncated,
    )
    return {
        "steps": steps,
        "total_reward": total_reward,
        "terminated": terminated,
        "truncated": truncated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--size", type=int, default=5, help="Grid size (default: 5)")
    parser.add_argument("--max-steps", type=int, default=300, help="Max episode steps (default: 300)")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--validate", action="store_true", help="Run environment validation checks")
    args = parser.parse_args()

    # Step 1 & 2: The environment is already designed and implemented in
    # src/environments/grid_world.py. Log the space design.
    logger.info("=" * 60)
    logger.info("Custom Gymnasium Environment Creation Workflow")
    logger.info("=" * 60)

    env_id = "custom/GridWorld-v0"

    # Step 3: Register the environment
    register_environment(env_id, max_episode_steps=args.max_steps)

    # Create environment via gym.make
    env = gym.make(env_id, size=args.size)
    logger.info("Created environment: %s", env)
    logger.info("Observation space: %s", env.observation_space)
    logger.info("Action space: %s", env.action_space)

    # Step 4: Optionally validate
    if args.validate:
        logger.info("-" * 40)
        logger.info("Running validation...")
        raw_env = GridWorldEnv(size=args.size)
        results = validate_environment(raw_env, n_steps=200)
        logger.info("Validation results: %s", results)
        raw_env.close()
        logger.info("-" * 40)

    # Run episodes
    episode_stats = []
    for ep in range(args.episodes):
        logger.info("--- Episode %d/%d ---", ep + 1, args.episodes)
        stats = run_random_episode(env, seed=args.seed + ep)
        episode_stats.append(stats)

    # Summary
    avg_steps = np.mean([s["steps"] for s in episode_stats])
    avg_reward = np.mean([s["total_reward"] for s in episode_stats])
    logger.info("=" * 60)
    logger.info("Summary: %d episodes | Avg steps: %.1f | Avg reward: %.2f", args.episodes, avg_steps, avg_reward)
    logger.info("=" * 60)

    env.close()
    logger.info("Done.")


if __name__ == "__main__":
    main()
