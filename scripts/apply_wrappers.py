#!/usr/bin/env python3
"""Demonstrate applying wrappers to a custom environment.

Shows how to use FlattenObservation, TimeLimit, NormalizeObservation,
and the custom RelativePositionWrapper to modify environment behavior
without changing the core implementation.

Usage:
    python scripts/apply_wrappers.py
    python scripts/apply_wrappers.py --wrapper flatten
    python scripts/apply_wrappers.py --wrapper relative
    python scripts/apply_wrappers.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environments.grid_world import GridWorldEnv
from src.wrappers.relative_position import RelativePositionWrapper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def demonstrate_wrapper(env: gym.Env, name: str, n_steps: int = 10) -> None:
    """Run a few steps and display observations.

    Args:
        env: Wrapped or unwrapped environment.
        name: Label for display purposes.
        n_steps: Number of steps to demonstrate.
    """
    logger.info("--- %s ---", name)
    logger.info("Observation space: %s", env.observation_space)

    obs, info = env.reset(seed=42)
    logger.info("Reset observation: %s", obs)

    for i in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if i < 3:  # Only log first few steps
            logger.info("  Step %d: obs=%s, reward=%.1f", i + 1, obs, reward)
        if terminated or truncated:
            logger.info("  Episode ended at step %d", i + 1)
            obs, info = env.reset()

    env.close()
    logger.info("")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--wrapper",
        choices=["all", "none", "flatten", "relative", "timelimit"],
        default="all",
        help="Which wrapper to demonstrate (default: all)",
    )
    parser.add_argument("--size", type=int, default=5, help="Grid size (default: 5)")
    args = parser.parse_args()

    logger.info("Wrapper Application Demo (size=%d)", args.size)
    logger.info("=" * 60)

    wrappers_to_demo = (
        ["none", "flatten", "relative", "timelimit"]
        if args.wrapper == "all"
        else [args.wrapper]
    )

    for wrapper_name in wrappers_to_demo:
        base_env = GridWorldEnv(size=args.size)

        if wrapper_name == "none":
            demonstrate_wrapper(base_env, "No Wrapper (raw Dict observations)")

        elif wrapper_name == "flatten":
            wrapped = gym.wrappers.FlattenObservation(base_env)
            demonstrate_wrapper(wrapped, "FlattenObservation (Dict -> flat array)")

        elif wrapper_name == "relative":
            wrapped = RelativePositionWrapper(base_env)
            demonstrate_wrapper(wrapped, "RelativePosition (agent-relative coords)")

        elif wrapper_name == "timelimit":
            wrapped = gym.wrappers.TimeLimit(base_env, max_episode_steps=20)
            demonstrate_wrapper(wrapped, "TimeLimit (max 20 steps per episode)", n_steps=25)

    logger.info("Done.")


if __name__ == "__main__":
    main()
