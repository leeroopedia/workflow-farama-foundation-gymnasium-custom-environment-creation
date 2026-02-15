"""Environment validation utilities.

Provides functions to validate that a custom environment conforms
to the Gymnasium API specification using the built-in check_env
utility and additional manual tests.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

import gymnasium as gym
from gymnasium.utils.env_checker import check_env

logger = logging.getLogger(__name__)


def validate_environment(
    env: gym.Env,
    n_steps: int = 100,
    skip_render_check: bool = True,
) -> dict[str, Any]:
    """Run comprehensive validation on a custom environment.

    Performs three categories of checks:
    1. Gymnasium's built-in check_env (space conformance, API contract).
    2. Observation containment (all observations within observation_space).
    3. Manual step/reset exercising with random actions.

    Args:
        env: The environment instance to validate (should be unwrapped).
        n_steps: Number of random steps for manual testing.
        skip_render_check: Whether to skip render validation.

    Returns:
        Dictionary summarizing validation results.

    Raises:
        AssertionError: If any critical check fails.
    """
    results: dict[str, Any] = {
        "check_env_passed": False,
        "observation_containment_passed": False,
        "step_test_passed": False,
        "total_steps_tested": 0,
        "episodes_completed": 0,
        "warnings": [],
    }

    # 1. Built-in check_env
    logger.info("Running gymnasium check_env...")
    try:
        check_env(env.unwrapped, skip_render_check=skip_render_check)
        results["check_env_passed"] = True
        logger.info("check_env passed.")
    except Exception as e:
        raise AssertionError(f"check_env failed: {e}") from e

    # 2. Observation containment test
    logger.info("Testing observation containment...")
    obs, info = env.reset(seed=42)
    assert env.observation_space.contains(obs), (
        f"Reset observation not in observation_space: {obs}"
    )

    for _ in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs), (
            f"Step observation not in observation_space: {obs}"
        )
        results["total_steps_tested"] += 1

        if terminated or truncated:
            results["episodes_completed"] += 1
            obs, info = env.reset()
            assert env.observation_space.contains(obs), (
                f"Reset observation not in observation_space: {obs}"
            )

    results["observation_containment_passed"] = True
    logger.info(
        "Observation containment passed (%d steps, %d episodes).",
        results["total_steps_tested"],
        results["episodes_completed"],
    )

    # 3. Determinism test (same seed should yield same initial obs)
    logger.info("Testing reset determinism...")
    obs1, _ = env.reset(seed=123)
    obs2, _ = env.reset(seed=123)
    if isinstance(obs1, dict):
        for key in obs1:
            assert np.array_equal(obs1[key], obs2[key]), (
                f"Non-deterministic reset for key '{key}': {obs1[key]} vs {obs2[key]}"
            )
    else:
        assert np.array_equal(obs1, obs2), (
            f"Non-deterministic reset: {obs1} vs {obs2}"
        )

    results["step_test_passed"] = True
    logger.info("All validation checks passed.")
    return results
