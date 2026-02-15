"""Tests for the GridWorldEnv custom environment."""

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environments.grid_world import GridWorldEnv, Actions
from src.wrappers.relative_position import RelativePositionWrapper


class TestGridWorldEnv:
    """Test suite for GridWorldEnv."""

    def test_check_env(self):
        """Environment passes gymnasium's built-in checker."""
        env = GridWorldEnv(size=5)
        check_env(env, skip_render_check=True)
        env.close()

    def test_observation_space(self):
        """Observations are within the declared space."""
        env = GridWorldEnv(size=5)
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)

        for _ in range(20):
            obs, _, _, _, _ = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
        env.close()

    def test_reset_determinism(self):
        """Same seed produces same initial state."""
        env = GridWorldEnv(size=5)
        obs1, _ = env.reset(seed=42)
        obs2, _ = env.reset(seed=42)
        assert np.array_equal(obs1["agent"], obs2["agent"])
        assert np.array_equal(obs1["target"], obs2["target"])
        env.close()

    def test_agent_target_differ(self):
        """Agent and target start at different positions."""
        env = GridWorldEnv(size=5)
        for seed in range(50):
            obs, _ = env.reset(seed=seed)
            assert not np.array_equal(obs["agent"], obs["target"])
        env.close()

    def test_movement_clipping(self):
        """Agent stays within grid bounds."""
        env = GridWorldEnv(size=3)
        env.reset(seed=0)
        # Force agent to corner
        env.unwrapped._agent_location = np.array([0, 0], dtype=int)
        env.unwrapped._target_location = np.array([2, 2], dtype=int)

        # Move up (should stay at row 0)
        obs, _, _, _, _ = env.step(Actions.UP)
        assert obs["agent"][0] == 0

        # Move left (should stay at col 0)
        obs, _, _, _, _ = env.step(Actions.LEFT)
        assert obs["agent"][1] == 0
        env.close()

    def test_termination(self):
        """Episode terminates when agent reaches target."""
        env = GridWorldEnv(size=3)
        env.reset(seed=0)
        # Place agent one step away from target
        env.unwrapped._agent_location = np.array([1, 1], dtype=int)
        env.unwrapped._target_location = np.array([1, 2], dtype=int)

        obs, reward, terminated, truncated, info = env.step(Actions.RIGHT)
        assert terminated is True
        assert reward == 1.0
        assert info["distance"] == 0.0
        env.close()

    def test_no_reward_before_goal(self):
        """Reward is 0 when agent has not reached the target."""
        env = GridWorldEnv(size=5)
        env.reset(seed=0)
        env.unwrapped._agent_location = np.array([0, 0], dtype=int)
        env.unwrapped._target_location = np.array([4, 4], dtype=int)

        _, reward, terminated, _, _ = env.step(Actions.RIGHT)
        assert reward == 0.0
        assert terminated is False
        env.close()

    def test_custom_size(self):
        """Environment respects the size parameter."""
        for size in [3, 7, 10]:
            env = GridWorldEnv(size=size)
            assert env.size == size
            obs, _ = env.reset(seed=0)
            assert env.observation_space.contains(obs)
            env.close()

    def test_info_distance(self):
        """Info dict contains correct Manhattan distance."""
        env = GridWorldEnv(size=5)
        env.reset(seed=0)
        env.unwrapped._agent_location = np.array([1, 1], dtype=int)
        env.unwrapped._target_location = np.array([3, 4], dtype=int)
        info = env.unwrapped._get_info()
        assert info["distance"] == pytest.approx(5.0)  # |3-1| + |4-1|
        env.close()


class TestRelativePositionWrapper:
    """Test suite for RelativePositionWrapper."""

    def test_observation_shape(self):
        """Wrapped observations are 1D arrays of length 2."""
        env = RelativePositionWrapper(GridWorldEnv(size=5))
        obs, _ = env.reset(seed=0)
        assert obs.shape == (2,)
        env.close()

    def test_relative_calculation(self):
        """Wrapper correctly computes target - agent."""
        base_env = GridWorldEnv(size=5)
        env = RelativePositionWrapper(base_env)
        env.reset(seed=0)
        base_env._agent_location = np.array([1, 2], dtype=int)
        base_env._target_location = np.array([3, 0], dtype=int)

        obs = env.observation({"agent": np.array([1, 2]), "target": np.array([3, 0])})
        assert np.array_equal(obs, np.array([2, -2]))
        env.close()
