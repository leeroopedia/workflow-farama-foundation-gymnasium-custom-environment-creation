"""Wrapper that converts observations to relative target positions.

Instead of providing both agent and target positions, this wrapper
returns the vector from agent to target, reducing the observation
space dimensionality.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import gymnasium as gym
from gymnasium import spaces


class RelativePositionWrapper(gym.ObservationWrapper):
    """Transform Dict observations into a relative-position Box.

    Converts {"agent": [r1, c1], "target": [r2, c2]} observations
    into a single array [r2-r1, c2-c1] representing the displacement
    from agent to target.

    This is useful for environments where the agent only needs
    relative information to make optimal decisions, and simplifies
    the input for neural network policies.

    Example:
        >>> env = gym.make("gymnasium_env/GridWorld-v0")
        >>> wrapped = RelativePositionWrapper(env)
        >>> obs, info = wrapped.reset()
        >>> obs.shape  # (2,) instead of a Dict
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Dict)
        assert "agent" in env.observation_space.spaces
        assert "target" in env.observation_space.spaces

        agent_space = env.observation_space["agent"]
        assert isinstance(agent_space, spaces.Box)
        size = int(agent_space.high[0]) + 1

        self.observation_space = spaces.Box(
            low=-(size - 1),
            high=size - 1,
            shape=(2,),
            dtype=int,
        )

    def observation(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        """Convert absolute positions to relative displacement.

        Args:
            observation: Dict with "agent" and "target" arrays.

        Returns:
            1D array of shape (2,) with target - agent displacement.
        """
        return observation["target"] - observation["agent"]
