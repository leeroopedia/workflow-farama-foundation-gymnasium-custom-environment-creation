"""GridWorld custom environment implementation.

A 2D grid navigation environment where an agent must reach a randomly
placed target. Demonstrates all key aspects of building a custom
Gymnasium environment: space definitions, reset/step logic, rendering,
and proper RNG seeding.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Optional

import numpy as np
import pygame

import gymnasium as gym
from gymnasium import spaces


class Actions(IntEnum):
    """Available movement actions in the GridWorld."""

    RIGHT = 0
    UP = 1
    LEFT = 2
    DOWN = 3


class GridWorldEnv(gym.Env):
    """A simple grid-based navigation environment.

    The agent spawns at a random position on an NxN grid and must navigate
    to a randomly placed target. The episode ends when the agent reaches
    the target.

    Observation Space:
        Dict with two keys:
        - "agent": Box(0, size-1, shape=(2,), dtype=int) - agent [row, col]
        - "target": Box(0, size-1, shape=(2,), dtype=int) - target [row, col]

    Action Space:
        Discrete(4) - right (0), up (1), left (2), down (3)

    Reward:
        +1 when agent reaches the target, 0 otherwise (sparse binary).

    Args:
        render_mode: One of "human", "rgb_array", or None.
        size: Side length of the square grid (default 5).

    Example:
        >>> env = GridWorldEnv(size=5)
        >>> obs, info = env.reset(seed=42)
        >>> obs, reward, terminated, truncated, info = env.step(Actions.RIGHT)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode: Optional[str] = None, size: int = 5) -> None:
        self.size = size
        self.window_size = 512

        # Observation space: agent and target positions on the grid
        self.observation_space = spaces.Dict(
            {
                "agent": spaces.Box(0, size - 1, shape=(2,), dtype=int),
                "target": spaces.Box(0, size - 1, shape=(2,), dtype=int),
            }
        )

        # Action space: 4 discrete movement directions
        self.action_space = spaces.Discrete(4)

        # Internal position tracking (initialized in reset)
        self._agent_location = np.array([-1, -1], dtype=int)
        self._target_location = np.array([-1, -1], dtype=int)

        # Maps action indices to [row, col] direction vectors
        self._action_to_direction = {
            Actions.RIGHT: np.array([0, 1]),
            Actions.UP: np.array([-1, 0]),
            Actions.LEFT: np.array([0, -1]),
            Actions.DOWN: np.array([1, 0]),
        }

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        # PyGame rendering resources (lazy-initialized)
        self.window = None
        self.clock = None

    def _get_obs(self) -> dict[str, np.ndarray]:
        """Build the observation dict from internal state."""
        return {"agent": self._agent_location, "target": self._target_location}

    def _get_info(self) -> dict[str, Any]:
        """Build auxiliary info (Manhattan distance to target)."""
        return {
            "distance": np.linalg.norm(
                self._agent_location - self._target_location, ord=1
            )
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Reset the environment to a random initial state.

        Args:
            seed: Seed for the random number generator.
            options: Additional reset options (unused).

        Returns:
            Tuple of (observation, info).
        """
        # Seed the RNG via the parent class
        super().reset(seed=seed)

        # Place agent randomly on the grid
        self._agent_location = self.np_random.integers(0, self.size, size=2, dtype=int)

        # Place target randomly, ensuring it differs from agent
        self._target_location = self._agent_location.copy()
        while np.array_equal(self._target_location, self._agent_location):
            self._target_location = self.np_random.integers(
                0, self.size, size=2, dtype=int
            )

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Execute one environment step.

        Args:
            action: Integer action (0=right, 1=up, 2=left, 3=down).

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        direction = self._action_to_direction[action]

        # Move agent, clipping to stay within grid bounds
        self._agent_location = np.clip(
            self._agent_location + direction, 0, self.size - 1
        )

        # Check termination: agent reached target
        terminated = bool(np.array_equal(self._agent_location, self._target_location))
        reward = 1.0 if terminated else 0.0
        truncated = False

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        """Render the current environment state."""
        if self.render_mode == "rgb_array":
            return self._render_frame()
        return None

    def _render_frame(self) -> np.ndarray | None:
        """Render a single frame using PyGame."""
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(
                (self.window_size, self.window_size)
            )
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        pix_square_size = self.window_size / self.size

        # Draw the target (red square)
        pygame.draw.rect(
            canvas,
            (255, 0, 0),
            pygame.Rect(
                pix_square_size * self._target_location[::-1],
                (pix_square_size, pix_square_size),
            ),
        )

        # Draw the agent (blue circle)
        pygame.draw.circle(
            canvas,
            (0, 0, 255),
            (self._agent_location[::-1] + 0.5) * pix_square_size,
            pix_square_size / 3,
        )

        # Draw gridlines
        for x in range(self.size + 1):
            pygame.draw.line(
                canvas,
                0,
                (0, pix_square_size * x),
                (self.window_size, pix_square_size * x),
                width=3,
            )
            pygame.draw.line(
                canvas,
                0,
                (pix_square_size * x, 0),
                (pix_square_size * x, self.window_size),
                width=3,
            )

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
            return None
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self) -> None:
        """Clean up PyGame resources."""
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
