"""Utilities for designing observation and action spaces.

Provides a helper class that simplifies creating and inspecting
Gymnasium spaces during the environment design phase.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from gymnasium import spaces


class SpaceDesigner:
    """Helper for creating and inspecting Gymnasium spaces.

    Wraps the common space constructors with descriptive factory methods
    and provides utilities for inspecting space properties.

    Example:
        >>> designer = SpaceDesigner()
        >>> obs_space = designer.create_dict_space({
        ...     "position": designer.create_box_space(low=0, high=10, shape=(2,)),
        ...     "velocity": designer.create_box_space(low=-1, high=1, shape=(2,)),
        ... })
        >>> act_space = designer.create_discrete_space(n=4)
    """

    @staticmethod
    def create_box_space(
        low: float | np.ndarray,
        high: float | np.ndarray,
        shape: tuple[int, ...] | None = None,
        dtype: type = np.float32,
    ) -> spaces.Box:
        """Create a Box space for continuous values.

        Args:
            low: Lower bound (scalar or array).
            high: Upper bound (scalar or array).
            shape: Dimensionality of the space.
            dtype: Data type (default float32).

        Returns:
            A Gymnasium Box space.
        """
        return spaces.Box(low=low, high=high, shape=shape, dtype=dtype)

    @staticmethod
    def create_discrete_space(n: int, start: int = 0) -> spaces.Discrete:
        """Create a Discrete space for integer-valued actions/observations.

        Args:
            n: Number of elements in the space.
            start: Smallest element (default 0).

        Returns:
            A Gymnasium Discrete space.
        """
        return spaces.Discrete(n=n, start=start)

    @staticmethod
    def create_dict_space(
        subspaces: dict[str, spaces.Space],
    ) -> spaces.Dict:
        """Create a Dict space combining multiple named sub-spaces.

        Args:
            subspaces: Mapping from names to Space objects.

        Returns:
            A Gymnasium Dict space.
        """
        return spaces.Dict(subspaces)

    @staticmethod
    def create_multidiscrete_space(
        nvec: Sequence[int],
    ) -> spaces.MultiDiscrete:
        """Create a MultiDiscrete space.

        Args:
            nvec: Number of elements for each dimension.

        Returns:
            A Gymnasium MultiDiscrete space.
        """
        return spaces.MultiDiscrete(np.array(nvec))

    @staticmethod
    def create_multibinary_space(n: int | Sequence[int]) -> spaces.MultiBinary:
        """Create a MultiBinary space.

        Args:
            n: Number of binary elements (or shape).

        Returns:
            A Gymnasium MultiBinary space.
        """
        return spaces.MultiBinary(n)

    @staticmethod
    def describe_space(space: spaces.Space) -> dict[str, Any]:
        """Return a human-readable description of a space.

        Args:
            space: Any Gymnasium space.

        Returns:
            Dictionary with space type, shape, bounds, and sample.
        """
        info: dict[str, Any] = {
            "type": type(space).__name__,
            "shape": space.shape if hasattr(space, "shape") else None,
            "sample": space.sample(),
        }

        if isinstance(space, spaces.Box):
            info["low"] = space.low
            info["high"] = space.high
            info["dtype"] = str(space.dtype)
        elif isinstance(space, spaces.Discrete):
            info["n"] = int(space.n)
            info["start"] = int(space.start)
        elif isinstance(space, spaces.Dict):
            info["subspaces"] = {
                k: SpaceDesigner.describe_space(v) for k, v in space.spaces.items()
            }

        return info
