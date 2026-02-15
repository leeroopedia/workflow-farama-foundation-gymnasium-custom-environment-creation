# Gymnasium Custom Environment Creation

> End-to-end workflow for designing, implementing, registering, and validating custom reinforcement learning environments using the Gymnasium API.

## Overview

### What is this?

This project provides a structured workflow for creating custom RL environments that conform to the [Gymnasium](https://gymnasium.farama.org/) API specification. It walks through the complete lifecycle — from conceptual design (choosing observation and action spaces) through implementation (subclassing `gymnasium.Env`), registration (making the environment available via `gym.make`), validation (using the built-in environment checker), and enhancement with wrappers.

### Why use this?

Building a custom RL environment requires following specific API contracts that Gymnasium enforces. Getting any part wrong — space definitions, return types, seeding behavior, termination signals — leads to subtle bugs that are hard to diagnose. This workflow provides a reference implementation and validation tools so you can focus on your environment's logic rather than API plumbing.

### When to use this?

Use this workflow when you need to:

- Model a custom problem domain (robotics, games, optimization, resource management) as an RL environment
- Create a simplified version of a complex simulator for research
- Integrate an existing simulator with the Gymnasium API for compatibility with standard RL libraries (Stable-Baselines3, CleanRL, RLlib)

**Example use cases:**
- Building a grid-based navigation environment for path-planning research
- Wrapping a physics simulator as a Gymnasium environment
- Creating a simplified trading environment for RL-based portfolio optimization
- Prototyping a new RL benchmark with custom dynamics and reward structures

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-farama-foundation-gymnasium-custom-environment-creation.git
cd workflow-farama-foundation-gymnasium-custom-environment-creation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full workflow (register, validate, and run episodes)
python scripts/create_environment.py --validate

# Run just validation
python scripts/validate_environment.py

# Demonstrate wrapper application
python scripts/apply_wrappers.py
```

---

## Project Structure

```
workflow-farama-foundation-gymnasium-custom-environment-creation/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   └── environment.yaml          # Default environment parameters
├── src/
│   ├── __init__.py
│   ├── environments/
│   │   ├── __init__.py
│   │   └── grid_world.py         # GridWorldEnv implementation (Steps 1-2)
│   ├── spaces/
│   │   ├── __init__.py
│   │   └── designer.py           # Space design utilities (Step 1)
│   ├── validation/
│   │   ├── __init__.py
│   │   └── checker.py            # Validation runner (Step 4)
│   └── wrappers/
│       ├── __init__.py
│       └── relative_position.py  # Custom wrapper example (Step 5)
├── scripts/
│   ├── create_environment.py     # Main entry point: full workflow
│   ├── validate_environment.py   # Standalone validation
│   └── apply_wrappers.py         # Wrapper demonstrations
├── examples/
│   ├── quickstart.py             # Minimal end-to-end example
│   └── custom_reward_env.py      # Extending the base environment
├── tests/
│   ├── __init__.py
│   └── test_grid_world.py        # Pytest test suite
└── .gitignore
```

**Why this structure?** Custom environment development involves distinct concerns — space design, environment logic, registration, validation, and wrapper composition — that map naturally to separate modules. The `src/` layout groups these by responsibility, while `scripts/` provides clear entry points for each workflow step. The `examples/` directory shows how to extend the base patterns for new use cases.

---

## Configuration

Environment parameters are set via command-line arguments or the config file at `config/environment.yaml`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `size` | Side length of the square grid | `5` |
| `max_episode_steps` | Maximum steps before truncation (via TimeLimit wrapper) | `300` |
| `render_mode` | Rendering mode: `null`, `"human"`, or `"rgb_array"` | `null` |

---

## Detailed Usage

### Workflow Steps

The workflow follows five sequential steps that mirror the standard process for creating any Gymnasium environment:

#### Step 1: Environment Design

Define the observation space, action space, reward structure, and termination conditions. The `SpaceDesigner` utility in `src/spaces/designer.py` helps explore available space types:

```python
from src.spaces.designer import SpaceDesigner

designer = SpaceDesigner()

# Design observation space
obs_space = designer.create_dict_space({
    "agent": designer.create_box_space(low=0, high=4, shape=(2,), dtype=int),
    "target": designer.create_box_space(low=0, high=4, shape=(2,), dtype=int),
})

# Design action space
act_space = designer.create_discrete_space(n=4)

# Inspect the spaces
print(designer.describe_space(obs_space))
```

#### Step 2: Environment Implementation

Subclass `gymnasium.Env` and implement `__init__`, `reset`, `step`, and optionally `render`/`close`. See `src/environments/grid_world.py` for the complete reference implementation.

Key requirements:
- Set `self.observation_space` and `self.action_space` in `__init__`
- Call `super().reset(seed=seed)` as the first line of `reset()`
- Use `self.np_random` for all randomness
- Return `(obs, info)` from `reset()` and `(obs, reward, terminated, truncated, info)` from `step()`

#### Step 3: Environment Registration

Register the environment so it can be created with `gym.make`:

```python
import gymnasium as gym

gym.register(
    id="custom/GridWorld-v0",
    entry_point="src.environments.grid_world:GridWorldEnv",
    max_episode_steps=300,
)

env = gym.make("custom/GridWorld-v0", size=10)
```

#### Step 4: Environment Validation

Run Gymnasium's built-in checker plus additional tests:

```bash
python scripts/validate_environment.py --size 5 --steps 500
```

Or programmatically:

```python
from src.validation.checker import validate_environment
from src.environments.grid_world import GridWorldEnv

env = GridWorldEnv(size=5)
results = validate_environment(env, n_steps=200)
print(results)
```

#### Step 5: Wrapper Application

Apply wrappers to modify behavior without changing the core environment:

```python
import gymnasium as gym
from gymnasium.wrappers import FlattenObservation, TimeLimit

env = gym.make("custom/GridWorld-v0")

# Flatten Dict observations to a 1D array (useful for neural network policies)
env = FlattenObservation(env)

# Or use the custom relative-position wrapper
from src.wrappers.relative_position import RelativePositionWrapper
env = RelativePositionWrapper(gym.make("custom/GridWorld-v0"))
```

```bash
python scripts/apply_wrappers.py --wrapper all
```

### Advanced Options

All scripts support `--help`:

```bash
python scripts/create_environment.py --help
python scripts/create_environment.py --size 10 --max-steps 500 --episodes 20 --validate
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Syntax Check

```bash
python -m py_compile src/environments/grid_world.py
python -m py_compile src/validation/checker.py
python -m py_compile scripts/create_environment.py
```

---

## References

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Create Custom Environment Guide](https://gymnasium.farama.org/introduction/create_custom_env/)
- [Environment Creation Tutorial](https://gymnasium.farama.org/tutorials/gymnasium_basics/environment_creation/)
- [Gymnasium API Reference](https://gymnasium.farama.org/api/env/)
- [Gymnasium Source Repository](https://github.com/Farama-Foundation/Gymnasium)

---

## License

MIT
