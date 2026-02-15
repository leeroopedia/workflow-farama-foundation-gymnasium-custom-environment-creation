#!/usr/bin/env python3
"""Validate a custom Gymnasium environment.

Runs Gymnasium's built-in check_env and additional manual tests
to ensure the environment conforms to the API specification.

Usage:
    python scripts/validate_environment.py
    python scripts/validate_environment.py --size 10 --steps 500
    python scripts/validate_environment.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environments.grid_world import GridWorldEnv
from src.validation.checker import validate_environment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--size", type=int, default=5, help="Grid size (default: 5)")
    parser.add_argument("--steps", type=int, default=200, help="Number of random steps to test (default: 200)")
    args = parser.parse_args()

    logger.info("Creating GridWorldEnv(size=%d) for validation...", args.size)
    env = GridWorldEnv(size=args.size)

    results = validate_environment(env, n_steps=args.steps, skip_render_check=True)

    logger.info("Validation results:")
    for key, value in results.items():
        logger.info("  %s: %s", key, value)

    env.close()

    if results["check_env_passed"] and results["step_test_passed"]:
        logger.info("All checks passed. Environment is valid.")
    else:
        logger.error("Some checks failed. Review the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
