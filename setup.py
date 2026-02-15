"""Package setup for custom Gymnasium environment workflow."""

from setuptools import setup, find_packages

setup(
    name="gymnasium-custom-env-workflow",
    version="0.1.0",
    description="Workflow for designing, implementing, registering, and validating custom Gymnasium RL environments",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "gymnasium>=1.0.0",
        "numpy>=1.24.0",
        "pygame>=2.1.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pyyaml>=6.0",
        ],
    },
)
