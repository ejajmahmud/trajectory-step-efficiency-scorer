"""Trajectory Step Efficiency Scorer: evaluates agent trajectories for waste and optimal-path efficiency."""
from .core import (
    EfficiencyFinding,
    TrajectoryEfficiencyReport,
    TrajectoryPolicy,
    TrajectoryStep,
    TrajectoryValidationError,
    canonicalize_args,
    score_trajectory,
    steps_from_dicts,
)

__version__ = "0.1.0"
__all__ = [
    "EfficiencyFinding",
    "TrajectoryEfficiencyReport",
    "TrajectoryPolicy",
    "TrajectoryStep",
    "TrajectoryValidationError",
    "canonicalize_args",
    "score_trajectory",
    "steps_from_dicts",
]
