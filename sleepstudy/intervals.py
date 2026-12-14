"""Finite-sample residual quantiles, interval scores and personal shrinkage."""

import numpy as np


def radius(errors, level):
    k = int(np.ceil((len(errors) + 1) * level))
    if k > len(errors):
        raise ValueError(f"Insufficient calibration rows: {len(errors)} for level {level}")
    return np.partition(errors, k - 1)[k - 1]


def score(err, rad, level):
    return 2 * rad + 2 / (1 - level) * np.maximum(err - rad, 0)


def shrink_radius(local, global_r, level, tau=10):
    """Shrink a finite personal conformal radius toward the population radius."""
    if tau <= 0:
        raise ValueError("tau must be positive")
    n = len(local)
    if np.ceil((n + 1) * level) > n:
        return global_r
    return (n * radius(local, level) + tau * global_r) / (n + tau)
