"""Physics baseline: minutes-to-10% from energy and power.

Uses energy_now (uWh) when available, else falls back to level / rate.
Provides a residual target so ML only learns the *correction*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_LEVEL = 10
EPS = 1e-6


def baseline_minutes(df: pd.DataFrame, design_energy_uwh: float | None = None) -> np.ndarray:
    """Estimate minutes-to-10% per row from instantaneous power.

    energy_uwh is current charge content. At TARGET_LEVEL, remaining usable
    energy is roughly: energy_uwh * (1 - TARGET_LEVEL/level). Time = energy/power.
    Falls back to level-only heuristic if energy or power missing.
    """
    level = df["level"].to_numpy(dtype=float)
    power = df["power_uw"].to_numpy(dtype=float)
    energy = df["energy_uwh"].to_numpy(dtype=float)

    usable = energy * np.clip(1.0 - TARGET_LEVEL / np.clip(level, 1, 100), 0, 1)
    minutes = (usable / np.clip(power, EPS, None)) * 60.0  # uWh / uW = h

    # Fallback when energy/power unusable: assume linear 1%/min worst case.
    bad = ~np.isfinite(minutes) | (minutes <= 0) | (power < 1000)
    fallback = np.clip(level - TARGET_LEVEL, 0, None) * 1.0
    minutes = np.where(bad, fallback, minutes)
    return np.clip(minutes, 0, 24 * 60)


def residual_target(y_true: pd.Series, y_phys: np.ndarray) -> np.ndarray:
    return y_true.to_numpy(dtype=float) - y_phys
