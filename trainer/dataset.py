"""Load samples from SQLite, build supervised dataset for time-to-10%.

Strategy:
- Segment continuous Discharging runs (gap > 5min OR status change = new session).
- For each row in a session, target = real observed minutes until level <= 10
  within the same session. Rows that never reach 10% are dropped.
- Adds rolling window features (mean/std/slope of power_uw, level, cpu_pct).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import sqlite3
from pathlib import Path

SESSION_GAP_S = 300  # 5 min gap => new session
TARGET_LEVEL = 10
WINDOWS_MIN = (5, 15, 30)


def load_raw(db_path: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as c:
        df = pd.read_sql_query("SELECT * FROM samples ORDER BY ts", c)
    return df


def label_sessions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    is_disch = df["status"] == "Discharging"
    gap = df["ts"].diff().fillna(0) > SESSION_GAP_S
    boundary = (~is_disch) | gap | (is_disch & ~is_disch.shift(fill_value=False))
    df["session"] = boundary.cumsum()
    df = df[is_disch].copy()
    return df


def compute_target(df: pd.DataFrame) -> pd.DataFrame:
    """Per session, find first ts where level <= TARGET_LEVEL; target = (t_hit - t) / 60."""
    out = []
    for _, g in df.groupby("session", sort=False):
        g = g.sort_values("ts").reset_index(drop=True)
        hit = g.index[g["level"] <= TARGET_LEVEL]
        if len(hit) == 0:
            continue
        t_hit = g.loc[hit[0], "ts"]
        g = g.loc[: hit[0]].copy()
        g["minutes_to_10"] = (t_hit - g["ts"]) / 60.0
        out.append(g)
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


def add_window_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["session", "ts"]).copy()
    # Sample period ~30s; window in samples = minutes * 2.
    for w_min in WINDOWS_MIN:
        n = max(2, w_min * 2)
        for col in ("power_uw", "level", "cpu_pct", "brightness_pct"):
            g = df.groupby("session")[col]
            df[f"{col}_mean_{w_min}m"] = g.transform(lambda s: s.rolling(n, min_periods=2).mean())
            df[f"{col}_std_{w_min}m"]  = g.transform(lambda s: s.rolling(n, min_periods=2).std())
        # slope of level over window (% per minute, robust signed rate)
        df[f"level_slope_{w_min}m"] = df.groupby("session")["level"].transform(
            lambda s: s.diff(n).div(w_min)
        )
    return df


def add_cyclic(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    h = df["hour"] + df["minute"] / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * h / 24)
    df["hour_cos"] = np.cos(2 * np.pi * h / 24)
    df["dow_sin"]  = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"]  = np.cos(2 * np.pi * df["dow"] / 7)
    return df


FEATURES = [
    "level", "power_uw", "voltage_uv", "energy_uwh",
    "cpu_pct", "cpu_temp_c", "mem_used_pct", "load_1", "brightness_pct", "on_ac",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]
for _w in WINDOWS_MIN:
    for _c in ("power_uw", "level", "cpu_pct", "brightness_pct"):
        FEATURES += [f"{_c}_mean_{_w}m", f"{_c}_std_{_w}m"]
    FEATURES.append(f"level_slope_{_w}m")


def build(db_path: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    raw = load_raw(db_path)
    if raw.empty:
        raise SystemExit("empty samples table")
    sess = label_sessions(raw)
    tgt  = compute_target(sess)
    if tgt.empty:
        raise SystemExit("no sessions reached target level; collect more data")
    tgt  = add_window_features(tgt)
    tgt  = add_cyclic(tgt)
    tgt  = tgt.dropna(subset=FEATURES + ["minutes_to_10"])
    X = tgt[FEATURES]
    y = tgt["minutes_to_10"]
    ts = tgt["ts"]
    return X, y, ts


if __name__ == "__main__":
    import sys
    db = sys.argv[1] if len(sys.argv) > 1 else "/var/lib/bookos-ai/battery.db"
    X, y, _ = build(db)
    print(f"rows={len(X)} features={X.shape[1]}")
    print(y.describe())
