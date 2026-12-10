"""Loader for the hand-transcribed literature dataset (data/literature_lc50.csv)."""
from __future__ import annotations
import pathlib
import pandas as pd

DEFAULT_PATH = pathlib.Path(__file__).resolve().parents[2] / "data" / "literature_lc50.csv"


def load_literature(path=DEFAULT_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def conventional_2h(df: pd.DataFrame, route=None) -> pd.DataFrame:
    """Pressureless, 2 h series: the only (T)-scan in the literature with a fixed hold time."""
    m = (df.consolidation == "conventional") & (df.hold_time_h == 2)
    if route:
        m &= df.route.str.startswith(route)
    return df[m].sort_values("temperature_C")
