"""
Calibration helpers for trading rate initialization.

This module computes average trading rates from a set of historical trading
days. These averages are used as initialization values (mu_init, mu_tilde_init)
for the online trading rate estimator on the next trading day.

The convention follows the project specification: rates are reported in
shares/sec, computed as total shares traded divided by the regular-session
length (6.5 hr = 23,400 sec) per day.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Union

import pandas as pd

# Regular trading session length in seconds (09:30 - 16:00 ET = 6.5 hr).
SESSION_SECONDS: int = 23_400


def _load_one_day(path: Union[str, Path]) -> pd.DataFrame:
    """Load a single trade-events parquet file and normalize the time column.

    The parquet schema stores `date` as object/string and `time` as
    datetime64[ns]. To get a proper full datetime, we combine them.

    Returns
    -------
    pd.DataFrame
        Trades with columns: date, sym, time (full datetime), price, size, exch.
    """
    df = pd.read_parquet(path)
    df["time"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        format="mixed",
    )
    return df


def compute_init_rates(
    parquet_paths: Iterable[Union[str, Path]],
    session_seconds: int = SESSION_SECONDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute average trading rates from a set of historical days.

    The input is a list of parquet files, each containing trade events for
    one trading day across multiple symbols and exchanges. The function
    aggregates total shares traded and divides by the total session time
    (n_days * session_seconds) to produce a rate in shares/sec.

    Parameters
    ----------
    parquet_paths : iterable of str or Path
        Paths to the per-day parquet files (e.g. trdexch_20250401.pqt, ...).
    session_seconds : int, default 23400
        Length of the regular trading session in seconds. Default is 6.5 hr.

    Returns
    -------
    market_rates : pd.DataFrame
        Columns: sym, mu_bar (shares/sec). One row per symbol.
    exchange_rates : pd.DataFrame
        Columns: sym, exch, mu_bar (shares/sec). One row per (sym, exch) pair.
    """
    paths = list(parquet_paths)
    if len(paths) == 0:
        raise ValueError("parquet_paths must contain at least one file")

    frames = [_load_one_day(p) for p in paths]
    all_trades = pd.concat(frames, ignore_index=True)

    n_days = len(paths)
    total_seconds = n_days * session_seconds

    # whole-market rates: aggregate across all exchanges
    market = (
        all_trades.groupby("sym", as_index=False)["size"]
        .sum()
        .rename(columns={"size": "total_shares"})
    )
    market["mu_bar"] = market["total_shares"] / total_seconds

    # per-exchange rates: aggregate within each (sym, exch) pair
    exch = (
        all_trades.groupby(["sym", "exch"], as_index=False)["size"]
        .sum()
        .rename(columns={"size": "total_shares"})
    )
    exch["mu_bar"] = exch["total_shares"] / total_seconds

    return market[["sym", "mu_bar"]], exch[["sym", "exch", "mu_bar"]]