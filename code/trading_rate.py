"""
Trading rate estimation via exponentially-weighted counters.

    - estimate_trading_rate: pure function that takes a trades dataframe and
      returns it with running mu and mu_tilde columns appended.
    - TradingRateEstimator: stateful class for streaming use, exposing the
      same algorithm trade-by-trade.

Time arithmetic is done in seconds-since-epoch internally, so the input
'time' column may be either a Python datetime/Timestamp or a numpy
datetime64. Kappas are specified in inverse seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import pandas as pd


@dataclass
class TradingRateEstimator:
    """Estimator of mu(t) and mu_tilde(t) for a single stream.

    Parameters
    ----------
    kappa : float
        Decay rate of the jumpy counter, in 1/sec. With 1/kappa = 60s the
        counter has a 60-second memory.
    kappa_tilde : float
        Decay rate of the smooth counter, in 1/sec. Must satisfy
        kappa_tilde <= kappa. The limiting case kappa_tilde == kappa is
        handled with a special formula (see _smooth_factor below).
    mu_init : float
        Initial value of mu at t0, typically the prior-day average rate
        in shares/sec.
    mu_tilde_init : float
        Initial value of mu_tilde at t0. If None, defaults to mu_init.
    t0 : float
        Initial timestamp in seconds-since-epoch. Trades arriving before
        t0 will produce a negative time delta and are rejected.

    Notes
    -----
    The estimator maintains three scalars: mu_last, mu_tilde_last, t_last.
    Each trade triggers an O(1) update; querying at a non-trade time is
    also O(1) via decay-only.
    """

    kappa: float
    kappa_tilde: float
    mu_init: float
    t0: float
    mu_tilde_init: Optional[float] = None

    def __post_init__(self) -> None:
        if self.kappa <= 0:
            raise ValueError(f"kappa must be positive, got {self.kappa}")
        if self.kappa_tilde <= 0:
            raise ValueError(f"kappa_tilde must be positive, got {self.kappa_tilde}")
        if self.kappa_tilde > self.kappa + 1e-15:
            raise ValueError(
                f"kappa_tilde ({self.kappa_tilde}) must be <= kappa ({self.kappa})"
            )
        self.mu_last: float = float(self.mu_init)
        self.mu_tilde_last: float = float(
            self.mu_init if self.mu_tilde_init is None else self.mu_tilde_init
        )
        self.t_last: float = float(self.t0)


    def _smooth_factor(self, w: float, w_tilde: float) -> float:
        """Compute (kappa_tilde / (kappa - kappa_tilde)) * (w_tilde - w),
        with a stable limit when kappa_tilde -> kappa.

        In the limit kappa_tilde == kappa, both numerator and denominator
        of the prefactor vanish; L'Hopital gives:

            lim_{kt -> k} (kt / (k - kt)) * (e^{-kt dt} - e^{-k dt})
                = kappa * dt * e^{-kappa dt}

        We use that closed form when the two rates are within 1e-12.
        """
        gap = self.kappa - self.kappa_tilde
        if abs(gap) < 1e-12:
            # when two rates so close use l'hopital expansion as described above
            if w <= 0.0:
                return 0.0
            dt = -np.log(w) / self.kappa
            return self.kappa * dt * w
        return (self.kappa_tilde / gap) * (w_tilde - w)

    # on trade arrival update trading rate
    def update(self, t: float, n: float) -> tuple[float, float]:
        """Record a trade of size n at time t (seconds-since-epoch).

        Returns (mu, mu_tilde) sampled at t, AFTER the trade is applied.
        """
        dt = t - self.t_last

        w = float(np.exp(-self.kappa * dt))
        w_tilde = float(np.exp(-self.kappa_tilde * dt))

        # Smooth counter update uses the old mu_last as in project specification
        new_mu_tilde = (
            self._smooth_factor(w, w_tilde) * self.mu_last
            + w_tilde * self.mu_tilde_last
        )
        new_mu = self.kappa * float(n) + w * self.mu_last

        self.mu_tilde_last = new_mu_tilde
        self.mu_last = new_mu
        self.t_last = t
        return new_mu, new_mu_tilde

    # fetch current trading rates without modifying the state; will need for deciding how to route
    def sample(self, t: float) -> tuple[float, float]:
        """Return (mu, mu_tilde) at time t with no trade applied."""
        dt = t - self.t_last

        w = float(np.exp(-self.kappa * dt))
        w_tilde = float(np.exp(-self.kappa_tilde * dt))
        mu = w * self.mu_last
        mu_tilde = (
            self._smooth_factor(w, w_tilde) * self.mu_last
            + w_tilde * self.mu_tilde_last
        )
        return mu, mu_tilde


# data input will likely use date/time-stamp format, we need time in seconds (float)
def _to_seconds(times: pd.Series) -> np.ndarray:
    """Convert a time-like column to float64 seconds-since-epoch."""

    if pd.api.types.is_numeric_dtype(times):
        return times.to_numpy(dtype=np.float64)
    ts = pd.to_datetime(times, errors="raise")
    # Force ns resolution before int conversion (pandas 2.x may default to us/ms/s)
    ts_ns = ts.astype("datetime64[ns]")
    return ts_ns.astype("int64").to_numpy().astype(np.float64) / 1e9


def estimate_trading_rate(
    trades: pd.DataFrame,
    kappa: float,
    kappa_tilde: float,
    mu_init: float,
    mu_tilde_init: Optional[float] = None,
    t0: Optional[Union[float, pd.Timestamp, np.datetime64]] = None,
    time_col: str = "time",
    size_col: str = "size",
    mu_col: str = "mu",
    mu_tilde_col: str = "mu_tilde",
) -> pd.DataFrame:
    """Apply the smooth-counting algorithm to a stream of trades.

    Parameters
    ----------
    trades : pd.DataFrame
        Trade events for a single (date, symbol[, exchange]) stream.
        Must be sorted by `time_col` ascending. Required columns:
        `time_col` and `size_col`.
    kappa, kappa_tilde : float
        Decay rates in 1/sec. Must satisfy kappa_tilde <= kappa.
    mu_init : float
        Initial mu_last at t0, in shares/sec (e.g., prior-day average).
    mu_tilde_init : float, optional
        Initial mu_tilde_last at t0. Defaults to mu_init.
    t0 : timestamp or float, optional
        Reference start time. If None, defaults to 09:30:00 on the date
        of the first trade. May be passed as a pandas Timestamp or as
        seconds-since-epoch.
    time_col, size_col : str
        Column names for the trade time and trade size.
    mu_col, mu_tilde_col : str
        Names for the output columns.

    Returns
    -------
    pd.DataFrame
        A copy of `trades` with two new columns containing mu and mu_tilde
        sampled immediately after each trade.
    """

    if time_col not in trades.columns:
        raise KeyError(f"Column '{time_col}' not found in trades dataframe")
    if size_col not in trades.columns:
        raise KeyError(f"Column '{size_col}' not found in trades dataframe")
    if len(trades) == 0:
        out = trades.copy()
        out[mu_col] = np.array([], dtype=np.float64)
        out[mu_tilde_col] = np.array([], dtype=np.float64)
        return out

    # want to accomodate for different t0 inputs (or none), so handle those here
    if t0 is None:
        first_ts = pd.to_datetime(trades[time_col].iloc[0])
        t0_ts = first_ts.normalize() + pd.Timedelta(hours=9, minutes=30)
        t0_sec = t0_ts.value / 1e9
    elif isinstance(t0, (pd.Timestamp, np.datetime64)):
        t0_sec = pd.Timestamp(t0).value / 1e9
    else:
        t0_sec = float(t0)

    times = _to_seconds(trades[time_col])
    sizes = trades[size_col].to_numpy(dtype=np.float64)

    estimator = TradingRateEstimator(
        kappa=kappa,
        kappa_tilde=kappa_tilde,
        mu_init=mu_init,
        mu_tilde_init=mu_tilde_init,
        t0=t0_sec,
    )

    n = len(times)
    mu_out = np.empty(n, dtype=np.float64)
    mu_tilde_out = np.empty(n, dtype=np.float64)
    for i in range(n):
        mu_i, mu_tilde_i = estimator.update(times[i], sizes[i])
        mu_out[i] = mu_i
        mu_tilde_out[i] = mu_tilde_i

    out = trades.copy()
    out[mu_col] = mu_out
    out[mu_tilde_col] = mu_tilde_out
    return out