"""Calibration utilities for the price and execution components."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True, slots=True)
class PriceCalibration:
    mu: float
    sigma: float
    observations: int
    elapsed_time: float


@dataclass(frozen=True, slots=True)
class IntensityCalibration:
    A: float
    k: float
    observations: int
    fills: int
    log_likelihood: float
    converged: bool


def calibrate_price(
    prices: np.ndarray | pd.Series | list[float],
    times: np.ndarray | pd.Series | list[float],
) -> PriceCalibration:
    """MLE for arithmetic Brownian motion from irregular observations.

    ``times`` must be numeric and expressed in the desired model time unit.
    """

    price = np.asarray(prices, dtype=float)
    time = np.asarray(times, dtype=float)
    if price.ndim != 1 or time.ndim != 1 or len(price) != len(time) or len(price) < 2:
        raise ValueError("prices and times must be one-dimensional arrays of equal length >= 2")
    if not np.all(np.isfinite(price)) or not np.all(np.isfinite(time)):
        raise ValueError("prices and times must be finite")
    dt = np.diff(time)
    if np.any(dt <= 0):
        raise ValueError("times must be strictly increasing")
    changes = np.diff(price)
    elapsed = float(time[-1] - time[0])
    mu = float(np.sum(changes) / elapsed)
    residuals = changes - mu * dt
    sigma = float(np.sqrt(np.sum(residuals**2 / dt) / len(dt)))
    return PriceCalibration(mu=mu, sigma=sigma, observations=len(price), elapsed_time=elapsed)


def calibrate_intensity(
    distances: np.ndarray | pd.Series | list[float],
    exposures: np.ndarray | pd.Series | list[float],
    fills: np.ndarray | pd.Series | list[int],
) -> IntensityCalibration:
    """Poisson MLE of ``lambda(delta) = A exp(-k delta)``.

    Each row is an interval during which a quote at ``distance`` was exposed
    for ``exposure`` time units and received ``fills`` executions.
    """

    distance = np.asarray(distances, dtype=float)
    exposure = np.asarray(exposures, dtype=float)
    count = np.asarray(fills, dtype=float)
    if distance.ndim != 1 or exposure.ndim != 1 or count.ndim != 1:
        raise ValueError("calibration inputs must be one-dimensional")
    if not (len(distance) == len(exposure) == len(count)) or len(distance) < 2:
        raise ValueError("calibration inputs must have equal length >= 2")
    if not np.all(np.isfinite(distance)) or not np.all(np.isfinite(exposure)):
        raise ValueError("distance and exposure must be finite")
    if np.any(distance < 0) or np.any(exposure <= 0):
        raise ValueError("distances must be non-negative and exposures strictly positive")
    if np.any(count < 0) or np.any(count != np.floor(count)) or not np.all(np.isfinite(count)):
        raise ValueError("fills must contain finite non-negative integers")
    if float(np.sum(count)) == 0:
        raise ValueError("at least one fill is required")
    if np.ptp(distance) == 0:
        raise ValueError("at least two distinct distances are required to identify k")

    total_rate = float(np.sum(count) / np.sum(exposure))

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        log_A, log_k = theta
        k = np.exp(log_k)
        log_rate = log_A - k * distance
        expected = exposure * np.exp(np.clip(log_rate, -745.0, 700.0))
        negative_ll = float(np.sum(expected - count * log_rate))
        error = expected - count
        gradient = np.array([np.sum(error), np.sum(error * (-k * distance))])
        return negative_ll, gradient

    result = minimize(
        lambda x: objective(x)[0],
        x0=np.log([max(total_rate, 1e-12), 1.0 / max(np.mean(distance), 1e-6)]),
        jac=lambda x: objective(x)[1],
        method="L-BFGS-B",
        bounds=[(-30.0, 30.0), (-20.0, 20.0)],
    )
    log_A, log_k = result.x
    negative_ll, _ = objective(result.x)
    return IntensityCalibration(
        A=float(np.exp(log_A)),
        k=float(np.exp(log_k)),
        observations=len(distance),
        fills=int(np.sum(count)),
        log_likelihood=-negative_ll,
        converged=bool(result.success),
    )


def seconds_from_timestamps(values: pd.Series) -> np.ndarray:
    """Convert numeric or datetime timestamps to elapsed seconds."""

    if pd.api.types.is_numeric_dtype(values):
        numeric = values.to_numpy(dtype=float)
        return numeric - numeric[0]
    parsed = pd.to_datetime(values, utc=True, errors="raise")
    return (parsed - parsed.iloc[0]).dt.total_seconds().to_numpy(dtype=float)
