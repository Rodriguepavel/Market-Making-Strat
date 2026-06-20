"""Exact and approximate solutions of the GLFT market-making model.

The notation follows Guéant, Lehalle and Fernandez-Tapia (2013),
"Dealing with the Inventory Risk: A solution to the market making problem".
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ModelParameters:
    """Parameters expressed in one consistent price and time unit.

    ``sigma`` is in price / sqrt(time), ``A`` in 1 / time, ``k`` and
    ``gamma`` in 1 / price, ``mu`` in price / time, and ``xi`` in price.
    Inventory is measured in units of the constant order size.
    """

    sigma: float
    A: float
    k: float
    gamma: float
    Q: int
    horizon: float
    mu: float = 0.0
    xi: float = 0.0

    def __post_init__(self) -> None:
        finite = (self.sigma, self.A, self.k, self.gamma, self.horizon, self.mu, self.xi)
        if not all(np.isfinite(value) for value in finite):
            raise ValueError("all parameters must be finite")
        if self.sigma < 0:
            raise ValueError("sigma must be non-negative")
        if self.A <= 0 or self.k <= 0 or self.gamma <= 0:
            raise ValueError("A, k and gamma must be strictly positive")
        if not isinstance(self.Q, int) or isinstance(self.Q, bool) or self.Q < 1:
            raise ValueError("Q must be a positive integer")
        if self.horizon <= 0:
            raise ValueError("horizon must be strictly positive")
        if self.xi < 0:
            raise ValueError("xi must be non-negative")

    @property
    def alpha(self) -> float:
        return 0.5 * self.k * self.gamma * self.sigma**2

    @property
    def beta(self) -> float:
        return self.k * self.mu

    @property
    def eta(self) -> float:
        exponent = -(1.0 + self.k / self.gamma) * np.log1p(self.gamma / self.k)
        return self.A * float(np.exp(exponent))

    @property
    def quote_constant(self) -> float:
        return np.log1p(self.gamma / self.k) / self.gamma + 0.5 * self.xi


@dataclass(frozen=True, slots=True)
class Quote:
    """Optimal distances and absolute prices for one state."""

    time: float | None
    inventory: int
    mid_price: float
    bid_distance: float | None
    ask_distance: float | None
    bid_price: float | None
    ask_price: float | None

    @property
    def spread(self) -> float | None:
        if self.bid_distance is None or self.ask_distance is None:
            return None
        return self.bid_distance + self.ask_distance


class GLFTModel:
    """Finite-horizon GLFT solver with inventory bounds.

    The tridiagonal system is diagonalized once. Value-vector calculations
    are shifted by the lowest eigenvalue; this common factor cancels from all
    quote ratios and keeps long-horizon calculations numerically stable.
    """

    def __init__(self, parameters: ModelParameters):
        self.params = parameters

    @cached_property
    def inventories(self) -> NDArray[np.int64]:
        return np.arange(-self.params.Q, self.params.Q + 1, dtype=np.int64)

    @cached_property
    def matrix(self) -> FloatArray:
        p = self.params
        q = self.inventories.astype(float)
        diagonal = p.alpha * q**2 - p.beta * q
        coupling = -p.eta * np.exp(-0.5 * p.k * p.xi)
        matrix = np.diag(diagonal)
        indices = np.arange(len(q) - 1)
        matrix[indices, indices + 1] = coupling
        matrix[indices + 1, indices] = coupling
        return matrix

    @cached_property
    def eigensystem(self) -> tuple[FloatArray, FloatArray]:
        values, vectors = eigh(self.matrix, check_finite=True)
        return values, vectors

    @cached_property
    def terminal_vector(self) -> FloatArray:
        q = self.inventories.astype(float)
        return np.exp(-0.5 * self.params.k * self.params.xi * q**2)

    def _check_time(self, time: float) -> float:
        if not np.isfinite(time) or time < 0 or time > self.params.horizon:
            raise ValueError(f"time must be in [0, {self.params.horizon}]")
        return float(time)

    def _index(self, inventory: int) -> int:
        if not isinstance(inventory, (int, np.integer)) or isinstance(inventory, bool):
            raise TypeError("inventory must be an integer")
        if abs(inventory) > self.params.Q:
            raise ValueError(f"inventory must be in [-{self.params.Q}, {self.params.Q}]")
        return int(inventory) + self.params.Q

    def log_value_vector(self, time: float) -> FloatArray:
        """Return ``log(v_q(t))`` from Propositions 2, 4 and 5."""

        time = self._check_time(time)
        tau = self.params.horizon - time
        eigenvalues, eigenvectors = self.eigensystem
        lowest = eigenvalues[0]
        coefficients = eigenvectors.T @ self.terminal_vector
        weights = np.exp(-(eigenvalues - lowest) * tau) * coefficients
        scaled = eigenvectors @ weights
        tolerance = 1e-13 * max(1.0, float(np.max(np.abs(scaled))))
        if np.any(scaled < -tolerance):
            raise ArithmeticError("spectral reconstruction produced a negative value vector")
        scaled = np.maximum(scaled, np.finfo(float).tiny)
        return np.log(scaled) - lowest * tau

    def value_vector(self, time: float) -> FloatArray:
        """Return ``v_q(t)``; raises if the unscaled vector is not representable."""

        log_values = self.log_value_vector(time)
        if float(np.max(log_values)) > np.log(np.finfo(float).max):
            raise OverflowError("value vector overflows; use log_value_vector instead")
        return np.exp(log_values)

    def value_function(self, time: float, cash: float, inventory: int, mid_price: float) -> float:
        """Expected optimal CARA utility from Theorem 1 / Propositions 4-5."""

        index = self._index(inventory)
        p = self.params
        mark_to_market = cash + inventory * mid_price + 0.5 * p.xi * inventory**2
        log_magnitude = (
            -p.gamma * mark_to_market - (p.gamma / p.k) * self.log_value_vector(time)[index]
        )
        if log_magnitude > np.log(np.finfo(float).max):
            return -np.inf
        return -float(np.exp(log_magnitude))

    def quote(self, time: float, inventory: int, mid_price: float = 0.0) -> Quote:
        """Return the exact optimal bid and ask quotes (Theorem 1)."""

        time = self._check_time(time)
        index = self._index(inventory)
        log_v = self.log_value_vector(time)
        p = self.params
        bid_distance = None
        ask_distance = None
        if inventory < p.Q:
            bid_distance = p.quote_constant + (log_v[index] - log_v[index + 1]) / p.k
        if inventory > -p.Q:
            ask_distance = p.quote_constant + (log_v[index] - log_v[index - 1]) / p.k
        return Quote(
            time=time,
            inventory=int(inventory),
            mid_price=float(mid_price),
            bid_distance=None if bid_distance is None else float(bid_distance),
            ask_distance=None if ask_distance is None else float(ask_distance),
            bid_price=None if bid_distance is None else float(mid_price - bid_distance),
            ask_price=None if ask_distance is None else float(mid_price + ask_distance),
        )

    def quote_grid(self, times: FloatArray | list[float]) -> dict[str, FloatArray]:
        """Compute quote-distance surfaces with shape ``(n_times, 2Q+1)``."""

        times_array = np.asarray(times, dtype=float)
        if times_array.ndim != 1:
            raise ValueError("times must be one-dimensional")
        bids = np.full((len(times_array), len(self.inventories)), np.nan)
        asks = np.full_like(bids, np.nan)
        for row, time in enumerate(times_array):
            log_v = self.log_value_vector(float(time))
            bids[row, :-1] = self.params.quote_constant + np.diff(log_v) * -1 / self.params.k
            asks[row, 1:] = self.params.quote_constant + np.diff(log_v) / self.params.k
        return {
            "times": times_array,
            "inventories": self.inventories.copy(),
            "bid": bids,
            "ask": asks,
        }

    def asymptotic_eigenvector(self) -> FloatArray:
        """Positive unit eigenvector associated with the smallest eigenvalue."""

        vector = self.eigensystem[1][:, 0].copy()
        if vector[len(vector) // 2] < 0:
            vector *= -1
        vector = np.maximum(vector, np.finfo(float).tiny)
        return vector / np.linalg.norm(vector)

    def asymptotic_quote(self, inventory: int, mid_price: float = 0.0) -> Quote:
        """Exact infinite-horizon quote from Theorem 2 and its extensions."""

        index = self._index(inventory)
        log_f = np.log(self.asymptotic_eigenvector())
        p = self.params
        bid = (
            None if inventory == p.Q else p.quote_constant + (log_f[index] - log_f[index + 1]) / p.k
        )
        ask = (
            None
            if inventory == -p.Q
            else p.quote_constant + (log_f[index] - log_f[index - 1]) / p.k
        )
        return Quote(
            time=None,
            inventory=int(inventory),
            mid_price=float(mid_price),
            bid_distance=None if bid is None else float(bid),
            ask_distance=None if ask is None else float(ask),
            bid_price=None if bid is None else float(mid_price - bid),
            ask_price=None if ask is None else float(mid_price + ask),
        )

    def approximate_asymptotic_quote(self, inventory: int, mid_price: float = 0.0) -> Quote:
        """Closed-form Gaussian approximation from Propositions 3-5."""

        self._index(inventory)
        p = self.params
        if p.sigma == 0:
            raise ValueError("the Gaussian approximation requires sigma > 0")
        log_factor = (1.0 + p.k / p.gamma) * np.log1p(p.gamma / p.k)
        slope = np.sqrt(p.sigma**2 * p.gamma / (2.0 * p.k * p.A) * np.exp(log_factor))
        slope *= np.exp(0.25 * p.k * p.xi)
        drift_shift = p.mu / (p.gamma * p.sigma**2)
        bid = None
        ask = None
        if inventory < p.Q:
            bid = p.quote_constant + (-drift_shift + inventory + 0.5) * slope
        if inventory > -p.Q:
            ask = p.quote_constant + (drift_shift - inventory + 0.5) * slope
        return Quote(
            time=None,
            inventory=int(inventory),
            mid_price=float(mid_price),
            bid_distance=None if bid is None else float(bid),
            ask_distance=None if ask is None else float(ask),
            bid_price=None if bid is None else float(mid_price - bid),
            ask_price=None if ask is None else float(mid_price + ask),
        )

    def intensity(self, distance: float | None) -> float:
        """Order-arrival intensity ``A exp(-k delta)`` (zero for a disabled side)."""

        if distance is None:
            return 0.0
        return float(self.params.A * np.exp(-self.params.k * distance))
