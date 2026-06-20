import numpy as np
import pytest

from glft_market_making.calibration import calibrate_intensity, calibrate_price


def test_price_calibration() -> None:
    rng = np.random.default_rng(4)
    dt = 0.1
    times = np.arange(20_001) * dt
    mu = 0.02
    sigma = 0.3
    increments = mu * dt + sigma * np.sqrt(dt) * rng.normal(size=len(times) - 1)
    prices = 100 + np.concatenate(([0.0], np.cumsum(increments)))
    result = calibrate_price(prices, times)
    assert result.mu == pytest.approx(mu, abs=0.015)
    assert result.sigma == pytest.approx(sigma, rel=0.02)


def test_intensity_calibration() -> None:
    rng = np.random.default_rng(9)
    A = 1.2
    k = 0.7
    distances = np.repeat(np.linspace(0.1, 3.0, 20), 10)
    exposures = np.full_like(distances, 500.0)
    fills = rng.poisson(exposures * A * np.exp(-k * distances))
    result = calibrate_intensity(distances, exposures, fills)
    assert result.converged
    assert result.A == pytest.approx(A, rel=0.03)
    assert result.k == pytest.approx(k, rel=0.03)


@pytest.mark.parametrize(
    "distances, exposures, fills",
    [
        ([1, 2], [1, 1], [0, 0]),
        ([1, 1], [1, 1], [1, 2]),
        ([1, 2], [0, 1], [1, 2]),
        ([1, 2], [1, 1], [1.5, 2]),
    ],
)
def test_invalid_intensity_data(distances, exposures, fills) -> None:
    with pytest.raises(ValueError):
        calibrate_intensity(distances, exposures, fills)
