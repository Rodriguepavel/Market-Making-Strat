import numpy as np
import pytest

from glft_market_making import GLFTModel, ModelParameters


@pytest.fixture
def model() -> GLFTModel:
    return GLFTModel(ModelParameters(sigma=0.3, A=0.9, k=0.3, gamma=0.01, Q=30, horizon=600))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sigma", -1.0),
        ("A", 0.0),
        ("k", 0.0),
        ("gamma", 0.0),
        ("Q", 0),
        ("horizon", 0.0),
        ("xi", -0.1),
    ],
)
def test_invalid_parameters(field: str, value: float) -> None:
    arguments = dict(sigma=0.3, A=0.9, k=0.3, gamma=0.01, Q=3, horizon=10.0)
    arguments[field] = value
    with pytest.raises(ValueError):
        ModelParameters(**arguments)


def test_matrix_matches_paper_definition() -> None:
    parameters = ModelParameters(
        sigma=0.4, A=0.8, k=0.25, gamma=0.02, Q=2, horizon=20, mu=0.01, xi=0.1
    )
    current = GLFTModel(parameters)
    q = np.arange(-2, 3)
    assert np.allclose(np.diag(current.matrix), parameters.alpha * q**2 - parameters.beta * q)
    expected_coupling = -parameters.eta * np.exp(-parameters.k * parameters.xi / 2)
    assert np.allclose(np.diag(current.matrix, 1), expected_coupling)
    assert np.allclose(current.matrix, current.matrix.T)


def test_terminal_condition_without_impact(model: GLFTModel) -> None:
    assert np.allclose(model.value_vector(model.params.horizon), 1.0)
    quote = model.quote(model.params.horizon, 0)
    constant = np.log1p(model.params.gamma / model.params.k) / model.params.gamma
    assert quote.bid_distance == pytest.approx(constant)
    assert quote.ask_distance == pytest.approx(constant)


def test_terminal_condition_with_impact() -> None:
    parameters = ModelParameters(sigma=0.3, A=0.9, k=0.3, gamma=0.01, Q=3, horizon=10, xi=0.2)
    current = GLFTModel(parameters)
    expected = np.exp(-0.5 * parameters.k * parameters.xi * current.inventories**2)
    assert np.allclose(current.value_vector(parameters.horizon), expected)


def test_quote_symmetry_and_paper_value(model: GLFTModel) -> None:
    zero = model.quote(0, 0)
    assert zero.bid_distance == pytest.approx(3.3130454, rel=1e-6)
    assert zero.ask_distance == pytest.approx(zero.bid_distance)
    for inventory in (1, 5, 15):
        positive = model.quote(0, inventory)
        negative = model.quote(0, -inventory)
        assert positive.bid_distance == pytest.approx(negative.ask_distance)
        assert positive.ask_distance == pytest.approx(negative.bid_distance)


def test_inventory_skews_quotes_and_limits(model: GLFTModel) -> None:
    flat = model.quote(0, 0)
    long = model.quote(0, 5)
    assert long.bid_distance > flat.bid_distance
    assert long.ask_distance < flat.ask_distance
    assert model.quote(0, model.params.Q).bid_distance is None
    assert model.quote(0, -model.params.Q).ask_distance is None


def test_value_vector_satisfies_ode(model: GLFTModel) -> None:
    time = 200.0
    step = 1e-4
    derivative = (model.value_vector(time + step) - model.value_vector(time - step)) / (2 * step)
    assert np.allclose(derivative, model.matrix @ model.value_vector(time), rtol=2e-6, atol=1e-6)


def test_asymptotic_limit_and_gaussian_approximation(model: GLFTModel) -> None:
    finite = model.quote(0, 0)
    asymptotic = model.asymptotic_quote(0)
    approximate = model.approximate_asymptotic_quote(0)
    assert finite.bid_distance == pytest.approx(asymptotic.bid_distance, rel=1e-7)
    assert approximate.bid_distance == pytest.approx(asymptotic.bid_distance, rel=1e-3)


def test_drift_and_impact_extensions() -> None:
    common = dict(sigma=0.3, A=0.9, k=0.3, gamma=0.01, Q=10, horizon=600)
    neutral = GLFTModel(ModelParameters(**common)).approximate_asymptotic_quote(0)
    drifted = GLFTModel(ModelParameters(**common, mu=0.001)).approximate_asymptotic_quote(0)
    impacted = GLFTModel(ModelParameters(**common, xi=0.2)).approximate_asymptotic_quote(0)
    assert drifted.bid_distance < neutral.bid_distance
    assert drifted.ask_distance > neutral.ask_distance
    assert impacted.spread > neutral.spread


def test_long_horizon_log_solver_is_finite() -> None:
    current = GLFTModel(
        ModelParameters(sigma=1.0, A=2.0, k=0.3, gamma=0.1, Q=30, horizon=1_000_000)
    )
    quote = current.quote(0, 0)
    assert np.isfinite(quote.bid_distance)
    assert np.isfinite(quote.ask_distance)


def test_quote_grid_shape_and_boundaries(model: GLFTModel) -> None:
    grid = model.quote_grid([0.0, 300.0, 600.0])
    assert grid["bid"].shape == (3, 61)
    assert np.all(np.isnan(grid["bid"][:, -1]))
    assert np.all(np.isnan(grid["ask"][:, 0]))
