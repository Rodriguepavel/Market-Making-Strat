import numpy as np
import pandas as pd
import pytest

from glft_market_making import GLFTModel, ModelParameters
from glft_market_making.backtest import BacktestConfig, backtest_trades
from glft_market_making.cli import main
from glft_market_making.simulation import SimulationConfig, monte_carlo, simulate


@pytest.fixture
def small_model() -> GLFTModel:
    return GLFTModel(ModelParameters(sigma=0.2, A=1.5, k=1.0, gamma=0.05, Q=3, horizon=5.0))


def test_simulation_is_reproducible_and_bounded(small_model: GLFTModel) -> None:
    config = SimulationConfig(dt=0.02, initial_price=100, seed=123)
    first = simulate(small_model, config)
    second = simulate(small_model, config)
    pd.testing.assert_frame_equal(first.path, second.path)
    assert first.max_absolute_inventory <= small_model.params.Q
    assert np.isfinite(first.final_pnl)


def test_monte_carlo_summary(small_model: GLFTModel) -> None:
    result = monte_carlo(small_model, 4, SimulationConfig(dt=0.05, seed=3))
    assert list(result.columns) == [
        "path",
        "final_pnl",
        "fills",
        "final_inventory",
        "max_absolute_inventory",
    ]
    assert len(result) == 4
    assert (result["max_absolute_inventory"] <= small_model.params.Q).all()


def test_backtest_trade_matching_and_tick_rounding(small_model: GLFTModel) -> None:
    trades = pd.DataFrame(
        {
            "timestamp": [0.0, 1.0, 2.0, 3.0],
            "price": [100.0, 200.0, 1.0, 100.0],
            "mid_price": [100.0, 100.0, 100.0, 100.0],
        }
    )
    result = backtest_trades(
        small_model,
        trades,
        BacktestConfig(tick_size=0.05, refresh_interval=1.0),
    )
    assert result.fills == 2
    assert set(result.events["fill_side"].dropna()) == {"ask", "bid"}
    quoted = result.events[["bid_price", "ask_price"]].to_numpy(dtype=float)
    assert np.allclose(quoted / 0.05, np.round(quoted / 0.05), atol=1e-10)


def test_cli_quotes_outputs_json(capsys) -> None:
    exit_code = main(
        [
            "quotes",
            "--sigma",
            "0.3",
            "--A",
            "0.9",
            "--k",
            "0.3",
            "--gamma",
            "0.01",
            "--Q",
            "3",
            "--horizon",
            "60",
        ]
    )
    assert exit_code == 0
    assert '"finite_horizon"' in capsys.readouterr().out
