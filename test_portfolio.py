# I used OpenAI GPT-6.2 on December 8, 2026, to help draft pytest tests based on previously verified calculations and expected results.
# I reviewed the expected values against my manual calculations and verified the implementation by running all 12 pytest tests locally.

import numpy as np
import pytest

from portfolio import (
    PORTFOLIOS,
    generate_market_returns,
    calculate_portfolio_returns,
    calculate_ending_values,
    calculate_risk_metrics,
    theoretical_return,
    theoretical_volatility,
)


def test_portfolio_allocations():
    assert len(PORTFOLIOS) == 7

    for weights in PORTFOLIOS.values():
        assert len(weights) == 3
        assert all(weight >= 0 for weight in weights)
        assert sum(weights) == pytest.approx(1.0)


def test_market_return_generation():
    stocks, bonds = generate_market_returns(1000)

    assert stocks.shape == (1000,)
    assert bonds.shape == (1000,)

    stocks2, bonds2 = generate_market_returns(1000)

    assert np.array_equal(stocks, stocks2)
    assert np.array_equal(bonds, bonds2)

    stocks3, bonds3 = generate_market_returns(1000, seed=43)

    assert not np.array_equal(stocks, stocks3)
    assert not np.array_equal(bonds, bonds3)


def test_market_return_distributions():
    stocks, bonds = generate_market_returns(10_000)

    assert stocks.mean() == pytest.approx(0.08, abs=0.01)
    assert stocks.std() == pytest.approx(0.20, abs=0.01)

    assert bonds.mean() == pytest.approx(0.04, abs=0.003)
    assert bonds.std() == pytest.approx(0.05, abs=0.003)


def test_invalid_simulation_count():
    with pytest.raises(ValueError):
        generate_market_returns(0)

    with pytest.raises(ValueError):
        generate_market_returns(-10)

    with pytest.raises(ValueError):
        generate_market_returns(2.5)


def test_weighted_portfolio_returns():
    stocks = [-0.10, 0.20, 0.08]
    bonds = [0.05, -0.05, 0.04]

    returns = calculate_portfolio_returns(
        stocks, bonds, PORTFOLIOS["Balanced"]
    )

    assert returns == pytest.approx([-0.028, 0.082, 0.058])


def test_ending_values():
    returns = [-0.028, 0.082, 0.058, 0.0]

    values = calculate_ending_values(returns)

    assert values == pytest.approx([97200, 108200, 105800, 100000])


def test_all_stock_portfolio():
    stocks = [-0.10, 0.20, 0.08]
    bonds = [0.05, -0.05, 0.04]

    returns = calculate_portfolio_returns(
        stocks, bonds, PORTFOLIOS["All Stocks"]
    )

    assert returns == pytest.approx(stocks)


def test_all_cash_portfolio():
    stocks = [-0.10, 0.20, 0.08]
    bonds = [0.05, -0.05, 0.04]

    returns = calculate_portfolio_returns(
        stocks, bonds, PORTFOLIOS["All Cash"]
    )

    assert returns == pytest.approx([0.02, 0.02, 0.02])

    metrics = calculate_risk_metrics(returns)

    assert metrics == pytest.approx({
        "mean_return": 0.02,
        "volatility": 0.0,
        "probability_of_loss": 0.0,
        "probability_of_loss_over_10_percent": 0.0,
        "mean_ending_value": 102000,
        "fifth_percentile_value": 102000,
        "ninety_fifth_percentile_value": 102000,
    })


def test_invalid_portfolio_weights():
    stocks = [0.10]
    bonds = [0.05]

    with pytest.raises(ValueError):
        calculate_portfolio_returns(
            stocks, bonds, (0.50, 0.40, 0.20)
        )

    with pytest.raises(ValueError):
        calculate_portfolio_returns(
            stocks, bonds, (-0.10, 0.60, 0.50)
        )


def test_risk_metrics():
    returns = [-0.20, -0.10, 0.0, 0.10, 0.20]

    metrics = calculate_risk_metrics(returns)

    assert metrics == pytest.approx({
        "mean_return": 0.0,
        "volatility": 0.1414213562,
        "probability_of_loss": 0.40,
        "probability_of_loss_over_10_percent": 0.20,
        "mean_ending_value": 100000,
        "fifth_percentile_value": 82000,
        "ninety_fifth_percentile_value": 118000,
    })


def test_theoretical_calculations():
    expected = {
        "All Stocks": (0.08, 0.20),
        "Aggressive": (0.071, 0.16017568),
        "Growth": (0.062, 0.12093387),
        "Balanced": (0.058, 0.10198039),
        "Conservative": (0.044, 0.05),
        "Capital Preservation": (0.03, 0.025),
        "All Cash": (0.02, 0.0),
    }

    for name, weights in PORTFOLIOS.items():
        expected_return, expected_volatility = expected[name]

        assert theoretical_return(weights) == pytest.approx(expected_return)
        assert theoretical_volatility(weights) == pytest.approx(
            expected_volatility, abs=1e-8
        )


def test_invalid_risk_metric_inputs():
    with pytest.raises(ValueError):
        calculate_risk_metrics([])

    with pytest.raises(ValueError):
        calculate_risk_metrics([[0.10, 0.20]])

    with pytest.raises(ValueError):
        calculate_risk_metrics([0.10, np.nan])