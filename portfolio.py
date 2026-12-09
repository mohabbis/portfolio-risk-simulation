# I used OpenAI GPT-6.2 on December 8, 2026, to help draft the model constants, portfolio allocations, market return generation, weighted returns, and ending value calculations.
# I verified array dimensions, seed reproducibility, portfolio allocations, simulated distributions, weighted returns, ending values, benchmark portfolios, and invalid weights using manual calculations and 1,000 simulations.
import numpy as np

INITIAL_VALUE = 100_000
STOCK_MEAN = 0.08
STOCK_VOLATILITY = 0.20
BOND_MEAN = 0.04
BOND_VOLATILITY = 0.05
CASH_RETURN = 0.02
CASH_VOLATILITY = 0.0
RANDOM_SEED = 42
PRELIMINARY_SIMULATIONS = 1_000
DEFAULT_SIMULATIONS = 100_000

PORTFOLIOS = {
    "All Stocks": (1.00, 0.00, 0.00),
    "Aggressive": (0.80, 0.15, 0.05),
    "Growth": (0.60, 0.30, 0.10),
    "Balanced": (0.50, 0.40, 0.10),
    "Conservative": (0.20, 0.60, 0.20),
    "Capital Preservation": (0.00, 0.50, 0.50),
    "All Cash": (0.00, 0.00, 1.00),
}


def generate_market_returns(num_simulations, seed=RANDOM_SEED):
    """Generate independent annual stock and bond returns."""
    if type(num_simulations) is not int or num_simulations <= 0:
        raise ValueError("Number of simulations must be a positive integer.")

    rng = np.random.default_rng(seed)

    stock_returns = rng.normal(
        loc=STOCK_MEAN,
        scale=STOCK_VOLATILITY,
        size=num_simulations
    )

    bond_returns = rng.normal(
        loc=BOND_MEAN,
        scale=BOND_VOLATILITY,
        size=num_simulations
    )

    return stock_returns, bond_returns


def calculate_portfolio_returns(stock_returns, bond_returns, weights):
    """Calculate weighted portfolio returns for each market outcome."""
    stock_returns = np.asarray(stock_returns, dtype=float)
    bond_returns = np.asarray(bond_returns, dtype=float)

    if stock_returns.ndim != 1 or stock_returns.size == 0:
        raise ValueError("Returns must be nonempty one-dimensional arrays.")

    if stock_returns.shape != bond_returns.shape:
        raise ValueError("Stock and bond return arrays must have matching shapes.")

    stock_weight, bond_weight, cash_weight = weights

    if any(weight < 0 for weight in weights):
        raise ValueError("Portfolio weights cannot be negative.")

    if not np.isclose(sum(weights), 1.0, rtol=0.0, atol=1e-9):
        raise ValueError("Portfolio weights must sum to one.")

    return (
        stock_weight * stock_returns
        + bond_weight * bond_returns
        + cash_weight * CASH_RETURN
    )


def calculate_ending_values(portfolio_returns, initial_value=INITIAL_VALUE):
    """Calculate ending investment values for each portfolio return."""
    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError("Initial investment must be positive and finite.")

    portfolio_returns = np.asarray(portfolio_returns, dtype=float)

    return initial_value * (1 + portfolio_returns)