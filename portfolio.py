# I used OpenAI GPT-6.2 on December 8, 2026, to help draft the model constants, portfolio allocations, and market return generation.
# I verified array dimensions, random seed reproducibility, portfolio allocation totals, and simulated return distributions using 1,000 simulations.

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