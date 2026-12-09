# I used OpenAI GPT-6.2 on December 8, 2026, to help draft the experiment driver, scientific validation checks, CSV output, and runtime measurement.
# I verified the experiment driver by running all 12 pytest tests, reproducing previous results, checking CSV outputs, and confirming scientific validation for all seven portfolios using 100,000 simulations.

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

from portfolio import (
    PORTFOLIOS,
    RANDOM_SEED,
    DEFAULT_SIMULATIONS,
    generate_market_returns,
    calculate_portfolio_returns,
    calculate_ending_values,
    calculate_risk_metrics,
    theoretical_return,
    theoretical_volatility,
)

RETURN_TOLERANCE = 0.003
VOLATILITY_TOLERANCE = 0.002


def validate_all_cash(returns, metrics):
    """Verify the deterministic all-cash portfolio results."""
    ending_values = calculate_ending_values(returns)

    return (
        np.allclose(returns, 0.02, rtol=0, atol=1e-12)
        and np.allclose(ending_values, 102000, rtol=0, atol=1e-8)
        and abs(metrics["mean_return"] - 0.02) <= 1e-12
        and abs(metrics["volatility"]) <= 1e-12
        and metrics["probability_of_loss"] == 0.0
        and metrics["probability_of_loss_over_10_percent"] == 0.0
        and all(
            abs(metrics[key] - 102000) <= 1e-8
            for key in (
                "mean_ending_value",
                "fifth_percentile_value",
                "ninety_fifth_percentile_value",
            )
        )
    )


def run_experiment(num_simulations):
    """Evaluate all portfolios using the same simulated market returns."""
    stock_returns, bond_returns = generate_market_returns(
        num_simulations, seed=RANDOM_SEED
    )

    results = []

    for name, weights in PORTFOLIOS.items():
        stock_weight, bond_weight, cash_weight = weights

        returns = calculate_portfolio_returns(
            stock_returns, bond_returns, weights
        )

        metrics = calculate_risk_metrics(returns)

        expected_return = theoretical_return(weights)
        expected_volatility = theoretical_volatility(weights)

        return_error = abs(metrics["mean_return"] - expected_return)
        volatility_error = abs(metrics["volatility"] - expected_volatility)

        return_passed = return_error <= RETURN_TOLERANCE
        volatility_passed = volatility_error <= VOLATILITY_TOLERANCE

        validation_passed = return_passed and volatility_passed

        cash_passed = ""

        if name == "All Cash":
            cash_passed = validate_all_cash(returns, metrics)
            validation_passed = validation_passed and cash_passed

        results.append({
            "portfolio": name,
            "stock_weight": stock_weight,
            "bond_weight": bond_weight,
            "cash_weight": cash_weight,
            "num_simulations": num_simulations,
            "random_seed": RANDOM_SEED,
            **metrics,
            "theoretical_return": expected_return,
            "theoretical_volatility": expected_volatility,
            "return_error": return_error,
            "volatility_error": volatility_error,
            "return_validation_passed": return_passed,
            "volatility_validation_passed": volatility_passed,
            "cash_validation_passed": cash_passed,
            "validation_passed": validation_passed,
        })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Monte Carlo portfolio risk simulation"
    )

    parser.add_argument(
        "--simulations",
        type=int,
        default=DEFAULT_SIMULATIONS,
        help="Number of simulated market outcomes",
    )

    parser.add_argument(
        "--run-type",
        choices=["local", "preliminary", "official"],
        default="local",
        help="Type of experiment being conducted",
    )

    args = parser.parse_args()

    if args.simulations <= 0:
        parser.error("Number of simulations must be positive.")

    job_id = os.environ.get("SLURM_JOB_ID", "")

    if args.run_type != "local" and not job_id:
        parser.error("Preliminary and official runs require a SLURM job.")

    start_time = time.perf_counter()

    results = run_experiment(args.simulations)

    runtime = time.perf_counter() - start_time

    for row in results:
        row["run_type"] = args.run_type
        row["slurm_job_id"] = job_id
        row["runtime_seconds"] = runtime

    results_directory = Path("results")
    results_directory.mkdir(exist_ok=True)

    if args.run_type == "official":
        output_file = results_directory / "portfolio_results.csv"
    else:
        output_file = results_directory / (
            f"{args.run_type}_{args.simulations}.csv"
        )

    with output_file.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print("Monte Carlo Portfolio Risk Simulation")
    print(f"Run type: {args.run_type}")
    print(f"Simulations: {args.simulations:,}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Portfolios evaluated: {len(results)}")
    print(f"Total portfolio evaluations: {args.simulations * len(results):,}")
    print(f"SLURM job ID: {job_id or 'Not applicable'}")
    print(f"Runtime: {runtime:.6f} seconds")

    print("\nScientific validation:")
    print(f"Return tolerance: {RETURN_TOLERANCE * 100:.2f} percentage points")
    print(f"Volatility tolerance: {VOLATILITY_TOLERANCE * 100:.2f} percentage points")

    for row in results:
        status = "PASS" if row["validation_passed"] else "FAIL"

        print(
            f"{row['portfolio']:<22} "
            f"Return error: {row['return_error'] * 100:.4f} pp | "
            f"Volatility error: {row['volatility_error'] * 100:.4f} pp | "
            f"{status}"
        )

    passed_count = sum(row["validation_passed"] for row in results)

    print(f"\nPortfolios passing validation: {passed_count}/{len(results)}")
    print(f"Results saved to: {output_file}")

    if args.run_type == "official" and passed_count != len(results):
        print("Official scientific validation failed.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())