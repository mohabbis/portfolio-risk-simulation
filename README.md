# Monte Carlo Portfolio Risk Simulation

## Project Overview

This project uses Monte Carlo simulation to investigate how different allocations of stocks, bonds, and cash affect annual investment returns and financial risk.

Seven portfolio allocations are evaluated using 100,000 simulated market scenarios and an initial investment of $100,000.

## Model Assumptions

| Asset | Expected Annual Return | Annual Volatility |
|---|---:|---:|
| Stocks | 8% | 20% |
| Bonds | 4% | 5% |
| Cash | 2% | 0% |

Stock and bond returns are independently sampled from normal distributions. Cash earns a fixed return. All portfolios are evaluated using the same market scenarios with a random seed of 42.

| Portfolio | Stocks | Bonds | Cash |
|---|---:|---:|---:|
| All Stocks | 100% | 0% | 0% |
| Aggressive | 80% | 15% | 5% |
| Growth | 60% | 30% | 10% |
| Balanced | 50% | 40% | 10% |
| Conservative | 20% | 60% | 20% |
| Capital Preservation | 0% | 50% | 50% |
| All Cash | 0% | 0% | 100% |

The simulation calculates mean annual return, volatility, probability of loss, probability of losing more than 10%, mean ending portfolio value, and the fifth and ninety-fifth percentiles of ending portfolio value.

The model uses hypothetical asset returns rather than historical market data.

## Repository Structure

- `portfolio.py`: Market simulation and portfolio calculations.
- `run_experiment.py`: Experiment execution and scientific validation.
- `test_portfolio.py`: Correctness tests.
- `plot_results.py`: Results visualization.
- `portfolio.slurm`: Preliminary and official experiment batch script.
- `verify_environment.slurm`: Correctness testing batch script.
- `plot_results.slurm`: Visualization batch script.
- `environment.yml`: Software dependencies.
- `results/`: Experimental results, figures, SLURM logs, and accounting records.

## Reproducibility

The project was executed on Great Lakes using:

- Module: `mamba/py3.12`
- Python 3.12.16
- NumPy 2.5.5
- pytest 9.2.0
- Matplotlib 3.11.2

Clone the repository:

```bash
git clone https://github.com/mohabbis/portfolio-risk-simulation.git
cd portfolio-risk-simulation
```

Create the environment if it does not already exist:

```bash
module load mamba/py3.12

conda env create --prefix "$HOME/mamba_envs/portfolio-risk" \
    --file environment.yml
```

The SLURM scripts directly reference the Python executable inside this environment. Users reproducing the experiments under a different allocation should update the SLURM account accordingly.

Create the output directories:

```bash
mkdir -p results/verification results/preliminary results/official
```

### Correctness Tests

```bash
sbatch verify_environment.slurm
```

### Preliminary Experiment

```bash
sbatch \
    --output=results/preliminary/preliminary_%j.out \
    --error=results/preliminary/preliminary_%j.err \
    portfolio.slurm --simulations 1000 --run-type preliminary
```

### Official Experiment

```bash
sbatch \
    --output=results/official/official_%j.out \
    --error=results/official/official_%j.err \
    portfolio.slurm --simulations 100000 --run-type official
```

After the official experiment finishes successfully, generate the figures:

```bash
sbatch plot_results.slurm
```

Reproducing the experiments overwrites the corresponding results CSVs and figures.

Job resource usage can be inspected using:

```bash
sacct -j JOB_ID --format=JobID,State,Elapsed,AllocCPUS,MaxRSS,ExitCode
seff JOB_ID
```

Replace `JOB_ID` with the submitted job ID.

## Testing and Validation

All 12 pytest tests passed locally and on Great Lakes.

Scientific validation compares simulated mean returns and volatility against their analytical values using the following tolerances:

- Mean return: 0.30 percentage points.
- Volatility: 0.20 percentage points.

The preliminary experiment passed validation for two of seven portfolios. The official experiment passed validation for all seven portfolios without changing the tolerances.

The maximum official mean return error was 0.0847 percentage points, and the maximum volatility error was 0.0741 percentage points.

The all-cash portfolio also produced the expected ending value of $102,000 in every scenario.

## Great Lakes Experiments

The experiments used one CPU core, 512 MB of memory, and a two-minute wall-time limit on the standard partition.

| Experiment | Job ID | Simulations | Portfolio Evaluations | Status |
|---|---:|---:|---:|---|
| Initial environment verification | 591191 | N/A | N/A | Failed |
| Corrected environment verification | 591223 | N/A | N/A | Completed |
| Preliminary | 591383 | 1,000 | 7,000 | Completed |
| Official | 591419 | 100,000 | 700,000 | Completed |
| Visualization | 591594 | N/A | N/A | Completed |

The initial verification job failed because it selected the base Python environment. This was corrected by directly referencing the project environment's Python executable.

The official experiment used an Intel Xeon Gold 6154 processor and recorded a computational runtime of 0.077282 seconds and a total job wall time of four seconds.

Execution logs and resource accounting records are included in the `results/` directory.

## Results

| Portfolio | Mean Return | Volatility | Probability of Loss |
|---|---:|---:|---:|
| All Stocks | 7.92% | 20.07% | 34.61% |
| Aggressive | 7.03% | 16.08% | 33.00% |
| Growth | 6.15% | 12.14% | 30.49% |
| Balanced | 5.76% | 10.23% | 28.54% |
| Conservative | 4.39% | 5.01% | 19.05% |
| Capital Preservation | 3.01% | 2.50% | 11.47% |
| All Cash | 2.00% | 0.00% | 0.00% |

Full results are available in `results/portfolio_results.csv`.

![Portfolio Risk-Return Trade-off](results/risk_return.png)

![Downside Risk by Portfolio Allocation](results/loss_probability.png)

## AI Usage

I used OpenAI GPT-6.2 on December 8, 2026, to assist with project planning, drafting computational functions, generating correctness tests, implementing scientific validation, configuring the Great Lakes environment, preparing SLURM scripts, creating visualizations, and debugging.

I verified the computational implementation through manual calculations, reproducibility checks, 12 pytest tests, comparisons against analytical results, preliminary and official Great Lakes experiments, inspection of SLURM logs and resource accounting records, and comparison of the generated figures against the official CSV.

