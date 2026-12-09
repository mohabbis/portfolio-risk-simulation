#!/bin/bash -l
#SBATCH --job-name=portfolio-plots
#SBATCH --account=compfor203f26s001_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=00:02:00
#SBATCH --output=results/official/plots_%j.out
#SBATCH --error=results/official/plots_%j.err

# I used OpenAI GPT-6.2 on December 8, 2026, to help draft the visualization batch script.

set -e

module load mamba/py3.12

unset PYTHONPATH
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"

"$HOME/mamba_envs/portfolio-risk/bin/python" plot_results.py
