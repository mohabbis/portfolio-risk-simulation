#!/bin/bash -l
#SBATCH --job-name=portfolio-risk
#SBATCH --account=compfor203f26s001_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=00:02:00

# I used OpenAI GPT-6.2 on December 8, 2026, to help draft the SLURM experiment script.

set -e

module load mamba/py3.12

PYTHON="$HOME/mamba_envs/portfolio-risk/bin/python"

unset PYTHONPATH
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"

echo "===== SYSTEM ====="
hostname
lscpu | grep 'Model name'
module list 2>&1
git rev-parse HEAD

echo "===== ENVIRONMENT ====="
"$PYTHON" --version
"$PYTHON" -c "import numpy; print('NumPy:', numpy.__version__)"

echo "===== EXPERIMENT ====="
"$PYTHON" run_experiment.py "$@"
