#!/bin/bash -l
#SBATCH --job-name=portfolio-tests
#SBATCH --account=compfor203f26s001_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=00:02:00
#SBATCH --output=results/verification/tests_%j.out
#SBATCH --error=results/verification/tests_%j.err

# I used OpenAI GPT-6.2 on December 8, 2026, to help draft the SLURM environment verification script and correct Python environment selection.

set -e

module load mamba/py3.12

PYTHON="$HOME/mamba_envs/portfolio-risk/bin/python"

unset PYTHONPATH
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "===== SYSTEM ====="
hostname
module list 2>&1

echo "===== ENVIRONMENT ====="
"$PYTHON" -c "import sys; print(sys.executable)"
"$PYTHON" --version
"$PYTHON" -c "import numpy; print('NumPy:', numpy.__version__)"
"$PYTHON" -c "import pytest; print('pytest:', pytest.__version__)"
"$PYTHON" -c "import matplotlib; print('Matplotlib:', matplotlib.__version__)"

echo "===== CORRECTNESS TESTS ====="
"$PYTHON" -m pytest -v
