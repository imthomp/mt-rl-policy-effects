#!/bin/bash
#SBATCH --job-name=RL_recipe_analyze
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=artifacts/logs/RL_recipe_analyze_%j.out
# Frozen recipe analysis (plan + amendment 1) on cached COMET-22 scores; CPU only.
# Placement per BYU_ORC_AGENTS.md: no partition specified.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENSSL_CONF=/dev/null
"${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}" -u analyze_grpo_recipe.py
