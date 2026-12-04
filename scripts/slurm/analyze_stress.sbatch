#!/bin/bash
#SBATCH --job-name=RL_stress_score
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/logs/RL_stress_score_%j.out
# Frozen stress-arm analysis; CPU only. The scorer refuses incomplete run sets.
# Placement per BYU_ORC_AGENTS.md: no partition specified.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENSSL_CONF=/dev/null
"${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}" -u src/analyze_stress.py
