#!/bin/bash
#SBATCH --job-name=RL_ext_eval
#SBATCH --qos=cs
#SBATCH --gres=gpu:a100:1   # torch 2.6 has no B200 kernels
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=artifacts/logs/RL_ext_eval_%j.out
# COMET-22/chrF reference scoring of the recipe extension runs (and the part-A unguarded strengthening seeds),
# then the scorer written before any extension outcome (src/analyze_recipe_extension.py).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY=${SLURM_SUBMIT_DIR}/.venv/bin/python
cd src
"$PY" -u eval_grpo_reference.py
"$PY" -u analyze_recipe_extension.py --part both
