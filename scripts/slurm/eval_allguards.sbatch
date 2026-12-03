#!/bin/bash
#SBATCH --job-name=RL_c5_eval
#SBATCH --qos=cs
#SBATCH --gres=gpu:a100:1   # torch 2.6 has no B200 kernels
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=artifacts/logs/RL_c5_eval_%j.out
# COMET-22/chrF reference scoring of the C5 all-guards runs, then the pre-written C3-vs-C5 scorer.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY=${SLURM_SUBMIT_DIR}/.venv/bin/python
cd src
"$PY" -u eval_grpo_reference.py
"$PY" -u analyze_recipe_allguards.py
