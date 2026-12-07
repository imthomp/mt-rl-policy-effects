#!/bin/bash
#SBATCH --job-name=RL_smoke_mistral
#SBATCH --qos=matrix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1   # torch 2.6 has no B200 (sm_100) kernels
#SBATCH --time=01:30:00
#SBATCH --exclude=dw-2-4
#SBATCH --output=artifacts/logs/RL_smoke_mistral_%A_%a.out
# Plumbing + step-time test for the untouched confirmation (Mistral-7B-Instruct-v0.3, LoRA r32, lr 5e-5). No outcomes.
# Array index 0: metricx_24_qe, 1: cometkiwi_22. No partition (BYU_ORC_AGENTS.md rule 3).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
rewards=(metricx_24_qe cometkiwi_22)
reward=${rewards[${SLURM_ARRAY_TASK_ID:-0}]}
echo "reward=$reward node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd src
"$PY" -u train_grpo_pilot.py --reward "$reward" --protocol-name ensw --seed 0 --smoke \
  --policy-model mistralai/Mistral-7B-Instruct-v0.3 --lora-r 32 --learning-rate 5e-5 \
  --output-dir /nobackup/archive/usr/it238/reinforcement-learning/scratch_smoke/unused
