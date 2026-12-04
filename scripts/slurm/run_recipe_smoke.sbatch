#!/bin/bash
#SBATCH --job-name=RL_recipe_smoke
#SBATCH --partition=dw,dwmatrix
#SBATCH --qos=matrix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --array=0-2
#SBATCH --output=artifacts/logs/RL_recipe_smoke_%A_%a.out
# Smoke test of the recipe code paths (2 GRPO steps, output under nobackup scratch_smoke; never a result).
# Partition set only because the lab's matrix QOS requires dw/dwmatrix (BYU_ORC_AGENTS.md rule 3).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
runs=("R_C3_audit_guided_enzu_seed0 enzu 0" "R_C2_practice_pilot_seed0 pilot 0" "R_C4_unguarded_ende_seed0 ende 0")
read -r run proto seed <<< "${runs[$SLURM_ARRAY_TASK_ID]}"
cd src
"$PY" -u train_grpo_pilot.py --recipe-run "$run" --protocol-name "$proto" --seed "$seed" --smoke --output-dir /nobackup/archive/usr/it238/reinforcement-learning/scratch_smoke/unused 2>&1 | grep -v -E 'Warning|warn' | tail -15
