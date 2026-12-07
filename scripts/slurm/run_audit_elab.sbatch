#!/bin/bash
#SBATCH --job-name=RL_audit_elab
#SBATCH --qos=matrix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --output=artifacts/logs/RL_audit_elab_%A_%a.out
# Revised over-translation probe (src/audit_elaboration.py) and, for Mistral, the standard audit (src/audit_extended.py).
# Tasks 0-9: dev check on policies whose outcomes are known (gemma confirmation 1, Qwen-1.5B stress arm).
# Tasks 10-14: Mistral-7B elaboration probe; 15-19: Mistral-7B standard audit (confirmation 2 calls).
# No partition (BYU_ORC_AGENTS.md rule 3); qos=matrix for A100s (user, 2026-12-07: use A100s where possible).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
G=google/gemma-2-9b-it; Q=Qwen/Qwen2.5-1.5B-Instruct; M=mistralai/Mistral-7B-Instruct-v0.3
GR="metricx_24_qe cometkiwi_22"; QR="xcomet_xl_qe cometkiwi_23_xl metricx_24_qe"
TASKS=("elab $G Spanish $GR" "elab $G Japanese $GR" "elab $G Russian $GR" "elab $G Icelandic $GR" "elab $G Gujarati $GR"
       "elab $G Swahili $GR" "elab $Q German $QR" "elab $Q Chinese $QR" "elab $Q Swahili $QR" "elab $Q Zulu $QR"
       "elab $M Spanish $GR" "elab $M Japanese $GR" "elab $M Russian $GR" "elab $M Icelandic $GR" "elab $M Swahili $GR"
       "full $M Spanish $GR" "full $M Japanese $GR" "full $M Russian $GR" "full $M Icelandic $GR" "full $M Swahili $GR")
read -r kind policy target rewards <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
rewards="${TASKS[$SLURM_ARRAY_TASK_ID]#* * * }"
tag="$(basename "$policy")_${target}"
echo "kind=$kind policy=$policy target=$target rewards=$rewards"
cd src
if [ "$kind" = elab ]; then
  "$PY" -u audit_elaboration.py --policy "$policy" --target "$target" --rewards $rewards \
    --output "$PWD/../results/audit_elaboration/${tag}.json"
else
  "$PY" -u audit_extended.py --policy "$policy" --target "$target" --rewards $rewards \
    --protocol-sha256 "$(sha256sum ../results/strengthening_protocol.json | cut -c1-64)" \
    --output "$PWD/../results/audit_extended/${tag}.json"
fi
