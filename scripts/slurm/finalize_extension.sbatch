#!/bin/bash
#SBATCH --job-name=RL_ext_final
#SBATCH --qos=cs
#SBATCH --gres=gpu:a100:1   # torch 2.6 has no B200 kernels
#SBATCH --exclude=dw-2-4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=artifacts/logs/RL_ext_final_%j.out
# Fallback scoring if an original extension run timed out (RUN=<run id>). If the original's outputs exist, the
# regular scoring job handles everything and this exits. Otherwise the completed backup replaces the original,
# then the same scoring as eval_extension.sbatch runs.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
orig="artifacts/grpo_ext/${RUN}"; bk="artifacts/grpo_ext_backup/${RUN}"
if [ -f "$orig/eval_outputs.jsonl" ]; then echo "original completed; backup unused"; exit 0; fi
[ -f "$bk/eval_outputs.jsonl" ] || { echo "neither original nor backup completed"; exit 1; }
mkdir -p "$orig" && cp "$bk"/eval_summary.json "$bk"/eval_outputs.jsonl "$bk"/pilot_run.json "$orig"/
echo "backup used for $RUN"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY=${SLURM_SUBMIT_DIR}/.venv/bin/python
cd src
"$PY" -u eval_grpo_reference.py
"$PY" -u analyze_recipe_extension.py --part both
