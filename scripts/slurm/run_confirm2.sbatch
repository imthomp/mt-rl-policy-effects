#!/bin/bash
#SBATCH --job-name=RL_confirm2
#SBATCH --qos=matrix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1   # A100s where possible (user, 2026-12-07); torch 2.6 has no B200 kernels
#SBATCH --time=66:00:00   # 2000 x 81.75 s + 1.5 h eval = 47 h; +40% (not +25%): outputs lengthen under exploitation (gemma Gujarati slowed 40 -> 55 s); matrix cap 72 h
#SBATCH --exclude=dw-2-4
#SBATCH --output=artifacts/logs/RL_confirm2_%A_%a.out
# Confirmation 2 (results/confirmation2_runs.json, src/freeze_confirmation2_runs.py). No partition
# (BYU_ORC_AGENTS.md rule 3); qos=matrix for A100s (72 h cap).  --time is set from the smoke-test
# step time (max +25%).  REWARDS selects runs by reward ('+'-separated); array index = position in the sorted selection.
# SMOKE=1: 2-step plumbing test of the first selected run (output under nobackup scratch_smoke; not node-local).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
# Allocator only, no numerical change: 16069742_0/1 OOMed in generation at step 3 with 14 GB reserved-but-unallocated.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
read -r run protocol seed reward checkpoints <<< "$(python3 -c "
import json,sys; r=json.load(open('results/confirmation2_runs.json'))['runs']
ks=sorted(k for k in r if r[k]['reward'] in sys.argv[2].replace('+',',').split(',')); k=ks[int(sys.argv[1])]
print(k, r[k]['protocol'], r[k]['seed'], r[k]['reward'], ','.join(map(str, r[k]['checkpoints'])))" \
  "${SLURM_ARRAY_TASK_ID:-0}" "${REWARDS:-metricx_24_qe+cometkiwi_22}")"
echo "run=$run node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd src
if [ "${SMOKE:-0}" = "1" ]; then
  "$PY" -u train_grpo_pilot.py --confirm-run "$run" --reward "$reward" --protocol-name "$protocol" --seed "$seed" \
    --output-dir /nobackup/archive/usr/it238/reinforcement-learning/scratch_smoke/unused --smoke
  exit 0
fi
out="${OUT_ROOT:-/nobackup/archive/usr/it238/reinforcement-learning/grpo_confirm2}/${run}"  # OUT_ROOT: reruns (amendment 1)
keep="$SLURM_SUBMIT_DIR/artifacts/grpo_confirm2/${run}"
"$PY" -u train_grpo_pilot.py --confirm-run "$run" --reward "$reward" --protocol-name "$protocol" --seed "$seed" --output-dir "$out"
"$PY" -u eval_grpo_pilot.py --protocol-name "$protocol" --run-dir "$out" --checkpoints "$checkpoints"
mkdir -p "$keep" && cp "$out"/eval_summary.json "$out"/eval_outputs.jsonl "$out"/pilot_run.json "$keep"/
