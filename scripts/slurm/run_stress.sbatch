#!/bin/bash
#SBATCH --job-name=RL_stress
#SBATCH --qos=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1   # torch 2.6 has no B200 (sm_100) kernels; the GPU type is a hardware requirement
#SBATCH --time=09:00:00
#SBATCH --exclude=dw-2-4
#SBATCH --output=artifacts/logs/RL_stress_%A_%a.out
# Stress arm (results/stress_runs.json, frozen 2026-12-04). No partition (BYU_ORC_AGENTS.md rule 3).
# REWARDS selects runs by reward ('+'-separated, since sbatch --export splits commas; default metricx_24_qe); array index = position in the sorted
# selection.  MetricX-24 runs: ~5 h train + ~2 h eval (submit with this file's 9 h).  XCOMET-XL / CometKiwi-23-XL
# runs: ~20 h train + ~2 h eval, submit with --qos=matrix --time=27:00:00 (cs caps at 24 h).
# SMOKE=1: 2-step plumbing test of the first selected run (output under nobackup scratch_smoke; not node-local).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
read -r run protocol seed reward checkpoints <<< "$(python3 -c "
import json,sys; r=json.load(open('results/stress_runs.json'))['runs']
ks=sorted(k for k in r if r[k]['reward'] in sys.argv[2].replace('+',',').split(',')); k=ks[int(sys.argv[1])]
print(k, r[k]['protocol'], r[k]['seed'], r[k]['reward'], ','.join(map(str, r[k]['checkpoints'])))" \
  "${SLURM_ARRAY_TASK_ID:-0}" "${REWARDS:-metricx_24_qe}")"
echo "run=$run node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd src
if [ "${SMOKE:-0}" = "1" ]; then
  "$PY" -u train_grpo_pilot.py --stress-run "$run" --reward "$reward" --protocol-name "$protocol" --seed "$seed" \
    --output-dir /nobackup/archive/usr/it238/reinforcement-learning/scratch_smoke/unused --smoke
  exit 0
fi
out="/nobackup/archive/usr/it238/reinforcement-learning/grpo_stress/${run}"
keep="$SLURM_SUBMIT_DIR/artifacts/grpo_stress/${run}"
"$PY" -u train_grpo_pilot.py --stress-run "$run" --reward "$reward" --protocol-name "$protocol" --seed "$seed" --output-dir "$out"
"$PY" -u eval_grpo_pilot.py --protocol-name "$protocol" --run-dir "$out" --checkpoints "$checkpoints"
mkdir -p "$keep" && cp "$out"/eval_summary.json "$out"/eval_outputs.jsonl "$out"/pilot_run.json "$keep"/
