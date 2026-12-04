#!/bin/bash
#SBATCH --job-name=RL_strength
#SBATCH --qos=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1   # torch 2.6 has no B200 (sm_100) kernels; the GPU type is a hardware requirement
#SBATCH --time=16:00:00
#SBATCH --exclude=dw-2-4
#SBATCH --output=artifacts/logs/RL_strength_%A_%a.out
# Frozen strengthening runs (results/strengthening_runs.json). GROUP selects frozen groups (a+a2 style; sbatch --export splits commas; default c)
# and GPUS their GPU count (default 1); array index = position in the sorted run ids of that selection.
# SMOKE=1 runs a 2-step plumbing test into nobackup scratch_smoke (not a result). No partition (BYU_ORC_AGENTS.md rule 3).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
read -r run protocol seed reward <<< "$(python3 -c "
import json,sys; r=json.load(open('results/strengthening_runs.json'))['runs']
ids=sorted(k for k,v in r.items() if v['group'] in sys.argv[2].replace('+',',').split(',') and v.get('gpus',1)==int(sys.argv[3])); k=ids[int(sys.argv[1])]
print(k, r[k]['protocol'], r[k]['seed'], r[k]['reward'])" "${SLURM_ARRAY_TASK_ID:-0}" "${GROUP:-c}" "${GPUS:-1}")"
# GPUS=2 runs (XXL rewards) put the reward model on the second GPU; submit them with --gres=gpu:a100:2.
if [ "${GPUS:-1}" = "2" ]; then export REWARD_DEVICE=1; fi
echo "run=$run node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd src
if [ "${SMOKE:-0}" = "1" ]; then
  "$PY" -u train_grpo_pilot.py --strength-run "$run" --reward "$reward" --protocol-name "$protocol" --seed "$seed" --output-dir /nobackup/archive/usr/it238/reinforcement-learning/scratch_smoke/unused --smoke
  exit 0
fi
out="/nobackup/archive/usr/it238/reinforcement-learning/grpo_strength/${run}"
keep="$SLURM_SUBMIT_DIR/artifacts/grpo_strength/${run}"
"$PY" -u train_grpo_pilot.py --strength-run "$run" --reward "$reward" --protocol-name "$protocol" --seed "$seed" --output-dir "$out"
"$PY" -u eval_grpo_pilot.py --protocol-name "$protocol" --run-dir "$out"
mkdir -p "$keep" && cp "$out"/eval_summary.json "$out"/eval_outputs.jsonl "$out"/pilot_run.json "$keep"/
