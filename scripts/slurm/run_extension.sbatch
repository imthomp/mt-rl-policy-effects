#!/bin/bash
#SBATCH --job-name=RL_ext
#SBATCH --qos=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1   # torch 2.6 has no B200 (sm_100) kernels; the GPU type is a hardware requirement
#SBATCH --time=11:00:00
#SBATCH --exclude=dw-2-4
#SBATCH --output=artifacts/logs/RL_ext_%A_%a.out
# Recipe extension (results/recipe_extension_runs.json, frozen 2026-12-02). No partition (BYU_ORC_AGENTS.md rule 3).
# GPUS selects the runs whose spec needs that many GPUs (1: q15 Gujarati ~5 h and 7B sw/zu ~8.5 h; 2: q05 with the
# XXL reward, ~11 h, submit with --gres=gpu:a100:2 --time=14:00:00). Array index = position in that sorted subset.
# SMOKE=1: 2-step plumbing test.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
read -r run protocol seed <<< "$(python3 -c "
import json,sys; r=json.load(open('results/recipe_extension_runs.json'))['runs']
ks=sorted(k for k in r if r[k]['gpus']==int(sys.argv[2])); k=ks[int(sys.argv[1])]
print(k, r[k]['protocol'], r[k]['seed'])" "${SLURM_ARRAY_TASK_ID:-0}" "${GPUS:-1}")"
if [ "${GPUS:-1}" = "2" ]; then export REWARD_DEVICE=1; fi
echo "run=$run node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
out="/nobackup/archive/usr/it238/reinforcement-learning/grpo_ext/${run}"
keep="$PWD/artifacts/grpo_ext/${run}"
cd src
if [ "${SMOKE:-0}" = "1" ]; then
  "$PY" -u train_grpo_pilot.py --recipe-run "$run" --protocol-name "$protocol" --seed "$seed" --output-dir /nobackup/archive/usr/it238/reinforcement-learning/scratch_smoke/unused --smoke
  exit 0
fi
"$PY" -u train_grpo_pilot.py --recipe-run "$run" --protocol-name "$protocol" --seed "$seed" --output-dir "$out"
"$PY" -u eval_grpo_pilot.py --protocol-name "$protocol" --run-dir "$out"
mkdir -p "$keep" && cp "$out"/eval_summary.json "$out"/eval_outputs.jsonl "$out"/pilot_run.json "$keep"/
