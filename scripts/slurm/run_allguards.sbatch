#!/bin/bash
#SBATCH --job-name=RL_allguards
#SBATCH --qos=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1   # torch 2.6 has no B200 (sm_100) kernels; the GPU type is a hardware requirement
#SBATCH --time=13:00:00
#SBATCH --exclude=dw-2-4
#SBATCH --output=artifacts/logs/RL_allguards_%A_%a.out
# All-guards condition C5 (results/recipe_allguards_runs.json, frozen 2026-11-30). SMOKE=1: 2-step test.
# Array index = sorted run id (0-9). Variant with the cs QOS and NO partition (Slurm chooses; BYU_ORC_AGENTS.md rule 3)
# (BYU_ORC_AGENTS.md rule 3). Time limit sized from the smoke test (~83 s/step, 500 steps, plus eval).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
read -r run protocol seed <<< "$(python3 -c "
import json,sys; r=json.load(open('results/recipe_allguards_runs.json'))['runs']; k=sorted(r)[int(sys.argv[1])]
print(k, r[k]['protocol'], r[k]['seed'])" "$SLURM_ARRAY_TASK_ID")"
echo "run=$run"
out="/nobackup/archive/usr/it238/reinforcement-learning/grpo_allguards/${run}"
keep="$PWD/artifacts/grpo_allguards/${run}"
cd src
if [ "${SMOKE:-0}" = "1" ]; then
  "$PY" -u train_grpo_pilot.py --recipe-run "$run" --protocol-name "$protocol" --seed "$seed" --output-dir /nobackup/archive/usr/it238/reinforcement-learning/scratch_smoke/unused --smoke
  exit 0
fi
"$PY" -u train_grpo_pilot.py --recipe-run "$run" --protocol-name "$protocol" --seed "$seed" --output-dir "$out"
"$PY" -u eval_grpo_pilot.py --protocol-name "$protocol" --run-dir "$out"
mkdir -p "$keep" && cp "$out"/eval_summary.json "$out"/eval_outputs.jsonl "$out"/pilot_run.json "$keep"/
