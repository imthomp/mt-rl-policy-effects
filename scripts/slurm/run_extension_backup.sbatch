#!/bin/bash
#SBATCH --job-name=RL_ext_bk
#SBATCH --partition=cs2
#SBATCH --qos=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=09:00:00
#SBATCH --output=artifacts/logs/RL_ext_bk_%j.out
# Backup copy of one frozen extension run (RUN=<run id>), started 2026-12-02 21:10 because the original
# (15962471_12 on dw-1-3) slowed to ~83 s/step and projects past its 11 h limit; users cannot raise limits.
# Same frozen spec and seed; writes to grpo_ext_backup/ so it never touches the original's directory.
# Rule fixed before either finished: use the original if it completes; otherwise the backup replaces it
# (scripts/slurm/finalize_extension.sbatch). Partition cs2 is required for H100 (BYU_ORC_AGENTS.md rule 3).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
read -r protocol seed <<< "$(python3 -c "
import json,sys; r=json.load(open('results/recipe_extension_runs.json'))['runs'][sys.argv[1]]
print(r['protocol'], r['seed'])" "$RUN")"
echo "run=$RUN node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
out="/nobackup/archive/usr/it238/reinforcement-learning/grpo_ext_backup/${RUN}"
keep="$PWD/artifacts/grpo_ext_backup/${RUN}"
cd src
"$PY" -u train_grpo_pilot.py --recipe-run "$RUN" --protocol-name "$protocol" --seed "$seed" --output-dir "$out"
"$PY" -u eval_grpo_pilot.py --protocol-name "$protocol" --run-dir "$out"
mkdir -p "$keep" && cp "$out"/eval_summary.json "$out"/eval_outputs.jsonl "$out"/pilot_run.json "$keep"/
