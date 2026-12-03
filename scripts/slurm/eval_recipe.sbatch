#!/bin/bash
#SBATCH --job-name=RL_recipe_eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=artifacts/logs/RL_recipe_eval_%j.out
# Reference scoring and frozen analysis for results/recipe_analysis_plan.json.
# Submit only after using byurc to choose placement for this exact resource shape.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"

"$PY" -c '
import json
from pathlib import Path

root = Path.cwd()
runs = json.loads((root / "results/recipe_runs.json").read_text())["runs"]
required = ("eval_summary.json", "eval_outputs.jsonl", "pilot_run.json")
missing = [str(path.relative_to(root)) for run in runs
           for name in required
           if not (path := root / "artifacts/grpo_recipe" / run / name).exists()]
if missing:
    raise SystemExit("Recipe artifacts are incomplete; refusing partial analysis:\n" + "\n".join(missing))
'

cd src
"$PY" -u eval_grpo_reference.py
"$PY" -u analyze_grpo_recipe.py
