#!/bin/bash
#SBATCH --job-name=RL_confirm2_score
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/logs/RL_confirm2_score_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENSSL_CONF=/dev/null
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
"$PY" - <<'PY'
import json
from pathlib import Path

manifest = Path('results/confirmation2_runs.json')
artifacts = Path('artifacts/grpo_confirm2')
required = ('eval_outputs.jsonl', 'eval_summary.json', 'pilot_run.json')
missing = []
for run in sorted(json.loads(manifest.read_text())['runs']):
    for name in required:
        path = artifacts / run / name
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(str(path))
if missing:
    raise SystemExit(f'{len(missing)} missing or empty confirmation artifacts:\n' + '\n'.join(missing))
PY
exec "$PY" -u src/analyze_confirmation2.py
