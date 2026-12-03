#!/bin/bash
#SBATCH --job-name=RL_audit_lowres
#SBATCH --partition=dw,dwmatrix
#SBATCH --qos=matrix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=01:45:00
#SBATCH --output=artifacts/logs/RL_audit_lowres_%A_%a.out
# Low-resource extended audits (results/strengthening_amendment_2.json). Index -> (policy, target), 5 policies x 4 targets.
# The partition is set only because the lab's matrix QOS requires dw/dwmatrix (see BYU_ORC_AGENTS.md rule 3).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
SHA=$(sha256sum results/strengthening_protocol.json | cut -c1-64)
read -r policy target <<< "$(python3 -c "
import json,sys; p=json.load(open('results/strengthening_protocol.json'))['audit']; i=int(sys.argv[1])
t=['Swahili','Zulu','Gujarati','Icelandic']; print(p['policies'][i//4], t[i%4])" "$SLURM_ARRAY_TASK_ID")"
rewards=$(python3 -c "import json;print(' '.join(json.load(open('results/strengthening_protocol.json'))['audit']['rewards']))")
tag="$(basename "$policy")_${target}"
echo "policy=$policy target=$target"
cd src
"$PY" -u audit_extended.py --policy "$policy" --target "$target" --rewards $rewards \
  --protocol-sha256 "$SHA" --output "$PWD/../results/audit_extended/${tag}.json"
