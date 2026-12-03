#!/bin/bash
#SBATCH --job-name=RL_bscheck
#SBATCH --qos=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:a100:1   # torch 2.6 has no B200 kernels; GPU type is a hardware requirement
#SBATCH --time=03:00:00
#SBATCH --output=artifacts/logs/RL_bscheck_%A_%a.out
# Batch-size robustness of audit calls (src/check_audit_batch_size.py); array index = position in AUDITS.
# Each task writes its own JSON so parallel tasks never race; merge with --merge afterwards.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENSSL_CONF=/dev/null
PY="${GRPO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
name=$("$PY" -c "import sys; sys.path.insert(0,'.'); from check_audit_batch_size import AUDITS; print(AUDITS[int(sys.argv[1])])" "$SLURM_ARRAY_TASK_ID" 2>/dev/null)
echo "audit=$name"
"$PY" -u check_audit_batch_size.py --only "$name" --part
