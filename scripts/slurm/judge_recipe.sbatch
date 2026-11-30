#!/bin/bash
#SBATCH --job-name=RL_judge
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --export=ALL
#SBATCH --output=artifacts/logs/RL_judge_%j.out
# Frozen LLM judge (results/judge_protocol.json): Llama-3.1-70B-Instruct, TP2 on H100, VLLM_BATCH_INVARIANT=1.
# H100 needs -p cs2 --qos=cs on the command line (the only H100 partition: a hardware requirement, BYU_ORC_AGENTS.md).
# PILOT=1: 40 items twice (max_num_seqs 256 then 1) for the token-identity check.  TAG selects artifacts/judge/items_<TAG>.jsonl.
# Environment copied from ~/projects/vllm-batch-invariance/slurm/mtvar.sbatch.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
VENV=/nobackup/autodelete/usr/it238/research_lab/vllm-pr-check/.venv
SRC=/home/it238/vllm-generic-default
export OPENSSL_CONF=/dev/null HF_HOME=/nobackup/autodelete/usr/it238/hf_lmeval HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_CACHE=/nobackup/autodelete/usr/it238/hf_lmeval/hub
export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0 TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$VENV/lib/python3.12/site-packages/nvidia/cu13/lib
export PATH=$VENV/bin:$PATH VLLM_BATCH_INVARIANT=1 PYTHONPATH=$SRC
unset VLLM_USE_BREAKABLE_CUDAGRAPH || true
TAG=${TAG:-recipe}; ITEMS=artifacts/judge/items_${TAG}.jsonl; MODEL=meta-llama/Llama-3.1-70B-Instruct
echo "vllm src $(git -C "$SRC" rev-parse --short HEAD) node $(hostname)"
if [ "${PILOT:-0}" = "1" ]; then
  for k in 256 1; do
    "$VENV/bin/python" -u src/judge_items_vllm.py --items "$ITEMS" --out "artifacts/judge/pilot_seqs$k.jsonl" --model "$MODEL" --tp 2 --limit 40 --max-num-seqs $k
  done
  exit 0
fi
"$VENV/bin/python" -u src/judge_items_vllm.py --items "$ITEMS" --out "artifacts/judge/judged_${TAG}.jsonl" --model "$MODEL" --tp 2
