#!/bin/bash
#SBATCH --partition=ai-lab
#SBATCH --nodelist=spark-4694
#SBATCH --gres=gpu:gb10:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=qwen32-triage
#SBATCH --output=%x-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONPATH="$HOME/abi-assignment6-qwen32/.dependencies${PYTHONPATH:+:$PYTHONPATH}"
cd "$HOME/abi-laya-dgx"
echo "node $(hostname) start $(date -Is)"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 60 > "gpu-$SLURM_JOB_ID.csv" &
GPU_MON=$!
/opt/sps-ai-lab/venv/bin/python -u qwen_triage.py --scope card ${QWEN_LIMIT:+--limit $QWEN_LIMIT}
/opt/sps-ai-lab/venv/bin/python -u qwen_triage.py --scope all ${QWEN_LIMIT:+--limit $QWEN_LIMIT}
kill $GPU_MON || true
echo "done $(date -Is)"
