#!/bin/bash
# Qwen 32B drafting worker for the workbench (file queue). Holds spark-4694's GPU while running:
# start before a session, stop afterwards with `scancel -n qwen32-worker`.
#SBATCH --partition=ai-lab
#SBATCH --nodelist=spark-4694
#SBATCH --gres=gpu:gb10:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=qwen32-worker
#SBATCH --output=%x-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONPATH="$HOME/abi-laya-dgx:$HOME/abi-assignment6-qwen32/.dependencies${PYTHONPATH:+:$PYTHONPATH}"
cd "$HOME/abi-laya-dgx"
echo "node $(hostname) start $(date -Is)"
/opt/sps-ai-lab/venv/bin/python -u qwen_worker.py
