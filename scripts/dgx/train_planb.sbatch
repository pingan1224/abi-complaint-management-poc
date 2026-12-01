#!/bin/bash
#SBATCH --partition=ai-lab
#SBATCH --nodelist=spark-4694
#SBATCH --gres=gpu:gb10:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --job-name=laya-ft-allprod
#SBATCH --output=%x-%j.log
set -euo pipefail
cd "$HOME/abi-laya-dgx"
OUT="runs/allprod-v1-$SLURM_JOB_ID"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1
echo "node $(hostname)  start $(date -Is)  out $OUT"
nvidia-smi -L
sha256sum data_planb/train.jsonl data_planb/val.jsonl base/laya-typed-decisions/model.safetensors
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 60 > "gpu-$SLURM_JOB_ID.csv" &
GPU_MON=$!
.venv/bin/laya-train --data data_planb/train.jsonl --eval data_planb/val.jsonl \
  --base base/laya-typed-decisions --out "$OUT" \
  --max-len 512 --head-max-len 256 --micro-batch 2 --grad-accum 32 \
  --epochs 4 --loss soft-ce --shuffle-options --seed 0
cp data_planb/questions.json "$OUT/questions.json"
kill $GPU_MON || true
echo "done $(date -Is)"
