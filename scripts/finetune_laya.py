"""Fine-tune Laya (full fine-tune via laya-train) with a CUDA memory cap and conservative batch size.

    .venv-laya\\Scripts\\python scripts\\finetune_laya.py --out models\\laya-card-v1 [extra laya-train args]

Defaults: data/finetune/train.jsonl, base english, max_len 1024, head_max_len 256,
micro_batch 4 x grad_accum 16 (effective 64), 4 epochs, soft-ce with option shuffling.
Cap: LAYA_VRAM_FRACTION (default 0.6). Start scripts\\gpu_monitor.ps1 alongside.
"""
import os
import sys
from pathlib import Path

import torch

root = Path(__file__).resolve().parent.parent
frac = float(os.environ.get("LAYA_VRAM_FRACTION", "0.6"))
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    print(f"CUDA memory capped at {frac:.0%}", flush=True)

from laya.train_cli import main  # noqa: E402

args = sys.argv[1:]
defaults = ["--data", str(root / "data/finetune/train.jsonl"), "--base", "english",
            "--max-len", "1024", "--head-max-len", "256", "--micro-batch", "4", "--grad-accum", "16",
            "--epochs", "4", "--loss", "soft-ce", "--shuffle-options", "--seed", "0"]
sys.exit(main(defaults + args))
