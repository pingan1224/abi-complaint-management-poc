"""Start Laya's examples/server.py with optional CUDA memory cap and an extra local checkpoint.

    .venv-laya\\Scripts\\python scripts\\laya_server_capped.py --device cpu
    $env:LAYA_EXTRA_MODEL="card-ft=D:\\ABI\\models\\laya-card-dgx"; ...laya_server_capped.py --device cpu
        -> requests with "model": "card-ft" use the fine-tuned checkpoint (workbench: LAYA_MODEL=card-ft)

LAYA_VRAM_FRACTION (default 0.5) caps CUDA memory when --device is not cpu.
"""
import os
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
if "cpu" not in sys.argv:
    import torch
    if torch.cuda.is_available():
        frac = float(os.environ.get("LAYA_VRAM_FRACTION", "0.5"))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        print(f"CUDA memory capped at {frac:.0%} of device 0", flush=True)

extra = os.environ.get("LAYA_EXTRA_MODEL", "")
if extra:
    import laya.router as lr

    name, path = extra.split("=", 1)
    _orig_init = lr.Router.__init__

    def _init(self, *a, **k):
        _orig_init(self, *a, **k)
        self.register(name.strip(), path.strip(), description="fine-tuned on ABI Development credit-card split")
        print(f"registered checkpoint {name.strip()!r} -> {path.strip()}", flush=True)

    lr.Router.__init__ = _init

    # examples/server.py validates "model" against the built-in names only; let ours through.
    _orig_norm = lr.normalise_name

    def _norm(v, *a, **k):
        return name.strip() if str(v).strip().lower() == name.strip().lower() else _orig_norm(v, *a, **k)

    lr.normalise_name = _norm

server = root / "vendor" / "laya" / "examples" / "server.py"
sys.argv = [str(server), "--host", "127.0.0.1", "--port", "8000", "--no-preload", *sys.argv[1:]]
runpy.run_path(str(server), run_name="__main__")
