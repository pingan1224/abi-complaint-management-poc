"""Run on the DGX (spark-4694, whole GPU): Qwen2.5-32B drafting worker fed through files.

The workbench writes  ~/abi-laya-dgx/queue/in/<id>.json   {"messages": [...], "max_tokens": 600}
through the JupyterHub contents API (HTTPS + the user's Jupyter token); this worker answers in
~/abi-laya-dgx/queue/out/<id>.json with an OpenAI chat-completion-shaped object. No open ports,
nothing leaves the school servers. Started/stopped with qwen_worker.sbatch (holds the GPU while running).
"""
import json
import os
import time
from pathlib import Path

import torch

from qwen_triage import load_model

Q = Path.home() / "abi-laya-dgx" / "queue"
IN, OUT = Q / "in", Q / "out"
IN.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
MODEL_ID = "qwen2.5-32b-instruct"

tok, model = load_model()
def beat():
    """Heartbeat the client checks; a marker older than ~10 minutes means the worker is gone."""
    (Q / "ready").write_text(json.dumps({"model": MODEL_ID, "beat": time.time(), "job": os.environ.get("SLURM_JOB_ID")}))


beat()
last_beat = time.time()
print("ready", flush=True)

try:
    while True:
        jobs = sorted(IN.glob("*.json"), key=lambda p: p.stat().st_mtime)
        if time.time() - last_beat > 30:
            beat()
            last_beat = time.time()
        if not jobs:
            time.sleep(0.5)
            continue
        p = jobs[0]
        rid = p.stem
        try:
            req = json.loads(p.read_text(encoding="utf-8"))
            p.unlink()
            max_new = min(int(req.get("max_tokens") or 600), 1024)
            text = tok.apply_chat_template(req["messages"], tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt", truncation=True, max_length=4096).to("cuda:0")
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(**enc, do_sample=False, max_new_tokens=max_new, pad_token_id=tok.eos_token_id)
            gen = out[0, enc["input_ids"].shape[1]:]
            n = int(gen.shape[0])
            resp = {"id": rid, "object": "chat.completion", "created": int(t0), "model": MODEL_ID,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": tok.decode(gen, skip_special_tokens=True)},
                                 "finish_reason": "length" if n >= max_new else "stop"}],
                    "usage": {"prompt_tokens": int(enc["input_ids"].shape[1]), "completion_tokens": n,
                              "seconds": round(time.time() - t0, 2)}}
        except Exception as e:  # noqa: BLE001 - report to the caller instead of dying
            resp = {"id": rid, "error": f"{e.__class__.__name__}: {str(e)[:300]}"}
        tmp = OUT / f".{rid}.tmp"
        tmp.write_text(json.dumps(resp), encoding="utf-8")
        tmp.rename(OUT / f"{rid}.json")
        print(time.strftime("%H:%M:%S"), rid, resp.get("usage", resp.get("error")), flush=True)
finally:
    (Q / "ready").unlink(missing_ok=True)
