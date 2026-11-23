"""Evaluate a Laya checkpoint directory on data/finetune/val.jsonl, on CPU by default.

    .venv-laya\\Scripts\\python scripts\\eval_checkpoint.py --ckpt models\\laya-card-v1 [--device cpu] [--limit 0]
    .venv-laya\\Scripts\\python scripts\\eval_checkpoint.py --ckpt english          # base model, same questions

Uses the questions stored in each val case (the wording the fine-tune data was built with).
Writes data/eval/ckpt_<name>.jsonl and prints accuracy vs majority baseline per field.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import laya

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cases = [json.loads(l) for l in open(ROOT / "data/finetune/val.jsonl", encoding="utf-8")]
    if a.limit:
        cases = cases[: a.limit]
    agent = laya.load(a.ckpt, device=a.device)
    name = Path(a.ckpt).name
    out = (ROOT / "data/eval" / f"ckpt_{name}.jsonl").open("w", encoding="utf-8")
    hits, preds, refs = Counter(), {}, {}
    t0 = time.time()
    for i, c in enumerate(cases, 1):
        ans = agent.predict(c["state"], c["questions"])["answers"]
        rec = {"id": c["id"], "fields": {}}
        for f, ref in c["expected"].items():
            p = ans[f].get("choice")
            hits[f] += p == ref
            preds.setdefault(f, Counter())[p] += 1
            refs.setdefault(f, Counter())[ref] += 1
            rec["fields"][f] = {"pred": p, "ref": ref, "conf": ans[f].get("answer_confidence")}
        out.write(json.dumps(rec) + "\n")
        if i % 100 == 0:
            print(f"{i}/{len(cases)} {time.time()-t0:.0f}s", flush=True)
    n = len(cases)
    print(f"== {name} n={n}")
    for f in hits:
        print(f"{f:20s} acc {hits[f]/n:.3f} (majority {refs[f].most_common(1)[0][1]/n:.3f}) top preds {preds[f].most_common(3)}")


if __name__ == "__main__":
    main()
