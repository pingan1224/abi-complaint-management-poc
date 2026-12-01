"""Does adding system-prompt-like text to Laya's question instructions help the fine-tuned model?

    .venv-laya\\Scripts\\python scripts\\laya_instruction_check.py --n 200
Same 200 validation cases, CPU, true product's team question, three wordings of `instructions`:
as trained / a role prefix added / reworded. Options and the complaint are identical.
"""
import argparse
import json
import random
from pathlib import Path

import laya

ROOT = Path(__file__).resolve().parent.parent
ROLE = ("You are an expert bank complaint analyst. Read the complaint carefully, think about who is responsible, "
        "and answer accurately. ")
REWORD = {"product": "Identify the banking product involved.", "urgency_level": "Rate the urgency.",
          "escalation_required": "Decide whether to escalate."}

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()
cases = [json.loads(l) for l in open(ROOT / "data/plan_b/val.jsonl", encoding="utf-8")]
cases = random.Random(29).sample(cases, a.n)
agent = laya.load(str(ROOT / "models/allprod-v1-377"), device="cpu")


def variant(name, q):
    out = {}
    for k, v in q.items():
        ins = v["instructions"]
        if name == "role prefix":
            ins = ROLE + ins
        elif name == "reworded":
            ins = REWORD.get(k, "Pick the responsible department.")
        out[k] = dict(v, instructions=ins)
    return out


base = None
for name in ("as trained", "role prefix", "reworded"):
    hit, changed, tot, preds = {}, 0, 0, []
    for c in cases:
        ans = agent.predict(c["state"], variant(name, c["questions"]))["answers"]
        for k, ref in c["expected"].items():
            f = "team" if k.startswith("team_") else k
            hit[f] = hit.get(f, 0) + (ans[k]["choice"] == ref)
            preds.append(ans[k]["choice"])
    if base is None:
        base = preds
    changed = sum(x != y for x, y in zip(base, preds))
    print(name, {f: round(h / a.n, 3) for f, h in hit.items()}, f"answers changed vs trained wording: {changed}/{len(preds)}", flush=True)
