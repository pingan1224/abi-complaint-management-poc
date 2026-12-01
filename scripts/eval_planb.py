"""Evaluate an all-product Laya checkpoint on data/plan_b/val.jsonl on CPU, the way the workbench asks:
one call with product + every team question, team read from the predicted product's question.

    .venv-laya\\Scripts\\python scripts\\eval_planb.py --ckpt models\\allprod-v1-377 [--limit 0]
Writes data/eval/planb_<name>.jsonl and prints accuracy overall, by product, and on the v1 card subset.
"""
import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import laya

ROOT = Path(__file__).resolve().parent.parent
TEAM_KEYS = {"Credit card": "team_card", "Bank account or service": "team_bank",
             "Money transfers": "team_transfer", "Prepaid card": "team_prepaid"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    allq = json.loads((Path(a.ckpt) / "questions.json").read_text(encoding="utf-8"))
    esc = {k: ("No" if v.lower().startswith("routine") else "Yes") for k, v in allq["escalation_required"]["criteria"].items()}
    cases = [json.loads(l) for l in open(ROOT / "data/plan_b/val.jsonl", encoding="utf-8")]
    if a.limit:
        cases = cases[: a.limit]
    agent = laya.load(a.ckpt, device=a.device)
    name = Path(a.ckpt).name
    recs, t0 = [], time.time()
    with (ROOT / "data/eval" / f"planb_{name}.jsonl").open("w", encoding="utf-8") as out:
        for i, c in enumerate(cases, 1):
            ans = agent.predict(c["state"], allq)["answers"]
            exp = c["expected"]
            ref_product = exp["product"]
            ref_team = exp[TEAM_KEYS[ref_product]]
            p_product = ans["product"]["choice"]
            p_team = ans[TEAM_KEYS.get(p_product, "team_card")]["choice"]
            r = {"id": c["id"], "product": (p_product, ref_product, ans["product"].get("answer_confidence")),
                 "team": (p_team, ref_team, ans[TEAM_KEYS.get(p_product, "team_card")].get("answer_confidence")),
                 "team_given_true_product": (ans[TEAM_KEYS[ref_product]]["choice"], ref_team),
                 "urgency": (ans["urgency_level"]["choice"], exp["urgency_level"], ans["urgency_level"].get("answer_confidence")),
                 "escalation": (esc.get(ans["escalation_required"]["choice"]), esc.get(exp["escalation_required"]),
                                ans["escalation_required"].get("answer_confidence"))}
            recs.append(r)
            out.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                print(f"{i}/{len(cases)} {time.time()-t0:.0f}s", flush=True)

    def acc(rs, f):
        return sum(r[f][0] == r[f][1] for r in rs) / max(1, len(rs))

    def majority(rs, f):
        return Counter(r[f][1] for r in rs).most_common(1)[0][1] / max(1, len(rs))

    fields = ["product", "team", "team_given_true_product", "urgency", "escalation"]
    print(f"== {name} n={len(recs)}  ({time.time()-t0:.0f}s)")
    print("all      " + "  ".join(f"{f} {acc(recs, f):.3f}(maj {majority(recs, f):.3f})" for f in fields))
    by = defaultdict(list)
    for r in recs:
        by[r["product"][1]].append(r)
    for p, rs in by.items():
        print(f"{p[:22]:22s} n={len(rs):4d} " + "  ".join(f"{f} {acc(rs, f):.3f}" for f in fields))


if __name__ == "__main__":
    main()
