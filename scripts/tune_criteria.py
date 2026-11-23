"""Compare wordings of Laya's questions (no training) on a split.

    .venv\\Scripts\\python scripts\\tune_criteria.py --split tune --variants v0 v1 v2
    .venv\\Scripts\\python scripts\\tune_criteria.py --split val  --variants v0 best

Only Development-derived splits from scripts/make_splits.py are accepted.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from workbench import taxonomy  # noqa: E402

LAYA = "http://127.0.0.1:8000/predict"

ROUTING_V1 = {
    "Card Fraud & Security": "the customer did not make or authorize a charge, account opened in their name, identity theft, stolen or lost card, hacked or compromised account",
    "Card Billing Disputes": "the customer disputes a purchase they did make: merchant charged the wrong amount or twice, goods or services not received, refund or return not credited, chargeback",
    "Card Pricing & Fees": "interest charges, APR or rate increase, annual fee, late fee, over-limit or other fees, promotional rate terms",
    "Card Account Servicing": "closing or cancelling the card, account closed by the bank, credit limit change, credit reporting, delinquent account handling, general account management",
    "Card Transaction Operations": "a payment or transaction was declined, posted incorrectly or late, balance transfer processing",
    "Card Payments/Payoff": "paying off the balance, payoff amount, payment processing",
    "Card Rewards": "rewards points, miles, cash back or sign-up bonus not received",
    "Card Customer Care": "rude or unhelpful customer service, repeated calls without resolution",
    "Card Underwriting": "credit card application denied or credit decision",
    "Card Collections": "debt collectors, bankruptcy",
    "Card Complaints Resolution": "misleading advertising or marketing, card sent without asking, debt protection or insurance products, other",
}
URGENCY_V1 = {
    "Low": "a question, complaint about policy or service, or a fee/rate disagreement with no active loss",
    "Medium": "a specific money problem such as a billing error, missing credit or refund, or account issue that needs normal follow-up",
    "High": "the customer is losing money now or faces credit damage, collections, or account closure",
    "Critical": "fraud, identity theft or unauthorized charges on the account",
}
ESC_V1 = {
    "A": "routine: billing, fees, rewards, service or account questions handled by the team",
    "B": "escalate: fraud, identity theft, unauthorized activity, or serious financial harm",
}
ESC_V1_MAP = {"A": "No", "B": "Yes"}


def questions(variant):
    q = taxonomy.laya_questions("card")
    if variant in ("v1", "v2", "v3"):
        q["routing_destination"]["criteria"] = ROUTING_V1
    if variant in ("v1", "v3"):
        q["urgency_level"]["criteria"] = URGENCY_V1
        q["escalation_required"]["criteria"] = ESC_V1
    if variant == "v3":
        q["urgency_level"] = {"type": "score", "instructions": q["urgency_level"]["instructions"],
                              "criteria": [f"{k}: {v}" for k, v in URGENCY_V1.items()]}
    return q


ESC_MAPS = {"v0": taxonomy.ESCALATION_MAP, "v2": taxonomy.ESCALATION_MAP, "v1": ESC_V1_MAP, "v3": ESC_V1_MAP}
EXTRA = {"v4": {"model": "multilingual", "max_len": 2048}}  # v0 wording, long-context checkpoint


def pred(variant, ans, field):
    if field == "escalation_required":
        return ESC_MAPS.get(variant, taxonomy.ESCALATION_MAP).get(ans.get("choice"))
    if field == "urgency_level" and ans.get("type") == "score":
        idx = int(round(float(ans.get("score", 0))))
        return list(taxonomy.URGENCY)[max(0, min(3, idx))]
    return ans.get("choice")


def run(rows, variant):
    base = "v0" if variant == "v4" else variant
    qs = questions(base)
    res = []
    for r in rows:
        body = {"state": {"complaint_narrative": r["consumer_complaint_narrative"]}, "questions": qs, **EXTRA.get(variant, {})}
        a = requests.post(LAYA, json=body, timeout=120).json()
        ans = a["answers"]
        res.append({f: (pred(base, ans[f], f), r[f]) for f in taxonomy.FIELDS} | {"trunc": a["usage"].get("truncated")})
    return res


def report(name, res):
    line = [f"{name:4s} n={len(res)} trunc={sum(bool(x['trunc']) for x in res)}"]
    for f in taxonomy.FIELDS:
        acc = sum(p == g for p, g in (x[f] for x in res)) / len(res)
        top = Counter(p for p, _ in (x[f] for x in res)).most_common(2)
        line.append(f"{f.split('_')[0]} {acc:.3f} top={top}")
    return " | ".join(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["tune", "val"], required=True)
    ap.add_argument("--variants", nargs="+", default=["v0", "v1"])
    a = ap.parse_args()
    with open(ROOT / "data" / "splits" / f"{a.split}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for v in a.variants:
        t0 = time.time()
        res = run(rows, v)
        out[v] = res
        print(report(v, res), f"({time.time()-t0:.0f}s)", flush=True)
    (ROOT / "data" / "eval" / f"tune_{a.split}_{time.strftime('%H%M%S')}.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
