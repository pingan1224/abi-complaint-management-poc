"""Build the triage comparison tables (credit card 800 / all products 1400) from saved per-case results.

    .venv\\Scripts\\python scripts\\compare_report.py --qwen-card data\\eval\\qwen32-card-381.jsonl --qwen-all data\\eval\\qwen32-all-381.jsonl
Prints markdown and writes data/eval/compare_tables.md.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "data/eval"
F = ["product", "team", "urgency", "escalation"]
THR = {"product": 0.6, "team": 0.72, "urgency": 0.6, "escalation": 0.57}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def row(name, recs, fields, coverage=None, latency="", cost=""):
    """recs: list of {field: (pred, ref, conf)}"""
    cells = []
    for f in F:
        if f not in fields:
            cells.append("—")
            continue
        acc = sum(r[f][0] == r[f][1] for r in recs) / len(recs)
        cell = f"{acc:.3f}"
        if coverage:
            cov = [r for r in recs if (r[f][2] or 0) >= THR[f]]
            cell += f" (covers {len(cov)/len(recs):.0%}, {sum(r[f][0] == r[f][1] for r in cov)/max(1, len(cov)):.3f})"
        cells.append(cell)
    return f"| {name} | " + " | ".join(cells) + f" | {latency} | {cost} |"


def majority(recs, fields):
    out = {}
    for f in fields:
        lab = Counter(r[f][1] for r in recs).most_common(1)[0][0]
        out[f] = [(lab, r[f][1], None) for r in recs]
    return [{f: out[f][i] for f in fields} for i in range(len(recs))]


def from_api(path, ids=None):
    m = {"product": "product", "team": "routing_destination", "urgency": "urgency_level", "escalation": "escalation_required"}
    recs = []
    for r in load(path):
        if ids and r["id"] not in ids:
            continue
        recs.append({f: (r["fields"][k]["pred"], r["fields"][k]["ref"], None) for f, k in m.items() if k in r["fields"]})
    return recs


def from_qwen(path):
    m = {"product": "product", "team": "routing_destination", "urgency": "urgency_level", "escalation": "escalation_required"}
    rs = load(path)
    recs = [{f: (r["pred"].get(k), r["ref"][k], None) for f, k in m.items() if k in r["ref"]} for r in rs]
    lat = sum(r["batch_seconds"] / r["batch_size"] for r in rs) / len(rs)
    return recs, lat, rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-card")
    ap.add_argument("--qwen-all")
    a = ap.parse_args()
    head = "| Setup | Product | Team | Urgency | Escalation | Latency / case | Cost (val set) |\n|---|---|---|---|---|---|---|"
    out = []

    # ---- credit card, 800
    v1 = [{"team": (r["fields"]["routing_destination"]["pred"], r["fields"]["routing_destination"]["ref"], r["fields"]["routing_destination"]["conf"]),
           "urgency": (r["fields"]["urgency_level"]["pred"], r["fields"]["urgency_level"]["ref"], r["fields"]["urgency_level"]["conf"]),
           "escalation": (r["fields"]["escalation_required"]["pred"], r["fields"]["escalation_required"]["ref"], r["fields"]["escalation_required"]["conf"])}
          for r in load(EV / "ckpt_typed-v1-372.jsonl")]
    pb = load(EV / "planb_allprod-v1-377.jsonl")
    pb_card = [{f: tuple(r[f]) for f in F} for r in pb if r["product"][1] == "Credit card"]
    api_card = from_api(EV / "api_gpt-5-mini_800.jsonl")
    out += ["### Credit card (800 validation cases)", "", head,
            row("Majority class", majority(v1, ["team", "urgency", "escalation"]), ["team", "urgency", "escalation"]),
            row("Laya (fine-tuned, credit card only)", v1, ["team", "urgency", "escalation"], coverage=True, latency="~0.5 s CPU", cost="$0"),
            row("Laya (fine-tuned, all products)", pb_card, F, coverage=True, latency="~2.7 s CPU", cost="$0"),
            row("ChatGPT only (gpt-5-mini)", api_card, ["team", "urgency", "escalation"], latency="p50 1.9 s", cost="$0.40")]
    if a.qwen_card:
        q, lat, _ = from_qwen(a.qwen_card)
        out.append(row("Qwen 32B only (zero-shot)", q, ["team", "urgency", "escalation"], latency=f"{lat:.1f} s GPU (batch 16)", cost="$0 (GPU time)"))

    # ---- all products, 1400
    api_all = from_api(EV / "api_gpt-5-mini_1400_allprod.jsonl")
    pb_all = [{f: tuple(r[f]) for f in F} for r in pb]
    out += ["", "### All products (1400 validation cases)", "", head,
            row("Majority class", majority(pb_all, F), F),
            row("Laya (fine-tuned, all products)", pb_all, F, coverage=True, latency="~2.7 s CPU", cost="$0"),
            row("ChatGPT only (gpt-5-mini)", api_all, F, latency="p50 2.1 s", cost="$0.95")]
    if a.qwen_all:
        q, lat, _ = from_qwen(a.qwen_all)
        out.append(row("Qwen 32B only (zero-shot)", q, F, latency=f"{lat:.1f} s GPU (batch 16)", cost="$0 (GPU time)"))
    out += ["", "Laya cells: accuracy on all cases (share of cases Laya answers without abstaining, accuracy on those). "
            "Abstained fields go to a person. Thresholds: product 0.6, team 0.72, urgency 0.6, escalation 0.57."]
    text = "\n".join(out)
    (EV / "compare_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
