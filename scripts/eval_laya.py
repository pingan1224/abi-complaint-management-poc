"""Baseline evaluation of Laya triage against the course reference labels.

    .venv\\Scripts\\python scripts\\eval_laya.py --csv <file.csv> [--scope card|all] [--n 1000] [--exclude-ids heldout.csv]

scope=card : credit-card records only, 11 routing options (what the workbench uses)
scope=all  : all records, 26 routing options

Input to Laya is the complaint narrative only (no product or label fields).
Per-record results go to data/eval/<tag>.jsonl and a summary to data/eval/<tag>.summary.json.
Records whose split is Heldout are refused unless --allow-heldout.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from workbench import config, laya_client, taxonomy  # noqa: E402

FIELDS = list(taxonomy.FIELDS)


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def macro_f1(pairs, labels):
    f1s = []
    for lab in labels:
        tp = sum(p == lab and r == lab for p, r in pairs)
        fp = sum(p == lab and r != lab for p, r in pairs)
        fn = sum(p != lab and r == lab for p, r in pairs)
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else 0.0


def summarize(recs, scope):
    out = {}
    for f in FIELDS:
        pairs = [(r["fields"][f]["pred"], r["fields"][f]["ref"]) for r in recs]
        refs = Counter(ref for _, ref in pairs)
        n = len(pairs)
        covered = [r for r in recs if not r["fields"][f]["needs_review"]]
        cpairs = [(r["fields"][f]["pred"], r["fields"][f]["ref"]) for r in covered]
        labels = sorted(refs)
        per_class = {lab: {"n": refs[lab], "recall": round(sum(p == lab for p, r in pairs if r == lab) / refs[lab], 3)} for lab in labels}
        out[f] = {
            "n": n,
            "accuracy": round(sum(p == r for p, r in pairs) / n, 3),
            "macro_f1": round(macro_f1(pairs, labels), 3),
            "majority_baseline": round(refs.most_common(1)[0][1] / n, 3),
            "majority_label": refs.most_common(1)[0][0],
            "coverage": round(len(covered) / n, 3),
            "accuracy_on_covered": round(sum(p == r for p, r in cpairs) / len(cpairs), 3) if cpairs else None,
            "pred_distribution": dict(Counter(p for p, _ in pairs).most_common()),
            "ref_distribution": dict(refs.most_common()),
            "per_class_recall": per_class,
            "top_confusions": [f"{r} -> {p}: {c}" for (p, r), c in Counter((p, r) for p, r in pairs if p != r).most_common(8)],
        }
    out["_run"] = {
        "records": len(recs),
        "truncated": sum(bool(r["truncated"]) for r in recs),
        "latency_ms_median": sorted(r["latency_ms"] for r in recs)[len(recs) // 2] if recs else None,
        "checkpoints": dict(Counter(r["checkpoint"] for r in recs)),
    }
    if scope == "all":
        out["_run"]["routing_accuracy_by_product"] = {
            prod: round(sum(r["fields"]["routing_destination"]["pred"] == r["fields"]["routing_destination"]["ref"]
                            for r in recs if r["product"] == prod) / max(1, sum(r["product"] == prod for r in recs)), 3)
            for prod in sorted({r["product"] for r in recs})}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--scope", choices=["card", "all"], default="card")
    ap.add_argument("--n", type=int, default=0, help="0 = all eligible records")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--exclude-ids", help="CSV whose case_id values are excluded (e.g. the Heldout file)")
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    rows = [r for r in read(args.csv) if r["consumer_complaint_narrative"].strip()]
    if any("heldout" in r["dataset_split"].lower() for r in rows) and not args.allow_heldout:
        sys.exit("Refusing Heldout records without --allow-heldout.")
    excluded = 0
    if args.exclude_ids:
        ban = {r["case_id"] for r in read(args.exclude_ids)}
        before = len(rows)
        rows = [r for r in rows if r["case_id"] not in ban]
        excluded = before - len(rows)
    if args.scope == "card":
        rows = [r for r in rows if r["product"] == "Credit card"]
    random.Random(args.seed).shuffle(rows)
    if args.n:
        rows = rows[: args.n]

    settings = config.load()
    tag = args.tag or f"{Path(args.csv).stem}_{args.scope}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = Path(__file__).resolve().parent.parent / "data" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    recs, errors = [], 0
    with (out_dir / f"{tag}.jsonl").open("w", encoding="utf-8") as out:
        for i, r in enumerate(rows, 1):
            try:
                res = laya_client.triage(r["consumer_complaint_narrative"], settings, args.scope)
            except laya_client.LayaError as e:
                errors += 1
                out.write(json.dumps({"id": r["course_record_id"], "error": str(e)}) + "\n")
                continue
            rec = {"id": r["course_record_id"], "case_id": r["case_id"], "product": r["product"],
                   "label_status": r["label_status"], "latency_ms": res["latency_ms"], "truncated": res["truncated"],
                   "checkpoint": res["checkpoint"], "fields": {}}
            for f in FIELDS:
                p = res["fields"][f]
                rec["fields"][f] = {"pred": p["value"], "ref": r[f], "conf": p["confidence"], "needs_review": p["needs_review"]}
            recs.append(rec)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(rows)}", file=sys.stderr, flush=True)

    summary = summarize(recs, args.scope)
    summary["_run"].update(csv=Path(args.csv).name, scope=args.scope, seed=args.seed, n_requested=args.n,
                           excluded_by_id=excluded, errors=errors, config=settings.public())
    (out_dir / f"{tag}.summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n== {tag}  records={len(recs)} errors={errors} excluded={excluded} truncated={summary['_run']['truncated']}")
    for f in FIELDS:
        s = summary[f]
        print(f"{f:20s} acc {s['accuracy']:.3f} (majority {s['majority_baseline']:.3f}) macroF1 {s['macro_f1']:.3f} "
              f"| coverage {s['coverage']:.3f} acc@covered {s['accuracy_on_covered']}")


if __name__ == "__main__":
    main()
