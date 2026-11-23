"""Fixed, leakage-checked splits for tuning and fine-tuning (credit-card scope).

Source: Development 8000 only (Balanced optional for extra training rows).
* Records whose case_id appears in Heldout are dropped.
* Records are grouped by normalized narrative so duplicate texts never straddle splits.
Writes data/splits/{tune,val,train}.csv (+ train_balanced.csv) and a manifest with ID lists.

    .venv\\Scripts\\python scripts\\make_splits.py --data-dir "<06_Final>\\file"
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "splits"


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--val", type=int, default=800)
    ap.add_argument("--tune", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261122)
    a = ap.parse_args()
    d = Path(a.data_dir)
    heldout = {r["case_id"] for r in read(d / "ABI_Bank_Complaints_Heldout_Evaluation_1500.csv")}
    heldout_text = {norm(r["consumer_complaint_narrative"]) for r in read(d / "ABI_Bank_Complaints_Heldout_Evaluation_1500.csv")}
    dev = [r for r in read(d / "ABI_Bank_Complaints_Development_8000.csv")
           if r["product"] == "Credit card" and r["consumer_complaint_narrative"].strip()]
    n0 = len(dev)
    dev = [r for r in dev if r["case_id"] not in heldout and norm(r["consumer_complaint_narrative"]) not in heldout_text]

    groups = defaultdict(list)
    for r in dev:
        groups[hashlib.sha1(norm(r["consumer_complaint_narrative"]).encode()).hexdigest()].append(r)
    keys = sorted(groups)
    random.Random(a.seed).shuffle(keys)
    val, tune, train = [], [], []
    for k in keys:
        tgt = val if len(val) < a.val else tune if len(tune) < a.tune else train
        tgt.extend(groups[k])

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("val.csv", val), ("tune.csv", tune), ("train.csv", train)):
        write(name, rows)

    used_text = {norm(r["consumer_complaint_narrative"]) for r in val + tune}
    bal = [r for r in read(d / "ABI_Bank_Complaints_Balanced_8000.csv")
           if r["product"] == "Credit card" and r["consumer_complaint_narrative"].strip()
           and r["case_id"] not in heldout and norm(r["consumer_complaint_narrative"]) not in heldout_text
           and norm(r["consumer_complaint_narrative"]) not in used_text]
    write("train_balanced.csv", bal)

    manifest = {
        "seed": a.seed, "source": "Development 8000, product == Credit card",
        "dev_card_records": n0, "dropped_heldout_overlap": n0 - len(dev), "duplicate_text_groups": sum(len(g) > 1 for g in groups.values()),
        "sizes": {"val": len(val), "tune": len(tune), "train": len(train), "train_balanced_extra": len(bal)},
        "ids": {"val": [r["course_record_id"] for r in val], "tune": [r["course_record_id"] for r in tune]},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print({k: v for k, v in manifest.items() if k != "ids"})


if __name__ == "__main__":
    main()
