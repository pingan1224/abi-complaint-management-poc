"""Build laya-train JSONL from the splits: one case per complaint, three questions, `expected` labels.

    .venv\\Scripts\\python scripts\\build_finetune_data.py --variant v0 [--with-balanced]

Writes data/finetune/train.jsonl and data/finetune/val.jsonl (val is for evaluation only).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from tune_criteria import ESC_MAPS, questions  # noqa: E402
from workbench import taxonomy  # noqa: E402


def rows(name):
    with open(ROOT / "data" / "splits" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def case(r, qs, esc_inv):
    exp = {"routing_destination": r["routing_destination"], "urgency_level": r["urgency_level"],
           "escalation_required": esc_inv[r["escalation_required"]]}
    if exp["routing_destination"] not in qs["routing_destination"]["criteria"]:
        return None
    return {"id": r["course_record_id"], "state": {"complaint_narrative": r["consumer_complaint_narrative"]},
            "questions": qs, "expected": exp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v0")
    ap.add_argument("--with-balanced", action="store_true")
    a = ap.parse_args()
    qs = questions(a.variant)
    assert qs["urgency_level"]["type"] == "choice", "fine-tune data uses choice urgency"
    esc_inv = {v: k for k, v in ESC_MAPS.get(a.variant, taxonomy.ESCALATION_MAP).items()}
    out = ROOT / "data" / "finetune"
    out.mkdir(parents=True, exist_ok=True)
    train = rows("train.csv") + (rows("train_balanced.csv") if a.with_balanced else [])
    for name, src in (("train.jsonl", train), ("val.jsonl", rows("val.csv"))):
        cases = [c for c in (case(r, qs, esc_inv) for r in src) if c]
        with (out / name).open("w", encoding="utf-8") as f:
            for c in cases:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(name, len(cases), "cases")
    (out / "questions.json").write_text(json.dumps(qs, indent=1), encoding="utf-8")
    (out / "variant.txt").write_text(a.variant + ("+balanced" if a.with_balanced else ""), encoding="utf-8")


if __name__ == "__main__":
    main()
