"""Plan B data: all four products from Development (Heldout and its overlaps excluded).

Validation keeps v1's 800 credit-card cases unchanged and adds a stratified non-card sample, so the
card numbers stay directly comparable with v1. Writes data/plan_b/{train,val}.jsonl, questions.json,
splits.csv (id -> split) and manifest.json.

    .venv\\Scripts\\python scripts\\plan_b_make_data.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from workbench import config, taxonomy_all as T  # noqa: E402

VAL_NONCARD = {"Bank account or service": 400, "Money transfers": 100, "Prepaid card": 100}
SEED = 20261123


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    s = config.load()
    d = Path(s.dataset_dir)
    v1q = json.loads((ROOT / "models/typed-v1-372/questions.json").read_text(encoding="utf-8"))
    allq = T.questions(v1q)
    teams = T.all_teams(v1q)
    esc_inv = {}
    for k, v in allq["escalation_required"]["criteria"].items():
        esc_inv["No" if v.lower().startswith("routine") else "Yes"] = k

    held = read(s.heldout_csv)
    held_ids, held_txt = {r["case_id"] for r in held}, {norm(r["consumer_complaint_narrative"]) for r in held}
    dev = [r for r in read(d / "ABI_Bank_Complaints_Development_8000.csv")
           if r["consumer_complaint_narrative"].strip()
           and r["case_id"] not in held_ids and norm(r["consumer_complaint_narrative"]) not in held_txt]

    v1_val = {r["course_record_id"] for r in read(ROOT / "data/splits/val.csv")}
    v1_tune = {r["course_record_id"] for r in read(ROOT / "data/splits/tune.csv")}
    used_txt = {norm(r["consumer_complaint_narrative"]) for r in dev if r["course_record_id"] in v1_val | v1_tune}

    rng = random.Random(SEED)
    val_ids = set(v1_val)
    for product, n in VAL_NONCARD.items():
        by_team = defaultdict(list)
        for r in dev:
            if r["product"] == product:
                by_team[r["routing_destination"]].append(r)
        pool = [r for g in by_team.values() for r in g]
        rng.shuffle(pool)
        # at least one validation case per team that has >= 3 cases, then fill proportionally
        picked = []
        for team, g in sorted(by_team.items()):
            if len(g) >= 3:
                picked.append(rng.choice(g))
        for r in pool:
            if len(picked) >= n:
                break
            if r not in picked:
                picked.append(r)
        val_ids |= {r["course_record_id"] for r in picked}
    val_txt = {norm(r["consumer_complaint_narrative"]) for r in dev if r["course_record_id"] in val_ids}

    out = ROOT / "data/plan_b"
    out.mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "val": []}
    split_of = {}
    for r in dev:
        rid = r["course_record_id"]
        if rid in val_ids:
            split = "val"
        elif rid in v1_tune or norm(r["consumer_complaint_narrative"]) in (val_txt | used_txt):
            continue  # tune split and duplicate texts stay out of training
        else:
            split = "train"
        product, team = r["product"], r["routing_destination"]
        if team not in teams[product]:
            continue
        exp = {"product": product, T.TEAM_KEYS[product]: team, "urgency_level": r["urgency_level"],
               "escalation_required": esc_inv[r["escalation_required"]]}
        rows[split].append({"id": rid, "state": {"complaint_narrative": r["consumer_complaint_narrative"]},
                            "questions": T.questions_for_product(allq, product), "expected": exp})
        split_of[rid] = split

    for split, rs in rows.items():
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for c in rs:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (out / "questions.json").write_text(json.dumps(allq, indent=1), encoding="utf-8")
    with (out / "splits.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["course_record_id", "split"])
        w.writerows(sorted(split_of.items()))
    manifest = {
        "seed": SEED, "source": "Development 8000, all products; Heldout ids/texts excluded; v1 tune split excluded",
        "sizes": {k: len(v) for k, v in rows.items()},
        "by_product": {k: dict(Counter(c["expected"]["product"] for c in v)) for k, v in rows.items()},
        "val_team_counts": dict(Counter(next(c["expected"][q] for q in c["expected"] if q.startswith("team_")) for c in rows["val"])),
        "train_team_counts": dict(Counter(next(c["expected"][q] for q in c["expected"] if q.startswith("team_")) for c in rows["train"])),
        "train_sha256": hashlib.sha256((out / "train.jsonl").read_bytes()).hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("sizes", "by_product")}, indent=1))


if __name__ == "__main__":
    main()
