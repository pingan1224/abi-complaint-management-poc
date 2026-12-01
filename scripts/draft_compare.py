"""Draft-generation comparison: same Laya decisions, drafted by the API model and by Qwen 32B.

    1) prepare:  .venv\\Scripts\\python scripts\\draft_compare.py prepare --laya data\\eval\\planb_allprod-v1-377.jsonl --n 100
       -> scripts\\dgx\\draft_input.jsonl (upload to the DGX) and data\\eval\\draft_input.jsonl
    2) api:      .venv\\Scripts\\python scripts\\draft_compare.py api          (OPENAI_API_KEY needed)
    3) score:    .venv\\Scripts\\python scripts\\draft_compare.py score --qwen data\\eval\\qwen32-draft-<job>.jsonl

Decisions are Laya's (plan B) with abstained fields left null, as the workbench would send them.
Inputs, system prompt and JSON schema fields are exactly the workbench's (workbench/handoff.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from workbench import config, handoff, rules, taxonomy  # noqa: E402

THRESH = {"product": 0.6, "team": {"Credit card": 0.72}, "team_default": 0.6, "urgency": 0.6, "escalation": 0.57}
JSON_NOTE = ("\n\nReturn only one JSON object with keys customer_report (string), missing_information "
             "(array of strings) and next_action (string).")


def decisions(rec):
    p, _, pc = rec["product"]
    t, _, tc = rec["team"]
    u, _, uc = rec["urgency"]
    e, _, ec = rec["escalation"]
    prod_ok = pc is not None and pc >= THRESH["product"]
    team_thr = THRESH["team"].get(p, THRESH["team_default"])
    return {"product": p if prod_ok else None,
            "routing_destination": t if prod_ok and tc is not None and tc >= team_thr else None,
            "urgency_level": u if uc is not None and uc >= THRESH["urgency"] else None,
            "escalation_required": e if ec is not None and ec >= THRESH["escalation"] else None}


def prepare(a):
    recs = [json.loads(l) for l in open(a.laya, encoding="utf-8")]
    s = config.load()
    csv.field_size_limit(10**9)
    with open(Path(s.dataset_dir) / "ABI_Bank_Complaints_Development_8000.csv", encoding="utf-8-sig", newline="") as f:
        text = {r["course_record_id"]: r["consumer_complaint_narrative"] for r in csv.DictReader(f)}
    rng = random.Random(20261123)
    card = [r for r in recs if r["product"][1] == "Credit card"]
    other = [r for r in recs if r["product"][1] != "Credit card"]
    pick = rng.sample(card, a.n // 2) + rng.sample(other, a.n - a.n // 2)
    rows = []
    for r in pick:
        d = decisions(r)
        payload = handoff._payload(text[r["id"]], d, taxonomy.GUIDANCE.get(d["routing_destination"] or ""))
        rows.append({"id": r["id"], "decision": d, "system": handoff.INSTRUCTIONS + JSON_NOTE, "payload": payload})
    for path in (ROOT / "scripts/dgx/draft_input.jsonl", ROOT / "data/eval/draft_input.jsonl"):
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(len(rows), "draft inputs;", sum(any(v is None for v in r["decision"].values()) for r in rows), "with a pending field")


def prepare_card(a):
    """Credit-card combo: Laya (fine-tuned, credit card only) decisions, workbench card-mode payload (no product)."""
    recs = [json.loads(l) for l in open(a.laya, encoding="utf-8")]
    q = json.loads((ROOT / "models/typed-v1-372/questions.json").read_text(encoding="utf-8"))
    esc = {k: ("No" if v.lower().startswith("routine") else "Yes") for k, v in q["escalation_required"]["criteria"].items()}
    s = config.load()
    csv.field_size_limit(10**9)
    with open(Path(s.dataset_dir) / "ABI_Bank_Complaints_Development_8000.csv", encoding="utf-8-sig", newline="") as f:
        text = {r["course_record_id"]: r["consumer_complaint_narrative"] for r in csv.DictReader(f)}
    pick = random.Random(20261124).sample(recs, a.n)
    rows = []
    for r in pick:
        fl = r["fields"]
        ok = lambda f, t: fl[f]["conf"] is not None and fl[f]["conf"] >= t  # noqa: E731
        d = {"routing_destination": fl["routing_destination"]["pred"] if ok("routing_destination", 0.72) else None,
             "urgency_level": fl["urgency_level"]["pred"] if ok("urgency_level", 0.6) else None,
             "escalation_required": esc.get(fl["escalation_required"]["pred"]) if ok("escalation_required", 0.57) else None}
        payload = handoff._payload(text[r["id"]], d, taxonomy.GUIDANCE.get(d["routing_destination"] or ""))
        rows.append({"id": r["id"], "decision": d, "system": handoff.INSTRUCTIONS + JSON_NOTE, "payload": payload})
    for path in (ROOT / f"scripts/dgx/draft_input{a.tag}.jsonl", ROOT / f"data/eval/draft_input{a.tag}.jsonl"):
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(len(rows), "card draft inputs;", sum(any(v is None for v in r["decision"].values()) for r in rows), "with a pending field")


def api(a):
    s = config.load()
    rows = [json.loads(l) for l in open(ROOT / f"data/eval/draft_input{a.tag}.jsonl", encoding="utf-8")]
    out = []
    for r in rows:
        payload = json.loads(r["payload"])
        t0 = time.time()
        try:
            res = handoff.generate_handoff(payload["complaint"], payload["triage_decision"], payload["team_guidance"], s)
            out.append({"id": r["id"], "draft": res["draft"], "latency_ms": res["latency_ms"], "usage": res["meta"].get("usage")})
        except handoff.DraftError as e:
            out.append({"id": r["id"], "error": str(e), "latency_ms": round((time.time() - t0) * 1000)})
    with (ROOT / f"data/eval/api_drafts{a.tag}.jsonl").open("w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(len(out), "api drafts;", sum("error" in o for o in out), "errors")


def parse_qwen(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return handoff.validate(json.loads(m.group(0))) if m else None
    except (ValueError, handoff.DraftError):
        return None


def score(a):
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / f"data/eval/draft_input{a.tag}.jsonl", encoding="utf-8")}
    api_d = [json.loads(l) for l in open(ROOT / f"data/eval/api_drafts{a.tag}.jsonl", encoding="utf-8")]
    qw = [json.loads(l) for l in open(a.qwen, encoding="utf-8")]
    summary = {}
    for name, items in (("api", [(o["id"], o.get("draft"), o["latency_ms"] / 1000, o.get("usage")) for o in api_d]),
                        ("qwen", [(o["id"], parse_qwen(o["raw"]), o["batch_seconds"] / o["batch_size"], None) for o in qw])):
        ok = [(i, d) for i, d, _, _ in items if d]
        res = [rules.summary(rules.check(json.loads(rows[i]["payload"])["complaint"], d)) for i, d in ok]
        cost = None
        if name == "api":
            tin = sum((u or {}).get("input_tokens", 0) for *_, u in items)
            tout = sum((u or {}).get("output_tokens", 0) for *_, u in items)
            cost = round(tin / 1e6 * 0.25 + tout / 1e6 * 2.0, 4)
        lat = sorted(x[2] for x in items)
        summary[name] = {"n": len(items), "valid_json": len(ok), "rules_pass": res.count("pass"), "rules_warn": res.count("warn"),
                         "rules_fail": res.count("fail"), "latency_p50_s": round(statistics.median(lat), 2),
                         "latency_p95_s": round(lat[int(0.95 * (len(lat) - 1))], 2), "cost_usd": cost}
    (ROOT / f"data/eval/draft_compare_summary{a.tag}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "prepare-card", "api", "score"])
    ap.add_argument("--tag", default="", help="suffix for file names, e.g. _card")
    ap.add_argument("--laya")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--qwen")
    a = ap.parse_args()
    {"prepare": prepare, "prepare-card": prepare_card, "api": api, "score": score}[a.step](a)
