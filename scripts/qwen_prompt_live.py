"""Qwen prompt v1 vs v3 through the workbench's real path (one request at a time, rewrite off), on 20 validation
cases used in no earlier drafting test. Order alternates so load affects both prompts equally.

    DRAFT_BASE_URL in .env, DRAFT_API_KEY set, qwen_worker running:  python scripts\\qwen_prompt_live.py
"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from draft_compare import decisions  # noqa: E402
from workbench import config, handoff, rules, taxonomy  # noqa: E402

EV = ROOT / "data/eval"
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]  # noqa: E731
seen = {r["id"] for f in ("draft_input.jsonl", "draft_input_card.jsonl", "prompt_cases.jsonl") for r in load(EV / f)}
csv.field_size_limit(10**9)
src = Path(config.load().dataset_dir) / "ABI_Bank_Complaints_Development_8000.csv"
text = {r["course_record_id"]: r["consumer_complaint_narrative"] for r in csv.DictReader(open(src, encoding="utf-8-sig", newline=""))}
pool = [r for r in load(EV / "planb_allprod-v1-377.jsonl") if r["id"] not in seen]
rng = random.Random(1130)
card, other = [r for r in pool if r["product"][1] == "Credit card"], [r for r in pool if r["product"][1] != "Credit card"]
with open(EV / "qwen_prompt_live.jsonl", "w", encoding="utf-8") as out:
    for n, r in enumerate(rng.sample(card, 10) + rng.sample(other, 10)):
        d = decisions(r)
        for v in (("v1", "v3") if n % 2 else ("v3", "v1")):
            s = config.Settings(draft_backend="dgx-queue", draft_model="qwen2.5-32b-instruct", draft_timeout=400,
                                draft_rule_retry=False, draft_prompt=v)
            rec = {"id": r["id"], "prompt": v, "complaint": text[r["id"]], "decision": d}
            try:
                x = handoff.generate_handoff(text[r["id"]], d, taxonomy.GUIDANCE.get(d["routing_destination"] or ""), s)
                rec.update(draft=x["draft"], seconds=x["latency_ms"] / 1000, tokens=x["meta"]["usage"]["completion_tokens"],
                           rules=rules.summary(rules.check(text[r["id"]], x["draft"])))
            except handoff.DraftError as e:
                rec["error"] = str(e)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(n, v, rec.get("seconds"), rec.get("tokens"), rec.get("rules"), rec.get("error", ""), flush=True)
