"""Measure the workbench's real drafting path (dgx-queue Qwen 32B, one request at a time, rule-check retry)
on the first N cases of data/eval/draft_input.jsonl (Laya fine-tuned all-products decisions).

    (DRAFT_BACKEND=dgx-queue, DRAFT_BASE_URL, DRAFT_API_KEY set)  .venv\\Scripts\\python scripts\\qwen_workbench_check.py --n 30
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from workbench import config, handoff, rules  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    s = config.load()
    rows = [json.loads(l) for l in open(ROOT / "data/eval/draft_input.jsonl", encoding="utf-8")]
    rows = rows[: a.n // 2] + rows[50: 50 + a.n - a.n // 2]  # half credit card, half other products
    out, res = [], []
    for i, r in enumerate(rows, 1):
        p = json.loads(r["payload"])
        try:
            d = handoff.generate_handoff(p["complaint"], p["triage_decision"], p["team_guidance"], s)
            first = d["meta"]["attempts"][0]["rules"]
            final = rules.summary(rules.check(p["complaint"], d["draft"]))
            rec = {"id": r["id"], "latency_s": d["latency_ms"] / 1000, "first": first, "final": final,
                   "retried": len(d["meta"]["attempts"]) > 1, "draft": d["draft"]}
        except handoff.DraftError as e:
            rec = {"id": r["id"], "error": str(e)}
        out.append(rec)
        print(i, rec.get("latency_s"), rec.get("first"), "->", rec.get("final"), rec.get("error", ""), flush=True)
    path = ROOT / "data/eval/qwen_workbench_check.jsonl"
    path.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n", encoding="utf-8")
    ok = [o for o in out if "error" not in o]
    lat = sorted(o["latency_s"] for o in ok)
    summ = {"n": len(out), "errors": len(out) - len(ok),
            "first_attempt": {k: sum(o["first"] == k for o in ok) for k in ("pass", "warn", "fail")},
            "after_retry": {k: sum(o["final"] == k for o in ok) for k in ("pass", "warn", "fail")},
            "retried": sum(o["retried"] for o in ok),
            "latency_p50_s": round(statistics.median(lat), 1) if lat else None,
            "latency_max_s": round(lat[-1], 1) if lat else None,
            "latency_no_retry_p50_s": round(statistics.median([o["latency_s"] for o in ok if not o["retried"]] or [0]), 1)}
    (ROOT / "data/eval/qwen_workbench_check_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
