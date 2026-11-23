"""Run the demo cases end to end (Laya triage -> draft -> rule checks) and save a JSON record.

    .venv\\Scripts\\python scripts\\run_demo_cases.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from workbench import config, handoff, laya_client, rules, taxonomy  # noqa: E402

CASES = {
    "duplicate": "I only bought one thing at the same store yesterday, but my statement shows two identical charges from that store.",
    "unauthorized_38_today": "Today I saw a $38 charge on my credit card that I did not make.",
    "insufficient": "There is a problem with my bill. Can you please take a look?",
    "unauthorized_52_yesterday": "Yesterday I found a $52 charge on my card that I did not make.",
}


def main():
    s = config.load()
    out = {"config": s.public(), "run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": {}}
    for name, text in CASES.items():
        tri = laya_client.triage(text, s)
        decision = {f: (None if v["needs_review"] else v["value"]) for f, v in tri["fields"].items()}
        rec = {"complaint": text, "laya_ms": tri["latency_ms"], "checkpoint": tri["checkpoint"],
               "triage": {f: {k: v[k] for k in ("value", "confidence", "needs_review", "review_reason")} for f, v in tri["fields"].items()},
               "decision_used_for_draft": decision}
        try:
            d = handoff.generate_handoff(text, decision, taxonomy.GUIDANCE.get(decision["routing_destination"] or ""), s)
            rec.update(draft=d["draft"], draft_ms=d["latency_ms"], draft_model=d["model"],
                       rules=rules.check(text, d["draft"]))
        except handoff.DraftError as e:
            rec["draft_error"] = str(e)
        out["cases"][name] = rec
        print(f"\n## {name}  laya {rec['laya_ms']} ms  draft {rec.get('draft_ms')} ms")
        for f, v in rec["triage"].items():
            print(f"  {f:20s} {v['value']!s:26s} conf={v['confidence'] and round(v['confidence'], 2)} review={v['needs_review']}")
        if "draft" in rec:
            print("  report:", rec["draft"]["customer_report"])
            print("  missing:", rec["draft"]["missing_information"])
            print("  next:", rec["draft"]["next_action"])
            print("  rules:", [(r["rule"], r["status"]) for r in rec["rules"]])
        else:
            print("  DRAFT ERROR:", rec["draft_error"])
    path = ROOT / "reports" / "demo_cases_finetuned.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nsaved", path)


if __name__ == "__main__":
    main()
