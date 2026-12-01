"""Tables for the one-time Heldout evaluation (written before any Heldout result was looked at).

    report_heldout.py -> prints JSON; also data/heldout/summary.json
Accuracy counts every case: a label outside the Laya vocabulary, or a missing prediction, is an error.
Abstention is reported separately as coverage; it does not change the accuracy.
"""
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from workbench import config, taxonomy  # noqa: E402

OUT = ROOT / "data/heldout"
FIELDS = {"product": "product", "team": "routing_destination", "urgency": "urgency_level", "escalation": "escalation_required"}
csv.field_size_limit(10**9)


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))


def f1(pairs):
    out = []
    for lab in {r for _, r in pairs}:
        tp = sum(p == lab == r for p, r in pairs)
        fp = sum(p == lab != r for p, r in pairs)
        fn = sum(r == lab != p for p, r in pairs)
        out.append(2 * tp / (2 * tp + fp + fn))
    return round(sum(out) / len(out), 3)


def ci(pairs, n=2000):
    rng = random.Random(1)
    hit = [p == r for p, r in pairs]
    s = sorted(sum(rng.choices(hit, k=len(hit))) / len(hit) for _ in range(n))
    return [round(s[int(n * .025)], 3), round(s[int(n * .975)], 3)]


def main():
    s = config.load()
    D = Path(s.dataset_dir)
    rows = {r["course_record_id"]: r for r in read(s.heldout_csv)}
    tri = {t["id"]: t for t in load(OUT / "triage.jsonl")}
    val = load(ROOT / "data/eval/planb_allprod-v1-377.jsonl")
    val_rows = {r["course_record_id"]: r for r in read(D / "ABI_Bank_Complaints_Development_8000.csv")}

    def case(rid, r, t):
        f = t["fields"] if t else None
        out = {"id": rid, "product_ref": r["product"]}
        for k, col in FIELDS.items():
            pf = f[col] if f else {"value": None, "needs_review": True}
            out[k] = (pf["value"], r[col], pf["needs_review"])
        key = taxonomy.TEAM_KEYS.get(r["product"])
        out["team_given_true_product"] = ((t or {}).get("team_answers", {}).get(key), r["routing_destination"], False)
        return out

    recs = [case(i, r, tri.get(i)) for i, r in rows.items()]
    esc_yes = [r for r in recs if r["escalation"][1] == "Yes"]
    all_labels = {
        k: Counter(r[k][1] for r in recs).most_common(3) for k in ("product", "team", "urgency", "escalation")}

    def block(rs):
        out = {"n": len(rs)}
        for k in ("product", "team", "team_given_true_product", "urgency", "escalation"):
            pairs = [(r[k][0], r[k][1]) for r in rs]
            maj = Counter(b for _, b in pairs).most_common(1)[0]
            out[k] = {"acc": round(sum(a == b for a, b in pairs) / len(pairs), 3), "majority": round(maj[1] / len(pairs), 3),
                      "majority_label": maj[0], "macro_f1": f1(pairs), "ci95": ci(pairs)}
            if k != "team_given_true_product":
                cov = [(r[k][0], r[k][1]) for r in rs if not r[k][2]]
                out[k]["not_abstained"] = round(len(cov) / len(pairs), 3)
                out[k]["acc_not_abstained"] = round(sum(a == b for a, b in cov) / len(cov), 3) if cov else None
        y = [r for r in rs if r["escalation"][1] == "Yes"]
        out["escalation_yes_recall"] = round(sum(r["escalation"][0] == "Yes" for r in y) / len(y), 3) if y else None
        cr = [r for r in rs if r["urgency"][1] == "Critical"]
        out["critical_recall"] = round(sum(r["urgency"][0] == "Critical" for r in cr) / len(cr), 3) if cr else None
        return out

    def vblock(rs):
        out = {"n": len(rs)}
        for k in ("product", "team", "team_given_true_product", "urgency", "escalation"):
            pairs = [(r[k][0], r[k][1]) for r in rs]
            out[k] = {"acc": round(sum(a == b for a, b in pairs) / len(pairs), 3),
                      "majority": round(Counter(b for _, b in pairs).most_common(1)[0][1] / len(pairs), 3)}
        return out

    bal = read(D / "ABI_Bank_Complaints_Balanced_8000.csv")
    bal_ids, bal_txt = {r["case_id"] for r in bal}, {norm(r["consumer_complaint_narrative"]) for r in bal}
    in_bal = [r for r in recs if rows[r["id"]]["case_id"] in bal_ids]
    not_bal = [r for r in recs if rows[r["id"]]["case_id"] not in bal_ids]
    tr_txt = {norm(json.loads(l)["state"]["complaint_narrative"]) for l in open(ROOT / "data/plan_b/train.jsonl", encoding="utf-8")}
    out = {
        "n_heldout": len(rows), "n_triaged": len(tri), "missing": len(rows) - len(tri),
        "truncated": sum(bool(t["truncated"]) for t in tri.values()),
        "label_top3": all_labels,
        "team_not_in_laya_vocab": Counter(r["routing_destination"] for r in rows.values() if r["routing_destination"] not in taxonomy.PRODUCT_OF_TEAM),
        "all": block(recs), "by_product": {p: block([r for r in recs if r["product_ref"] == p]) for p in Counter(r["product_ref"] for r in recs)},
        "by_label_status": {p: {"n": len(x), **{k: round(sum(r[k][0] == r[k][1] for r in x) / len(x), 3) for k in FIELDS}}
                            for p in Counter(rows[r["id"]]["label_status"] for r in recs)
                            for x in [[r for r in recs if rows[r["id"]]["label_status"] == p]]},
        "in_balanced": block(in_bal), "not_in_balanced": block(not_bal),
        "text_overlap": {"train": sum(norm(r["consumer_complaint_narrative"]) in tr_txt for r in rows.values()),
                         "balanced_text": sum(norm(r["consumer_complaint_narrative"]) in bal_txt for r in rows.values())},
        "validation_all": vblock(val), "validation_by_product": {p: vblock([r for r in val if r["product"][1] == p]) for p in Counter(r["product"][1] for r in val)},
        "n_escalation_yes": len(esc_yes),
        "confusions_team": [f"{b} -> {a}: {n}" for (a, b), n in Counter((r["team"][0], r["team"][1]) for r in recs if r["team"][0] != r["team"][1]).most_common(10)],
        "product_confusion": [f"{b} -> {a}: {n}" for (a, b), n in Counter((r["product"][0], r["product"][1]) for r in recs if r["product"][0] != r["product"][1]).most_common(6)],
        "team_abstained": sum(r["team"][2] for r in recs), "any_field_review": sum(any(r[k][2] for k in FIELDS) for r in recs),
    }
    dpath = OUT / "drafts.jsonl"
    if dpath.exists():
        dr = load(dpath)
        ok = [d for d in dr if "draft" in d]
        st = {k: Counter(d[k] for d in ok) for k in ("rules", "first_rules")}
        fr = Counter(c["rule"] for d in ok for c in d["checks"] if c["status"] == "fail")
        tin = sum((u or {}).get("input_tokens", 0) for d in ok for u in d["usages"])
        tout = sum((u or {}).get("output_tokens", 0) for d in ok for u in d["usages"])
        lat = sorted(d["latency_ms"] for d in ok)
        dstat = {"n": len(dr), "valid": len(ok), "errors": [d.get("error") for d in dr if "error" in d][:10],
                 "errors_n": len(dr) - len(ok), "rules_final": st["rules"], "rules_before_rewrite": st["first_rules"],
                 "rewrites": sum(d["attempts"] > 1 for d in ok), "fail_rules": fr, "tokens_in": tin, "tokens_out": tout,
                 "cost_usd": round(sum(d["cost"] for d in ok), 3), "cost_per_case_usd": round(sum(d["cost"] for d in ok) / max(1, len(ok)), 5),
                 "latency_p50_s": lat[len(lat) // 2] / 1000 if lat else None, "latency_p95_s": lat[int(.95 * len(lat))] / 1000 if lat else None,
                 "model": Counter(d["model"] for d in ok)}
        dstat["by_product"] = {p: {"n": len(x), "fail": sum(d["rules"] == "fail" for d in x)}
                               for p in out["by_product"] for x in [[d for d in ok if rows[d["id"]]["product"] == p]]}
        out["drafts"] = dstat
    txt = json.dumps(out, indent=1, ensure_ascii=False, default=str)
    (OUT / "summary.json").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
