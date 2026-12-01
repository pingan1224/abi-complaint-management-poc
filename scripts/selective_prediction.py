"""Coverage vs accuracy when Laya only answers above a confidence threshold (validation sets only).

    .venv\\Scripts\\python scripts\\selective_prediction.py
Writes data/eval/selective_prediction.json and prints markdown tables.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "data/eval"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def card_only():
    out = []
    for r in load(EV / "ckpt_typed-v1-372.jsonl"):
        f = r["fields"]
        out.append({k: (f[s]["pred"] == f[s]["ref"], f[s]["conf"] or 0.0)
                    for k, s in (("team", "routing_destination"), ("urgency", "urgency_level"), ("escalation", "escalation_required"))})
    return out


def all_products():
    out = []
    for r in load(EV / "planb_allprod-v1-377.jsonl"):
        # the team is only usable if the product was confident too: use the lower of the two confidences
        team_conf = min(r["team"][2] or 0.0, r["product"][2] or 0.0)
        out.append({"team": (r["team"][0] == r["team"][1], team_conf),
                    "urgency": (r["urgency"][0] == r["urgency"][1], r["urgency"][2] or 0.0),
                    "escalation": (r["escalation"][0] == r["escalation"][1], r["escalation"][2] or 0.0)})
    return out


def curve(pairs):
    """pairs: (correct, conf). Returns list of (threshold, coverage, accuracy) over distinct cutoffs."""
    s = sorted(pairs, key=lambda x: -x[1])
    pts, hits = [], 0
    for i, (ok, c) in enumerate(s, 1):
        hits += ok
        if i == len(s) or s[i][1] < c:
            pts.append((c, i / len(s), hits / i))
    return pts


def at_accuracy(pts, target):
    ok = [p for p in pts if p[2] >= target]
    return max(ok, key=lambda p: p[1]) if ok else None


def at_coverage(pts, cov):
    ok = [p for p in pts if p[1] >= cov]
    return min(ok, key=lambda p: p[1]) if ok else pts[-1]


def joint(recs, thr):
    sel = [r for r in recs if all(r[f][1] >= thr[f] for f in thr)]
    return len(sel) / len(recs), (sum(all(r[f][0] for f in thr) for r in sel) / len(sel) if sel else None)


def report(name, recs):
    lines = [f"### {name} (n={len(recs)})", "",
             "| Field | Accuracy, all cases | Coverage at 90% accuracy (threshold) | Coverage at 95% accuracy (threshold) | Accuracy at 50% / 70% / 90% coverage |",
             "|---|---|---|---|---|"]
    res, thr90 = {}, {}
    for f in ("team", "urgency", "escalation"):
        pts = curve([r[f] for r in recs])
        a90, a95 = at_accuracy(pts, 0.90), at_accuracy(pts, 0.95)
        covs = [at_coverage(pts, c)[2] for c in (0.5, 0.7, 0.9)]
        thr90[f] = a90[0] if a90 else 1.01
        fmt = lambda p: f"{p[1]:.0%} (≥{p[0]:.2f})" if p else "not reached"  # noqa: E731
        lines.append(f"| {f} | {pts[-1][2]:.3f} | {fmt(a90)} | {fmt(a95)} | " + " / ".join(f"{x:.3f}" for x in covs) + " |")
        res[f] = {"accuracy_all": pts[-1][2], "at90": a90, "at95": a95, "acc_at_cov": dict(zip(["50", "70", "90"], covs))}
    all_right = sum(all(r[f][0] for f in ("team", "urgency", "escalation")) for r in recs) / len(recs)
    cov, acc = joint(recs, thr90)
    lines += ["", f"All three fields right on all cases: {all_right:.3f}. "
                  f"With each field at its 90%-accuracy threshold, Laya fills all three fields for {cov:.0%} of cases, "
                  f"and all three are right on {acc:.3f} of those." if acc is not None else "", ""]
    res["joint"] = {"all_right": all_right, "thresholds": thr90, "coverage_all_confident": cov, "all_right_when_confident": acc}
    return "\n".join(lines), res


def main():
    out, data = [], {}
    for name, recs in (("Laya（微调后，只用信用卡）— credit card", card_only()), ("Laya（微调后，全产品）— all products", all_products())):
        text, res = report(name, recs)
        out.append(text)
        data[name] = res
    (EV / "selective_prediction.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
