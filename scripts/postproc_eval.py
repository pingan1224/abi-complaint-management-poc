"""Two post-processing ideas on saved predictions of Laya（微调后，全产品）(job 377), no inference:
1) confidence thresholds below which team / urgency go to a human; 2) keyword rule forcing escalation=Yes.

    postproc_eval.py val      -> picks thresholds on the 1400 validation cases only, writes data/postproc/frozen.json
    postproc_eval.py heldout  -> applies frozen.json once to data/heldout/triage.jsonl, writes data/postproc/heldout.json
"""
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from workbench import config  # noqa: E402

csv.field_size_limit(10**9)
OUT = ROOT / "data/postproc"
OUT.mkdir(exist_ok=True)
CUR = {"team": 0.72, "product": 0.60, "urgency": 0.60}  # workbench today
# Targets fixed before Heldout: the highest coverage whose validation accuracy on covered cases reaches the target.
TARGET = {"team": 0.80, "urgency": 0.70}
# Rules chosen on validation only. "broad" = the user's wording (unauthorized / fraud / not recognised, plus relatives).
RULES = {
    "broad": r"un-?authori[sz]ed|not authori[sz]e|n'?t authori[sz]e|never authori[sz]ed|"
             r"without (?:my|our) (?:authori[sz]ation|permission|consent|knowledge)|\bfraud|\bscam|\bstol(?:e|en)\b|identity theft|"
             r"(?:do|did) ?n'?t (?:recogni[sz]e|make|know)|not recogni[sz]e|never (?:made|opened|applied|ordered)|"
             r"did not (?:make|apply|open|request)|was not me",
    "narrow": r"\bfraud|\bscam|identity theft|\bstolen\b",
}
PRODS = ["Credit card", "Bank account or service", "Prepaid card", "Money transfers"]


def norm(t):
    return t.replace(" n't", "n't").replace(" N'T", "n't").lower()


def load(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def val_recs():
    txt = {c["id"]: c["state"]["complaint_narrative"] for c in load(ROOT / "data/plan_b/val.jsonl")}
    return [{"prod": r["product"][1], "product": r["product"], "team": r["team"], "urg": r["urgency"], "esc": r["escalation"],
             "text": txt[r["id"]]} for r in load(ROOT / "data/eval/planb_allprod-v1-377.jsonl")]


def held_recs():
    with open(config.load().heldout_csv, encoding="utf-8-sig", newline="") as f:
        rows = {r["course_record_id"]: r for r in csv.DictReader(f)}
    out = []
    for t in load(ROOT / "data/heldout/triage.jsonl"):
        f, r = t["fields"], rows[t["id"]]

        def g(k):
            return f[k]["value"], r[k], f[k]["confidence"]
        out.append({"prod": r["product"], "product": g("product"), "team": g("routing_destination"),
                    "urg": g("urgency_level"), "esc": g("escalation_required"), "text": r["consumer_complaint_narrative"]})
    return out


def score(r):  # the team is only usable if the product is confident too
    return min(r["team"][2] or 0, r["product"][2] or 0)


def uscore(r):
    return r["urg"][2] or 0


def t_ok(r):
    return r["team"][0] == r["team"][1]


def u_ok(r):
    return r["urg"][0] == r["urg"][1]


def mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 3) if xs else None


def ci(hits, n=2000):
    if not hits:
        return None
    rng = random.Random(1)
    s = sorted(sum(rng.choices(hits, k=len(hits))) / len(hits) for _ in range(n))
    return [round(s[int(n * .025)], 3), round(s[int(n * .975)], 3)]


def pick(recs, sc, ok, target):
    s, best, hit = sorted(recs, key=sc, reverse=True), None, 0
    for i, r in enumerate(s, 1):
        hit += ok(r)
        if (i == len(s) or sc(s[i]) < sc(r)) and hit / i >= target:
            best = sc(r)
    return best


def curve(recs, sc, ok):
    return [(i / 20, mean(sc(r) >= i / 20 for r in recs), mean(ok(r) for r in recs if sc(r) >= i / 20)) for i in range(6, 20)]


def stats(recs, th):
    if th is None:
        keep_t = lambda r: r["team"][2] >= CUR["team"] and r["product"][2] >= CUR["product"]  # noqa: E731
        keep_u = lambda r: uscore(r) >= CUR["urgency"]  # noqa: E731
    else:
        keep_t = lambda r: score(r) >= th["team"]  # noqa: E731
        keep_u = lambda r: uscore(r) >= th["urgency"]  # noqa: E731
    o = {}
    for k, keep, ok in (("team", keep_t, t_ok), ("urg", keep_u, u_ok)):
        kept = [ok(r) for r in recs if keep(r)]
        o[k] = {"cov": mean(keep(r) for r in recs), "acc_kept": mean(kept), "ci": ci(kept), "acc_all": mean(map(ok, recs))}
    both = [r for r in recs if keep_t(r) and keep_u(r)]
    o["both"] = {"cov": round(len(both) / len(recs), 3), "both_right": mean(t_ok(r) and u_ok(r) for r in both)}
    crit = [r for r in recs if r["urg"][1] == "Critical"]
    o["critical"] = {"n": len(crit), "kept": sum(map(keep_u, crit)), "kept_and_wrong": sum(keep_u(r) and not u_ok(r) for r in crit)}
    return o


def escalated(r, rule):
    return r["esc"][0] == "Yes" or bool(rule and re.search(RULES[rule], norm(r["text"])))


def esc_stats(recs, rule):
    yes = [r for r in recs if r["esc"][1] == "Yes"]
    no = [r for r in recs if r["esc"][1] != "Yes"]
    flips = [r for r in recs if r["esc"][0] != "Yes" and escalated(r, rule)]
    return {"acc": mean(escalated(r, rule) == (r["esc"][1] == "Yes") for r in recs), "recall": mean(escalated(r, rule) for r in yes),
            "missed": sum(not escalated(r, rule) for r in yes), "n_yes": len(yes), "false_esc": sum(escalated(r, rule) for r in no),
            "n_no": len(no), "flips": len(flips), "flips_right": sum(r["esc"][1] == "Yes" for r in flips)}


def combined(recs, th, rule):
    k = [r for r in recs if score(r) >= th["team"] and uscore(r) >= th["urgency"]]
    tk = [r for r in recs if score(r) >= th["team"]]

    def e_ok(r):
        return escalated(r, rule) == (r["esc"][1] == "Yes")
    return {"cov_team_urg": round(len(k) / len(recs), 3), "all3_right": mean(t_ok(r) and u_ok(r) and e_ok(r) for r in k),
            "cov_team": round(len(tk) / len(recs), 3), "team_esc_right": mean(t_ok(r) and e_ok(r) for r in tk)}


def block(rs, th):
    return {"n": len(rs), "current": stats(rs, None), "proposed": stats(rs, th),
            "esc": {k: esc_stats(rs, None if k == "none" else k) for k in ("none", "narrow", "broad")},
            "combo": {k: combined(rs, th, None if k == "none" else k) for k in ("none", "narrow", "broad")}}


def main():
    if sys.argv[1] == "val":
        recs = val_recs()
        th = {"team": pick(recs, score, t_ok, TARGET["team"]), "urgency": pick(recs, uscore, u_ok, TARGET["urgency"])}
        fz = {"thresholds": th, "targets": TARGET, "rules": RULES}
        fz["sha256"] = hashlib.sha256(json.dumps([th, RULES]).encode()).hexdigest()
        (OUT / "frozen.json").write_text(json.dumps(fz, indent=1), encoding="utf-8")
    else:
        if (OUT / "heldout.json").exists():
            sys.exit("heldout.json already exists (one application only)")
        recs = held_recs()
        fz = json.loads((OUT / "frozen.json").read_text(encoding="utf-8"))
        th = fz["thresholds"]
        assert fz["sha256"] == hashlib.sha256(json.dumps([th, RULES]).encode()).hexdigest(), "rules differ from frozen.json"
    res = {"frozen": fz, "curve_team": curve(recs, score, t_ok), "curve_urgency": curve(recs, uscore, u_ok), "all": block(recs, th)}
    res.update({p: block([r for r in recs if r["prod"] == p], th) for p in PRODS})
    (OUT / f"{sys.argv[1]}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
