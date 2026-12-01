"""Before/after comparison of the drafting prompts (validation cases only, no Heldout).

    prompt_compare.py prepare                 -> data/eval/prompt_cases.jsonl  (30 tuning + 30 fresh cases)
    prompt_compare.py chatgpt --prompt v1|v2 [--part tune|fresh]
    prompt_compare.py qwen-input              -> scripts/dgx/draft_input_prompt.jsonl (both prompts, both parts)
    prompt_compare.py score

"tune" is the same 30 cases as qwen_workbench_check.py; "fresh" is 30 cases from neither earlier drafting
comparison, to be looked at only once the prompts are frozen. The automatic rewrite is OFF, so the numbers
compare prompts and nothing else. The rule checker is unchanged from the earlier reports.
"""
import argparse
import csv
import json
import random
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from workbench import config, handoff, rules, taxonomy  # noqa: E402

EV = ROOT / "data/eval"
CASES = EV / "prompt_cases.jsonl"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def save(p, rows):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def prepare(a):
    from draft_compare import decisions
    old = load(EV / "draft_input.jsonl")
    tune = old[:15] + old[50:65]
    seen = {r["id"] for r in old} | {r["id"] for r in load(EV / "draft_input_card.jsonl")}
    csv.field_size_limit(10**9)
    src = Path(config.load().dataset_dir) / "ABI_Bank_Complaints_Development_8000.csv"
    text = {r["course_record_id"]: r["consumer_complaint_narrative"] for r in csv.DictReader(open(src, encoding="utf-8-sig", newline=""))}
    pool = [r for r in load(EV / "planb_allprod-v1-377.jsonl") if r["id"] not in seen]
    rng = random.Random(20261129)
    card = [r for r in pool if r["product"][1] == "Credit card"]
    other = [r for r in pool if r["product"][1] != "Credit card"]
    rows = [{"id": r["id"], "part": "tune", "payload": r["payload"]} for r in tune]
    for r in rng.sample(card, 15) + rng.sample(other, 15):
        d = decisions(r)
        rows.append({"id": r["id"], "part": "fresh",
                     "payload": handoff._payload(text[r["id"]], d, taxonomy.GUIDANCE.get(d["routing_destination"] or ""))})
    save(CASES, rows)
    print({p: sum(r["part"] == p for r in rows) for p in ("tune", "fresh")})


def chatgpt(a):
    s = config.Settings(draft_backend="openai-responses", draft_model="gpt-5-mini", draft_base_url="",
                        draft_rule_retry=False, draft_prompt=a.prompt)
    rows = [r for r in load(CASES) if r["part"] == a.part]

    def one(r):
        p = json.loads(r["payload"])
        try:
            d = handoff.generate_handoff(p["complaint"], p["triage_decision"], p["team_guidance"], s)
            u = d["meta"]["usage"]
            return {"id": r["id"], "draft": d["draft"], "seconds": d["latency_ms"] / 1000,
                    "tokens": u["output_tokens"], "in_tokens": u["input_tokens"]}
        except handoff.DraftError as e:
            return {"id": r["id"], "error": str(e)}
    with ThreadPoolExecutor(2) as ex:
        save(EV / f"prompt_chatgpt_{a.prompt}_{a.part}.jsonl", list(ex.map(one, rows)))


def qwen_input(a):
    out = []
    for v in ("v1", "v2"):
        s = config.Settings(draft_backend="dgx-queue", draft_prompt=v)
        out += [{"id": f"{r['part']}|{v}|{r['id']}", "system": handoff.system_prompt(s), "payload": r["payload"]} for r in load(CASES)]
    save(ROOT / "scripts/dgx/draft_input_prompt.jsonl", out)
    print(len(out), "qwen inputs")


def score(a):
    cases = {r["id"]: r for r in load(CASES)}
    sets = {}
    for v in ("v1", "v2"):
        for part in ("tune", "fresh"):
            p = EV / f"prompt_chatgpt_{v}_{part}.jsonl"
            if p.exists():
                sets["ChatGPT", part, v] = [(o["id"], o.get("draft"), o.get("seconds"), o.get("tokens")) for o in load(p)]
    p = EV / "prompt_qwen.jsonl"
    if p.exists():
        from draft_compare import parse_qwen
        for o in load(p):
            part, v, i = o["id"].split("|")
            sets.setdefault(("Qwen 32B", part, v), []).append((i, parse_qwen(o["raw"]), None, o["new_tokens"]))
    for k in sorted(sets, key=lambda k: (k[0], k[1] != "tune", k[2])):
        items = sets[k]
        fails, n_amt, n_claim, warn, ok = [], 0, 0, 0, [x for x in items if x[1]]
        for i, d, *_ in ok:
            c = rules.check(json.loads(cases[i]["payload"])["complaint"], d)
            bad = [x for x in c if x["status"] == "fail"]
            n_amt += any("mounts" in x["rule"] for x in bad)
            n_claim += any("claimed" in x["rule"] for x in bad)
            warn += any(x["status"] == "warn" for x in c)
            if bad:
                fails.append((i, d, bad))
        med = lambda xs: round(statistics.median(xs), 1) if xs else None  # noqa: E731
        print(f"{k}: n={len(items)} invalid={len(items)-len(ok)} rule_fail={len(fails)} (amounts {n_amt}, claim wording {n_claim}) "
              f"warn={warn} tokens~{med([x[3] for x in ok if x[3]])} sec~{med([x[2] for x in ok if x[2]])} "
              f"questions~{round(sum(len(x[1]['missing_information']) for x in ok)/max(1,len(ok)),1)}")
        if a.show and k[1] == a.show and k[2] == "v2":
            for i, d, bad in fails:
                print("   ", i, [x["detail"][:130] for x in bad], "\n      ", d["customer_report"][:500], "||", d["next_action"][:200])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "chatgpt", "qwen-input", "score"])
    ap.add_argument("--prompt", default="v2")
    ap.add_argument("--part", default="tune", choices=["tune", "fresh"])
    ap.add_argument("--show", choices=["tune", "fresh"])
    sys.stdout.reconfigure(encoding="utf-8")
    args = ap.parse_args()
    {"prepare": prepare, "chatgpt": chatgpt, "qwen-input": qwen_input, "score": score}[args.step](args)
