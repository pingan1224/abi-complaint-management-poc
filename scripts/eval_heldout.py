"""One-time Heldout evaluation of Laya（微调后，全产品）+ ChatGPT, through the workbench's own code path.

    eval_heldout.py freeze   -> data/heldout/freeze.json (refuses to overwrite)
    eval_heldout.py parity   -> 20 validation cases through the HTTP server vs the stored validation predictions
    eval_heldout.py triage   -> data/heldout/triage.jsonl   (append-only; a restart only fills in missing cases)
    eval_heldout.py draft    -> data/heldout/drafts.jsonl   (same)

Run with WORKBENCH_PRESET=chatgpt. triage and draft refuse to run if anything differs from freeze.json.
"""
import csv
import hashlib
import importlib.metadata as md
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from workbench import config, handoff, laya_client, rules, taxonomy  # noqa: E402

OUT = ROOT / "data/heldout"
CKPT = ROOT / "models/allprod-v1-377"
COMMIT = "laya-allprod-chatgpt"
COST_CAP_USD = 8.0
csv.field_size_limit(10**9)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def state():
    s = config.load()
    assert s.draft_backend == "openai-responses", "set WORKBENCH_PRESET=chatgpt"
    assert s.laya_url == "http://127.0.0.1:8000"
    return {
        "branch": COMMIT, "commit": git("rev-parse", COMMIT), "checked_out": git("rev-parse", "HEAD"),
        "app_code_differs_from_commit": git("diff", "--name-only", COMMIT, "--", "workbench", "presets", "app.py", "scripts/start_laya.ps1", "scripts/laya_server_capped.py").split(),
        "laya_checkpoint": str(CKPT),
        "checkpoint_sha256": {n: sha(CKPT / n) for n in ("model.safetensors", "questions.json", "rl_agent_config.json")},
        "code_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in sorted((ROOT / "workbench").glob("*.py"))},
        "env_sha256": sha(ROOT / ".env"), "preset_sha256": sha(ROOT / "presets/chatgpt.env"),
        "settings": {k: v for k, v in s.public().items() if k != "draft_api_key_present"},
        "draft_prompt_sha256": hashlib.sha256(handoff.system_prompt(s).encode()).hexdigest(),
        "draft_prompt_version": s.draft_prompt or "v2 (ChatGPT default)",
        "heldout_sha256": sha(s.heldout_csv),
        "openai_pkg": md.version("openai"), "laya": "0.5.2, CPU", "eval_script_sha256": sha(__file__),
    }


def check_frozen():
    frozen = json.load(open(OUT / "freeze.json", encoding="utf-8"))
    now = state()
    diff = [k for k in now if now[k] != frozen[k]]
    if diff:
        sys.exit(f"Differs from the frozen config: {diff}")


def heldout():
    with open(config.load().heldout_csv, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "freeze.json").exists():
        sys.exit("freeze.json already exists")
    s = state()
    if s["app_code_differs_from_commit"]:
        sys.exit("app code differs from " + COMMIT)
    s["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    json.dump(s, open(OUT / "freeze.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(s, indent=1, ensure_ascii=False))


def parity():
    s = config.load()
    val = {c["id"]: c for c in load(ROOT / "data/plan_b/val.jsonl")}
    ref = [r for r in load(ROOT / "data/eval/planb_allprod-v1-377.jsonl")][::70][:20]
    bad = 0
    for r in ref:
        f = laya_client.triage(val[r["id"]]["state"]["complaint_narrative"], s)["fields"]
        got = (f["product"]["value"], f["routing_destination"]["value"], f["urgency_level"]["value"], f["escalation_required"]["value"])
        exp = (r["product"][0], r["team"][0], r["urgency"][0], r["escalation"][0])
        if got != exp:
            bad += 1
            print("DIFF", r["id"], got, exp)
        elif abs(f["routing_destination"]["confidence"] - r["team"][2]) > 0.01:
            print("conf", r["id"], f["routing_destination"]["confidence"], r["team"][2])
    print(f"parity: {len(ref) - bad}/{len(ref)} identical")


def triage():
    check_frozen()
    s = config.load()
    path = OUT / "triage.jsonl"
    done = {r["id"] for r in load(path)}
    rows = [r for r in heldout() if r["course_record_id"] not in done]
    with open(path, "a", encoding="utf-8", newline="\n") as out:
        for i, r in enumerate(rows, 1):
            for attempt in (1, 2):
                try:
                    t = laya_client.triage(r["consumer_complaint_narrative"], s)
                    break
                except laya_client.LayaError as e:
                    print(r["course_record_id"], e, flush=True)
                    t = None
            if t is None:
                continue  # left missing; a restart fills it in
            # every team answer is kept so "team given the true product" can be computed, as on validation
            out.write(json.dumps({"id": r["course_record_id"], "truncated": t["truncated"], "latency_ms": t["latency_ms"],
                                  "checkpoint": t["checkpoint"], "fields": t["fields"],
                                  "team_answers": {k: a.get("choice") for k, a in t["raw_response"].get("answers", t["raw_response"]).items()
                                                   if k.startswith("team_")}}, ensure_ascii=False) + "\n")
            out.flush()
            if i % 50 == 0:
                print(f"{i}/{len(rows)}", flush=True)


def usage_cost(u):
    return (u or {}).get("input_tokens", 0) / 1e6 * 0.25 + (u or {}).get("output_tokens", 0) / 1e6 * 2.0


def draft():
    check_frozen()
    s = config.load()
    path = OUT / "drafts.jsonl"
    done = {r["id"] for r in load(path)}
    spent = sum(r.get("cost", 0) for r in load(path))
    text = {r["course_record_id"]: r["consumer_complaint_narrative"] for r in heldout()}
    jobs = [t for t in load(OUT / "triage.jsonl") if t["id"] not in done]
    lock = Lock()
    out = open(path, "a", encoding="utf-8", newline="\n")

    def one(t):
        nonlocal spent
        if spent > COST_CAP_USD:
            return
        d = {f: (None if v["needs_review"] else v["value"]) for f, v in t["fields"].items()}
        rec = {"id": t["id"], "decision": d}
        try:
            res = handoff.generate_handoff(text[t["id"]], d, taxonomy.GUIDANCE.get(d["routing_destination"] or ""), s)
            usages = [a.get("meta", {}).get("usage") for a in res["meta"]["attempts"]]
            checks = rules.check(text[t["id"]], res["draft"])
            rec.update(draft=res["draft"], model=res["model"], latency_ms=res["latency_ms"], attempts=len(usages),
                       first_rules=res["meta"]["attempts"][0]["rules"], rules=rules.summary(checks), checks=checks,
                       usages=usages, cost=sum(usage_cost(u) for u in usages))
        except handoff.DraftError as e:
            rec["error"] = str(e)
        with lock:
            spent += rec.get("cost", 0)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

    with ThreadPoolExecutor(6) as ex:
        for i, _ in enumerate(ex.map(one, jobs), 1):
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} ${spent:.2f}", flush=True)
    out.close()


if __name__ == "__main__":
    {"freeze": freeze, "parity": parity, "triage": triage, "draft": draft}[sys.argv[1]]()
