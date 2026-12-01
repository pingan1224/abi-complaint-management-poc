"""Run on the DGX: rebuild plan-B train/val JSONL from the course Development CSV + an ID-only recipe.

    python rebuild_planb.py        (in ~/abi-laya-dgx, with recipe_planb_ids.json.gz beside it)
Labels come from the CSV; each file's SHA-256 must match the locally built one (LF endings).
"""
import csv
import gzip
import hashlib
import json
import os

csv.field_size_limit(10**9)
os.chdir(os.path.expanduser("~/abi-laya-dgx"))
rec = json.loads(gzip.open("recipe_planb_ids.json.gz").read())
src = os.path.expanduser("~/abi-assignment5-inputs/ABI_Bank_Complaints_Development_8000.csv")
rows = {r["course_record_id"]: r for r in csv.DictReader(open(src, encoding="utf-8-sig", newline=""))}
allq = rec["questions"]
team_key = {"Credit card": "team_card", "Bank account or service": "team_bank",
            "Money transfers": "team_transfer", "Prepaid card": "team_prepaid"}
esc = {}
for k, v in allq["escalation_required"]["criteria"].items():
    esc["No" if v.lower().startswith("routine") else "Yes"] = k
os.makedirs("data_planb", exist_ok=True)
ok = True
for name, ids in rec["ids"].items():
    lines = []
    for n in ids:
        r = rows["DEV-%05d" % n]
        tk = team_key[r["product"]]
        keys = ["product", tk, "urgency_level", "escalation_required"]
        exp = {"product": r["product"], tk: r["routing_destination"], "urgency_level": r["urgency_level"],
               "escalation_required": esc[r["escalation_required"]]}
        lines.append(json.dumps({"id": r["course_record_id"], "state": {"complaint_narrative": r["consumer_complaint_narrative"]},
                                 "questions": {k: allq[k] for k in keys}, "expected": exp}, ensure_ascii=False))
    b = ("\n".join(lines) + "\n").encode("utf-8")
    open(f"data_planb/{name}.jsonl", "wb").write(b)
    match = hashlib.sha256(b).hexdigest() == rec["sha256"][name]
    ok &= match
    print(name, len(lines), "sha256 match" if match else "SHA256 MISMATCH")
json.dump(allq, open("data_planb/questions.json", "w"), indent=1)
print("ALL OK" if ok else "CHECK FAILED")
