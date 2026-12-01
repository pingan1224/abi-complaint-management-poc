"""Offline tests: rule checks, Laya response parsing, draft validation, store.

No network, no model calls. The fake Laya response below is test data only and
is never used by the app.
"""
import json
from types import SimpleNamespace

import pytest

from workbench import config, handoff, laya_client, rules, taxonomy
from workbench.store import Store


# ------------------------------------------------------------------ rules
def test_amount_preserved_and_noticed_vs_occurred():
    complaint = "Today I saw a $38 charge on my credit card that I did not make."
    good = {"customer_report": "The customer reports that today they noticed a $38 charge on their credit card that they say they did not make.",
            "missing_information": ["When did the transaction post to your account?"],
            "next_action": "Secure the card and route for fraud review."}
    res = {r["rule"]: r["status"] for r in rules.check(complaint, good)}
    assert res["Amounts preserved"] == "pass"
    assert res["Dates/times preserved"] == "pass"
    assert res["No claimed actions or fraud findings"] == "pass"
    assert "Noticed vs occurred" not in res

    bad = dict(good, customer_report="A $52 charge was made today and it is fraudulent. The refund has been issued.")
    res = {r["rule"]: r["status"] for r in rules.check(complaint, bad)}
    assert res["Amounts preserved"] == "fail"
    assert res["No invented amounts"] == "fail"
    assert res["Noticed vs occurred"] == "warn"
    assert res["No claimed actions or fraud findings"] == "fail"


def test_chinese_amount_and_time():
    complaint = "昨天发现一笔 52 美元的消费，不是我刷的。"
    draft = {"customer_report": "The customer states that yesterday they discovered a 52 USD charge they did not make.",
             "missing_information": [], "next_action": "Review."}
    res = {r["rule"]: r["status"] for r in rules.check(complaint, draft)}
    assert res["Amounts preserved"] == "pass"
    assert res["Dates/times preserved"] == "pass"


def test_prohibited_claims():
    for text in ["The account has been frozen.", "We have refunded the charge.", "This was confirmed as fraud.",
                 "The investigation is complete.", "The customer will be refunded."]:
        d = {"customer_report": text, "missing_information": [], "next_action": "x"}
        assert rules.summary(rules.check("help", d)) == "fail", text
    ok = {"customer_report": "The customer requests a refund and asks that the card be frozen.", "missing_information": [], "next_action": "Verify the charge."}
    assert rules.summary(rules.check("help", ok)) == "pass"


def test_redundant_question():
    d = {"customer_report": "Customer reports a $38 charge.", "missing_information": ["What was the amount of the charge?"], "next_action": "x"}
    res = {r["rule"]: r["status"] for r in rules.check("I saw a $38 charge", d)}
    assert res["No redundant follow-up questions"] == "warn"


# ------------------------------------------------------------------ laya parsing
FAKE_LAYA = {
    "answers": {
        "routing_destination": {"type": "choice", "choice": "Card Fraud & Security", "answer_confidence": 0.81,
                                "probabilities": {"Card Fraud & Security": 0.81, "Card Billing Disputes": 0.19}},
        "urgency_level": {"type": "choice", "choice": "High", "answer_confidence": 0.31, "probabilities": {"High": 0.31}},
        "escalation_required": {"type": "choice", "choice": "A", "answer_confidence": 0.55, "abstention": "abstained",
                                "abstention_threshold": 0.6, "probabilities": {"A": 0.55, "B": 0.45}},
    },
    "routing": {"model": "english"},
    "usage": {"truncated": False},
}


def test_parse_laya(monkeypatch):
    settings = config.Settings(laya_min_confidence=0.5, laya_questions_file="", laya_model="")
    sent = {}

    def fake_post(url, json=None, timeout=None):
        sent.update(url=url, body=json)
        return SimpleNamespace(status_code=200, json=lambda: FAKE_LAYA, text="")

    monkeypatch.setattr(laya_client.requests, "post", fake_post)
    out = laya_client.triage("Today I saw a $38 charge I did not make.", settings)
    assert sent["url"].endswith("/predict")
    assert sent["body"]["min_confidence"] == 0.5
    assert sent["body"]["questions"]["escalation_required"]["type"] == "choice"  # not noul
    f = out["fields"]
    assert f["routing_destination"]["value"] == "Card Fraud & Security" and not f["routing_destination"]["needs_review"]
    assert f["urgency_level"]["needs_review"] and "min_confidence" in f["urgency_level"]["review_reason"]
    assert f["escalation_required"]["value"] == "Yes" and f["escalation_required"]["needs_review"]
    assert f["escalation_required"]["probabilities"] == {"Yes": 0.55, "No": 0.45}
    assert out["checkpoint"] == "english"


def test_laya_failure_raises(monkeypatch):
    monkeypatch.setattr(laya_client.requests, "post",
                        lambda *a, **k: SimpleNamespace(status_code=503, text="router not ready", json=lambda: {}))
    with pytest.raises(laya_client.LayaError):
        laya_client.triage("x", config.Settings())


def test_checkpoint_questions_and_bucket_thresholds(tmp_path):
    q = taxonomy.laya_questions("card")
    q["escalation_required"]["criteria"] = {"A": "routine: handled by the team", "B": "escalate: fraud"}
    f = tmp_path / "questions.json"
    f.write_text(json.dumps(q), encoding="utf-8")
    s = config.Settings(laya_questions_file=str(f), laya_min_confidence={"choice:2": 0.6, "choice:3-5": 0.9})
    body = laya_client.build_request("x", s)
    assert "min_confidence" not in body and body["questions"] == q
    esc = laya_client.questions_for(s)[1]
    r = laya_client.parse_field("escalation_required", {"choice": "B", "answer_confidence": 0.55,
                                                         "probabilities": {"A": 0.45, "B": 0.55}}, s.laya_min_confidence, esc)
    assert r["value"] == "Yes" and r["needs_review"] and "0.60" in r["review_reason"]
    u = laya_client.parse_field("urgency_level", {"choice": "Low", "answer_confidence": 0.85,
                                                  "probabilities": {"Low": 0.85, "Medium": 0.05, "High": 0.05, "Critical": 0.05}},
                                s.laya_min_confidence, esc)
    assert u["needs_review"] and "0.90" in u["review_reason"]


def test_api_key_brackets_stripped(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "<sk-test>")
    assert config.Settings(draft_backend="openai-responses").draft_api_key() == "sk-test"


def test_abstention_passed_is_not_review():
    r = laya_client.parse_field("urgency_level", {"choice": "High", "answer_confidence": 0.62, "abstention": "passed"}, 0.5)
    assert r["value"] == "High" and not r["needs_review"]


def test_unknown_label_needs_review():
    r = laya_client.parse_field("routing_destination", {"choice": "Mortgage", "answer_confidence": 0.9}, 0.5)
    assert r["value"] is None and r["needs_review"]


# ------------------------------------------------------------------ draft
def test_validate_draft():
    assert handoff.validate({"customer_report": " a ", "missing_information": [" q ", ""], "next_action": "b"}) == \
        {"customer_report": "a", "missing_information": ["q"], "next_action": "b"}
    with pytest.raises(handoff.DraftError):
        handoff.validate({"customer_report": "", "missing_information": [], "next_action": "b"})


def test_generate_handoff_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(handoff.DraftError, match="OPENAI_API_KEY"):
        handoff.generate_handoff("x", {}, None, config.Settings(draft_backend="openai-responses"))


def test_chat_backend_payload(monkeypatch):
    """chat-completions backend sends json_schema and parses the same fields."""
    captured = {}

    class FakeCompletions:
        def create(self, **kw):
            captured.update(kw)
            msg = SimpleNamespace(content=json.dumps({"customer_report": "r", "missing_information": [], "next_action": "n"}))
            return SimpleNamespace(id="1", model="qwen", choices=[SimpleNamespace(finish_reason="stop", message=msg)], usage=None)

    fake = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr(handoff, "_client", lambda s: fake)
    s = config.Settings(draft_backend="chat-completions", draft_base_url="http://dgx:8000/v1", draft_model="qwen")
    out = handoff.generate_handoff("complaint", {"routing_destination": "Card Billing Disputes"}, taxonomy.GUIDANCE["Card Billing Disputes"], s)
    assert out["draft"]["customer_report"] == "r"
    assert captured["response_format"]["type"] == "json_schema"
    assert json.loads(captured["messages"][1]["content"])["team_guidance"].startswith("Review the disputed")


# ------------------------------------------------------------------ store
def test_store_roundtrip(tmp_path):
    st = Store(tmp_path / "t.sqlite3")
    rid = st.new_run("complaint", {"draft_model": "m"})
    st.save_laya(rid, ok=True, result={"request": {}, "raw_response": FAKE_LAYA, "fields": {}, "checkpoint": "english", "latency_ms": 12})
    did = st.save_draft(rid, {"routing_destination": "x"}, ok=True,
                        result={"draft": {"customer_report": "a"}, "latency_ms": 5, "backend": "b", "model": "m"}, rule_check=[])
    st.confirm(rid, final_triage={"routing_destination": "y"}, overridden=True, final_draft={"customer_report": "b"},
               draft_id=did, edited=True, rule_check=[])
    r = st.get_run(rid)
    assert r["status"] == "confirmed" and r["triage_overridden"] == 1 and len(r["drafts"]) == 1
    assert r["laya_latency_ms"] == 12 and r["drafts"][0]["latency_ms"] == 5


# ------------------------------------------------------------------ batch import
def _csv(tmp_path, name, rows):
    import csv as _c
    p = tmp_path / name
    with p.open("w", encoding="utf-8", newline="") as f:
        w = _c.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return p


def test_batch_excludes_heldout_and_other_products(tmp_path):
    from workbench import batch
    row = lambda i, prod="Credit card", text=None, split="Development": {  # noqa: E731
        "case_id": str(i), "dataset_split": split, "product": prod,
        "consumer_complaint_narrative": text or f"complaint {i}", "routing_destination": "Card Rewards"}
    held = _csv(tmp_path, "held.csv", [row(2, split="Heldout Evaluation"), row(99, text="Shared Text!", split="Heldout Evaluation")])
    dev = _csv(tmp_path, "dev.csv", [row(1), row(2), row(3, prod="Prepaid card"), row(4, text="shared text"), row(5), row(6)])
    rows, info = batch.read_rows(dev, start=2, count=5, heldout_csv=held)
    assert [r["case_id"] for r in rows] == ["5", "6"] and info["eligible"] == 3 and rows[0]["_row"] == 2
    with pytest.raises(batch.BatchError):
        batch.read_rows(held, heldout_csv=None)
    assert "held.csv" in [p.name for p in batch.list_datasets(tmp_path)]  # name has no "heldout"; split check guards it


def test_all_products_two_level_parse(tmp_path, monkeypatch):
    from workbench import taxonomy_all
    v1 = taxonomy.laya_questions("card")
    v1["escalation_required"]["criteria"] = {"A": "routine: team", "B": "escalate: fraud"}
    allq = taxonomy_all.questions(v1)
    f = tmp_path / "q.json"
    f.write_text(json.dumps(allq), encoding="utf-8")
    s = config.Settings(laya_questions_file=str(f), laya_min_confidence={"choice:3-5": 0.6, "choice:2": 0.5, "choice:6-10": 0.5, "choice:11+": 0.5})
    resp = {"answers": {
        "product": {"choice": "Bank account or service", "answer_confidence": 0.9,
                    "probabilities": {"Credit card": 0.05, "Bank account or service": 0.9, "Money transfers": 0.03, "Prepaid card": 0.02}},
        "team_card": {"choice": "Card Rewards", "answer_confidence": 0.99, "probabilities": {"Card Rewards": 0.99}},
        "team_bank": {"choice": "Overdraft & Fee Review", "answer_confidence": 0.8,
                      "probabilities": {t: (0.8 if t == "Overdraft & Fee Review" else 0.05) for t in taxonomy.TEAMS_BY_PRODUCT["Bank account or service"]}},
        "urgency_level": {"choice": "Low", "answer_confidence": 0.7, "probabilities": {"Low": 0.7, "Medium": 0.1, "High": 0.1, "Critical": 0.1}},
        "escalation_required": {"choice": "A", "answer_confidence": 0.9, "probabilities": {"A": 0.9, "B": 0.1}}}}
    monkeypatch.setattr(laya_client.requests, "post", lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: resp, text=""))
    out = laya_client.triage("My checking account was charged an overdraft fee.", s)["fields"]
    assert out["product"]["value"] == "Bank account or service"
    assert out["routing_destination"]["value"] == "Overdraft & Fee Review" and not out["routing_destination"]["needs_review"]
    assert out["escalation_required"]["value"] == "No"
    assert set(laya_client.build_request("x", s)["questions"]) == {"product", "team_card", "team_bank", "team_transfer", "team_prepaid", "urgency_level", "escalation_required"}


def test_rule_retry_keeps_better_draft(monkeypatch):
    replies = iter([
        "```json\n" + json.dumps({"customer_report": "The refund has been issued for the $38 charge.",
                                  "missing_information": [], "next_action": "Close the case."}) + "\n```",
        json.dumps({"customer_report": "The customer reports a $38 charge they did not make and asks for a refund.",
                    "missing_information": [], "next_action": "Review the charge."}),
    ])
    seen = []

    class FakeCompletions:
        def create(self, **kw):
            seen.append(kw["messages"])
            msg = SimpleNamespace(content=next(replies))
            return SimpleNamespace(id="1", model="qwen", choices=[SimpleNamespace(finish_reason="stop", message=msg)], usage=None)

    monkeypatch.setattr(handoff, "_client", lambda s: SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())))
    s = config.Settings(draft_backend="chat-completions", draft_base_url="http://x/v1", draft_model="qwen", draft_rule_retry=True)
    out = handoff.generate_handoff("Today I saw a $38 charge I did not make.", {"routing_destination": None}, None, s)
    assert "asks for a refund" in out["draft"]["customer_report"]
    assert len(seen) == 2 and "failed these automatic checks" in seen[1][-1]["content"]
    assert [a["rules"] for a in out["meta"]["attempts"]] == ["fail", "warn"]  # "today" not repeated -> warning only


def test_dgx_queue_never_uses_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    monkeypatch.delenv("DRAFT_API_KEY", raising=False)
    s = config.Settings(draft_backend="dgx-queue", draft_base_url="https://hub/user/x")
    assert s.draft_api_key() is None
    with pytest.raises(handoff.DraftError, match="DRAFT_API_KEY"):
        handoff.generate_handoff("x", {}, None, s)


def test_default_prompt_per_model_and_list_report():
    from workbench import prompts
    P = lambda **k: handoff.system_prompt(config.Settings(draft_prompt=k.pop("v", ""), **k))  # noqa: E731
    assert P(draft_backend="openai-responses") == prompts.CHATGPT_V2
    assert P(draft_backend="dgx-queue") == handoff.INSTRUCTIONS + handoff.JSON_NOTE
    assert P(draft_backend="dgx-queue", v="v3") == prompts.QWEN_V3
    d = handoff.validate({"customer_report": ["A.", "B."], "missing_information": [], "next_action": "n"})
    assert d["customer_report"] == "A. B."


def test_openai_key_only_goes_to_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    s = config.Settings(draft_backend="openai-responses", draft_base_url="https://dgx.example/user/x")
    assert str(handoff._client(s).base_url).startswith("https://api.openai.com/")
    assert s.public()["draft_base_url"] == "https://api.openai.com/v1"


# ------------------------------------------------------------------ inbox stages and timeline
def test_case_stages_and_timeline(tmp_path):
    from workbench import timeline

    st = Store(tmp_path / "t.sqlite3")
    fields = {"routing_destination": {"value": "Card Billing Disputes", "needs_review": True},
              "urgency_level": {"value": "High", "needs_review": False},
              "escalation_required": {"value": "No", "needs_review": False}}
    rid = st.new_run("complaint", {}, source={"file": "dev.csv", "row": 3}, reference={"urgency_level": "High"})
    st.save_laya(rid, ok=True, result={"request": {}, "raw_response": {}, "fields": fields, "checkpoint": "ft", "latency_ms": 9})
    assert st.inbox()[0]["stage"] == "routing"

    routing = {"routing_destination": "Card Fraud & Security", "urgency_level": "High", "escalation_required": "No"}
    st.route(rid, routing, {"routing_destination": [None, "Card Fraud & Security"]})
    assert st.inbox()[0]["stage"] == "drafting"
    did = st.save_draft(rid, routing, ok=True, result={"draft": {"customer_report": "a"}, "latency_ms": 4000, "model": "m"})
    assert st.inbox()[0]["stage"] == "review"

    st.reopen(rid)  # a draft that lands after the case was reopened must not move it back to review
    st.save_draft(rid, routing, ok=False, error="timeout")
    assert st.inbox()[0]["stage"] == "routing"
    st.route(rid, routing, {})
    st.save_draft(rid, routing, ok=True, result={"draft": {"customer_report": "b"}, "latency_ms": 3000, "model": "m"})
    st.confirm(rid, final_triage=routing, overridden=True, final_draft={"customer_report": "b"}, draft_id=did,
               edited=True, rule_check=[])
    run = st.get_run(rid)
    assert run["stage"] == "handed_off" and run["source_json"]["row"] == 3 and run["routing_json"] == routing

    titles = [w for _, w, _ in timeline.lines(st.events(rid))]
    assert titles == ["Laya suggested", "Routing confirmed", "Draft 1", "Routing reopened", "Draft 2 failed",
                      "Routing confirmed", "Draft 3", "Handed off"]
    first = timeline.lines(st.events(rid))[0][2]
    assert first == "Team needs human · High · Escalation No"


def test_old_database_gets_new_columns(tmp_path):
    import sqlite3

    from workbench import store as store_mod

    path = tmp_path / "old.sqlite3"
    Store(path)
    c = sqlite3.connect(path)  # back to the schema before stages existed
    for col in store_mod.NEW_COLUMNS:
        c.execute(f"ALTER TABLE runs DROP COLUMN {col}")
    c.execute("DROP TABLE events")
    c.execute("INSERT INTO runs (run_id, created_at, complaint, config_json, status) "
              "VALUES ('old', '2026-11-20T00:00:00+00:00', 'x', '{}', 'confirmed')")
    c.commit()
    c.close()
    st = Store(path)
    assert st.inbox() == [] and st.get_run("old")["complaint"] == "x"
