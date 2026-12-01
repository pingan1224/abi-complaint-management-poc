"""Local SQLite record of every case.

runs:   one row per case (a complaint added with New or Import)
drafts: every draft attempt for a case
events: the case timeline (triaged, routed, drafted, reopened, handed off), in order

A case moves through `stage`: routing -> drafting -> review -> handed_off (or laya_error).
Rows written before stages existed have stage NULL; they stay readable but are not in the inbox.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id            TEXT PRIMARY KEY,
    created_at        TEXT NOT NULL,
    complaint         TEXT NOT NULL,
    config_json       TEXT NOT NULL,
    laya_status       TEXT,              -- ok | error
    laya_error        TEXT,
    laya_request_json TEXT,
    laya_raw_json     TEXT,
    laya_suggestion_json TEXT,           -- parsed fields incl. confidence / needs_review
    laya_checkpoint   TEXT,
    laya_latency_ms   INTEGER,
    status            TEXT NOT NULL,     -- triaged | drafted | draft_error | laya_error | confirmed
    final_triage_json TEXT,
    triage_overridden INTEGER,
    final_draft_json  TEXT,
    final_draft_id    TEXT,
    draft_edited      INTEGER,
    rule_check_json   TEXT,
    confirmed_at      TEXT
);
CREATE TABLE IF NOT EXISTS drafts (
    draft_id     TEXT PRIMARY KEY,
    run_id       TEXT NOT NULL REFERENCES runs(run_id),
    created_at   TEXT NOT NULL,
    triage_json  TEXT NOT NULL,          -- the decision this draft was written for
    status       TEXT NOT NULL,          -- ok | error
    error        TEXT,
    backend      TEXT,
    model        TEXT,
    latency_ms   INTEGER,
    draft_json   TEXT,
    rule_check_json TEXT,
    meta_json    TEXT
);
CREATE TABLE IF NOT EXISTS events (
    run_id    TEXT NOT NULL REFERENCES runs(run_id),
    at        TEXT NOT NULL,
    kind      TEXT NOT NULL,             -- triaged | laya_error | routed | draft | draft_error | reopened | handed_off
    data_json TEXT
);
"""
# Columns added for the inbox; ALTERed into older databases.
NEW_COLUMNS = {"stage": "TEXT", "routing_json": "TEXT", "routed_at": "TEXT", "source_json": "TEXT", "reference_json": "TEXT"}
STAGES = ("routing", "drafting", "review", "handed_off", "laya_error")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _j(x):
    return None if x is None else json.dumps(x, ensure_ascii=False)


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._conn() as c:
            c.executescript(SCHEMA)
            have = {r[1] for r in c.execute("PRAGMA table_info(runs)")}
            for col, typ in NEW_COLUMNS.items():
                if col not in have:
                    c.execute(f"ALTER TABLE runs ADD COLUMN {col} {typ}")

    def _conn(self):
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        return c

    def new_run(self, complaint: str, config: dict, source: dict | None = None, reference: dict | None = None) -> str:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        with self._conn() as c:
            c.execute("""INSERT INTO runs (run_id, created_at, complaint, config_json, status, source_json, reference_json)
                         VALUES (?,?,?,?,?,?,?)""",
                      (run_id, _now(), complaint, _j(config), "started", _j(source), _j(reference)))
        return run_id

    def event(self, run_id: str, kind: str, data: dict | None = None, c=None):
        row = (run_id, _now(), kind, _j(data))
        if c is not None:
            c.execute("INSERT INTO events (run_id, at, kind, data_json) VALUES (?,?,?,?)", row)
            return
        with self._conn() as c:
            c.execute("INSERT INTO events (run_id, at, kind, data_json) VALUES (?,?,?,?)", row)

    def route(self, run_id: str, routing: dict, changed: dict):
        """Staff confirmed the routing; drafting starts. `changed` = fields that differ from Laya's suggestion."""
        with self._conn() as c:
            c.execute("UPDATE runs SET routing_json=?, routed_at=?, stage='drafting' WHERE run_id=?",
                      (_j(routing), _now(), run_id))
            self.event(run_id, "routed", {"routing": routing, "changed": changed}, c)

    def redraft(self, run_id: str):
        """Draft again for the routing already confirmed (after a failed draft or an app restart)."""
        with self._conn() as c:
            c.execute("UPDATE runs SET stage='drafting' WHERE run_id=?", (run_id,))

    def reopen(self, run_id: str):
        """Back to routing (staff wants to change the routing after seeing the draft)."""
        with self._conn() as c:
            c.execute("UPDATE runs SET stage='routing' WHERE run_id=?", (run_id,))
            self.event(run_id, "reopened", None, c)

    def inbox(self, limit: int = 500) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("""SELECT run_id, created_at, complaint, stage, laya_suggestion_json, routing_json, laya_error
                                FROM runs WHERE stage IS NOT NULL ORDER BY rowid DESC LIMIT ?""", (limit,)).fetchall()
        return [{k: (json.loads(r[k]) if k.endswith("_json") and r[k] else r[k]) for k in r.keys()} for r in rows]

    def events(self, run_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT at, kind, data_json FROM events WHERE run_id=? ORDER BY rowid", (run_id,)).fetchall()
        return [{"at": r["at"], "kind": r["kind"], "data": json.loads(r["data_json"]) if r["data_json"] else None} for r in rows]

    def save_laya(self, run_id: str, *, ok: bool, request=None, result=None, error=None):
        with self._conn() as c:
            if ok:
                c.execute("""UPDATE runs SET laya_status='ok', laya_request_json=?, laya_raw_json=?, laya_suggestion_json=?,
                             laya_checkpoint=?, laya_latency_ms=?, status='triaged' WHERE run_id=?""",
                          (_j(result["request"]), _j(result["raw_response"]), _j(result["fields"]),
                           result.get("checkpoint"), result["latency_ms"], run_id))
                c.execute("UPDATE runs SET stage='routing' WHERE run_id=?", (run_id,))
                self.event(run_id, "triaged", {"suggestion": {f: None if v.get("needs_review") else v.get("value")
                                                              for f, v in result["fields"].items()},
                                               "checkpoint": result.get("checkpoint"), "latency_ms": result["latency_ms"]}, c)
            else:
                c.execute("""UPDATE runs SET laya_status='error', laya_error=?, laya_request_json=?, status='laya_error',
                             stage='laya_error' WHERE run_id=?""", (error, _j(request), run_id))
                self.event(run_id, "laya_error", {"error": error}, c)

    def save_draft(self, run_id: str, triage: dict, *, ok: bool, result=None, rule_check=None, error=None, config=None) -> str:
        draft_id = uuid.uuid4().hex[:12]
        with self._conn() as c:
            c.execute("""INSERT INTO drafts (draft_id, run_id, created_at, triage_json, status, error, backend, model,
                         latency_ms, draft_json, rule_check_json, meta_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (draft_id, run_id, _now(), _j(triage), "ok" if ok else "error", error,
                       (result or {}).get("backend") or (config or {}).get("draft_backend"),
                       (result or {}).get("model") or (config or {}).get("draft_model"),
                       (result or {}).get("latency_ms"), _j((result or {}).get("draft")), _j(rule_check),
                       _j((result or {}).get("meta"))))
            c.execute("UPDATE runs SET status=? WHERE run_id=? AND status!='confirmed'", ("drafted" if ok else "draft_error", run_id))
            # A draft lands in review only if the case is still waiting for it (not reopened meanwhile).
            c.execute("UPDATE runs SET stage='review' WHERE run_id=? AND stage='drafting'", (run_id,))
            self.event(run_id, "draft" if ok else "draft_error",
                       {"draft_id": draft_id, "model": (result or {}).get("model") or (config or {}).get("draft_model"),
                        "latency_ms": (result or {}).get("latency_ms"), "error": error}, c)
        return draft_id

    def confirm(self, run_id: str, *, final_triage: dict, overridden: bool, final_draft: dict, draft_id: str,
                edited: bool, rule_check: list):
        with self._conn() as c:
            c.execute("""UPDATE runs SET final_triage_json=?, triage_overridden=?, final_draft_json=?, final_draft_id=?,
                         draft_edited=?, rule_check_json=?, confirmed_at=?, status='confirmed', stage='handed_off'
                         WHERE run_id=?""",
                      (_j(final_triage), int(overridden), _j(final_draft), draft_id, int(edited), _j(rule_check), _now(), run_id))
            self.event(run_id, "handed_off", {"draft_id": draft_id, "edited": bool(edited)}, c)

    def list_runs(self, limit: int = 100) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("""SELECT r.run_id, r.created_at, r.status, substr(r.complaint,1,80) AS complaint,
                                r.laya_latency_ms, r.triage_overridden, r.draft_edited,
                                (SELECT COUNT(*) FROM drafts d WHERE d.run_id=r.run_id) AS draft_attempts
                                FROM runs r ORDER BY r.rowid DESC LIMIT ?""", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if not r:
                return None
            drafts = c.execute("SELECT * FROM drafts WHERE run_id=? ORDER BY rowid", (run_id,)).fetchall()
        run = {k: (json.loads(r[k]) if k.endswith("_json") and r[k] else r[k]) for k in r.keys()}
        run["drafts"] = [{k: (json.loads(d[k]) if k.endswith("_json") and d[k] else d[k]) for k in d.keys()} for d in drafts]
        return run
