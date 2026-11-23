"""Complaint Handoff Workbench (Streamlit).

One click on "Generate" runs two real model calls:
  1. Laya /predict  -> suggested routing_destination, urgency_level, escalation_required
  2. Draft model    -> customer_report, missing_information, next_action
The employee reviews, edits or re-routes, then confirms; the run is stored in SQLite.
The Batch tab triages many dataset rows with Laya at once and queues them for the same review.

Run:  .venv\\Scripts\\streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from workbench import batch, config, handoff, laya_client, rules, taxonomy
from workbench.store import Store

MI_SEP = chr(10)
LABELS = {"routing_destination": "Team", "urgency_level": "Urgency", "escalation_required": "Escalation"}
PRESETS = {
    "Duplicate charge": "I only bought one thing at the same store yesterday, but my statement shows two identical charges from that store.",
    "Unauthorized $38": "Today I saw a $38 charge on my credit card that I did not make.",
    "Vague": "There is a problem with my bill. Can you please take a look?",
}
CSS = """
<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {display: none;}
.block-container {max-width: 1080px; padding-top: 2.5rem;}
h1 {font-size: 1.35rem !important; font-weight: 600 !important; letter-spacing: -0.01em;}
.quote {font-size: 1.05rem; line-height: 1.6; padding: 0.2rem 0 0 0;}
.muted {color: rgba(120,120,128,0.9); font-size: 0.8rem;}
.flag {font-size: 0.85rem; margin: 0.1rem 0;}
</style>
"""

st.set_page_config(page_title="Handoff", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
settings = config.load()
store = Store(settings.db_path)
ss = st.session_state
ss.setdefault("run", None)
ss.setdefault("complaint_text", "")
ss.setdefault("batch", [])
ss.setdefault("batch_info", None)


# ---------------------------------------------------------------- logic
def laya_default(run: dict) -> dict:
    fields = run["triage"]["fields"]
    return {f: (None if fields[f]["needs_review"] else fields[f]["value"]) for f in taxonomy.FIELDS}


def decision_from_widgets(run: dict) -> dict:
    return {f: ss.get(f"dec_{f}_{run['run_id']}") for f in taxonomy.FIELDS}


def run_draft(run: dict, decision: dict) -> None:
    guidance = taxonomy.GUIDANCE.get(decision.get("routing_destination") or "")
    try:
        res = handoff.generate_handoff(run["complaint"], decision, guidance, settings)
    except handoff.DraftError as e:
        run["draft_error"] = str(e)
        store.save_draft(run["run_id"], decision, ok=False, error=str(e), config=settings.public())
        return
    checks = rules.check(run["complaint"], res["draft"])
    draft_id = store.save_draft(run["run_id"], decision, ok=True, result=res, rule_check=checks)
    run.update(draft=res["draft"], draft_result=res, draft_id=draft_id, draft_for=dict(decision), draft_error=None)


def new_run(complaint: str, source: dict | None = None) -> dict:
    cfg = settings.public() | ({"source": source} if source else {})
    return {"run_id": store.new_run(complaint, cfg), "complaint": complaint, "triage": None, "laya_error": None,
            "draft": None, "draft_error": None, "draft_for": None, "confirmed": False, "source": source}


def triage_run(run: dict) -> bool:
    try:
        tri = laya_client.triage(run["complaint"], settings)
    except laya_client.LayaError as e:
        run["laya_error"] = str(e)
        store.save_laya(run["run_id"], ok=False, request=laya_client.build_request(run["complaint"], settings), error=str(e))
        return False
    run["triage"] = tri
    store.save_laya(run["run_id"], ok=True, result=tri)
    return True


def start_run(complaint: str) -> None:
    run = new_run(complaint)
    ss.run = run
    with st.status("Triaging…") as status:
        if not triage_run(run):
            status.update(label="Triage failed", state="error")
            return
        status.update(label="Drafting…")
        run_draft(run, laya_default(run))
        status.update(label="Draft failed" if run["draft_error"] else "Done",
                      state="error" if run["draft_error"] else "complete")


def import_batch(source, start: int, count: int) -> None:
    try:
        rows, info = batch.read_rows(source, start, count, settings.heldout_csv)
    except (batch.BatchError, OSError, UnicodeDecodeError) as e:
        st.error(str(e))
        return
    runs, bar = [], st.progress(0.0)
    for i, r in enumerate(rows, 1):
        run = new_run(r[batch.TEXT_COLUMN].strip(),
                      {"file": info["file"], "row": r["_row"], "record_id": r.get("course_record_id")})
        run["reference"] = {f: r.get(f) for f in taxonomy.FIELDS}
        ok = triage_run(run)
        runs.append(run)
        bar.progress(i / max(1, len(rows)), text=f"{i}/{len(rows)}")
        if not ok:
            break
    bar.empty()
    ss.batch, ss.batch_info = runs, info


def case_status(run: dict) -> str:
    if run["laya_error"]:
        return "Error"
    if run["confirmed"]:
        return "Saved"
    if run["draft"]:
        return "Drafted"
    return "Review" if any(v["needs_review"] for v in run["triage"]["fields"].values()) else "Ready"


def set_preset(text: str) -> None:
    ss.complaint_text = text


def conf(x) -> str:
    return "" if x is None else f"{x:.2f}"


def render_case(run: dict, current_text: str | None = None) -> None:
    """Complaint on the left; decision, actions and editable draft on the right."""
    rid = run["run_id"]
    if run["laya_error"]:
        st.error(run["laya_error"])
        return
    tri = run["triage"]
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        if current_text is not None and run["complaint"] != current_text.strip():
            st.markdown('<div class="flag">Text changed — generate again</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="quote">{run["complaint"]}</div>', unsafe_allow_html=True)

    with right:
        default = laya_default(run)
        dcols = st.columns([1.6, 1, 1])
        for col, f in zip(dcols, taxonomy.FIELDS):
            key = f"dec_{f}_{rid}"
            if key not in ss:
                ss[key] = default[f]
            r = tri["fields"][f]
            hint = f"Laya: {r['value']} {conf(r['confidence'])}" if r["value"] else "Choose"
            col.selectbox(f"{LABELS[f]}  {conf(r['confidence'])}", taxonomy.FIELDS[f], key=key,
                          placeholder=hint, disabled=run["confirmed"])
        decision = decision_from_widgets(run)
        overridden = any(default[f] is not None and decision[f] != default[f] for f in taxonomy.FIELDS)
        pending = any(v is None for v in decision.values())
        stale = run["draft"] is not None and decision != run["draft_for"]

        d, did = run["draft"], run.get("draft_id")
        if d:  # current text, read before the fields render so the action row can sit above them
            edited_draft = {
                "customer_report": ss.get(f"cr_{did}", d["customer_report"]).strip(),
                "missing_information": [x.strip() for x in ss.get(f"mi_{did}", MI_SEP.join(d["missing_information"])).splitlines()
                                        if x.strip()],
                "next_action": ss.get(f"na_{did}", d["next_action"]).strip()}
            checks = rules.check(run["complaint"], edited_draft)

        # Action row: fixed position, so reruns replace it in place.
        b1, b2, b3 = st.columns([1, 1, 2], vertical_alignment="center")
        if run["confirmed"]:
            b1.markdown("**Saved**")
        else:
            label = "Regenerate" if d else ("Retry draft" if run["draft_error"] else "Draft")
            regen = b1.button(label, key=f"regen_{rid}", type="primary" if (stale or not d) else "secondary",
                              width="stretch")
            ready = bool(d) and not pending and not stale and bool(edited_draft["customer_report"]) \
                and bool(edited_draft["next_action"])
            if b2.button("Confirm", key=f"confirm_{rid}", type="primary" if ready else "secondary",
                         disabled=not ready, width="stretch"):
                store.confirm(rid, final_triage=decision, overridden=overridden, final_draft=edited_draft,
                              draft_id=did, edited=edited_draft != d, rule_check=checks)
                run["confirmed"] = True
                st.rerun()
            b3.markdown('<div class="flag">Draft out of date</div>' if stale else "", unsafe_allow_html=True)
            if regen:
                with st.spinner("Drafting…"):
                    run_draft(run, decision)
                st.rerun()

        if run["draft_error"]:
            st.error(run["draft_error"])
        if d:
            st.text_area("Customer report", d["customer_report"], key=f"cr_{did}", disabled=run["confirmed"])
            st.text_area("Missing information", MI_SEP.join(d["missing_information"]), key=f"mi_{did}",
                         disabled=run["confirmed"], height=120)
            st.text_area("Next action", d["next_action"], key=f"na_{did}", disabled=run["confirmed"])
            for c in checks:
                if c["status"] != "pass":
                    mark = "✕" if c["status"] == "fail" else "!"
                    st.markdown(f'<div class="flag">{mark} {c["rule"]} — {c["detail"]}</div>', unsafe_allow_html=True)

    with st.expander("Details"):
        res = run.get("draft_result") or {}
        src = run.get("source")
        st.markdown(
            f'<div class="muted">Run {rid}'
            + (f' · {src["file"]} row {src["row"]} {src.get("record_id") or ""}' if src else "")
            + f' · Laya {tri.get("checkpoint") or "?"} {tri["latency_ms"]} ms'
            + (f' · {res.get("model")} {res.get("latency_ms")} ms' if res else "")
            + f' · truncated {tri.get("truncated")}</div>', unsafe_allow_html=True)
        if run.get("reference"):
            st.markdown('<div class="muted">Dataset label: '
                        + " · ".join(f"{LABELS[f]} {v}" for f, v in run["reference"].items()) + "</div>",
                        unsafe_allow_html=True)
        for f, r in tri["fields"].items():
            if r["review_reason"]:
                st.markdown(f'<div class="muted">{LABELS[f]}: {r["review_reason"]}</div>', unsafe_allow_html=True)
        probs = {LABELS[f]: pd.Series(r["probabilities"], dtype=float).sort_values(ascending=False).round(3)
                 for f, r in tri["fields"].items() if r["probabilities"]}
        pcols = st.columns(len(probs) or 1)
        for col, (name, series) in zip(pcols, probs.items()):
            col.dataframe(series.rename(name).to_frame(), width="stretch")
        st.json({"config": settings.public(), "laya_raw": tri["raw_response"]}, expanded=False)


# ---------------------------------------------------------------- page
st.title("Handoff")
tab_work, tab_batch, tab_hist = st.tabs(["Workbench", "Batch", "History"])

with tab_work:
    complaint = st.text_area("Complaint", key="complaint_text", height=96, label_visibility="collapsed",
                             placeholder="Paste or type a fictional complaint")
    cols = st.columns([1.1] + [1] * len(PRESETS) + [3])
    clicked = cols[0].button("Generate", type="primary", disabled=not complaint.strip(), width="stretch")
    for col, (name, text) in zip(cols[1:], PRESETS.items()):
        col.button(name, on_click=set_preset, args=(text,), width="stretch")
    if clicked:
        start_run(complaint.strip())
    if ss.run:
        st.divider()
        render_case(ss.run, complaint)
    st.markdown(f'<div class="muted" style="margin-top:2rem">Laya {settings.public()["laya_model"]} · '
                f'{settings.draft_model} · fictional complaints only, confirming saves a local record</div>',
                unsafe_allow_html=True)

with tab_batch:
    files = batch.list_datasets(settings.dataset_dir)
    UPLOAD = "Upload CSV"
    c1, c2, c3, c4 = st.columns([3, 1, 1, 1.1], vertical_alignment="bottom")
    src = c1.selectbox("Dataset", [p.name for p in files] + [UPLOAD], key="b_src")
    start = c2.number_input("From row", min_value=1, value=1, step=1, key="b_start")
    count = c3.number_input("Rows", min_value=1, max_value=200, value=20, step=5, key="b_count")
    upload = st.file_uploader("CSV", type="csv", label_visibility="collapsed") if src == UPLOAD else None
    source = upload if src == UPLOAD else next((p for p in files if p.name == src), None)
    if c4.button("Import", type="primary", disabled=source is None, width="stretch"):
        import_batch(source, int(start), int(count))

    queue = ss.batch
    if queue:
        info = ss.batch_info
        table = pd.DataFrame([{
            "Row": r["source"]["row"],
            "Complaint": r["complaint"][:90],
            **{LABELS[f]: ("—" if r["triage"]["fields"][f]["needs_review"] else r["triage"]["fields"][f]["value"])
               if r["triage"] else "" for f in taxonomy.FIELDS},
            "Status": case_status(r)} for r in queue])
        event = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun",
                             selection_mode="single-row", key="b_table")
        done = [r for r in queue if r["triage"]]
        agree = sum(r["triage"]["fields"]["routing_destination"]["value"] == r["reference"]["routing_destination"]
                    for r in done)
        st.markdown(f'<div class="muted">{info["file"]} · rows {info["start"]}–{info["start"] + len(queue) - 1} '
                    f'of {info["eligible"]} credit-card rows, Heldout excluded · team matches dataset label '
                    f'{agree}/{len(done)} · {sum(case_status(r) == "Saved" for r in queue)} saved</div>',
                    unsafe_allow_html=True)
        sel = event.selection.rows if event and event.selection else []
        if sel:
            st.divider()
            render_case(queue[sel[0]])

# ---------------------------------------------------------------- history
with tab_hist:
    runs = store.list_runs()
    if runs:
        df = pd.DataFrame(runs)[["created_at", "status", "complaint", "triage_overridden", "draft_edited", "draft_attempts"]]
        df.columns = ["Time", "Status", "Complaint", "Re-routed", "Edited", "Drafts"]
        st.dataframe(df, hide_index=True, width="stretch")
        rid = st.selectbox("Run", [r["run_id"] for r in runs], label_visibility="collapsed")
        r = store.get_run(rid)
        if r:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f'<div class="quote">{r["complaint"]}</div>', unsafe_allow_html=True)
                if r["laya_error"]:
                    st.error(r["laya_error"])
                sugg = r["laya_suggestion_json"] or {}
                final = r["final_triage_json"] or {}
                st.dataframe(pd.DataFrame([{"": LABELS[f], "Laya": (v or {}).get("value"),
                                            "Confidence": conf((v or {}).get("confidence")), "Final": final.get(f)}
                                           for f, v in sugg.items()]), hide_index=True, width="stretch")
                st.markdown(f'<div class="muted">{r["status"]} · Laya {r["laya_latency_ms"]} ms · '
                            + " · ".join(f'{d["model"]} {d["latency_ms"]} ms' for d in r["drafts"]) + "</div>",
                            unsafe_allow_html=True)
            with c2:
                fd = r["final_draft_json"]
                if fd:
                    st.markdown(f'**Customer report**  \n{fd["customer_report"]}')
                    st.markdown("**Missing information**  \n" + "\n".join(f"- {x}" for x in fd["missing_information"]))
                    st.markdown(f'**Next action**  \n{fd["next_action"]}')
                with st.expander("All drafts and config"):
                    st.json({"drafts": r["drafts"], "config": r["config_json"]}, expanded=False)
