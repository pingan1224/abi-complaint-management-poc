"""Complaint Handoff Workbench (Streamlit).

One inbox, one case view, two steps per case:
  1. Routing: Laya's suggestion is pre-filled; fields Laya abstained on are left empty for staff to decide.
     Confirming the routing queues the draft in the background (workbench/drafting.py).
  2. Review: staff edit the draft and hand the case off.
Every step is an event in SQLite and shows as the case timeline.

Look: compact, line-separated panes after the Laya Playground (theme in .streamlit/config.toml).

Run:  .venv\\Scripts\\streamlit run app.py
"""
from __future__ import annotations

import html
import re

import pandas as pd
import streamlit as st

from workbench import batch, config, drafting, laya_client, rules, taxonomy, timeline
from workbench.store import Store

MI_SEP = chr(10)
LABELS = {"product": "Product", "routing_destination": "Team", "urgency_level": "Urgency", "escalation_required": "Escalation"}
PRESETS = {
    "Duplicate charge": "I only bought one thing at the same store yesterday, but my statement shows two identical charges from that store.",
    "Unauthorized $38": "Today I saw a $38 charge on my credit card that I did not make.",
    "Vague": "There is a problem with my bill. Can you please take a look?",
}
GROUPS = [("Routing", ("routing", "laya_error")), ("Review", ("drafting", "review")), ("Handed off", ("handed_off",))]
DOT = {"Critical": ":red[●]", "High": ":orange[●]", "Medium": ":gray[●]", "Low": ":gray[○]"}
CSS = """
<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {display: none;}
:root {--line: #e3e5e8; --band: #f6f7f9; --muted: #6a737d; --blue: #1f6feb; --sel: #eef4ff; --amber: #d4a72c;}
.block-container, [data-testid="stMainBlockContainer"] {max-width: none; padding: 0 !important;}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {gap: 0;}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {margin-bottom: 0 !important;}
/* top bar */
.st-key-topbar {background: var(--band); border-bottom: 1px solid var(--line); padding: 0.45rem 1rem; min-height: 3rem;}
.st-key-topbar [data-testid="stHorizontalBlock"] {gap: 0.5rem; align-items: center;}
.st-key-topbar button {min-height: 2rem; padding: 0.2rem 0.8rem;}
.crumb {font-size: 0.95rem;} .crumb b {font-weight: 600;} .crumb span {color: var(--muted); margin: 0 0.4rem;}
.ver {color: var(--muted); font-size: 0.85rem; text-align: right; padding-right: 0.5rem; font-variant-numeric: tabular-nums;}
/* panes */
[data-testid="stMain"] [data-testid="stHorizontalBlock"] {gap: 0;}
.st-key-inbox {max-height: calc(100vh - 3rem); overflow-y: auto; flex-wrap: nowrap;}
.st-key-case {max-height: calc(100vh - 3rem); overflow-y: auto; flex-wrap: nowrap;}
.band {background: var(--band); border-bottom: 1px solid var(--line); padding: 0.55rem 1rem; display: flex;
       align-items: baseline; gap: 0.5rem; font-size: 0.95rem;}
.band b {font-weight: 600;} .band .n {color: var(--muted); font-size: 0.88rem;}
.band .r {margin-left: auto; color: var(--muted); font-size: 0.85rem;}
.case-band {border-top: 1px solid var(--line);}
.sub {color: var(--muted); font-size: 0.8rem; padding: 0.5rem 1rem 0.3rem; border-bottom: 1px solid var(--line);
      display: flex; justify-content: space-between;}
/* inbox rows */
.st-key-inbox [data-testid="stElementContainer"], .st-key-inbox [data-testid="stMarkdownContainer"] {margin: 0 !important;}
.st-key-inbox button {justify-content: flex-start; border: 0; border-bottom: 1px solid var(--line);
      border-left: 2px solid transparent; border-radius: 0; background: transparent; min-height: 0; padding: 0.5rem 1rem;}
.st-key-inbox button:hover {background: var(--band);}
.st-key-inbox button p {white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: left;}
.st-key-inbox button div {min-width: 0; max-width: 100%;}
.st-key-inbox button > div {justify-content: flex-start; width: 100%;}
[data-testid="stColumn"]:has(> div > .st-key-inbox), [data-testid="stColumn"]:has(.st-key-inbox) {border-right: 1px solid var(--line);
      min-height: calc(100vh - 3rem);}
/* case rows: mono key on the left, value on the right, a hairline between rows */
[class*="st-key-kv_"] {border-bottom: 1px solid var(--line); padding: 0.5rem 1rem;}
[class*="st-key-kv_"] [data-testid="stHorizontalBlock"] {gap: 1rem; align-items: flex-start;}
.key {display: block; padding-top: 0.35rem; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.82rem; font-weight: 600;}
.key.need {color: #9a6700;}
.quote {line-height: 1.65; white-space: pre-wrap; max-height: 11rem; overflow-y: auto; padding: 0.7rem 1rem;
        border-bottom: 1px solid var(--line);}
.tag {font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.75rem; border: 1px solid var(--line);
      border-radius: 0.3rem; padding: 0.05rem 0.35rem; background: #fff; white-space: nowrap;}
.tag.Critical {color: #cf222e; border-color: #f5c2c7;} .tag.High {color: #bc4c00; border-color: #f2d0b5;}
.tag.Yes {color: #cf222e; border-color: #f5c2c7;}
.val {font-size: 0.95rem;}
[class*="st-key-need_"] [data-baseweb="select"] > div, [class*="st-key-need_"] [data-testid="stSelectbox"] > div > div,
[class*="st-key-need_"] [role="radiogroup"] {box-shadow: 0 0 0 1.5px var(--amber); border-radius: 0.375rem;}
[role="radiogroup"] {width: fit-content;}
[class*="st-key-actions"] {padding: 0.6rem 1rem; border-bottom: 1px solid var(--line);}
[class*="st-key-actions"] [data-testid="stHorizontalBlock"] {gap: 0.5rem; justify-content: flex-end;}
[class*="st-key-actions"] [data-testid="stColumn"] {flex: 0 0 auto !important; width: auto !important; min-width: 0;}
.st-key-case textarea {font-size: 0.92rem;}
.flag {font-size: 0.82rem; color: #9a6700; padding: 0.35rem 1rem; border-bottom: 1px solid var(--line);}
.state {color: var(--muted); padding: 0.7rem 1rem; border-bottom: 1px solid var(--line);}
.tl {font-size: 0.85rem; padding: 0.35rem 1rem; border-bottom: 1px solid var(--line); font-variant-numeric: tabular-nums;}
.tl .t {color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.78rem;
        margin-right: 0.8rem;}
.tl .x {color: var(--muted);}
.muted {color: var(--muted); font-size: 0.8rem;}
.st-key-details {padding: 0.6rem 1rem 2rem;}
.empty {color: var(--muted); padding: 2rem 1rem;}
.spin {display: inline-block; width: 0.7rem; height: 0.7rem; border: 2px solid var(--line); border-top-color: var(--blue);
       border-radius: 50%; animation: s 0.8s linear infinite; vertical-align: -1px; margin-right: 0.4rem;}
@keyframes s {to {transform: rotate(360deg);}}
@media (prefers-reduced-motion: reduce) {.spin {animation: none;}}
</style>
"""

st.set_page_config(page_title="Handoff", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
settings = config.load()
store = Store(settings.db_path)
ss = st.session_state
ss.setdefault("sel", None)
ALL_PRODUCTS = taxonomy.is_all_products(laya_client.questions_for(settings)[0])
TEAMS = list(taxonomy.PRODUCT_OF_TEAM) if ALL_PRODUCTS else taxonomy.FIELDS["routing_destination"]
URGENCY = taxonomy.FIELDS["urgency_level"]  # Low .. Critical
ROUTING_FIELDS = ["routing_destination", "urgency_level", "escalation_required"]


def model_label() -> str:
    folder = re.split(r"[\\/]", settings.laya_questions_file.rstrip("\\/"))[-2] if settings.laya_questions_file else ""
    return f"Laya {folder or settings.public()['laya_model']} · {settings.draft_model}"


# ---------------------------------------------------------------- case data
def suggestion(case: dict) -> dict:
    """Laya's value per routing field, None where Laya abstained (needs human)."""
    fields = case.get("laya_suggestion_json") or {}
    return {f: (None if (fields.get(f) or {}).get("needs_review", True) else fields[f].get("value")) for f in ROUTING_FIELDS}


def current_routing(case: dict) -> dict:
    return case.get("routing_json") or suggestion(case)


def priority(case: dict) -> tuple:
    """Escalation Yes first, then Critical -> Low (unknown counts as High), oldest first."""
    r = current_routing(case)
    urg = r.get("urgency_level")
    rank = URGENCY.index(urg) if urg in URGENCY else URGENCY.index("High")
    return (0 if r.get("escalation_required") == "Yes" else 1, -rank, case["created_at"])


def row_label(case: dict) -> str:
    r = current_routing(case)
    text = " ".join(case["complaint"].split())[:120].replace("[", "(").replace("]", ")").replace("*", "").replace("_", " ")
    if case["stage"] == "laya_error":
        return f":red[!] {text}"
    if case["stage"] == "routing" and any(v is None for v in r.values()):
        mark = ":orange[○]"
    else:
        mark = DOT.get(r.get("urgency_level"), ":gray[○]")
    esc = " :red[↑]" if r.get("escalation_required") == "Yes" else ""
    if case["stage"] == "drafting":
        return f"{mark}{esc} :gray[{text}]"
    return f"{mark}{esc} {text}"


def next_case(cases: list[dict], stages: tuple, exclude: str) -> str | None:
    todo = sorted((c for c in cases if c["stage"] in stages and c["run_id"] != exclude), key=priority)
    return todo[0]["run_id"] if todo else None


# ---------------------------------------------------------------- actions
def add_case(text: str, source: dict | None = None, reference: dict | None = None) -> str:
    cfg = settings.public() | ({"source": source} if source else {})
    rid = store.new_run(text, cfg, source, reference)
    try:
        tri = laya_client.triage(text, settings)
    except laya_client.LayaError as e:
        store.save_laya(rid, ok=False, request=laya_client.build_request(text, settings), error=str(e))
        return rid
    store.save_laya(rid, ok=True, result=tri)
    return rid


def retry_triage(case: dict) -> None:
    try:
        tri = laya_client.triage(case["complaint"], settings)
    except laya_client.LayaError as e:
        store.save_laya(case["run_id"], ok=False, request=laya_client.build_request(case["complaint"], settings), error=str(e))
        return
    store.save_laya(case["run_id"], ok=True, result=tri)


def import_rows(source, start: int, count: int) -> None:
    try:
        rows, info = batch.read_rows(source, start, count, settings.heldout_csv,
                                     product=None if ALL_PRODUCTS else "Credit card")
    except (batch.BatchError, OSError, UnicodeDecodeError) as e:
        st.error(str(e))
        return
    bar = st.progress(0.0)
    for i, r in enumerate(rows, 1):
        ref = {f: r.get(f) for f in (["product"] if ALL_PRODUCTS else []) + ROUTING_FIELDS}
        rid = add_case(r[batch.TEXT_COLUMN].strip(),
                       {"file": info["file"], "row": r["_row"], "record_id": r.get("course_record_id")}, ref)
        bar.progress(i / max(1, len(rows)), text=f"{i}/{len(rows)}")
        if store.get_run(rid)["laya_error"]:
            break
    bar.empty()


def confirm_routing(case: dict, routing: dict, cases: list[dict]) -> None:
    sugg = suggestion(case)
    full = ({"product": taxonomy.PRODUCT_OF_TEAM.get(routing["routing_destination"])} if ALL_PRODUCTS else {}) | routing
    changed = {f: [sugg[f], routing[f]] for f in ROUTING_FIELDS if sugg[f] != routing[f]}
    store.route(case["run_id"], full, changed)
    drafting.submit(case["run_id"], case["complaint"], full, settings, store)
    ss.sel = next_case(cases, ("routing",), case["run_id"]) or case["run_id"]


def hand_off(case: dict, run: dict, final_draft: dict, draft: dict, checks: list, cases: list[dict]) -> None:
    routing = run["routing_json"]
    sugg = suggestion(case)
    store.confirm(case["run_id"], final_triage=routing, overridden=any(sugg[f] != routing[f] for f in ROUTING_FIELDS),
                  final_draft=final_draft, draft_id=draft["draft_id"], edited=final_draft != draft["draft_json"],
                  rule_check=checks)
    ss.sel = (next_case(cases, ("review",), case["run_id"]) or next_case(cases, ("routing",), case["run_id"])
              or case["run_id"])


# ---------------------------------------------------------------- views
KEYS = {"routing_destination": "routing_destination", "urgency_level": "urgency_level",
        "escalation_required": "escalation_required"}


def tag(value: str | None) -> str:
    return f'<span class="tag {html.escape(value or "")}">{html.escape(value or "needs human")}</span>'


def band(title: str, n: str = "", right: str = "", top: bool = False) -> None:
    st.markdown(f'<div class="band{" case-band" if top else ""}"><b>{title}</b><span class="n">{n}</span>'
                f'<span class="r">{right}</span></div>', unsafe_allow_html=True)


def inbox(cases: list[dict]) -> None:
    with st.container(key="inbox"):
        band("Inbox", f"{len(cases)} cases")
        for name, stages in GROUPS:
            group = sorted((c for c in cases if c["stage"] in stages), key=priority)
            if name == "Handed off":
                group.sort(key=lambda c: c["created_at"], reverse=True)
            st.markdown(f'<div class="sub"><span>{name}</span><span>{len(group)}</span></div>', unsafe_allow_html=True)
            for c in group:
                if st.button(row_label(c), key=f"row_{c['run_id']}", width="stretch"):
                    ss.sel = c["run_id"]
                    st.rerun()
    if ss.sel:
        st.markdown(f"<style>.st-key-row_{ss.sel} button {{background: var(--sel) !important; "
                    f"border-left-color: var(--blue) !important;}}</style>", unsafe_allow_html=True)


def kv(key: str, need: bool = False):
    """One key/value row; returns the value cell."""
    row = st.container(key=f"kv_{key}")
    k, v = row.columns([1, 4.5], vertical_alignment="top")
    k.markdown(f'<span class="key{" need" if need else ""}">{key}</span>', unsafe_allow_html=True)
    return v


def routing_fields(case: dict, locked: bool) -> dict:
    rid, sugg = case["run_id"], suggestion(case)
    start = case.get("routing_json") or sugg
    for f in ROUTING_FIELDS:
        if f"{f}_{rid}" not in ss:
            ss[f"{f}_{rid}"] = start[f]
    val = {f: ss[f"{f}_{rid}"] for f in ROUTING_FIELDS}
    if locked:  # decided: plain values, readable at a glance
        for f in ROUTING_FIELDS:
            v = val[f]
            kv(KEYS[f]).markdown(tag(v) if f != "routing_destination" else f'<span class="val">{html.escape(v or "")}</span>',
                                 unsafe_allow_html=True)
        return val
    widgets = {
        "routing_destination": lambda: st.selectbox("Team", TEAMS, key=f"routing_destination_{rid}", placeholder="Choose",
                                                    label_visibility="collapsed"),
        "urgency_level": lambda: st.segmented_control("Urgency", URGENCY, key=f"urgency_level_{rid}",
                                                      label_visibility="collapsed"),
        "escalation_required": lambda: st.segmented_control("Escalation", taxonomy.ESCALATION_VALUES,
                                                            key=f"escalation_required_{rid}", label_visibility="collapsed"),
    }
    for f in ROUTING_FIELDS:
        need = val[f] is None
        with kv(KEYS[f], need).container(key=f"{'need_' if need else 'f_'}{f}"):
            widgets[f]()
    return {f: ss[f"{f}_{rid}"] for f in ROUTING_FIELDS}


def details(case: dict, run: dict) -> None:
    with st.container(key="details"), st.expander("Details"):
        src, ref = run.get("source_json"), run.get("reference_json")
        tri = run.get("laya_suggestion_json") or {}
        drafts = run.get("drafts") or []
        st.markdown(
            f'<div class="muted">Case {case["run_id"]}'
            + (f' · {html.escape(src["file"])} row {src["row"]} {src.get("record_id") or ""}' if src else "")
            + f' · Laya {run.get("laya_checkpoint") or "?"} {run.get("laya_latency_ms") or "?"} ms'
            + "".join(f' · {d["model"]} {d["latency_ms"]} ms' for d in drafts if d.get("latency_ms"))
            + "</div>", unsafe_allow_html=True)
        if ref:
            st.markdown('<div class="muted">Dataset label: '
                        + " · ".join(f"{LABELS[f]} {html.escape(str(v))}" for f, v in ref.items()) + "</div>",
                        unsafe_allow_html=True)
        for f, r in tri.items():
            if r.get("review_reason"):
                st.markdown(f'<div class="muted">{LABELS[f]}: {html.escape(r["review_reason"])}</div>', unsafe_allow_html=True)
        probs = {LABELS[f]: pd.Series(r["probabilities"], dtype=float).sort_values(ascending=False).round(3)
                 for f, r in tri.items() if r.get("probabilities")}
        if probs:
            for col, (name, series) in zip(st.columns(len(probs)), probs.items()):
                col.dataframe(series.rename(name).to_frame(), width="stretch")
        st.json({"config": run.get("config_json"), "laya_raw": run.get("laya_raw_json")}, expanded=False)


def actions(key: str):
    """Right-aligned action bar; returns columns left to right."""
    return st.container(key=f"actions_{key}").columns(3)


def case_view(case: dict, cases: list[dict]) -> None:
    rid, stage = case["run_id"], case["stage"]
    run = store.get_run(rid)
    src = run.get("source_json")
    band("Complaint", "", (f'{html.escape(src["file"])} row {src["row"]}' if src else "") + "&nbsp;&nbsp;"
         + timeline.local_time(case["created_at"]))
    st.markdown(f'<div class="quote">{html.escape(case["complaint"])}</div>', unsafe_allow_html=True)

    if stage == "laya_error":
        st.markdown(f'<div class="flag">{html.escape(run["laya_error"] or "")}</div>', unsafe_allow_html=True)
        if actions("err")[-1].button("Retry triage", key=f"retry_tri_{rid}", type="primary"):
            with st.spinner("Triaging"):
                retry_triage(case)
            st.rerun()
        timeline_view(rid)
        return

    n_need = sum(v is None for v in suggestion(case).values())
    band("Routing", "", "" if stage != "routing" else (f"{n_need} needs human" if n_need else ""), top=True)
    routing = routing_fields(case, locked=stage != "routing")
    drafts = run["drafts"]
    last = drafts[-1] if drafts else None

    if stage == "routing":
        ready = all(v is not None for v in routing.values())
        if actions("route")[-1].button("Confirm routing", key=f"route_{rid}", type="primary", disabled=not ready):
            confirm_routing(case, routing, cases)
            st.rerun()

    elif stage == "drafting":
        band("Draft", "", html.escape(settings.draft_model), top=True)
        if drafting.running(rid):
            st.markdown('<div class="state"><span class="spin"></span>Drafting</div>', unsafe_allow_html=True)
        elif actions("redraft")[-1].button("Retry draft", key=f"redraft_{rid}", type="primary"):
            drafting.submit(rid, case["complaint"], run["routing_json"], settings, store)  # app restarted mid-draft
            st.rerun()

    elif stage == "review" and last and last["status"] != "ok":
        band("Draft", "", html.escape(last.get("model") or settings.draft_model), top=True)
        st.markdown(f'<div class="flag">{html.escape(last["error"] or "")}</div>', unsafe_allow_html=True)
        _, b1, b2 = actions("drafterr")
        if b1.button("Change routing", key=f"reopen_{rid}", type="tertiary"):
            store.reopen(rid)
            st.rerun()
        if b2.button("Retry draft", key=f"redraft_{rid}", type="primary"):
            store.redraft(rid)
            drafting.submit(rid, case["complaint"], run["routing_json"], settings, store)
            st.rerun()

    elif stage == "review" and last:
        d, did = last["draft_json"], last["draft_id"]
        secs = f' · {last["latency_ms"] / 1000:.0f} s' if last.get("latency_ms") else ""
        band("Draft", "", html.escape(last.get("model") or "") + secs, top=True)
        kv("customer_report").text_area("customer_report", d["customer_report"], key=f"cr_{did}",
                                        label_visibility="collapsed", height=96)
        kv("missing_information").text_area("missing_information", MI_SEP.join(d["missing_information"]),
                                            key=f"mi_{did}", label_visibility="collapsed", height=96)
        kv("next_action").text_area("next_action", d["next_action"], key=f"na_{did}", label_visibility="collapsed", height=80)
        edited = {"customer_report": ss[f"cr_{did}"].strip(),
                  "missing_information": [x.strip() for x in ss[f"mi_{did}"].splitlines() if x.strip()],
                  "next_action": ss[f"na_{did}"].strip()}
        checks = rules.check(case["complaint"], edited)
        for c in checks:
            if c["status"] != "pass":
                mark = "✕" if c["status"] == "fail" else "!"
                st.markdown(f'<div class="flag">{mark} {html.escape(c["rule"])} · {html.escape(c["detail"])}</div>',
                            unsafe_allow_html=True)
        _, b1, b2 = actions("handoff")
        if b1.button("Change routing", key=f"reopen_{rid}", type="tertiary"):
            store.reopen(rid)
            st.rerun()
        ok = bool(edited["customer_report"]) and bool(edited["next_action"])
        if b2.button("Hand off", key=f"handoff_{rid}", type="primary", disabled=not ok):
            hand_off(case, run, edited, last, checks, cases)
            st.rerun()

    elif stage == "handed_off":
        fd = run.get("final_draft_json") or {}
        band("Draft", "", "Handed off", top=True)
        if fd:
            kv("customer_report").markdown(f'<span class="val">{html.escape(fd["customer_report"])}</span>', unsafe_allow_html=True)
            kv("missing_information").markdown(
                "<br>".join(f'<span class="val">{html.escape(x)}</span>' for x in fd["missing_information"]) or "—",
                unsafe_allow_html=True)
            kv("next_action").markdown(f'<span class="val">{html.escape(fd["next_action"])}</span>', unsafe_allow_html=True)

    timeline_view(rid)
    details(case, run)


def timeline_view(rid: str) -> None:
    rows = timeline.lines(store.events(rid))
    band("Timeline", "", "", top=True)
    st.markdown("".join(
        f'<div class="tl"><span class="t">{t}</span>{html.escape(w)}'
        + (f' <span class="x">· {html.escape(x)}</span>' if x else "") + "</div>" for t, w, x in rows),
        unsafe_allow_html=True)


def body() -> None:
    cases = store.inbox()
    if ss.get("polling") and not drafting.any_running():
        ss.polling = False
        st.rerun(scope="app")  # drafts finished: one full rerun turns the polling off
    ids = {c["run_id"] for c in cases}
    if ss.sel not in ids:
        ss.sel = next_case(cases, ("routing",), "") or next_case(cases, ("review",), "") or (cases[0]["run_id"] if cases else None)
    left, right = st.columns([1, 2.6], gap=None)
    with left:
        inbox(cases)
    with right, st.container(key="case"):
        if ss.sel:
            case_view(next(c for c in cases if c["run_id"] == ss.sel), cases)
        else:
            st.markdown('<div class="empty">No cases. Add one with New or Import.</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- page
if ss.pop("clear_new", False):
    ss.new_text = ""
with st.container(key="topbar"):
    top = st.columns([3, 4, 0.55, 0.65], vertical_alignment="center")
    top[0].markdown('<div class="crumb"><b>Handoff</b><span>/</span>Inbox</div>', unsafe_allow_html=True)
    top[1].markdown(f'<div class="ver">{html.escape(model_label())}</div>', unsafe_allow_html=True)
    with top[2].popover("New", width="stretch"):
        text = st.text_area("Complaint", key="new_text", height=120, label_visibility="collapsed")
        pcols = st.columns(len(PRESETS))
        for col, (name, preset) in zip(pcols, PRESETS.items()):
            col.button(name, on_click=lambda p=preset: ss.update(new_text=p), width="stretch", key=f"preset_{name}")
        if st.button("Add", type="primary", disabled=not text.strip(), key="add"):
            with st.spinner("Triaging"):
                ss.sel = add_case(text.strip())
            ss.clear_new = True
            st.rerun()
    with top[3].popover("Import", width="stretch"):
        files = batch.list_datasets(settings.dataset_dir)
        UPLOAD = "Upload CSV"
        src = st.selectbox("Dataset", [p.name for p in files] + [UPLOAD], key="b_src")
        c1, c2 = st.columns(2)
        start = c1.number_input("From row", min_value=1, value=1, step=1, key="b_start")
        count = c2.number_input("Rows", min_value=1, max_value=200, value=10, step=5, key="b_count")
        upload = st.file_uploader("CSV", type="csv", label_visibility="collapsed") if src == UPLOAD else None
        source = upload if src == UPLOAD else next((p for p in files if p.name == src), None)
        if st.button("Import", type="primary", disabled=source is None, key="b_import"):
            import_rows(source, int(start), int(count))
            ss.sel = None
            st.rerun()

polling = drafting.any_running()
ss.polling = polling
st.fragment(run_every=2 if polling else None)(body)()
