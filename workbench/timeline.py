"""Case timeline lines from the events table: what Laya suggested, what staff changed, which model drafted."""
from __future__ import annotations

from datetime import datetime

SHORT = {"product": "Product", "routing_destination": "Team", "urgency_level": "Urgency", "escalation_required": "Escalation"}


def local_time(iso: str | None, today=None) -> str:
    if not iso:
        return ""
    t = datetime.fromisoformat(iso).astimezone()
    today = today or datetime.now().astimezone().date()
    return t.strftime("%H:%M") if t.date() == today else t.strftime("%b %d %H:%M")


def _routing(r: dict) -> str:
    return " · ".join(
        (f"Escalation {v}" if f == "escalation_required" else v) if v else f"{SHORT[f]} needs human"
        for f, v in r.items() if f != "product")


def lines(events: list[dict]) -> list[tuple[str, str, str]]:
    out, n_draft = [], 0
    for e in events:
        d, t = e["data"] or {}, local_time(e["at"])
        if e["kind"] == "triaged":
            out.append((t, "Laya suggested", _routing(d.get("suggestion") or {})))
        elif e["kind"] == "laya_error":
            out.append((t, "Laya failed", d.get("error") or ""))
        elif e["kind"] == "routed":
            ch = d.get("changed") or {}
            out.append((t, "Routing confirmed",
                        " · ".join(f"{SHORT[f]} → {v[1]}" for f, v in ch.items() if f != "product") or "as suggested"))
        elif e["kind"] in ("draft", "draft_error"):
            n_draft += 1
            secs = f"{d['latency_ms'] / 1000:.0f} s" if d.get("latency_ms") else ""
            detail = " · ".join(x for x in (d.get("model"), secs) if x)
            out.append((t, f"Draft {n_draft}" + (" failed" if e["kind"] == "draft_error" else ""),
                        detail if e["kind"] == "draft" else (d.get("error") or "")[:160]))
        elif e["kind"] == "reopened":
            out.append((t, "Routing reopened", ""))
        elif e["kind"] == "handed_off":
            out.append((t, "Handed off", "edited" if d.get("edited") else ""))
    return out
