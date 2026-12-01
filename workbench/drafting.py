"""Background drafting: confirming the routing queues the draft, so staff can move to the next case.

Same call as before (handoff.generate_handoff with the team guidance, then rules.check); only the
timing changes. The thread pool lives in this imported module, so it survives Streamlit reruns.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

from . import handoff, rules, taxonomy
from .config import Settings
from .store import Store

_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="draft")
_jobs: dict[str, Future] = {}


def _run(run_id: str, complaint: str, routing: dict, settings: Settings, store: Store) -> None:
    guidance = taxonomy.GUIDANCE.get(routing.get("routing_destination") or "")
    try:
        res = handoff.generate_handoff(complaint, routing, guidance, settings)
    except handoff.DraftError as e:
        store.save_draft(run_id, routing, ok=False, error=str(e), config=settings.public())
        return
    except Exception as e:  # noqa: BLE001  never leave a case stuck in "drafting"
        store.save_draft(run_id, routing, ok=False, error=f"{e.__class__.__name__}: {e}"[:300], config=settings.public())
        return
    store.save_draft(run_id, routing, ok=True, result=res, rule_check=rules.check(complaint, res["draft"]))


def submit(run_id: str, complaint: str, routing: dict, settings: Settings, store: Store) -> None:
    _jobs[run_id] = _pool.submit(_run, run_id, complaint, dict(routing), settings, store)


def running(run_id: str) -> bool:
    f = _jobs.get(run_id)
    return f is not None and not f.done()


def any_running() -> bool:
    return any(not f.done() for f in _jobs.values())
