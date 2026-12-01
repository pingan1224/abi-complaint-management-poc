"""Step 1: triage with Laya's local HTTP server (POST /predict).

The request asks three `choice` questions in English and passes `min_confidence`
so Laya can abstain. The parser is deliberately tolerant about field names
(`answer_confidence` vs `confidence`, `answers` wrapper or not) because the exact
response shape must be checked against the pinned Laya version; the raw response
is always stored so that it can be audited.

A field is marked "needs human review" when Laya abstains, when Laya routes the
answer to "review", or (fallback) when the confidence is below min_confidence.
It is never silently replaced by a default label.
"""
from __future__ import annotations

import time
from typing import Any

import requests

from . import taxonomy
from .config import Settings


class LayaError(RuntimeError):
    pass


def questions_for(settings: Settings, scope: str = "card") -> tuple[dict, dict | None]:
    """Questions to send, and the escalation key map. A fine-tuned checkpoint must be asked
    exactly the questions it was trained on (LAYA_QUESTIONS_FILE -> its questions.json)."""
    if settings.laya_questions_file and scope == "card":
        return taxonomy.load_questions(settings.laya_questions_file)
    return taxonomy.laya_questions(scope), None


def build_request(complaint: str, settings: Settings, scope: str = "card") -> dict:
    body: dict[str, Any] = {
        "state": {"complaint_narrative": complaint},
        "questions": questions_for(settings, scope)[0],
    }
    # The example server takes a scalar only; a per-bucket map is applied client-side in parse_field.
    if not isinstance(settings.laya_min_confidence, dict):
        body["min_confidence"] = settings.laya_min_confidence
    if settings.laya_model:
        body["model"] = settings.laya_model
    return body


def _answers(resp: dict) -> dict:
    for key in ("answers", "results", "predictions"):
        if isinstance(resp.get(key), dict):
            return resp[key]
    return resp


def _confidence(ans: dict, raw_choice) -> float | None:
    for key in ("answer_confidence", "confidence"):
        v = ans.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    probs = ans.get("probabilities")
    if isinstance(probs, dict) and raw_choice in probs:
        return float(probs[raw_choice])
    return None


def threshold_for(min_conf, ans: dict | None) -> float:
    """Scalar threshold, or the per-option-count bucket of a map (Laya's own bucket spelling)."""
    if not isinstance(min_conf, dict):
        return float(min_conf)
    k = len((ans or {}).get("probabilities") or {}) or 2
    bucket = "choice:" + ("2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+")
    return float(min_conf.get(bucket, min_conf.get("default", 0.0)))


def parse_field(field: str, ans: dict | None, min_conf, esc_map: dict | None = None) -> dict:
    if not isinstance(ans, dict):
        return {"value": None, "raw_choice": None, "confidence": None, "probabilities": {},
                "needs_review": True, "review_reason": "missing from Laya response"}
    raw_choice = ans.get("choice", ans.get("answer", ans.get("label")))
    value = taxonomy.map_choice(field, raw_choice, esc_map)
    probs = ans.get("probabilities") if isinstance(ans.get("probabilities"), dict) else {}
    if field == "escalation_required":
        probs = {(esc_map or taxonomy.ESCALATION_MAP).get(k, k): v for k, v in probs.items()}
    conf = _confidence(ans, raw_choice)

    reasons = []
    # Laya v0.5.2 reports "abstention": "passed" | "abstained" (plus "abstention_threshold")
    # when min_confidence is sent; older docs mention a boolean "abstain".
    abstention = ans.get("abstention")
    if abstention == "abstained" or ans.get("abstain") is True:
        thr = ans.get("abstention_threshold")
        reasons.append("Laya abstained" + (f" (answer_confidence {conf:.2f} < threshold {thr})" if conf is not None and thr is not None else ""))
    if ans.get("route") == "review":
        reasons.append("Laya route = review" + (f": {ans['route_reason']}" if ans.get("route_reason") else ""))
    thr = threshold_for(min_conf, ans)
    if not reasons and abstention != "passed" and conf is not None and conf < thr:
        reasons.append(f"confidence {conf:.2f} < min_confidence {thr:.2f}")
    if value is None:
        reasons.append(f"unrecognized choice {raw_choice!r}")

    return {
        "value": value,
        "raw_choice": raw_choice,
        "confidence": conf,
        "probabilities": probs,
        "prediction_set": ans.get("prediction_set"),
        "needs_review": bool(reasons),
        "review_reason": "; ".join(reasons) or None,
    }


def triage(complaint: str, settings: Settings, scope: str = "card") -> dict:
    """Call Laya once. Raises LayaError on any failure (no fallback labels)."""
    body = build_request(complaint, settings, scope)
    url = settings.laya_url + "/predict"
    t0 = time.perf_counter()
    try:
        r = requests.post(url, json=body, timeout=settings.laya_timeout)
    except requests.RequestException as e:
        raise LayaError(f"Could not reach Laya at {url}: {e.__class__.__name__}. Is the Laya server running?") from e
    latency_ms = round((time.perf_counter() - t0) * 1000)
    if r.status_code != 200:
        raise LayaError(f"Laya returned HTTP {r.status_code}: {r.text[:300]}")
    try:
        raw = r.json()
    except ValueError as e:
        raise LayaError("Laya returned a non-JSON response.") from e

    answers = _answers(raw)
    questions, esc_map = questions_for(settings, scope)
    mc = settings.laya_min_confidence
    if taxonomy.is_all_products(questions):
        # One call answered product and every product's team question; read the team from the
        # predicted product's question. An uncertain product makes the team uncertain too.
        product = parse_field("product", answers.get("product"), mc)
        lean = product["value"] or max(product["probabilities"] or {"Credit card": 1}, key=lambda k: product["probabilities"].get(k, 0))
        team = parse_field("routing_destination", answers.get(taxonomy.TEAM_KEYS.get(lean, "team_card")), mc)
        if product["needs_review"] and not team["needs_review"]:
            team = dict(team, needs_review=True, review_reason="product uncertain")
        fields = {"product": product, "routing_destination": team,
                  **{f: parse_field(f, answers.get(f), mc, esc_map) for f in ("urgency_level", "escalation_required")}}
    else:
        fields = {f: parse_field(f, answers.get(f), mc, esc_map) for f in taxonomy.FIELDS}
    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    routing = raw.get("routing") if isinstance(raw.get("routing"), dict) else {}
    return {
        "fields": fields,
        "checkpoint": routing.get("model") or raw.get("model"),
        "truncated": usage.get("truncated"),
        "latency_ms": latency_ms,
        "request": body,
        "raw_response": raw,
    }


def health(settings: Settings) -> tuple[bool, str]:
    try:
        r = requests.get(settings.laya_url + "/health", timeout=3)
        return r.ok, (r.text[:200] if r.ok else f"HTTP {r.status_code}")
    except requests.RequestException as e:
        return False, e.__class__.__name__
