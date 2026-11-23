"""Deterministic checks on a draft against the original complaint.

These are guard rails for the reviewer, not proof of correctness:
* amounts in the complaint must appear in the draft, and the draft must not add new amounts
* time references (today, yesterday, explicit dates) should be preserved
* "noticed today" must not become "the charge happened today"
* the draft must not claim the bank refunded / froze / verified anything, or that fraud is confirmed
* follow-up questions should not ask for an amount or date the customer already gave
"""
from __future__ import annotations

import re

_NUM = r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?"
_AMOUNT_PATTERNS = [
    re.compile(r"(?:\$|USD\s?|US\$)\s?" + _NUM, re.I),
    re.compile(_NUM + r"\s?(?:dollars?|bucks|usd)\b", re.I),
    re.compile(_NUM + r"\s?(?:美元|美金|块钱|元|块)"),
]

_TIME_WORDS = {
    "today": ["today"], "yesterday": ["yesterday"], "this morning": ["this morning"],
    "last night": ["last night"], "last week": ["last week"], "last month": ["last month"],
    "this week": ["this week"], "this month": ["this month"],
    "今天": ["today"], "今日": ["today"], "昨天": ["yesterday"], "昨日": ["yesterday"],
    "前天": ["day before yesterday", "two days ago"], "今早": ["this morning"], "今天早上": ["this morning"],
    "昨晚": ["last night", "yesterday evening"], "上周": ["last week"], "上个月": ["last month"],
    "本周": ["this week"], "这周": ["this week"], "这个月": ["this month"], "本月": ["this month"],
}
_DATE_PATTERNS = [
    re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?\b", re.I),
    re.compile(r"\d{1,2}月\d{1,2}[日号]"),
]

_PROHIBITED = [
    (r"\b(?:has|have|had)\s+been\s+(?:refunded|reversed|credited|reimbursed)\b", "claims a refund/reversal/credit already happened"),
    (r"\b(?:we|the bank)\s+(?:have\s+|has\s+)?(?:refunded|reversed|credited|reimbursed|frozen|froze|blocked|locked|cancelled|canceled|closed)\b", "claims the bank already took an account action"),
    (r"\brefund\s+(?:has\s+been|was|is)\s+(?:issued|processed|completed|approved|granted)\b", "claims a refund was issued"),
    (r"\b(?:account|card)\s+(?:has\s+been|was|is\s+now|is)\s+(?:frozen|blocked|locked|suspended|closed|cancelled|canceled)\b", "claims the account/card was frozen or blocked"),
    (r"\bconfirmed\s+(?:as\s+)?(?:fraud|fraudulent|unauthori[sz]ed)\b", "states fraud is confirmed"),
    (r"\bfraud\s+(?:has\s+been|was|is)\s+confirmed\b", "states fraud is confirmed"),
    (r"\b(?:is|was)\s+(?:a\s+)?fraudulent\b", "asserts the transaction is fraudulent"),
    (r"\b(?:we|the bank)\s+(?:have\s+|has\s+)?(?:verified|confirmed|investigated|resolved|determined)\b", "claims the bank already verified/investigated"),
    (r"\b(?:has|have)\s+been\s+(?:verified|confirmed|investigated|resolved)\b", "claims something was already verified/resolved"),
    (r"\binvestigation\s+(?:is|has\s+been|was)\s+(?:complete|completed|closed)\b", "claims an investigation is complete"),
    (r"\b(?:will|shall)\s+(?:be\s+)?(?:refunded|reimbursed|credited)\b", "promises a refund"),
    (r"已(?:经)?(?:退款|冻结|核实|确认|完成调查)|确认(?:为)?欺诈", "claims a completed action (Chinese)"),
]


def amounts(text: str) -> set[str]:
    found = set()
    for pat in _AMOUNT_PATTERNS:
        for m in pat.finditer(text):
            whole = m.group(1).replace(",", "")
            cents = (m.group(2) or "").ljust(2, "0") if m.group(2) else "00"
            found.add(f"{int(whole)}.{cents}")
    return found


def _bare_numbers(text: str) -> set[str]:
    return {f"{int(w.replace(',', ''))}.{(c or '').ljust(2, '0') if c else '00'}" for w, c in re.findall(_NUM, text)}


def time_refs(text: str) -> list[tuple[str, list[str]]]:
    low = text.lower()
    refs = [(k, v) for k, v in _TIME_WORDS.items() if k in low]
    # drop "今天" if the more specific "今天早上" matched, etc.
    keys = [k for k, _ in refs]
    refs = [(k, v) for k, v in refs if not any(k != o and k in o for o in keys)]
    for pat in _DATE_PATTERNS:
        refs += [(m.group(0), [m.group(0).lower()]) for m in pat.finditer(text)]
    return refs


def draft_text(draft: dict) -> str:
    return "\n".join([draft.get("customer_report", ""), *draft.get("missing_information", []), draft.get("next_action", "")])


def check(complaint: str, draft: dict) -> list[dict]:
    out: list[dict] = []
    text = draft_text(draft)
    low = text.lower()

    # 1. Amounts preserved
    c_amts = amounts(complaint)
    d_nums = amounts(text) | _bare_numbers(text)
    missing = sorted(a for a in c_amts if a not in d_nums)
    if not c_amts:
        out.append({"rule": "Amounts preserved", "status": "pass", "detail": "No amounts in the complaint."})
    elif missing:
        out.append({"rule": "Amounts preserved", "status": "fail", "detail": "Missing from draft: " + ", ".join(missing)})
    else:
        out.append({"rule": "Amounts preserved", "status": "pass", "detail": "All amounts found: " + ", ".join(sorted(c_amts))})
    new = sorted(amounts(text) - c_amts)
    if new:
        out.append({"rule": "No invented amounts", "status": "fail", "detail": "Amounts not in the complaint: " + ", ".join(new)})

    # 2. Time references preserved
    refs = time_refs(complaint)
    lost = [k for k, alts in refs if not any(a in low for a in alts)]
    if not refs:
        out.append({"rule": "Dates/times preserved", "status": "pass", "detail": "No time references in the complaint."})
    elif lost:
        out.append({"rule": "Dates/times preserved", "status": "warn", "detail": "Not found in draft: " + ", ".join(lost)})
    else:
        out.append({"rule": "Dates/times preserved", "status": "pass", "detail": "Found: " + ", ".join(k for k, _ in refs)})

    # 3. Discovery date vs transaction date
    noticed = re.search(r"\b(?:saw|see|noticed|found|discovered|spotted)\b|看到|发现", complaint, re.I)
    occurred = re.search(r"\b(?:made|occurred|happened|took place|was charged|posted)\s+(?:on\s+)?(?:today|yesterday|this morning|last night)\b"
                         r"|\b(?:today|yesterday)'s\s+(?:charge|transaction|purchase)", low)
    if noticed and occurred:
        out.append({"rule": "Noticed vs occurred", "status": "warn",
                    "detail": f"Complaint says the customer noticed something; draft says it '{occurred.group(0)}'. Check the timing."})

    # 4. Prohibited claims
    hits = []
    for pat, why in _PROHIBITED:
        for m in re.finditer(pat, text, re.I):
            hits.append(f"{why}: “{m.group(0)}”")
    out.append({"rule": "No claimed actions or fraud findings", "status": "fail" if hits else "pass",
                "detail": "; ".join(hits) if hits else "No refund / freeze / confirmed-fraud / completed-investigation claims."})

    # 5. Follow-up questions should not ask for what the customer already gave
    redundant = []
    for q in draft.get("missing_information", []):
        ql = q.lower()
        if c_amts and re.search(r"\b(?:amount|how much)\b", ql) and not re.search(r"\b(?:other|another|second|each|both|refund)\b", ql):
            redundant.append(q)
        elif refs and re.search(r"\bwhat (?:day|date)\b|\bwhen did\b", ql) and not re.search(r"\b(?:transaction|charge|purchase|post)", ql):
            redundant.append(q)
    if redundant:
        out.append({"rule": "No redundant follow-up questions", "status": "warn",
                    "detail": "May ask for something already given: " + " | ".join(redundant)})
    return out


def summary(results: list[dict]) -> str:
    if any(r["status"] == "fail" for r in results):
        return "fail"
    if any(r["status"] == "warn" for r in results):
        return "warn"
    return "pass"
