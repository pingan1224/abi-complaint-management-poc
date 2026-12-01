"""Label vocabulary and demo guidance.

The labels come from the course dataset (ABI_Bank_Complaints_Development_8000.csv),
restricted to the 11 `routing_destination` values observed for product == "Credit card",
which is the project's agreed scope. Descriptions are written for Laya's `criteria`
field (English, short, neutral). Guidance text per team is the most frequent
`recommended_next_action` for that destination in the Development split; it is a
team-level playbook line, not a per-case label, so it is never derived from the
complaint being triaged.
"""

ROUTING = {
    "Card Billing Disputes": "customer disputes a specific charge or billing error on the card statement, e.g. duplicate charge, wrong amount, item not received",
    "Card Fraud & Security": "customer says a charge or account activity was not made or authorized by them, identity theft, stolen or compromised card",
    "Card Pricing & Fees": "complaint about fees, interest rate, APR, late fees, annual fees or other pricing terms",
    "Card Account Servicing": "account maintenance: closing or cancelling the account, credit limit, account status, general account handling",
    "Card Transaction Operations": "a transaction failed, posted incorrectly, was declined, or a balance transfer was processed wrongly",
    "Card Payments/Payoff": "problems making a payment, paying off the balance, or payoff amount and process",
    "Card Rewards": "rewards points, cash back, bonus offers not credited as promised",
    "Card Customer Care": "poor service, unresolved prior contacts, rude staff, broken promises by customer service",
    "Card Underwriting": "credit application decision, denial, or credit determination",
    "Card Collections": "debt collection, delinquency handling, bankruptcy",
    "Card Complaints Resolution": "other card complaints, marketing or advertising issues, unsolicited cards, protection products",
}

URGENCY = {
    "Low": "general question or minor issue, no money at risk, can wait for normal processing",
    "Medium": "a specific money or account problem that needs action in normal processing time",
    "High": "money is at risk or the customer is being harmed now, needs prompt attention",
    "Critical": "active fraud, unauthorized access, or severe ongoing harm that needs immediate action",
}

# Escalation is asked as a choice with neutral keys (A/B) instead of a yes/no (noul)
# question, because noul answers can follow the option labels rather than the text.
ESCALATION_CRITERIA = {
    "A": "yes, needs escalation: suspected unauthorized activity, fraud, security risk, or serious customer harm",
    "B": "no escalation needed: can be handled in normal team processing",
}
ESCALATION_MAP = {"A": "Yes", "B": "No"}
ESCALATION_VALUES = ["Yes", "No"]

GUIDANCE = {
    "Card Billing Disputes": "Review the disputed transaction and prior contacts, verify applicable billing records, and determine correction or escalation.",
    "Card Fraud & Security": "Secure the account or transaction, preserve evidence, and route for fraud investigation with human review.",
    "Card Pricing & Fees": "Verify account terms and charge history, explain the charge, and determine whether adjustment or escalation is warranted.",
    "Card Account Servicing": "Review account status and prior servicing actions, identify the requested account action, and resolve or escalate any control exception.",
    "Card Transaction Operations": "Validate transaction, authorization, and posting details, then correct, dispute, or escalate as appropriate.",
    "Card Payments/Payoff": "Trace the payment, verify status and amount, and resolve posting or payoff exceptions.",
    "Card Rewards": "Review reward-program terms and account activity, calculate the expected reward, and correct or explain any discrepancy.",
    "Card Customer Care": "Review prior contacts and unresolved commitments, address the service failure, and escalate repeated or high-impact issues.",
    "Card Underwriting": "Review the relevant disclosure, decision criteria, and customer communication; route for compliance or specialist review if required.",
    "Card Collections": "Review delinquency status, payment history, notices, and available servicing options before determining the next action.",
    "Card Complaints Resolution": "Review the complaint evidence, identify the specific concern, and determine an appropriate resolution or escalation.",
}

FIELDS = {
    "routing_destination": list(ROUTING),
    "urgency_level": list(URGENCY),
    "escalation_required": ESCALATION_VALUES,
}


# The other 15 destinations in the course data (bank account, prepaid, money transfer).
# Used only by the dataset-wide baseline evaluation; the workbench uses the credit-card set.
ROUTING_OTHER = {
    "Debit Card & ATM Disputes": "debit card or ATM problem: disputed or unauthorized debit card transaction, ATM did not dispense cash",
    "Deposit Operations": "deposits and withdrawals on a checking or savings account, held or missing funds, posting errors",
    "Deposit Account Servicing": "opening, closing or managing a checking or savings account",
    "Overdraft & Fee Review": "overdraft, NSF, insufficient funds or other bank account fees",
    "Payments & Transfers": "sending or receiving payments from a bank account, wires, bill pay, Zelle",
    "Prepaid Fraud & Security": "unauthorized transactions, fraud or scam on a prepaid card",
    "Prepaid Account Servicing": "opening, closing or managing a prepaid card account",
    "Prepaid Fee Review": "fees on a prepaid card",
    "Prepaid Funding Operations": "problems adding or loading money onto a prepaid card",
    "Prepaid Card Disputes": "disputes about prepaid card features, savings or rewards",
    "Prepaid Compliance & Disclosures": "prepaid card advertising, marketing or disclosure problems",
    "Transfer Fraud & Scams": "money transfer fraud or scam, sent money to a scammer",
    "Transfer Operations": "money transfer not received, delayed, or wrong amount",
    "Transfer Compliance & Disclosures": "money transfer disclosures, exchange rate or required information problems",
    "Transfer Customer Support": "customer service problems with a money transfer provider",
}
ROUTING_ALL = {**ROUTING, **ROUTING_OTHER}


def laya_questions(scope: str = "card") -> dict:
    """The three Laya questions, in English. scope="all" asks over all 26 destinations."""
    return {
        "routing_destination": {
            "type": "choice",
            "instructions": ("Which credit card team should handle this customer complaint?" if scope == "card"
                             else "Which bank team should handle this customer complaint?"),
            "criteria": ROUTING if scope == "card" else ROUTING_ALL,
        },
        "urgency_level": {
            "type": "choice",
            "instructions": "How urgent is this customer complaint for the bank?",
            "criteria": URGENCY,
        },
        "escalation_required": {
            "type": "choice",
            "instructions": "Does this complaint need business escalation beyond normal team processing?",
            "criteria": ESCALATION_CRITERIA,
        },
    }


def load_questions(path) -> tuple[dict, dict]:
    """Questions saved beside a fine-tuned checkpoint (questions.json), plus the escalation
    key map derived from the criteria text (the A/B keys differ between wordings)."""
    import json
    from pathlib import Path

    q = json.loads(Path(path).read_text(encoding="utf-8"))
    esc = {}
    for key, desc in q["escalation_required"]["criteria"].items():
        d = str(desc).lower().lstrip()
        esc[key] = "No" if d.startswith(("routine", "no")) else "Yes" if d.startswith(("escalate", "yes")) else None
    if sorted(v for v in esc.values() if v) != ["No", "Yes"]:
        raise ValueError(f"Cannot tell which escalation option means Yes/No in {path}")
    return q, esc


def map_choice(field: str, raw_choice, esc_map: dict | None = None):
    if raw_choice is None:
        return None
    if field == "escalation_required":
        return (esc_map or ESCALATION_MAP).get(raw_choice)
    if field == "routing_destination":
        return raw_choice if raw_choice in ROUTING_ALL else None
    if field == "product":
        return raw_choice if raw_choice in PRODUCTS else None
    return raw_choice if raw_choice in FIELDS[field] else None


# ---------------------------------------------------------------- all products (plan B)
from .taxonomy_all import GUIDANCE as _GUIDANCE_OTHER, TEAM_KEYS, TEAMS as _TEAMS_OTHER  # noqa: E402

PRODUCTS = list(TEAM_KEYS)
TEAMS_BY_PRODUCT = {"Credit card": list(ROUTING), **{p: list(t) for p, t in _TEAMS_OTHER.items()}}
GUIDANCE.update(_GUIDANCE_OTHER)
PRODUCT_OF_TEAM = {t: p for p, ts in TEAMS_BY_PRODUCT.items() for t in ts}


def is_all_products(questions: dict) -> bool:
    return "product" in questions
