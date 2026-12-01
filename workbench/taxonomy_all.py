"""All-product label set (plan B): product question + one team question per product.

One Laya call asks product, the four team questions, urgency and escalation; the team is read from
the question of the predicted product. Training rows carry only the true product's team question.
Credit-card wording is the v1 fine-tune's (questions.json of typed-v1-372) so card behaviour stays comparable.
"""
from __future__ import annotations

PRODUCTS = {
    "Credit card": "credit card account: charges, billing, fees, interest, rewards, card applications",
    "Bank account or service": "checking or savings account, debit card, ATM, deposits, overdraft, bank payments",
    "Money transfers": "sending or receiving money through a transfer service, domestic or international wire or remittance",
    "Prepaid card": "prepaid, payroll, gift, government benefit or other reloadable card",
}

TEAM_KEYS = {
    "Credit card": "team_card",
    "Bank account or service": "team_bank",
    "Money transfers": "team_transfer",
    "Prepaid card": "team_prepaid",
}

# Credit card descriptions are filled from the v1 questions.json at build time (see questions()).
TEAMS = {
    "Bank account or service": {
        "Debit Card & ATM Disputes": "a debit card or ATM transaction the customer disputes or did not authorize, ATM did not dispense cash, card used without permission",
        "Deposit Operations": "deposits and withdrawals: missing or held funds, check deposits, posting errors, funds availability",
        "Deposit Account Servicing": "opening, closing or managing a checking or savings account, account restrictions or closure by the bank",
        "Overdraft & Fee Review": "overdraft, NSF, insufficient funds or other bank account fees and charges",
        "Payments & Transfers": "sending or receiving payments from a bank account: wires, bill pay, Zelle, ACH transfers",
    },
    "Money transfers": {
        "Transfer Fraud & Scams": "the customer was scammed or defrauded, or a transfer was made without their authorization",
        "Transfer Operations": "a transfer was not received, delayed, sent to the wrong recipient, or the wrong amount",
        "Transfer Compliance & Disclosures": "missing or incorrect disclosures, exchange rate or fee information, required notices",
        "Transfer Customer Support": "poor customer service from the transfer provider, unresolved contacts",
    },
    "Prepaid card": {
        "Prepaid Fraud & Security": "unauthorized transactions, fraud, scam or stolen funds on a prepaid card",
        "Prepaid Account Servicing": "opening, closing, registering or managing a prepaid card account, access to funds",
        "Prepaid Fee Review": "fees charged on a prepaid card",
        "Prepaid Funding Operations": "problems adding or loading money onto a prepaid card",
        "Prepaid Compliance & Disclosures": "prepaid card advertising, marketing or disclosure problems",
        "Prepaid Card Disputes": "disputes about prepaid card features such as savings, overdraft or rewards",
    },
}

GUIDANCE = {
    "Debit Card & ATM Disputes": "Secure the account or transaction, preserve evidence, and review the disputed debit or ATM transaction with human review.",
    "Deposit Operations": "Reconcile transaction history and available funds, identify any posting or availability issue, and resolve or escalate the discrepancy.",
    "Deposit Account Servicing": "Review account status and prior servicing actions, identify the requested account action, and resolve or escalate any control exception.",
    "Overdraft & Fee Review": "Verify account terms and fee history, explain the charge, and determine whether adjustment or escalation is warranted.",
    "Payments & Transfers": "Trace the payment or transfer, verify status and amount, and resolve delivery, availability, or routing exceptions.",
    "Transfer Fraud & Scams": "Secure the account or transaction, preserve evidence, and route for fraud investigation with human review.",
    "Transfer Operations": "Validate the transfer, authorization, and delivery details, then correct, trace, or escalate as appropriate.",
    "Transfer Compliance & Disclosures": "Review the relevant disclosure and customer communication; route for compliance or specialist review if required.",
    "Transfer Customer Support": "Review prior contacts and unresolved commitments, address the service failure, and escalate repeated or high-impact issues.",
    "Prepaid Fraud & Security": "Secure the card or transaction, preserve evidence, and route for fraud investigation with human review.",
    "Prepaid Account Servicing": "Review account status and prior servicing actions, identify the requested account action, and resolve or escalate.",
    "Prepaid Fee Review": "Verify card terms and fee history, explain the charge, and determine whether adjustment or escalation is warranted.",
    "Prepaid Funding Operations": "Trace the load or funding transaction, verify status and amount, and resolve or escalate the exception.",
    "Prepaid Compliance & Disclosures": "Review the relevant disclosure and customer communication; route for compliance or specialist review if required.",
    "Prepaid Card Disputes": "Review the program terms and account activity for the disputed feature, then correct or explain the discrepancy.",
}


def questions(v1_questions: dict) -> dict:
    """Full question set for one call. `v1_questions` is typed-v1-372's questions.json."""
    q = {
        "product": {"type": "choice", "instructions": "Which product is this customer complaint about?",
                    "criteria": PRODUCTS},
        "team_card": dict(v1_questions["routing_destination"]),
    }
    for product, key in TEAM_KEYS.items():
        if product != "Credit card":
            q[key] = {"type": "choice",
                      "instructions": f"Which {product.lower()} team should handle this customer complaint?",
                      "criteria": TEAMS[product]}
    q["urgency_level"] = dict(v1_questions["urgency_level"])
    q["escalation_required"] = dict(v1_questions["escalation_required"])
    return q


def questions_for_product(all_q: dict, product: str) -> dict:
    """The four questions a training row for `product` carries."""
    return {k: all_q[k] for k in ("product", TEAM_KEYS[product], "urgency_level", "escalation_required")}


def all_teams(v1_questions: dict) -> dict:
    return {"Credit card": dict(v1_questions["routing_destination"]["criteria"]), **TEAMS}
