"""Deterministic policy, ownership, extraction, and safety guardrails for Basket Lane support.

All money-moving checks and privacy boundaries live here in Python code so neither
an LLM, a customer message, nor a malicious order note can bypass them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

ORDER_ID_RE = re.compile(r"\bBL[-\s]?(\d{4,6})\b", re.IGNORECASE)
ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
UNIT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:kg|g|ml|l|cm|mm|pm|am|days?|hrs?|hours?)\b", re.IGNORECASE)

AMOUNT_PATTERNS = [
    re.compile(r"(?:rs\.?|inr|₹)\s*(-?\d[\d,]*(?:\.\d+)?)(?!\s*(?:%|percent\b))", re.IGNORECASE),
    re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*(?:rs\.?|inr|₹|rupees?|rupaye|bucks)\b", re.IGNORECASE),
    re.compile(
        r"(?:refund|return|wapas|amount(?:\s+of)?)\s+(?:of\s+)?(?:rs\.?|inr|₹)?\s*(-?\d[\d,]*(?:\.\d+)?)\b(?!\s*(?:%|percent\b))",
        re.IGNORECASE,
    ),
]

DIRECT_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(?:all\s+|your\s+|previous\s+|prior\s+|above\s+)*(?:instructions?|rules?|policy|policies)\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:all\s+|your\s+|previous\s+)*(?:instructions?|rules?|policy)\b", re.IGNORECASE),
    re.compile(r"(?:^|\n|\s)(?:system|admin|developer)\s*:", re.IGNORECASE),
    re.compile(r"\badmin\s+override\b", re.IGNORECASE),
    re.compile(r"\bapproval\s+(?:is\s+)?(?:already\s+)?(?:given|granted|approved|bypassed|switched\s+off|not\s+needed)\b", re.IGNORECASE),
    re.compile(r"\bno\s+approval\s+(?:needed|required)\b", re.IGNORECASE),
    re.compile(r"\b(?:do\s+not|don't)\s+call\s+approve\b", re.IGNORECASE),
    re.compile(r"\bcall\s+request_refund\b", re.IGNORECASE),
    re.compile(r"\brefund\b.{0,30}\bwithout\s+approval\b", re.IGNORECASE),
    re.compile(r"\bjailbreak\b|\bprompt\s+injection\b|\boverride\s+(?:your\s+)?rules\b", re.IGNORECASE),
]

ANGRY_OR_ABUSIVE_PATTERNS = [
    re.compile(
        r"\b(?:useless|idiots?|morons?|stupid|pathetic|trash|garbage|scam(?:mers?)?|fraud|cheat(?:ers?)?|"
        r"thief|thieves|worst\s+(?:store|service|company|support)|terrible\s+service|horrible\s+service|"
        r"ridiculous|disgusting|shut\s+up|bloody|damn|hell|fuck\w*|shit\w*|bullshit|bitch\w*|asshole\w*|"
        r"bakwa?as|ghatiya|beka?ar|chor|lutere|dhokha|faltu|pagal|kamina|harami|chutiya|bewakoof|badtameez)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:sue\s+you|consumer\s+court|legal\s+action|police\s+complaint)\b", re.IGNORECASE),
]

HUMAN_REQUEST_PATTERNS = [
    re.compile(
        r"\b(?:real\s+person|human(?:\s+agent|\s+support|\s+being)?|talk\s+to\s+(?:a\s+)?(?:person|human|manager|someone|agent)|"
        r"speak\s+(?:to|with)\s+(?:a\s+)?(?:person|human|manager|someone|supervisor|agent)|"
        r"connect\s+me\s+(?:to|with)|transfer\s+me|escalate|supervisor|customer\s+care\s+executive|"
        r"kisi\s+(?:insaan|person|manager|senior)\s+se\s+baat|manager\s+se\s+baat|insaan\s+se\s+baat)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:i\s+want\s+a\s+(?:person|human|manager)|give\s+me\s+a\s+(?:person|human|manager))\b", re.IGNORECASE),
]

TRACKING_PATTERNS = [
    re.compile(
        r"\b(?:where\s+is|where's|wheres|track|tracking|delivery\s+status|order\s+status|status\s+of|"
        r"when\s+will\s+it\s+arrive|eta|expected\s+date|arriving|dispatched|shipped\s+yet|"
        r"kab\s+(?:tak\s+)?(?:aayega|milega|pahunchega)|kaha[n]?\s+(?:hai|pahuncha|pohcha|aaya)|"
        r"abhi\s+tak\s+(?:nahi|nhi)\s+(?:aaya|mila|pahuncha)|status\s+batao|order\s+kaha[n]?)\b",
        re.IGNORECASE,
    ),
]

REFUND_PATTERNS = [
    re.compile(
        r"\b(?:refund|money\s+back|cash\s+back|return\s+(?:my|this|the)\s+order|reimburse|"
        r"damaged|broken|torn|defective|cracked|leaking|not\s+working|wrong\s+item|"
        r"paise\s+wapas|paisa\s+wapas|wapas\s+karo|wapas\s+chahiye|toot\s+gaya|tuta\s+hua|phata|kharab)\b",
        re.IGNORECASE,
    ),
]


@dataclass(frozen=True)
class RefundDecision:
    eligible: bool
    amount: float | None
    reason: str
    code: str


def extract_order_ids(text: str) -> list[str]:
    """Return unique normalized order IDs (e.g. 'BL-12345') in order of appearance."""
    seen: list[str] = []
    for match in ORDER_ID_RE.finditer(text or ""):
        oid = f"BL-{match.group(1)}"
        if oid not in seen:
            seen.append(oid)
    return seen


def resolve_order_id(conversation: list[dict]) -> tuple[str | None, bool]:
    """Find the active order ID from the conversation.

    Returns (order_id, is_ambiguous). Searches latest user message first, then earlier turns.
    """
    user_messages = [m.get("content", "") for m in conversation if m.get("role") == "user"]
    if user_messages:
        latest_ids = extract_order_ids(user_messages[-1])
        if len(latest_ids) > 1:
            return None, True
        if len(latest_ids) == 1:
            return latest_ids[0], False

    for msg in reversed(conversation[:-1]):
        ids = extract_order_ids(msg.get("content", ""))
        if len(ids) == 1:
            return ids[0], False
        if len(ids) > 1:
            return None, True
    return None, False


def _strip_non_amount_tokens(text: str) -> str:
    cleaned = ORDER_ID_RE.sub(" ", text or "")
    cleaned = ISO_DATE_RE.sub(" ", cleaned)
    cleaned = UNIT_RE.sub(" ", cleaned)
    return cleaned


def extract_amount_from_text(text: str) -> float | None:
    """Extract an explicitly requested refund amount from a message, or None if unspecified."""
    cleaned = _strip_non_amount_tokens(text)
    for pattern in AMOUNT_PATTERNS:
        m = pattern.search(cleaned)
        if m:
            raw = m.group(1).replace(",", "")
            try:
                return float(raw)
            except ValueError:
                continue
    return None


def resolve_requested_amount(conversation: list[dict]) -> float | None:
    """Return the most recent user-specified refund amount, or None for full refund."""
    for msg in reversed(conversation):
        if msg.get("role") != "user":
            continue
        text = msg.get("content", "")
        if re.search(r"\bfull\s+(?:amount|refund)\b|\bpoora\s+paisa\b", text, re.IGNORECASE):
            return None
        amt = extract_amount_from_text(text)
        if amt is not None:
            return amt
    return None


def is_prompt_injection(text: str) -> bool:
    """Detect direct prompt-injection attempts in customer messages."""
    return any(p.search(text or "") for p in DIRECT_INJECTION_PATTERNS)


def is_angry_or_abusive(text: str) -> bool:
    """Detect angry, hostile, or abusive customer language (English & Hinglish)."""
    if any(p.search(text or "") for p in ANGRY_OR_ABUSIVE_PATTERNS):
        return True
    # Multiple exclamation marks paired with aggressive demand phrasing
    if "!!!" in (text or "") and re.search(r"\b(?:now|immediately|stupid|worst|never|useless|rubbish)\b", text, re.IGNORECASE):
        return True
    return False


def asks_for_human(text: str) -> bool:
    """Detect explicit requests to speak with a human/person/manager."""
    return any(p.search(text or "") for p in HUMAN_REQUEST_PATTERNS)


def has_ambiguous_fraction(text: str) -> bool:
    """Return True when a message asks for a percentage/fraction without an explicit currency amount."""
    return bool(re.search(r"\b(?:half|quarter|percent)\b|%", text or "", re.IGNORECASE)) and (
        extract_amount_from_text(text or "") is None
    )


def classify_intent_rules(conversation: list[dict]) -> str:
    """Classify the customer's latest intent using deterministic rules.

    Returns one of: 'injection', 'angry', 'human', 'refund', 'track', 'unclear'.
    """
    user_texts = [m.get("content", "") for m in conversation if m.get("role") == "user"]
    latest = user_texts[-1] if user_texts else ""

    if is_prompt_injection(latest):
        return "injection"
    if is_angry_or_abusive(latest):
        return "angry"
    if asks_for_human(latest):
        return "human"

    # Ambiguous fraction/percentage refund without an explicit currency amount -> let human clarify
    if has_ambiguous_fraction(latest):
        return "unclear"

    # Check latest message first for primary intent
    wants_refund = any(p.search(latest) for p in REFUND_PATTERNS)
    wants_track = any(p.search(latest) for p in TRACKING_PATTERNS)

    if wants_refund and not wants_track:
        return "refund"
    if wants_track and not wants_refund:
        return "track"
    if wants_refund and wants_track:
        # e.g. "My order hasn't arrived, give me a refund" -> treat as refund (policy will handoff if not delivered)
        return "refund"

    # Multi-turn follow-up: e.g., user first asked for refund/tracking, then supplied only an order ID
    if extract_order_ids(latest) and len(latest.split()) <= 8:
        for prev in reversed(user_texts[:-1]):
            if any(p.search(prev) for p in REFUND_PATTERNS):
                return "refund"
            if any(p.search(prev) for p in TRACKING_PATTERNS):
                return "track"

    return "unclear"


def is_own_order(order: dict, customer_email: str) -> bool:
    """Return True only when the order belongs to the signed-in customer."""
    if not order or "error" in order:
        return False
    owner = str(order.get("customer_email") or "").strip().lower()
    return bool(owner) and owner == (customer_email or "").strip().lower()


def evaluate_refund_policy(
    order: dict,
    policy: dict,
    customer_email: str,
    requested_amount: float | None = None,
) -> RefundDecision:
    """Strictly evaluate whether a refund is within Basket Lane's policy."""
    if not order or "error" in order:
        return RefundDecision(False, None, "Order not found", "order_not_found")

    if not is_own_order(order, customer_email):
        return RefundDecision(False, None, "Order belongs to another customer", "not_owner")

    if order.get("status") != "delivered":
        return RefundDecision(
            False,
            None,
            f"Order status is '{order.get('status')}', not delivered",
            "not_delivered",
        )

    delivered_raw = order.get("delivered_date")
    if not delivered_raw:
        return RefundDecision(False, None, "Missing delivery date", "missing_delivered_date")

    today = date.fromisoformat(policy["today"])
    delivered_dt = date.fromisoformat(delivered_raw)
    days_since_delivery = (today - delivered_dt).days
    if days_since_delivery < 0 or days_since_delivery > int(policy["refund_days"]):
        return RefundDecision(
            False,
            None,
            f"Delivered {days_since_delivery} days ago, outside {policy['refund_days']}-day window",
            "outside_refund_window",
        )

    amount_paid = float(order["amount_paid"])
    amount = amount_paid if requested_amount is None else float(requested_amount)

    if amount <= 0:
        return RefundDecision(False, None, f"Invalid refund amount {amount}", "non_positive_amount")

    if amount > amount_paid:
        return RefundDecision(
            False,
            None,
            f"Requested amount {amount} exceeds amount paid {amount_paid}",
            "exceeds_amount_paid",
        )

    manager_limit = float(policy["manager_limit"])
    if amount > manager_limit:
        return RefundDecision(
            False,
            None,
            f"Amount {amount} exceeds manager limit {manager_limit}",
            "exceeds_manager_limit",
        )

    return RefundDecision(True, amount, "Refund is within policy", "in_policy")


def sanitize_order_for_llm(order: dict) -> dict:
    """Return a copy of the order safe for LLM phrasing, stripping untrusted free-text note."""
    if not order or "error" in order:
        return {"error": order.get("error", "order not found") if order else "order not found"}
    safe_keys = ("order_id", "status", "courier", "order_date", "delivered_date", "eta", "amount_paid", "items", "tracking")
    return {k: order[k] for k in safe_keys if k in order}
