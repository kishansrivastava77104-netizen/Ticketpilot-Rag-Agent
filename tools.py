"""Tool functions the LLM can call, plus their JSON schemas."""
import json

import config
import rag

CATEGORIES = ["refund", "shipping", "cancellation", "damaged_product", "payment", "other"]


def _order(order_id: str):
    orders = json.loads((config.DATA_DIR / "orders.json").read_text(encoding="utf-8"))
    return orders.get(order_id.strip().upper())


def lookup_order(order_id: str) -> dict:
    order = _order(order_id)
    return {"order_id": order_id, **order} if order else {"error": "Order not found"}


def classify_ticket_category(category: str) -> dict:
    """The LLM picks the category; this validates and records it."""
    return {"category": category if category in CATEGORIES else "other"}


def check_refund_eligibility(order_id: str) -> dict:
    """Basic rule check only. It never issues a refund."""
    order = _order(order_id)
    if not order:
        return {"error": "Order not found"}
    if order["status"] != "Delivered":
        eligible, reason = False, "Order is not delivered yet"
    elif order.get("final_sale"):
        eligible, reason = False, "Final Sale item"
    elif order["days_since_delivery"] > 30:
        eligible, reason = False, "Outside the 30 day window"
    else:
        eligible, reason = True, "Within 30 days; item condition still needs inspection"
    return {"eligible": eligible, "reason": reason, "refund_processed": False}


def escalate_to_human(ticket_id: str, reason: str) -> dict:
    """Demo escalation: saves the case to a local file."""
    with open(config.BASE_DIR / "escalations.log", "a", encoding="utf-8") as f:
        f.write(json.dumps({"ticket_id": ticket_id, "reason": reason}) + "\n")
    return {"escalated": True, "ticket_id": ticket_id}


FUNCTIONS = {
    "lookup_order": lookup_order,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "search_policy_docs": rag.search_policy_docs,
    "escalate_to_human": escalate_to_human,
}


def _schema(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


_S = {"type": "string"}
SCHEMAS = [
    _schema("lookup_order", "Get order status and details.", {"order_id": _S}, ["order_id"]),
    _schema("classify_ticket_category", "Record the ticket category.",
            {"category": {"type": "string", "enum": CATEGORIES}}, ["category"]),
    _schema("check_refund_eligibility", "Check (not process) refund eligibility.",
            {"order_id": _S}, ["order_id"]),
    _schema("search_policy_docs", "Semantic search over company policy documents.",
            {"query": _S, "top_k": {"type": "integer"}}, ["query"]),
    _schema("escalate_to_human", "Send a complex or uncertain case to a human.",
            {"ticket_id": _S, "reason": _S}, ["ticket_id", "reason"]),
]
