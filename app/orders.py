"""A tiny order store standing in for the client's real system (Shopify, a database...).

The lookup always checks the requester's email, so the AI can never read out
someone else's order just because a message mentions its number.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

# Quillbrook order numbers look like QB-1042. Change this for a real client.
_ORDER_ID = re.compile(r"\bQB-?(\d{4,})\b", re.IGNORECASE)


@dataclass
class OrderLookup:
    status: str  # "ok" | "not_found" | "email_mismatch"
    order: dict | None = None


def normalize_order_id(raw: str) -> str | None:
    match = _ORDER_ID.search(raw.strip().lstrip("#"))
    return f"QB-{match.group(1)}" if match else None


def find_order_ids(text: str) -> list[str]:
    seen: list[str] = []
    for match in _ORDER_ID.finditer(text):
        order_id = f"QB-{match.group(1)}"
        if order_id not in seen:
            seen.append(order_id)
    return seen


class OrderStore:
    def __init__(self, orders: list[dict]):
        self._by_id = {o["order_id"].upper(): o for o in orders}

    @classmethod
    def from_json(cls, path: str | Path) -> "OrderStore":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def lookup(self, order_id: str, requester_email: str) -> OrderLookup:
        key = normalize_order_id(order_id or "")
        order = self._by_id.get(key) if key else None
        if order is None:
            return OrderLookup("not_found")
        if order["email"].strip().lower() != (requester_email or "").strip().lower():
            return OrderLookup("email_mismatch")
        return OrderLookup("ok", {k: v for k, v in order.items() if k != "email"})
