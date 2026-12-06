"""Mock order lookup used to demonstrate slot filling in the dialogue."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_EXPLICIT_ORDER_ID = re.compile(
    r"(?:(?:\bORD[-\s]?)|#)(\d{3,6})\b", re.IGNORECASE
)
_BARE_ORDER_ID = re.compile(r"\b(\d{4})\b")


@dataclass(frozen=True)
class Order:
    order_id: str
    item: str
    status: str
    detail: str
    eta: str
    carrier: str
    tracking_id: str


class OrderRepository:
    """Loads sample orders and performs case-insensitive lookups."""

    def __init__(self, orders: list[Order]):
        self._orders = {
            order.order_id.upper(): order for order in orders
        }

    @classmethod
    def load(cls, data_dir: str | Path) -> "OrderRepository":
        path = Path(data_dir) / "orders.json"
        with path.open(encoding="utf-8") as handle:
            raw = json.load(handle)
        orders = [
            Order(
                order_id=item["order_id"].upper(),
                item=item["item"],
                status=item["status"],
                detail=item["detail"],
                eta=item["eta"],
                carrier=item["carrier"],
                tracking_id=item["tracking_id"],
            )
            for item in raw["orders"]
        ]
        return cls(orders)

    def get(self, order_id: str) -> Order | None:
        return self._orders.get(order_id.upper())

    def __len__(self) -> int:
        return len(self._orders)


def extract_order_id(text: str, allow_bare: bool = False) -> str | None:
    """Return a normalised order ID from user text, if present.

    ``ORD-1001``, ``ORD 1001`` and ``#1001`` are always recognised. A bare
    four-digit number is accepted only while the bot is explicitly waiting
    for an order ID, to avoid treating random numbers as order references.
    """
    explicit = _EXPLICIT_ORDER_ID.search(text)
    if explicit:
        return f"ORD-{explicit.group(1)}"
    if allow_bare:
        bare = _BARE_ORDER_ID.search(text)
        if bare:
            return f"ORD-{bare.group(1)}"
    return None
