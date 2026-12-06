from __future__ import annotations

import unittest
from pathlib import Path

from supportbot.orders import OrderRepository, extract_order_id

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class OrderHelperTests(unittest.TestCase):
    def test_explicit_order_id_formats(self) -> None:
        self.assertEqual(extract_order_id("Check ORD-1002"), "ORD-1002")
        self.assertEqual(extract_order_id("order ord 1003 please"), "ORD-1003")
        self.assertEqual(extract_order_id("It is #1001"), "ORD-1001")

    def test_bare_number_is_only_accepted_when_allowed(self) -> None:
        self.assertIsNone(extract_order_id("I paid 1001 rupees"))
        self.assertEqual(
            extract_order_id("I paid 1001 rupees", allow_bare=True),
            "ORD-1001",
        )

    def test_repository_lookup_is_case_insensitive(self) -> None:
        repository = OrderRepository.load(DATA_DIR)
        order = repository.get("ord-1002")
        self.assertIsNotNone(order)
        assert order is not None
        self.assertEqual(order.status, "In transit")
        self.assertIsNone(repository.get("ORD-9999"))


if __name__ == "__main__":
    unittest.main()
