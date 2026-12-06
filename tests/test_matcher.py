from __future__ import annotations

import unittest
from pathlib import Path

from supportbot.knowledge import KnowledgeBase
from supportbot.matcher import IntentMatcher

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class IntentMatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        knowledge = KnowledgeBase.load(DATA_DIR)
        cls.matcher = IntentMatcher(knowledge.intents, threshold=0.30)

    def assert_intent(self, text: str, expected: str) -> None:
        match = self.matcher.match(text)
        self.assertIsNotNone(match.intent, msg=f"No intent matched for: {text}")
        assert match.intent is not None
        self.assertEqual(match.intent.tag, expected, msg=f"Text: {text}")

    def test_greeting(self) -> None:
        self.assert_intent("hello there", "greeting")

    def test_order_tracking(self) -> None:
        self.assert_intent("track my order", "order_status")
        self.assert_intent("where is my package", "order_status")

    def test_return_and_refund_are_separate_intents(self) -> None:
        self.assert_intent("what is your return policy", "returns")
        self.assert_intent("when will I get my refund", "refunds")

    def test_shipping(self) -> None:
        self.assert_intent("do you ship internationally", "shipping")
        self.assert_intent("how much is shipping", "shipping")

    def test_payment_problem(self) -> None:
        self.assert_intent("my card was declined", "payment")

    def test_cancel_order(self) -> None:
        self.assert_intent("cancel my order", "cancel_order")

    def test_warranty(self) -> None:
        self.assert_intent("my product is damaged", "warranty")

    def test_account_help(self) -> None:
        self.assert_intent("I forgot my password", "account")

    def test_business_hours(self) -> None:
        self.assert_intent("when are you open", "business_hours")

    def test_human_handoff(self) -> None:
        self.assert_intent("I want to talk to a human", "contact_human")

    def test_nonsense_falls_back(self) -> None:
        match = self.matcher.match("purple elephant quantum banana")
        self.assertIsNone(match.intent)
        self.assertLess(match.score, 0.30)


if __name__ == "__main__":
    unittest.main()
