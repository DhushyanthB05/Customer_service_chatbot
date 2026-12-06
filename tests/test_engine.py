from __future__ import annotations

import unittest
from pathlib import Path

from supportbot.engine import SupportBot

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class SupportBotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bot = SupportBot.from_data(DATA_DIR)

    def test_greeting(self) -> None:
        reply = self.bot.respond("Hi")
        self.assertEqual(reply.intent, "greeting")
        self.assertIn("Nimbus", reply.text)

    def test_order_status_slot_filling(self) -> None:
        first = self.bot.respond("Where is my order?")
        self.assertEqual(first.intent, "order_status")
        self.assertIn("order ID", first.text)

        second = self.bot.respond("ORD-1002")
        self.assertEqual(second.intent, "order_status")
        self.assertIn("In transit", second.text)
        self.assertIn("Trailblazer Running Shoes", second.text)

    def test_bare_order_id_is_accepted_in_slot(self) -> None:
        self.bot.respond("track my order")
        reply = self.bot.respond("1001")
        self.assertIn("Delivered", reply.text)

    def test_unknown_order_id_asks_again_then_hands_off(self) -> None:
        first = self.bot.respond("ORD-9999")
        self.assertIn("couldn't find", first.text)

        second = self.bot.respond("ORD-9998")
        self.assertTrue(second.handoff)
        self.assertEqual(second.intent, "contact_human")

    def test_topic_change_while_waiting_for_order_id(self) -> None:
        self.bot.respond("where is my order")
        reply = self.bot.respond("I want a refund instead")
        self.assertEqual(reply.intent, "refunds")

    def test_human_handoff(self) -> None:
        reply = self.bot.respond("I need a human agent")
        self.assertTrue(reply.handoff)
        self.assertIn("support@nimbuscart.example", reply.text)

    def test_repeated_fallbacks_trigger_handoff(self) -> None:
        first = self.bot.respond("purple elephant")
        self.assertEqual(first.intent, "fallback")
        self.assertFalse(first.handoff)

        second = self.bot.respond("quantum banana")
        self.assertTrue(second.handoff)

    def test_thanks(self) -> None:
        reply = self.bot.respond("Thanks, that helped")
        self.assertEqual(reply.intent, "thanks")

    def test_reset_clears_pending_state(self) -> None:
        self.bot.respond("track my order")
        self.bot.reset()
        reply = self.bot.respond("hello")
        self.assertEqual(reply.intent, "greeting")


if __name__ == "__main__":
    unittest.main()
