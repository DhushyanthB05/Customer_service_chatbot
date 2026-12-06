"""Dialogue engine: intent routing, order slot filling and fallbacks."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .knowledge import Intent, KnowledgeBase
from .matcher import IntentMatcher, Match
from .nlp import contains_any
from .orders import OrderRepository, extract_order_id


@dataclass(frozen=True)
class BotReply:
    """A single chatbot answer plus lightweight metadata for the UI/tests."""

    text: str
    intent: str
    confidence: float = 0.0
    handoff: bool = False


class SupportBot:
    """A stateful, multi-turn customer-support chatbot.

    The state is intentionally small: a pending order-status slot and counters
    for repeated clarification and fallback attempts.
    """

    MAX_FALLBACKS = 2
    MAX_PENDING_ATTEMPTS = 2

    def __init__(
        self,
        knowledge: KnowledgeBase,
        matcher: IntentMatcher,
        orders: OrderRepository,
    ):
        self._knowledge = knowledge
        self._matcher = matcher
        self._orders = orders
        self._pending_intent: str | None = None
        self._pending_attempts = 0
        self._fallback_count = 0
        self._response_index: defaultdict[str, int] = defaultdict(int)

    @classmethod
    def from_data(cls, data_dir: str | Path, threshold: float = 0.30) -> "SupportBot":
        knowledge = KnowledgeBase.load(data_dir)
        return cls(
            knowledge=knowledge,
            matcher=IntentMatcher(knowledge.intents, threshold=threshold),
            orders=OrderRepository.load(data_dir),
        )

    def reset(self) -> None:
        """Clear conversation state (useful when a web session ends)."""
        self._pending_intent = None
        self._pending_attempts = 0
        self._fallback_count = 0
        self._response_index.clear()

    def respond(self, message: str) -> BotReply:
        text = message.strip()
        if not text:
            return BotReply(
                "Please type a question, or ask for a human agent.",
                intent="empty",
            )

        match = self._matcher.match(text)
        order_id = extract_order_id(
            text, allow_bare=self._pending_intent == "order_status"
        )

        # If the bot is waiting for an order ID, consume the next message as a
        # slot value unless the user clearly changes topic or gives up.
        if self._pending_intent == "order_status":
            if order_id:
                return self._order_reply(order_id)
            if self._is_abandonment(text) or (
                match.intent is not None
                and match.intent.tag != "order_status"
                and match.score >= 0.40
            ):
                self._clear_pending()
            else:
                self._pending_attempts += 1
                if self._pending_attempts >= self.MAX_PENDING_ATTEMPTS:
                    self._clear_pending()
                    return self._handoff_reply(
                        "I still need an order ID to check that."
                    )
                return BotReply(
                    "I need the order ID to check it. It looks like ORD-1001 "
                    "and is in your confirmation email.",
                    intent="order_status",
                )

        # An order ID on its own (or alongside "where is my order") is enough
        # to trigger a lookup even if the classifier is unsure.
        if order_id and (
            match.intent is None or match.intent.tag == "order_status"
        ):
            return self._order_reply(order_id, confidence=max(match.score, 0.5))

        if match.intent is None:
            return self._fallback_reply(match)

        tag = match.intent.tag
        if tag == "order_status":
            self._pending_intent = "order_status"
            self._pending_attempts = 0
            self._fallback_count = 0
            return BotReply(
                self._response_for(match.intent),
                intent=tag,
                confidence=match.score,
            )

        self._fallback_count = 0
        if tag == "contact_human":
            return BotReply(
                self._response_for(match.intent),
                intent=tag,
                confidence=match.score,
                handoff=True,
            )

        return BotReply(
            self._response_for(match.intent),
            intent=tag,
            confidence=match.score,
        )

    def _order_reply(self, order_id: str, confidence: float = 1.0) -> BotReply:
        order = self._orders.get(order_id)
        if order is None:
            self._pending_intent = "order_status"
            self._pending_attempts += 1
            if self._pending_attempts >= self.MAX_PENDING_ATTEMPTS:
                self._clear_pending()
                return self._handoff_reply(
                    f"I couldn't find order {order_id}."
                )
            return BotReply(
                f"I couldn't find order {order_id}. Please check the ID and "
                "send it again (for example ORD-1001).",
                intent="order_status",
                confidence=0.5,
            )

        self._clear_pending()
        self._fallback_count = 0
        text = (
            f"Order {order.order_id} - {order.item}\n"
            f"Status: {order.status}\n"
            f"Details: {order.detail}\n"
            f"Estimated delivery: {order.eta}\n"
            f"Carrier: {order.carrier} | Tracking: {order.tracking_id}"
        )
        return BotReply(text, intent="order_status", confidence=confidence)

    def _fallback_reply(self, match: Match) -> BotReply:
        self._fallback_count += 1
        if self._fallback_count >= self.MAX_FALLBACKS:
            self._fallback_count = 0
            return self._handoff_reply(
                "I'm still not sure I understood that."
            )
        return BotReply(
            self._knowledge.fallback_response,
            intent="fallback",
            confidence=match.score,
        )

    def _handoff_reply(self, reason: str) -> BotReply:
        contact = self._knowledge.support
        return BotReply(
            f"{reason} You can reach {self._knowledge.company} support at "
            f"{contact.email} or {contact.phone}. Hours: {contact.hours}.",
            intent="contact_human",
            confidence=1.0,
            handoff=True,
        )

    def _response_for(self, intent: Intent) -> str:
        index = self._response_index[intent.tag] % len(intent.responses)
        self._response_index[intent.tag] += 1
        template = intent.responses[index]
        return template.format(
            bot_name=self._knowledge.bot_name,
            company=self._knowledge.company,
            email=self._knowledge.support.email,
            phone=self._knowledge.support.phone,
            hours=self._knowledge.support.hours,
        )

    def _clear_pending(self) -> None:
        self._pending_intent = None
        self._pending_attempts = 0

    @staticmethod
    def _is_abandonment(text: str) -> bool:
        return contains_any(
            text,
            (
                "never mind",
                "forget it",
                "cancel that",
                "stop",
                "human",
                "agent",
                "support person",
            ),
        )
