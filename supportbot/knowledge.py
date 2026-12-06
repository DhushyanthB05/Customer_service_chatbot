"""Loading and validating the chatbot's JSON knowledge base."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Intent:
    """A labelled customer-support intent and its example phrasings."""

    tag: str
    patterns: tuple[str, ...]
    responses: tuple[str, ...]


@dataclass(frozen=True)
class SupportContact:
    email: str
    phone: str
    hours: str


@dataclass(frozen=True)
class KnowledgeBase:
    """Everything the chatbot needs to know about the fictional company."""

    bot_name: str
    company: str
    support: SupportContact
    fallback_response: str
    intents: tuple[Intent, ...]

    @classmethod
    def load(cls, data_dir: str | Path) -> "KnowledgeBase":
        path = Path(data_dir) / "intents.json"
        with path.open(encoding="utf-8") as handle:
            raw = json.load(handle)

        support = raw.get("support", {})
        intents: list[Intent] = []
        seen_tags: set[str] = set()

        for item in raw["intents"]:
            tag = item["tag"].strip()
            if tag in seen_tags:
                raise ValueError(f"Duplicate intent tag in {path}: {tag}")
            seen_tags.add(tag)

            patterns = tuple(p.strip() for p in item["patterns"] if p.strip())
            responses = tuple(r.strip() for r in item["responses"] if r.strip())
            if not patterns or not responses:
                raise ValueError(f"Intent {tag!r} needs at least one pattern and response.")
            intents.append(Intent(tag=tag, patterns=patterns, responses=responses))

        return cls(
            bot_name=raw.get("bot_name", "Support Bot"),
            company=raw.get("company", "Our store"),
            support=SupportContact(
                email=support.get("email", "support@example.com"),
                phone=support.get("phone", "+1-800-000-0000"),
                hours=support.get("hours", "Monday-Friday, 9:00 AM-6:00 PM"),
            ),
            fallback_response=raw.get(
                "fallback_response",
                "I'm not sure I understood that. Could you rephrase?",
            ),
            intents=tuple(intents),
        )

    def intent_by_tag(self, tag: str) -> Intent | None:
        return next((intent for intent in self.intents if intent.tag == tag), None)
