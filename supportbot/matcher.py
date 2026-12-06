"""TF-IDF cosine matching with a keyword-overlap tie-breaker."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .knowledge import Intent
from .nlp import preprocess


@dataclass(frozen=True)
class Match:
    """Result of matching one user message against the intent set."""

    intent: Intent | None
    score: float
    pattern: str | None = None


class IntentMatcher:
    """A small, explainable intent classifier.

    Each example phrase is a document. A user message is compared with every
    document using TF-IDF cosine similarity. The final intent score also
    includes a weighted keyword-overlap term and a small exact-phrase bonus.
    """

    def __init__(self, intents: tuple[Intent, ...] | list[Intent], threshold: float = 0.30):
        self._threshold = threshold
        self._intents = tuple(intents)
        documents: list[tuple[Intent, str, tuple[str, ...]]] = []
        document_frequency: Counter[str] = Counter()

        for intent in self._intents:
            for pattern in intent.patterns:
                tokens = tuple(preprocess(pattern))
                if not tokens:
                    continue
                documents.append((intent, pattern, tokens))
                document_frequency.update(set(tokens))

        if not documents:
            raise ValueError("The intent matcher needs at least one usable pattern.")

        self._idf = {
            term: math.log((1 + len(documents)) / (1 + frequency)) + 1
            for term, frequency in document_frequency.items()
        }
        self._max_idf = math.log(1 + len(documents)) + 1

        self._documents = []
        for intent, pattern, tokens in documents:
            vector = self._vector(tokens)
            norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
            self._documents.append(
                (
                    intent,
                    pattern,
                    tokens,
                    {term: value / norm for term, value in vector.items()},
                    set(tokens),
                )
            )

        terms_by_intent: dict[str, set[str]] = {}
        for intent, _, tokens in documents:
            terms_by_intent.setdefault(intent.tag, set()).update(tokens)
        self._intent_terms = terms_by_intent

    def _vector(self, tokens: tuple[str, ...] | list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        return {
            term: (1 + math.log(count)) * self._idf.get(term, self._max_idf)
            for term, count in counts.items()
        }

    def match(self, text: str) -> Match:
        tokens = preprocess(text)
        if not tokens:
            return Match(intent=None, score=0.0)

        query_terms = set(tokens)
        query_vector = self._vector(tokens)
        query_norm = math.sqrt(sum(value * value for value in query_vector.values())) or 1.0
        query_weight = sum(
            self._idf.get(term, self._max_idf) for term in query_terms
        ) or 1.0

        # Best TF-IDF cosine for each intent, plus an exact-phrase bonus.
        best_per_intent: dict[str, tuple[float, str, Intent]] = {}
        for intent, pattern, doc_tokens, doc_vector, _ in self._documents:
            cosine = (
                sum(
                    query_vector.get(term, 0.0) * weight
                    for term, weight in doc_vector.items()
                )
                / query_norm
            )
            bonus = 0.0
            if tuple(doc_tokens) == tuple(tokens):
                bonus = 0.12
            elif len(doc_tokens) >= 2 and set(doc_tokens).issubset(query_terms):
                bonus = 0.05

            previous = best_per_intent.get(intent.tag)
            if previous is None or cosine + bonus > previous[0]:
                best_per_intent[intent.tag] = (cosine + bonus, pattern, intent)

        best_match: Match | None = None
        for tag, (cosine_with_bonus, pattern, intent) in best_per_intent.items():
            intent_terms = self._intent_terms[tag]
            overlap = (
                sum(
                    self._idf.get(term, self._max_idf)
                    for term in query_terms
                    if term in intent_terms
                )
                / query_weight
            )
            score = 0.72 * cosine_with_bonus + 0.28 * overlap
            score = min(1.0, max(0.0, score))
            if best_match is None or score > best_match.score:
                best_match = Match(intent=intent, score=score, pattern=pattern)

        if best_match is None or best_match.score < self._threshold:
            return Match(intent=None, score=best_match.score if best_match else 0.0)
        return best_match
