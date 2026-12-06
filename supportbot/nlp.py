"""Small, dependency-free NLP helpers used by the support chatbot.

The pipeline is intentionally simple so that the project is easy to explain
in a report:

    normalise -> tokenise -> remove stop words -> light lemmatisation

No external NLP library is required.
"""

from __future__ import annotations

import re

# Contractions are expanded before punctuation is removed.
_CONTRACTIONS = {
    "aren't": "are not",
    "can't": "cannot",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hasn't": "has not",
    "haven't": "have not",
    "how's": "how is",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it's": "it is",
    "shouldn't": "should not",
    "that's": "that is",
    "there's": "there is",
    "wasn't": "was not",
    "we're": "we are",
    "weren't": "were not",
    "what's": "what is",
    "when's": "when is",
    "where's": "where is",
    "who's": "who is",
    "won't": "will not",
    "wouldn't": "would not",
    "you're": "you are",
    "you've": "you have",
}

# Common words that add little to intent matching. Question words such as
# "where", "when" and "how" are deliberately kept because they are useful
# signals for customer-support intents.
STOP_WORDS = frozenset(
    """
    a an the is are was were be been being am do does did doing have has had
    having i me my mine we our us you your yours he him his she her it its
    they them their this that these those to of in on at for with and or but
    if then than so as by from please kindly just really very can could would
    should will shall may might
    """.split()
)

# A tiny domain lexicon handles the important noun/verb variants that a
# general suffix stripper would otherwise get wrong.
_LEMMA_MAP = {
    "accounts": "account",
    "canceled": "cancel",
    "canceling": "cancel",
    "cancellation": "cancel",
    "cancelled": "cancel",
    "cancelling": "cancel",
    "deliveries": "deliver",
    "delivered": "deliver",
    "delivery": "deliver",
    "hours": "hour",
    "ordered": "order",
    "ordering": "order",
    "orders": "order",
    "paid": "pay",
    "paying": "pay",
    "payment": "pay",
    "payments": "pay",
    "passwords": "password",
    "products": "product",
    "purchased": "purchase",
    "purchasing": "purchase",
    "refunded": "refund",
    "refunding": "refund",
    "refunds": "refund",
    "returned": "return",
    "returning": "return",
    "returns": "return",
    "shipped": "ship",
    "shipping": "ship",
    "ships": "ship",
    "warranties": "warranty",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def normalise(text: str) -> str:
    """Lower-case text, expand contractions and remove punctuation noise."""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    for contraction, expansion in sorted(
        _CONTRACTIONS.items(), key=lambda item: len(item[0]), reverse=True
    ):
        text = re.sub(rf"\b{re.escape(contraction)}\b", expansion, text)
    # Keep letters, digits, spaces and internal hyphens (e.g. order IDs).
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """Split normalised text into word/number tokens."""
    return _TOKEN_RE.findall(normalise(text))


def stem(word: str) -> str:
    """Apply a deliberately small suffix-stripping stemmer.

    This is not a full Porter stemmer. It is a transparent teaching-sized
    approximation, supported by the domain lexicon above.
    """
    if word in _LEMMA_MAP:
        return _LEMMA_MAP[word]
    if len(word) <= 3:
        return word

    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        word = word[:-3]
        return _undouble(word)
    if word.endswith("ed") and len(word) > 4:
        word = word[:-2]
        return _undouble(word)
    if (
        word.endswith("es")
        and len(word) > 4
        and (word[-3] in "sxz" or word[-3:-1] in {"ch", "sh"})
    ):
        return word[:-2]
    if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _undouble(word: str) -> str:
    """Turn ``shipp`` into ``ship`` but leave endings such as ``less`` alone."""
    if len(word) > 2 and word[-1] == word[-2] and word[-1] not in "lsz":
        return word[:-1]
    return word


def preprocess(text: str) -> list[str]:
    """Return the normalised, stop-word-filtered, stemmed tokens of *text*."""
    return [
        stem(token)
        for token in tokenize(text)
        if token not in STOP_WORDS
    ]


def contains_any(text: str, phrases: tuple[str, ...] | list[str]) -> bool:
    """Case-insensitive phrase check used for small dialogue-management cues."""
    normalised = normalise(text)
    return any(normalise(phrase) in normalised for phrase in phrases)
