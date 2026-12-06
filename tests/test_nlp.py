from __future__ import annotations

import unittest

from supportbot.nlp import normalise, preprocess, stem, tokenize


class TextProcessingTests(unittest.TestCase):
    def test_contractions_and_punctuation_are_normalised(self) -> None:
        self.assertEqual(
            normalise("What's my order status?!"),
            "what is my order status",
        )
        self.assertEqual(normalise("Can't log in"), "cannot log in")

    def test_tokenizer_keeps_internal_hyphens(self) -> None:
        self.assertEqual(
            tokenize("Check ORD-1002, please."),
            ["check", "ord-1002", "please"],
        )

    def test_stop_words_and_domain_lemma_are_applied(self) -> None:
        self.assertEqual(
            preprocess("Where are my orders?"),
            ["where", "order"],
        )
        self.assertEqual(
            preprocess("How long does shipping take?"),
            ["how", "long", "ship", "take"],
        )

    def test_domain_lexicon_beats_generic_suffix_rules(self) -> None:
        self.assertEqual(stem("deliveries"), "deliver")
        self.assertEqual(stem("payments"), "pay")
        self.assertEqual(stem("cancelled"), "cancel")
        self.assertEqual(stem("hours"), "hour")

    def test_protected_endings_are_not_over_stemmed(self) -> None:
        self.assertEqual(stem("status"), "status")
        self.assertEqual(stem("address"), "address")
        self.assertEqual(stem("business"), "business")


if __name__ == "__main__":
    unittest.main()
