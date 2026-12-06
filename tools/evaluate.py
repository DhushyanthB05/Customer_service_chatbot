#!/usr/bin/env python3
"""Evaluate the intent matcher on the held-out example set."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from supportbot.knowledge import KnowledgeBase  # noqa: E402
from supportbot.matcher import IntentMatcher  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the chatbot intent matcher.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Folder with intents.json and evaluation_set.json.",
    )
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument(
        "--show-failures",
        action="store_true",
        help="Print every incorrectly classified example.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print the per-intent table as Markdown.",
    )
    return parser


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> None:
    args = build_parser().parse_args()
    knowledge = KnowledgeBase.load(args.data_dir)
    matcher = IntentMatcher(knowledge.intents, threshold=args.threshold)
    with (args.data_dir / "evaluation_set.json").open(encoding="utf-8") as handle:
        examples = json.load(handle)

    confusion: Counter[tuple[str, str]] = Counter()
    per_intent: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0}
    )
    failures: list[tuple[str, str, str, float]] = []
    correct = 0

    for example in examples:
        expected = example["intent"]
        match = matcher.match(example["text"])
        predicted = match.intent.tag if match.intent else "fallback"
        if predicted == expected:
            correct += 1
            per_intent[expected]["tp"] += 1
        else:
            per_intent[expected]["fn"] += 1
            per_intent[predicted]["fp"] += 1
            confusion[(expected, predicted)] += 1
            failures.append((example["text"], expected, predicted, match.score))

    total = len(examples)
    labels = sorted(per_intent)
    f1_scores: list[float] = []
    for label in labels:
        stats = per_intent[label]
        precision = safe_div(stats["tp"], stats["tp"] + stats["fp"])
        recall = safe_div(stats["tp"], stats["tp"] + stats["fn"])
        f1 = safe_div(2 * precision * recall, precision + recall)
        stats["precision"] = precision  # type: ignore[assignment]
        stats["recall"] = recall  # type: ignore[assignment]
        stats["f1"] = f1  # type: ignore[assignment]
        f1_scores.append(f1)

    accuracy = correct / total if total else 0.0
    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

    print("Intent matcher evaluation")
    print("=========================")
    print(f"Examples : {total}")
    print(f"Correct  : {correct}")
    print(f"Accuracy : {accuracy:.2%}")
    print(f"Macro F1 : {macro_f1:.3f}")
    print()

    if args.markdown:
        print("| Intent | Precision | Recall | F1 | Support |")
        print("|---|---:|---:|---:|---:|")
    else:
        print(f"{'Intent':<16} {'Precision':>9} {'Recall':>8} {'F1':>7} {'Support':>8}")
        print("-" * 53)
    for label in labels:
        stats = per_intent[label]
        support = stats["tp"] + stats["fn"]
        if args.markdown:
            print(
                f"| {label} | {stats['precision']:.2f} | {stats['recall']:.2f} "
                f"| {stats['f1']:.2f} | {support} |"
            )
        else:
            print(
                f"{label:<16} {stats['precision']:>9.2f} {stats['recall']:>8.2f} "
                f"{stats['f1']:>7.2f} {support:>8}"
            )

    if args.show_failures and failures:
        print("\nMisclassified examples")
        print("-----------------------")
        for text, expected, predicted, score in failures:
            print(
                f"- {text!r}: expected {expected}, got {predicted} "
                f"(score {score:.2f})"
            )


if __name__ == "__main__":
    main()
