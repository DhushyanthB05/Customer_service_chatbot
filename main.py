#!/usr/bin/env python3
"""Command-line entry point for the NimbusCart support chatbot."""

from __future__ import annotations

import argparse
from pathlib import Path

from supportbot import BotReply, SupportBot

BASE_DIR = Path(__file__).resolve().parent
EXIT_COMMANDS = {"exit", "quit", "q"}

DEMO_MESSAGES = [
    "Hi",
    "Where is my order?",
    "ORD-1002",
    "What is your return policy?",
    "I need a human agent",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rule-based + TF-IDF customer-support chatbot."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=BASE_DIR / "data",
        help="Folder containing intents.json and orders.json (default: ./data).",
    )
    parser.add_argument(
        "--once",
        metavar="MESSAGE",
        help="Send one message, print the answer and exit.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a short scripted conversation.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show the predicted intent and confidence score.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.30,
        help="Minimum confidence before falling back (default: 0.30).",
    )
    return parser


def print_reply(reply: BotReply, debug: bool = False) -> None:
    lines = reply.text.splitlines() or [""]
    print(f"Bot: {lines[0]}")
    for line in lines[1:]:
        print(f"     {line}")
    if debug:
        print(
            f"     [intent={reply.intent} confidence={reply.confidence:.2f} "
            f"handoff={str(reply.handoff).lower()}]"
        )


def run_demo(bot: SupportBot, debug: bool) -> None:
    for message in DEMO_MESSAGES:
        print(f"You: {message}")
        print_reply(bot.respond(message), debug=debug)
        print()


def run_chat(bot: SupportBot, debug: bool) -> None:
    print("NimbusCart Support Chatbot")
    print("Type a question, or 'exit' to quit.")
    print("Try: Where is my order? | Return policy | Talk to a human\n")

    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not message:
            continue
        if message.lower() in EXIT_COMMANDS:
            print("Bot: Thanks for chatting. Goodbye!")
            break

        print_reply(bot.respond(message), debug=debug)
        print()


def main() -> None:
    args = build_parser().parse_args()
    bot = SupportBot.from_data(args.data_dir, threshold=args.threshold)

    if args.once is not None:
        print_reply(bot.respond(args.once), debug=args.debug)
        return
    if args.demo:
        run_demo(bot, debug=args.debug)
        return
    run_chat(bot, debug=args.debug)


if __name__ == "__main__":
    main()
