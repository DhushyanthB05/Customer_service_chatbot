#!/usr/bin/env python3
"""Optional browser demo for the NimbusCart chatbot.

Uses only the Python standard library. Each browser session gets its own
SupportBot instance so the order-ID slot state is not shared between users.
"""

from __future__ import annotations

import argparse
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from supportbot import SupportBot

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
MAX_BODY_BYTES = 16_384

_SESSIONS: dict[str, SupportBot] = {}
_SESSIONS_LOCK = threading.Lock()


def get_bot(session_id: str, data_dir: Path, threshold: float) -> SupportBot:
    with _SESSIONS_LOCK:
        bot = _SESSIONS.get(session_id)
        if bot is None:
            bot = SupportBot.from_data(data_dir, threshold=threshold)
            _SESSIONS[session_id] = bot
        return bot


class ChatHandler(BaseHTTPRequestHandler):
    server_version = "NimbusChat/1.0"
    data_dir: Path = BASE_DIR / "data"
    threshold: float = 0.30

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self._send_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
        elif path == "/api/health":
            self._send_json({"status": "ok"})
        elif path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
        else:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802 (stdlib naming)
        if urlparse(self.path).path != "/api/chat":
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(
                {"error": "Request body must be between 1 and 16384 bytes."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        try:
            payload = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(
                {"error": "Body must be valid JSON."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        message = payload.get("message", "")
        session_id = payload.get("session_id", "default")
        if not isinstance(message, str) or not message.strip():
            self._send_json(
                {"error": "message must be a non-empty string."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        if not isinstance(session_id, str) or len(session_id) > 128:
            self._send_json(
                {"error": "session_id must be a short string."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        bot = get_bot(session_id, self.data_dir, self.threshold)
        with _SESSIONS_LOCK:
            reply = bot.respond(message)
        self._send_json(
            {
                "text": reply.text,
                "intent": reply.intent,
                "confidence": round(reply.confidence, 3),
                "handoff": reply.handoff,
            }
        )

    def _send_file(self, path: Path, content_type: str) -> None:
        try:
            body = path.read_bytes()
        except FileNotFoundError:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(
        self, payload: dict[str, object], status: HTTPStatus = HTTPStatus.OK
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        # Keep the demo console readable: one short line per request.
        print(f"[web] {self.address_string()} - {format % args}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the browser demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=BASE_DIR / "data",
        help="Folder containing intents.json and orders.json.",
    )
    parser.add_argument("--threshold", type=float, default=0.30)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ChatHandler.data_dir = args.data_dir
    ChatHandler.threshold = args.threshold
    server = ThreadingHTTPServer((args.host, args.port), ChatHandler)
    print(f"NimbusCart web demo: http://{args.host}:{server.server_address[1]}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
