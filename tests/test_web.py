from __future__ import annotations

import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import web_app

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class QuietHandler(web_app.ChatHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


class WebAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        QuietHandler.data_dir = DATA_DIR
        QuietHandler.threshold = 0.30
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.host, cls.port = cls.server.server_address[:2]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection(self.host, self.port, timeout=5)
        body = None
        headers: dict[str, str] = {}
        if payload is not None:
            body = json.dumps(payload)
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        data = response.read()
        response_headers = dict(response.getheaders())
        status = response.status
        connection.close()
        return status, response_headers, data

    def post_chat(self, message: str, session_id: str) -> tuple[int, dict[str, object]]:
        status, _, body = self.request(
            "POST",
            "/api/chat",
            {"message": message, "session_id": session_id},
        )
        return status, json.loads(body)

    def test_index_page_is_served(self) -> None:
        status, headers, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn(b"NimbusCart Support", body)

    def test_chat_endpoint_and_order_slot_filling(self) -> None:
        status, first = self.post_chat("Where is my order?", "web-test-1")
        self.assertEqual(status, 200)
        self.assertEqual(first["intent"], "order_status")

        status, second = self.post_chat("ORD-1002", "web-test-1")
        self.assertEqual(status, 200)
        self.assertIn("In transit", str(second["text"]))

    def test_sessions_are_isolated(self) -> None:
        self.post_chat("Where is my order?", "web-test-a")
        _, reply = self.post_chat("Hello", "web-test-b")
        self.assertEqual(reply["intent"], "greeting")

    def test_missing_message_is_rejected(self) -> None:
        status, _, body = self.request("POST", "/api/chat", {"session_id": "x"})
        self.assertEqual(status, 400)
        self.assertIn("message", json.loads(body)["error"])


if __name__ == "__main__":
    unittest.main()
