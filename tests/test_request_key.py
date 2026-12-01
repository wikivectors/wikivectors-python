"""Tests for request_key: an app or AI asks for a key, the person approves by email."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from wikivectors import WikiVectorsError, request_key


class Fake(BaseHTTPRequestHandler):
    # script: list of (status, body) the polls get, in order
    script = []
    started = None
    polls = 0

    def log_message(self, *a):
        pass

    def _reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path != "/v1/keys/agent":
            return self._reply(404, {})
        if body.get("email") == "slow@example.com":
            return self._reply(429, {"error": {"code": "rate_limited", "message": "Too many key requests.", "request_id": "r9"}})
        Fake.started = {"body": body, "auth": self.headers.get("Authorization")}
        self._reply(200, {"request": "abc123", "code": "WXYZ-2345", "poll_url": "https://wikivectors.com/v1/keys/agent/abc123",
                          "expires_in": 900, "interval": 5, "message": "We emailed them. Tell them: approve code WXYZ-2345."})

    def do_GET(self):
        if self.path != "/v1/keys/agent/abc123":
            return self._reply(404, {"status": "expired", "message": "No such request."})
        status, body = Fake.script[min(Fake.polls, len(Fake.script) - 1)]
        Fake.polls += 1
        self._reply(status, body)


PENDING = (202, {"status": "pending", "message": "Waiting."})
APPROVED = (200, {"status": "approved", "key": "wv_live_new", "email": "ada@example.com", "message": "Here is the key."})


class RequestKeyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        Fake.polls, Fake.started = 0, None
        self.slept = []
        self.shown = []

    def ask(self, email="ada@example.com", **kw):
        return request_key(email, "My Notebook", base_url=self.base, sleep=self.slept.append,
                           on_code=lambda code, msg: self.shown.append((code, msg)), **kw)

    def test_waits_through_pending_and_returns_the_key(self):
        Fake.script = [PENDING, PENDING, APPROVED]
        self.assertEqual(self.ask(), "wv_live_new")
        self.assertEqual(Fake.started["body"], {"email": "ada@example.com", "app": "My Notebook"})
        self.assertIsNone(Fake.started["auth"])  # no key needed to ask for one
        self.assertEqual(self.shown[0][0], "WXYZ-2345")
        self.assertEqual(Fake.polls, 3)
        self.assertEqual(self.slept, [5, 5, 5])  # uses the server's interval

    def test_approved_but_key_not_made_yet_keeps_waiting(self):
        Fake.script = [(503, {"status": "pending", "message": "Check again."}), APPROVED]
        self.assertEqual(self.ask(), "wv_live_new")

    def test_denied_raises(self):
        Fake.script = [PENDING, (403, {"status": "denied", "message": "ada@example.com said no."})]
        with self.assertRaises(WikiVectorsError) as e:
            self.ask()
        self.assertEqual((e.exception.status, e.exception.code), (403, "denied"))
        self.assertIn("said no", str(e.exception))

    def test_expired_raises(self):
        Fake.script = [(404, {"status": "expired", "message": "It ended."})]
        with self.assertRaises(WikiVectorsError) as e:
            self.ask()
        self.assertEqual(e.exception.code, "expired")

    def test_gives_up_after_wait(self):
        Fake.script = [PENDING]
        with self.assertRaises(WikiVectorsError) as e:
            self.ask(wait=12)
        self.assertEqual(e.exception.code, "timeout")
        self.assertEqual(sum(self.slept), 15)  # 3 polls of 5 s, then stop

    def test_start_error_raises_api_error(self):
        with self.assertRaises(WikiVectorsError) as e:
            self.ask(email="slow@example.com")
        self.assertEqual((e.exception.status, e.exception.code, e.exception.request_id), (429, "rate_limited", "r9"))

    def test_default_shows_the_message(self):
        import io, contextlib
        Fake.script = [APPROVED]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            request_key("ada@example.com", "My Notebook", base_url=self.base, sleep=lambda s: None)
        self.assertIn("WXYZ-2345", out.getvalue())


if __name__ == "__main__":
    unittest.main()
