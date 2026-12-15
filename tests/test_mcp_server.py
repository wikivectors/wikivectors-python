"""Tests for the Python stdio MCP server (`wikivectors mcp` / `uvx wikivectors mcp`).

Mirrors the JS launcher checks in `sdk/js/test/mcp.test.js`: forwards JSON-RPC 2.0
lines to /mcp, tracks MCP 2026-07-28 + 2025-11-25 protocol versions, preserves
JSON-RPC error codes like -32022, supports WIKIVECTORS_KEY / WIKIVECTORS_API_KEY /
--key and keyless free tries, and turns 401/network errors into clear messages.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import re
import subprocess
import sys
import threading
import unittest

from wikivectors import __version__, cli


SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


class FakeMCPHandler(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *args):
        pass

    def _reply(self, status, body, extra_headers=None):
        raw = json.dumps(body).encode("utf-8") if isinstance(body, (dict, list)) else body.encode("utf-8")
        self.send_response(status)
        if isinstance(body, (dict, list)):
            self.send_header("Content-Type", "application/json")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n).decode("utf-8")
        msg = json.loads(raw)
        FakeMCPHandler.calls.append(
            {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "ua": self.headers.get("User-Agent"),
                "keyless": self.headers.get("X-WikiVectors-Keyless"),
                "accept": self.headers.get("Accept"),
                "proto": self.headers.get("MCP-Protocol-Version"),
                "msg": msg,
            }
        )
        if "id" not in msg:
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "initialize" and params.get("protocolVersion") == "2026-07-28":
            return self._reply(
                200,
                {"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": "2026-07-28", "resultType": "complete"}},
                {"MCP-Protocol-Version": "2026-07-28"},
            )
        if method == "server/discover":
            return self._reply(
                200,
                {"jsonrpc": "2.0", "id": msg["id"], "result": {"supportedVersions": ["2026-07-28", "2025-11-25"]}},
            )
        meta = params.get("_meta") or {}
        if meta.get("io.modelcontextprotocol/protocolVersion") == "2099-01-01":
            return self._reply(
                400,
                {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32022, "message": "Unsupported protocol version"}},
            )

        auth = self.headers.get("Authorization")
        if method == "tools/call" and not auth and self.headers.get("X-WikiVectors-Keyless") == "1":
            return self._reply(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "result": {
                        "content": [{"type": "text", "text": "Aurora (No key: free tries, 500 an hour. get_key)"}],
                        "isError": False,
                    },
                },
            )
        if method == "tools/call" and not auth:
            return self._reply(401, {"error": {"code": "missing_api_key", "message": "Send your key as: Authorization: Bearer wv_live_..."}})
        if auth in ("Bearer wv_live_bad", "Bearer sk-ant-123"):
            return self._reply(401, {"error": {"code": "invalid_api_key", "message": "That API key is not valid."}})
        if auth == "Bearer wv_live_bad2":
            return self._reply(
                401,
                {"error": {"code": "invalid_api_key", "message": "That API key is not valid. Check or make a key at https://wikivectors.com/account."}},
            )
        if method == "tools/call" and params.get("name") == "boom":
            return self._reply(502, "bad gateway")
        return self._reply(200, {"jsonrpc": "2.0", "id": msg["id"], "result": {"echo": method}})


class MCPServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeMCPHandler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        FakeMCPHandler.calls.clear()

    def run_mcp(self, lines, extra_args=(), extra_env=None, parse_json=True):
        stdin = io.StringIO("\n".join(lines) + ("\n" if lines else ""))
        stdout = io.StringIO()
        stderr = io.StringIO()
        env = {"WIKIVECTORS_BASE_URL": self.base}
        if extra_env:
            env.update(extra_env)
        code = cli.main(["mcp", *extra_args], stdout=stdout, stderr=stderr, env=env, stdin=stdin)
        got = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()] if parse_json else []
        return code, got, stdout.getvalue(), stderr.getvalue()

    def test_forwards_requests_with_key_and_prints_only_answers(self):
        code, got, _, err = self.run_mcp(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search_wikipedia", "arguments": {"query": "x"}}}),
            ],
            extra_env={"WIKIVECTORS_KEY": "wv_live_test"},
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        self.assertEqual(len(got), 2, "notification must produce no stdout answer")
        by_id = {m["id"]: m for m in got}
        self.assertEqual(by_id[1]["result"], {"echo": "initialize"})
        self.assertEqual(by_id[2]["result"], {"echo": "tools/call"})
        self.assertEqual(len(FakeMCPHandler.calls), 3)
        for c in FakeMCPHandler.calls:
            self.assertEqual(c["path"], "/mcp")
            self.assertEqual(c["auth"], "Bearer wv_live_test")
            self.assertTrue(c["ua"].startswith(f"wikivectors-mcp-python/{__version__}"))
            self.assertIn("application/json", c["accept"])
            self.assertIn("text/event-stream", c["accept"])

    def test_keyless_tools_call_sends_keyless_header(self):
        code, got, _, _ = self.run_mcp(
            [json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "search_wikipedia", "arguments": {"query": "x"}}})]
        )
        self.assertEqual(code, 0)
        self.assertEqual(got[0]["id"], 7)
        self.assertFalse(got[0]["result"]["isError"])
        self.assertIn("Aurora", got[0]["result"]["content"][0]["text"])
        self.assertIsNone(FakeMCPHandler.calls[0]["auth"])
        self.assertEqual(FakeMCPHandler.calls[0]["keyless"], "1")

    def test_key_precedence_alias_flag_and_cleaning(self):
        # WIKIVECTORS_API_KEY fallback + quote/Bearer cleaning
        code, got, _, _ = self.run_mcp(
            [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search_wikipedia", "arguments": {"query": "x"}}})],
            extra_env={"WIKIVECTORS_API_KEY": '  "Bearer wv_live_alias"\n'},
        )
        self.assertEqual(code, 0)
        self.assertEqual(FakeMCPHandler.calls[0]["auth"], "Bearer wv_live_alias")
        self.assertIsNone(FakeMCPHandler.calls[0]["keyless"])

        # WIKIVECTORS_KEY beats WIKIVECTORS_API_KEY
        FakeMCPHandler.calls.clear()
        self.run_mcp(
            [json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})],
            extra_env={"WIKIVECTORS_KEY": "wv_live_primary", "WIKIVECTORS_API_KEY": "wv_live_alias"},
        )
        self.assertEqual(FakeMCPHandler.calls[0]["auth"], "Bearer wv_live_primary")

        # --key flag beats both env vars
        FakeMCPHandler.calls.clear()
        self.run_mcp(
            [json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})],
            extra_args=("--key", "'Bearer wv_live_flag'"),
            extra_env={"WIKIVECTORS_KEY": "wv_live_primary", "WIKIVECTORS_API_KEY": "wv_live_alias"},
        )
        self.assertEqual(FakeMCPHandler.calls[0]["auth"], "Bearer wv_live_flag")

    def test_401_bad_key_error_names_env_var_and_never_echoes_secret(self):
        _, got, _, _ = self.run_mcp(
            [json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "search_wikipedia", "arguments": {"query": "x"}}})],
            extra_env={"WIKIVECTORS_KEY": "wv_live_bad"},
        )
        text = got[0]["result"]["content"][0]["text"]
        self.assertTrue(got[0]["result"]["isError"])
        self.assertIn("key in WIKIVECTORS_KEY was not accepted", text)
        self.assertIn("That API key is not valid.", text)
        self.assertIn("get_key", text)
        self.assertNotIn("wv_live_bad", text)

        _, got2, _, _ = self.run_mcp(
            [json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "search_wikipedia", "arguments": {"query": "x"}}})],
            extra_env={"WIKIVECTORS_API_KEY": "wv_live_bad2"},
        )
        text2 = got2[0]["result"]["content"][0]["text"]
        self.assertIn("key in WIKIVECTORS_API_KEY was not accepted", text2)
        self.assertIn("Remove WIKIVECTORS_API_KEY", text2)
        self.assertEqual(text2.count("wikivectors.com/account"), 1, text2)
        self.assertNotIn("wv_live_bad2", text2)

        _, got3, _, _ = self.run_mcp(
            [json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "search_wikipedia", "arguments": {"query": "x"}}})],
            extra_env={"WIKIVECTORS_KEY": "sk-ant-123"},
        )
        self.assertRegex(got3[0]["result"]["content"][0]["text"], r"not valid\. It does not start with wv_live_")

    def test_502_network_error_and_invalid_json(self):
        _, got_502, _, _ = self.run_mcp(
            [json.dumps({"jsonrpc": "2.0", "id": "a", "method": "tools/call", "params": {"name": "boom"}})],
            extra_env={"WIKIVECTORS_KEY": "wv_live_test"},
        )
        self.assertEqual(got_502[0]["id"], "a")
        self.assertEqual(got_502[0]["error"]["code"], -32603)
        self.assertIn("502", got_502[0]["error"]["message"])

        _, got_parse, _, _ = self.run_mcp(["not json"])
        self.assertIsNone(got_parse[0]["id"])
        self.assertEqual(got_parse[0]["error"]["code"], -32700)

        stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "search_wikipedia", "arguments": {"query": "x"}}}) + "\n")
        out, err = io.StringIO(), io.StringIO()
        cli.main(["mcp"], stdout=out, stderr=err, env={"WIKIVECTORS_BASE_URL": "http://127.0.0.1:59998"}, stdin=stdin)
        got_refused = json.loads(out.getvalue().strip())
        self.assertEqual(got_refused["id"], 4)
        self.assertEqual(got_refused["error"]["code"], -32603)
        self.assertIn("https://wikivectors.com/health", got_refused["error"]["message"])

    def test_mcp_2026_07_28_protocol_tracking_discover_and_error_preservation(self):
        code, got, _, _ = self.run_mcp(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2026-07-28"}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search_wikipedia", "arguments": {"query": "x"}}}),
            ],
            extra_env={"WIKIVECTORS_KEY": "wv_live_test"},
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(FakeMCPHandler.calls), 3)
        self.assertEqual(FakeMCPHandler.calls[1]["proto"], "2026-07-28")
        self.assertEqual(FakeMCPHandler.calls[2]["proto"], "2026-07-28")

        FakeMCPHandler.calls.clear()
        code, got2, _, _ = self.run_mcp(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}}}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2099-01-01"}}}),
            ],
            extra_env={"WIKIVECTORS_KEY": "wv_live_test"},
        )
        self.assertEqual(code, 0)
        by_id = {m["id"]: m for m in got2}
        self.assertEqual(by_id[1]["result"]["supportedVersions"], ["2026-07-28", "2025-11-25"])
        self.assertEqual(FakeMCPHandler.calls[0]["proto"], "2026-07-28")
        self.assertEqual(by_id[2]["error"]["code"], -32022)

    def test_help_and_tty_hint(self):
        code, _, raw_out, err = self.run_mcp([], extra_args=("--help",), parse_json=False)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("uvx wikivectors mcp", raw_out)

        code, _, raw_out, err = self.run_mcp([], extra_env={"WIKIVECTORS_ASSUME_TTY": "1"}, parse_json=False)
        self.assertEqual(code, 0)
        self.assertEqual(raw_out, "")
        self.assertRegex(err, r"waiting for an MCP app")
        self.assertIn("--help", err)

    def test_python_m_wikivectors_mcp_subprocess(self):
        env = {
            **os.environ,
            "PYTHONPATH": SRC,
            "WIKIVECTORS_BASE_URL": self.base,
            "WIKIVECTORS_API_KEY": "wv_live_sub",
        }
        env.pop("WIKIVECTORS_KEY", None)
        proc = subprocess.run(
            [sys.executable, "-m", "wikivectors", "mcp"],
            input=json.dumps({"jsonrpc": "2.0", "id": 8, "method": "tools/list"}) + "\n",
            text=True,
            capture_output=True,
            env=env,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, "")
        reply = json.loads(proc.stdout.strip())
        self.assertEqual(reply["id"], 8)
        self.assertEqual(FakeMCPHandler.calls[-1]["auth"], "Bearer wv_live_sub")


if __name__ == "__main__":
    unittest.main()
