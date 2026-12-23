"""Tests for the WikiVectors Python client, against a fake API on localhost."""

import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import wikivectors
from wikivectors import WikiVectors, WikiVectorsError

PASSAGE = {
    "passage_id": 7,
    "title": "2026 FIFA World Cup",
    "section": "Final",
    "text": "Spain won the final.",
    "url": "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup",
    "permalink": "https://en.wikipedia.org/w/index.php?oldid=1",
    "revision_id": 1,
    "attribution": "Wikipedia, CC BY-SA 4.0",
    "score": 0.9,
}


CSV_BODY = 'Ward,Note\r\nAdachi,"big, north"\r\n'


GATEWAY = {}  # query -> [status, how many gateway replies are left]


BUSY = {}  # query -> how many 429s/503s are left before it answers


class Fake(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *a):
        pass

    def _reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _record(self, body=None):
        u = urlparse(self.path)
        Fake.calls.append({
            "method": self.command,
            "path": u.path,
            "query": {k: v[0] for k, v in parse_qs(u.query).items()},
            "auth": self.headers.get("Authorization"),
            "ua": self.headers.get("User-Agent"),
            "body": body,
        })
        return u.path

    def do_GET(self):
        path = self._record()
        if path.endswith("/facts"):
            self._reply(200, {"title": "Ada Lovelace", "status": "ok", "infobox": {"born": "1815"}})
        elif path.endswith("/tables") and "format=csv" in self.path:
            if "Pending" in path:
                self._reply(503, {"error": {"code": "pending", "message": "We are still reading this page's tables.", "request_id": "r9"}})
                return
            data = CSV_BODY.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Wikipedia-Revision", "123")
            self.send_header("X-Wikipedia-Permalink", "https://en.wikipedia.org/w/index.php?oldid=123")
            self.send_header("X-Attribution", "Wikipedia contributors, CC BY-SA 4.0, https://en.wikipedia.org/w/index.php?oldid=123")
            self.send_header("X-Rows-Total", "1")
            self.send_header("X-Tables-Total", "4")
            self.end_headers()
            self.wfile.write(data)
        elif path.endswith("/tables"):
            self._reply(200, {"title": "Tokyo", "status": "ok", "tables": [{"columns": ["Ward"], "rows": [["Adachi"]]}]})
        elif path == "/v1/changes":
            self._reply(200, {"changes": [], "next_after": 5})
        elif path == "/v1/titles":
            self._reply(200, {"titles": ["2025 in film"]})
        elif path == "/v1/watches":
            self._reply(200, {"watches": []})
        else:
            self._reply(404, {"error": {"code": "not_found", "message": "no", "request_id": "r1"}})

    def do_DELETE(self):
        self._record()
        self._reply(200, {"deleted": True})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        path = self._record(body)
        if self.headers.get("Authorization") == "Bearer bad":
            self._reply(401, {"error": {"code": "invalid_api_key", "message": "That key is not valid.", "request_id": "r2"}})
        elif path == "/v1/search" and BUSY.get(body.get("query"), 0) > 0:
            BUSY[body["query"]] -= 1
            code, status, wait = {"busy": ("rate_limited", 429, 1), "down": ("search_unavailable", 503, 2),
                                  "slow": ("rate_limited", 429, 600), "broken": ("server_error", 500, 5)}[body["query"]]
            self._reply(status, {"error": {"code": code, "message": "Try again.", "request_id": "r5",
                                           "retryable": True, "retry_after": wait}})
        elif path == "/v1/search" and body.get("query") in GATEWAY and GATEWAY[body["query"]][1] > 0:
            # The front server (Caddy) answers when our app is restarting: plain text, no JSON.
            status = GATEWAY[body["query"]][0]
            GATEWAY[body["query"]][1] -= 1
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path == "/v1/search" and body.get("query") == "hang":
            time.sleep(1)
            self._reply(200, {"results": [PASSAGE]})
        elif path == "/v1/search":
            self._reply(200, {"results": [PASSAGE]})
        elif path == "/v1/answer" and "checks" in body:
            self._reply(200, {"checks": [{"name": c.get("name", "check_1"), "question": c["question"], "type": c.get("type", "text"),
                                          "answered": True, "value": True, "answer": "Yes", "detail": "Yes [1].",
                                          "no_answer_reason": None, "sources": [dict(PASSAGE, ref=1)]} for c in body["checks"]],
                              "answered": len(body["checks"]), "searches_charged": 5 * len(body["checks"]), "mode": "hybrid",
                              "index_synced_at": None, "request_id": "r3"})
        elif path == "/v1/answer":
            self._reply(200, {"answer": "Spain", "answered": True, "sources": [PASSAGE]})
        elif path == "/v1/pages":
            self._reply(200, {"pages": [{"title": t} for t in body.get("titles") or body.get("wikidata_ids")]})
        elif path == "/v1/identify":
            self._reply(200, {"match": {"title": "Michael I. Jordan"}, "sure": True})
        elif path == "/v1/similar":
            self._reply(200, {"source": {"title": "Ada Lovelace"}, "results": [PASSAGE]})
        elif path == "/v1/watches":
            self._reply(200, {"id": 3})
        else:
            self._reply(500, "not json")


class ClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        Fake.calls.clear()
        self.wv = WikiVectors(api_key="wv_live_test", base_url=self.base)

    def last(self):
        return Fake.calls[-1]

    def test_search_sends_key_query_and_limit(self):
        out = self.wv.search("who won the 2026 World Cup", limit=3)
        self.assertEqual(out[0]["title"], "2026 FIFA World Cup")
        c = self.last()
        self.assertEqual(c["path"], "/v1/search")
        self.assertEqual(c["auth"], "Bearer wv_live_test")
        self.assertEqual(c["body"], {"query": "who won the 2026 World Cup", "limit": 3})
        self.assertIn("wikivectors-python/", c["ua"])

    def test_search_without_limit_leaves_it_out(self):
        self.wv.search("x")
        self.assertEqual(self.last()["body"], {"query": "x"})

    def test_search_filters_max_age_days_and_min_match(self):
        self.wv.search("who coaches Arsenal", max_age_days=30, min_match=0.5)
        self.assertEqual(self.last()["body"], {"query": "who coaches Arsenal", "max_age_days": 30, "min_match": 0.5})

    def test_search_rerank_and_one_per_page(self):
        self.wv.search("capital of Australia", rerank=False, one_per_page=True)
        self.assertEqual(self.last()["body"], {"query": "capital of Australia", "rerank": False, "one_per_page": True})
        self.wv.search("capital of Australia")
        self.assertEqual(self.last()["body"], {"query": "capital of Australia"})

    def test_search_deep_and_max_chars(self):
        self.wv.search("capital of Australia", deep=False, max_chars=1200)
        self.assertEqual(self.last()["body"], {"query": "capital of Australia", "deep": False, "max_chars": 1200})

    def test_answer_with_and_without_options(self):
        self.assertEqual(self.wv.answer("who won")["answer"], "Spain")
        self.assertEqual(self.last()["body"], {"query": "who won"})
        self.wv.answer("who won", options=["Spain", "Argentina"])
        self.assertEqual(self.last()["body"], {"query": "who won", "options": ["Spain", "Argentina"]})

    def test_checks_sends_typed_questions(self):
        out = self.wv.checks([
            {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
            {"name": "field", "question": "Her field?", "type": "choice", "options": ["math", "law"]},
        ])
        self.assertEqual(self.last()["path"], "/v1/answer")
        self.assertEqual(self.last()["body"], {"checks": [
            {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
            {"name": "field", "question": "Her field?", "type": "choice", "options": ["math", "law"]},
        ]})
        self.assertEqual([c["name"] for c in out["checks"]], ["alive", "field"])
        self.assertEqual(out["searches_charged"], 10)

    def test_checks_takes_plain_strings_and_a_dict(self):
        self.wv.checks(["Who won?"])
        self.assertEqual(self.last()["body"], {"checks": [{"question": "Who won?"}]})
        self.wv.checks({"alive": "Is Ada Lovelace alive?"}, type="yes_no")
        self.assertEqual(self.last()["body"], {"checks": [{"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"}]})

    def test_checks_waits_longer_than_one_answer(self):
        self.assertGreaterEqual(self.wv._timeout_for_checks(10), 90)

    def test_pages_accepts_one_title_or_many(self):
        self.assertEqual(self.wv.pages("Ada Lovelace"), [{"title": "Ada Lovelace"}])
        self.assertEqual(self.last()["body"], {"titles": ["Ada Lovelace"]})
        self.wv.pages(["A", "B"])
        self.assertEqual(self.last()["body"], {"titles": ["A", "B"]})
        self.wv.pages("A", full=True)
        self.assertEqual(self.last()["body"], {"titles": ["A"], "full": True})
        self.wv.pages("A", as_of="2020-06-01")
        self.assertEqual(self.last()["body"], {"titles": ["A"], "as_of": "2020-06-01"})

    def test_pages_by_wikidata_id(self):
        self.wv.pages(wikidata_ids="Q42")
        self.assertEqual(self.last()["body"], {"wikidata_ids": ["Q42"]})
        self.wv.pages(wikidata_ids=["Q42", "Q7259"], full=True)
        self.assertEqual(self.last()["body"], {"wikidata_ids": ["Q42", "Q7259"], "full": True})

    def test_pages_needs_titles_or_ids_not_both(self):
        with self.assertRaises(ValueError):
            self.wv.pages()
        with self.assertRaises(ValueError):
            self.wv.pages("A", wikidata_ids=["Q42"])

    def test_facts_quotes_the_title_in_the_path(self):
        self.assertEqual(self.wv.facts("AC/DC (band)")["infobox"], {"born": "1815"})
        self.assertEqual(self.last()["path"], "/v1/pages/AC%2FDC%20%28band%29/facts")
        self.assertEqual(self.last()["query"], {})

    def test_facts_as_of_goes_in_the_query(self):
        self.wv.facts("Ada Lovelace", as_of="2020-06-01")
        self.assertEqual(self.last()["path"], "/v1/pages/Ada%20Lovelace/facts")
        self.assertEqual(self.last()["query"], {"as_of": "2020-06-01"})

    def test_tables_quotes_the_title_in_the_path(self):
        self.assertEqual(self.wv.tables("AC/DC (band)")["tables"][0]["rows"], [["Adachi"]])
        self.assertEqual(self.last()["path"], "/v1/pages/AC%2FDC%20%28band%29/tables")
        self.assertEqual(self.last()["query"], {})

    def test_tables_one_table_goes_in_the_query(self):
        self.wv.tables("Tokyo", table=2)
        self.assertEqual(self.last()["query"], {"table": "2"})

    def test_table_csv_returns_text_and_citation(self):
        out = self.wv.table_csv("Tokyo", table=3)
        self.assertEqual(self.last()["path"], "/v1/pages/Tokyo/tables")
        self.assertEqual(self.last()["query"], {"table": "3", "format": "csv"})
        self.assertEqual(out["csv"], CSV_BODY)
        self.assertEqual(out["revision_id"], 123)
        self.assertEqual(out["permalink"], "https://en.wikipedia.org/w/index.php?oldid=123")
        self.assertTrue(out["attribution"].startswith("Wikipedia contributors"))
        self.assertEqual((out["rows_total"], out["tables_total"]), (1, 4))
        import csv, io
        self.assertEqual(list(csv.reader(io.StringIO(out["csv"]))), [["Ward", "Note"], ["Adachi", "big, north"]])

    def test_table_csv_pending_raises(self):
        with self.assertRaises(WikiVectorsError) as e:
            self.wv.table_csv("Pending page")
        self.assertEqual((e.exception.status, e.exception.code), (503, "pending"))
        self.assertEqual(self.last()["query"], {"table": "1", "format": "csv"})

    def test_similar_by_title_or_passage(self):
        out = self.wv.similar("Ada Lovelace", limit=5)
        self.assertEqual(out["source"]["title"], "Ada Lovelace")
        self.assertEqual(out["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(self.last()["path"], "/v1/similar")
        self.assertEqual(self.last()["body"], {"title": "Ada Lovelace", "limit": 5})
        self.wv.similar(passage_id=123)
        self.assertEqual(self.last()["body"], {"passage_id": 123})

    def test_similar_needs_exactly_one_of_title_or_passage(self):
        with self.assertRaises(ValueError):
            self.wv.similar()
        with self.assertRaises(ValueError):
            self.wv.similar("Ada Lovelace", passage_id=1)

    def test_identify_sends_hint_only_when_given(self):
        self.wv.identify("Michael Jordan", hint="professor, machine learning")
        self.assertEqual(self.last()["body"], {"name": "Michael Jordan", "hint": "professor, machine learning"})
        self.wv.identify("Michael Jordan")
        self.assertEqual(self.last()["body"], {"name": "Michael Jordan"})

    def test_titles_and_changes_use_query_strings(self):
        self.wv.titles(prefix="2025 in ", limit=10)
        self.assertEqual(self.last()["query"], {"prefix": "2025 in ", "limit": "10"})
        self.assertEqual(self.wv.changes(pages=["A", "B"], after=4)["next_after"], 5)
        self.assertEqual(self.last()["query"], {"pages": "A|B", "after": "4"})

    def test_watches(self):
        self.assertEqual(self.wv.watch(page="Ada Lovelace", callback_url="https://x.test/h")["id"], 3)
        self.assertEqual(self.last()["body"], {"page": "Ada Lovelace", "callback_url": "https://x.test/h"})
        self.wv.watches()
        self.assertEqual(self.last()["method"], "GET")
        self.wv.unwatch(3)
        self.assertEqual((self.last()["method"], self.last()["path"]), ("DELETE", "/v1/watches/3"))

    def test_api_error_carries_code_message_and_request_id(self):
        wv = WikiVectors(api_key="bad", base_url=self.base)
        with self.assertRaises(WikiVectorsError) as e:
            wv.search("x")
        self.assertEqual((e.exception.status, e.exception.code, e.exception.request_id), (401, "invalid_api_key", "r2"))
        self.assertIn("That key is not valid.", str(e.exception))

    def test_error_says_if_a_retry_can_help(self):
        BUSY["busy"] = 99
        wv = WikiVectors(api_key="wv_live_test", base_url=self.base, max_retries=0)
        with self.assertRaises(WikiVectorsError) as e:
            wv.search("busy")
        self.assertEqual((e.exception.code, e.exception.retryable, e.exception.retry_after), ("rate_limited", True, 1))
        bad = WikiVectors(api_key="bad", base_url=self.base)
        with self.assertRaises(WikiVectorsError) as e:
            bad.search("x")
        self.assertEqual((e.exception.retryable, e.exception.retry_after), (False, None))

    def test_busy_moments_retry_by_themselves(self):
        waits = []
        wv = WikiVectors(api_key="wv_live_test", base_url=self.base, sleep=waits.append)
        for q, wait in (("busy", 1), ("down", 2)):
            BUSY[q] = 2
            Fake.calls.clear()
            waits.clear()
            self.assertEqual(wv.search(q)[0]["title"], "2026 FIFA World Cup")
            self.assertEqual((len(Fake.calls), waits), (3, [wait, wait]))

    def test_retries_stop_after_max_retries(self):
        BUSY["busy"] = 99
        waits = []
        wv = WikiVectors(api_key="wv_live_test", base_url=self.base, max_retries=2, sleep=waits.append)
        with self.assertRaises(WikiVectorsError) as e:
            wv.search("busy")
        self.assertEqual((e.exception.code, len(Fake.calls), len(waits)), ("rate_limited", 3, 2))

    def test_no_retry_for_long_waits_or_calls_that_may_have_run(self):
        waits = []
        wv = WikiVectors(api_key="wv_live_test", base_url=self.base, sleep=waits.append)
        for q in ("slow", "broken"):  # 600 s is too long to wait inside a call; a 500 may have done the work
            BUSY[q] = 1
            Fake.calls.clear()
            with self.assertRaises(WikiVectorsError) as e:
                wv.search(q)
            self.assertTrue(e.exception.retryable)
            self.assertEqual((len(Fake.calls), waits), (1, []))
            BUSY[q] = 0

    def test_restart_gap_retries_by_itself(self):
        # During a deploy the front server says 502/503 with no JSON: the call never reached us.
        waits = []
        wv = WikiVectors(api_key="wv_live_test", base_url=self.base, sleep=waits.append)
        for status in (502, 503):
            GATEWAY["gateway"] = [status, 2]
            Fake.calls.clear()
            waits.clear()
            self.assertEqual(wv.search("gateway")[0]["title"], "2026 FIFA World Cup")
            self.assertEqual((len(Fake.calls), waits), (3, [2, 2]))

    def test_restart_gap_error_names_it(self):
        GATEWAY["gateway"] = [502, 1]
        wv = WikiVectors(api_key="wv_live_test", base_url=self.base, max_retries=0)
        with self.assertRaises(WikiVectorsError) as e:
            wv.search("gateway")
        x = e.exception
        self.assertEqual((x.status, x.code, x.retryable, x.retry_after), (502, "unavailable", True, 2))
        self.assertIn("try again", x.message.lower())

    def test_gateway_timeout_is_not_retried(self):
        # 504: the call may have run (and been charged), so it raises at once.
        GATEWAY["gateway"] = [504, 1]
        waits = []
        wv = WikiVectors(api_key="wv_live_test", base_url=self.base, sleep=waits.append)
        Fake.calls.clear()
        with self.assertRaises(WikiVectorsError) as e:
            wv.search("gateway")
        self.assertEqual((e.exception.code, e.exception.retryable, len(Fake.calls), waits), ("timeout", True, 1, []))
        GATEWAY["gateway"] = [504, 0]

    def test_refused_connection_is_a_wikivectors_error_and_retries(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()  # nothing listens here now
        waits = []
        wv = WikiVectors(api_key="wv_live_test", base_url=f"http://127.0.0.1:{port}", sleep=waits.append)
        with self.assertRaises(WikiVectorsError) as e:
            wv.search("x")
        x = e.exception
        self.assertEqual((x.status, x.code, x.retryable), (0, "cannot_connect", True))
        self.assertIn(f"127.0.0.1:{port}", x.message)
        self.assertEqual(waits, [2, 2])

    def test_unknown_host_is_a_wikivectors_error(self):
        waits = []
        wv = WikiVectors(api_key="wv_live_test", base_url="http://no-such-host.invalid", sleep=waits.append)
        with self.assertRaises(WikiVectorsError) as e:
            wv.search("x")
        self.assertEqual((e.exception.status, e.exception.code), (0, "connection_error"))
        self.assertEqual(waits, [])
        # Plain words, not "[Errno 11001] getaddrinfo failed".
        m = e.exception.message
        self.assertIn("no-such-host.invalid", m)
        self.assertIn("DNS", m)
        self.assertIn("internet", m)
        self.assertIn("https://wikivectors.com/health", m)
        self.assertNotIn("Errno", m)
        self.assertNotIn("getaddrinfo", m)

    def test_network_failures_say_why_in_plain_words(self):
        import ssl
        import urllib.error
        from unittest import mock
        cases = [
            # A connect timeout: the call never ran, so no "may have run" and no retry.
            (urllib.error.URLError(TimeoutError("timed out")), "connection timed out"),
            (urllib.error.URLError(ssl.SSLCertVerificationError(1, "certificate verify failed")), "certificate"),
            (urllib.error.URLError(ConnectionResetError(10054, "reset")), "connection was cut"),
        ]
        for err, want in cases:
            waits = []
            wv = WikiVectors(api_key="wv_live_test", base_url="https://example.test", sleep=waits.append)
            with mock.patch("urllib.request.urlopen", side_effect=err), self.assertRaises(WikiVectorsError) as e:
                wv.search("x")
            x = e.exception
            self.assertEqual((x.status, x.code, x.retryable, waits), (0, "connection_error", False, []), want)
            self.assertIn(want, x.message)
            self.assertIn("internet", x.message)
            self.assertNotIn("may have run", x.message)

    def test_timeout_is_a_wikivectors_error_and_not_retried(self):
        waits = []
        wv = WikiVectors(api_key="wv_live_test", base_url=self.base, timeout=0.3, sleep=waits.append)
        Fake.calls.clear()
        with self.assertRaises(WikiVectorsError) as e:
            wv.search("hang")
        x = e.exception
        self.assertEqual((x.status, x.code, x.retryable), (0, "timeout", True))
        self.assertIn("0.3", x.message)
        self.assertEqual((len(Fake.calls), waits), (1, []))

    def test_non_json_error_still_raises(self):
        with self.assertRaises(WikiVectorsError) as e:
            self.wv._request("POST", "/v1/nothing", {})
        self.assertEqual(e.exception.status, 500)

    def test_key_from_env_and_missing_key(self):
        import os
        old_key = os.environ.pop("WIKIVECTORS_KEY", None)
        old_api_key = os.environ.pop("WIKIVECTORS_API_KEY", None)
        try:
            with self.assertRaises(ValueError):
                WikiVectors()

            os.environ["WIKIVECTORS_KEY"] = "wv_live_env"
            WikiVectors(base_url=self.base).search("x")
            self.assertEqual(self.last()["auth"], "Bearer wv_live_env")

            # Fallback to WIKIVECTORS_API_KEY when WIKIVECTORS_KEY is unset or blank.
            os.environ.pop("WIKIVECTORS_KEY", None)
            os.environ["WIKIVECTORS_API_KEY"] = "wv_live_api_env"
            WikiVectors(base_url=self.base).search("x")
            self.assertEqual(self.last()["auth"], "Bearer wv_live_api_env")

            os.environ["WIKIVECTORS_KEY"] = "   "
            WikiVectors(base_url=self.base).search("x")
            self.assertEqual(self.last()["auth"], "Bearer wv_live_api_env")

            # WIKIVECTORS_KEY takes precedence over WIKIVECTORS_API_KEY.
            os.environ["WIKIVECTORS_KEY"] = "wv_live_primary"
            WikiVectors(base_url=self.base).search("x")
            self.assertEqual(self.last()["auth"], "Bearer wv_live_primary")

            # Explicit api_key takes precedence over both env vars.
            WikiVectors(api_key="wv_live_explicit", base_url=self.base).search("x")
            self.assertEqual(self.last()["auth"], "Bearer wv_live_explicit")

            # Surrounding quotes and leading Bearer prefix are trimmed cleanly.
            for raw in ('"wv_live_q"', "'wv_live_q'", "Bearer wv_live_q", ' bearer "wv_live_q"\n'):
                wv_arg = WikiVectors(api_key=raw, base_url=self.base)
                self.assertEqual(wv_arg.api_key, "wv_live_q")
                os.environ.pop("WIKIVECTORS_KEY", None)
                os.environ["WIKIVECTORS_API_KEY"] = raw
                wv_env = WikiVectors(base_url=self.base)
                self.assertEqual(wv_env.api_key, "wv_live_q")
        finally:
            os.environ.pop("WIKIVECTORS_KEY", None)
            os.environ.pop("WIKIVECTORS_API_KEY", None)
            if old_key is not None:
                os.environ["WIKIVECTORS_KEY"] = old_key
            if old_api_key is not None:
                os.environ["WIKIVECTORS_API_KEY"] = old_api_key

    def test_version_is_set(self):
        self.assertRegex(wikivectors.__version__, r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()
