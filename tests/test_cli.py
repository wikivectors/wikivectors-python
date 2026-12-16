"""Tests for the `wikivectors` command line tool, against a fake API on localhost."""

import io
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import wikivectors
from wikivectors import cli

PASSAGE = {
    "passage_id": 7,
    "title": "Eiffel Tower",
    "description": "Tower in Paris, France",
    "section": "Origin",
    "text": "Koechlin and Nouguier designed it.",
    "url": "https://en.wikipedia.org/wiki/Eiffel_Tower",
    "permalink": "https://en.wikipedia.org/w/index.php?oldid=11",
    "revision_id": 11,
    "revised_at": "2026-11-27T10:00:00Z",
    "license": "CC BY-SA 4.0",
}
PAGE = {
    "query": "Ada Lovelace", "found": True, "title": "Ada Lovelace",
    "description": "English mathematician", "text": "Ada was a mathematician.",
    "url": "https://en.wikipedia.org/wiki/Ada_Lovelace",
    "permalink": "https://en.wikipedia.org/w/index.php?oldid=22", "revision_id": 22,
    "revised_at": "2026-11-18T12:08:56Z",
}


CSV_BODY = 'Name,Population\r\nAdachi,"674,067"\r\n'


class Fake(BaseHTTPRequestHandler):
    calls = []
    keyless_reply = None  # set to a tool result dict to override

    def log_message(self, *a):
        pass

    def _reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        Fake.calls.append({"path": self.path, "auth": self.headers.get("Authorization")})
        if self.path.startswith("/v1/pages/Nope/"):
            self._reply(404, {"error": {"code": "page_not_found", "message": "No English Wikipedia page has that title. "
                                        "Check the spelling, or find it with /v1/search or /v1/titles."}})
        elif "table=99" in self.path:
            self._reply(404, {"error": {"code": "table_not_found", "message": "Tokyo has 4 tables. "
                                        "Ask for table=1 to table=4, or leave table out to get them all."}})
        elif self.path.startswith("/v1/changes"):
            if "since=empty" in self.path:
                return self._reply(200, {"changes": [], "next_after": 0, "request_id": "r1"})
            self._reply(200, {
                "changes": [
                    {
                        "change_id": 2298383,
                        "page_id": 10,
                        "title": "2026 in spaceflight",
                        "kind": "edited",
                        "changed_at": "2026-12-15T14:22:00Z",
                        "url": "https://en.wikipedia.org/wiki/2026_in_spaceflight",
                        "diff_url": "https://en.wikipedia.org/w/index.php?diff=1391370001&oldid=1391369000",
                        "text_changed": True,
                        "paragraphs": [
                            {"kind": "added", "section": "March", "text": "The crewed test flight launched on March 14."},
                            {"kind": "changed", "section": "Summary", "text": "Orbital launch count reached 42."},
                            {"kind": "removed", "section": "Notes", "text": "Previously scheduled for February."},
                            {"kind": "added", "section": "Extra", "text": "Fourth paragraph should be summarized."},
                        ],
                        "paragraphs_more": 2,
                    },
                    {
                        "change_id": 2298380,
                        "page_id": 11,
                        "title": "Ada Lovelace",
                        "kind": "moved",
                        "old_title": "Augusta Ada King",
                        "changed_at": "2026-12-15T12:00:00Z",
                        "url": "https://en.wikipedia.org/wiki/Ada_Lovelace",
                        "text_changed": False,
                    },
                ],
                "next_after": 2298383,
                "request_id": "r1",
            })
        elif self.path.endswith("/facts"):
            self._reply(200, {"title": "Tokyo", "found": True, "status": "ok", "permalink": "https://en.wikipedia.org/w/index.php?oldid=33",
                              "infobox": {"type": "settlement", "facts": [
                                  {"label": "Country", "value": "Japan"},
                                  {"section": "Area", "label": "Total", "value": "2,194 km2"},
                                  {"section": "Area", "label": "Metro", "value": "13,452 km2"},
                                  {"label": "Demonym", "value": "Tokyoite"},
                              ]}})
        elif "/tables?" in self.path and "format=csv" in self.path:
            data = CSV_BODY.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Attribution", "Wikipedia contributors, CC BY-SA 4.0, https://en.wikipedia.org/w/index.php?oldid=33")
            self.end_headers()
            self.wfile.write(data)
        elif "/tables?" in self.path:
            self._reply(200, {"title": "Tokyo", "found": True, "status": "ok", "permalink": "https://en.wikipedia.org/w/index.php?oldid=33",
                              "table": 2, "tables_total": 2,
                              "tables": [{"section": "Climate", "columns": [], "rows": [["Jan", "10"]]}]})
        elif self.path.endswith("/tables"):
            self._reply(200, {"title": "Tokyo", "found": True, "status": "ok", "permalink": "https://en.wikipedia.org/w/index.php?oldid=33",
                              "tables": [
                                  {"section": "Municipalities", "caption": "Municipalities in Tokyo",
                                   "columns": ["Name", "Population"],
                                   "rows": [["Adachi", "674,067"], ["Arakawa", "213,648"], ["Bunkyō", "223,389"]],
                                   "rows_total": 1500},
                                  {"section": "Climate", "columns": [], "rows": [["Jan", "10"]]},
                              ]})
        else:
            self._reply(404, {"error": {"code": "not_found", "message": "no"}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        Fake.calls.append({
            "path": self.path, "body": body,
            "auth": self.headers.get("Authorization"),
            "keyless": self.headers.get("X-WikiVectors-Keyless"),
            "ua": self.headers.get("User-Agent"),
        })
        if self.path == "/mcp":
            if Fake.keyless_reply is not None:
                return self._reply(200, {"jsonrpc": "2.0", "id": body.get("id"), "result": Fake.keyless_reply})
            name = body["params"]["name"]
            structured = {"results": [PASSAGE]} if name == "search_wikipedia" else {"pages": [PAGE]}
            return self._reply(200, {"jsonrpc": "2.0", "id": body.get("id"), "result": {
                "content": [{"type": "text", "text": "text form"}], "isError": False, "structuredContent": structured}})
        if self.headers.get("Authorization") == "Bearer bad":
            return self._reply(401, {"error": {"code": "invalid_api_key", "message": "That API key is not valid."}})
        if self.path == "/v1/search":
            self._reply(200, {"results": [PASSAGE]})
        elif self.path == "/v1/answer":
            if "checks" in body:
                checks_in = body["checks"]
                out_checks = []
                for i, c in enumerate(checks_in):
                    q = c.get("question", "")
                    t = c.get("type", "yes_no")
                    if "Lyon" in q:
                        out_checks.append({
                            "name": c.get("name") or f"check_{i+1}",
                            "question": q, "type": t, "answered": True,
                            "value": False, "answer": "No",
                            "detail": "The Eiffel Tower is in Paris [1].",
                            "no_answer_reason": None,
                            "sources": [dict(PASSAGE, ref=1)],
                        })
                    elif "unknown" in q:
                        out_checks.append({
                            "name": c.get("name") or f"check_{i+1}",
                            "question": q, "type": t, "answered": False,
                            "value": None, "answer": None, "detail": None,
                            "no_answer_reason": "Wikipedia does not state this.",
                            "sources": [],
                        })
                    elif t == "number":
                        out_checks.append({
                            "name": c.get("name") or f"check_{i+1}",
                            "question": q, "type": t, "answered": True,
                            "value": 1889, "answer": "1889",
                            "detail": "Completed in 1889 [1].",
                            "no_answer_reason": None,
                            "sources": [dict(PASSAGE, ref=1)],
                        })
                    elif t == "choice":
                        out_checks.append({
                            "name": c.get("name") or f"check_{i+1}",
                            "question": q, "type": t, "answered": True,
                            "value": "Paris", "answer": "Paris",
                            "detail": "Located in Paris [1].",
                            "no_answer_reason": None,
                            "sources": [dict(PASSAGE, ref=1)],
                        })
                    else:
                        out_checks.append({
                            "name": c.get("name") or f"check_{i+1}",
                            "question": q, "type": t, "answered": True,
                            "value": True if t == "yes_no" else "Ada Lovelace",
                            "answer": "Yes" if t == "yes_no" else "Ada Lovelace",
                            "detail": "Born in 1815 [1].",
                            "no_answer_reason": None,
                            "sources": [dict(PAGE, ref=1)],
                        })
                return self._reply(200, {
                    "checks": out_checks,
                    "answered": sum(1 for c in out_checks if c["answered"]),
                    "searches_charged": 5 * len(out_checks),
                    "mode": "fast",
                    "request_id": "req_chk",
                })
            self._reply(200, {"answer": "Koechlin and Nouguier", "detail": "They designed it [1].", "answered": True,
                              "sources": [dict(PASSAGE, ref=1)]})
        elif self.path == "/v1/identify":
            name = body.get("name", "")
            if name == "NobodyHere":
                return self._reply(200, {"query": body, "match": None, "sure": False, "candidates": [], "request_id": "r_id"})
            sure = bool(body.get("hint"))
            m = {
                "page_id": 42, "title": "Michael I. Jordan",
                "description": "American computer scientist and statistician",
                "wikidata_id": "Q3308285", "is_person": True, "score": 0.95,
                "why": ["hint match"], "text": "Michael Irwin Jordan is a professor at UC Berkeley.",
                "url": "https://en.wikipedia.org/wiki/Michael_I._Jordan",
                "permalink": "https://en.wikipedia.org/w/index.php?oldid=99",
                "revision_id": 99, "license": "CC BY-SA 4.0",
                "attribution": "Wikipedia contributors",
            }
            c2 = dict(m, page_id=43, title="Michael Jordan", description="American basketball player",
                      permalink="https://en.wikipedia.org/w/index.php?oldid=100")
            self._reply(200, {"query": body, "match": m, "sure": sure, "candidates": [m, c2], "request_id": "r_id"})
        elif self.path == "/v1/similar":
            src_title = body.get("title") or "Eiffel Tower"
            src = {"page_id": 22, "title": src_title, "url": "https://en.wikipedia.org/wiki/Ada_Lovelace"}
            if body.get("title") == "Lovelace":
                src["redirected_from"] = "Lovelace"
            self._reply(200, {"source": src, "results": [PASSAGE]})
        elif self.path == "/v1/pages":
            if body.get("titles") == ["Nope"]:
                return self._reply(200, {"pages": [{"query": "Nope", "found": False}]})
            self._reply(200, {"pages": [PAGE]})
        else:
            self._reply(404, {"error": {"code": "not_found", "message": "no"}})


class CliTest(unittest.TestCase):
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
        Fake.keyless_reply = None

    def run_cli(self, *argv, key="", extra_env=None):
        out, err = io.StringIO(), io.StringIO()
        env = {"WIKIVECTORS_BASE_URL": self.base}
        if key:
            env["WIKIVECTORS_KEY"] = key
        if extra_env:
            env.update(extra_env)
        code = cli.main(list(argv), stdout=out, stderr=err, env=env)
        return code, out.getvalue(), err.getvalue()

    # --- with a key: the REST API --------------------------------------

    def test_search_with_key_uses_the_api_and_prints_cited_paragraphs(self):
        code, out, err = self.run_cli("search", "who designed the Eiffel Tower", "-n", "3", key="wv_live_x")
        self.assertEqual(code, 0, err)
        c = Fake.calls[-1]
        self.assertEqual(c["path"], "/v1/search")
        self.assertEqual(c["auth"], "Bearer wv_live_x")
        self.assertEqual(c["body"], {"query": "who designed the Eiffel Tower", "limit": 3})
        self.assertIn("[1] Eiffel Tower (Tower in Paris, France) › Origin", out)
        self.assertIn("Koechlin and Nouguier designed it.", out)
        self.assertIn("https://en.wikipedia.org/w/index.php?oldid=11", out)
        self.assertIn("(edited 2026-11-27, CC BY-SA 4.0)", out)
        self.assertNotIn("No key", err)

    def test_bare_question_means_search(self):
        code, out, _ = self.run_cli("who designed the Eiffel Tower", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertEqual(Fake.calls[-1]["body"], {"query": "who designed the Eiffel Tower"})

    def test_misspelled_command_still_searches_but_says_did_you_mean(self):
        # `wikivectors serch x` used to search "serch x" with no word on why.
        for typo, cmd in (("serch", "search"), ("anwser", "answer"), ("fact", "facts"), ("table", "tables")):
            code, out, err = self.run_cli(typo, "Tokyo", key="wv_live_x")
            self.assertEqual(code, 0, err)
            self.assertEqual(Fake.calls[-1]["body"], {"query": f"{typo} Tokyo"})
            self.assertIn(f'Searched for "{typo} Tokyo"', err)
            self.assertIn(f'Did you mean: wikivectors {cmd} "Tokyo"', err)

    def test_api_only_call_names_say_the_cli_has_no_such_command(self):
        # `wikivectors titles "Ada Lovelace"` used to search "titles Ada Lovelace".
        for word, method in (("titles", "titles"), ("watches", "watches")):
            code, out, err = self.run_cli(word, "Ada Lovelace", key="wv_live_x")
            self.assertEqual(code, 0, err)
            self.assertIn(f'Searched for "{word} Ada Lovelace"', err)
            self.assertIn(f"has no {word} command", err)
            self.assertIn(f"wv.{method}(", err)
            self.assertIn(f"https://wikivectors.com/docs#{word}", err)
        code, out, err = self.run_cli("checks", "Ada Lovelace", key="wv_live_x")
        self.assertEqual(code, 0, err)
        self.assertIn('Did you mean: wikivectors check "Ada Lovelace"', err)

    def test_one_word_command_names_still_search_but_say_so(self):
        # `wikivectors titles` or `wikivectors pages` alone searched with no word on why.
        code, out, err = self.run_cli("titles", key="wv_live_x")
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["body"], {"query": "titles"})
        self.assertIn('Searched for "titles".', err)
        self.assertIn("has no titles command", err)
        code, out, err = self.run_cli("pages", key="wv_live_x")
        self.assertEqual(code, 0, err)
        self.assertIn('Searched for "pages".', err)
        self.assertIn("Did you mean: wikivectors page TITLE", err)

    def test_api_only_name_with_flags_says_use_the_sdk(self):
        # `wikivectors titles --prefix 2026` said "unrecognized arguments: --prefix 2026".
        code, out, err = self.run_cli("titles", "--prefix", "2026", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertEqual(Fake.calls, [])
        self.assertNotIn("unrecognized arguments", err)
        self.assertIn('no "titles" command', err)
        self.assertIn("wv.titles(", err)
        self.assertIn("https://wikivectors.com/docs#titles", err)
        code, out, err = self.run_cli("serch", "--limit", "3", "Tokyo", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertIn('no "serch" command', err)
        self.assertIn("Did you mean: wikivectors search", err)

    def test_unknown_option_before_the_question_is_named(self):
        # `wikivectors --bogus hi` said "invalid choice: 'hi'".
        code, out, err = self.run_cli("--bogus", "hi", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertNotIn("invalid choice", err)
        self.assertIn("unknown option --bogus", err)
        self.assertIn("after the command", err)
        # A search option before the question: say where it goes.
        code, out, err = self.run_cli("-n", "3", "Tokyo", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertIn("unknown option -n", err)
        self.assertIn('wikivectors search -n 3 "Tokyo"', err)

    def test_wrong_option_inside_a_command_names_the_right_one(self):
        # `wikivectors facts Tokyo --as_of 2020-01-01` said only "unrecognized arguments".
        code, out, err = self.run_cli("facts", "Tokyo", "--as_of", "2020-01-01", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertEqual(Fake.calls, [])
        self.assertNotIn("unrecognized arguments", err)
        self.assertIn("wikivectors facts: no option --as_of", err)
        self.assertIn("Did you mean --as-of?", err)
        for cmd, opt in (("search", "--limt"), ("tables", "--rws"), ("tables", "--cvs"), ("search", "--max_age_days")):
            code, out, err = self.run_cli(cmd, "Tokyo", opt, key="wv_live_x")
            self.assertEqual(code, 2, (cmd, opt))
            self.assertIn(f"wikivectors {cmd}: no option {opt}", err)
            self.assertIn("Did you mean --", err, (cmd, opt))

    def test_option_of_another_command_says_which(self):
        # `wikivectors search Tokyo --full`: --full is a page option.
        code, out, err = self.run_cli("search", "Tokyo", "--full", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertEqual(Fake.calls, [])
        self.assertIn("wikivectors search: no option --full", err)
        self.assertIn('--full is for page: wikivectors page "Tokyo" --full', err)
        code, out, err = self.run_cli("page", "Tokyo", "-n", "3", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertIn('-n is for search: wikivectors search "Tokyo" -n 3', err)
        code, out, err = self.run_cli("answer", "who won", "--as-of", "2020-01-01", key="wv_live_x")
        self.assertIn('--as-of is for page', err)

    def test_unknown_option_lists_the_commands_options(self):
        code, out, err = self.run_cli("page", "--bogus", "Tokyo", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertIn("wikivectors page: no option --bogus.", err)
        self.assertIn("page options: --as-of AS_OF, --full, --json, --key KEY", err)
        self.assertIn("wikivectors page --help", err)
        self.assertNotIn("Did you mean", err)

    def test_missing_title_gives_an_example(self):
        for cmd, example in (("search", 'wikivectors search "who designed the Eiffel Tower"'),
                             ("answer", 'wikivectors answer "who designed the Eiffel Tower"'),
                             ("page", 'wikivectors page "Ada Lovelace"'),
                             ("facts", "wikivectors facts Tokyo"),
                             ("tables", 'wikivectors tables "List of tallest buildings"')):
            code, out, err = self.run_cli(cmd, key="wv_live_x")
            self.assertEqual(code, 2, cmd)
            self.assertNotIn("arguments are required", err)
            self.assertIn(f"wikivectors {cmd}: say ", err)
            self.assertIn(example, err)
        # Options but no words: same note.
        code, out, err = self.run_cli("search", "--limit", "3", key="wv_live_x")
        self.assertIn("wikivectors search: say what to look for", err)

    def test_bad_number_keeps_argparse_message_without_the_usage_block(self):
        code, out, err = self.run_cli("search", "-n", "abc", "Tokyo", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertIn("invalid int value: 'abc'", err)
        self.assertNotIn("usage:", err)
        self.assertIn("wikivectors search --help", err)

    def test_hint_leaves_out_flags_and_their_values(self):
        code, out, err = self.run_cli("serch", "Tokyo", "-n", "1", key="wv_live_x")
        self.assertEqual(code, 0, err)
        self.assertIn('Searched for "serch Tokyo"', err)
        self.assertIn('Did you mean: wikivectors search "Tokyo")', err)

    def test_plain_questions_get_no_did_you_mean(self):
        for q in ("who designed the Eiffel Tower", "Tokyo", "tablet computers", "facsimile machines"):
            code, out, err = self.run_cli(q, key="wv_live_x")
            self.assertEqual(code, 0, err)
            self.assertNotIn("Did you mean", err)
            self.assertNotIn("Searched for", err)

    def test_key_and_json_before_the_command_work(self):
        # `wikivectors --key X answer ...` used to fail: "invalid choice: 'X'".
        code, out, err = self.run_cli("--key", "wv_live_k", "answer", "who designed the Eiffel Tower")
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/answer")
        self.assertEqual(Fake.calls[-1]["auth"], "Bearer wv_live_k")
        code, out, err = self.run_cli("--key=wv_live_k", "--json", "search", "eiffel")
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["auth"], "Bearer wv_live_k")
        self.assertEqual(json.loads(out), [PASSAGE])
        # With no command word it is still a search.
        code, _, err = self.run_cli("--key", "wv_live_k", "who designed the Eiffel Tower")
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/search")
        self.assertEqual(Fake.calls[-1]["body"], {"query": "who designed the Eiffel Tower"})

    def test_key_with_no_value_says_so(self):
        code, _, err = self.run_cli("--key")
        self.assertEqual(code, 2)
        self.assertIn("--key", err)

    def test_words_join_into_one_query(self):
        self.run_cli("search", "eiffel", "tower", "designer", key="wv_live_x")
        self.assertEqual(Fake.calls[-1]["body"]["query"], "eiffel tower designer")

    def test_search_max_age_days(self):
        self.run_cli("search", "arsenal coach", "--max-age-days", "30", key="wv_live_x")
        self.assertEqual(Fake.calls[-1]["body"], {"query": "arsenal coach", "max_age_days": 30})

    def test_json_prints_the_raw_api_reply(self):
        code, out, _ = self.run_cli("search", "eiffel", "--json", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), [PASSAGE])

    def test_answer_prints_answer_detail_and_sources(self):
        code, out, _ = self.run_cli("answer", "who designed the Eiffel Tower", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/answer")
        self.assertTrue(out.startswith("Koechlin and Nouguier\n"))
        self.assertIn("They designed it [1].", out)
        self.assertIn("[1] Eiffel Tower › Origin", out)
        self.assertIn("oldid=11", out)

    def test_page_and_full(self):
        code, out, _ = self.run_cli("page", "Ada", "Lovelace", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertEqual(Fake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertIn("Ada Lovelace (English mathematician)", out)
        self.assertIn("Ada was a mathematician.", out)
        self.run_cli("page", "Ada Lovelace", "--full", key="wv_live_x")
        self.assertEqual(Fake.calls[-1]["body"], {"titles": ["Ada Lovelace"], "full": True})
        self.run_cli("page", "Joe Biden", "--as-of", "2020-06-01", key="wv_live_x")
        self.assertEqual(Fake.calls[-1]["body"], {"titles": ["Joe Biden"], "as_of": "2020-06-01"})

    def test_page_as_of_needs_a_key(self):
        code, _, err = self.run_cli("page", "Joe Biden", "--as-of", "2020-06-01")
        self.assertEqual(code, 2)
        self.assertIn("needs a key", err)
        self.assertIn("WIKIVECTORS_KEY", err)

    def test_check_single_multi_types_validation_and_json(self):
        code, out, err = self.run_cli("check", "Ada Lovelace was born in 1815", key="wv_live_x")
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/answer")
        self.assertEqual(Fake.calls[-1]["body"], {"checks": [{"question": "Ada Lovelace was born in 1815", "type": "yes_no"}]})
        self.assertIn("[1] True — Ada Lovelace was born in 1815", out)
        self.assertIn("Born in 1815 [1].", out)
        self.assertIn("Sources:", out)

        code, out, err = self.run_cli(
            "check", "Ada Lovelace was born in 1815", "The Eiffel Tower is in Lyon",
            key="wv_live_x",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(len(Fake.calls[-1]["body"]["checks"]), 2)
        self.assertIn("[1] True — Ada Lovelace was born in 1815", out)
        self.assertIn("[2] False — The Eiffel Tower is in Lyon", out)

        code, out, err = self.run_cli(
            "check", "-c", "Eiffel Tower completion year", "-c", "unknown fact",
            "--type", "number", key="wv_live_x",
        )
        self.assertEqual(code, 0, err)
        self.assertIn("[1] 1889 — Eiffel Tower completion year", out)
        self.assertIn("[2] No answer (Wikipedia does not state this.) — unknown fact", out)

        code, out, err = self.run_cli(
            "check", "Which city?", "--type", "choice", "--option", "Paris", "--option", "Lyon",
            key="wv_live_x",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["body"]["checks"][0]["options"], ["Paris", "Lyon"])
        self.assertIn("[1] Paris — Which city?", out)

        code, out, err = self.run_cli("check", "Which city?", "--type", "choice", "--option", "Paris", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertIn("at least 2 --option", err)

        args = ["check"] + [f"claim {i} test" for i in range(11)]
        code, _, err = self.run_cli(*args, key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertIn("at most 10", err)

        code, _, err = self.run_cli("check", key="wv_live_x")
        self.assertEqual(code, 2)

        code, out, _ = self.run_cli("check", "Ada Lovelace was born in 1815", "--json", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["answered"], 1)

    def test_identify_sure_ambiguous_nomatch_and_json(self):
        code, out, err = self.run_cli(
            "identify", "Michael Jordan", "--hint", "machine learning", "--kind", "person",
            key="wv_live_x",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/identify")
        self.assertEqual(Fake.calls[-1]["body"], {"name": "Michael Jordan", "hint": "machine learning", "kind": "person"})
        self.assertIn("Michael I. Jordan (American computer scientist and statistician) [sure]", out)
        self.assertIn("Wikidata: Q3308285", out)
        self.assertIn("Other candidates:", out)
        self.assertIn("Michael Jordan (American basketball player)", out)

        code, out, _ = self.run_cli("identify", "Michael Jordan", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertIn("[ambiguous]", out)

        code, out, _ = self.run_cli("identify", "NobodyHere", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertIn("NobodyHere: no match found.", out)

        code, out, _ = self.run_cli("identify", "Michael Jordan", "--json", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["match"]["title"], "Michael I. Jordan")

    def test_similar_by_title_passage_id_validation_and_json(self):
        code, out, err = self.run_cli("similar", "Lovelace", "-n", "3", key="wv_live_x")
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/similar")
        self.assertEqual(Fake.calls[-1]["body"], {"title": "Lovelace", "limit": 3})
        self.assertIn("Similar to Lovelace (redirected from Lovelace)", out)
        self.assertIn("[1] Eiffel Tower (Tower in Paris, France) › Origin", out)

        code, out, err = self.run_cli("similar", "--passage-id", "42", "-n", "2", key="wv_live_x")
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["body"], {"passage_id": 42, "limit": 2})

        code, _, err = self.run_cli("similar", "Ada Lovelace", "--passage-id", "42", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertIn("not both", err)

        code, _, err = self.run_cli("similar", key="wv_live_x")
        self.assertEqual(code, 2)

        code, out, _ = self.run_cli("similar", "Ada Lovelace", "--json", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["source"]["title"], "Ada Lovelace")

    def test_changes_no_args_filters_empty_and_json(self):
        code, out, err = self.run_cli("changes", key="wv_live_x")
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/changes")
        self.assertIn("[1] 2026 in spaceflight (edited) — 2026-12-15 14:22", out)
        self.assertIn("  + [March] The crewed test flight launched on March 14.", out)
        self.assertIn("  ~ [Summary] Orbital launch count reached 42.", out)
        self.assertIn("  - [Notes] Previously scheduled for February.", out)
        self.assertIn("  (+3 more paragraphs)", out)
        self.assertIn("[2] Ada Lovelace (moved, from Augusta Ada King) — 2026-12-15 12:00", out)
        self.assertIn("  (no paragraph text changed)", out)
        self.assertIn("Next page: --after 2298383", out)

        code, out, err = self.run_cli(
            "changes", "Ada Lovelace", "--page", "Tokyo", "--prefix", "2026 in ",
            "--pattern", "* in film", "--since", "2026-12-15", "--after", "100", "-n", "5",
            key="wv_live_x",
        )
        self.assertEqual(code, 0, err)
        p = Fake.calls[-1]["path"]
        self.assertIn("pages=Tokyo%7CAda+Lovelace", p)
        self.assertIn("prefix=2026+in+", p)
        self.assertIn("pattern=%2A+in+film", p)
        self.assertIn("since=2026-12-15", p)
        self.assertIn("after=100", p)
        self.assertIn("limit=5", p)

        code, out, _ = self.run_cli("changes", "--since", "empty", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertIn("No changes found.", out)

        code, out, _ = self.run_cli("changes", "--json", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["next_after"], 2298383)

    def test_new_commands_need_a_key(self):
        for argv in (
            ("check", "Ada Lovelace was born in 1815"),
            ("identify", "Michael Jordan"),
            ("similar", "Ada Lovelace"),
            ("changes",),
        ):
            code, _, err = self.run_cli(*argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("needs a key", err)
            self.assertIn("WIKIVECTORS_KEY", err)

    def test_facts_groups_sections(self):
        code, out, _ = self.run_cli("facts", "Tokyo", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/pages/Tokyo/facts")
        self.assertIn("Country: Japan\n", out)
        self.assertIn("Area\n  Total: 2,194 km2\n  Metro: 13,452 km2\n", out)
        self.assertIn("\nDemonym: Tokyoite\n", out)

    def test_facts_as_of(self):
        self.run_cli("facts", "Joe Biden", "--as-of", "2020-06-01", key="wv_live_x")
        self.assertEqual(Fake.calls[-1]["path"], "/v1/pages/Joe%20Biden/facts?as_of=2020-06-01")

    def test_tables_prints_each_table_as_columns(self):
        code, out, _ = self.run_cli("tables", "Tokyo", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/pages/Tokyo/tables")
        self.assertIn("[1] Municipalities in Tokyo › Municipalities\n", out)
        self.assertIn("Name | Population\nAdachi | 674,067\nArakawa | 213,648\nBunkyō | 223,389\n", out)
        self.assertIn("(3 of 1,500 rows)", out)
        self.assertIn("[2] Climate\nJan | 10\n", out)
        self.assertIn("oldid=33", out)

    def test_tables_rows_flag_caps_rows(self):
        code, out, _ = self.run_cli("tables", "Tokyo", "--rows", "1", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertIn("Adachi | 674,067\n", out)
        self.assertNotIn("Arakawa", out)
        self.assertIn("(1 of 1,500 rows)", out)
        self.assertIn("Jan | 10\n", out)

    def test_tables_table_flag_asks_for_one_table_and_keeps_its_number(self):
        code, out, _ = self.run_cli("tables", "Tokyo", "--table", "2", key="wv_live_x")
        self.assertEqual(code, 0)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/pages/Tokyo/tables?table=2")
        self.assertIn("[2] Climate\nJan | 10\n", out)

    def test_tables_csv_prints_csv_and_credit_on_stderr(self):
        code, out, err = self.run_cli("tables", "Tokyo", "--csv", key="wv_live_x")
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/pages/Tokyo/tables?table=1&format=csv")
        self.assertEqual(out, CSV_BODY)
        self.assertIn("oldid=33", err)

    def test_bad_key_exits_1_with_the_message(self):
        code, out, err = self.run_cli("search", "x", key="bad")
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("That API key is not valid.", err)

    def test_missing_page_exits_1_and_suggests_search(self):
        for key in ("wv_live_x", ""):
            if not key:
                Fake.keyless_reply = {"content": [{"type": "text", "text": "Nope: no such page."}], "isError": False,
                                      "structuredContent": {"pages": [{"query": "Nope", "found": False}]}}
            code, out, err = self.run_cli("page", "Nope", key=key)
            self.assertEqual(code, 1, key)
            self.assertEqual(out, "")
            self.assertIn("Nope: no such page.", err)
            self.assertIn('wikivectors search "Nope"', err)

    def test_missing_page_in_facts_and_tables_names_the_cli_command(self):
        for cmd in ("facts", "tables"):
            code, out, err = self.run_cli(cmd, "Nope", key="wv_live_x")
            self.assertEqual(code, 1, cmd)
            self.assertNotIn("/v1/", err)
            self.assertIn('wikivectors search "Nope"', err)

    def test_table_past_the_last_names_the_flag(self):
        code, _, err = self.run_cli("tables", "Tokyo", "--table", "99", key="wv_live_x")
        self.assertEqual(code, 1)
        self.assertIn("Tokyo has 4 tables. Ask for --table 1 to --table 4", err)
        self.assertNotIn("table=", err)

    def test_key_flag_beats_env(self):
        self.run_cli("search", "x", "--key", "wv_live_flag", key="wv_live_env")
        self.assertEqual(Fake.calls[-1]["auth"], "Bearer wv_live_flag")

    # --- no key: the keyless try path -----------------------------------

    def test_search_without_key_uses_keyless_mcp(self):
        code, out, err = self.run_cli("search", "who designed the Eiffel Tower", "-n", "3")
        self.assertEqual(code, 0, err)
        c = Fake.calls[-1]
        self.assertEqual(c["path"], "/mcp")
        self.assertIsNone(c["auth"])
        self.assertEqual(c["keyless"], "1")
        self.assertIn("wikivectors-python/", c["ua"])
        self.assertEqual(c["body"]["method"], "tools/call")
        self.assertEqual(c["body"]["params"], {"name": "search_wikipedia",
                                               "arguments": {"query": "who designed the Eiffel Tower", "limit": 3}})
        self.assertIn("[1] Eiffel Tower (Tower in Paris, France) › Origin", out)
        self.assertIn("No key", err)
        self.assertIn("https://wikivectors.com/account", err)

    def test_page_without_key_uses_keyless_mcp(self):
        code, out, _ = self.run_cli("page", "Ada Lovelace")
        self.assertEqual(code, 0)
        self.assertEqual(Fake.calls[-1]["body"]["params"], {"name": "get_pages", "arguments": {"titles": ["Ada Lovelace"]}})
        self.assertIn("Ada was a mathematician.", out)

    def test_answer_and_facts_need_a_key(self):
        for cmd in ("answer", "facts", "tables"):
            code, out, err = self.run_cli(cmd, "Tokyo")
            self.assertEqual(code, 2, cmd)
            self.assertIn("needs a key", err)
            self.assertIn("WIKIVECTORS_KEY", err)
        self.assertEqual(Fake.calls, [])

    def test_full_needs_a_key(self):
        code, _, err = self.run_cli("page", "Ada Lovelace", "--full")
        self.assertEqual(code, 2)
        self.assertIn("needs a key", err)

    def test_keyless_limit_message_is_shown(self):
        Fake.keyless_reply = {"content": [{"type": "text", "text": "That's all the free tries for now (500 an hour without a key)."}],
                              "isError": True}
        code, out, err = self.run_cli("search", "x")
        self.assertEqual(code, 1)
        self.assertIn("free tries", err)

    # --- misc -----------------------------------------------------------

    def test_version(self):
        code, out, _ = self.run_cli("--version")
        self.assertEqual(code, 0)
        self.assertIn(wikivectors.__version__, out)

    def test_no_args_prints_help(self):
        code, out, err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("wikivectors search", out + err)

    def test_multi_query_search_via_repeated_q_flag(self):
        code, out, err = self.run_cli("search", "-q", "Tokyo", "-q", "Paris", "-n", "2", key="wv_live_x")
        self.assertEqual(code, 0, err)
        self.assertEqual(len(Fake.calls), 2)
        self.assertEqual({c["body"]["query"] for c in Fake.calls}, {"Tokyo", "Paris"})
        self.assertTrue(all(c["body"]["limit"] == 2 for c in Fake.calls))
        i1 = out.index("## Tokyo")
        i2 = out.index("## Paris")
        self.assertLess(i1, i2)
        self.assertNotIn("\x1b[", out)

    def test_multi_query_search_via_quoted_phrases_and_json(self):
        code, out, err = self.run_cli("search", "who designed the Eiffel Tower", "when was Ada Lovelace born", "--json", key="wv_live_x")
        self.assertEqual(code, 0, err)
        self.assertEqual(len(Fake.calls), 2)
        data = json.loads(out)
        self.assertEqual([d["query"] for d in data], ["who designed the Eiffel Tower", "when was Ada Lovelace born"])
        self.assertEqual(len(data[0]["results"]), 1)

    def test_multi_query_search_rejects_over_five_queries(self):
        code, out, err = self.run_cli("search", "-q", "a", "-q", "b", "-q", "c", "-q", "d", "-q", "e", "-q", "f", key="wv_live_x")
        self.assertEqual(code, 2)
        self.assertEqual(Fake.calls, [])
        self.assertIn("at most 5", err)

    def test_quiet_suppresses_stderr_no_key_note(self):
        code, out, err = self.run_cli("search", "who designed the Eiffel Tower", "--quiet")
        self.assertEqual(code, 0, err)
        self.assertIn("[1] Eiffel Tower", out)
        self.assertEqual(err, "")

    def test_cli_accepts_wikivectors_api_key_fallback_and_cleans_quotes(self):
        code, out, err = self.run_cli(
            "search", "who designed the Eiffel Tower", "-n", "1",
            extra_env={"WIKIVECTORS_API_KEY": '  "Bearer wv_live_alias"  '},
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/search")
        self.assertEqual(Fake.calls[-1]["auth"], "Bearer wv_live_alias")

        code, out, err = self.run_cli(
            "answer", "who designed the Eiffel Tower",
            extra_env={"WIKIVECTORS_API_KEY": "wv_live_alias"},
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["path"], "/v1/answer")
        self.assertEqual(Fake.calls[-1]["auth"], "Bearer wv_live_alias")

        code, out, err = self.run_cli(
            "search", "who designed the Eiffel Tower",
            extra_env={"WIKIVECTORS_KEY": "wv_live_primary", "WIKIVECTORS_API_KEY": "wv_live_alias"},
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(Fake.calls[-1]["auth"], "Bearer wv_live_primary")


if __name__ == "__main__":
    unittest.main()
