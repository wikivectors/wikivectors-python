"""Tests for wikivectors.tools (OpenAI, Anthropic, and plain-function agent tools).

Runs against a local fake HTTP server with zero extra dependencies.
"""

import inspect
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from wikivectors import WikiVectors
from wikivectors.tools import TOOL_NAMES, WikiVectorsTools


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


class FakeAPI(BaseHTTPRequestHandler):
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
        FakeAPI.calls.append({
            "method": self.command,
            "path": u.path,
            "query": {k: v[0] for k, v in parse_qs(u.query).items()},
            "body": body,
        })
        return u.path

    def do_GET(self):
        path = self._record()
        if path.endswith("/facts"):
            self._reply(200, {
                "found": True,
                "title": "Ada Lovelace",
                "description": "English mathematician",
                "status": "ok",
                "url": "https://en.wikipedia.org/wiki/Ada_Lovelace",
                "permalink": "https://en.wikipedia.org/w/index.php?oldid=99",
                "revision_id": 99,
                "revised_at": "2026-12-01T00:00:00Z",
                "infobox": {
                    "type": "person",
                    "name": "Ada Lovelace",
                    "facts": [
                        {"section": "", "label": "Born", "value": "10 December 1815", "date": "1815-12-10"},
                    ],
                },
            })
        else:
            self._reply(404, {"error": {"code": "not_found", "message": "no", "request_id": "r1"}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        path = self._record(body)
        if path == "/v1/search":
            self._reply(200, {"results": [PASSAGE]})
        elif path == "/v1/pages":
            self._reply(200, {
                "pages": [
                    {
                        "query": t,
                        "found": t != "Missing Page",
                        "title": t if t != "Missing Page" else "",
                        "description": "Short desc" if t != "Missing Page" else "",
                        "text": "Opening text." if t != "Missing Page" else "",
                        "url": "https://en.wikipedia.org/wiki/Ada_Lovelace" if t != "Missing Page" else "",
                        "permalink": "https://en.wikipedia.org/w/index.php?oldid=99" if t != "Missing Page" else "",
                        "revision_id": 99 if t != "Missing Page" else 0,
                        "reason": "No page named Missing Page." if t == "Missing Page" else "",
                    }
                    for t in body["titles"]
                ]
            })
        elif path == "/v1/answer" and "checks" in body:
            self._reply(200, {
                "answered": len(body["checks"]),
                "checks": [
                    {
                        "name": c.get("name", f"check_{i + 1}"),
                        "question": c["question"],
                        "type": c.get("type", body.get("type", "text")),
                        "answered": True,
                        "value": True if c.get("type", body.get("type")) == "yes_no" else "Spain",
                        "answer": "Yes" if c.get("type", body.get("type")) == "yes_no" else "Spain",
                        "detail": "Spain won [1].",
                        "sources": [{**PASSAGE, "ref": 1}],
                    }
                    for i, c in enumerate(body["checks"])
                ],
            })
        elif path == "/v1/answer":
            self._reply(200, {
                "answered": True,
                "answer": "Spain",
                "detail": "Spain won the 2026 FIFA World Cup [1].",
                "sources": [PASSAGE],
            })
        else:
            self._reply(404, {"error": {"code": "not_found", "message": "no", "request_id": "r1"}})


class ToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), FakeAPI)
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        FakeAPI.calls.clear()
        self.wv = WikiVectors(api_key="wv_test_123", base_url=self.base)

    def test_tool_names_and_only_filter(self):
        self.assertEqual(
            TOOL_NAMES,
            (
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ),
        )
        t = WikiVectorsTools(client=self.wv)
        self.assertEqual(t.names, TOOL_NAMES)

        sub = WikiVectorsTools(client=self.wv, only=["answer_wikipedia_question", "search_wikipedia"])
        self.assertEqual(sub.names, ("answer_wikipedia_question", "search_wikipedia"))
        self.assertEqual([x["function"]["name"] for x in sub.openai_chat()], ["answer_wikipedia_question", "search_wikipedia"])
        self.assertEqual([x["name"] for x in sub.openai_responses()], ["answer_wikipedia_question", "search_wikipedia"])
        self.assertEqual([x["name"] for x in sub.anthropic()], ["answer_wikipedia_question", "search_wikipedia"])
        self.assertEqual(
            [x["name"] for x in sub.gemini()[0]["functionDeclarations"]],
            ["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([fn.__name__ for fn in sub.functions()], ["answer_wikipedia_question", "search_wikipedia"])

        empty = WikiVectorsTools(client=self.wv, only=[])
        self.assertEqual(empty.gemini(), [])

    def test_unknown_tool_and_bad_option_hints(self):
        with self.assertRaises(ValueError) as ctx:
            WikiVectorsTools(client=self.wv, only=["search_wikipedia", "bogus"])
        self.assertIn("bogus", str(ctx.exception))
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx2:
            WikiVectorsTools(client=self.wv, k=3)
        self.assertIn("limit=", str(ctx2.exception))

    def test_openai_chat_schema_shape(self):
        t = WikiVectorsTools(client=self.wv, limit=3)
        schemas = t.openai_chat()
        self.assertEqual(len(schemas), 5)
        for item in schemas:
            self.assertEqual(item["type"], "function")
            fn = item["function"]
            self.assertIn(fn["name"], TOOL_NAMES)
            self.assertTrue(fn["description"])
            params = fn["parameters"]
            self.assertEqual(params["type"], "object")
            self.assertIn("properties", params)
            self.assertIn("required", params)
            self.assertFalse(params["additionalProperties"])
        search_schema = schemas[0]["function"]["parameters"]
        self.assertIn("default 3", search_schema["properties"]["limit"]["description"])
        # Mutating returned schema does not corrupt subsequent calls.
        schemas[0]["function"]["parameters"]["required"].append("mutated")
        self.assertEqual(t.openai_chat()[0]["function"]["parameters"]["required"], ["query"])

    def test_openai_responses_and_anthropic_schema_shapes(self):
        t = WikiVectorsTools(client=self.wv)
        resp = t.openai_responses()
        anth = t.anthropic()
        self.assertEqual(len(resp), 5)
        self.assertEqual(len(anth), 5)
        for r, a in zip(resp, anth):
            self.assertEqual(r["type"], "function")
            self.assertEqual(r["name"], a["name"])
            self.assertEqual(r["description"], a["description"])
            self.assertEqual(r["parameters"], a["input_schema"])
            self.assertNotIn("function", r)
            self.assertNotIn("type", a)

    def test_gemini_schema_shape_and_deep_copy(self):
        t = WikiVectorsTools(client=self.wv, limit=3)
        gem = t.gemini()
        self.assertEqual(len(gem), 1)
        decls = gem[0]["functionDeclarations"]
        self.assertEqual(len(decls), 5)
        for decl, resp in zip(decls, t.openai_responses()):
            self.assertEqual(decl["name"], resp["name"])
            self.assertEqual(decl["description"], resp["description"])
            self.assertEqual(decl["parametersJsonSchema"], resp["parameters"])
            self.assertNotIn("parameters", decl)
        self.assertIn("default 3", decls[0]["parametersJsonSchema"]["properties"]["limit"]["description"])
        decls[0]["parametersJsonSchema"]["required"].append("mutated")
        self.assertEqual(t.gemini()[0]["functionDeclarations"][0]["parametersJsonSchema"]["required"], ["query"])

    def test_call_all_five_tools_dict_and_json_string(self):
        t = WikiVectorsTools(client=self.wv, limit=3)

        # 1. search_wikipedia (JSON string, default limit)
        res = t.call("search_wikipedia", '{"query": "2026 FIFA World Cup"}')
        self.assertEqual(FakeAPI.calls[-1]["body"], {"query": "2026 FIFA World Cup", "limit": 3})
        self.assertEqual(res["results"][0]["title"], "2026 FIFA World Cup")
        self.assertIn("CC BY-SA 4.0", res["license"])

        # limit clamping (1..10)
        t.call("search_wikipedia", {"query": "x", "limit": 50})
        self.assertEqual(FakeAPI.calls[-1]["body"]["limit"], 10)

        # 2. get_wikipedia_pages
        res = t.call("get_wikipedia_pages", {"titles": ["Ada Lovelace", "Missing Page"]})
        self.assertEqual(FakeAPI.calls[-1]["path"], "/v1/pages")
        self.assertTrue(res["pages"][0]["found"])
        self.assertFalse(res["pages"][1]["found"])

        # 3. answer_wikipedia_question
        res = t.call("answer_wikipedia_question", '{"question": "Who won the 2026 FIFA World Cup?"}')
        self.assertEqual(FakeAPI.calls[-1]["path"], "/v1/answer")
        self.assertTrue(res["answered"])
        self.assertEqual(res["answer"], "Spain")

        # 4. check_wikipedia_claims
        res = t.call(
            "check_wikipedia_claims",
            {
                "checks": [{"name": "spain", "question": "Spain won the 2026 FIFA World Cup."}],
                "type": "yes_no",
            },
        )
        self.assertEqual(FakeAPI.calls[-1]["body"]["checks"][0]["type"], "yes_no")
        self.assertEqual(res["checks"][0]["value"], True)

        # 5. get_wikipedia_page_facts (with as_of)
        res = t.call("get_wikipedia_page_facts", {"title": "Ada Lovelace", "as_of": "2020-06-01"})
        self.assertEqual(FakeAPI.calls[-1]["query"].get("as_of"), "2020-06-01")
        self.assertEqual(res["infobox"]["facts"][0]["date"], "1815-12-10")

    def test_call_json_returns_valid_json_string(self):
        t = WikiVectorsTools(client=self.wv)
        raw = t.call_json("answer_wikipedia_question", '{"question": "Who won?"}')
        self.assertIsInstance(raw, str)
        parsed = json.loads(raw)
        self.assertEqual(parsed["answer"], "Spain")
        self.assertIn("CC BY-SA 4.0", parsed["license"])

    def test_call_validation_errors(self):
        t = WikiVectorsTools(client=self.wv, only=["search_wikipedia"])

        with self.assertRaises(ValueError) as ctx:
            t.call("get_wikipedia_pages", {"titles": ["Ada Lovelace"]})
        self.assertIn("not enabled", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            t.call("nope", {})
        self.assertIn("unknown tool", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            t.call("search_wikipedia", "{bad json")
        self.assertIn("invalid JSON", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            t.call("search_wikipedia", "[1, 2]")
        self.assertIn("JSON object", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            t.call("search_wikipedia", {})
        self.assertIn("query", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            t.call("search_wikipedia", {"query": "x", "bogus": 1})
        self.assertIn("bogus", str(ctx.exception))

    def test_plain_functions_signatures_docstrings_and_execution(self):
        t = WikiVectorsTools(client=self.wv, limit=4)
        fns = {fn.__name__: fn for fn in t.functions()}
        self.assertEqual(tuple(fns.keys()), TOOL_NAMES)

        for name, fn in fns.items():
            self.assertTrue(fn.__doc__ and len(fn.__doc__.strip()) > 20, f"{name} missing docstring")
            sig = inspect.signature(fn)
            self.assertNotEqual(sig.return_annotation, inspect.Signature.empty, f"{name} missing return annotation")
            for pname, param in sig.parameters.items():
                self.assertNotEqual(param.annotation, inspect.Signature.empty, f"{name}.{pname} missing annotation")

        res = fns["search_wikipedia"]("2026 FIFA World Cup")
        self.assertEqual(FakeAPI.calls[-1]["body"], {"query": "2026 FIFA World Cup", "limit": 4})
        self.assertEqual(res["results"][0]["title"], "2026 FIFA World Cup")

        res_p = fns["get_wikipedia_pages"](["Ada Lovelace"])
        self.assertTrue(res_p["pages"][0]["found"])

        res_a = fns["answer_wikipedia_question"]("Who won?")
        self.assertEqual(res_a["answer"], "Spain")

        res_c = fns["check_wikipedia_claims"]([{"question": "Spain won?"}], type="yes_no")
        self.assertEqual(res_c["checks"][0]["value"], True)

        res_f = fns["get_wikipedia_page_facts"]("Ada Lovelace", as_of="2020-06-01")
        self.assertEqual(res_f["title"], "Ada Lovelace")


if __name__ == "__main__":
    unittest.main()
