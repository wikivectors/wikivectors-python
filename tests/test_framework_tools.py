"""Tests for LangChain, LlamaIndex, CrewAI, OpenAI Agents SDK, smolagents, Pydantic AI, Google ADK, AWS Strands Agents, Agno, Microsoft Agent Framework, AutoGen, Haystack, DSPy, LiveKit Agents, Pipecat, Claude Agent SDK, and CAMEL-AI integrations.

Runs against a local fake HTTP server. Framework tests skip cleanly when
langchain-core, llama-index-core, crewai, openai-agents, smolagents,
pydantic-ai-slim, google-adk, strands-agents, agno, agent-framework-core, autogen-core, haystack-ai, dspy, livekit-agents, pipecat-ai, claude-agent-sdk, or camel-ai is not installed, while shared helper tests always run.
"""

import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from wikivectors import WikiVectors

try:
    import langchain_core  # noqa: F401
    HAVE_LC = True
except ImportError:
    HAVE_LC = False

try:
    import llama_index.core  # noqa: F401
    HAVE_LI = True
except ImportError:
    HAVE_LI = False

try:
    import crewai  # noqa: F401
    HAVE_CREWAI = True
except ImportError:
    HAVE_CREWAI = False

try:
    import agents  # noqa: F401
    HAVE_OPENAI_AGENTS = True
except ImportError:
    HAVE_OPENAI_AGENTS = False

try:
    import smolagents  # noqa: F401
    HAVE_SMOLAGENTS = True
except ImportError:
    HAVE_SMOLAGENTS = False

try:
    import pydantic_ai  # noqa: F401
    HAVE_PYDANTIC_AI = True
except ImportError:
    HAVE_PYDANTIC_AI = False

try:
    import google.adk  # noqa: F401
    HAVE_GOOGLE_ADK = True
except ImportError:
    HAVE_GOOGLE_ADK = False

try:
    import strands  # noqa: F401
    HAVE_STRANDS = True
except ImportError:
    HAVE_STRANDS = False

try:
    import agno  # noqa: F401
    HAVE_AGNO = True
except ImportError:
    HAVE_AGNO = False

try:
    import agent_framework  # noqa: F401
    HAVE_AGENT_FRAMEWORK = True
except ImportError:
    HAVE_AGENT_FRAMEWORK = False

try:
    import autogen_core  # noqa: F401
    HAVE_AUTOGEN = True
except ImportError:
    HAVE_AUTOGEN = False

try:
    import autogen_agentchat  # noqa: F401
    HAVE_AUTOGEN_AGENTCHAT = True
except ImportError:
    HAVE_AUTOGEN_AGENTCHAT = False

try:
    import haystack  # noqa: F401
    HAVE_HAYSTACK = True
except ImportError:
    HAVE_HAYSTACK = False

try:
    import dspy  # noqa: F401
    HAVE_DSPY = True
except ImportError:
    HAVE_DSPY = False

try:
    import livekit.agents  # noqa: F401
    HAVE_LIVEKIT = True
except ImportError:
    HAVE_LIVEKIT = False

try:
    import pipecat  # noqa: F401
    HAVE_PIPECAT = True
except ImportError:
    HAVE_PIPECAT = False

try:
    import claude_agent_sdk  # noqa: F401
    HAVE_CLAUDE_AGENT_SDK = True
except ImportError:
    HAVE_CLAUDE_AGENT_SDK = False

try:
    from camel.toolkits import BaseToolkit, FunctionTool  # noqa: F401
    HAVE_CAMEL = True
except ImportError:
    HAVE_CAMEL = False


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


class ToolFake(BaseHTTPRequestHandler):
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
        ToolFake.calls.append({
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
                        "type": c.get("type", "text"),
                        "answered": True,
                        "value": False if "alive" in c["question"].lower() else 1815,
                        "answer": "No" if "alive" in c["question"].lower() else "1815",
                        "detail": "Died in 1852 [1]." if "alive" in c["question"].lower() else "Born 1815 [1].",
                        "no_answer_reason": None,
                        "sources": [dict(PASSAGE, ref=1)],
                    }
                    for i, c in enumerate(body["checks"])
                ],
                "searches_charged": 5 * len(body["checks"]),
                "mode": "hybrid",
                "index_synced_at": None,
                "request_id": "r3",
            })
        elif path == "/v1/answer":
            if "unknown" in body["query"]:
                self._reply(200, {"answered": False, "answer": None, "sources": []})
            else:
                self._reply(200, {"answered": True, "answer": "Spain", "detail": "Spain won [1].", "sources": [PASSAGE]})
        else:
            self._reply(404, {"error": {"code": "not_found", "message": "no", "request_id": "r1"}})


class SharedToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()
        self.wv = WikiVectors(api_key="wv_live_test", base_url=self.base)

    def test_shared_runners_keep_falsy_values_and_clamp_limits(self):
        from wikivectors._tools import run_answer, run_checks, run_facts, run_pages, run_search

        s = run_search(self.wv, "who won", limit=50)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 10})
        self.assertEqual(s["results"][0]["section"], "Final")
        self.assertIn("CC BY-SA 4.0", s["license"])

        p = run_pages(self.wv, ["Ada Lovelace", "Missing Page"])
        self.assertTrue(p["pages"][0]["found"])
        self.assertFalse(p["pages"][1]["found"])
        self.assertEqual(p["pages"][1]["reason"], "No page named Missing Page.")

        a = run_answer(self.wv, "unknown thing")
        self.assertFalse(a["answered"])
        self.assertIsNone(a["answer"])

        ch = run_checks(self.wv, [{"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"}])
        self.assertFalse(ch["checks"][0]["value"])
        self.assertTrue(ch["checks"][0]["answered"])
        self.assertEqual(ch["checks"][0]["sources"][0]["ref"], 1)

        # Pydantic model_dump() leaves omitted optional fields as None; default type must still apply.
        run_checks(
            self.wv,
            [{"name": None, "question": "Is Ada Lovelace alive?", "type": None, "options": None}],
            type="yes_no",
        )
        self.assertEqual(
            ToolFake.calls[-1]["body"],
            {"checks": [{"question": "Is Ada Lovelace alive?", "type": "yes_no"}]},
        )

        f = run_facts(self.wv, "Ada Lovelace", as_of="2020-06-01")
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["facts"][0]["label"], "Born")


class LangChainToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    @unittest.skipUnless(HAVE_LC, "langchain-core not installed")
    def test_wikivectors_tools_returns_five_basetools_and_runs_each(self):
        from langchain_core.tools import BaseTool
        from wikivectors.langchain import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        self.assertEqual(
            [t.name for t in tools],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        for t in tools:
            self.assertIsInstance(t, BaseTool)
            self.assertTrue(t.description)
            schema = t.args_schema.model_json_schema()
            self.assertIn("properties", schema)

        by_name = {t.name: t for t in tools}

        s = by_name["search_wikipedia"].invoke({"query": "who won"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])

        p = by_name["get_wikipedia_pages"].invoke({"titles": ["Ada Lovelace"]})
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = by_name["answer_wikipedia_question"].invoke({"question": "Who won?"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = by_name["check_wikipedia_claims"].invoke({
            "checks": [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        })
        self.assertEqual(len(ToolFake.calls[-1]["body"]["checks"]), 2)
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = by_name["get_wikipedia_page_facts"].invoke({"title": "Ada Lovelace", "as_of": "2020-06-01"})
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_LC, "langchain-core not installed")
    def test_only_filter_and_unknown_tool_error(self):
        from wikivectors.langchain import wikivectors_tools

        subset = wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["answer_wikipedia_question", "search_wikipedia"])
        self.assertEqual([t.name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

    @unittest.skipUnless(HAVE_LC, "langchain-core not installed")
    def test_option_hint_on_factory(self):
        from wikivectors.langchain import wikivectors_tools

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))


class LlamaIndexToolSpecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    @unittest.skipUnless(HAVE_LI, "llama-index-core not installed")
    def test_tool_spec_builds_function_tools_and_runs_each(self):
        from llama_index.core.tools import FunctionTool
        from wikivectors.llamaindex import WikiVectorsToolSpec

        spec = WikiVectorsToolSpec(api_key="wv_live_test", base_url=self.base, limit=3)
        tools = spec.to_tool_list()
        self.assertEqual(
            [t.metadata.name for t in tools],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        for t in tools:
            self.assertIsInstance(t, FunctionTool)
            self.assertTrue(t.metadata.description)
            self.assertIsNotNone(t.metadata.fn_schema)

        by_name = {t.metadata.name: t for t in tools}

        s = by_name["search_wikipedia"].call(query="who won").raw_output
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")

        p = by_name["get_wikipedia_pages"].call(titles=["Ada Lovelace"]).raw_output
        self.assertTrue(p["pages"][0]["found"])

        a = by_name["answer_wikipedia_question"].call(question="Who won?").raw_output
        self.assertEqual(a["answer"], "Spain")

        ch = by_name["check_wikipedia_claims"].call(
            checks=[{"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"}],
        ).raw_output
        self.assertFalse(ch["checks"][0]["value"])

        f = by_name["get_wikipedia_page_facts"].call(title="Ada Lovelace", as_of="2020-06-01").raw_output
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["facts"][0]["value"], "10 December 1815")

    @unittest.skipUnless(HAVE_LI, "llama-index-core not installed")
    def test_tool_spec_subset_and_option_hint(self):
        from wikivectors.llamaindex import WikiVectorsToolSpec

        spec = WikiVectorsToolSpec(api_key="wv_live_test", base_url=self.base)
        tools = spec.to_tool_list(spec_functions=["search_wikipedia", "answer_wikipedia_question"])
        self.assertEqual([t.metadata.name for t in tools], ["search_wikipedia", "answer_wikipedia_question"])

        with self.assertRaises(TypeError) as ctx:
            WikiVectorsToolSpec(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))


class CrewAIToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    @unittest.skipUnless(HAVE_CREWAI, "crewai not installed")
    def test_wikivectors_tools_returns_five_basetools_and_runs_each(self):
        from crewai.tools import BaseTool
        from wikivectors.crewai import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        self.assertEqual(
            [t.name for t in tools],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        for t in tools:
            self.assertIsInstance(t, BaseTool)
            self.assertTrue(t.description)
            schema = t.args_schema.model_json_schema()
            self.assertIn("properties", schema)
            st = t.to_structured_tool()
            self.assertEqual(st.name, t.name)

        by_name = {t.name: t for t in tools}

        s_raw = by_name["search_wikipedia"].run(query="who won")
        self.assertIsInstance(s_raw, str)
        s = json.loads(s_raw)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        p = json.loads(by_name["get_wikipedia_pages"].run(titles=["Ada Lovelace"]))
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = json.loads(by_name["answer_wikipedia_question"].run(question="Who won?"))
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = json.loads(by_name["check_wikipedia_claims"].run(
            checks=[
                {"name": "alive", "question": "Is Ada Lovelace alive?"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
            type="yes_no",
        ))
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = json.loads(by_name["get_wikipedia_page_facts"].run(title="Ada Lovelace", as_of="2020-06-01"))
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_CREWAI, "crewai not installed")
    def test_only_filter_unknown_tool_direct_class_and_option_hint(self):
        from wikivectors.crewai import WikiVectorsSearchTool, wikivectors_tools

        subset = wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["answer_wikipedia_question", "search_wikipedia"])
        self.assertEqual([t.name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        direct = WikiVectorsSearchTool(api_key="wv_live_test", base_url=self.base, limit=2)
        out = json.loads(direct.run(query="Ada Lovelace"))
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(out["results"][0]["title"], "2026 FIFA World Cup")


class OpenAIAgentsToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    def _invoke(self, tool, args):
        from agents.tool_context import ToolContext
        from agents.usage import Usage

        payload = json.dumps(args)
        ctx = ToolContext(
            context=None,
            usage=Usage(),
            tool_name=tool.name,
            tool_call_id="call_test_1",
            tool_arguments=payload,
        )
        return asyncio.run(tool.on_invoke_tool(ctx, payload))

    @unittest.skipUnless(HAVE_OPENAI_AGENTS, "openai-agents not installed")
    def test_wikivectors_tools_returns_five_strict_function_tools_and_runs_each(self):
        from agents import Agent, FunctionTool
        from wikivectors.openai_agents import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        self.assertEqual(
            [t.name for t in tools],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        for t in tools:
            self.assertIsInstance(t, FunctionTool)
            self.assertTrue(t.description)
            self.assertTrue(t.strict_json_schema)
            self.assertIs(t.params_json_schema.get("additionalProperties"), False)
            self.assertIn("properties", t.params_json_schema)
            for prop in t.params_json_schema["properties"].values():
                self.assertTrue(prop.get("description"), f"{t.name} missing parameter description")

        # An actual OpenAI Agents SDK Agent accepts all 5 tools cleanly.
        agent = Agent(name="Wikipedia Researcher", instructions="Use Wikipedia tools.", tools=tools)
        self.assertEqual(len(agent.tools), 5)

        by_name = {t.name: t for t in tools}

        s_raw = self._invoke(by_name["search_wikipedia"], {"query": "who won", "limit": None})
        self.assertIsInstance(s_raw, str)
        s = json.loads(s_raw)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        self._invoke(by_name["search_wikipedia"], {"query": "who won", "limit": 2})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})

        p = json.loads(self._invoke(by_name["get_wikipedia_pages"], {"titles": ["Ada Lovelace"]}))
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = json.loads(self._invoke(by_name["answer_wikipedia_question"], {"question": "Who won?"}))
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = json.loads(self._invoke(by_name["check_wikipedia_claims"], {
            "checks": [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": None, "options": None},
                {"name": "born", "question": "Year born?", "type": "number", "options": None},
            ],
            "type": "yes_no",
        }))
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = json.loads(self._invoke(by_name["get_wikipedia_page_facts"], {"title": "Ada Lovelace", "as_of": "2020-06-01"}))
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_OPENAI_AGENTS, "openai-agents not installed")
    def test_only_filter_unknown_tool_single_builders_and_option_hint(self):
        from wikivectors.openai_agents import search_wikipedia_tool, wikivectors_tools

        subset = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([t.name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        out = json.loads(self._invoke(single, {"query": "Ada Lovelace", "limit": None}))
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(out["results"][0]["title"], "2026 FIFA World Cup")


class SmolagentsToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    @unittest.skipUnless(HAVE_SMOLAGENTS, "smolagents not installed")
    def test_wikivectors_tools_returns_five_validated_tools_and_runs_each(self):
        from smolagents import Tool
        from wikivectors.smolagents import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        self.assertEqual(
            [t.name for t in tools],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        for t in tools:
            self.assertIsInstance(t, Tool)
            self.assertTrue(t.description)
            self.assertEqual(t.output_type, "string")
            t.validate_arguments()

        by_name = {t.name: t for t in tools}

        s_raw = by_name["search_wikipedia"](query="who won")
        self.assertIsInstance(s_raw, str)
        s = json.loads(s_raw)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        by_name["search_wikipedia"](query="who won", limit=2)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})

        p = json.loads(by_name["get_wikipedia_pages"](titles=["Ada Lovelace"]))
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = json.loads(by_name["answer_wikipedia_question"](question="Who won?"))
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = json.loads(by_name["check_wikipedia_claims"](
            checks=[
                {"name": "alive", "question": "Is Ada Lovelace alive?"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
            type="yes_no",
        ))
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = json.loads(by_name["get_wikipedia_page_facts"](title="Ada Lovelace", as_of="2020-06-01"))
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_SMOLAGENTS, "smolagents not installed")
    def test_only_filter_unknown_tool_direct_class_and_option_hint(self):
        from wikivectors.smolagents import WikiVectorsSearchTool, wikivectors_tools

        subset = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([t.name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        direct = WikiVectorsSearchTool(api_key="wv_live_test", base_url=self.base, limit=2)
        out = json.loads(direct(query="Ada Lovelace"))
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(out["results"][0]["title"], "2026 FIFA World Cup")


class PydanticAIToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    def _invoke(self, tool, args):
        return asyncio.run(tool.function(**args))

    @unittest.skipUnless(HAVE_PYDANTIC_AI, "pydantic-ai-slim not installed")
    def test_wikivectors_tools_returns_five_tools_and_runs_each(self):
        from pydantic_ai import Agent, Tool
        from pydantic_ai.models.test import TestModel
        from wikivectors.pydantic_ai import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        self.assertEqual(
            [t.name for t in tools],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        for t in tools:
            self.assertIsInstance(t, Tool)
            self.assertFalse(t.takes_ctx)
            self.assertTrue(t.description)
            schema = t.function_schema.json_schema
            self.assertIs(schema.get("additionalProperties"), False)
            self.assertIn("properties", schema)
            for prop in schema["properties"].values():
                self.assertTrue(prop.get("description"), f"{t.name} missing parameter description")

        # An actual Pydantic AI Agent accepts all 5 tools and runs them end-to-end via TestModel.
        agent = Agent(TestModel(call_tools=["search_wikipedia"]), tools=tools)
        res = agent.run_sync("Who won?")
        self.assertIn("2026 FIFA World Cup", res.output)

        by_name = {t.name: t for t in tools}

        s = self._invoke(by_name["search_wikipedia"], {"query": "who won"})
        self.assertIsInstance(s, dict)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        self._invoke(by_name["search_wikipedia"], {"query": "who won", "limit": 2})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})

        p = self._invoke(by_name["get_wikipedia_pages"], {"titles": ["Ada Lovelace"]})
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = self._invoke(by_name["answer_wikipedia_question"], {"question": "Who won?"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        from wikivectors.pydantic_ai import _CheckItem

        ch = self._invoke(
            by_name["check_wikipedia_claims"],
            {
                "checks": [
                    _CheckItem(name="alive", question="Is Ada Lovelace alive?"),
                    _CheckItem(name="born", question="Year born?", type="number"),
                ],
                "type": "yes_no",
            },
        )
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = self._invoke(by_name["get_wikipedia_page_facts"], {"title": "Ada Lovelace", "as_of": "2020-06-01"})
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_PYDANTIC_AI, "pydantic-ai-slim not installed")
    def test_toolset_only_filter_single_builders_and_option_hint(self):
        from pydantic_ai import Agent, FunctionToolset
        from pydantic_ai.models.test import TestModel
        from wikivectors.pydantic_ai import (
            search_wikipedia_tool,
            wikivectors_tools,
            wikivectors_toolset,
        )

        ts = wikivectors_toolset(api_key="wv_live_test", base_url=self.base, limit=4)
        self.assertIsInstance(ts, FunctionToolset)
        self.assertEqual(ts.id, "wikivectors")
        self.assertEqual(
            list(ts.tools.keys()),
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )

        # Agent accepts the FunctionToolset directly.
        agent = Agent(TestModel(call_tools=["answer_wikipedia_question"]), toolsets=[ts])
        res = agent.run_sync("Who won?")
        self.assertIn("Spain", res.output)

        subset = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([t.name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        sub_ts = wikivectors_toolset(
            api_key="wv_live_test",
            base_url=self.base,
            only=["get_wikipedia_page_facts"],
            id="wiki-facts",
        )
        self.assertEqual(sub_ts.id, "wiki-facts")
        self.assertEqual(list(sub_ts.tools.keys()), ["get_wikipedia_page_facts"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_toolset(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        out = self._invoke(single, {"query": "Ada Lovelace"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(out["results"][0]["title"], "2026 FIFA World Cup")


class GoogleADKToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    def _invoke(self, tool, args):
        return asyncio.run(tool.run_async(args=args, tool_context=None))

    def _run_with_mock_llm(self, tools, tool_name, tool_args):
        from google.adk.agents import LlmAgent
        from google.adk.models.base_llm import BaseLlm
        from google.adk.models.llm_request import LlmRequest
        from google.adk.models.llm_response import LlmResponse
        from google.adk.runners import InMemoryRunner
        from google.genai import types

        class _MockLlm(BaseLlm):
            model: str = "mock-adk"
            calls: int = 0

            async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False):
                self.calls += 1
                if self.calls == 1:
                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[types.Part.from_function_call(name=tool_name, args=tool_args)],
                        )
                    )
                else:
                    resp = llm_request.contents[-1].parts[0].function_response.response
                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[types.Part.from_text(text=f"RESULT: {json.dumps(resp)}")],
                        )
                    )

        async def _go():
            agent = LlmAgent(
                name="wiki_test_agent",
                model=_MockLlm(),
                instruction="Use Wikipedia tools.",
                tools=tools,
            )
            runner = InMemoryRunner(agent=agent, app_name="wv_test")
            session = await runner.session_service.create_session(app_name="wv_test", user_id="u1")
            out = ""
            async for ev in runner.run_async(
                user_id="u1",
                session_id=session.id,
                new_message=types.Content(role="user", parts=[types.Part.from_text(text="Who won?")]),
            ):
                if ev.is_final_response() and ev.content and ev.content.parts:
                    out = "".join(p.text or "" for p in ev.content.parts)
            await runner.close()
            return out

        return asyncio.run(_go())

    @unittest.skipUnless(HAVE_GOOGLE_ADK, "google-adk not installed")
    def test_wikivectors_tools_returns_five_tools_and_runs_each(self):
        from google.adk.tools import FunctionTool
        from wikivectors.google_adk import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        self.assertEqual(
            [t.name for t in tools],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        for t in tools:
            self.assertIsInstance(t, FunctionTool)
            self.assertTrue(t.description)
            decl = t._get_declaration()
            self.assertIsNotNone(decl)
            self.assertEqual(decl.name, t.name)
            schema = decl.parameters_json_schema or {}
            self.assertIn("properties", schema)
            for prop in schema["properties"].values():
                self.assertTrue(prop.get("description"), f"{t.name} missing parameter description")

        # An actual Google ADK LlmAgent accepts all 5 tools and runs them via InMemoryRunner.
        res_text = self._run_with_mock_llm(tools, "search_wikipedia", {"query": "who won"})
        self.assertIn("2026 FIFA World Cup", res_text)

        by_name = {t.name: t for t in tools}

        s = self._invoke(by_name["search_wikipedia"], {"query": "who won"})
        self.assertIsInstance(s, dict)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        self._invoke(by_name["search_wikipedia"], {"query": "who won", "limit": 2})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})

        p = self._invoke(by_name["get_wikipedia_pages"], {"titles": ["Ada Lovelace"]})
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = self._invoke(by_name["answer_wikipedia_question"], {"question": "Who won?"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = self._invoke(
            by_name["check_wikipedia_claims"],
            {
                "checks": [
                    {"name": "alive", "question": "Is Ada Lovelace alive?"},
                    {"name": "born", "question": "Year born?", "type": "number"},
                ],
                "type": "yes_no",
            },
        )
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = self._invoke(by_name["get_wikipedia_page_facts"], {"title": "Ada Lovelace", "as_of": "2020-06-01"})
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_GOOGLE_ADK, "google-adk not installed")
    def test_toolset_only_filter_prefix_single_builders_and_option_hint(self):
        from google.adk.tools.base_toolset import BaseToolset
        from wikivectors.google_adk import (
            WikiVectorsToolset,
            search_wikipedia_tool,
            wikivectors_tools,
            wikivectors_toolset,
        )

        ts = wikivectors_toolset(api_key="wv_live_test", base_url=self.base, limit=4)
        self.assertIsInstance(ts, BaseToolset)
        self.assertIsInstance(ts, WikiVectorsToolset)
        ts_tools = asyncio.run(ts.get_tools())
        self.assertEqual(
            [t.name for t in ts_tools],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )

        # Agent accepts the BaseToolset directly.
        res_text = self._run_with_mock_llm([ts], "answer_wikipedia_question", {"question": "Who won?"})
        self.assertIn("Spain", res_text)

        subset = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([t.name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        sub_ts = wikivectors_toolset(
            api_key="wv_live_test",
            base_url=self.base,
            only=["get_wikipedia_page_facts"],
            tool_name_prefix="wv",
        )
        prefixed = asyncio.run(sub_ts.get_tools_with_prefix())
        self.assertEqual([t.name for t in prefixed], ["wv_get_wikipedia_page_facts"])

        filtered_ts = WikiVectorsToolset(
            api_key="wv_live_test",
            base_url=self.base,
            tool_filter=["search_wikipedia"],
        )
        self.assertEqual([t.name for t in asyncio.run(filtered_ts.get_tools())], ["search_wikipedia"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_toolset(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        out = self._invoke(single, {"query": "Ada Lovelace"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(out["results"][0]["title"], "2026 FIFA World Cup")


class StrandsToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    def _invoke(self, tool_obj, args):
        async def _go():
            gen = tool_obj.stream({"toolUseId": "t1", "name": tool_obj.tool_name, "input": args}, {})
            events = [ev async for ev in gen]
            res = events[-1]["tool_result"]
            self.assertEqual(res["status"], "success", res)
            return json.loads(res["content"][0]["text"])

        return asyncio.run(_go())

    def _run_with_mock_model(self, tools, tool_name, tool_args):
        from strands import Agent
        from strands.models.model import Model

        class _MockModel(Model):
            def __init__(self):
                self.calls = 0

            def update_config(self, **model_config):
                pass

            def get_config(self):
                return {"model_id": "mock-strands"}

            async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
                raise NotImplementedError

            async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    yield {"messageStart": {"role": "assistant"}}
                    yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "u1", "name": tool_name}}}}
                    yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_args)}}}}
                    yield {"contentBlockStop": {}}
                    yield {"messageStop": {"stopReason": "tool_use"}}
                else:
                    last = messages[-1]["content"][0]["toolResult"]["content"][0]["text"]
                    yield {"messageStart": {"role": "assistant"}}
                    yield {"contentBlockDelta": {"delta": {"text": f"RESULT: {last}"}}}
                    yield {"contentBlockStop": {}}
                    yield {"messageStop": {"stopReason": "end_turn"}}

        agent = Agent(model=_MockModel(), tools=tools, callback_handler=None)
        return str(agent("Who won?"))

    @unittest.skipUnless(HAVE_STRANDS, "strands-agents not installed")
    def test_wikivectors_tools_returns_five_tools_and_runs_each(self):
        from strands.tools.decorator import DecoratedFunctionTool
        from wikivectors.strands import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        self.assertEqual(
            [t.tool_name for t in tools],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        for t in tools:
            self.assertIsInstance(t, DecoratedFunctionTool)
            spec = t.tool_spec
            self.assertEqual(spec["name"], t.tool_name)
            self.assertTrue(spec.get("description"))
            schema = spec["inputSchema"]["json"]
            self.assertIn("properties", schema)
            for prop in schema["properties"].values():
                self.assertTrue(prop.get("description"), f"{t.tool_name} missing parameter description")

        # An actual Strands Agent accepts all 5 tools and runs them end-to-end.
        res_text = self._run_with_mock_model(tools, "search_wikipedia", {"query": "who won"})
        self.assertIn("2026 FIFA World Cup", res_text)

        by_name = {t.tool_name: t for t in tools}

        s = self._invoke(by_name["search_wikipedia"], {"query": "who won"})
        self.assertIsInstance(s, dict)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        self._invoke(by_name["search_wikipedia"], {"query": "who won", "limit": 2})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})

        p = self._invoke(by_name["get_wikipedia_pages"], {"titles": ["Ada Lovelace"]})
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = self._invoke(by_name["answer_wikipedia_question"], {"question": "Who won?"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = self._invoke(
            by_name["check_wikipedia_claims"],
            {
                "checks": [
                    {"name": "alive", "question": "Is Ada Lovelace alive?"},
                    {"name": "born", "question": "Year born?", "type": "number"},
                ],
                "type": "yes_no",
            },
        )
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = self._invoke(by_name["get_wikipedia_page_facts"], {"title": "Ada Lovelace", "as_of": "2020-06-01"})
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_STRANDS, "strands-agents not installed")
    def test_tool_provider_only_filter_single_builders_and_option_hint(self):
        from strands.tools.tool_provider import ToolProvider
        from wikivectors.strands import (
            WikiVectorsToolProvider,
            search_wikipedia_tool,
            wikivectors_tool_provider,
            wikivectors_tools,
        )

        provider = wikivectors_tool_provider(api_key="wv_live_test", base_url=self.base, limit=4)
        self.assertIsInstance(provider, ToolProvider)
        self.assertIsInstance(provider, WikiVectorsToolProvider)
        loaded = asyncio.run(provider.load_tools())
        self.assertEqual(
            [t.tool_name for t in loaded],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )

        # Consumer lifecycle is idempotent.
        provider.add_consumer("agent-1")
        provider.remove_consumer("agent-1")
        provider.remove_consumer("agent-1")

        # Agent accepts the ToolProvider directly.
        res_text = self._run_with_mock_model([provider], "answer_wikipedia_question", {"question": "Who won?"})
        self.assertIn("Spain", res_text)

        subset = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([t.tool_name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        sub_provider = wikivectors_tool_provider(
            api_key="wv_live_test",
            base_url=self.base,
            only=["get_wikipedia_page_facts"],
        )
        self.assertEqual([t.tool_name for t in asyncio.run(sub_provider.load_tools())], ["get_wikipedia_page_facts"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tool_provider(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        out = self._invoke(single, {"query": "Ada Lovelace"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(out["results"][0]["title"], "2026 FIFA World Cup")


class AgnoToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    def _invoke(self, fn_obj, args):
        from agno.tools.function import FunctionCall

        fc = FunctionCall(function=fn_obj, arguments=args)
        res = fc.execute()
        self.assertEqual(res.status, "success", res.error)
        self.assertIsInstance(res.result, str)
        return json.loads(res.result)

    def _ainvoke(self, fn_obj, args):
        from agno.tools.function import FunctionCall

        async def _go():
            fc = FunctionCall(function=fn_obj, arguments=args)
            res = await fc.aexecute()
            self.assertEqual(res.status, "success", res.error)
            self.assertIsInstance(res.result, str)
            return json.loads(res.result)

        return asyncio.run(_go())

    def _run_with_mock_model(self, tools, tool_name, tool_args, use_async=False):
        from agno.agent import Agent
        from agno.models.base import Model
        from agno.models.response import ModelResponse

        class _MockModel(Model):
            def __init__(self):
                super().__init__(id="mock-agno")
                self.calls = 0

            def _next_response(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return ModelResponse(
                        role="assistant",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": json.dumps(tool_args),
                                },
                            }
                        ],
                    )
                last = messages[-1].content
                return ModelResponse(role="assistant", content=f"RESULT: {last}")

            def invoke(self, messages, *args, **kwargs):
                return self._next_response(messages)

            async def ainvoke(self, messages, *args, **kwargs):
                return self._next_response(messages)

            def invoke_stream(self, *args, **kwargs):
                raise NotImplementedError

            async def ainvoke_stream(self, *args, **kwargs):
                raise NotImplementedError

            def _parse_provider_response(self, response, **kwargs):
                return response

            def _parse_provider_response_delta(self, response):
                return response

        agent = Agent(model=_MockModel(), tools=tools)
        if use_async:
            out = asyncio.run(agent.arun("Who won?"))
        else:
            out = agent.run("Who won?")
        return str(out.content)

    @unittest.skipUnless(HAVE_AGNO, "agno not installed")
    def test_wikivectors_tools_returns_five_functions_and_runs_each(self):
        from agno.tools import Function
        from wikivectors.agno import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        self.assertEqual(
            [t.name for t in tools],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        for t in tools:
            self.assertIsInstance(t, Function)
            d = t.to_dict()
            self.assertEqual(d["name"], t.name)
            self.assertTrue(d.get("description"))
            props = d["parameters"]["properties"]
            self.assertTrue(props)
            for pname, prop in props.items():
                self.assertTrue(prop.get("description"), f"{t.name}.{pname} missing parameter description")

        # An actual Agno Agent accepts all 5 Function tools and runs them end-to-end.
        res_text = self._run_with_mock_model(tools, "search_wikipedia", {"query": "who won"})
        self.assertIn("2026 FIFA World Cup", res_text)

        by_name = {t.name: t for t in tools}

        s = self._invoke(by_name["search_wikipedia"], {"query": "who won"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        self._invoke(by_name["search_wikipedia"], {"query": "who won", "limit": 2})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})

        p = self._invoke(by_name["get_wikipedia_pages"], {"titles": ["Ada Lovelace"]})
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = self._invoke(by_name["answer_wikipedia_question"], {"question": "Who won?"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = self._invoke(
            by_name["check_wikipedia_claims"],
            {
                "checks": [
                    {"name": "alive", "question": "Is Ada Lovelace alive?"},
                    {"name": "born", "question": "Year born?", "type": "number"},
                ],
                "type": "yes_no",
            },
        )
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = self._invoke(by_name["get_wikipedia_page_facts"], {"title": "Ada Lovelace", "as_of": "2020-06-01"})
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_AGNO, "agno not installed")
    def test_toolkit_sync_and_async_only_filter_single_builders_and_option_hint(self):
        from agno.tools import Toolkit
        from wikivectors.agno import (
            WikiVectorsTools,
            search_wikipedia_tool,
            wikivectors_toolkit,
            wikivectors_tools,
        )

        toolkit = wikivectors_toolkit(api_key="wv_live_test", base_url=self.base, limit=4)
        self.assertIsInstance(toolkit, Toolkit)
        self.assertIsInstance(toolkit, WikiVectorsTools)
        expected_names = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]
        self.assertEqual(list(toolkit.get_functions().keys()), expected_names)
        self.assertEqual(list(toolkit.get_async_functions().keys()), expected_names)

        # Agent accepts the Toolkit directly for both sync agent.run() and async agent.arun().
        sync_text = self._run_with_mock_model([toolkit], "answer_wikipedia_question", {"question": "Who won?"})
        self.assertIn("Spain", sync_text)

        async_text = self._run_with_mock_model(
            [toolkit], "get_wikipedia_page_facts", {"title": "Ada Lovelace"}, use_async=True
        )
        self.assertIn("Ada Lovelace", async_text)

        # Direct async FunctionCall execution on the async variant also works.
        afn = toolkit.get_async_functions()["search_wikipedia"]
        afn.process_entrypoint()
        a_out = self._ainvoke(afn, {"query": "Ada Lovelace"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 4})
        self.assertEqual(a_out["results"][0]["title"], "2026 FIFA World Cup")

        # `only=[...]` filters both sync and async tools in order.
        subset = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([t.name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        sub_tk = wikivectors_toolkit(
            api_key="wv_live_test",
            base_url=self.base,
            only=["get_wikipedia_page_facts"],
        )
        self.assertEqual(list(sub_tk.get_functions().keys()), ["get_wikipedia_page_facts"])
        self.assertEqual(list(sub_tk.get_async_functions().keys()), ["get_wikipedia_page_facts"])

        # Agno's native include_tools / exclude_tools kwargs pass through to Toolkit.
        excl_tk = WikiVectorsTools(
            api_key="wv_live_test",
            base_url=self.base,
            exclude_tools=["check_wikipedia_claims"],
        )
        self.assertNotIn("check_wikipedia_claims", excl_tk.get_functions())
        self.assertNotIn("check_wikipedia_claims", excl_tk.get_async_functions())

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            wikivectors_toolkit(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_toolkit(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        out = self._invoke(single, {"query": "Ada Lovelace"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(out["results"][0]["title"], "2026 FIFA World Cup")


class AgentFrameworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        ToolFake.calls.clear()

    def _invoke(self, tool_obj, args):
        contents = asyncio.run(tool_obj.invoke(arguments=args))
        self.assertTrue(contents, f"{tool_obj.name} returned empty contents")
        return json.loads(contents[0].text)

    def _run_with_mock_client(self, tools, tool_name, tool_args):
        from agent_framework import (
            Agent,
            BaseChatClient,
            ChatResponse,
            Content,
            FunctionInvocationLayer,
            Message,
        )

        class _MockChatClient(FunctionInvocationLayer, BaseChatClient):
            def __init__(self):
                super().__init__()
                self.seen_tool_names = []
                self._turn = 0

            def _inner_get_response(self, *, messages, stream, options, **kwargs):
                async def _go():
                    self._turn += 1
                    if self._turn == 1:
                        self.seen_tool_names = [t.name for t in (options.get("tools") or [])]
                        return ChatResponse(
                            messages=[
                                Message(
                                    role="assistant",
                                    contents=[
                                        Content.from_function_call(
                                            call_id="call_1",
                                            name=tool_name,
                                            arguments=json.dumps(tool_args),
                                        )
                                    ],
                                )
                            ]
                        )
                    tool_text = ""
                    for m in reversed(messages):
                        for c in m.contents:
                            if getattr(c, "type", None) == "function_result":
                                tool_text = str(c.result)
                                break
                        if tool_text:
                            break
                    return ChatResponse(messages=[Message(role="assistant", contents=[f"RESULT: {tool_text}"])])

                return _go()

        client = _MockChatClient()
        agent = Agent(client=client, instructions="Verify facts using Wikipedia tools.", tools=tools)
        response = asyncio.run(agent.run("Who won?"))
        return response.text, client.seen_tool_names

    @unittest.skipUnless(HAVE_AGENT_FRAMEWORK, "agent-framework-core not installed")
    def test_wikivectors_tools_returns_five_function_tools_and_runs_each(self):
        from agent_framework import FunctionTool
        from wikivectors.agent_framework import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]
        self.assertEqual([t.name for t in tools], expected)
        for t in tools:
            self.assertIsInstance(t, FunctionTool)
            self.assertEqual(t.approval_mode, "never_require")
            self.assertTrue(t.description)
            spec = t.to_json_schema_spec()
            self.assertEqual(spec["type"], "function")
            self.assertEqual(spec["function"]["name"], t.name)
            props = spec["function"]["parameters"]["properties"]
            self.assertTrue(props)
            for pname, prop in props.items():
                self.assertTrue(prop.get("description"), f"{t.name}.{pname} missing parameter description")

        # An actual Microsoft Agent Framework Agent accepts all 5 tools and runs end-to-end.
        res_text, seen = self._run_with_mock_client(tools, "search_wikipedia", {"query": "who won"})
        self.assertEqual(seen, expected)
        self.assertIn("2026 FIFA World Cup", res_text)

        by_name = {t.name: t for t in tools}

        s = self._invoke(by_name["search_wikipedia"], {"query": "who won"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        self._invoke(by_name["search_wikipedia"], {"query": "who won", "limit": 2})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})

        p = self._invoke(by_name["get_wikipedia_pages"], {"titles": ["Ada Lovelace"]})
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = self._invoke(by_name["answer_wikipedia_question"], {"question": "Who won?"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = self._invoke(
            by_name["check_wikipedia_claims"],
            {
                "checks": [
                    {"name": "alive", "question": "Is Ada Lovelace alive?"},
                    {"name": "born", "question": "Year born?", "type": "number"},
                ],
                "type": "yes_no",
            },
        )
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = self._invoke(by_name["get_wikipedia_page_facts"], {"title": "Ada Lovelace", "as_of": "2020-06-01"})
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_AGENT_FRAMEWORK, "agent-framework-core not installed")
    def test_only_filter_single_builders_and_option_hint(self):
        from wikivectors.agent_framework import (
            answer_wikipedia_question_tool,
            check_wikipedia_claims_tool,
            get_wikipedia_page_facts_tool,
            get_wikipedia_pages_tool,
            search_wikipedia_tool,
            wikivectors_tools,
        )

        subset = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([t.name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        out = self._invoke(single, {"query": "Ada Lovelace"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(out["results"][0]["title"], "2026 FIFA World Cup")

        self.assertEqual(get_wikipedia_pages_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_pages")
        self.assertEqual(answer_wikipedia_question_tool(api_key="wv_live_test", base_url=self.base).name, "answer_wikipedia_question")
        self.assertEqual(check_wikipedia_claims_tool(api_key="wv_live_test", base_url=self.base).name, "check_wikipedia_claims")
        self.assertEqual(get_wikipedia_page_facts_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_page_facts")


class AutoGenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        ToolFake.calls.clear()

    def _invoke(self, tool_obj, args):
        from autogen_core import CancellationToken

        raw = asyncio.run(tool_obj.run_json(args, CancellationToken()))
        as_text = tool_obj.return_value_as_string(raw)
        return json.loads(as_text)

    def _run_with_mock_client(self, tool_name, tool_args, *, tools=None, workbench=None):
        from autogen_agentchat.agents import AssistantAgent
        from autogen_core import FunctionCall
        from autogen_core.models import (
            ChatCompletionClient,
            CreateResult,
            FunctionExecutionResultMessage,
            ModelFamily,
            RequestUsage,
        )

        class _MockChatClient(ChatCompletionClient):
            def __init__(self):
                self.seen_tool_names = []
                self._turn = 0
                self._usage = RequestUsage(prompt_tokens=1, completion_tokens=1)

            @property
            def model_info(self):
                return {
                    "vision": False,
                    "function_calling": True,
                    "json_output": True,
                    "family": ModelFamily.UNKNOWN,
                    "structured_output": False,
                }

            @property
            def capabilities(self):
                return self.model_info

            def actual_usage(self):
                return self._usage

            def total_usage(self):
                return self._usage

            def count_tokens(self, messages, *, tools=()):
                return 10

            def remaining_tokens(self, messages, *, tools=()):
                return 1000

            async def close(self):
                return None

            async def create(
                self,
                messages,
                *,
                tools=(),
                tool_choice="auto",
                json_output=None,
                extra_create_args=None,
                cancellation_token=None,
            ):
                self._turn += 1
                if self._turn == 1:
                    self.seen_tool_names = [
                        t["name"] if isinstance(t, dict) else t.name for t in tools
                    ]
                    return CreateResult(
                        finish_reason="function_calls",
                        content=[
                            FunctionCall(
                                id="call_1",
                                name=tool_name,
                                arguments=json.dumps(tool_args),
                            )
                        ],
                        usage=self._usage,
                        cached=False,
                    )
                tool_text = ""
                for m in reversed(messages):
                    if isinstance(m, FunctionExecutionResultMessage):
                        tool_text = m.content[-1].content
                        break
                return CreateResult(
                    finish_reason="stop",
                    content=f"RESULT: {tool_text}",
                    usage=self._usage,
                    cached=False,
                )

            def create_stream(self, *args, **kwargs):
                raise NotImplementedError

        client = _MockChatClient()
        kwargs = {"tools": tools} if tools is not None else {"workbench": workbench}
        agent = AssistantAgent(
            name="wikipedia_researcher",
            model_client=client,
            system_message="Verify facts using Wikipedia tools.",
            reflect_on_tool_use=True,
            **kwargs,
        )
        result = asyncio.run(agent.run(task="Who won?"))
        return result.messages[-1].content, client.seen_tool_names

    @unittest.skipUnless(HAVE_AUTOGEN, "autogen-core not installed")
    def test_wikivectors_tools_returns_five_function_tools_and_runs_each(self):
        from autogen_core.tools import FunctionTool
        from wikivectors.autogen import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]
        self.assertEqual([t.name for t in tools], expected)
        for t in tools:
            self.assertIsInstance(t, FunctionTool)
            self.assertTrue(t.description)
            schema = t.schema
            self.assertEqual(schema["name"], t.name)
            self.assertTrue(schema.get("description"))
            props = schema["parameters"]["properties"]
            self.assertTrue(props)
            for pname, prop in props.items():
                self.assertTrue(prop.get("description"), f"{t.name}.{pname} missing parameter description")

        by_name = {t.name: t for t in tools}

        s = self._invoke(by_name["search_wikipedia"], {"query": "who won"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        self._invoke(by_name["search_wikipedia"], {"query": "who won", "limit": 2})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})

        p = self._invoke(by_name["get_wikipedia_pages"], {"titles": ["Ada Lovelace"]})
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = self._invoke(by_name["answer_wikipedia_question"], {"question": "Who won?"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = self._invoke(
            by_name["check_wikipedia_claims"],
            {
                "checks": [
                    {"name": "alive", "question": "Is Ada Lovelace alive?"},
                    {"name": "born", "question": "Year born?", "type": "number"},
                ],
                "type": "yes_no",
            },
        )
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = self._invoke(by_name["get_wikipedia_page_facts"], {"title": "Ada Lovelace", "as_of": "2020-06-01"})
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_AUTOGEN, "autogen-core not installed")
    def test_workbench_only_filter_single_builders_and_option_hint(self):
        from autogen_core import CancellationToken
        from autogen_core.tools import StaticWorkbench
        from wikivectors.autogen import (
            answer_wikipedia_question_tool,
            check_wikipedia_claims_tool,
            get_wikipedia_page_facts_tool,
            get_wikipedia_pages_tool,
            search_wikipedia_tool,
            wikivectors_tools,
            wikivectors_workbench,
        )

        wb = wikivectors_workbench(api_key="wv_live_test", base_url=self.base, limit=4)
        self.assertIsInstance(wb, StaticWorkbench)
        listed = asyncio.run(wb.list_tools())
        self.assertEqual(
            [t["name"] for t in listed],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        wb_res = asyncio.run(wb.call_tool("search_wikipedia", {"query": "who won"}, CancellationToken()))
        self.assertFalse(wb_res.is_error)
        wb_data = json.loads(wb_res.to_text())
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 4})
        self.assertEqual(wb_data["results"][0]["title"], "2026 FIFA World Cup")

        subset = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([t.name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        sub_wb = wikivectors_workbench(
            api_key="wv_live_test",
            base_url=self.base,
            only=["get_wikipedia_page_facts"],
        )
        self.assertEqual([t["name"] for t in asyncio.run(sub_wb.list_tools())], ["get_wikipedia_page_facts"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            wikivectors_workbench(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_workbench(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        out = self._invoke(single, {"query": "Ada Lovelace"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(out["results"][0]["title"], "2026 FIFA World Cup")

        self.assertEqual(get_wikipedia_pages_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_pages")
        self.assertEqual(answer_wikipedia_question_tool(api_key="wv_live_test", base_url=self.base).name, "answer_wikipedia_question")
        self.assertEqual(check_wikipedia_claims_tool(api_key="wv_live_test", base_url=self.base).name, "check_wikipedia_claims")
        self.assertEqual(get_wikipedia_page_facts_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_page_facts")

    @unittest.skipUnless(HAVE_AUTOGEN and HAVE_AUTOGEN_AGENTCHAT, "autogen-agentchat not installed")
    def test_assistant_agent_runs_tools_and_workbench_end_to_end(self):
        from wikivectors.autogen import wikivectors_tools, wikivectors_workbench

        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]
        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        res_text, seen = self._run_with_mock_client("search_wikipedia", {"query": "who won"}, tools=tools)
        self.assertEqual(seen, expected)
        self.assertIn("2026 FIFA World Cup", res_text)

        wb = wikivectors_workbench(api_key="wv_live_test", base_url=self.base, limit=3)
        wb_text, wb_seen = self._run_with_mock_client("answer_wikipedia_question", {"question": "Who won?"}, workbench=wb)
        self.assertEqual(wb_seen, expected)
        self.assertIn("Spain", wb_text)


class HaystackToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    def _run_with_mock_generator(self, tool_name, tool_args, tools, run_async=False):
        from haystack.components.agents import Agent
        from haystack.dataclasses import ChatMessage, ToolCall

        class _MockChatGenerator:
            def __init__(self):
                self._turn = 0
                self.seen_tool_names = []

            def run(self, messages, tools=None, **kwargs):
                self._turn += 1
                if self._turn == 1:
                    self.seen_tool_names = [t.name for t in (tools or [])]
                    return {
                        "replies": [
                            ChatMessage.from_assistant(
                                tool_calls=[ToolCall(tool_name=tool_name, arguments=tool_args, id="call_1")]
                            )
                        ]
                    }
                tool_text = ""
                for m in reversed(messages):
                    results = getattr(m, "tool_call_results", None)
                    if results:
                        tool_text = results[-1].result
                        break
                return {"replies": [ChatMessage.from_assistant(f"RESULT: {tool_text}")]}

            async def run_async(self, messages, tools=None, **kwargs):
                return self.run(messages, tools=tools, **kwargs)

        gen = _MockChatGenerator()
        agent = Agent(
            chat_generator=gen,
            tools=tools,
            system_prompt="Verify facts using Wikipedia tools.",
        )
        msg = [ChatMessage.from_user("Who won?")]
        if run_async:
            res = asyncio.run(agent.run_async(messages=msg))
        else:
            res = agent.run(messages=msg)
        return res["last_message"].text, gen.seen_tool_names

    @unittest.skipUnless(HAVE_HAYSTACK, "haystack-ai not installed")
    def test_wikivectors_tools_returns_five_haystack_tools_and_runs_each(self):
        from haystack.tools import Tool
        from wikivectors.haystack import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]
        self.assertEqual([t.name for t in tools], expected)
        for t in tools:
            self.assertIsInstance(t, Tool)
            self.assertTrue(t.description)
            spec = t.tool_spec
            self.assertEqual(spec["name"], t.name)
            self.assertTrue(spec.get("description"))
            props = spec["parameters"]["properties"]
            self.assertTrue(props)
            for pname, prop in props.items():
                self.assertTrue(prop.get("description"), f"{t.name}.{pname} missing parameter description")

        by_name = {t.name: t for t in tools}

        s = by_name["search_wikipedia"].invoke(query="who won")
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        if hasattr(by_name["search_wikipedia"], "invoke_async"):
            s_async = asyncio.run(by_name["search_wikipedia"].invoke_async(query="who won", limit=2))
            self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})
            self.assertEqual(s_async["results"][0]["title"], "2026 FIFA World Cup")
        else:
            by_name["search_wikipedia"].invoke(query="who won", limit=2)
            self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})

        p = by_name["get_wikipedia_pages"].invoke(titles=["Ada Lovelace"])
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = by_name["answer_wikipedia_question"].invoke(question="Who won?")
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = by_name["check_wikipedia_claims"].invoke(
            checks=[
                {"name": "alive", "question": "Is Ada Lovelace alive?"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
            type="yes_no",
        )
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = by_name["get_wikipedia_page_facts"].invoke(title="Ada Lovelace", as_of="2020-06-01")
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_HAYSTACK, "haystack-ai not installed")
    def test_toolset_only_filter_secret_single_builders_and_option_hint(self):
        from haystack.tools import Toolset
        from haystack.utils import Secret
        from wikivectors.haystack import (
            answer_wikipedia_question_tool,
            check_wikipedia_claims_tool,
            get_wikipedia_page_facts_tool,
            get_wikipedia_pages_tool,
            search_wikipedia_tool,
            wikivectors_tools,
            wikivectors_toolset,
        )

        ts = wikivectors_toolset(api_key=Secret.from_token("wv_live_test"), base_url=self.base, limit=4)
        self.assertIsInstance(ts, Toolset)
        self.assertEqual(
            [t.name for t in ts.tools],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        out = ts.tools[0].invoke(query="who won")
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 4})
        self.assertEqual(out["results"][0]["title"], "2026 FIFA World Cup")

        subset = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([t.name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        sub_ts = wikivectors_toolset(
            api_key="wv_live_test",
            base_url=self.base,
            only=["get_wikipedia_page_facts"],
        )
        self.assertEqual([t.name for t in sub_ts.tools], ["get_wikipedia_page_facts"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            wikivectors_toolset(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_toolset(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        s_out = single.invoke(query="Ada Lovelace")
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(s_out["results"][0]["title"], "2026 FIFA World Cup")

        self.assertEqual(get_wikipedia_pages_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_pages")
        self.assertEqual(answer_wikipedia_question_tool(api_key="wv_live_test", base_url=self.base).name, "answer_wikipedia_question")
        self.assertEqual(check_wikipedia_claims_tool(api_key="wv_live_test", base_url=self.base).name, "check_wikipedia_claims")
        self.assertEqual(get_wikipedia_page_facts_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_page_facts")

    @unittest.skipUnless(HAVE_HAYSTACK, "haystack-ai not installed")
    def test_haystack_agent_runs_tools_and_toolset_end_to_end(self):
        from wikivectors.haystack import wikivectors_tools, wikivectors_toolset

        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]
        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        res_text, seen = self._run_with_mock_generator("search_wikipedia", {"query": "who won"}, tools=tools)
        self.assertEqual(seen, expected)
        self.assertIn("2026 FIFA World Cup", res_text)

        ts = wikivectors_toolset(api_key="wv_live_test", base_url=self.base, limit=3)
        ts_text, ts_seen = self._run_with_mock_generator(
            "answer_wikipedia_question", {"question": "Who won?"}, tools=ts, run_async=True
        )
        self.assertEqual(ts_seen, expected)
        self.assertIn("Spain", ts_text)


class DspyToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    @unittest.skipUnless(HAVE_DSPY, "dspy not installed")
    def test_wikivectors_tools_returns_five_dspy_tools_and_runs_each(self):
        import dspy
        from wikivectors.dspy import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]
        self.assertEqual([t.name for t in tools], expected)
        for t in tools:
            self.assertIsInstance(t, dspy.Tool)
            self.assertTrue(t.desc)
            self.assertTrue(t.args)
            for pname, schema in t.args.items():
                self.assertTrue(schema.get("description"), f"{t.name}.{pname} missing parameter description")
            if hasattr(t, "as_function_tool"):
                fn_tool = t.as_function_tool()
                self.assertEqual(fn_tool.name, t.name)

        by_name = {t.name: t for t in tools}

        s = by_name["search_wikipedia"](query="who won")
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        s_async = asyncio.run(by_name["search_wikipedia"].acall(query="who won", limit=2))
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})
        self.assertEqual(s_async["results"][0]["title"], "2026 FIFA World Cup")

        p = by_name["get_wikipedia_pages"](titles=["Ada Lovelace"])
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = by_name["answer_wikipedia_question"](question="Who won?")
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = by_name["check_wikipedia_claims"](
            checks=[
                {"name": "alive", "question": "Is Ada Lovelace alive?"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
            type="yes_no",
        )
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = by_name["get_wikipedia_page_facts"](title="Ada Lovelace", as_of="2020-06-01")
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_DSPY, "dspy not installed")
    def test_only_filter_single_builders_and_option_hint(self):
        from wikivectors.dspy import (
            answer_wikipedia_question_tool,
            check_wikipedia_claims_tool,
            get_wikipedia_page_facts_tool,
            get_wikipedia_pages_tool,
            search_wikipedia_tool,
            wikivectors_tools,
        )

        subset = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([t.name for t in subset], ["answer_wikipedia_question", "search_wikipedia"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        s_out = single(query="Ada Lovelace")
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(s_out["results"][0]["title"], "2026 FIFA World Cup")

        self.assertEqual(get_wikipedia_pages_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_pages")
        self.assertEqual(answer_wikipedia_question_tool(api_key="wv_live_test", base_url=self.base).name, "answer_wikipedia_question")
        self.assertEqual(check_wikipedia_claims_tool(api_key="wv_live_test", base_url=self.base).name, "check_wikipedia_claims")
        self.assertEqual(get_wikipedia_page_facts_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_page_facts")

    @unittest.skipUnless(HAVE_DSPY, "dspy not installed")
    def test_dspy_react_runs_tools_end_to_end(self):
        import dspy
        from dspy.adapters.types.tool import ToolCalls
        from dspy.utils.dummies import DummyLM
        from wikivectors.dspy import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        lm = DummyLM(
            [
                {
                    "next_thought": "Search Wikipedia for the 2026 FIFA World Cup winner.",
                    "tool_calls": ToolCalls(
                        tool_calls=[
                            ToolCalls.ToolCall(name="search_wikipedia", args={"query": "who won"}),
                        ]
                    ),
                },
                {
                    "next_thought": "The search result says Spain won.",
                    "tool_calls": ToolCalls(
                        tool_calls=[
                            ToolCalls.ToolCall(
                                name="submit",
                                args={"answer": "Spain won (https://en.wikipedia.org/w/index.php?oldid=1)."},
                            ),
                        ]
                    ),
                },
            ]
        )
        react = dspy.ReAct("question -> answer", tools=tools, max_iters=4)
        self.assertEqual(
            [k for k in react.tools if k != "submit"],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        with dspy.context(lm=lm):
            res = react(question="Who won the 2026 FIFA World Cup?")
        self.assertIn("Spain", res.answer)
        self.assertEqual(ToolFake.calls[-1]["path"], "/v1/search")
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})


class LiveKitToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    @unittest.skipUnless(HAVE_LIVEKIT, "livekit-agents not installed")
    def test_wikivectors_tools_returns_five_livekit_tools_and_runs_each(self):
        from livekit.agents import llm
        from livekit.agents.llm.utils import build_legacy_openai_schema, build_strict_openai_schema
        from wikivectors.livekit import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]
        self.assertEqual([t.info.name for t in tools], expected)
        for t in tools:
            self.assertTrue(llm.is_function_tool(t))
            self.assertTrue(t.info.description)
            strict = build_strict_openai_schema(t)
            legacy = build_legacy_openai_schema(t)
            self.assertEqual(strict["function"]["name"], t.info.name)
            self.assertEqual(legacy["function"]["name"], t.info.name)
            for pname, pschema in strict["function"]["parameters"]["properties"].items():
                self.assertTrue(pschema.get("description"), f"{t.info.name}.{pname} missing description")

        by_name = {t.info.name: t for t in tools}

        s_raw = asyncio.run(by_name["search_wikipedia"](query="who won"))
        s = json.loads(s_raw)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        p_raw = asyncio.run(by_name["get_wikipedia_pages"](titles=["Ada Lovelace"]))
        p = json.loads(p_raw)
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a_raw = asyncio.run(by_name["answer_wikipedia_question"](question="Who won?"))
        a = json.loads(a_raw)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch_raw = asyncio.run(
            by_name["check_wikipedia_claims"](
                checks=[
                    {"name": "alive", "question": "Is Ada Lovelace alive?"},
                    {"name": "born", "question": "Year born?", "type": "number"},
                ],
                type="yes_no",
            )
        )
        ch = json.loads(ch_raw)
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f_raw = asyncio.run(by_name["get_wikipedia_page_facts"](title="Ada Lovelace", as_of="2020-06-01"))
        f = json.loads(f_raw)
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_LIVEKIT, "livekit-agents not installed")
    def test_toolset_only_filter_single_builders_and_error_handling(self):
        from livekit.agents import llm
        from wikivectors.livekit import (
            WikiVectorsToolset,
            answer_wikipedia_question_tool,
            check_wikipedia_claims_tool,
            get_wikipedia_page_facts_tool,
            get_wikipedia_pages_tool,
            search_wikipedia_tool,
            wikivectors_tools,
            wikivectors_toolset,
        )

        ts = wikivectors_toolset(api_key="wv_live_test", base_url=self.base, limit=3)
        self.assertIsInstance(ts, WikiVectorsToolset)
        self.assertIsInstance(ts, llm.Toolset)
        self.assertEqual(ts.id, "wikivectors")
        self.assertEqual(len(ts.tools), 5)

        ts_sub = wikivectors_toolset(
            id="wiki_search",
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual(ts_sub.id, "wiki_search")
        self.assertEqual([t.info.name for t in ts_sub.tools], ["answer_wikipedia_question", "search_wikipedia"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_toolset(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        s_out = json.loads(asyncio.run(single(query="Ada Lovelace")))
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(s_out["results"][0]["title"], "2026 FIFA World Cup")

        self.assertEqual(get_wikipedia_pages_tool(api_key="wv_live_test", base_url=self.base).info.name, "get_wikipedia_pages")
        self.assertEqual(answer_wikipedia_question_tool(api_key="wv_live_test", base_url=self.base).info.name, "answer_wikipedia_question")
        self.assertEqual(check_wikipedia_claims_tool(api_key="wv_live_test", base_url=self.base).info.name, "check_wikipedia_claims")
        self.assertEqual(get_wikipedia_page_facts_tool(api_key="wv_live_test", base_url=self.base).info.name, "get_wikipedia_page_facts")

        # WikiVectorsError is converted to livekit ToolError so the LLM sees the hint.
        class _BoomClient:
            def search(self, query, limit=5):
                from wikivectors import WikiVectorsError
                raise WikiVectorsError(404, "not_found", "No page found for that query.")

        bad_tool = search_wikipedia_tool(client=_BoomClient())
        with self.assertRaises(llm.ToolError) as err_ctx:
            asyncio.run(bad_tool(query="missing"))
        self.assertIn("No page found for that query.", err_ctx.exception.message)

    @unittest.skipUnless(HAVE_LIVEKIT, "livekit-agents not installed")
    def test_agent_session_runs_tools_and_toolset_end_to_end(self):
        from livekit.agents import Agent, AgentSession, llm
        from wikivectors.livekit import wikivectors_tools, wikivectors_toolset

        class _FakeStream(llm.LLMStream):
            def __init__(self, parent, chat_ctx, tools, conn_options, turn, call_name, call_args):
                super().__init__(parent, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
                self._turn = turn
                self._call_name = call_name
                self._call_args = call_args

            async def _run(self):
                if self._turn == 0:
                    self._event_ch.send_nowait(
                        llm.ChatChunk(
                            id="c1",
                            delta=llm.ChoiceDelta(
                                role="assistant",
                                tool_calls=[
                                    llm.FunctionToolCall(
                                        call_id="call_1",
                                        name=self._call_name,
                                        arguments=json.dumps(self._call_args),
                                    )
                                ],
                            ),
                        )
                    )
                else:
                    outs = [m.output for m in self._chat_ctx.items if getattr(m, "type", None) == "function_call_output"]
                    payload = json.loads(outs[-1])
                    if "results" in payload:
                        title = payload["results"][0]["title"]
                        link = payload["results"][0]["permalink"]
                        text = f"Found {title} ({link})."
                    else:
                        text = f"Answer: {payload['answer']} ({payload['sources'][0]['permalink']})."
                    self._event_ch.send_nowait(
                        llm.ChatChunk(id="c2", delta=llm.ChoiceDelta(role="assistant", content=text))
                    )

        class _FakeLLM(llm.LLM):
            def __init__(self, call_name, call_args):
                super().__init__()
                self._call_name = call_name
                self._call_args = call_args
                self.turns = 0
                self.seen_tools = []

            def chat(self, *, chat_ctx, tools=None, conn_options=None, **kw):
                self.seen_tools.append([t.info.name for t in (tools or [])])
                turn = self.turns
                self.turns += 1
                return _FakeStream(self, chat_ctx, tools or [], conn_options, turn, self._call_name, self._call_args)

        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]

        async def _run_case(agent_tools, call_name, call_args):
            fake_llm = _FakeLLM(call_name, call_args)
            async with AgentSession(llm=fake_llm) as session:
                await session.start(Agent(instructions="Use Wikipedia tools.", tools=agent_tools))
                result = await session.run(user_input="Who won the 2026 FIFA World Cup?")
            msg_events = [e for e in result.events if getattr(getattr(e, "item", None), "type", None) == "message"]
            out_events = [e for e in result.events if getattr(getattr(e, "item", None), "type", None) == "function_call_output"]
            return fake_llm.seen_tools[0], out_events[0].item.output, "".join(msg_events[-1].item.content)

        seen_list, raw_out, reply = asyncio.run(
            _run_case(
                wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3),
                "search_wikipedia",
                {"query": "who won"},
            )
        )
        self.assertEqual(seen_list, expected)
        self.assertEqual(json.loads(raw_out)["results"][0]["title"], "2026 FIFA World Cup")
        self.assertIn("2026 FIFA World Cup", reply)
        self.assertIn(PASSAGE["permalink"], reply)

        seen_ts, raw_ts_out, reply_ts = asyncio.run(
            _run_case(
                [wikivectors_toolset(api_key="wv_live_test", base_url=self.base, limit=3)],
                "answer_wikipedia_question",
                {"question": "Who won?"},
            )
        )
        self.assertEqual(seen_ts, expected)
        self.assertEqual(json.loads(raw_ts_out)["answer"], "Spain")
        self.assertIn("Spain", reply_ts)


class PipecatToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    def _invoke(self, schema, arguments):
        from types import SimpleNamespace

        got = {}

        async def _cb(result, *, properties=None):
            got["result"] = result
            got["properties"] = properties

        params = SimpleNamespace(
            function_name=schema.name,
            tool_call_id="call_1",
            arguments=arguments,
            llm=None,
            pipeline_worker=None,
            context=None,
            result_callback=_cb,
        )
        asyncio.run(schema.handler(params))
        return got["result"]

    @unittest.skipUnless(HAVE_PIPECAT, "pipecat-ai not installed")
    def test_wikivectors_tools_returns_five_pipecat_schemas_and_runs_each(self):
        import warnings
        from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
        from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
        from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
        from wikivectors.pipecat import wikivectors_tools

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        pipecat_deprecations = [w for w in caught if "pipecat.adapters.schemas" in str(w.message)]
        self.assertEqual(pipecat_deprecations, [])

        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]
        self.assertEqual([t.name for t in tools], expected)
        for t in tools:
            self.assertIsInstance(t, FunctionSchema)
            self.assertTrue(t.description)
            self.assertIsNotNone(t.handler)
            self.assertTrue(t.properties)
            for pname, pschema in t.properties.items():
                self.assertTrue(pschema.get("description"), f"{t.name}.{pname} missing description")

        converted = OpenAILLMAdapter().from_standard_tools(ToolsSchema(standard_tools=tools))
        self.assertEqual([c["function"]["name"] for c in converted], expected)

        by_name = {t.name: t for t in tools}

        s = self._invoke(by_name["search_wikipedia"], {"query": "who won"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        self._invoke(by_name["search_wikipedia"], {"query": "who won", "limit": 2})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})

        p = self._invoke(by_name["get_wikipedia_pages"], {"titles": ["Ada Lovelace"]})
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a = self._invoke(by_name["answer_wikipedia_question"], {"question": "Who won?"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch = self._invoke(
            by_name["check_wikipedia_claims"],
            {
                "checks": [
                    {"name": "alive", "question": "Is Ada Lovelace alive?"},
                    {"name": "born", "question": "Year born?", "type": "number"},
                ],
                "type": "yes_no",
            },
        )
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f = self._invoke(by_name["get_wikipedia_page_facts"], {"title": "Ada Lovelace", "as_of": "2020-06-01"})
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_PIPECAT, "pipecat-ai not installed")
    def test_tools_schema_register_only_filter_single_builders_and_error_handling(self):
        from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
        from wikivectors.pipecat import (
            answer_wikipedia_question_tool,
            check_wikipedia_claims_tool,
            get_wikipedia_page_facts_tool,
            get_wikipedia_pages_tool,
            register_wikivectors_tools,
            search_wikipedia_tool,
            wikivectors_tools,
            wikivectors_tools_schema,
        )

        ts = wikivectors_tools_schema(api_key="wv_live_test", base_url=self.base, limit=4)
        self.assertIsInstance(ts, ToolsSchema)
        self.assertEqual(len(ts.standard_tools), 5)

        ts_sub = wikivectors_tools_schema(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual(
            [t.name for t in ts_sub.standard_tools],
            ["answer_wikipedia_question", "search_wikipedia"],
        )

        class _FakeRegisterLLM:
            def __init__(self):
                self.registered = []

            def register_function(self, name, handler, **kwargs):
                self.registered.append((name, handler, kwargs))

        reg_llm = _FakeRegisterLLM()
        reg_schema = register_wikivectors_tools(
            reg_llm,
            api_key="wv_live_test",
            base_url=self.base,
            only=["search_wikipedia", "get_wikipedia_page_facts"],
            cancel_on_interruption=False,
            timeout_secs=15.0,
        )
        self.assertIsInstance(reg_schema, ToolsSchema)
        self.assertEqual([n for n, _, _ in reg_llm.registered], ["search_wikipedia", "get_wikipedia_page_facts"])
        self.assertIsNone(reg_schema.standard_tools[0].handler)
        self.assertEqual(
            reg_llm.registered[0][2],
            {"cancel_on_interruption": False, "timeout_secs": 15.0},
        )

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools_schema(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            register_wikivectors_tools(reg_llm, apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        s_out = self._invoke(single, {"query": "Ada Lovelace"})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(s_out["results"][0]["title"], "2026 FIFA World Cup")

        self.assertEqual(get_wikipedia_pages_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_pages")
        self.assertEqual(answer_wikipedia_question_tool(api_key="wv_live_test", base_url=self.base).name, "answer_wikipedia_question")
        self.assertEqual(check_wikipedia_claims_tool(api_key="wv_live_test", base_url=self.base).name, "check_wikipedia_claims")
        self.assertEqual(get_wikipedia_page_facts_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_page_facts")

        # WikiVectorsError returns a structured error dict via result_callback instead of crashing the pipeline.
        class _BoomClient:
            def search(self, query, limit=5):
                from wikivectors import WikiVectorsError
                raise WikiVectorsError(404, "not_found", "No page found for that query.")

        bad_tool = search_wikipedia_tool(client=_BoomClient())
        err_out = self._invoke(bad_tool, {"query": "missing"})
        self.assertIn("No page found for that query.", err_out["error"])
        self.assertEqual(err_out["code"], "not_found")
        self.assertFalse(err_out["retryable"])

    @unittest.skipUnless(HAVE_PIPECAT, "pipecat-ai not installed")
    def test_pipecat_pipeline_runs_auto_registered_and_explicit_tools_end_to_end(self):
        from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
        from pipecat.frames.frames import (
            EndFrame,
            LLMContextFrame,
            LLMFullResponseEndFrame,
            LLMFullResponseStartFrame,
            LLMRunFrame,
            LLMTextFrame,
        )
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.worker import PipelineWorker
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
        from pipecat.processors.frame_processor import FrameProcessor
        from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
        from pipecat.workers.runner import WorkerRunner
        from wikivectors.pipecat import register_wikivectors_tools, wikivectors_tools

        class _FakePipecatLLM(LLMService):
            adapter_class = OpenAILLMAdapter

            def __init__(self, call_name, call_args):
                super().__init__()
                self._call_name = call_name
                self._call_args = call_args
                self.turns = 0
                self.seen_tool_names = []

            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if isinstance(frame, LLMContextFrame):
                    ctx = frame.context
                    if self.turns == 0:
                        self.turns += 1
                        tools_arg = getattr(ctx, "tools", None)
                        if tools_arg is not None and hasattr(tools_arg, "standard_tools"):
                            self.seen_tool_names = [t.name for t in tools_arg.standard_tools]
                        await self.run_function_calls(
                            [
                                FunctionCallFromLLM(
                                    function_name=self._call_name,
                                    tool_call_id="call_1",
                                    arguments=self._call_args,
                                    context=ctx,
                                )
                            ]
                        )
                    else:
                        self.turns += 1
                        tool_msgs = [m for m in ctx.messages if isinstance(m, dict) and m.get("role") == "tool"]
                        payload = json.loads(tool_msgs[-1]["content"])
                        if "results" in payload:
                            text = f"Found {payload['results'][0]['title']} ({payload['results'][0]['permalink']})."
                        else:
                            text = f"Answer: {payload['answer']} ({payload['sources'][0]['permalink']})."
                        await self.push_frame(LLMFullResponseStartFrame())
                        await self.push_frame(LLMTextFrame(text=text))
                        await self.push_frame(LLMFullResponseEndFrame())
                else:
                    await self.push_frame(frame, direction)

        class _Capture(FrameProcessor):
            def __init__(self, task_ref):
                super().__init__()
                self._task_ref = task_ref
                self.texts = []

            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if isinstance(frame, LLMTextFrame):
                    self.texts.append(frame.text)
                elif isinstance(frame, LLMFullResponseEndFrame):
                    await self._task_ref["task"].queue_frame(EndFrame())
                await self.push_frame(frame, direction)

        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]

        async def _run_case(explicit, call_name, call_args):
            llm = _FakePipecatLLM(call_name, call_args)
            if explicit:
                tools_obj = register_wikivectors_tools(llm, api_key="wv_live_test", base_url=self.base, limit=3)
            else:
                tools_obj = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
            context = LLMContext(
                messages=[{"role": "user", "content": "Who won the 2026 FIFA World Cup?"}],
                tools=tools_obj,
            )
            agg = LLMContextAggregatorPair(context)
            task_ref = {}
            cap = _Capture(task_ref)
            pipeline = Pipeline([agg.user(), llm, cap, agg.assistant()])
            worker = PipelineWorker(pipeline)
            task_ref["task"] = worker
            runner = WorkerRunner(handle_sigint=False)
            await runner.add_workers(worker)
            await worker.queue_frame(LLMRunFrame())
            await runner.run()
            return llm.seen_tool_names, "".join(cap.texts)

        seen_auto, reply_auto = asyncio.run(_run_case(False, "search_wikipedia", {"query": "who won"}))
        self.assertEqual(seen_auto, expected)
        self.assertIn("2026 FIFA World Cup", reply_auto)
        self.assertIn(PASSAGE["permalink"], reply_auto)

        seen_reg, reply_reg = asyncio.run(_run_case(True, "answer_wikipedia_question", {"question": "Who won?"}))
        self.assertEqual(seen_reg, expected)
        self.assertIn("Spain", reply_reg)
        self.assertIn(PASSAGE["permalink"], reply_reg)


class ClaudeAgentSdkToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        ToolFake.calls.clear()

    def _invoke(self, sdk_tool, arguments):
        res = asyncio.run(sdk_tool.handler(arguments))
        self.assertIn("content", res)
        self.assertEqual(res["content"][0]["type"], "text")
        return json.loads(res["content"][0]["text"]), bool(res.get("is_error", False))

    @unittest.skipUnless(HAVE_CLAUDE_AGENT_SDK, "claude-agent-sdk not installed")
    def test_wikivectors_tools_returns_five_sdk_tools_and_runs_each(self):
        from claude_agent_sdk import SdkMcpTool
        from wikivectors.claude_agent_sdk import wikivectors_tools

        tools = wikivectors_tools(api_key="wv_live_test", base_url=self.base, limit=3)
        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]
        self.assertEqual([t.name for t in tools], expected)
        for t in tools:
            self.assertIsInstance(t, SdkMcpTool)
            self.assertTrue(t.description)
            self.assertEqual(t.input_schema.get("type"), "object")
            props = t.input_schema.get("properties") or {}
            self.assertTrue(props)
            for pname, pschema in props.items():
                self.assertTrue(pschema.get("description"), f"{t.name}.{pname} missing description")
            if t.annotations is not None:
                ro = getattr(t.annotations, "read_only_hint", getattr(t.annotations, "readOnlyHint", None))
                dest = getattr(t.annotations, "destructive_hint", getattr(t.annotations, "destructiveHint", None))
                self.assertTrue(ro)
                self.assertFalse(dest)

        by_name = {t.name: t for t in tools}

        s, is_err = self._invoke(by_name["search_wikipedia"], {"query": "who won"})
        self.assertFalse(is_err)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 3})
        self.assertEqual(s["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA 4.0", s["license"])

        self._invoke(by_name["search_wikipedia"], {"query": "who won", "limit": 2})
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "who won", "limit": 2})

        p, is_err = self._invoke(by_name["get_wikipedia_pages"], {"titles": ["Ada Lovelace"]})
        self.assertFalse(is_err)
        self.assertEqual(ToolFake.calls[-1]["body"], {"titles": ["Ada Lovelace"]})
        self.assertTrue(p["pages"][0]["found"])

        a, is_err = self._invoke(by_name["answer_wikipedia_question"], {"question": "Who won?"})
        self.assertFalse(is_err)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Who won?"})
        self.assertEqual(a["answer"], "Spain")
        self.assertEqual(a["sources"][0]["revision_id"], 1)

        ch, is_err = self._invoke(
            by_name["check_wikipedia_claims"],
            {
                "checks": [
                    {"name": "alive", "question": "Is Ada Lovelace alive?"},
                    {"name": "born", "question": "Year born?", "type": "number"},
                ],
                "type": "yes_no",
            },
        )
        self.assertFalse(is_err)
        self.assertEqual(
            ToolFake.calls[-1]["body"]["checks"],
            [
                {"name": "alive", "question": "Is Ada Lovelace alive?", "type": "yes_no"},
                {"name": "born", "question": "Year born?", "type": "number"},
            ],
        )
        self.assertFalse(ch["checks"][0]["value"])
        self.assertEqual(ch["checks"][1]["value"], 1815)

        f, is_err = self._invoke(
            by_name["get_wikipedia_page_facts"],
            {"title": "Ada Lovelace", "as_of": "2020-06-01"},
        )
        self.assertFalse(is_err)
        self.assertEqual(ToolFake.calls[-1]["query"], {"as_of": "2020-06-01"})
        self.assertEqual(f["infobox"]["type"], "person")

    @unittest.skipUnless(HAVE_CLAUDE_AGENT_SDK, "claude-agent-sdk not installed")
    def test_mcp_server_allowed_tools_only_filter_single_builders_and_error_handling(self):
        from claude_agent_sdk import ClaudeAgentOptions
        from wikivectors.claude_agent_sdk import (
            answer_wikipedia_question_tool,
            check_wikipedia_claims_tool,
            get_wikipedia_page_facts_tool,
            get_wikipedia_pages_tool,
            search_wikipedia_tool,
            wikivectors_allowed_tools,
            wikivectors_mcp_server,
            wikivectors_tools,
        )

        server = wikivectors_mcp_server(api_key="wv_live_test", base_url=self.base, limit=4)
        self.assertEqual(server["type"], "sdk")
        self.assertEqual(server["name"], "wikivectors")
        self.assertIsNotNone(server["instance"])

        allowed = wikivectors_allowed_tools()
        self.assertEqual(
            allowed,
            [
                "mcp__wikivectors__search_wikipedia",
                "mcp__wikivectors__get_wikipedia_pages",
                "mcp__wikivectors__answer_wikipedia_question",
                "mcp__wikivectors__check_wikipedia_claims",
                "mcp__wikivectors__get_wikipedia_page_facts",
            ],
        )
        self.assertEqual(
            wikivectors_allowed_tools(server_name="wiki", only=["answer_wikipedia_question", "search_wikipedia"]),
            ["mcp__wiki__answer_wikipedia_question", "mcp__wiki__search_wikipedia"],
        )

        # ClaudeAgentOptions accepts server + allowed_tools directly.
        opts = ClaudeAgentOptions(
            mcp_servers={"wikivectors": server},
            allowed_tools=allowed,
        )
        self.assertIn("wikivectors", opts.mcp_servers)
        self.assertEqual(opts.allowed_tools, allowed)

        sub = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["answer_wikipedia_question", "search_wikipedia"],
        )
        self.assertEqual([t.name for t in sub], ["answer_wikipedia_question", "search_wikipedia"])

        with self.assertRaises(ValueError) as ctx:
            wikivectors_tools(api_key="wv_live_test", base_url=self.base, only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            wikivectors_allowed_tools(only=["nope"])
        self.assertIn("search_wikipedia", str(ctx.exception))

        with self.assertRaises(ValueError):
            wikivectors_allowed_tools(server_name="   ")

        with self.assertRaises(ValueError):
            wikivectors_mcp_server(api_key="wv_live_test", base_url=self.base, name="  ")

        with self.assertRaises(TypeError) as ctx:
            wikivectors_tools(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            wikivectors_mcp_server(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

        single = search_wikipedia_tool(api_key="wv_live_test", base_url=self.base, limit=2)
        s_out, is_err = self._invoke(single, {"query": "Ada Lovelace"})
        self.assertFalse(is_err)
        self.assertEqual(ToolFake.calls[-1]["body"], {"query": "Ada Lovelace", "limit": 2})
        self.assertEqual(s_out["results"][0]["title"], "2026 FIFA World Cup")

        self.assertEqual(get_wikipedia_pages_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_pages")
        self.assertEqual(answer_wikipedia_question_tool(api_key="wv_live_test", base_url=self.base).name, "answer_wikipedia_question")
        self.assertEqual(check_wikipedia_claims_tool(api_key="wv_live_test", base_url=self.base).name, "check_wikipedia_claims")
        self.assertEqual(get_wikipedia_page_facts_tool(api_key="wv_live_test", base_url=self.base).name, "get_wikipedia_page_facts")

        # WikiVectorsError returns structured JSON with is_error=True instead of crashing the agent.
        class _BoomClient:
            def search(self, query, limit=5):
                from wikivectors import WikiVectorsError
                raise WikiVectorsError(404, "not_found", "No page found for that query.")

        bad_tool = search_wikipedia_tool(client=_BoomClient())
        err_out, is_err = self._invoke(bad_tool, {"query": "missing"})
        self.assertTrue(is_err)
        self.assertIn("No page found for that query.", err_out["error"])
        self.assertEqual(err_out["code"], "not_found")
        self.assertFalse(err_out["retryable"])

    @unittest.skipUnless(HAVE_CLAUDE_AGENT_SDK, "claude-agent-sdk not installed")
    def test_in_process_mcp_server_protocol_round_trip(self):
        import anyio
        from mcp import ClientSession
        from mcp.shared.memory import create_client_server_memory_streams
        from wikivectors.claude_agent_sdk import wikivectors_mcp_server

        server_cfg = wikivectors_mcp_server(api_key="wv_live_test", base_url=self.base, limit=3)
        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]

        async def _round_trip():
            async with create_client_server_memory_streams() as (client_streams, server_streams):
                c_read, c_write = client_streams
                s_read, s_write = server_streams
                srv = server_cfg["instance"]
                async with anyio.create_task_group() as tg:
                    tg.start_soon(srv.run, s_read, s_write, srv.create_initialization_options())
                    async with ClientSession(c_read, c_write) as session:
                        await session.initialize()
                        listed = await session.list_tools()
                        search_res = await session.call_tool("search_wikipedia", {"query": "who won"})
                        answer_res = await session.call_tool("answer_wikipedia_question", {"question": "Who won?"})
                        bad_res = await session.call_tool("search_wikipedia", {})
                    tg.cancel_scope.cancel()
            return listed.tools, search_res, answer_res, bad_res

        tools_list, search_res, answer_res, bad_res = anyio.run(_round_trip)
        self.assertEqual([t.name for t in tools_list], expected)

        s_err = getattr(search_res, "is_error", getattr(search_res, "isError", False))
        self.assertFalse(s_err)
        s_data = json.loads(search_res.content[0].text)
        self.assertEqual(s_data["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(s_data["results"][0]["permalink"], PASSAGE["permalink"])

        a_err = getattr(answer_res, "is_error", getattr(answer_res, "isError", False))
        self.assertFalse(a_err)
        a_data = json.loads(answer_res.content[0].text)
        self.assertEqual(a_data["answer"], "Spain")

        b_err = getattr(bad_res, "is_error", getattr(bad_res, "isError", False))
        self.assertTrue(b_err)
        self.assertIn("query", bad_res.content[0].text)


@unittest.skipUnless(HAVE_CAMEL, "camel-ai not installed")
class CamelToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), ToolFake)
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        ToolFake.calls = []

    def test_toolkit_schemas_and_names(self):
        from camel.toolkits import BaseToolkit, FunctionTool
        from wikivectors.camel import WikiVectorsToolkit, wikivectors_toolkit, wikivectors_tools

        tk = wikivectors_toolkit(api_key="wv_live_test", base_url=self.base, limit=3)
        self.assertIsInstance(tk, WikiVectorsToolkit)
        self.assertIsInstance(tk, BaseToolkit)

        tools = tk.get_tools()
        expected = [
            "search_wikipedia",
            "get_wikipedia_pages",
            "answer_wikipedia_question",
            "check_wikipedia_claims",
            "get_wikipedia_page_facts",
        ]
        self.assertEqual([t.get_function_name() for t in tools], expected)
        self.assertEqual([t.get_function_name() for t in wikivectors_tools(api_key="wv_live_test", base_url=self.base)], expected)

        for t in tools:
            self.assertIsInstance(t, FunctionTool)
            schema = t.get_openai_tool_schema()
            self.assertEqual(schema["type"], "function")
            fn = schema["function"]
            self.assertTrue(fn.get("strict"))
            params = fn["parameters"]
            self.assertIs(params.get("additionalProperties"), False)
            self.assertEqual(set(params["required"]), set(params["properties"].keys()))

        # Verify nested check_wikipedia_claims item schema is OpenAI strict-mode valid
        checks_schema = tools[3].get_openai_tool_schema()["function"]["parameters"]["properties"]["checks"]["items"]
        self.assertIs(checks_schema.get("additionalProperties"), False)
        self.assertEqual(set(checks_schema["required"]), {"name", "question", "type", "options"})

    def test_all_five_tools_and_direct_methods(self):
        from wikivectors.camel import wikivectors_toolkit

        tk = wikivectors_toolkit(api_key="wv_live_test", base_url=self.base, limit=3)
        by_name = {t.get_function_name(): t for t in tk.get_tools()}

        # 1. search_wikipedia (default limit, explicit limit, and clamping)
        r_search = json.loads(by_name["search_wikipedia"](query="who won"))
        self.assertEqual(r_search["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(r_search["results"][0]["permalink"], PASSAGE["permalink"])
        self.assertIn("CC BY-SA", r_search["license"])
        self.assertEqual(ToolFake.calls[-1]["body"]["limit"], 3)

        json.loads(by_name["search_wikipedia"](query="who won", limit=99))
        self.assertEqual(ToolFake.calls[-1]["body"]["limit"], 10)

        # Direct method call on the toolkit
        r_direct = json.loads(tk.search_wikipedia("who won", limit=2))
        self.assertEqual(r_direct["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(ToolFake.calls[-1]["body"]["limit"], 2)

        # 2. get_wikipedia_pages
        r_pages = json.loads(by_name["get_wikipedia_pages"](titles=["Ada Lovelace"]))
        self.assertEqual(r_pages["pages"][0]["title"], "Ada Lovelace")
        self.assertTrue(r_pages["pages"][0]["found"])

        # 3. answer_wikipedia_question
        r_ans = json.loads(by_name["answer_wikipedia_question"](question="Who won?"))
        self.assertTrue(r_ans["answered"])
        self.assertEqual(r_ans["answer"], "Spain")
        self.assertEqual(r_ans["sources"][0]["permalink"], PASSAGE["permalink"])

        # 4. check_wikipedia_claims (minimal dict AND strict full dict + default type)
        r_chk1 = json.loads(
            by_name["check_wikipedia_claims"](
                checks=[{"question": "Year Ada Lovelace was born?"}],
                type="number",
            )
        )
        self.assertEqual(r_chk1["answered"], 1)
        self.assertEqual(r_chk1["checks"][0]["value"], 1815)
        self.assertEqual(ToolFake.calls[-1]["body"]["checks"][0]["type"], "number")

        r_chk2 = json.loads(
            by_name["check_wikipedia_claims"](
                checks=[{"name": "born", "question": "Year Ada Lovelace was born?", "type": "number", "options": None}],
                type=None,
            )
        )
        self.assertEqual(r_chk2["checks"][0]["name"], "born")
        self.assertEqual(r_chk2["checks"][0]["value"], 1815)

        # 5. get_wikipedia_page_facts (with as_of)
        r_facts = json.loads(by_name["get_wikipedia_page_facts"](title="Ada Lovelace", as_of="2020-06-01"))
        self.assertTrue(r_facts["found"])
        self.assertEqual(r_facts["infobox"]["facts"][0]["value"], "10 December 1815")
        self.assertEqual(ToolFake.calls[-1]["query"]["as_of"], "2020-06-01")

    def test_single_tool_builders_and_shared_client(self):
        from wikivectors.camel import (
            answer_wikipedia_question_tool,
            check_wikipedia_claims_tool,
            get_wikipedia_page_facts_tool,
            get_wikipedia_pages_tool,
            search_wikipedia_tool,
            wikivectors_toolkit,
        )

        wv = WikiVectors(api_key="wv_live_shared", base_url=self.base)
        tk = wikivectors_toolkit(client=wv, limit=4)
        self.assertIs(tk._wv, wv)

        singles = [
            search_wikipedia_tool(client=wv, limit=2),
            get_wikipedia_pages_tool(client=wv),
            answer_wikipedia_question_tool(client=wv),
            check_wikipedia_claims_tool(client=wv),
            get_wikipedia_page_facts_tool(client=wv),
        ]
        self.assertEqual(
            [t.get_function_name() for t in singles],
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        json.loads(singles[0](query="ada"))
        self.assertEqual(ToolFake.calls[-1]["body"]["limit"], 2)

    def test_only_filter_unknown_tool_timeout_and_option_typos(self):
        from wikivectors.camel import WikiVectorsToolkit, wikivectors_toolkit, wikivectors_tools

        sub = wikivectors_tools(
            api_key="wv_live_test",
            base_url=self.base,
            only=["search_wikipedia", "get_wikipedia_page_facts"],
        )
        self.assertEqual([t.get_function_name() for t in sub], ["search_wikipedia", "get_wikipedia_page_facts"])

        with self.assertRaises(ValueError):
            WikiVectorsToolkit(api_key="wv_live_test", base_url=self.base, only=["nope"])

        with self.assertRaises(ValueError):
            WikiVectorsToolkit(api_key="wv_live_test", base_url=self.base, timeout=0)

        with self.assertRaises(TypeError) as ctx:
            wikivectors_toolkit(key="wv_live_test")
        self.assertIn("api_key", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx2:
            wikivectors_tools(key="wv_live_test")
        self.assertIn("api_key", str(ctx2.exception))

    def test_chat_agent_tool_call_round_trip(self):
        from camel.agents import ChatAgent
        from camel.models import BaseModelBackend
        from camel.types import ModelType
        from camel.utils import OpenAITokenCounter
        from openai.types.chat import ChatCompletion, ChatCompletionMessage, ChatCompletionMessageToolCall
        from openai.types.chat.chat_completion import Choice
        from openai.types.chat.chat_completion_message_tool_call import Function as OaiFunction
        from openai.types.completion_usage import CompletionUsage
        from wikivectors.camel import wikivectors_toolkit

        class FakeCamelModel(BaseModelBackend):
            def __init__(self):
                super().__init__(model_type=ModelType.GPT_4O_MINI)
                self.calls = 0
                self.seen_tool_names = []

            def _run(self, messages, response_format=None, tools=None):
                self.calls += 1
                if tools:
                    self.seen_tool_names = [t["function"]["name"] for t in tools]
                if self.calls == 1:
                    msg = ChatCompletionMessage(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_1",
                                type="function",
                                function=OaiFunction(
                                    name="search_wikipedia",
                                    arguments=json.dumps({"query": "who won 2026 FIFA World Cup", "limit": 2}),
                                ),
                            ),
                            ChatCompletionMessageToolCall(
                                id="call_2",
                                type="function",
                                function=OaiFunction(
                                    name="check_wikipedia_claims",
                                    arguments=json.dumps(
                                        {
                                            "checks": [
                                                {
                                                    "name": "winner",
                                                    "question": "Did Spain win?",
                                                    "type": "yes_no",
                                                    "options": None,
                                                }
                                            ],
                                            "type": None,
                                        }
                                    ),
                                ),
                            ),
                        ],
                    )
                    finish = "tool_calls"
                else:
                    msg = ChatCompletionMessage(
                        role="assistant",
                        content=f"Spain won the 2026 FIFA World Cup ({PASSAGE['permalink']}).",
                    )
                    finish = "stop"
                return ChatCompletion(
                    id=f"chatcmpl-{self.calls}",
                    choices=[Choice(index=0, message=msg, finish_reason=finish)],
                    created=0,
                    model="gpt-4o-mini",
                    object="chat.completion",
                    usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                )

            async def _arun(self, messages, response_format=None, tools=None):
                return self._run(messages, response_format=response_format, tools=tools)

            @property
            def token_counter(self):
                return OpenAITokenCounter(ModelType.GPT_4O_MINI)

            def check_model_config(self):
                pass

        tk = wikivectors_toolkit(api_key="wv_live_test", base_url=self.base, limit=3)
        model = FakeCamelModel()
        agent = ChatAgent(
            system_message="Verify facts with Wikipedia tools and cite permalinks.",
            model=model,
            tools=tk.get_tools(),
        )
        resp = agent.step("Who won the 2026 FIFA World Cup?")
        self.assertEqual(model.calls, 2)
        self.assertEqual(
            model.seen_tool_names,
            [
                "search_wikipedia",
                "get_wikipedia_pages",
                "answer_wikipedia_question",
                "check_wikipedia_claims",
                "get_wikipedia_page_facts",
            ],
        )
        self.assertIn("Spain won", resp.msgs[0].content)
        tool_calls = resp.info.get("tool_calls", [])
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0].tool_name, "search_wikipedia")
        self.assertEqual(json.loads(tool_calls[0].result)["results"][0]["title"], "2026 FIFA World Cup")
        self.assertEqual(tool_calls[1].tool_name, "check_wikipedia_claims")
        self.assertEqual(json.loads(tool_calls[1].result)["checks"][0]["value"], 1815)


if __name__ == "__main__":
    unittest.main()
