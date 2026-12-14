"""LangChain, LlamaIndex, Haystack, and DSPy retrievers, against the same fake API. Skipped when the framework isn't installed."""

import asyncio
import threading
import unittest
from http.server import HTTPServer

from test_client import PASSAGE, Fake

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
    import haystack  # noqa: F401
    HAVE_HAYSTACK = True
except ImportError:
    HAVE_HAYSTACK = False
try:
    import dspy  # noqa: F401
    HAVE_DSPY = True
except ImportError:
    HAVE_DSPY = False


class RetrieverTest(unittest.TestCase):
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

    @unittest.skipUnless(HAVE_LC, "langchain-core not installed")
    def test_langchain(self):
        from wikivectors.langchain import WikiVectorsRetriever
        r = WikiVectorsRetriever(api_key="wv_live_test", k=2, base_url=self.base)
        docs = r.invoke("who won")
        self.assertEqual(docs[0].page_content, PASSAGE["text"])
        self.assertEqual(docs[0].metadata["section"], "Final")
        self.assertEqual(docs[0].metadata["permalink"], PASSAGE["permalink"])
        self.assertEqual(docs[0].metadata["revision_id"], 1)
        self.assertEqual(Fake.calls[-1]["body"], {"query": "who won", "limit": 2})

    @unittest.skipUnless(HAVE_LI, "llama-index-core not installed")
    def test_llamaindex(self):
        from wikivectors.llamaindex import WikiVectorsRetriever
        r = WikiVectorsRetriever(api_key="wv_live_test", k=2, base_url=self.base)
        nodes = r.retrieve("who won")
        self.assertEqual(nodes[0].node.text, PASSAGE["text"])
        self.assertEqual(nodes[0].score, 0.9)
        self.assertEqual(nodes[0].node.metadata["section"], "Final")
        self.assertEqual(nodes[0].node.metadata["url"], PASSAGE["url"])
        self.assertEqual(Fake.calls[-1]["body"], {"query": "who won", "limit": 2})

    # Other retrievers' names for the result count were dropped without a word
    # by LangChain (top_k=10 gave 5; top_k_results is LangChain's own
    # WikipediaRetriever's name) and gave a bare TypeError in LlamaIndex
    # (similarity_top_k). Found 2026-12-10. Each now names k.
    GUESSES = ("top_k", "top_k_results", "similarity_top_k", "limit", "num_results", "max_results", "n")

    def _says_k(self, cls, name, value=10):
        with self.assertRaises(TypeError) as ctx:
            cls(api_key="wv_live_test", base_url=self.base, **{name: value})
        self.assertIn(f'WikiVectorsRetriever has no option "{name}". Use k=10', str(ctx.exception))

    @unittest.skipUnless(HAVE_LC, "langchain-core not installed")
    def test_langchain_count_names_say_k(self):
        from wikivectors.langchain import WikiVectorsRetriever
        for name in self.GUESSES:
            self._says_k(WikiVectorsRetriever, name)
        self._says_k(WikiVectorsRetriever, "search_kwargs", {"k": 10})
        # LangChain's own fields still work.
        WikiVectorsRetriever(api_key="wv_live_test", base_url=self.base, tags=["x"], metadata={"a": 1})

    @unittest.skipUnless(HAVE_LI, "llama-index-core not installed")
    def test_llamaindex_count_names_say_k(self):
        from wikivectors.llamaindex import WikiVectorsRetriever
        for name in self.GUESSES:
            self._says_k(WikiVectorsRetriever, name)
        WikiVectorsRetriever(api_key="wv_live_test", base_url=self.base, verbose=True)

    @unittest.skipUnless(HAVE_HAYSTACK, "haystack-ai not installed")
    def test_haystack_retriever_pipeline_and_serialization(self):
        from haystack import Document, Pipeline
        from haystack.utils import Secret
        from wikivectors.haystack import WikiVectorsRetriever

        r = WikiVectorsRetriever(api_key="wv_live_test", top_k=2, base_url=self.base)
        out = r.run(query="who won")
        docs = out["documents"]
        self.assertEqual(len(docs), 1)
        self.assertIsInstance(docs[0], Document)
        self.assertEqual(docs[0].id, str(PASSAGE["passage_id"]))
        self.assertEqual(docs[0].content, PASSAGE["text"])
        self.assertEqual(docs[0].score, 0.9)
        self.assertEqual(docs[0].meta["section"], "Final")
        self.assertEqual(docs[0].meta["permalink"], PASSAGE["permalink"])
        self.assertEqual(docs[0].meta["revision_id"], 1)
        self.assertEqual(Fake.calls[-1]["body"], {"query": "who won", "limit": 2})

        r.run(query="who won", top_k=4, max_age_days=30, min_match=0.6)
        self.assertEqual(
            Fake.calls[-1]["body"],
            {"query": "who won", "limit": 4, "max_age_days": 30, "min_match": 0.6},
        )

        # Works inside a real Haystack Pipeline (sync and async).
        pipe = Pipeline()
        pipe.add_component("retriever", r)
        p_out = pipe.run({"retriever": {"query": "who won"}})
        self.assertEqual(p_out["retriever"]["documents"][0].content, PASSAGE["text"])
        if hasattr(pipe, "run_async"):
            pa_out = asyncio.run(pipe.run_async({"retriever": {"query": "who won", "top_k": 3}}))
            self.assertEqual(pa_out["retriever"]["documents"][0].content, PASSAGE["text"])
            self.assertEqual(Fake.calls[-1]["body"], {"query": "who won", "limit": 3})

        # Secret.from_env_var round-trips cleanly via to_dict / from_dict.
        env_r = WikiVectorsRetriever(
            api_key=Secret.from_env_var("WIKIVECTORS_KEY"),
            top_k=3,
            base_url=self.base,
            max_age_days=14,
            min_match=0.65,
        )
        restored = WikiVectorsRetriever.from_dict(env_r.to_dict())
        self.assertEqual(restored.top_k, 3)
        self.assertEqual(restored.base_url, self.base)
        self.assertEqual(restored.max_age_days, 14)
        self.assertEqual(restored.min_match, 0.65)

        # Raw token string is wrapped in Secret.from_token so to_dict() refuses to leak it.
        with self.assertRaises(ValueError):
            r.to_dict()

    @unittest.skipUnless(HAVE_HAYSTACK, "haystack-ai not installed")
    def test_haystack_option_hints(self):
        from wikivectors.haystack import WikiVectorsRetriever

        for name in ("k", "limit", "top_k_results", "similarity_top_k", "max_results"):
            with self.assertRaises(TypeError) as ctx:
                WikiVectorsRetriever(api_key="wv_live_test", base_url=self.base, **{name: 10})
            self.assertIn("top_k=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            WikiVectorsRetriever(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))

    @unittest.skipUnless(HAVE_DSPY, "dspy not installed")
    def test_dspy_retriever_direct_and_configured(self):
        import dspy
        from wikivectors.dspy import WikiVectorsRM

        rm = WikiVectorsRM(api_key="wv_live_test", k=2, base_url=self.base)
        self.assertIsInstance(rm, dspy.Retrieve)
        hits = rm("who won")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].text, PASSAGE["text"])
        self.assertEqual(hits[0].title, PASSAGE["title"])
        self.assertEqual(hits[0].section, "Final")
        self.assertEqual(hits[0].permalink, PASSAGE["permalink"])
        self.assertEqual(hits[0].revision_id, 1)
        self.assertEqual(hits[0].score, 0.9)
        self.assertIn("2026 FIFA World Cup", hits[0].long_text)
        self.assertIn(PASSAGE["permalink"], hits[0].long_text)
        self.assertEqual(Fake.calls[-1]["body"], {"query": "who won", "limit": 2})

        # Multi-query and per-call overrides (k, max_age_days, min_match).
        multi = rm(["who won", ""], k=4, max_age_days=30, min_match=0.6)
        self.assertEqual(len(multi), 1)
        self.assertEqual(
            Fake.calls[-1]["body"],
            {"query": "who won", "limit": 4, "max_age_days": 30, "min_match": 0.6},
        )

        # include_source=False keeps raw paragraph text in long_text.
        raw_rm = WikiVectorsRM(api_key="wv_live_test", k=2, base_url=self.base, include_source=False)
        self.assertEqual(raw_rm("who won")[0].long_text, PASSAGE["text"])

        # Works globally via dspy.context(rm=...) + dspy.Retrieve(k=...).
        with dspy.context(rm=rm):
            pred = dspy.Retrieve(k=3)("who won")
        self.assertEqual(len(pred.passages), 1)
        self.assertIn(PASSAGE["text"], pred.passages[0])
        self.assertIn(PASSAGE["permalink"], pred.passages[0])
        self.assertEqual(Fake.calls[-1]["body"], {"query": "who won", "limit": 3})

        # dump_state / load_state round-trip k cleanly.
        self.assertEqual(rm.dump_state(), {"k": 2})
        rm.load_state({"k": 6})
        self.assertEqual(rm.k, 6)

    @unittest.skipUnless(HAVE_DSPY, "dspy not installed")
    def test_dspy_option_hints(self):
        from wikivectors.dspy import WikiVectorsRM

        for name in ("top_k", "limit", "top_k_results", "similarity_top_k", "max_results"):
            with self.assertRaises(TypeError) as ctx:
                WikiVectorsRM(api_key="wv_live_test", base_url=self.base, **{name: 10})
            self.assertIn("k=", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            WikiVectorsRM(apiKey="wv_live_test", base_url=self.base)
        self.assertIn("Did you mean api_key=", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
