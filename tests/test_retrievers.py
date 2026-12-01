"""LangChain and LlamaIndex retrievers, against the same fake API. Skipped when the framework isn't installed."""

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
        self.assertEqual(nodes[0].node.metadata["url"], PASSAGE["url"])
        self.assertEqual(Fake.calls[-1]["body"], {"query": "who won", "limit": 2})


if __name__ == "__main__":
    unittest.main()
