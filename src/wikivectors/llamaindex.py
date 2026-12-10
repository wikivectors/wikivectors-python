"""LlamaIndex retriever. pip install "wikivectors[llamaindex]"

    from wikivectors.llamaindex import WikiVectorsRetriever
    nodes = WikiVectorsRetriever(k=3).retrieve("who won the 2026 FIFA World Cup")
"""

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, TextNode

from .client import DEFAULT_BASE_URL, WikiVectors, _check_retriever_kwargs

META = ("title", "url", "permalink", "revision_id", "attribution")


class WikiVectorsRetriever(BaseRetriever):
    """Fresh English Wikipedia paragraphs, each with its link and revision. Each call is one search."""

    def __init__(self, api_key=None, k=5, base_url=DEFAULT_BASE_URL, **kwargs):
        _check_retriever_kwargs(kwargs)
        self._wv = WikiVectors(api_key=api_key, base_url=base_url)
        self.k = k
        super().__init__(**kwargs)

    def _retrieve(self, query_bundle):
        return [
            NodeWithScore(
                score=p.get("score"),
                node=TextNode(text=p["text"], id_=str(p.get("passage_id", "")) or None,
                              metadata={k: p[k] for k in META if k in p}),
            )
            for p in self._wv.search(query_bundle.query_str, limit=self.k)
        ]
