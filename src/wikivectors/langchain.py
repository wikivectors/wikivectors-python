"""LangChain retriever. pip install "wikivectors[langchain]"

    from wikivectors.langchain import WikiVectorsRetriever
    docs = WikiVectorsRetriever(k=3).invoke("who won the 2026 FIFA World Cup")
"""

from typing import Any, List, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import PrivateAttr

from .client import DEFAULT_BASE_URL, WikiVectors, _check_retriever_kwargs

META = ("title", "url", "permalink", "revision_id", "attribution", "score", "passage_id")


class WikiVectorsRetriever(BaseRetriever):
    """Fresh English Wikipedia paragraphs, each with its link and revision. Each call is one search."""

    api_key: Optional[str] = None
    k: int = 5
    base_url: str = DEFAULT_BASE_URL
    _client: Any = PrivateAttr(default=None)

    def __init__(self, **data: Any) -> None:
        _check_retriever_kwargs(data)
        super().__init__(**data)

    def model_post_init(self, __context: Any) -> None:
        self._client = WikiVectors(api_key=self.api_key, base_url=self.base_url)

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        return [
            Document(page_content=p["text"], metadata={k: p[k] for k in META if k in p})
            for p in self._client.search(query, limit=self.k)
        ]
