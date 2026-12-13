"""LlamaIndex retriever and agent tool spec. pip install "wikivectors[llamaindex]"

Retriever:
    from wikivectors.llamaindex import WikiVectorsRetriever
    nodes = WikiVectorsRetriever(k=3).retrieve("who won the 2026 FIFA World Cup")

Agent tools:
    from wikivectors.llamaindex import WikiVectorsToolSpec
    tools = WikiVectorsToolSpec().to_tool_list()
"""

from typing import Any, Dict, List, Literal, Optional

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from ._tools import _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, _check_options, _check_retriever_kwargs

META = ("title", "section", "url", "permalink", "revision_id", "attribution")
CheckType = Literal["yes_no", "choice", "number", "text"]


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


class WikiVectorsToolSpec(BaseToolSpec):
    """LlamaIndex ToolSpec for current English Wikipedia (replaces WikipediaToolSpec).

    Call `.to_tool_list()` to get FunctionTool objects for an agent, or pass
    `spec_functions=["search_wikipedia", "answer_wikipedia_question"]` for a subset.
    """

    spec_functions = [
        "search_wikipedia",
        "get_wikipedia_pages",
        "answer_wikipedia_question",
        "check_wikipedia_claims",
        "get_wikipedia_page_facts",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: Optional[float] = None,
        limit: int = 5,
        client: Optional[WikiVectors] = None,
    ) -> None:
        self._wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
        self.limit = limit

    def search_wikipedia(self, query: str, limit: Optional[int] = None) -> Dict[str, Any]:
        """Search current English Wikipedia in plain English.

        Returns the best-matching paragraphs, each with its page title, section,
        link and revision. Cite the url of each paragraph you use.

        Args:
            query: What to look for, as a question or a few words.
            limit: Paragraphs to return (1 to 10; defaults to the spec limit).
        """
        return run_search(self._wv, query, limit=limit, default_limit=self.limit)

    def get_wikipedia_pages(self, titles: List[str]) -> Dict[str, Any]:
        """Look up English Wikipedia pages by exact title (redirects are followed).

        Returns each page's short description and opening text with its link and
        revision, or found: false.

        Args:
            titles: One or more exact Wikipedia page titles, e.g. ["Ada Lovelace"].
        """
        return run_pages(self._wv, titles)

    def answer_wikipedia_question(self, question: str) -> Dict[str, Any]:
        """Get a short answer to a factual question from current English Wikipedia.

        Returns the short answer and the paragraphs it cites, or answered: false
        rather than guessing.

        Args:
            question: The factual question, in plain English.
        """
        return run_answer(self._wv, question)

    def check_wikipedia_claims(
        self,
        checks: List[Dict[str, Any]],
        type: Optional[CheckType] = None,
    ) -> Dict[str, Any]:
        """Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia.

        Each item in `checks` is a dict with `question` and optional `name`, `type`
        ("yes_no", "choice", "number", "text") and `options` (for "choice").

        Args:
            checks: 1 to 10 question/claim dicts to check in parallel.
            type: Optional default type for checks that omit one.
        """
        return run_checks(self._wv, checks, type=type)

    def get_wikipedia_page_facts(self, title: str, as_of: Optional[str] = None) -> Dict[str, Any]:
        """Read a Wikipedia page's infobox as structured facts (born, died, population, founders).

        Args:
            title: Exact Wikipedia page title, e.g. "Ada Lovelace".
            as_of: Optional date (YYYY-MM-DD) for a past revision's infobox.
        """
        return run_facts(self._wv, title, as_of=as_of)


WikiVectorsToolSpec.__init__ = _check_options(WikiVectorsToolSpec.__init__, "WikiVectorsToolSpec")

__all__ = ["WikiVectorsRetriever", "WikiVectorsToolSpec"]
