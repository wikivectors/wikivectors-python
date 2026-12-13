"""LangChain retriever and agent tools. pip install "wikivectors[langchain]"

Retriever:
    from wikivectors.langchain import WikiVectorsRetriever
    docs = WikiVectorsRetriever(k=3).invoke("who won the 2026 FIFA World Cup")

Agent tools:
    from wikivectors.langchain import wikivectors_tools
    tools = wikivectors_tools()  # search, pages, answer, checks, facts
"""

from typing import Any, Dict, Iterable, List, Literal, Optional, Type

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from ._tools import _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, _check_options, _check_retriever_kwargs

META = ("title", "section", "url", "permalink", "revision_id", "attribution", "score", "passage_id")
CheckType = Literal["yes_no", "choice", "number", "text"]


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


class _SearchInput(BaseModel):
    query: str = Field(description="What to look for, as a question or a few words.")
    limit: Optional[int] = Field(default=None, ge=1, le=10, description="Paragraphs to return (1 to 10).")


class _PagesInput(BaseModel):
    titles: List[str] = Field(min_length=1, max_length=20, description='Page titles, e.g. ["Ada Lovelace"].')


class _AnswerInput(BaseModel):
    question: str = Field(description="The factual question, in plain English.")


class _CheckItem(BaseModel):
    name: Optional[str] = Field(default=None, description='Optional label echoed back (e.g. "born").')
    question: str = Field(description="The question or claim to check.")
    type: Optional[CheckType] = Field(default=None, description="Answer type: yes_no, choice, number, or text.")
    options: Optional[List[str]] = Field(default=None, description='Choices when type is "choice" (2 to 10 items).')


class _ChecksInput(BaseModel):
    checks: List[_CheckItem] = Field(min_length=1, max_length=10, description="1 to 10 questions or claims to check in parallel.")
    type: Optional[CheckType] = Field(default=None, description="Default type for checks that omit one.")


class _FactsInput(BaseModel):
    title: str = Field(description='Exact Wikipedia page title, e.g. "Ada Lovelace".')
    as_of: Optional[str] = Field(default=None, description="Optional date (YYYY-MM-DD) for a past revision's infobox.")


class _WikiVectorsTool(BaseTool):
    api_key: Optional[str] = None
    base_url: str = DEFAULT_BASE_URL
    timeout: Optional[float] = None
    client: Optional[Any] = Field(default=None, exclude=True)
    _wv: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self._wv = _make_client(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout, client=self.client)


class WikiVectorsSearchTool(_WikiVectorsTool):
    """Search current English Wikipedia paragraphs by meaning and words."""

    name: str = "search_wikipedia"
    description: str = (
        "Search current English Wikipedia in plain English. Returns the best-matching paragraphs, "
        "each with its page title, section, link and revision. Use it for facts, people, places, "
        "events and anything that may have changed recently. Cite the url of each paragraph you use."
    )
    args_schema: Type[BaseModel] = _SearchInput
    limit: int = 5

    def _run(self, query: str, limit: Optional[int] = None, **kwargs: Any) -> Dict[str, Any]:
        return run_search(self._wv, query, limit=limit, default_limit=self.limit)


class WikiVectorsPageTool(_WikiVectorsTool):
    """Look up English Wikipedia pages by exact title (redirects followed)."""

    name: str = "get_wikipedia_pages"
    description: str = (
        "Look up English Wikipedia pages by exact title (redirects are followed). Returns each "
        "page's short description and opening text with its link and revision, or found: false."
    )
    args_schema: Type[BaseModel] = _PagesInput

    def _run(self, titles: List[str], **kwargs: Any) -> Dict[str, Any]:
        return run_pages(self._wv, titles)


class WikiVectorsAnswerTool(_WikiVectorsTool):
    """Get a short cited answer from current English Wikipedia, or answered: false."""

    name: str = "answer_wikipedia_question"
    description: str = (
        "Get a short answer to a factual question from current English Wikipedia, with the "
        "paragraphs it cites. Says answered: false rather than guess."
    )
    args_schema: Type[BaseModel] = _AnswerInput

    def _run(self, question: str, **kwargs: Any) -> Dict[str, Any]:
        return run_answer(self._wv, question)


class WikiVectorsChecksTool(_WikiVectorsTool):
    """Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia."""

    name: str = "check_wikipedia_claims"
    description: str = (
        "Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia "
        "(yes_no, choice, number or text). Each check returns a typed value and cited passages, "
        "or answered: false."
    )
    args_schema: Type[BaseModel] = _ChecksInput

    def _run(self, checks: List[Any], type: Optional[CheckType] = None, **kwargs: Any) -> Dict[str, Any]:
        return run_checks(self._wv, checks, type=type)


class WikiVectorsFactsTool(_WikiVectorsTool):
    """Read a Wikipedia page's infobox as structured facts (optional as_of date)."""

    name: str = "get_wikipedia_page_facts"
    description: str = (
        "Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.). "
        "Pass as_of (YYYY-MM-DD) for the infobox as Wikipedia had it on that date."
    )
    args_schema: Type[BaseModel] = _FactsInput

    def _run(self, title: str, as_of: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        return run_facts(self._wv, title, as_of=as_of)


def _wikivectors_tools(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> List[BaseTool]:
    """Return LangChain agent tools backed by one WikiVectors client.

    Tools: search_wikipedia, get_wikipedia_pages, answer_wikipedia_question,
    check_wikipedia_claims, get_wikipedia_page_facts. Pass `only=[...]` to keep
    a subset.
    """
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    all_tools: Dict[str, BaseTool] = {
        "search_wikipedia": WikiVectorsSearchTool(client=wv, limit=limit),
        "get_wikipedia_pages": WikiVectorsPageTool(client=wv),
        "answer_wikipedia_question": WikiVectorsAnswerTool(client=wv),
        "check_wikipedia_claims": WikiVectorsChecksTool(client=wv),
        "get_wikipedia_page_facts": WikiVectorsFactsTool(client=wv),
    }
    if only is None:
        return list(all_tools.values())
    out: List[BaseTool] = []
    for name in only:
        if name not in all_tools:
            raise ValueError(f"wikivectors_tools: unknown tool {name!r}; use {', '.join(all_tools)}")
        out.append(all_tools[name])
    return out


wikivectors_tools = _check_options(_wikivectors_tools, "wikivectors_tools")

__all__ = [
    "WikiVectorsRetriever",
    "WikiVectorsSearchTool",
    "WikiVectorsPageTool",
    "WikiVectorsAnswerTool",
    "WikiVectorsChecksTool",
    "WikiVectorsFactsTool",
    "wikivectors_tools",
]
