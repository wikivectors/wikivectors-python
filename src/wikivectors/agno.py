"""Agno agent toolkit and tools. pip install "wikivectors[agno]"

    from agno.agent import Agent
    from wikivectors.agno import wikivectors_toolkit

    agent = Agent(
        instructions="Verify facts using your Wikipedia tools and cite the permalink.",
        tools=[wikivectors_toolkit(limit=3)],  # search, pages, answer, checks, facts
    )
    agent.print_response("Who won the 2026 FIFA World Cup?")

Or instantiate `WikiVectorsTools(limit=3)` directly, or pass `tools=wikivectors_tools(limit=3)`.
"""

import asyncio
import json
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from agno.tools import Function, Toolkit
from pydantic import BaseModel, ConfigDict, Field

from ._tools import _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, _check_options

CheckType = Literal["yes_no", "choice", "number", "text"]

_DEFAULT_INSTRUCTIONS = (
    "Use the WikiVectors Wikipedia tools to verify facts against current English Wikipedia. "
    "Cite the url or permalink returned by the tools and attribute Wikipedia (CC BY-SA 4.0)."
)


class _CheckItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(
        default=None,
        description='Optional label echoed back (e.g. "born").',
    )
    question: str = Field(description="The question or claim to check.")
    type: Optional[CheckType] = Field(
        default=None,
        description="Answer type: yes_no, choice, number, or text.",
    )
    options: Optional[List[str]] = Field(
        default=None,
        description='Choices when type is "choice" (2 to 10 items).',
    )


def _dump(data: Dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


def _build_search_tool(wv: WikiVectors, default_limit: int = 5) -> Function:
    def search_wikipedia(query: str, limit: Optional[int] = None) -> str:
        """Search current English Wikipedia in plain English. Returns the best-matching paragraphs,
        each with its page title, section, link, permalink and revision. Use it for facts, people,
        places, events and anything that may have changed recently. Cite the url or permalink of
        each paragraph you use.

        Args:
            query: What to look for, as a question or a few words.
            limit: Paragraphs to return (1 to 10).
        """
        return _dump(run_search(wv, query, limit=limit, default_limit=default_limit))

    return Function.from_callable(search_wikipedia, name="search_wikipedia")


def _build_pages_tool(wv: WikiVectors) -> Function:
    def get_wikipedia_pages(titles: List[str]) -> str:
        """Look up English Wikipedia pages by exact title (redirects are followed). Returns each
        page's short description and opening text, link, permalink and revision, or found: false.

        Args:
            titles: Page titles, e.g. ["Ada Lovelace"] (1 to 20).
        """
        return _dump(run_pages(wv, titles))

    return Function.from_callable(get_wikipedia_pages, name="get_wikipedia_pages")


def _build_answer_tool(wv: WikiVectors) -> Function:
    def answer_wikipedia_question(question: str) -> str:
        """Get a short answer to a factual question from current English Wikipedia, with the
        paragraphs it cites. Says answered: false rather than guess.

        Args:
            question: The factual question, in plain English.
        """
        return _dump(run_answer(wv, question))

    return Function.from_callable(answer_wikipedia_question, name="answer_wikipedia_question")


def _build_checks_tool(wv: WikiVectors) -> Function:
    def check_wikipedia_claims(
        checks: List[_CheckItem],
        type: Optional[CheckType] = None,
    ) -> str:
        """Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia
        (yes_no, choice, number or text). Each check returns a typed value and cited passages, or
        answered: false.

        Args:
            checks: 1 to 10 questions or claims to check in parallel.
            type: Default answer type (yes_no, choice, number, or text) for checks that omit one.
        """
        return _dump(run_checks(wv, checks, type=type))

    return Function.from_callable(check_wikipedia_claims, name="check_wikipedia_claims")


def _build_facts_tool(wv: WikiVectors) -> Function:
    def get_wikipedia_page_facts(title: str, as_of: Optional[str] = None) -> str:
        """Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.).
        Pass as_of (YYYY-MM-DD) for the infobox as Wikipedia had it on that date.

        Args:
            title: Exact Wikipedia page title, e.g. "Ada Lovelace".
            as_of: Optional date (YYYY-MM-DD) for a past revision's infobox.
        """
        return _dump(run_facts(wv, title, as_of=as_of))

    return Function.from_callable(get_wikipedia_page_facts, name="get_wikipedia_page_facts")


def _search_wikipedia_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    client: Optional[WikiVectors] = None,
) -> Function:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_search_tool(wv, default_limit=limit)


def _get_wikipedia_pages_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> Function:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_pages_tool(wv)


def _answer_wikipedia_question_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> Function:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_answer_tool(wv)


def _check_wikipedia_claims_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> Function:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_checks_tool(wv)


def _get_wikipedia_page_facts_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> Function:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_facts_tool(wv)


def _wikivectors_tools(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> List[Function]:
    """Return Agno Function tools backed by one WikiVectors client.

    Tools: search_wikipedia, get_wikipedia_pages, answer_wikipedia_question,
    check_wikipedia_claims, get_wikipedia_page_facts. Pass `only=[...]` to keep
    a subset.
    """
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    all_tools: Dict[str, Function] = {
        "search_wikipedia": _build_search_tool(wv, default_limit=limit),
        "get_wikipedia_pages": _build_pages_tool(wv),
        "answer_wikipedia_question": _build_answer_tool(wv),
        "check_wikipedia_claims": _build_checks_tool(wv),
        "get_wikipedia_page_facts": _build_facts_tool(wv),
    }
    if only is None:
        return list(all_tools.values())
    out: List[Function] = []
    for name in only:
        if name not in all_tools:
            raise ValueError(f"wikivectors_tools: unknown tool {name!r}; use {', '.join(all_tools)}")
        out.append(all_tools[name])
    return out


class WikiVectorsTools(Toolkit):
    """Agno Toolkit backed by one WikiVectors client (sync + async).

    Pass directly to `Agent(..., tools=[WikiVectorsTools(limit=3)])` or via
    `wikivectors_toolkit(limit=3)`. Supports `only=[...]` as well as Agno's
    native Toolkit options (`include_tools`, `exclude_tools`, `cache_results`,
    `add_instructions`, etc.).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: Optional[float] = None,
        limit: int = 5,
        only: Optional[Iterable[str]] = None,
        client: Optional[WikiVectors] = None,
        name: str = "wikivectors",
        instructions: Optional[str] = _DEFAULT_INSTRUCTIONS,
        **kwargs: Any,
    ) -> None:
        self._wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
        self._default_limit = limit

        sync_map: Dict[str, Callable[..., Any]] = {
            "search_wikipedia": self.search_wikipedia,
            "get_wikipedia_pages": self.get_wikipedia_pages,
            "answer_wikipedia_question": self.answer_wikipedia_question,
            "check_wikipedia_claims": self.check_wikipedia_claims,
            "get_wikipedia_page_facts": self.get_wikipedia_page_facts,
        }
        async_map: Dict[str, Tuple[Callable[..., Any], str]] = {
            "search_wikipedia": (self.asearch_wikipedia, "search_wikipedia"),
            "get_wikipedia_pages": (self.aget_wikipedia_pages, "get_wikipedia_pages"),
            "answer_wikipedia_question": (self.aanswer_wikipedia_question, "answer_wikipedia_question"),
            "check_wikipedia_claims": (self.acheck_wikipedia_claims, "check_wikipedia_claims"),
            "get_wikipedia_page_facts": (self.aget_wikipedia_page_facts, "get_wikipedia_page_facts"),
        }

        if only is None:
            selected_names = list(sync_map.keys())
        else:
            selected_names = []
            for tool_name in only:
                if tool_name not in sync_map:
                    raise ValueError(
                        f"WikiVectorsTools: unknown tool {tool_name!r}; use {', '.join(sync_map)}"
                    )
                selected_names.append(tool_name)

        tools: Sequence[Callable[..., Any]] = [sync_map[n] for n in selected_names]
        async_tools: Sequence[Tuple[Callable[..., Any], str]] = [async_map[n] for n in selected_names]

        super().__init__(
            name=name,
            tools=tools,
            async_tools=async_tools,
            instructions=instructions,
            timeout=timeout,  # type: ignore[arg-type]
            **kwargs,
        )

    def search_wikipedia(self, query: str, limit: Optional[int] = None) -> str:
        """Search current English Wikipedia in plain English. Returns the best-matching paragraphs,
        each with its page title, section, link, permalink and revision. Use it for facts, people,
        places, events and anything that may have changed recently. Cite the url or permalink of
        each paragraph you use.

        Args:
            query: What to look for, as a question or a few words.
            limit: Paragraphs to return (1 to 10).
        """
        return _dump(run_search(self._wv, query, limit=limit, default_limit=self._default_limit))

    async def asearch_wikipedia(self, query: str, limit: Optional[int] = None) -> str:
        """Search current English Wikipedia in plain English. Returns the best-matching paragraphs,
        each with its page title, section, link, permalink and revision. Use it for facts, people,
        places, events and anything that may have changed recently. Cite the url or permalink of
        each paragraph you use.

        Args:
            query: What to look for, as a question or a few words.
            limit: Paragraphs to return (1 to 10).
        """
        return _dump(
            await asyncio.to_thread(run_search, self._wv, query, limit=limit, default_limit=self._default_limit)
        )

    def get_wikipedia_pages(self, titles: List[str]) -> str:
        """Look up English Wikipedia pages by exact title (redirects are followed). Returns each
        page's short description and opening text, link, permalink and revision, or found: false.

        Args:
            titles: Page titles, e.g. ["Ada Lovelace"] (1 to 20).
        """
        return _dump(run_pages(self._wv, titles))

    async def aget_wikipedia_pages(self, titles: List[str]) -> str:
        """Look up English Wikipedia pages by exact title (redirects are followed). Returns each
        page's short description and opening text, link, permalink and revision, or found: false.

        Args:
            titles: Page titles, e.g. ["Ada Lovelace"] (1 to 20).
        """
        return _dump(await asyncio.to_thread(run_pages, self._wv, titles))

    def answer_wikipedia_question(self, question: str) -> str:
        """Get a short answer to a factual question from current English Wikipedia, with the
        paragraphs it cites. Says answered: false rather than guess.

        Args:
            question: The factual question, in plain English.
        """
        return _dump(run_answer(self._wv, question))

    async def aanswer_wikipedia_question(self, question: str) -> str:
        """Get a short answer to a factual question from current English Wikipedia, with the
        paragraphs it cites. Says answered: false rather than guess.

        Args:
            question: The factual question, in plain English.
        """
        return _dump(await asyncio.to_thread(run_answer, self._wv, question))

    def check_wikipedia_claims(
        self,
        checks: List[_CheckItem],
        type: Optional[CheckType] = None,
    ) -> str:
        """Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia
        (yes_no, choice, number or text). Each check returns a typed value and cited passages, or
        answered: false.

        Args:
            checks: 1 to 10 questions or claims to check in parallel.
            type: Default answer type (yes_no, choice, number, or text) for checks that omit one.
        """
        return _dump(run_checks(self._wv, checks, type=type))

    async def acheck_wikipedia_claims(
        self,
        checks: List[_CheckItem],
        type: Optional[CheckType] = None,
    ) -> str:
        """Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia
        (yes_no, choice, number or text). Each check returns a typed value and cited passages, or
        answered: false.

        Args:
            checks: 1 to 10 questions or claims to check in parallel.
            type: Default answer type (yes_no, choice, number, or text) for checks that omit one.
        """
        return _dump(await asyncio.to_thread(run_checks, self._wv, checks, type=type))

    def get_wikipedia_page_facts(self, title: str, as_of: Optional[str] = None) -> str:
        """Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.).
        Pass as_of (YYYY-MM-DD) for the infobox as Wikipedia had it on that date.

        Args:
            title: Exact Wikipedia page title, e.g. "Ada Lovelace".
            as_of: Optional date (YYYY-MM-DD) for a past revision's infobox.
        """
        return _dump(run_facts(self._wv, title, as_of=as_of))

    async def aget_wikipedia_page_facts(self, title: str, as_of: Optional[str] = None) -> str:
        """Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.).
        Pass as_of (YYYY-MM-DD) for the infobox as Wikipedia had it on that date.

        Args:
            title: Exact Wikipedia page title, e.g. "Ada Lovelace".
            as_of: Optional date (YYYY-MM-DD) for a past revision's infobox.
        """
        return _dump(await asyncio.to_thread(run_facts, self._wv, title, as_of=as_of))


def _wikivectors_toolkit(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
    include_tools: Optional[List[str]] = None,
    exclude_tools: Optional[List[str]] = None,
    cache_results: bool = False,
    cache_ttl: int = 3600,
    add_instructions: bool = False,
    instructions: Optional[str] = _DEFAULT_INSTRUCTIONS,
) -> WikiVectorsTools:
    """Return an Agno Toolkit containing WikiVectors tools (sync + async).

    Pass directly to `Agent(..., tools=[wikivectors_toolkit(limit=3)])`.
    """
    return WikiVectorsTools(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        limit=limit,
        only=only,
        client=client,
        include_tools=include_tools,
        exclude_tools=exclude_tools,
        cache_results=cache_results,
        cache_ttl=cache_ttl,
        add_instructions=add_instructions,
        instructions=instructions,
    )


search_wikipedia_tool = _check_options(_search_wikipedia_tool, "search_wikipedia_tool")
get_wikipedia_pages_tool = _check_options(_get_wikipedia_pages_tool, "get_wikipedia_pages_tool")
answer_wikipedia_question_tool = _check_options(_answer_wikipedia_question_tool, "answer_wikipedia_question_tool")
check_wikipedia_claims_tool = _check_options(_check_wikipedia_claims_tool, "check_wikipedia_claims_tool")
get_wikipedia_page_facts_tool = _check_options(_get_wikipedia_page_facts_tool, "get_wikipedia_page_facts_tool")
wikivectors_tools = _check_options(_wikivectors_tools, "wikivectors_tools")
wikivectors_toolkit = _check_options(_wikivectors_toolkit, "wikivectors_toolkit")

__all__ = [
    "WikiVectorsTools",
    "search_wikipedia_tool",
    "get_wikipedia_pages_tool",
    "answer_wikipedia_question_tool",
    "check_wikipedia_claims_tool",
    "get_wikipedia_page_facts_tool",
    "wikivectors_tools",
    "wikivectors_toolkit",
]
