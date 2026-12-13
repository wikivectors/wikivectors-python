"""Google ADK (Agent Development Kit) tools and BaseToolset. pip install "wikivectors[google-adk]"

    from google.adk.agents import LlmAgent
    from wikivectors.google_adk import wikivectors_toolset

    agent = LlmAgent(
        name="wikipedia_researcher",
        model="gemini-2.5-flash",
        instruction="Verify facts using your Wikipedia tools and cite the permalink.",
        tools=[wikivectors_toolset(limit=3)],  # search, pages, answer, checks, facts
    )

Or pass the list of FunctionTool objects directly to `LlmAgent(..., tools=wikivectors_tools(limit=3))`.
"""

import asyncio
from typing import Annotated, Any, Dict, Iterable, List, Literal, Optional

from google.adk.tools import FunctionTool
from google.adk.tools.base_toolset import BaseToolset
from pydantic import BaseModel, ConfigDict, Field

from ._tools import _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, _check_options

CheckType = Literal["yes_no", "choice", "number", "text"]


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


def _build_search_tool(wv: WikiVectors, default_limit: int = 5) -> FunctionTool:
    async def search_wikipedia(
        query: Annotated[str, Field(description="What to look for, as a question or a few words.")],
        limit: Annotated[
            Optional[int],
            Field(description=f"Paragraphs to return (1 to 10, default {default_limit})."),
        ] = None,
    ) -> Dict[str, Any]:
        """Search current English Wikipedia in plain English. Returns the best-matching paragraphs, each with its page title, section, link, permalink and revision. Use it for facts, people, places, events and anything that may have changed recently. Cite the url or permalink of each paragraph you use."""
        return await asyncio.to_thread(run_search, wv, query, limit=limit, default_limit=default_limit)

    return FunctionTool(search_wikipedia)


def _build_pages_tool(wv: WikiVectors) -> FunctionTool:
    async def get_wikipedia_pages(
        titles: Annotated[List[str], Field(description='Page titles, e.g. ["Ada Lovelace"] (1 to 20).')],
    ) -> Dict[str, Any]:
        """Look up English Wikipedia pages by exact title (redirects are followed). Returns each page's short description and opening text, link, permalink and revision, or found: false."""
        return await asyncio.to_thread(run_pages, wv, titles)

    return FunctionTool(get_wikipedia_pages)


def _build_answer_tool(wv: WikiVectors) -> FunctionTool:
    async def answer_wikipedia_question(
        question: Annotated[str, Field(description="The factual question, in plain English.")],
    ) -> Dict[str, Any]:
        """Get a short answer to a factual question from current English Wikipedia, with the paragraphs it cites. Says answered: false rather than guess."""
        return await asyncio.to_thread(run_answer, wv, question)

    return FunctionTool(answer_wikipedia_question)


def _build_checks_tool(wv: WikiVectors) -> FunctionTool:
    async def check_wikipedia_claims(
        checks: Annotated[
            List[_CheckItem],
            Field(description="1 to 10 questions or claims to check in parallel."),
        ],
        type: Annotated[
            Optional[CheckType],
            Field(description="Default answer type (yes_no, choice, number, or text) for checks that omit one."),
        ] = None,
    ) -> Dict[str, Any]:
        """Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia (yes_no, choice, number or text). Each check returns a typed value and cited passages, or answered: false."""
        return await asyncio.to_thread(run_checks, wv, checks, type=type)

    return FunctionTool(check_wikipedia_claims)


def _build_facts_tool(wv: WikiVectors) -> FunctionTool:
    async def get_wikipedia_page_facts(
        title: Annotated[str, Field(description='Exact Wikipedia page title, e.g. "Ada Lovelace".')],
        as_of: Annotated[
            Optional[str],
            Field(description="Optional date (YYYY-MM-DD) for a past revision's infobox."),
        ] = None,
    ) -> Dict[str, Any]:
        """Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.). Pass as_of (YYYY-MM-DD) for the infobox as Wikipedia had it on that date."""
        return await asyncio.to_thread(run_facts, wv, title, as_of=as_of)

    return FunctionTool(get_wikipedia_page_facts)


def _search_wikipedia_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    client: Optional[WikiVectors] = None,
) -> FunctionTool:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_search_tool(wv, default_limit=limit)


def _get_wikipedia_pages_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionTool:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_pages_tool(wv)


def _answer_wikipedia_question_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionTool:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_answer_tool(wv)


def _check_wikipedia_claims_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionTool:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_checks_tool(wv)


def _get_wikipedia_page_facts_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionTool:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_facts_tool(wv)


def _wikivectors_tools(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> List[FunctionTool]:
    """Return Google ADK FunctionTool objects backed by one WikiVectors client.

    Tools: search_wikipedia, get_wikipedia_pages, answer_wikipedia_question,
    check_wikipedia_claims, get_wikipedia_page_facts. Pass `only=[...]` to keep
    a subset.
    """
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    all_tools: Dict[str, FunctionTool] = {
        "search_wikipedia": _build_search_tool(wv, default_limit=limit),
        "get_wikipedia_pages": _build_pages_tool(wv),
        "answer_wikipedia_question": _build_answer_tool(wv),
        "check_wikipedia_claims": _build_checks_tool(wv),
        "get_wikipedia_page_facts": _build_facts_tool(wv),
    }
    if only is None:
        return list(all_tools.values())
    out: List[FunctionTool] = []
    for name in only:
        if name not in all_tools:
            raise ValueError(f"wikivectors_tools: unknown tool {name!r}; use {', '.join(all_tools)}")
        out.append(all_tools[name])
    return out


class WikiVectorsToolset(BaseToolset):
    """Google ADK BaseToolset backed by one WikiVectors client.

    Pass directly to `LlmAgent(..., tools=[WikiVectorsToolset(limit=3)])` or via
    `wikivectors_toolset(limit=3)`. Supports ADK's `tool_filter` and
    `tool_name_prefix`, as well as WikiVectors' `only=[...]`.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: Optional[float] = None,
        limit: int = 5,
        only: Optional[Iterable[str]] = None,
        client: Optional[WikiVectors] = None,
        tool_filter: Optional[Any] = None,
        tool_name_prefix: Optional[str] = None,
    ) -> None:
        super().__init__(tool_filter=tool_filter, tool_name_prefix=tool_name_prefix)
        self._tools: List[FunctionTool] = _wikivectors_tools(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            limit=limit,
            only=only,
            client=client,
        )

    async def get_tools(self, readonly_context: Optional[Any] = None) -> List[Any]:
        return [t for t in self._tools if self._is_tool_selected(t, readonly_context)]


def _wikivectors_toolset(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
    tool_filter: Optional[Any] = None,
    tool_name_prefix: Optional[str] = None,
) -> WikiVectorsToolset:
    """Return a Google ADK BaseToolset containing WikiVectors tools.

    Pass directly to `LlmAgent(..., tools=[wikivectors_toolset(limit=3)])`.
    """
    return WikiVectorsToolset(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        limit=limit,
        only=only,
        client=client,
        tool_filter=tool_filter,
        tool_name_prefix=tool_name_prefix,
    )


search_wikipedia_tool = _check_options(_search_wikipedia_tool, "search_wikipedia_tool")
get_wikipedia_pages_tool = _check_options(_get_wikipedia_pages_tool, "get_wikipedia_pages_tool")
answer_wikipedia_question_tool = _check_options(_answer_wikipedia_question_tool, "answer_wikipedia_question_tool")
check_wikipedia_claims_tool = _check_options(_check_wikipedia_claims_tool, "check_wikipedia_claims_tool")
get_wikipedia_page_facts_tool = _check_options(_get_wikipedia_page_facts_tool, "get_wikipedia_page_facts_tool")
wikivectors_tools = _check_options(_wikivectors_tools, "wikivectors_tools")
wikivectors_toolset = _check_options(_wikivectors_toolset, "wikivectors_toolset")

__all__ = [
    "WikiVectorsToolset",
    "search_wikipedia_tool",
    "get_wikipedia_pages_tool",
    "answer_wikipedia_question_tool",
    "check_wikipedia_claims_tool",
    "get_wikipedia_page_facts_tool",
    "wikivectors_tools",
    "wikivectors_toolset",
]
