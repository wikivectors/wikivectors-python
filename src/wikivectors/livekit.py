"""LiveKit Agents FunctionTool and Toolset builders. pip install "wikivectors[livekit]"

    from livekit.agents import Agent, AgentSession
    from wikivectors.livekit import wikivectors_tools

    agent = Agent(
        instructions="Verify facts using your Wikipedia tools and cite the permalink.",
        tools=wikivectors_tools(limit=3),  # search, pages, answer, checks, facts
    )

Or pass `tools=[wikivectors_toolset(limit=3)]` (a `livekit.agents.llm.Toolset`) to
`Agent(...)` or `AgentSession(...)`.
"""

import asyncio
import json
from typing import Annotated, Any, Callable, Dict, Iterable, List, Literal, Optional

from livekit.agents import llm
from livekit.agents.llm import FunctionTool, ToolError, Toolset, function_tool
from pydantic import BaseModel, ConfigDict, Field

from ._tools import _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, WikiVectorsError, _check_options

CheckType = Literal["yes_no", "choice", "number", "text"]


def _json(data: Dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


async def _run_tool(fn: Callable[..., Dict[str, Any]], *args: Any, **kwargs: Any) -> str:
    try:
        data = await asyncio.to_thread(fn, *args, **kwargs)
    except WikiVectorsError as exc:
        raise ToolError(str(exc)) from exc
    return _json(data)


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
    @function_tool(
        name="search_wikipedia",
        description=(
            "Search current English Wikipedia in plain English. Returns the best-matching paragraphs, "
            "each with its page title, section, link, permalink and revision. Use it for facts, people, "
            "places, events and anything that may have changed recently. Cite the url or permalink of "
            "each paragraph you use."
        ),
    )
    async def search_wikipedia(
        query: Annotated[str, Field(description="What to look for, as a question or a few words.")],
        limit: Annotated[
            Optional[int],
            Field(description=f"Paragraphs to return (1 to 10, default {default_limit})."),
        ] = None,
    ) -> str:
        return await _run_tool(run_search, wv, query, limit=limit, default_limit=default_limit)

    return search_wikipedia


def _build_pages_tool(wv: WikiVectors) -> FunctionTool:
    @function_tool(
        name="get_wikipedia_pages",
        description=(
            "Look up English Wikipedia pages by exact title (redirects are followed). Returns each "
            "page's short description and opening text, link, permalink and revision, or found: false."
        ),
    )
    async def get_wikipedia_pages(
        titles: Annotated[List[str], Field(description='Page titles, e.g. ["Ada Lovelace"] (1 to 20).')],
    ) -> str:
        return await _run_tool(run_pages, wv, titles)

    return get_wikipedia_pages


def _build_answer_tool(wv: WikiVectors) -> FunctionTool:
    @function_tool(
        name="answer_wikipedia_question",
        description=(
            "Get a short answer to a factual question from current English Wikipedia, with the "
            "paragraphs it cites. Says answered: false rather than guess."
        ),
    )
    async def answer_wikipedia_question(
        question: Annotated[str, Field(description="The factual question, in plain English.")],
    ) -> str:
        return await _run_tool(run_answer, wv, question)

    return answer_wikipedia_question


def _build_checks_tool(wv: WikiVectors) -> FunctionTool:
    @function_tool(
        name="check_wikipedia_claims",
        description=(
            "Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia "
            "(yes_no, choice, number or text). Each check returns a typed value and cited passages, or "
            "answered: false."
        ),
    )
    async def check_wikipedia_claims(
        checks: Annotated[List[_CheckItem], Field(description="1 to 10 questions or claims to check in parallel.")],
        type: Annotated[
            Optional[CheckType],
            Field(description="Default answer type (yes_no, choice, number, or text) for checks that omit one."),
        ] = None,
    ) -> str:
        return await _run_tool(run_checks, wv, checks, type=type)

    return check_wikipedia_claims


def _build_facts_tool(wv: WikiVectors) -> FunctionTool:
    @function_tool(
        name="get_wikipedia_page_facts",
        description=(
            "Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.). "
            "Pass as_of (YYYY-MM-DD) for the infobox as Wikipedia had it on that date."
        ),
    )
    async def get_wikipedia_page_facts(
        title: Annotated[str, Field(description='Exact Wikipedia page title, e.g. "Ada Lovelace".')],
        as_of: Annotated[
            Optional[str],
            Field(description="Optional date (YYYY-MM-DD) for a past revision's infobox."),
        ] = None,
    ) -> str:
        return await _run_tool(run_facts, wv, title, as_of=as_of)

    return get_wikipedia_page_facts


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
    """Return LiveKit Agents FunctionTool objects backed by one WikiVectors client.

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


class WikiVectorsToolset(Toolset):
    """LiveKit Agents Toolset bundling WikiVectors' five Wikipedia tools."""

    def __init__(
        self,
        *,
        id: str = "wikivectors",
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: Optional[float] = None,
        limit: int = 5,
        only: Optional[Iterable[str]] = None,
        client: Optional[WikiVectors] = None,
    ) -> None:
        tools: List[llm.Tool | llm.Toolset] = list(
            _wikivectors_tools(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                limit=limit,
                only=only,
                client=client,
            )
        )
        super().__init__(id=id, tools=tools)


def _wikivectors_toolset(
    id: str = "wikivectors",
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> WikiVectorsToolset:
    """Return a LiveKit Agents Toolset holding the WikiVectors FunctionTool objects."""
    return WikiVectorsToolset(
        id=id,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        limit=limit,
        only=only,
        client=client,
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
