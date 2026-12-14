"""Pipecat FunctionSchema and ToolsSchema builders. pip install "wikivectors[pipecat]"

    from pipecat.processors.aggregators.llm_context import LLMContext
    from wikivectors.pipecat import wikivectors_tools

    # Pipecat 1.14+: handlers auto-register from FunctionSchema(handler=...).
    context = LLMContext(
        messages=[{"role": "system", "content": "Verify facts using Wikipedia tools and cite the permalink."}],
        tools=wikivectors_tools(limit=3),  # search, pages, answer, checks, facts
    )

Or pass `tools=wikivectors_tools_schema(limit=3)` (a `ToolsSchema`), or call
`tools = register_wikivectors_tools(llm, limit=3)` to explicitly register handlers
on `llm` (works on every Pipecat version and supports `cancel_on_interruption` /
`timeout_secs`).
"""

import asyncio
import inspect
from typing import Any, Callable, Dict, Iterable, List, Optional

try:
    from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
    from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
except ImportError:  # Pipecat < 1.14
    from pipecat.adapters.schemas.function_schema import FunctionSchema  # type: ignore[no-redef]
    from pipecat.adapters.schemas.tools_schema import ToolsSchema  # type: ignore[no-redef]

from ._tools import _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, WikiVectorsError, _check_options

_SCHEMA_ACCEPTS_HANDLER = "handler" in inspect.signature(FunctionSchema.__init__).parameters


def _make_schema(
    *,
    name: str,
    description: str,
    properties: Dict[str, Any],
    required: List[str],
    handler: Callable[..., Any],
) -> FunctionSchema:
    if _SCHEMA_ACCEPTS_HANDLER:
        return FunctionSchema(
            name=name,
            description=description,
            properties=properties,
            required=required,
            handler=handler,
        )
    schema = FunctionSchema(
        name=name,
        description=description,
        properties=properties,
        required=required,
    )
    setattr(schema, "_handler", handler)
    return schema


async def _run_tool(params: Any, fn: Callable[..., Dict[str, Any]], *args: Any, **kwargs: Any) -> None:
    try:
        data = await asyncio.to_thread(fn, *args, **kwargs)
    except WikiVectorsError as exc:
        await params.result_callback(
            {"error": str(exc), "code": exc.code, "retryable": exc.retryable}
        )
        return
    await params.result_callback(data)


def _build_search_tool(wv: WikiVectors, default_limit: int = 5) -> FunctionSchema:
    async def search_wikipedia(params: Any) -> None:
        args = params.arguments or {}
        await _run_tool(
            params,
            run_search,
            wv,
            args.get("query", ""),
            limit=args.get("limit"),
            default_limit=default_limit,
        )

    return _make_schema(
        name="search_wikipedia",
        description=(
            "Search current English Wikipedia in plain English. Returns the best-matching paragraphs, "
            "each with its page title, section, link, permalink and revision. Use it for facts, people, "
            "places, events and anything that may have changed recently. Cite the url or permalink of "
            "each paragraph you use."
        ),
        properties={
            "query": {
                "type": "string",
                "description": "What to look for, as a question or a few words.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "description": f"Paragraphs to return (1 to 10, default {default_limit}).",
            },
        },
        required=["query"],
        handler=search_wikipedia,
    )


def _build_pages_tool(wv: WikiVectors) -> FunctionSchema:
    async def get_wikipedia_pages(params: Any) -> None:
        args = params.arguments or {}
        await _run_tool(params, run_pages, wv, args.get("titles", []))

    return _make_schema(
        name="get_wikipedia_pages",
        description=(
            "Look up English Wikipedia pages by exact title (redirects are followed). Returns each "
            "page's short description and opening text, link, permalink and revision, or found: false."
        ),
        properties={
            "titles": {
                "type": "array",
                "items": {"type": "string"},
                "description": 'Page titles, e.g. ["Ada Lovelace"] (1 to 20).',
            },
        },
        required=["titles"],
        handler=get_wikipedia_pages,
    )


def _build_answer_tool(wv: WikiVectors) -> FunctionSchema:
    async def answer_wikipedia_question(params: Any) -> None:
        args = params.arguments or {}
        await _run_tool(params, run_answer, wv, args.get("question", ""))

    return _make_schema(
        name="answer_wikipedia_question",
        description=(
            "Get a short answer to a factual question from current English Wikipedia, with the "
            "paragraphs it cites. Says answered: false rather than guess."
        ),
        properties={
            "question": {
                "type": "string",
                "description": "The factual question, in plain English.",
            },
        },
        required=["question"],
        handler=answer_wikipedia_question,
    )


def _build_checks_tool(wv: WikiVectors) -> FunctionSchema:
    async def check_wikipedia_claims(params: Any) -> None:
        args = params.arguments or {}
        await _run_tool(params, run_checks, wv, args.get("checks", []), type=args.get("type"))

    return _make_schema(
        name="check_wikipedia_claims",
        description=(
            "Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia "
            "(yes_no, choice, number or text). Each check returns a typed value and cited passages, or "
            "answered: false."
        ),
        properties={
            "checks": {
                "type": "array",
                "description": "1 to 10 questions or claims to check in parallel.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": 'Optional label echoed back (e.g. "born").',
                        },
                        "question": {
                            "type": "string",
                            "description": "The question or claim to check.",
                        },
                        "type": {
                            "type": "string",
                            "enum": ["yes_no", "choice", "number", "text"],
                            "description": "Answer type: yes_no, choice, number, or text.",
                        },
                        "options": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": 'Choices when type is "choice" (2 to 10 items).',
                        },
                    },
                    "required": ["question"],
                },
            },
            "type": {
                "type": "string",
                "enum": ["yes_no", "choice", "number", "text"],
                "description": "Default answer type (yes_no, choice, number, or text) for checks that omit one.",
            },
        },
        required=["checks"],
        handler=check_wikipedia_claims,
    )


def _build_facts_tool(wv: WikiVectors) -> FunctionSchema:
    async def get_wikipedia_page_facts(params: Any) -> None:
        args = params.arguments or {}
        await _run_tool(params, run_facts, wv, args.get("title", ""), as_of=args.get("as_of"))

    return _make_schema(
        name="get_wikipedia_page_facts",
        description=(
            "Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.). "
            "Pass as_of (YYYY-MM-DD) for the infobox as Wikipedia had it on that date."
        ),
        properties={
            "title": {
                "type": "string",
                "description": 'Exact Wikipedia page title, e.g. "Ada Lovelace".',
            },
            "as_of": {
                "type": "string",
                "description": "Optional date (YYYY-MM-DD) for a past revision's infobox.",
            },
        },
        required=["title"],
        handler=get_wikipedia_page_facts,
    )


def _search_wikipedia_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    client: Optional[WikiVectors] = None,
) -> FunctionSchema:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_search_tool(wv, default_limit=limit)


def _get_wikipedia_pages_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionSchema:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_pages_tool(wv)


def _answer_wikipedia_question_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionSchema:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_answer_tool(wv)


def _check_wikipedia_claims_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionSchema:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_checks_tool(wv)


def _get_wikipedia_page_facts_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionSchema:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_facts_tool(wv)


def _wikivectors_tools(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> List[FunctionSchema]:
    """Return Pipecat FunctionSchema objects (with attached async handlers) backed by one WikiVectors client.

    Tools: search_wikipedia, get_wikipedia_pages, answer_wikipedia_question,
    check_wikipedia_claims, get_wikipedia_page_facts. Pass `only=[...]` to keep
    a subset.
    """
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    all_tools: Dict[str, FunctionSchema] = {
        "search_wikipedia": _build_search_tool(wv, default_limit=limit),
        "get_wikipedia_pages": _build_pages_tool(wv),
        "answer_wikipedia_question": _build_answer_tool(wv),
        "check_wikipedia_claims": _build_checks_tool(wv),
        "get_wikipedia_page_facts": _build_facts_tool(wv),
    }
    if only is None:
        return list(all_tools.values())
    out: List[FunctionSchema] = []
    for name in only:
        if name not in all_tools:
            raise ValueError(f"wikivectors_tools: unknown tool {name!r}; use {', '.join(all_tools)}")
        out.append(all_tools[name])
    return out


def _wikivectors_tools_schema(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> ToolsSchema:
    """Return a Pipecat ToolsSchema holding the WikiVectors FunctionSchema objects."""
    return ToolsSchema(
        standard_tools=_wikivectors_tools(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            limit=limit,
            only=only,
            client=client,
        )
    )


def _register_wikivectors_tools(
    llm: Any,
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
    cancel_on_interruption: Optional[bool] = None,
    timeout_secs: Optional[float] = None,
) -> ToolsSchema:
    """Register WikiVectors tool handlers on a Pipecat LLMService and return the matching ToolsSchema."""
    tools = _wikivectors_tools(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        limit=limit,
        only=only,
        client=client,
    )
    reg_kwargs: Dict[str, Any] = {}
    if cancel_on_interruption is not None:
        reg_kwargs["cancel_on_interruption"] = cancel_on_interruption
    if timeout_secs is not None:
        reg_kwargs["timeout_secs"] = timeout_secs
    advertise_only: List[FunctionSchema] = []
    for schema in tools:
        handler = getattr(schema, "handler", None) or getattr(schema, "_handler", None)
        llm.register_function(schema.name, handler, **reg_kwargs)
        # Return advertise-only schemas so Pipecat 1.14+ does not warn about
        # redundant manual + schema handler registration.
        advertise_only.append(
            FunctionSchema(
                name=schema.name,
                description=schema.description,
                properties=schema.properties,
                required=schema.required,
            )
        )
    return ToolsSchema(standard_tools=advertise_only)


search_wikipedia_tool = _check_options(_search_wikipedia_tool, "search_wikipedia_tool")
get_wikipedia_pages_tool = _check_options(_get_wikipedia_pages_tool, "get_wikipedia_pages_tool")
answer_wikipedia_question_tool = _check_options(_answer_wikipedia_question_tool, "answer_wikipedia_question_tool")
check_wikipedia_claims_tool = _check_options(_check_wikipedia_claims_tool, "check_wikipedia_claims_tool")
get_wikipedia_page_facts_tool = _check_options(_get_wikipedia_page_facts_tool, "get_wikipedia_page_facts_tool")
wikivectors_tools = _check_options(_wikivectors_tools, "wikivectors_tools")
wikivectors_tools_schema = _check_options(_wikivectors_tools_schema, "wikivectors_tools_schema")
register_wikivectors_tools = _check_options(_register_wikivectors_tools, "register_wikivectors_tools")

__all__ = [
    "search_wikipedia_tool",
    "get_wikipedia_pages_tool",
    "answer_wikipedia_question_tool",
    "check_wikipedia_claims_tool",
    "get_wikipedia_page_facts_tool",
    "wikivectors_tools",
    "wikivectors_tools_schema",
    "register_wikivectors_tools",
]
