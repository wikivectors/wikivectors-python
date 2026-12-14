"""Claude Agent SDK in-process MCP tools and server builders. pip install "wikivectors[claude-agent-sdk]"

    import asyncio
    from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
    from wikivectors.claude_agent_sdk import wikivectors_allowed_tools, wikivectors_mcp_server

    async def main():
        options = ClaudeAgentOptions(
            mcp_servers={"wikivectors": wikivectors_mcp_server(limit=3)},
            allowed_tools=wikivectors_allowed_tools(),
        )
        async with ClaudeSDKClient(options=options) as client:
            await client.query("Who won the 2026 FIFA World Cup? Cite the Wikipedia permalink.")
            async for message in client.receive_response():
                ...

    asyncio.run(main())

Or build the five `SdkMcpTool` objects directly with `wikivectors_tools(limit=3)` to combine
with your own tools in `create_sdk_mcp_server(...)`.
"""

import asyncio
import inspect
import json
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from claude_agent_sdk import McpSdkServerConfig, SdkMcpTool, create_sdk_mcp_server, tool

try:
    from claude_agent_sdk import ToolAnnotations as _ToolAnnotations
except ImportError:  # claude-agent-sdk < 0.2
    _ToolAnnotations = None  # type: ignore[assignment]

from . import __version__
from ._tools import _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, WikiVectorsError, _check_options

_TOOL_ACCEPTS_ANNOTATIONS = "annotations" in inspect.signature(tool).parameters

_TOOL_NAMES: Tuple[str, ...] = (
    "search_wikipedia",
    "get_wikipedia_pages",
    "answer_wikipedia_question",
    "check_wikipedia_claims",
    "get_wikipedia_page_facts",
)


def _readonly_annotations() -> Any:
    if _ToolAnnotations is None:
        return None
    return _ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    )


def _make_tool(
    *,
    name: str,
    description: str,
    input_schema: Dict[str, Any],
    handler: Callable[[Dict[str, Any]], Any],
) -> SdkMcpTool[Any]:
    if _TOOL_ACCEPTS_ANNOTATIONS:
        return tool(name, description, input_schema, annotations=_readonly_annotations())(handler)
    return tool(name, description, input_schema)(handler)


async def _run_tool(fn: Callable[..., Dict[str, Any]], *args: Any, **kwargs: Any) -> Dict[str, Any]:
    try:
        data = await asyncio.to_thread(fn, *args, **kwargs)
    except WikiVectorsError as exc:
        err = {"error": str(exc), "code": exc.code, "retryable": exc.retryable}
        return {
            "content": [{"type": "text", "text": json.dumps(err, ensure_ascii=False)}],
            "is_error": True,
        }
    return {
        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
    }


def _build_search_tool(wv: WikiVectors, default_limit: int = 5) -> SdkMcpTool[Any]:
    async def search_wikipedia(args: Dict[str, Any]) -> Dict[str, Any]:
        payload = args or {}
        return await _run_tool(
            run_search,
            wv,
            payload.get("query", ""),
            limit=payload.get("limit"),
            default_limit=default_limit,
        )

    return _make_tool(
        name="search_wikipedia",
        description=(
            "Search current English Wikipedia in plain English. Returns the best-matching paragraphs, "
            "each with its page title, section, link, permalink and revision. Use it for facts, people, "
            "places, events and anything that may have changed recently. Cite the url or permalink of "
            "each paragraph you use."
        ),
        input_schema={
            "type": "object",
            "properties": {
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
            "required": ["query"],
        },
        handler=search_wikipedia,
    )


def _build_pages_tool(wv: WikiVectors) -> SdkMcpTool[Any]:
    async def get_wikipedia_pages(args: Dict[str, Any]) -> Dict[str, Any]:
        payload = args or {}
        return await _run_tool(run_pages, wv, payload.get("titles", []))

    return _make_tool(
        name="get_wikipedia_pages",
        description=(
            "Look up English Wikipedia pages by exact title (redirects are followed). Returns each "
            "page's short description and opening text, link, permalink and revision, or found: false."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "titles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 20,
                    "description": 'Page titles, e.g. ["Ada Lovelace"] (1 to 20).',
                },
            },
            "required": ["titles"],
        },
        handler=get_wikipedia_pages,
    )


def _build_answer_tool(wv: WikiVectors) -> SdkMcpTool[Any]:
    async def answer_wikipedia_question(args: Dict[str, Any]) -> Dict[str, Any]:
        payload = args or {}
        return await _run_tool(run_answer, wv, payload.get("question", ""))

    return _make_tool(
        name="answer_wikipedia_question",
        description=(
            "Get a short answer to a factual question from current English Wikipedia, with the "
            "paragraphs it cites. Says answered: false rather than guess."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The factual question, in plain English.",
                },
            },
            "required": ["question"],
        },
        handler=answer_wikipedia_question,
    )


def _build_checks_tool(wv: WikiVectors) -> SdkMcpTool[Any]:
    async def check_wikipedia_claims(args: Dict[str, Any]) -> Dict[str, Any]:
        payload = args or {}
        return await _run_tool(run_checks, wv, payload.get("checks", []), type=payload.get("type"))

    return _make_tool(
        name="check_wikipedia_claims",
        description=(
            "Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia "
            "(yes_no, choice, number or text). Each check returns a typed value and cited passages, or "
            "answered: false."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "checks": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 10,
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
            "required": ["checks"],
        },
        handler=check_wikipedia_claims,
    )


def _build_facts_tool(wv: WikiVectors) -> SdkMcpTool[Any]:
    async def get_wikipedia_page_facts(args: Dict[str, Any]) -> Dict[str, Any]:
        payload = args or {}
        return await _run_tool(run_facts, wv, payload.get("title", ""), as_of=payload.get("as_of"))

    return _make_tool(
        name="get_wikipedia_page_facts",
        description=(
            "Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.). "
            "Pass as_of (YYYY-MM-DD) for the infobox as Wikipedia had it on that date."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": 'Exact Wikipedia page title, e.g. "Ada Lovelace".',
                },
                "as_of": {
                    "type": "string",
                    "description": "Optional date (YYYY-MM-DD) for a past revision's infobox.",
                },
            },
            "required": ["title"],
        },
        handler=get_wikipedia_page_facts,
    )


def _search_wikipedia_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    client: Optional[WikiVectors] = None,
) -> SdkMcpTool[Any]:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_search_tool(wv, default_limit=limit)


def _get_wikipedia_pages_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> SdkMcpTool[Any]:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_pages_tool(wv)


def _answer_wikipedia_question_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> SdkMcpTool[Any]:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_answer_tool(wv)


def _check_wikipedia_claims_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> SdkMcpTool[Any]:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_checks_tool(wv)


def _get_wikipedia_page_facts_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> SdkMcpTool[Any]:
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_facts_tool(wv)


def _select_tool_names(only: Optional[Iterable[str]], fn_name: str) -> List[str]:
    if only is None:
        return list(_TOOL_NAMES)
    valid = set(_TOOL_NAMES)
    selected: List[str] = []
    for name in only:
        if name not in valid:
            raise ValueError(f"{fn_name}: unknown tool {name!r}; use {', '.join(_TOOL_NAMES)}")
        selected.append(name)
    return selected


def _wikivectors_tools(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> List[SdkMcpTool[Any]]:
    """Return Claude Agent SDK `SdkMcpTool` objects backed by one WikiVectors client.

    Tools: search_wikipedia, get_wikipedia_pages, answer_wikipedia_question,
    check_wikipedia_claims, get_wikipedia_page_facts. Pass `only=[...]` to keep
    a subset.
    """
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    all_tools: Dict[str, SdkMcpTool[Any]] = {
        "search_wikipedia": _build_search_tool(wv, default_limit=limit),
        "get_wikipedia_pages": _build_pages_tool(wv),
        "answer_wikipedia_question": _build_answer_tool(wv),
        "check_wikipedia_claims": _build_checks_tool(wv),
        "get_wikipedia_page_facts": _build_facts_tool(wv),
    }
    return [all_tools[name] for name in _select_tool_names(only, "wikivectors_tools")]


def _wikivectors_mcp_server(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
    name: str = "wikivectors",
    version: str = __version__,
) -> McpSdkServerConfig:
    """Return an in-process Claude Agent SDK MCP server (`McpSdkServerConfig`) with WikiVectors tools."""
    server_name = name.strip() if isinstance(name, str) else ""
    if not server_name:
        raise ValueError("wikivectors_mcp_server: name must be a non-empty string")
    tools = _wikivectors_tools(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        limit=limit,
        only=only,
        client=client,
    )
    return create_sdk_mcp_server(name=server_name, version=version, tools=tools)


def wikivectors_allowed_tools(
    server_name: str = "wikivectors",
    only: Optional[Iterable[str]] = None,
) -> List[str]:
    """Return Claude Agent SDK `allowed_tools` names (`mcp__<server_name>__<tool>`)."""
    clean_name = server_name.strip() if isinstance(server_name, str) else ""
    if not clean_name:
        raise ValueError("wikivectors_allowed_tools: server_name must be a non-empty string")
    names = _select_tool_names(only, "wikivectors_allowed_tools")
    return [f"mcp__{clean_name}__{tool_name}" for tool_name in names]


search_wikipedia_tool = _check_options(_search_wikipedia_tool, "search_wikipedia_tool")
get_wikipedia_pages_tool = _check_options(_get_wikipedia_pages_tool, "get_wikipedia_pages_tool")
answer_wikipedia_question_tool = _check_options(_answer_wikipedia_question_tool, "answer_wikipedia_question_tool")
check_wikipedia_claims_tool = _check_options(_check_wikipedia_claims_tool, "check_wikipedia_claims_tool")
get_wikipedia_page_facts_tool = _check_options(_get_wikipedia_page_facts_tool, "get_wikipedia_page_facts_tool")
wikivectors_tools = _check_options(_wikivectors_tools, "wikivectors_tools")
wikivectors_mcp_server = _check_options(_wikivectors_mcp_server, "wikivectors_mcp_server")

__all__ = [
    "search_wikipedia_tool",
    "get_wikipedia_pages_tool",
    "answer_wikipedia_question_tool",
    "check_wikipedia_claims_tool",
    "get_wikipedia_page_facts_tool",
    "wikivectors_tools",
    "wikivectors_mcp_server",
    "wikivectors_allowed_tools",
]
