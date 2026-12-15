"""Haystack retriever component and Agent Tool / Toolset builders. pip install "wikivectors[haystack]"

Retriever (for Haystack Pipelines):
    from haystack import Pipeline
    from wikivectors.haystack import WikiVectorsRetriever

    pipe = Pipeline()
    pipe.add_component("retriever", WikiVectorsRetriever(top_k=3))
    out = pipe.run({"retriever": {"query": "who won the 2026 FIFA World Cup"}})
    for doc in out["retriever"]["documents"]:
        print(doc.meta["title"], doc.meta["permalink"])

Agent tools (for Haystack Agent):
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from wikivectors.haystack import wikivectors_tools

    agent = Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4o-mini"),
        system_prompt="Verify facts using your Wikipedia tools and cite the permalink.",
        tools=wikivectors_tools(limit=3),  # search, pages, answer, checks, facts
    )
    result = agent.run(messages=[ChatMessage.from_user("Who won the 2026 FIFA World Cup?")])
    print(result["last_message"].text)

Or pass `tools=wikivectors_toolset(limit=3)` (a Haystack `Toolset`).
"""

import asyncio
import functools
import inspect
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Union

from haystack import Document, component, default_from_dict, default_to_dict
from haystack.tools import Tool, Toolset
from haystack.utils import Secret, deserialize_secrets_inplace

from ._tools import MAX_LIMIT, _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, _check_options, _option_hint

META = ("title", "section", "url", "permalink", "revision_id", "attribution", "passage_id")
CheckType = Literal["yes_no", "choice", "number", "text"]

_TOOL_SUPPORTS_ASYNC = "async_function" in inspect.signature(Tool.__init__).parameters

_TOP_K_GUESSES = (
    "k",
    "n",
    "limit",
    "topk",
    "top_n",
    "topn",
    "top_k_results",
    "similarity_top_k",
    "count",
    "max",
    "max_results",
    "maxresults",
    "num_results",
    "numresults",
    "size",
    "results",
    "search_kwargs",
)


def _resolve_api_key(api_key: Optional[Union[Secret, str]]) -> Optional[str]:
    if api_key is not None and hasattr(api_key, "resolve_value"):
        return api_key.resolve_value()
    return api_key


def _make_haystack_tool(
    *,
    name: str,
    description: str,
    parameters: Dict[str, Any],
    function: Callable[..., Any],
    async_function: Callable[..., Any],
) -> Tool:
    kwargs: Dict[str, Any] = {
        "name": name,
        "description": description,
        "parameters": parameters,
        "function": function,
    }
    if _TOOL_SUPPORTS_ASYNC:
        kwargs["async_function"] = async_function
    return Tool(**kwargs)


def _check_retriever_options(fn: Callable[..., Any]) -> Callable[..., Any]:
    allowed = [n for n in inspect.signature(fn).parameters if n != "self"]

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        for name, value in kwargs.items():
            if name not in allowed:
                plain = name.lower()
                if plain in _TOP_K_GUESSES:
                    n = value.get("k") if isinstance(value, dict) else value
                    n = n if isinstance(n, int) and not isinstance(n, bool) else 5
                    raise TypeError(
                        f'WikiVectorsRetriever() has no option "{name}". Use top_k={n} for how many '
                        f"paragraphs to return (default 5, up to 20). Docs: https://pypi.org/project/wikivectors/"
                    )
                right = _option_hint(name, allowed)
                tip = f"Did you mean {right}=?" if right else f"Its options: {', '.join(allowed)}."
                raise TypeError(
                    f'WikiVectorsRetriever() has no option "{name}". {tip} Docs: https://pypi.org/project/wikivectors/'
                )
        return fn(*args, **kwargs)

    return wrapper


@component
class WikiVectorsRetriever:
    """Haystack component that retrieves fresh English Wikipedia paragraphs as Documents.

    Each Document carries `content` (the paragraph text), `score`, `id` (the passage id),
    and `meta` with `title`, `section`, `url`, `permalink`, `revision_id`, `attribution`,
    and `passage_id`. Works with both `Pipeline.run()` and `Pipeline.run_async()`.
    """

    def __init__(
        self,
        api_key: Optional[Union[Secret, str]] = None,
        top_k: int = 5,
        base_url: str = DEFAULT_BASE_URL,
        timeout: Optional[float] = None,
        max_age_days: Optional[int] = None,
        min_match: Optional[float] = None,
        client: Optional[WikiVectors] = None,
    ) -> None:
        if api_key is None:
            self.api_key: Secret = Secret.from_env_var(["WIKIVECTORS_KEY", "WIKIVECTORS_API_KEY"])
        elif isinstance(api_key, str):
            self.api_key = Secret.from_token(api_key)
        else:
            self.api_key = api_key
        self.top_k = top_k
        self.base_url = base_url
        self.timeout = timeout
        self.max_age_days = max_age_days
        self.min_match = min_match
        self._client = client

    def _get_client(self) -> WikiVectors:
        if self._client is not None:
            return self._client
        key: Optional[str] = None
        if self.api_key is not None:
            try:
                key = self.api_key.resolve_value()
            except ValueError:
                key = None
        self._client = _make_client(api_key=key, base_url=self.base_url, timeout=self.timeout)
        return self._client

    def to_dict(self) -> Dict[str, Any]:
        return default_to_dict(
            self,
            api_key=self.api_key.to_dict() if self.api_key else None,
            top_k=self.top_k,
            base_url=self.base_url,
            timeout=self.timeout,
            max_age_days=self.max_age_days,
            min_match=self.min_match,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WikiVectorsRetriever":
        deserialize_secrets_inplace(data["init_parameters"], keys=["api_key"])
        return default_from_dict(cls, data)

    @component.output_types(documents=List[Document])
    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
        max_age_days: Optional[int] = None,
        min_match: Optional[float] = None,
    ) -> Dict[str, List[Document]]:
        wv = self._get_client()
        results = wv.search(
            query,
            limit=self.top_k if top_k is None else top_k,
            max_age_days=self.max_age_days if max_age_days is None else max_age_days,
            min_match=self.min_match if min_match is None else min_match,
        )
        docs = [
            Document(
                id=str(p["passage_id"]) if p.get("passage_id") is not None else "",
                content=p["text"],
                score=p.get("score"),
                meta={k: p[k] for k in META if k in p},
            )
            for p in results
        ]
        return {"documents": docs}

    @component.output_types(documents=List[Document])
    async def run_async(
        self,
        query: str,
        top_k: Optional[int] = None,
        max_age_days: Optional[int] = None,
        min_match: Optional[float] = None,
    ) -> Dict[str, List[Document]]:
        return await asyncio.to_thread(
            self.run,
            query=query,
            top_k=top_k,
            max_age_days=max_age_days,
            min_match=min_match,
        )


WikiVectorsRetriever.__init__ = _check_retriever_options(WikiVectorsRetriever.__init__)


def _build_search_tool(wv: WikiVectors, default_limit: int = 5) -> Tool:
    def search_wikipedia(query: str, limit: Optional[int] = None) -> Dict[str, Any]:
        return run_search(wv, query, limit=limit, default_limit=default_limit)

    async def search_wikipedia_async(query: str, limit: Optional[int] = None) -> Dict[str, Any]:
        return await asyncio.to_thread(run_search, wv, query, limit=limit, default_limit=default_limit)

    return _make_haystack_tool(
        name="search_wikipedia",
        description=(
            "Search current English Wikipedia in plain English. Returns the best-matching paragraphs, "
            "each with its page title, section, link, permalink and revision. Use it for facts, people, "
            "places, events and anything that may have changed recently. Cite the url or permalink of "
            "each paragraph you use."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for, as a question or a few words.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "description": f"Paragraphs to return (1 to {MAX_LIMIT}, default {default_limit}).",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        function=search_wikipedia,
        async_function=search_wikipedia_async,
    )


def _build_pages_tool(wv: WikiVectors) -> Tool:
    def get_wikipedia_pages(titles: List[str]) -> Dict[str, Any]:
        return run_pages(wv, titles)

    async def get_wikipedia_pages_async(titles: List[str]) -> Dict[str, Any]:
        return await asyncio.to_thread(run_pages, wv, titles)

    return _make_haystack_tool(
        name="get_wikipedia_pages",
        description=(
            "Look up English Wikipedia pages by exact title (redirects are followed). Returns each "
            "page's short description and opening text, link, permalink and revision, or found: false."
        ),
        parameters={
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
            "additionalProperties": False,
        },
        function=get_wikipedia_pages,
        async_function=get_wikipedia_pages_async,
    )


def _build_answer_tool(wv: WikiVectors) -> Tool:
    def answer_wikipedia_question(question: str) -> Dict[str, Any]:
        return run_answer(wv, question)

    async def answer_wikipedia_question_async(question: str) -> Dict[str, Any]:
        return await asyncio.to_thread(run_answer, wv, question)

    return _make_haystack_tool(
        name="answer_wikipedia_question",
        description=(
            "Get a short answer to a factual question from current English Wikipedia, with the "
            "paragraphs it cites. Says answered: false rather than guess."
        ),
        parameters={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The factual question, in plain English.",
                },
            },
            "required": ["question"],
            "additionalProperties": False,
        },
        function=answer_wikipedia_question,
        async_function=answer_wikipedia_question_async,
    )


def _build_checks_tool(wv: WikiVectors) -> Tool:
    def check_wikipedia_claims(checks: List[Dict[str, Any]], type: Optional[CheckType] = None) -> Dict[str, Any]:
        return run_checks(wv, checks, type=type)

    async def check_wikipedia_claims_async(
        checks: List[Dict[str, Any]], type: Optional[CheckType] = None
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(run_checks, wv, checks, type=type)

    return _make_haystack_tool(
        name="check_wikipedia_claims",
        description=(
            "Fact-check or answer 1 to 10 typed questions in parallel from current English Wikipedia. "
            "Each item in `checks` takes `question` and optional `name`, `type` (yes_no, choice, number, "
            "text) and `options` (for choice). Returns each check's typed value and cited passages."
        ),
        parameters={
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
                                "minItems": 2,
                                "maxItems": 10,
                                "description": 'Choices when type is "choice" (2 to 10 items).',
                            },
                        },
                        "required": ["question"],
                        "additionalProperties": False,
                    },
                },
                "type": {
                    "type": "string",
                    "enum": ["yes_no", "choice", "number", "text"],
                    "description": "Optional default type for checks that omit one.",
                },
            },
            "required": ["checks"],
            "additionalProperties": False,
        },
        function=check_wikipedia_claims,
        async_function=check_wikipedia_claims_async,
    )


def _build_facts_tool(wv: WikiVectors) -> Tool:
    def get_wikipedia_page_facts(title: str, as_of: Optional[str] = None) -> Dict[str, Any]:
        return run_facts(wv, title, as_of=as_of)

    async def get_wikipedia_page_facts_async(title: str, as_of: Optional[str] = None) -> Dict[str, Any]:
        return await asyncio.to_thread(run_facts, wv, title, as_of=as_of)

    return _make_haystack_tool(
        name="get_wikipedia_page_facts",
        description=(
            "Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.), "
            "with its link, permalink and revision. Pass as_of (YYYY-MM-DD) for a past revision."
        ),
        parameters={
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
            "additionalProperties": False,
        },
        function=get_wikipedia_page_facts,
        async_function=get_wikipedia_page_facts_async,
    )


def search_wikipedia_tool(
    api_key: Optional[Union[Secret, str]] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    client: Optional[WikiVectors] = None,
) -> Tool:
    """Create a Haystack Tool for searching current English Wikipedia."""
    wv = _make_client(api_key=_resolve_api_key(api_key), base_url=base_url, timeout=timeout, client=client)
    return _build_search_tool(wv, default_limit=limit)


def get_wikipedia_pages_tool(
    api_key: Optional[Union[Secret, str]] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> Tool:
    """Create a Haystack Tool for looking up Wikipedia pages by exact title."""
    wv = _make_client(api_key=_resolve_api_key(api_key), base_url=base_url, timeout=timeout, client=client)
    return _build_pages_tool(wv)


def answer_wikipedia_question_tool(
    api_key: Optional[Union[Secret, str]] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> Tool:
    """Create a Haystack Tool for getting a short cited answer from Wikipedia."""
    wv = _make_client(api_key=_resolve_api_key(api_key), base_url=base_url, timeout=timeout, client=client)
    return _build_answer_tool(wv)


def check_wikipedia_claims_tool(
    api_key: Optional[Union[Secret, str]] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> Tool:
    """Create a Haystack Tool for checking 1 to 10 typed claims in parallel."""
    wv = _make_client(api_key=_resolve_api_key(api_key), base_url=base_url, timeout=timeout, client=client)
    return _build_checks_tool(wv)


def get_wikipedia_page_facts_tool(
    api_key: Optional[Union[Secret, str]] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> Tool:
    """Create a Haystack Tool for reading a Wikipedia page's infobox facts."""
    wv = _make_client(api_key=_resolve_api_key(api_key), base_url=base_url, timeout=timeout, client=client)
    return _build_facts_tool(wv)


def wikivectors_tools(
    api_key: Optional[Union[Secret, str]] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> List[Tool]:
    """Return Haystack Tool objects backed by one WikiVectors client.

    Includes search_wikipedia, get_wikipedia_pages, answer_wikipedia_question,
    check_wikipedia_claims, and get_wikipedia_page_facts. Pass `only=[...]` for a subset.
    """
    wv = _make_client(api_key=_resolve_api_key(api_key), base_url=base_url, timeout=timeout, client=client)
    all_tools = {
        "search_wikipedia": _build_search_tool(wv, default_limit=limit),
        "get_wikipedia_pages": _build_pages_tool(wv),
        "answer_wikipedia_question": _build_answer_tool(wv),
        "check_wikipedia_claims": _build_checks_tool(wv),
        "get_wikipedia_page_facts": _build_facts_tool(wv),
    }
    if only is None:
        return list(all_tools.values())
    names = list(only)
    bad = [n for n in names if n not in all_tools]
    if bad:
        raise ValueError(f"Unknown tool(s): {', '.join(bad)}. Choose from: {', '.join(all_tools)}.")
    return [all_tools[n] for n in names]


def wikivectors_toolset(
    api_key: Optional[Union[Secret, str]] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> Toolset:
    """Return a Haystack Toolset containing WikiVectors tools for Agent(tools=...)."""
    return Toolset(
        tools=wikivectors_tools(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            limit=limit,
            only=only,
            client=client,
        )
    )


search_wikipedia_tool = _check_options(search_wikipedia_tool, "search_wikipedia_tool")
get_wikipedia_pages_tool = _check_options(get_wikipedia_pages_tool, "get_wikipedia_pages_tool")
answer_wikipedia_question_tool = _check_options(answer_wikipedia_question_tool, "answer_wikipedia_question_tool")
check_wikipedia_claims_tool = _check_options(check_wikipedia_claims_tool, "check_wikipedia_claims_tool")
get_wikipedia_page_facts_tool = _check_options(get_wikipedia_page_facts_tool, "get_wikipedia_page_facts_tool")
wikivectors_tools = _check_options(wikivectors_tools, "wikivectors_tools")
wikivectors_toolset = _check_options(wikivectors_toolset, "wikivectors_toolset")

__all__ = [
    "WikiVectorsRetriever",
    "search_wikipedia_tool",
    "get_wikipedia_pages_tool",
    "answer_wikipedia_question_tool",
    "check_wikipedia_claims_tool",
    "get_wikipedia_page_facts_tool",
    "wikivectors_tools",
    "wikivectors_toolset",
]
