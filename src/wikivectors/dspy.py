"""DSPy retriever module (WikiVectorsRM) and ReAct Tool builders. pip install "wikivectors[dspy]"

Retriever (for dspy.configure(rm=...) or direct calls):
    import dspy
    from wikivectors.dspy import WikiVectorsRM

    dspy.configure(rm=WikiVectorsRM(k=3))  # reads WIKIVECTORS_KEY
    passages = dspy.Retrieve(k=3)("who won the 2026 FIFA World Cup").passages
    for p in passages:
        print(p)

    # Or call WikiVectorsRM directly to access title, permalink, revision_id, score:
    rm = WikiVectorsRM(k=3)
    for hit in rm("who won the 2026 FIFA World Cup"):
        print(hit.title, hit.permalink)

Agent tools (for dspy.ReAct):
    import dspy
    from wikivectors.dspy import wikivectors_tools

    dspy.configure(lm=dspy.LM("openai/gpt-4o-mini"))
    react = dspy.ReAct(
        "question -> answer",
        tools=wikivectors_tools(limit=3),  # search, pages, answer, checks, facts
    )
    result = react(question="Who won the 2026 FIFA World Cup? Cite the Wikipedia permalink.")
    print(result.answer)
"""

import functools
import inspect
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Union

import dspy
from dspy.dsp.utils import dotdict
from pydantic import BaseModel, ConfigDict, Field

from ._tools import MAX_LIMIT, _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, _check_options, _option_hint

META = ("title", "section", "url", "permalink", "revision_id", "score", "attribution", "passage_id")
CheckType = Literal["yes_no", "choice", "number", "text"]

_K_GUESSES = (
    "n",
    "limit",
    "top_k",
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


class _CheckItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(description="The question or claim to check.")
    name: Optional[str] = Field(default=None, description='Optional label echoed back (e.g. "born").')
    type: Optional[CheckType] = Field(default=None, description="Answer type: yes_no, choice, number, or text.")
    options: Optional[List[str]] = Field(
        default=None,
        description='Choices when type is "choice" (2 to 10 items).',
    )


def _format_long_text(passage: Dict[str, Any], include_source: bool) -> str:
    text = passage.get("text", "")
    if not include_source:
        return text
    title = passage.get("title") or ""
    section = passage.get("section") or ""
    heading = f"{title} — {section}" if title and section else title
    link = passage.get("permalink") or passage.get("url") or ""
    if heading and link:
        return f"{heading}: {text} ({link})"
    if heading:
        return f"{heading}: {text}"
    if link:
        return f"{text} ({link})"
    return text


def _check_retriever_options(fn: Callable[..., Any]) -> Callable[..., Any]:
    allowed = [n for n in inspect.signature(fn).parameters if n != "self"]

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        for name, value in kwargs.items():
            if name not in allowed:
                plain = name.lower()
                if plain in _K_GUESSES:
                    n = value.get("k") if isinstance(value, dict) else value
                    n = n if isinstance(n, int) and not isinstance(n, bool) else 5
                    raise TypeError(
                        f'WikiVectorsRM() has no option "{name}". Use k={n} for how many '
                        f"paragraphs to return (default 5, up to 20). Docs: https://pypi.org/project/wikivectors/"
                    )
                right = _option_hint(name, allowed)
                tip = f"Did you mean {right}=?" if right else f"Its options: {', '.join(allowed)}."
                raise TypeError(
                    f'WikiVectorsRM() has no option "{name}". {tip} Docs: https://pypi.org/project/wikivectors/'
                )
        return fn(*args, **kwargs)

    return wrapper


class WikiVectorsRM(dspy.Retrieve):
    """DSPy retrieval module backed by current English Wikipedia via WikiVectors.

    Works both globally via `dspy.configure(rm=WikiVectorsRM(k=3))` with `dspy.Retrieve(k=3)`
    and directly via `rm("query")`. Each returned `dotdict` carries `long_text` (used by
    `dspy.Retrieve`), `text`, `title`, `section`, `url`, `permalink`, `revision_id`,
    `score`, `attribution`, and `passage_id`.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        k: int = 5,
        base_url: str = DEFAULT_BASE_URL,
        timeout: Optional[float] = None,
        max_age_days: Optional[int] = None,
        min_match: Optional[float] = None,
        include_source: bool = True,
        client: Optional[WikiVectors] = None,
        callbacks: Optional[List[Any]] = None,
    ) -> None:
        super().__init__(k=k, callbacks=callbacks)
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.max_age_days = max_age_days
        self.min_match = min_match
        self.include_source = include_source
        self._client = client

    def _get_client(self) -> WikiVectors:
        if self._client is None:
            self._client = _make_client(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    def forward(
        self,
        query_or_queries: Union[str, List[str]],
        k: Optional[int] = None,
        max_age_days: Optional[int] = None,
        min_match: Optional[float] = None,
        **kwargs: Any,
    ) -> List[dotdict]:
        """Search English Wikipedia for `k` top paragraphs per query."""
        limit = self.k if k is None else k
        age = self.max_age_days if max_age_days is None else max_age_days
        match = self.min_match if min_match is None else min_match
        queries = [query_or_queries] if isinstance(query_or_queries, str) else list(query_or_queries)
        queries = [q for q in queries if q]
        wv = self._get_client()

        passages: List[dotdict] = []
        for query in queries:
            results = wv.search(
                query,
                limit=limit,
                max_age_days=age,
                min_match=match,
            )
            for p in results:
                item: Dict[str, Any] = {
                    "long_text": _format_long_text(p, self.include_source),
                    "text": p.get("text", ""),
                }
                for key in META:
                    if key in p:
                        item[key] = p[key]
                passages.append(dotdict(item))
        return passages


WikiVectorsRM.__init__ = _check_retriever_options(WikiVectorsRM.__init__)


def _build_search_tool(wv: WikiVectors, default_limit: int = 5) -> dspy.Tool:
    def search_wikipedia(query: str, limit: Optional[int] = None) -> Dict[str, Any]:
        return run_search(wv, query, limit=limit, default_limit=default_limit)

    return dspy.Tool(
        search_wikipedia,
        name="search_wikipedia",
        desc=(
            "Search current English Wikipedia in plain English. Returns the best-matching paragraphs, "
            "each with its page title, section, link, permalink and revision. Use it for facts, people, "
            "places, events and anything that may have changed recently. Cite the url or permalink of "
            "each paragraph you use."
        ),
        arg_desc={
            "query": "What to look for, as a question or a few words.",
            "limit": f"Paragraphs to return (1 to {MAX_LIMIT}, default {default_limit}).",
        },
    )


def _build_pages_tool(wv: WikiVectors) -> dspy.Tool:
    def get_wikipedia_pages(titles: List[str]) -> Dict[str, Any]:
        return run_pages(wv, titles)

    return dspy.Tool(
        get_wikipedia_pages,
        name="get_wikipedia_pages",
        desc=(
            "Look up English Wikipedia pages by exact title (redirects are followed). Returns each "
            "page's short description and opening text, link, permalink and revision, or found: false."
        ),
        arg_desc={
            "titles": 'Page titles, e.g. ["Ada Lovelace"] (1 to 20).',
        },
    )


def _build_answer_tool(wv: WikiVectors) -> dspy.Tool:
    def answer_wikipedia_question(question: str) -> Dict[str, Any]:
        return run_answer(wv, question)

    return dspy.Tool(
        answer_wikipedia_question,
        name="answer_wikipedia_question",
        desc=(
            "Get a short answer to a factual question from current English Wikipedia, with the "
            "paragraphs it cites. Says answered: false rather than guess."
        ),
        arg_desc={
            "question": "The factual question, in plain English.",
        },
    )


def _build_checks_tool(wv: WikiVectors) -> dspy.Tool:
    def check_wikipedia_claims(
        checks: List[_CheckItem],
        type: Optional[CheckType] = None,
    ) -> Dict[str, Any]:
        return run_checks(wv, checks, type=type)

    return dspy.Tool(
        check_wikipedia_claims,
        name="check_wikipedia_claims",
        desc=(
            "Fact-check or answer 1 to 10 typed questions in parallel from current English Wikipedia. "
            "Each item in `checks` takes `question` and optional `name`, `type` (yes_no, choice, number, "
            "text) and `options` (for choice). Returns each check's typed value and cited passages."
        ),
        arg_desc={
            "checks": "1 to 10 questions or claims to check in parallel.",
            "type": "Optional default type for checks that omit one (yes_no, choice, number, or text).",
        },
    )


def _build_facts_tool(wv: WikiVectors) -> dspy.Tool:
    def get_wikipedia_page_facts(title: str, as_of: Optional[str] = None) -> Dict[str, Any]:
        return run_facts(wv, title, as_of=as_of)

    return dspy.Tool(
        get_wikipedia_page_facts,
        name="get_wikipedia_page_facts",
        desc=(
            "Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.), "
            "with its link, permalink and revision. Pass as_of (YYYY-MM-DD) for a past revision."
        ),
        arg_desc={
            "title": 'Exact Wikipedia page title, e.g. "Ada Lovelace".',
            "as_of": "Optional date (YYYY-MM-DD) for a past revision's infobox.",
        },
    )


def search_wikipedia_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    client: Optional[WikiVectors] = None,
) -> dspy.Tool:
    """Create a DSPy Tool for searching current English Wikipedia."""
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_search_tool(wv, default_limit=limit)


def get_wikipedia_pages_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> dspy.Tool:
    """Create a DSPy Tool for looking up Wikipedia pages by exact title."""
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_pages_tool(wv)


def answer_wikipedia_question_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> dspy.Tool:
    """Create a DSPy Tool for getting a short cited answer from Wikipedia."""
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_answer_tool(wv)


def check_wikipedia_claims_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> dspy.Tool:
    """Create a DSPy Tool for checking 1 to 10 typed claims in parallel."""
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_checks_tool(wv)


def get_wikipedia_page_facts_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> dspy.Tool:
    """Create a DSPy Tool for reading a Wikipedia page's infobox facts."""
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    return _build_facts_tool(wv)


def wikivectors_tools(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> List[dspy.Tool]:
    """Return DSPy Tool objects backed by one WikiVectors client.

    Includes search_wikipedia, get_wikipedia_pages, answer_wikipedia_question,
    check_wikipedia_claims, and get_wikipedia_page_facts. Pass `only=[...]` for a subset.
    """
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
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


search_wikipedia_tool = _check_options(search_wikipedia_tool, "search_wikipedia_tool")
get_wikipedia_pages_tool = _check_options(get_wikipedia_pages_tool, "get_wikipedia_pages_tool")
answer_wikipedia_question_tool = _check_options(answer_wikipedia_question_tool, "answer_wikipedia_question_tool")
check_wikipedia_claims_tool = _check_options(check_wikipedia_claims_tool, "check_wikipedia_claims_tool")
get_wikipedia_page_facts_tool = _check_options(get_wikipedia_page_facts_tool, "get_wikipedia_page_facts_tool")
wikivectors_tools = _check_options(wikivectors_tools, "wikivectors_tools")

__all__ = [
    "WikiVectorsRM",
    "search_wikipedia_tool",
    "get_wikipedia_pages_tool",
    "answer_wikipedia_question_tool",
    "check_wikipedia_claims_tool",
    "get_wikipedia_page_facts_tool",
    "wikivectors_tools",
]
