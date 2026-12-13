"""Hugging Face smolagents tools. pip install "wikivectors[smolagents]"

    from smolagents import CodeAgent, OpenAIModel
    from wikivectors.smolagents import wikivectors_tools

    agent = CodeAgent(
        tools=wikivectors_tools(limit=3),  # search, pages, answer, checks, facts
        model=OpenAIModel(model_id="gpt-4o-mini"),
    )
    print(agent.run("Who won the 2026 FIFA World Cup? Cite the Wikipedia permalink."))
"""

import json
from typing import Any, Dict, Iterable, List, Optional

from smolagents import Tool

from ._tools import _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, _check_options


def _json(data: Dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


class _WikiVectorsTool(Tool):
    output_type = "string"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: Optional[float] = None,
        client: Optional[WikiVectors] = None,
    ) -> None:
        self._wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
        super().__init__()


class WikiVectorsSearchTool(_WikiVectorsTool):
    """Search current English Wikipedia paragraphs by meaning and words."""

    name = "search_wikipedia"
    description = (
        "Search current English Wikipedia in plain English. Returns JSON with the best-matching paragraphs, "
        "each with its page title, section, link, permalink and revision. Use it for facts, people, places, "
        "events and anything that may have changed recently. Cite the url or permalink of each paragraph you use."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "What to look for, as a question or a few words.",
        },
        "limit": {
            "type": "integer",
            "description": "Paragraphs to return (1 to 10).",
            "nullable": True,
        },
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: Optional[float] = None,
        limit: int = 5,
        client: Optional[WikiVectors] = None,
    ) -> None:
        self.limit = limit
        super().__init__(api_key=api_key, base_url=base_url, timeout=timeout, client=client)

    def forward(self, query: str, limit: Optional[int] = None) -> str:
        return _json(run_search(self._wv, query, limit=limit, default_limit=self.limit))


class WikiVectorsPageTool(_WikiVectorsTool):
    """Look up English Wikipedia pages by exact title (redirects followed)."""

    name = "get_wikipedia_pages"
    description = (
        "Look up English Wikipedia pages by exact title (redirects are followed). Returns JSON with each "
        "page's short description and opening text, link, permalink and revision, or found: false."
    )
    inputs = {
        "titles": {
            "type": "array",
            "description": 'Page titles, e.g. ["Ada Lovelace"] (1 to 20).',
        },
    }

    def forward(self, titles: List[str]) -> str:
        return _json(run_pages(self._wv, titles))


class WikiVectorsAnswerTool(_WikiVectorsTool):
    """Get a short cited answer from current English Wikipedia, or answered: false."""

    name = "answer_wikipedia_question"
    description = (
        "Get a short answer to a factual question from current English Wikipedia, with the "
        "paragraphs it cites. Returns JSON and says answered: false rather than guess."
    )
    inputs = {
        "question": {
            "type": "string",
            "description": "The factual question, in plain English.",
        },
    }

    def forward(self, question: str) -> str:
        return _json(run_answer(self._wv, question))


class WikiVectorsChecksTool(_WikiVectorsTool):
    """Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia."""

    name = "check_wikipedia_claims"
    description = (
        "Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia "
        "(yes_no, choice, number or text). Each check returns a typed value and cited passages, "
        "or answered: false."
    )
    inputs = {
        "checks": {
            "type": "array",
            "description": (
                "1 to 10 items to check in parallel: strings or objects with question, optional name, "
                "type (yes_no, choice, number, text), and options (for choice)."
            ),
        },
        "type": {
            "type": "string",
            "description": "Default answer type (yes_no, choice, number, or text) for checks that omit one.",
            "nullable": True,
        },
    }

    def forward(self, checks: List[Any], type: Optional[str] = None) -> str:
        return _json(run_checks(self._wv, checks, type=type))


class WikiVectorsFactsTool(_WikiVectorsTool):
    """Read a Wikipedia page's infobox as structured facts (optional as_of date)."""

    name = "get_wikipedia_page_facts"
    description = (
        "Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.). "
        "Pass as_of (YYYY-MM-DD) for the infobox as Wikipedia had it on that date."
    )
    inputs = {
        "title": {
            "type": "string",
            "description": 'Exact Wikipedia page title, e.g. "Ada Lovelace".',
        },
        "as_of": {
            "type": "string",
            "description": "Optional date (YYYY-MM-DD) for a past revision's infobox.",
            "nullable": True,
        },
    }

    def forward(self, title: str, as_of: Optional[str] = None) -> str:
        return _json(run_facts(self._wv, title, as_of=as_of))


def _wikivectors_tools(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> List[Tool]:
    """Return Hugging Face smolagents Tool instances backed by one WikiVectors client.

    Tools: search_wikipedia, get_wikipedia_pages, answer_wikipedia_question,
    check_wikipedia_claims, get_wikipedia_page_facts. Pass `only=[...]` to keep
    a subset.
    """
    wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
    all_tools: Dict[str, Tool] = {
        "search_wikipedia": WikiVectorsSearchTool(client=wv, limit=limit),
        "get_wikipedia_pages": WikiVectorsPageTool(client=wv),
        "answer_wikipedia_question": WikiVectorsAnswerTool(client=wv),
        "check_wikipedia_claims": WikiVectorsChecksTool(client=wv),
        "get_wikipedia_page_facts": WikiVectorsFactsTool(client=wv),
    }
    if only is None:
        return list(all_tools.values())
    out: List[Tool] = []
    for name in only:
        if name not in all_tools:
            raise ValueError(f"wikivectors_tools: unknown tool {name!r}; use {', '.join(all_tools)}")
        out.append(all_tools[name])
    return out


wikivectors_tools = _check_options(_wikivectors_tools, "wikivectors_tools")

__all__ = [
    "WikiVectorsSearchTool",
    "WikiVectorsPageTool",
    "WikiVectorsAnswerTool",
    "WikiVectorsChecksTool",
    "WikiVectorsFactsTool",
    "wikivectors_tools",
]
