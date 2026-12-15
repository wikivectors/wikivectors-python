"""CAMEL-AI agent toolkit and tools. pip install "wikivectors[camel]"

    from camel.agents import ChatAgent
    from camel.models import ModelFactory
    from camel.types import ModelPlatformType, ModelType
    from wikivectors.camel import wikivectors_toolkit

    model = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI,
        model_type=ModelType.GPT_4O_MINI,
    )
    toolkit = wikivectors_toolkit(limit=3)  # search, pages, answer, checks, facts
    agent = ChatAgent(
        system_message="Verify facts using your Wikipedia tools and cite the permalink.",
        model=model,
        tools=toolkit.get_tools(),
    )
    response = agent.step("Who won the 2026 FIFA World Cup?")
    print(response.msgs[0].content)

Or instantiate `WikiVectorsToolkit(limit=3)` directly, pass `tools=wikivectors_tools(limit=3)`,
or pick single tools with `search_wikipedia_tool()`, `get_wikipedia_pages_tool()`,
`answer_wikipedia_question_tool()`, `check_wikipedia_claims_tool()`, and
`get_wikipedia_page_facts_tool()`.
"""

import json
from typing import Any, Dict, Iterable, List, Literal, Optional

from camel.toolkits import BaseToolkit, FunctionTool
from camel.toolkits.base import manual_timeout
from pydantic import BaseModel, ConfigDict, Field

from ._tools import _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, _check_options

CheckType = Literal["yes_no", "choice", "number", "text"]

_ALL_TOOL_NAMES = (
    "search_wikipedia",
    "get_wikipedia_pages",
    "answer_wikipedia_question",
    "check_wikipedia_claims",
    "get_wikipedia_page_facts",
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


_CHECKS_STRICT_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "check_wikipedia_claims",
        "description": (
            "Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia "
            "(yes_no, choice, number or text). Each check returns a typed value and cited passages, or "
            "answered: false."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "checks": {
                    "type": "array",
                    "description": "1 to 10 questions or claims to check in parallel.",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "name": {
                                "anyOf": [{"type": "string"}, {"type": "null"}],
                                "description": 'Optional label echoed back (e.g. "born").',
                            },
                            "question": {
                                "type": "string",
                                "description": "The question or claim to check.",
                            },
                            "type": {
                                "anyOf": [
                                    {"type": "string", "enum": ["yes_no", "choice", "number", "text"]},
                                    {"type": "null"},
                                ],
                                "description": "Answer type: yes_no, choice, number, or text.",
                            },
                            "options": {
                                "anyOf": [
                                    {"type": "array", "items": {"type": "string"}},
                                    {"type": "null"},
                                ],
                                "description": 'Choices when type is "choice" (2 to 10 items).',
                            },
                        },
                        "required": ["name", "question", "type", "options"],
                    },
                },
                "type": {
                    "anyOf": [
                        {"type": "string", "enum": ["yes_no", "choice", "number", "text"]},
                        {"type": "null"},
                    ],
                    "description": "Default answer type (yes_no, choice, number, or text) for checks that omit one.",
                },
            },
            "required": ["checks", "type"],
        },
    },
}


def _dump(data: Dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


class WikiVectorsToolkit(BaseToolkit):
    """CAMEL-AI BaseToolkit backed by one WikiVectors client.

    Pass `WikiVectorsToolkit(limit=3).get_tools()` or `wikivectors_tools(limit=3)` to
    `ChatAgent(..., tools=...)`. Pass `only=[...]` to expose a subset of the five
    Wikipedia agent tools.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: Optional[float] = None,
        limit: int = 5,
        only: Optional[Iterable[str]] = None,
        client: Optional[WikiVectors] = None,
    ) -> None:
        super().__init__(timeout=timeout)
        self._wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
        self._default_limit = limit

        if only is None:
            self._selected_names = list(_ALL_TOOL_NAMES)
        else:
            selected: List[str] = []
            for tool_name in only:
                if tool_name not in _ALL_TOOL_NAMES:
                    raise ValueError(
                        f"WikiVectorsToolkit: unknown tool {tool_name!r}; use {', '.join(_ALL_TOOL_NAMES)}"
                    )
                selected.append(tool_name)
            self._selected_names = selected

    @manual_timeout
    def search_wikipedia(self, query: str, limit: Optional[int] = None) -> str:
        """Search current English Wikipedia in plain English. Returns the best-matching paragraphs,
        each with its page title, section, link, permalink and revision. Use it for facts, people,
        places, events and anything that may have changed recently. Cite the url or permalink of
        each paragraph you use.

        Args:
            query (str): What to look for, as a question or a few words.
            limit (Optional[int]): Paragraphs to return (1 to 10).

        Returns:
            str: JSON string with matching passages and CC BY-SA 4.0 license line.
        """
        return _dump(run_search(self._wv, query, limit=limit, default_limit=self._default_limit))

    @manual_timeout
    def get_wikipedia_pages(self, titles: List[str]) -> str:
        """Look up English Wikipedia pages by exact title (redirects are followed). Returns each
        page's short description and opening text, link, permalink and revision, or found: false.

        Args:
            titles (List[str]): Page titles, e.g. ["Ada Lovelace"] (1 to 20).

        Returns:
            str: JSON string with page summaries and CC BY-SA 4.0 license line.
        """
        return _dump(run_pages(self._wv, titles))

    @manual_timeout
    def answer_wikipedia_question(self, question: str) -> str:
        """Get a short answer to a factual question from current English Wikipedia, with the
        paragraphs it cites. Says answered: false rather than guess.

        Args:
            question (str): The factual question, in plain English.

        Returns:
            str: JSON string with the cited answer or answered: false.
        """
        return _dump(run_answer(self._wv, question))

    @manual_timeout
    def check_wikipedia_claims(
        self,
        checks: List[_CheckItem],
        type: Optional[CheckType] = None,
    ) -> str:
        """Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia
        (yes_no, choice, number or text). Each check returns a typed value and cited passages, or
        answered: false.

        Args:
            checks (List[_CheckItem]): 1 to 10 questions or claims to check in parallel.
            type (Optional[CheckType]): Default answer type (yes_no, choice, number, or text) for checks that omit one.

        Returns:
            str: JSON string with typed check results and cited passages.
        """
        return _dump(run_checks(self._wv, checks, type=type))

    @manual_timeout
    def get_wikipedia_page_facts(self, title: str, as_of: Optional[str] = None) -> str:
        """Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.).
        Pass as_of (YYYY-MM-DD) for the infobox as Wikipedia had it on that date.

        Args:
            title (str): Exact Wikipedia page title, e.g. "Ada Lovelace".
            as_of (Optional[str]): Optional date (YYYY-MM-DD) for a past revision's infobox.

        Returns:
            str: JSON string with structured infobox facts and revision metadata.
        """
        return _dump(run_facts(self._wv, title, as_of=as_of))

    @manual_timeout
    def get_tools(self) -> List[FunctionTool]:
        """Return CAMEL-AI FunctionTool objects for the selected WikiVectors tools."""
        builders = {
            "search_wikipedia": lambda: FunctionTool(self.search_wikipedia),
            "get_wikipedia_pages": lambda: FunctionTool(self.get_wikipedia_pages),
            "answer_wikipedia_question": lambda: FunctionTool(self.answer_wikipedia_question),
            "check_wikipedia_claims": lambda: FunctionTool(
                self.check_wikipedia_claims,
                openai_tool_schema=_CHECKS_STRICT_SCHEMA,
            ),
            "get_wikipedia_page_facts": lambda: FunctionTool(self.get_wikipedia_page_facts),
        }
        return [builders[name]() for name in self._selected_names]


def _wikivectors_toolkit(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> WikiVectorsToolkit:
    """Return a CAMEL-AI BaseToolkit containing WikiVectors Wikipedia tools."""
    return WikiVectorsToolkit(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        limit=limit,
        only=only,
        client=client,
    )


def _wikivectors_tools(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    only: Optional[Iterable[str]] = None,
    client: Optional[WikiVectors] = None,
) -> List[FunctionTool]:
    """Return CAMEL-AI FunctionTool objects backed by one WikiVectors client.

    Tools: search_wikipedia, get_wikipedia_pages, answer_wikipedia_question,
    check_wikipedia_claims, get_wikipedia_page_facts. Pass `only=[...]` to keep
    a subset.
    """
    return WikiVectorsToolkit(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        limit=limit,
        only=only,
        client=client,
    ).get_tools()


def _search_wikipedia_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    limit: int = 5,
    client: Optional[WikiVectors] = None,
) -> FunctionTool:
    return WikiVectorsToolkit(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        limit=limit,
        only=["search_wikipedia"],
        client=client,
    ).get_tools()[0]


def _get_wikipedia_pages_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionTool:
    return WikiVectorsToolkit(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        only=["get_wikipedia_pages"],
        client=client,
    ).get_tools()[0]


def _answer_wikipedia_question_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionTool:
    return WikiVectorsToolkit(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        only=["answer_wikipedia_question"],
        client=client,
    ).get_tools()[0]


def _check_wikipedia_claims_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionTool:
    return WikiVectorsToolkit(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        only=["check_wikipedia_claims"],
        client=client,
    ).get_tools()[0]


def _get_wikipedia_page_facts_tool(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: Optional[float] = None,
    client: Optional[WikiVectors] = None,
) -> FunctionTool:
    return WikiVectorsToolkit(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        only=["get_wikipedia_page_facts"],
        client=client,
    ).get_tools()[0]


search_wikipedia_tool = _check_options(_search_wikipedia_tool, "search_wikipedia_tool")
get_wikipedia_pages_tool = _check_options(_get_wikipedia_pages_tool, "get_wikipedia_pages_tool")
answer_wikipedia_question_tool = _check_options(_answer_wikipedia_question_tool, "answer_wikipedia_question_tool")
check_wikipedia_claims_tool = _check_options(_check_wikipedia_claims_tool, "check_wikipedia_claims_tool")
get_wikipedia_page_facts_tool = _check_options(_get_wikipedia_page_facts_tool, "get_wikipedia_page_facts_tool")
wikivectors_tools = _check_options(_wikivectors_tools, "wikivectors_tools")
wikivectors_toolkit = _check_options(_wikivectors_toolkit, "wikivectors_toolkit")

__all__ = [
    "WikiVectorsToolkit",
    "search_wikipedia_tool",
    "get_wikipedia_pages_tool",
    "answer_wikipedia_question_tool",
    "check_wikipedia_claims_tool",
    "get_wikipedia_page_facts_tool",
    "wikivectors_tools",
    "wikivectors_toolkit",
]
