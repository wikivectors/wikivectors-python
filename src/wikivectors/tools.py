"""Zero-dependency agent tools for OpenAI, Anthropic, Google Gemini, and plain-function frameworks.

OpenAI Chat Completions (also OpenRouter, Groq, Ollama, LM Studio):
    from wikivectors.tools import WikiVectorsTools

    tools = WikiVectorsTools(limit=3)  # reads WIKIVECTORS_KEY
    # Pass tools.openai_chat() to client.chat.completions.create(..., tools=...)
    # Execute a model tool call:
    content = tools.call_json(tc.function.name, tc.function.arguments)

OpenAI Responses API:
    # Pass tools.openai_responses() to client.responses.create(..., tools=...)

Anthropic Messages API:
    # Pass tools.anthropic() to client.messages.create(..., tools=...)

Google Gemini (google-genai SDK manual loop or Gemini REST API):
    # Pass tools.gemini() to types.GenerateContentConfig(tools=...)
    # Execute a function call: result = tools.call(fc.name, fc.args)

Plain typed Python functions (Google GenAI auto-calling / ADK, Pydantic AI):
    fns = tools.functions()

OpenAI Agents SDK (native strict FunctionTool objects):
    from wikivectors.openai_agents import wikivectors_tools
    tools = wikivectors_tools(limit=3)
"""

import copy
import json
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Tuple, Union

from ._tools import MAX_LIMIT, _make_client, run_answer, run_checks, run_facts, run_pages, run_search
from .client import DEFAULT_BASE_URL, WikiVectors, _check_options

CheckType = Literal["yes_no", "choice", "number", "text"]

TOOL_NAMES: Tuple[str, ...] = (
    "search_wikipedia",
    "get_wikipedia_pages",
    "answer_wikipedia_question",
    "check_wikipedia_claims",
    "get_wikipedia_page_facts",
)


def _tool_specs(default_limit: int) -> Dict[str, Dict[str, Any]]:
    return {
        "search_wikipedia": {
            "name": "search_wikipedia",
            "description": (
                "Search current English Wikipedia in plain English. Returns the best-matching paragraphs, "
                "each with its page title, section, link and revision. Use it for facts, people, places, "
                "events and anything that may have changed recently. Cite the url of each paragraph you use."
            ),
            "parameters": {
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
        },
        "get_wikipedia_pages": {
            "name": "get_wikipedia_pages",
            "description": (
                "Look up English Wikipedia pages by exact title (redirects are followed). Returns each "
                "page's short description and opening text with its link and revision, or found: false."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "titles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 20,
                        "description": 'Page titles, e.g. ["Ada Lovelace"].',
                    },
                },
                "required": ["titles"],
                "additionalProperties": False,
            },
        },
        "answer_wikipedia_question": {
            "name": "answer_wikipedia_question",
            "description": (
                "Get a short answer to a factual question from current English Wikipedia, with the "
                "paragraphs it cites. Says answered: false rather than guess."
            ),
            "parameters": {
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
        },
        "check_wikipedia_claims": {
            "name": "check_wikipedia_claims",
            "description": (
                "Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia "
                "(yes_no, choice, number or text). Each check returns a typed value and cited passages, "
                "or answered: false."
            ),
            "parameters": {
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
                        "description": "Default type for checks that omit one.",
                    },
                },
                "required": ["checks"],
                "additionalProperties": False,
            },
        },
        "get_wikipedia_page_facts": {
            "name": "get_wikipedia_page_facts",
            "description": (
                "Read a Wikipedia page's infobox as structured facts (born, died, population, founders, etc.). "
                "Pass as_of (YYYY-MM-DD) for the infobox as Wikipedia had it on that date."
            ),
            "parameters": {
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
        },
    }


def _parse_args(name: str, arguments: Union[Mapping[str, Any], str, None]) -> Dict[str, Any]:
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        text = arguments.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"{name}: invalid JSON arguments: {e}") from e
        if not isinstance(parsed, Mapping):
            raise ValueError(f"{name}: arguments must be a JSON object")
        return dict(parsed)
    if isinstance(arguments, Mapping):
        return dict(arguments)
    raise ValueError(f"{name}: arguments must be a JSON object or JSON string")


class WikiVectorsTools:
    """Zero-dependency Wikipedia agent tools for OpenAI, Anthropic, Google Gemini, and plain-function frameworks.

    Covers search_wikipedia, get_wikipedia_pages, answer_wikipedia_question,
    check_wikipedia_claims, and get_wikipedia_page_facts. Pass `only=[...]` to
    keep a subset.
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
        self._wv = _make_client(api_key=api_key, base_url=base_url, timeout=timeout, client=client)
        self.limit = min(max(1, int(limit)), MAX_LIMIT)
        self._specs = _tool_specs(self.limit)
        if only is None:
            self._names: Tuple[str, ...] = TOOL_NAMES
        else:
            picked: List[str] = []
            for name in only:
                if name not in self._specs:
                    raise ValueError(f"WikiVectorsTools: unknown tool {name!r}; use {', '.join(TOOL_NAMES)}")
                picked.append(name)
            self._names = tuple(picked)

    @property
    def names(self) -> Tuple[str, ...]:
        """Names of the enabled tools, in order."""
        return self._names

    def openai_chat(self) -> List[Dict[str, Any]]:
        """Tool schemas for OpenAI Chat Completions (and OpenRouter, Groq, Ollama, LM Studio)."""
        return [
            {
                "type": "function",
                "function": {
                    "name": self._specs[name]["name"],
                    "description": self._specs[name]["description"],
                    "parameters": copy.deepcopy(self._specs[name]["parameters"]),
                },
            }
            for name in self._names
        ]

    def openai_responses(self) -> List[Dict[str, Any]]:
        """Tool schemas for the OpenAI Responses API."""
        return [
            {
                "type": "function",
                "name": self._specs[name]["name"],
                "description": self._specs[name]["description"],
                "parameters": copy.deepcopy(self._specs[name]["parameters"]),
            }
            for name in self._names
        ]

    def anthropic(self) -> List[Dict[str, Any]]:
        """Tool schemas for the Anthropic Messages API."""
        return [
            {
                "name": self._specs[name]["name"],
                "description": self._specs[name]["description"],
                "input_schema": copy.deepcopy(self._specs[name]["parameters"]),
            }
            for name in self._names
        ]

    def gemini(self) -> List[Dict[str, Any]]:
        """Tool schemas for Google Gemini (google-genai SDK and Gemini REST API)."""
        if not self._names:
            return []
        return [
            {
                "functionDeclarations": [
                    {
                        "name": self._specs[name]["name"],
                        "description": self._specs[name]["description"],
                        "parametersJsonSchema": copy.deepcopy(self._specs[name]["parameters"]),
                    }
                    for name in self._names
                ]
            }
        ]

    def functions(self) -> List[Callable[..., Dict[str, Any]]]:
        """Plain typed Python functions for Google GenAI / ADK, Pydantic AI, or OpenAI Agents SDK."""
        wv = self._wv
        default_limit = self.limit

        def search_wikipedia(query: str, limit: Optional[int] = None) -> Dict[str, Any]:
            """Search current English Wikipedia in plain English.

            Returns the best-matching paragraphs, each with its page title, section,
            link and revision. Cite the url of each paragraph you use.

            Args:
                query: What to look for, as a question or a few words.
                limit: Paragraphs to return (1 to 10; defaults to the configured limit).
            """
            return run_search(wv, query, limit=limit, default_limit=default_limit)

        def get_wikipedia_pages(titles: List[str]) -> Dict[str, Any]:
            """Look up English Wikipedia pages by exact title (redirects are followed).

            Returns each page's short description and opening text with its link and
            revision, or found: false.

            Args:
                titles: One or more exact Wikipedia page titles, e.g. ["Ada Lovelace"].
            """
            return run_pages(wv, titles)

        def answer_wikipedia_question(question: str) -> Dict[str, Any]:
            """Get a short answer to a factual question from current English Wikipedia.

            Returns the short answer and the paragraphs it cites, or answered: false
            rather than guessing.

            Args:
                question: The factual question, in plain English.
            """
            return run_answer(wv, question)

        def check_wikipedia_claims(
            checks: List[Dict[str, Any]],
            type: Optional[CheckType] = None,
        ) -> Dict[str, Any]:
            """Fact-check or answer up to 10 typed questions in parallel from current English Wikipedia.

            Each item in `checks` is a dict with `question` and optional `name`, `type`
            ("yes_no", "choice", "number", "text") and `options` (for "choice").

            Args:
                checks: 1 to 10 question/claim dicts to check in parallel.
                type: Optional default type for checks that omit one.
            """
            return run_checks(wv, checks, type=type)

        def get_wikipedia_page_facts(title: str, as_of: Optional[str] = None) -> Dict[str, Any]:
            """Read a Wikipedia page's infobox as structured facts (born, died, population, founders).

            Args:
                title: Exact Wikipedia page title, e.g. "Ada Lovelace".
                as_of: Optional date (YYYY-MM-DD) for a past revision's infobox.
            """
            return run_facts(wv, title, as_of=as_of)

        by_name: Dict[str, Callable[..., Dict[str, Any]]] = {
            "search_wikipedia": search_wikipedia,
            "get_wikipedia_pages": get_wikipedia_pages,
            "answer_wikipedia_question": answer_wikipedia_question,
            "check_wikipedia_claims": check_wikipedia_claims,
            "get_wikipedia_page_facts": get_wikipedia_page_facts,
        }
        return [by_name[name] for name in self._names]

    def call(
        self,
        name: str,
        arguments: Union[Mapping[str, Any], str, None] = None,
    ) -> Dict[str, Any]:
        """Run one tool call by name and return a JSON-serializable dict.

        `arguments` may be a dict or a JSON string (such as OpenAI's
        `tool_call.function.arguments`).
        """
        if name not in self._specs:
            raise ValueError(f"WikiVectorsTools: unknown tool {name!r}; use {', '.join(self._names)}")
        if name not in self._names:
            raise ValueError(
                f"WikiVectorsTools: tool {name!r} is not enabled; enabled: {', '.join(self._names)}"
            )

        args = _parse_args(name, arguments)
        params = self._specs[name]["parameters"]
        allowed = set(params["properties"].keys())
        extra = [k for k in args if k not in allowed]
        if extra:
            raise ValueError(
                f"{name}: unknown argument(s) {', '.join(extra)}; allowed: {', '.join(sorted(allowed))}"
            )
        missing = [k for k in params["required"] if k not in args or args[k] is None]
        if missing:
            raise ValueError(f"{name}: missing required argument(s): {', '.join(missing)}")

        if name == "search_wikipedia":
            return run_search(self._wv, args["query"], limit=args.get("limit"), default_limit=self.limit)
        if name == "get_wikipedia_pages":
            return run_pages(self._wv, args["titles"])
        if name == "answer_wikipedia_question":
            return run_answer(self._wv, args["question"])
        if name == "check_wikipedia_claims":
            return run_checks(self._wv, args["checks"], type=args.get("type"))
        return run_facts(self._wv, args["title"], as_of=args.get("as_of"))

    def call_json(
        self,
        name: str,
        arguments: Union[Mapping[str, Any], str, None] = None,
    ) -> str:
        """Run one tool call by name and return a JSON string for a tool-result message."""
        return json.dumps(self.call(name, arguments), ensure_ascii=False)


WikiVectorsTools.__init__ = _check_options(WikiVectorsTools.__init__, "WikiVectorsTools")

__all__ = ["TOOL_NAMES", "WikiVectorsTools"]
