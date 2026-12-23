# wikivectors

**Today's Wikipedia for your AI app, in one call.** AI models stop learning the day they're made, and they guess at facts few people know. WikiVectors hands your app the right paragraphs from current English Wikipedia, found by meaning, each with its link, exact revision and license line, so the model answers from sources it can cite.

## What it fixes

We tested each one. Full method and data in the linked guides.

| Problem | Without WikiVectors | With WikiVectors |
|---|---|---|
| **Out-of-date knowledge.** The model doesn't know what happened after its cutoff. | AI alone: **0 of 15** questions about 2026 right | **15 of 15**. Wikipedia edits reach us within the hour. ([test](https://wikivectors.com/guides/llm-knowledge-cutoff)) |
| **Wrong on hard facts.** Little-known facts get made up or missed. | With Wikipedia's own search: **3 to 6 of 15** right | **15 of 15** ([test](https://wikivectors.com/guides/ground-llm-in-wikipedia)) |
| **Web search costs too much.** Most questions don't need the whole web. | Web search (Exa) + model: **$7.18** per 1,000 questions | **$1.09**, 85% less, 43 of 45 right vs 45 ([test](https://wikivectors.com/guides/web-search-vs-wikipedia-for-llms)) |

- **Finds by meaning.** Ask in plain words; exact names still come first.
- **Ready to cite.** Every result has the link, the page version and the license line.
- **Never stale.** Edits on Wikipedia show up within the hour.
- **One package, many ways in.** Python client, a terminal command, zero-dependency tools for OpenAI / Anthropic / Gemini, and native integrations for LangChain, LlamaIndex, CrewAI, OpenAI Agents SDK, smolagents, Pydantic AI, Google ADK, AWS Strands Agents, Agno, Microsoft Agent Framework, AutoGen, Haystack, DSPy, LiveKit Agents, Pipecat, Claude Agent SDK, and CAMEL-AI.

**Free:** 1,000 searches a month, no card ([get a key](https://wikivectors.com/account)). Then $1 per 1,000, no subscription. [Try it in the browser](https://wikivectors.com/#try) with no key · [Docs](https://wikivectors.com/docs)

## Install

```bash
pip install wikivectors
export WIKIVECTORS_KEY=wv_live_...  # WIKIVECTORS_API_KEY is also accepted
```

## From your terminal (no key needed)

```bash
uvx wikivectors init                                # auto-configure MCP in installed AI tools (17 tools; --dry-run to preview)
uvx wikivectors mcp                                 # stdio MCP server (no Node.js needed; works with or without a key)
uvx wikivectors get-key you@example.com            # request a free API key via email approval
uvx wikivectors "who designed the Eiffel Tower"     # or: pipx run wikivectors ...
wikivectors search "who invented Python" "when was Ada Lovelace born" -n 1   # up to 5 in parallel
wikivectors search -q "Tokyo" -q "Paris" --quiet    # clean plain text for pipes & agent shells
wikivectors page "Ada Lovelace"
```

`wikivectors init` auto-detects installed AI tools (Claude Code, Claude Desktop, Cursor, VS Code, OpenAI Codex, Gemini CLI, OpenCode, Pi, Copilot CLI, OpenClaw, Hermes Agent, Windsurf, Kiro, Goose, Zed, Cline, and LM Studio) and merges WikiVectors non-destructively into their config files (OAuth `/mcp/connect` by default, or `--key <key>` / `--keyless`, `--client <list>`, `--workspace`, `--force`, `--dry-run`, `--json`). No Node.js needed.

After `pip install wikivectors`, if your shell says `wikivectors` is not found (pip's Scripts folder is not on PATH, common on Windows), use `python -m wikivectors ...` instead (0.14.11+).

With no key, `search`, `page`, and `get-key` work (`search` and `page`: 500 free tries an hour). Set `WIKIVECTORS_KEY` for the rest:

```bash
wikivectors answer "who won the 2026 FIFA World Cup"  # short answer + its sources
wikivectors check "Ada Lovelace was born in 1815" "The Eiffel Tower is in Lyon"  # 1-10 claims
wikivectors facts Tokyo                              # the infobox, as label: value lines
wikivectors facts "Joe Biden" --as-of 2020-06-01     # the infobox as it was that day
wikivectors tables "List of tallest buildings"      # each table as columns and rows (--rows N per table)
wikivectors tables Tokyo --table 2 --csv > t.csv    # one table as a CSV file
wikivectors page "Ada Lovelace" --full               # every paragraph, by section
wikivectors page "Joe Biden" --as-of 2020-06-01      # the page as it was that day
wikivectors identify "Michael Jordan" --hint "professor"  # disambiguate a name
wikivectors similar "Ada Lovelace" -n 5              # pages most like a page or --passage-id
wikivectors changes --prefix "2026 in " -n 10        # recent Wikipedia edits in our index
wikivectors titles "2026 in " -n 10                  # list page titles by prefix or * pattern
wikivectors watches                                  # list, add, or delete page change watches
wikivectors watches add "Ada Lovelace" --callback https://example.com/hook
wikivectors search "arsenal head coach" -n 3 --max-age-days 30 --json
wikivectors search "capital of Australia" -n 5 --no-rerank --one-per-page
wikivectors search "capital of Australia" -n 5 --no-deep --max-chars 1500
```

For scripts: exit code 0 = found, 1 = the API said no or no such page (the message on stderr says what to try), 2 = a key is needed or the command is wrong.

Every paragraph comes with its Wikipedia link, the revision it came from and its license (CC BY-SA 4.0).

## Search

```python
from wikivectors import WikiVectors

wv = WikiVectors()  # reads WIKIVECTORS_KEY
for p in wv.search("who won the 2026 FIFA World Cup", limit=3):
    print(p["title"], p["permalink"])
    print(p["text"])
```

## Everything else

```python
wv.search("who is the manager of Arsenal", max_age_days=30)  # only pages edited in the last 30 days
wv.search("capital of Australia", limit=5, rerank=False, one_per_page=True)  # faster hybrid, 1 per page
wv.search("capital of Australia", limit=5, deep=False, max_chars=1500)  # fast mode, capped text budget
wv.answer("who won the 2026 FIFA World Cup")       # short answer + sources, or answered=False
wv.checks({"alive": "Is Ada Lovelace alive?"}, type="yes_no")  # many typed questions in one call, each cited
wv.checks([{"name": "born", "question": "Year Ada Lovelace was born?", "type": "number"}])  # value 1815
wv.pages(["Ada Lovelace", "Alan Turing"])            # whole pages
wv.facts("Ada Lovelace")                             # infobox as JSON: born, died, known for...
wv.facts("Joe Biden", as_of="2020-06-01")            # the infobox as Wikipedia had it on that day
wv.tables("List of tallest buildings")               # tables as columns + rows, with section and caption
wv.tables("Tokyo", table=2)                          # just the 2nd table (tables_total says how many)
out = wv.table_csv("Tokyo", table=2)                 # one table as CSV: pd.read_csv(io.StringIO(out["csv"]))
wv.pages("Joe Biden", as_of="2020-06-01")            # the page as it was then (1-5 titles)
wv.pages(wikidata_ids=["Q42"])                       # by Wikidata id (Douglas Adams)
wv.identify("Michael Jordan", hint="professor, machine learning")
wv.similar("Ada Lovelace", limit=5)                 # pages most like this one
wv.titles(prefix="2025 in ")
wv.changes(pages=["Ada Lovelace"])                   # recent edits; pass next_after back as after=
wv.watch(page="Ada Lovelace", callback_url="https://example.com/hook")
```

## Let your app or AI get its own key

No key yet? Ask for one by email. The person gets a code and an Approve button; the key comes back once they click it.

```python
from wikivectors import WikiVectors, request_key

key = request_key("ada@example.com", "My Notebook")   # prints the code, waits up to 15 min
wv = WikiVectors(api_key=key)
```

Errors raise `WikiVectorsError` with `.status`, `.code`, `.message`, `.request_id`, `.retryable` and `.retry_after`.
`retryable` is True when the same call can work later, after `retry_after` seconds.
When we are busy (`rate_limited`, `search_unavailable`) the client waits and tries again
by itself, up to 2 times; those calls never ran, so nothing is charged twice.
`WikiVectors(max_retries=0)` turns that off.
Network trouble raises the same error: `unavailable` (we are restarting, a few seconds; retried),
and status 0 with `cannot_connect` (refused; retried), `timeout` (the call may have run; not retried)
or `connection_error`.

## OpenAI, Anthropic, Gemini and Pydantic AI (no extra packages)

Use `wikivectors.tools` directly with the OpenAI SDK (Chat Completions or Responses API, plus OpenRouter, Groq, Ollama and LM Studio), the Anthropic SDK, Google Gemini (`google-genai` or the Gemini REST API), or any framework that accepts plain typed Python functions (Google GenAI auto-calling / ADK, Pydantic AI):

```python
from wikivectors.tools import WikiVectorsTools

tools = WikiVectorsTools(limit=3)  # reads WIKIVECTORS_KEY; optional only=[...]

# Schemas:
tools.openai_chat()       # OpenAI Chat Completions, OpenRouter, Groq, Ollama, LM Studio
tools.openai_responses()  # OpenAI Responses API
tools.anthropic()         # Anthropic Messages API
tools.gemini()            # Google Gemini (google-genai types.GenerateContentConfig / REST API)
tools.functions()         # Plain typed Python functions (Google GenAI / ADK, Pydantic AI)

# Run a tool call returned by the model (accepts a dict or JSON string):
result = tools.call(fc.name, fc.args)                                       # plain dict (e.g. Gemini)
result_json = tools.call_json(tool_call.function.name, tool_call.function.arguments)  # JSON string
```

Includes the same five tools: `search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, and `get_wikipedia_page_facts`.

## LangChain

```bash
pip install "wikivectors[langchain]"
```

Retriever:

```python
from wikivectors.langchain import WikiVectorsRetriever

retriever = WikiVectorsRetriever(k=3)
for doc in retriever.invoke("who won the 2026 FIFA World Cup"):
    print(doc.metadata["title"], doc.metadata["permalink"])
```

Agent tools (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
from wikivectors.langchain import wikivectors_tools

tools = wikivectors_tools(limit=3)  # pass to bind_tools(...) or a LangGraph agent
# Or pick a subset: wikivectors_tools(only=["search_wikipedia", "answer_wikipedia_question"])
```

## LlamaIndex

```bash
pip install "wikivectors[llamaindex]"
```

Retriever:

```python
from wikivectors.llamaindex import WikiVectorsRetriever

for n in WikiVectorsRetriever(k=3).retrieve("who won the 2026 FIFA World Cup"):
    print(n.node.metadata["title"], n.node.metadata["permalink"])
```

Agent tools (replaces `WikipediaToolSpec`, with cited paragraphs, answers, batch checks and infobox facts):

```python
from wikivectors.llamaindex import WikiVectorsToolSpec

tools = WikiVectorsToolSpec(limit=3).to_tool_list()
# Or a subset: WikiVectorsToolSpec().to_tool_list(spec_functions=["search_wikipedia", "answer_wikipedia_question"])
```

## CrewAI

```bash
pip install "wikivectors[crewai]"
```

Agent tools (`BaseTool` subclasses for `Agent(tools=...)`: `search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
from crewai import Agent
from wikivectors.crewai import wikivectors_tools

agent = Agent(
    role="Wikipedia Researcher",
    goal="Answer questions using current English Wikipedia with links",
    backstory="You verify every claim against current Wikipedia.",
    tools=wikivectors_tools(limit=3),  # reads WIKIVECTORS_KEY; optional only=[...]
)
```

## OpenAI Agents SDK

```bash
pip install "wikivectors[openai-agents]"
```

Strict `FunctionTool` objects for `Agent(tools=...)` (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
from agents import Agent, Runner
from wikivectors.openai_agents import wikivectors_tools

agent = Agent(
    name="Wikipedia Researcher",
    instructions="Verify facts using your Wikipedia tools and cite the permalink.",
    tools=wikivectors_tools(limit=3),  # reads WIKIVECTORS_KEY; optional only=[...]
)
result = Runner.run_sync(agent, "Who won the 2026 FIFA World Cup?")
print(result.final_output)
```

## Hugging Face smolagents

```bash
pip install "wikivectors[smolagents]"
```

Native `smolagents.Tool` subclasses for `CodeAgent` and `ToolCallingAgent` (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
from smolagents import CodeAgent, OpenAIModel
from wikivectors.smolagents import wikivectors_tools

agent = CodeAgent(
    tools=wikivectors_tools(limit=3),  # reads WIKIVECTORS_KEY; optional only=[...]
    model=OpenAIModel(model_id="gpt-4o-mini"),
)
print(agent.run("Who won the 2026 FIFA World Cup? Cite the Wikipedia permalink."))
```

## Pydantic AI

```bash
pip install "wikivectors[pydantic-ai]"
```

Native `pydantic_ai.Tool` objects and `FunctionToolset` (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
from pydantic_ai import Agent
from wikivectors.pydantic_ai import wikivectors_toolset

agent = Agent(
    "openai:gpt-4o-mini",
    instructions="Verify facts using your Wikipedia tools and cite the permalink.",
    toolsets=[wikivectors_toolset(limit=3)],  # reads WIKIVECTORS_KEY; optional only=[...]
)
result = agent.run_sync("Who won the 2026 FIFA World Cup?")
print(result.output)
```

Or pass `tools=wikivectors_tools(limit=3)` (or single-tool builders like `search_wikipedia_tool()`).

## Google ADK

```bash
pip install "wikivectors[google-adk]"
```

Native `google.adk.tools.FunctionTool` objects and `WikiVectorsToolset` (`BaseToolset`) (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
from google.adk.agents import LlmAgent
from wikivectors.google_adk import wikivectors_toolset

agent = LlmAgent(
    name="wikipedia_researcher",
    model="gemini-2.5-flash",
    instruction="Verify facts using your Wikipedia tools and cite the permalink.",
    tools=[wikivectors_toolset(limit=3)],  # reads WIKIVECTORS_KEY; optional only=[...]
)
```

Or pass `tools=wikivectors_tools(limit=3)` (or single-tool builders like `search_wikipedia_tool()`).

## AWS Strands Agents

```bash
pip install "wikivectors[strands]"
```

Native `strands` `@tool` functions and `WikiVectorsToolProvider` (`ToolProvider`) (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
from strands import Agent
from wikivectors.strands import wikivectors_tool_provider

agent = Agent(
    system_prompt="Verify facts using your Wikipedia tools and cite the permalink.",
    tools=[wikivectors_tool_provider(limit=3)],  # reads WIKIVECTORS_KEY; optional only=[...]
)
print(agent("Who won the 2026 FIFA World Cup?"))
```

Or pass `tools=wikivectors_tools(limit=3)` (or single-tool builders like `search_wikipedia_tool()`).

## Agno

```bash
pip install "wikivectors[agno]" openai
```

Native sync + async `agno.tools.Toolkit` (`WikiVectorsTools` / `wikivectors_toolkit()`) and `Function` tools (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
from agno.agent import Agent
from wikivectors.agno import wikivectors_toolkit

agent = Agent(
    instructions="Verify facts using your Wikipedia tools and cite the permalink.",
    tools=[wikivectors_toolkit(limit=3)],  # reads WIKIVECTORS_KEY; optional only=[...]
)
agent.print_response("Who won the 2026 FIFA World Cup?")
```

Or instantiate `WikiVectorsTools(limit=3)` directly (supporting `include_tools`, `exclude_tools`, `cache_results`, `add_instructions`), or pass `tools=wikivectors_tools(limit=3)` / single-tool builders like `search_wikipedia_tool()`.

## Microsoft Agent Framework

```bash
pip install "wikivectors[agent-framework]" agent-framework-openai
```

Native async `agent_framework.FunctionTool` objects (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
import asyncio
from agent_framework import Agent
from agent_framework.openai import OpenAIChatClient
from wikivectors.agent_framework import wikivectors_tools

async def main():
    agent = Agent(
        client=OpenAIChatClient(model="gpt-4o-mini"),
        instructions="Verify facts using your Wikipedia tools and cite the permalink.",
        tools=wikivectors_tools(limit=3),  # reads WIKIVECTORS_KEY; optional only=[...]
    )
    result = await agent.run("Who won the 2026 FIFA World Cup?")
    print(result.text)

asyncio.run(main())
```

Or use single-tool builders like `search_wikipedia_tool(limit=3)`.

## AutoGen

```bash
pip install "wikivectors[autogen]" autogen-agentchat "autogen-ext[openai]"
```

Native async `autogen_core.tools.FunctionTool` objects and `StaticWorkbench` (`wikivectors_workbench()`) (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from wikivectors.autogen import wikivectors_tools

async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")
    try:
        agent = AssistantAgent(
            name="wikipedia_researcher",
            model_client=model_client,
            system_message="Verify facts using your Wikipedia tools and cite the permalink.",
            tools=wikivectors_tools(limit=3),  # reads WIKIVECTORS_KEY; optional only=[...]
            reflect_on_tool_use=True,
        )
        result = await agent.run(task="Who won the 2026 FIFA World Cup?")
        print(result.messages[-1].content)
    finally:
        await model_client.close()

asyncio.run(main())
```

Or pass `workbench=wikivectors_workbench(limit=3)` (a `StaticWorkbench`) or use single-tool builders like `search_wikipedia_tool(limit=3)`.

## Haystack

```bash
pip install "wikivectors[haystack]"
```

Retriever component (`@component` returning Haystack `Document` objects for `Pipeline.run()` and `Pipeline.run_async()`):

```python
from haystack import Pipeline
from wikivectors.haystack import WikiVectorsRetriever

pipe = Pipeline()
pipe.add_component("retriever", WikiVectorsRetriever(top_k=3))
out = pipe.run({"retriever": {"query": "who won the 2026 FIFA World Cup"}})
for doc in out["retriever"]["documents"]:
    print(doc.meta["title"], doc.meta["permalink"])
```

Native Haystack `Tool` objects and `Toolset` (`wikivectors_toolset()`) for `Agent` (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from wikivectors.haystack import wikivectors_tools

agent = Agent(
    chat_generator=OpenAIChatGenerator(model="gpt-4o-mini"),
    system_prompt="Verify facts using your Wikipedia tools and cite the permalink.",
    tools=wikivectors_tools(limit=3),  # reads WIKIVECTORS_KEY; optional only=[...]
)
result = agent.run(messages=[ChatMessage.from_user("Who won the 2026 FIFA World Cup?")])
print(result["last_message"].text)
```

Or pass `tools=wikivectors_toolset(limit=3)` (a Haystack `Toolset`) or use single-tool builders like `search_wikipedia_tool(limit=3)`.

## DSPy

```bash
pip install "wikivectors[dspy]"
```

Retriever module (`WikiVectorsRM`, a `dspy.Retrieve` subclass usable globally with `dspy.configure(rm=...)` or called directly):

```python
import dspy
from wikivectors.dspy import WikiVectorsRM

dspy.configure(rm=WikiVectorsRM(k=3))  # reads WIKIVECTORS_KEY
passages = dspy.Retrieve(k=3)("who won the 2026 FIFA World Cup").passages
for p in passages:
    print(p)
```

Native `dspy.Tool` objects for `dspy.ReAct` (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
import dspy
from wikivectors.dspy import wikivectors_tools

dspy.configure(lm=dspy.LM("openai/gpt-4o-mini"))
react = dspy.ReAct(
    "question -> answer",
    tools=wikivectors_tools(limit=3),  # reads WIKIVECTORS_KEY; optional only=[...]
)
result = react(question="Who won the 2026 FIFA World Cup? Cite the Wikipedia permalink.")
print(result.answer)
```

Or use single-tool builders like `search_wikipedia_tool(limit=3)`.

## LiveKit Agents

```bash
pip install "wikivectors[livekit]" livekit-plugins-openai
```

Native async `livekit.agents.llm.FunctionTool` objects and `WikiVectorsToolset` (`wikivectors_toolset()`) for voice and multimodal agents (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
import asyncio
from livekit.agents import Agent, AgentSession
from livekit.plugins import openai
from wikivectors.livekit import wikivectors_tools

async def main():
    agent = Agent(
        instructions="Verify facts using your Wikipedia tools and cite the permalink.",
        tools=wikivectors_tools(limit=3),  # reads WIKIVECTORS_KEY; optional only=[...]
    )
    async with AgentSession(llm=openai.LLM(model="gpt-4o-mini")) as session:
        await session.start(agent)
        result = await session.run(user_input="Who won the 2026 FIFA World Cup?")
        for ev in result.events:
            if getattr(getattr(ev, "item", None), "type", None) == "message":
                print("".join(ev.item.content))

asyncio.run(main())
```

Or pass `tools=[wikivectors_toolset(limit=3)]` (a `livekit.agents.llm.Toolset`) to `Agent(...)` or `AgentSession(...)`, or use single-tool builders like `search_wikipedia_tool(limit=3)`.

## Pipecat

```bash
pip install "wikivectors[pipecat]"
```

Native async Pipecat `FunctionSchema` objects (with attached handlers that auto-register on Pipecat 1.14+), `ToolsSchema` (`wikivectors_tools_schema()`), and explicit `register_wikivectors_tools(llm)` for voice and multimodal pipelines (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
from pipecat.processors.aggregators.llm_context import LLMContext
from wikivectors.pipecat import wikivectors_tools

# Pipecat 1.14+: handlers auto-register from FunctionSchema(handler=...).
context = LLMContext(
    messages=[{"role": "system", "content": "Verify facts using your Wikipedia tools and cite the permalink."}],
    tools=wikivectors_tools(limit=3),  # reads WIKIVECTORS_KEY; optional only=[...]
)
```

Or register explicitly on any Pipecat version (with optional `cancel_on_interruption` / `timeout_secs`):

```python
from wikivectors.pipecat import register_wikivectors_tools

tools = register_wikivectors_tools(llm, limit=3)
context = LLMContext(messages=[...], tools=tools)
```

Or use `wikivectors_tools_schema(limit=3)` (a `ToolsSchema`) or single-tool builders like `search_wikipedia_tool(limit=3)`.

## Claude Agent SDK

```bash
pip install "wikivectors[claude-agent-sdk]"
```

Native in-process Claude Agent SDK MCP server (`wikivectors_mcp_server()`), read-only `SdkMcpTool` objects (`wikivectors_tools()`), and `allowed_tools` helper (`wikivectors_allowed_tools()`) (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
import asyncio
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
from wikivectors.claude_agent_sdk import wikivectors_allowed_tools, wikivectors_mcp_server

async def main():
    options = ClaudeAgentOptions(
        system_prompt="Verify facts using your Wikipedia tools and cite the permalink.",
        mcp_servers={"wikivectors": wikivectors_mcp_server(limit=3)},  # reads WIKIVECTORS_KEY; optional only=[...]
        allowed_tools=wikivectors_allowed_tools(),
    )
    async with ClaudeSDKClient(options=options) as client:
        await client.query("Who won the 2026 FIFA World Cup?")
        async for message in client.receive_response():
            for block in getattr(message, "content", []) or []:
                if getattr(block, "text", None):
                    print(block.text)

asyncio.run(main())
```

Or build the five `SdkMcpTool` objects directly with `wikivectors_tools(limit=3)` (or single-tool builders like `search_wikipedia_tool(limit=3)`) to combine with your own tools in `create_sdk_mcp_server(...)`.

## CAMEL-AI

```bash
pip install "wikivectors[camel]"
```

Native CAMEL-AI `BaseToolkit` (`WikiVectorsToolkit` / `wikivectors_toolkit()`) and OpenAI-strict `FunctionTool` objects (`wikivectors_tools()`) for `ChatAgent` and `Workforce` (`search_wikipedia`, `get_wikipedia_pages`, `answer_wikipedia_question`, `check_wikipedia_claims`, `get_wikipedia_page_facts`):

```python
from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from wikivectors.camel import wikivectors_toolkit

model = ModelFactory.create(
    model_platform=ModelPlatformType.OPENAI,
    model_type=ModelType.GPT_4O_MINI,
)
toolkit = wikivectors_toolkit(limit=3)  # reads WIKIVECTORS_KEY; optional only=[...]
agent = ChatAgent(
    system_message="Verify facts using your Wikipedia tools and cite the permalink.",
    model=model,
    tools=toolkit.get_tools(),
)
response = agent.step("Who won the 2026 FIFA World Cup?")
print(response.msgs[0].content)
```

Or pass `tools=wikivectors_tools(limit=3)` directly, instantiate `WikiVectorsToolkit(limit=3)`, or use single-tool builders like `search_wikipedia_tool(limit=3)`.

## License

The client is MIT. Wikipedia text is CC BY-SA 4.0: show the `attribution` line, or at least the link, wherever you show the text.

<!-- mcp-name: com.wikivectors/search -->
