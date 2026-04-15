# langchain-u

A hands-on learning project for building LLM-powered applications with [LangChain](https://www.langchain.com/), Anthropic Claude, and Ollama. Each script introduces a new concept, building from basic chains to fully autonomous agentic loops.

---

## Project Structure

```
langchain-u/
├── main.py                      # Project entry point (placeholder)
├── 001_hello_world.py           # Prompt templates and basic LLM chains
├── 002_react_search_agent.py    # ReAct agent with Tavily web search
├── 003_langchain_agent_loop.py  # Agentic loop using LangChain abstractions
├── 003_raw_agent_loop.py        # Agentic loop using raw Ollama API (no LangChain)
├── pyproject.toml               # Project metadata and dependencies
└── uv.lock                      # Pinned dependency lockfile (UV)
```

---

## Prerequisites

- Python 3.11+
- [UV](https://github.com/astral-sh/uv) package manager
- [Ollama](https://ollama.com/) installed locally with `llama3.2:latest` pulled (for `003_raw_agent_loop.py`)
- API keys (see Environment Setup below)

---

## Environment Setup

Create a `.env` file in the project root:

```dotenv
ANTHROPIC_API_KEY=your_anthropic_api_key
TAVILY_API_KEY=your_tavily_api_key        # required for 002_react_search_agent.py
LANGSMITH_API_KEY=your_langsmith_api_key  # optional, for tracing
MODEL_NAME=claude-opus-4-6
LANGSMITH_TRACING=true                    # optional, enables LangSmith tracing
```

Install dependencies:

```bash
uv sync
```

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `langchain` | >=1.2.15 | Core LangChain framework |
| `langchain-anthropic` | >=1.4.0 | Claude model integration |
| `langchain-tavily` | >=0.2.17 | Tavily web search tool |
| `ollama` | >=0.6.1 | Local LLM via Ollama |
| `tavily-python` | >=0.7.23 | Tavily search API client |
| `python-dotenv` | >=1.2.2 | `.env` file loading |

---

## Scripts

### `001_hello_world.py` — Basic Chain

**Concepts:** `PromptTemplate`, LLM initialization, pipe chains (`|`)

The simplest LangChain pattern: a prompt template piped into a Claude model. Takes a block of text about a person and asks the LLM to produce a summary and two interesting facts.

```bash
python 001_hello_world.py
```

**Key code:**
```python
chain = summary_prompt_template | llm
response = chain.invoke({"information": information})
```

**What to learn:**
- How `PromptTemplate` interpolates variables into a prompt string
- How the LangChain pipe operator (`|`) composes a chain
- How to invoke a chain and access the response content

---

### `002_react_search_agent.py` — ReAct Search Agent

**Concepts:** `create_agent`, tool binding, Pydantic structured output, `TavilySearch`

Demonstrates the [ReAct](https://arxiv.org/abs/2210.03629) (Reasoning + Acting) pattern. The agent is given a web search tool and a structured output schema, then asked to find job listings in Athens, Greece.

```bash
python 002_react_search_agent.py
```

**Structured output models:**
```python
class Source(BaseModel):
    url: str

class AgentResponse(BaseModel):
    answer: str
    sources: List[Source]
```

**What to learn:**
- How LangChain's `create_agent` wires together an LLM, tools, and a response schema
- How Pydantic models enforce structured output from the agent
- How `TavilySearch` gives the agent live web access

---

### `003_langchain_agent_loop.py` — Agentic Loop (LangChain)

**Concepts:** `@tool` decorator, `bind_tools`, `SystemMessage`/`HumanMessage`/`ToolMessage`, manual iteration loop

A complete agentic loop built with LangChain abstractions. The agent has two tools — a product price lookup and a discount calculator — and must chain them together to answer a pricing query. The loop processes one tool call per iteration, enforcing sequential reasoning.

```bash
python 003_langchain_agent_loop.py
```

**Tools:**
| Tool | Description |
|---|---|
| `get_product_price(product)` | Returns price from catalog: laptop $1299, headphones $149.95, keyboard $89.50 |
| `apply_discount(price, discount_tier)` | Applies bronze (5%), silver (12%), or gold (34%) discount |

**Agent loop:**
```python
for iteration in range(1, MAX_ITERATIONS + 1):
    ai_message = llm_with_tools.invoke(messages)
    if not ai_message.tool_calls:
        return ai_message.content          # Final answer
    tool_call = ai_message.tool_calls[0]  # One tool per iteration
    observation = tools_dict[tool_name].invoke(tool_args)
    messages.append(ai_message)
    messages.append(ToolMessage(content=str(observation), tool_call_id=...))
```

**What to learn:**
- How `@tool` automatically generates a JSON schema from type hints and docstrings
- How `llm.bind_tools()` makes tool metadata available to the LLM
- How to build a manual iteration loop with LangChain message types
- How `ToolMessage` closes the tool-call round-trip for the LLM

---

### `003_raw_agent_loop.py` — Agentic Loop (Raw Ollama)

**Concepts:** Raw Ollama API, manual JSON tool schemas, `@traceable`, attribute vs. dict access

The same agentic loop as above, but implemented **without LangChain** using the `ollama` Python SDK directly and a local `llama3.2` model. Each difference from the LangChain version is annotated inline with `# Difference N:` comments.

```bash
# Requires Ollama running locally with llama3.2:latest
python 003_raw_agent_loop.py
```

**Key differences from the LangChain version:**

| # | LangChain (`003_langchain_agent_loop.py`) | Raw Ollama (`003_raw_agent_loop.py`) |
|---|---|---|
| 1 | `@tool` generates JSON schema automatically | Manual JSON schema definition required |
| 2 | `init_chat_model()` / `ChatAnthropic` | `ollama.chat(model=MODEL, ...)` |
| 3 | LangSmith tracing is automatic | Must add `@traceable` manually to each function |
| 4 | `llm_with_tools.invoke(messages)` | `ollama.chat()` returns a response object |
| 5 | `tool_call.get("name")` (dict) | `tool_call.function.name` (attribute) |
| 6 | `tool.invoke(tool_args)` | Direct function call: `tool_fn(**tool_args)` |
| 7 | `ToolMessage(content=..., tool_call_id=...)` | `{"role": "tool", "content": ...}` dict |

**Gold discount rate:** 23% in the raw version vs. 34% in the LangChain version — intentional to highlight that these are independent implementations.

**What to learn:**
- What LangChain's abstractions are actually doing under the hood
- How to write raw JSON tool schemas for any LLM API
- How LangSmith tracing integrates at the function level without a framework
- The difference between LangChain's message objects and plain role/content dicts

---

## Learning Progression

The scripts form a deliberate progression:

```
001_hello_world.py
  └─ Basic: prompt + LLM chain

002_react_search_agent.py
  └─ Intermediate: agent + external tool + structured output

003_langchain_agent_loop.py          003_raw_agent_loop.py
  └─ Advanced: custom agent loop       └─ Advanced: same loop, no framework
     with LangChain abstractions            reveals what LangChain hides
```

---

## Observability

This project is configured for [LangSmith](https://smith.langchain.com/) tracing. When `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set, all LLM calls and tool invocations are logged automatically (LangChain) or via `@traceable` decorators (raw Ollama).
