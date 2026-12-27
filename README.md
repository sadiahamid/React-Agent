# ReAct Agent From Scratch

A **transparent ReAct agent** written in plain Python, with **no agent framework** (no LangChain, no LlamaIndex).
The LLM follows a **Thought → Action → Observation** loop, calls tools, **reflects on its mistakes**, retries with a corrected plan, and every step is logged and visible in a web app.

## Why this project

| Problem | How this project addresses it |
|---|---|
| LLMs are unreliable at math and have no live data | A safe **calculator** tool and live **weather / currency** API tools |
| LLMs cannot fix their own mistakes | A **reflection** step writes what went wrong and a corrected plan |
| Frameworks hide how agents decide | The whole loop is ~150 lines you can read, and a **trace viewer** shows every step |

## Architecture

```
            ┌────────────────────────── ReAct loop (agent/agent.py) ──────────────────────────┐
 question → │  prompt = question + history                                                      │
            │     │                                                                             │
            │     ▼                                                                             │
            │   LLM ──► parser (agent/parser.py) ──► Final Answer? ──yes──► done (success)      │
            │                │ parse error                │ no                                  │
            │                │                            ▼                                     │
            │                │                     Tool registry (agent/tools.py)               │
            │                │                     calculator | weather | currency              │
            │                │                            │ ToolError / unknown tool / repeat   │
            │                ▼                            ▼                                     │
            │            ┌────────── Reflection (LLM writes: what went wrong + new plan) ──┐    │
            │            └──────────────► appended to history, loop continues ─────────────┘    │
            │  Guards: max_steps · max_reflections · repeated-failed-action block · LLM errors  │
            └───────────────────────────────────────────────────────────────────────────────────┘
                 every step ──► Step objects ──► logs/agent_runs.jsonl ──► web trace viewer
```

### Checklist

- [x] ReAct loop in Python, no framework: `agent/agent.py`
- [x] Math tool: `agent/tools.py` (AST-based safe evaluator, **no `eval()`**)
- [x] API tools: weather (Open-Meteo) and currency (`open.er-api.com` with Frankfurter fallback, covering 160+ currencies including PKR), both free, **no API keys**
- [x] Parser for Thought / Action / Action Input / Final Answer: `agent/parser.py`
- [x] Reflection mechanism for error recovery: `ReActAgent.run` → `reflect()`
- [x] Max iterations and error handling: `max_steps`, `max_reflections`, timeouts, typed errors
- [x] Test cases for success and failure: `tests/test_agent.py` (47 tests, fully offline)
- [x] Web app showing the reasoning trace: `app.py` + `templates/index.html` (with step filters, run history, registered tools panel, and JSON export)
- [x] GitHub repo with README: this file (`.env` safely ignored, `.env.example` included)

## Quick start

```bash
git clone <your-repo-url> && cd react-agent
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py               # open http://127.0.0.1:5000
```

The web UI is intentionally minimal: type any question and click **Run agent** (automatically uses your configured Hosted API), or click any of the 7 offline demo scenario chips to run them instantly — covering math, multi-step chaining, division by zero, unknown tool recovery, wrong input recovery, API/currency error recovery, and hitting the max-steps guard. The loop, tools, failures, reflection, and JSONL logging all run for real; only the demo scenarios use pre-written model replies.

It also includes:
- **Registered Tools** sidebar (`/api/tools`) showing each tool's description and required JSON schema
- **Run History** sidebar (`/api/runs`) loaded from `logs/agent_runs.jsonl` so you can reopen any past trace (plus clear button)
- **Step filter pills** (All / Thought / Action / Observation / Reflection / Error / Final) and **Copy JSON** button
- **Backend status pill** (`/api/status`) showing whether `LLM_API_KEY` is configured (without exposing the key)

### Choose a real LLM (pick one)

**A. Free hosted API (no install).** Any OpenAI-compatible provider works. Get a free key, then set env vars:

| Provider | `LLM_BASE_URL` | `LLM_MODEL` example | Key from |
|---|---|---|---|
| Groq (default) | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` | console.groq.com |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-2.0-flash` | aistudio.google.com |
| OpenRouter | `https://openrouter.ai/api/v1` | a model ending in `:free` | openrouter.ai |

```bash
# Option 1: Copy .env.example to .env and fill in your key (app.py loads .env automatically)
cp .env.example .env

# Option 2: Set environment variables directly
# Linux/macOS                      # Windows PowerShell
export LLM_API_KEY="your-key"      # $env:LLM_API_KEY="your-key"
export LLM_BASE_URL="https://api.groq.com/openai/v1"   # optional, Groq is the default
export LLM_MODEL="llama-3.3-70b-versatile"             # optional
python app.py                      # then choose "Hosted API" in the UI
```

**B. Ollama (local, offline).** Install from https://ollama.com, run `ollama pull llama3.2`, then choose "Ollama" in the UI
(`OLLAMA_MODEL` and `OLLAMA_HOST` env vars are supported).

Use it from code:

```python
from agent import ReActAgent, make_llm, build_default_registry

agent = ReActAgent(make_llm("api"), build_default_registry(), max_steps=8)   # or make_llm("ollama")
result = agent.run("What is 25 USD in PKR, and what is that times 3?")
print(result.status, result.answer)
for step in result.steps:
    print(step.kind, step.content)
```

Environment variables: `OLLAMA_MODEL` (default `llama3`), `OLLAMA_HOST` (default `http://localhost:11434`).

## Example trace (failure → reflection → recovery)

```
#1 thought      I need to divide 144 by (12 - 12).
#2 action       calculator({"expression": "144 / (12 - 12)"})
#3 observation  Error: Division by zero is undefined.
#4 reflection   I divided by zero. I should not retry the same expression; I will explain that no result exists.
#5 thought      The reflection says the expression is mathematically undefined.
#6 final        144 / (12 - 12) has no result because 12 - 12 = 0 and division by zero is undefined.
```

## How error handling works

| Situation | What happens |
|---|---|
| Tool raises an error (division by zero, API 500, timeout, city not found) | Error becomes the Observation → reflection → retry |
| Model calls a tool that does not exist | Error lists the available tools → reflection |
| Wrong or missing arguments | Validated by the registry → reflection |
| Model output is not in ReAct format / invalid JSON | `ParseError` → format reminder → reflection |
| Model repeats an action that already failed | Blocked without running → reflection |
| Model hallucinates an `Observation:` | Stripped by the parser; only real tools write observations |
| Too many reflections (`max_reflections`, default 3) | Run ends with status `failed` |
| No final answer after `max_steps` (default 8) | Run ends with status `max_steps` |
| LLM unreachable | Run ends with status `error` and the trace shows why |
| Optional `verify_final=True` | An LLM check can reject a final answer that contradicts the observations, which triggers reflection |

## Adding your own tool

```python
from agent import Tool, build_default_registry

def word_count(text: str) -> str:
    return str(len(text.split()))

registry = build_default_registry()
registry.register(Tool(
    name="word_count",
    description="Count the words in a text.",
    params={"text": "string"},
    func=word_count,
    required=("text",),
))
```

The tool automatically appears in the system prompt. Raise `ToolError("clear message")` for failures the agent should recover from.

## Tests

```bash
python -m pytest -q
```

Covers: math, weather, currency, multi-tool chains; division by zero, API errors, unknown tools, bad arguments,
malformed output, invalid JSON, repeated failures, reflection budget, max steps, LLM outage, answer verification,
parser edge cases, math-sandbox injection attempts, JSONL logging, and the web API.
Tests use `ScriptedLLM` and mocked HTTP, so they need no network and no model.

## Project structure

```
agent/
  agent.py     ReAct loop, Step/RunResult, reflection, logging
  parser.py    Thought/Action/Final Answer parser
  tools.py     Tool registry, calculator, weather, currency
  llm.py       OpenAICompatLLM, OllamaLLM, ScriptedLLM (stdlib only)
  prompts.py   System, reflection and verification prompts
  demo.py      Offline demo scenarios for the web app
app.py         Flask app (/, /api/run, /api/scenarios, /api/tools, /api/runs, /api/status)
templates/     Trace viewer UI (no external CDN dependencies)
tests/         pytest suite (47 offline tests)
logs/          agent_runs.jsonl (one JSON record per run, gitignored)
.env.example   Environment variable template (.env is gitignored)
```

## Push to GitHub

This project includes a `.gitignore` that excludes `.env`, `.venv/`, caches, and `logs/*.jsonl` so secrets and local logs are never committed.

```bash
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```

## Limitations and ideas

- Small local models may break the format often. That is exactly what the parser and reflection are for, and a larger model (e.g. `qwen2.5:7b`) helps.
- Possible extensions: streaming the trace live (SSE), a web-search tool, parallel tool calls, evaluation over a benchmark of questions, comparing models by success rate.
