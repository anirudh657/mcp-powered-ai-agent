# MCP-Powered AI Agent

An AI agent that connects a Gemini LLM to real tools and live data through the **Model Context Protocol (MCP)**. You ask a question in plain language, in text or by voice. The agent decides which tools it needs, runs them (several at once when it can), reads the results, and answers. A live dashboard shows every step as it happens.

[![Tests](https://github.com/anirudh657/mcp-powered-ai-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/anirudh657/mcp-powered-ai-agent/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.13%20%7C%203.14-3776AB?logo=python&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-Python%20SDK%202.4-7c3aed)
![Gemini](https://img.shields.io/badge/LLM-Gemini-4285F4?logo=googlegemini&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![The Stack command centre: the app, the Gemini agent loop and the MCP servers, with a chart answer in the chat](docs/screenshot.png)

*The web dashboard during a test run: three layers (your app, the agent loop, the MCP servers), a tool card, a chart drawn by a tool, and a streamed answer.*

---

## Contents

- [What it can do](#what-it-can-do)
- [How it works](#how-it-works)
- [Tools](#tools)
- [Safety](#safety)
- [Quick start](#quick-start)
- [Using the agent](#using-the-agent)
- [Configuration](#configuration)
- [Tests](#tests)
- [Project structure](#project-structure)
- [Tech stack](#tech-stack)
- [Roadmap](#roadmap)
- [License](#license)

## What it can do

| Feature | What it means |
| --- | --- |
| **Agent loop** | Think → call tools → read results → think again, for up to 8 steps, until the task is done. |
| **Parallel tool calls** | "Weather in Delhi, Mumbai and Chennai" runs three tool calls at the same time, not one by one. |
| **Two MCP servers** | `my-tools` (12 tools written for this project) and the official ready-made `fetch` server for reading web pages. |
| **Approval for changes** | Tools that change something (like saving a note) wait for your **Allow** or **Deny**. |
| **Prompt-injection guard** | If a web page or file tells the agent to open another link, the agent must ask you first. |
| **Search your own files (RAG)** | Put PDFs and text files in `files/` and ask questions about them. Passages are ranked with BM25. |
| **Charts** | The agent can draw bar and line charts, or plot a maths function, right inside the chat. |
| **Streaming answers** | Words appear as Gemini writes them, not all at once at the end. |
| **Voice input** | Speak your question (English or Hindi) with the browser's Web Speech API. |
| **Voice output** | Answers are read aloud with natural Microsoft Edge voices, with the browser's own voice as a backup. |
| **Model fallback** | If a Gemini model is busy, missing or out of free quota, the agent switches to the next model by itself. |
| **Short-term memory** | Remembers the last 10 questions, so follow-ups like "and tomorrow?" work. |
| **Live dashboard** | Shows each tool lighting up, tool inputs and results, timings, tokens and a live log. |
| **Terminal mode** | The same agent also runs as a plain chat in the terminal. |

## How it works

```mermaid
flowchart TB
    U["You: text or voice"] --> APP
    subgraph APP["Your app: web_app.py + static/index.html"]
        UI["Dashboard and chat<br/>(streams events over SSE)"]
    end
    APP --> LOOP
    subgraph LOOP["Agent loop: chat.py"]
        G["Gemini picks tools<br/>and writes the answer"]
    end
    LOOP -- "MCP over stdio" --> S1
    LOOP -- "MCP over stdio" --> S2
    subgraph S1["my-tools: server.py (12 tools)"]
        T1["weather, notes, calculator, time,<br/>dates, Wikipedia, files, search, charts"]
    end
    subgraph S2["fetch: official MCP server"]
        T2["reads any web page"]
    end
    T1 --> API["Open-Meteo, Wikipedia,<br/>your files folder"]
    T2 --> WEB["The web"]
```

1. **You ask** a question in the web page (or the terminal).
2. **The agent loop** (`chat.py`) sends your question and the list of available tools to Gemini.
3. **Gemini replies** either with an answer, or with one or more tool calls such as `get_weather(city="Delhi")`.
4. **The agent runs the tools** on the right MCP server. Tools that change something wait for your approval first.
5. **The results go back to Gemini**, which either asks for more tools or writes the final answer.
6. **The web app streams every event** (thinking, tool start and end, chart, answer words) to the page, so you watch the agent work.

The LLM never runs code itself. It can only *ask* for a tool. The program checks the request, runs the tool and hands back the result. That is the core idea behind tool calling and MCP.

## Tools

| Tool | Server | What it does | Changes anything? |
| --- | --- | --- | --- |
| `get_weather` | my-tools | Current weather for any city (Open-Meteo, no key needed) | No |
| `save_note` | my-tools | Saves a note to `notes.txt` | **Yes, asks first** |
| `read_notes` | my-tools | Reads your saved notes | No |
| `calculate` | my-tools | Safe maths (no `eval`), e.g. `sqrt(2) * sin(pi/4)` | No |
| `get_current_time` | my-tools | Time in any time zone | No |
| `days_between` | my-tools | Days between two dates | No |
| `search_wikipedia` | my-tools | Short summary of a Wikipedia article | No |
| `list_files` | my-tools | Lists files in the `files/` folder | No |
| `read_file` | my-tools | Reads a file (PDF, TXT, MD, CSV, JSON, PY, HTML, LOG), in parts | No |
| `search_files` | my-tools | Finds the best passages across all your files (BM25) | No |
| `make_chart` | my-tools | Bar or line chart from numbers | No |
| `plot_function` | my-tools | Graph of a maths function, e.g. `x**2 - 3*x` | No |
| `fetch` | fetch | Reads a web page from a link | No |

## Safety

- **Your API key stays local.** It lives in `.env`, which `.gitignore` keeps out of Git. Use `.env.example` as the template.
- **Approval for changes.** Tools marked as changing something (`save_note`) never run without your click.
- **Prompt-injection guard.** Text from web pages and files is treated as data. A link the agent found in a page, rather than one you typed, needs your approval before it is opened (Wikipedia is trusted).
- **Sandboxed files.** `read_file`, `list_files` and `search_files` can only see the `files/` folder. Paths like `../.env` are refused, and a test checks this.
- **Safe calculator.** Maths is parsed with Python's `ast` module and only allows numbers, operators and a short list of functions.
- **Limits.** At most 8 steps per question, a 90-second timeout per tool call, and 10 questions of memory.
- **Privacy note.** On Gemini's free tier, Google may use your prompts to improve its products. Don't put private files in `files/`.

## Quick start

You need **Python 3.13 or 3.14** and a free **Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey).

**Windows (PowerShell)**

```powershell
git clone https://github.com/anirudh657/mcp-powered-ai-agent.git
cd mcp-powered-ai-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env      # then open .env and paste your key
.\.venv\Scripts\python.exe -m uvicorn web_app:app --host 127.0.0.1 --port 8080
```

**macOS / Linux**

```bash
git clone https://github.com/anirudh657/mcp-powered-ai-agent.git
cd mcp-powered-ai-agent
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env             # then open .env and paste your key
.venv/bin/python -m uvicorn web_app:app --host 127.0.0.1 --port 8080
```

Then open **http://127.0.0.1:8080**.

## Using the agent

**Web dashboard** (recommended): start it as above and try:

- `What's the weather in Delhi, Mumbai and Chennai? Show it as a chart.`
- `How many days until 15 August 2027, and what time is it in Tokyo?`
- `Save a note: buy milk` (you'll be asked to approve it)
- `Search my files for the refund policy` (after putting a PDF in `files/`)
- `Plot x**2 - 3*x from -5 to 5`
- `Summarise https://en.wikipedia.org/wiki/Model_Context_Protocol`

Click 🎤 to ask by voice (click **EN**/**HI** to switch language), and **▶ Listen** under an answer to hear it. Turn on **Voice replies** to hear every answer.

**Terminal chat:**

```powershell
.\.venv\Scripts\python.exe chat.py
```

**Demo mode** (no API key, nothing real runs): open `http://127.0.0.1:8080/?demo`.

## Configuration

| Setting | Where | Default |
| --- | --- | --- |
| Gemini API key | `.env` → `GEMINI_API_KEY` | none (required) |
| Models, in order of preference | `MODELS` in `chat.py` | `gemini-3.5-flash-lite`, then `gemini-3.1-flash-lite` |
| Max agent steps per question | `MAX_STEPS` in `chat.py` | 8 |
| Questions remembered | `MAX_QUESTIONS` in `chat.py` | 10 |
| MCP servers | `SERVERS` in `chat.py` | `my-tools`, `fetch` |
| Voices | `VOICES` in `speech.py` | `en-IN-NeerjaNeural`, `hi-IN-SwaraNeural` |

To add your own MCP server, add an entry to `SERVERS` in `chat.py`. Its tools show up in the agent and on the dashboard automatically.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

88 tests cover the tools, the file sandbox, the calculator, the prompt-injection guard, model fallback, streaming, charts, search and voice output. They use stand-ins for Gemini and the voice service, so they need no API key and no internet. GitHub Actions runs them on every push.

## Project structure

```
mcp-powered-ai-agent/
├── server.py          # MCP server "my-tools": the 12 tools
├── chat.py            # Agent loop: Gemini, tool routing, approvals, fallback, streaming
├── web_app.py         # FastAPI backend: streams agent events to the page, /api/speak
├── speech.py          # Voice output: cleans Markdown and makes audio with Edge TTS
├── static/index.html  # Dashboard and chat (plain HTML, CSS and JavaScript)
├── tests/             # pytest suite
├── docs/              # PRD and screenshot
├── test_client.py     # Step 1: call the tools by hand (no AI)
├── tool_calling.py    # Step 2: the AI picks one tool
├── agent.py           # Step 3: the first agent loop
├── speed_check.py     # Checks that tool calls really run in parallel
├── requirements.txt   # Pinned package versions
├── .env.example       # Template for your .env
└── LICENSE
```

The project was built step by step, so the early files are kept as a learning path: `test_client.py` → `tool_calling.py` → `agent.py` → `chat.py` → `web_app.py`. The full plan is in the [product requirements document](docs/PRD.md).

## Tech stack

- **[MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)** for the tool server and clients
- **[mcp-server-fetch](https://github.com/modelcontextprotocol/servers/tree/main/src/fetch)**, the official web-page reader
- **Google Gemini** through `google-genai`
- **FastAPI** and **Uvicorn** with Server-Sent Events
- **edge-tts** for voice output, the **Web Speech API** for voice input
- **pypdf** for reading PDFs, **httpx** for web requests
- **pytest** for tests
- Plain HTML, CSS and JavaScript for the page (no framework, no build step)

## Roadmap

- [ ] Connect `server.py` to VS Code Copilot as an MCP server
- [ ] Remember city locations to make weather faster
- [ ] Dates on notes, and a `delete_note` tool
- [ ] Pick the Gemini model from the dashboard

## License

[MIT](LICENSE) © 2027 Anirudh Arora
