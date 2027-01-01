# Product Requirements Document: MCP-Powered AI Agent

| | |
| --- | --- |
| **Owner** | Anirudh Arora |
| **Status** | Version 1 complete (Steps 1–15) |
| **Last updated** | January 2027 |
| **Repository** | [anirudh657/mcp-powered-ai-agent](https://github.com/anirudh657/mcp-powered-ai-agent) |

## 1. Summary

The MCP-Powered AI Agent connects a large language model (Google Gemini) to real-world tools and live data through the Model Context Protocol (MCP). The user asks in plain language, by text or voice. The agent plans which tools to use, runs them safely, and answers with text, charts or speech. A live dashboard makes every step of the agent's reasoning and tool use visible.

## 2. Problem

A chat model on its own:

- **Can't see live data.** It doesn't know today's weather, the current time in another city, or what is in your files.
- **Can't act.** It can't save a note, read a web page or draw a chart.
- **Is a black box.** When it does use tools, users rarely see which tools ran, with what inputs, or how long they took.
- **Is risky when connected to tools.** Text from a web page can try to steer the model (prompt injection), and tools that change things need a human check.

## 3. Goals

1. Let an LLM use real tools through a standard protocol (MCP), so new tools and servers plug in without changing the agent.
2. Handle multi-step tasks with an agent loop, and run independent tool calls in parallel.
3. Keep the user in control: approval for changes, a guard against prompt injection, and a sandbox for files.
4. Make the agent's work visible in a live dashboard.
5. Stay free to run: free Gemini tier, free public APIs, free voices.
6. Serve as a learning project, with each step kept readable and explained in comments.

## 4. Non-goals (version 1)

- Multi-user accounts, logins or hosting for the public
- Long-term memory across sessions or a vector database
- Tools that send messages, spend money or delete data
- Mobile apps (the web page works on phones, but there is no native app)

## 5. Users

| User | Need |
| --- | --- |
| **Student or developer learning agents** | See how tool calling, MCP and the agent loop work, step by step, with code they can read. |
| **Everyday user** | Ask practical questions (weather, time, dates, maths, "what does this PDF say?") and get grounded answers. |
| **Reviewer or recruiter** | Understand the project quickly from the dashboard, README and tests. |

## 6. User stories

1. As a user, I can ask "What's the weather in Delhi, Mumbai and Chennai?" and get all three in one answer, fetched in parallel.
2. As a user, I can ask a follow-up like "and tomorrow?" and the agent remembers the context.
3. As a user, I'm asked to **Allow** or **Deny** before the agent saves a note.
4. As a user, if a web page tells the agent to open another link, I'm asked first.
5. As a user, I can put PDFs in a folder and ask questions about them.
6. As a user, I can ask for a chart and see it in the chat.
7. As a user, I can speak my question in English or Hindi and hear the answer read aloud.
8. As a learner, I can watch each tool light up, see its inputs, result and timing, and follow the live log.
9. As a user, if one Gemini model is busy or out of quota, the agent keeps working with another model.
10. As a developer, I can run one command to test everything without an API key.

## 7. Functional requirements

### 7.1 Agent loop

| ID | Requirement |
| --- | --- |
| F1 | Send the question and the tool list to Gemini. Run any requested tools and return the results until Gemini answers, up to **8 steps**. |
| F2 | Run independent tool calls from one step **in parallel**. Tools that need approval are asked about one at a time first. |
| F3 | Remember the last **10 questions** and shorten old tool results so the context stays small. |
| F4 | On errors 404, 429, 500, 503 or 504, **switch to the next model** and rest the failed one (30 minutes for a daily quota, 60 seconds otherwise). |
| F5 | **Stream** answer words to the page as they arrive. If a lead-in turns into a tool call, clear it. |
| F6 | Turn network and timeout errors into short, friendly messages instead of crashes. |

### 7.2 Tools (MCP)

| ID | Requirement |
| --- | --- |
| F7 | Provide a `my-tools` server with 12 tools: weather, save and read notes, calculator, time, days between dates, Wikipedia, list, read and search files, charts and function plots. |
| F8 | Connect the official `fetch` server to read web pages. |
| F9 | Mark each tool as read-only or changing, using MCP tool annotations. |
| F10 | Return charts as structured output so the page can draw them. |
| F11 | Search files with BM25 over overlapping passages (700 characters, 120 overlap), returning the top 3. |

### 7.3 Safety

| ID | Requirement |
| --- | --- |
| S1 | Tools that change something require the user's approval (timeout 120 seconds, then denied). |
| S2 | Opening a link the user didn't type requires approval, except trusted sites (Wikipedia). |
| S3 | File tools can only read inside the `files/` folder. |
| S4 | The calculator never uses `eval`. It parses expressions with `ast` and allows only safe operations. |
| S5 | The API key is read from `.env`, which is never committed. |
| S6 | Each tool call times out after 90 seconds. |

### 7.4 Web app and voice

| ID | Requirement |
| --- | --- |
| W1 | A FastAPI backend streams agent events (thinking, model, usage, timing, approval, tool start and end, chart, answer) over Server-Sent Events. |
| W2 | The dashboard shows the three layers (app, agent loop, MCP servers), lights up each tool while it runs, and shows metrics and a live log. |
| W3 | Chat answers render safe Markdown (headings, lists, code, links). |
| W4 | Voice input uses the Web Speech API in English (India) or Hindi and sends the question when you stop speaking. |
| W5 | Voice output uses Edge TTS (`/api/speak`), cleans Markdown before speaking, and falls back to the browser's voice if the service fails. |
| W6 | A demo mode (`?demo`) shows the flow without an API key. |
| W7 | The layout works on laptop and phone widths. |

## 8. Non-functional requirements

| Area | Target |
| --- | --- |
| **Speed** | First words in about a second on a simple question. Parallel tools take about as long as the slowest one. |
| **Cost** | ₹0: free Gemini tier, Open-Meteo, Wikipedia and Edge TTS. |
| **Reliability** | Model fallback, retries on busy APIs (429/5xx), and friendly offline errors. |
| **Testability** | The full test suite runs offline with stand-ins for Gemini and the voice service. |
| **Reproducibility** | Package versions are pinned in `requirements.txt`. |
| **Readability** | Plain-language comments that explain each step of the design. |

## 9. Architecture

![Architecture diagram](architecture.svg)

| Part | File | Job |
| --- | --- | --- |
| Dashboard and chat | `static/index.html` | Shows the layers, tool cards, charts, log and chat; voice input |
| Backend | `web_app.py` | `/api/chat` (SSE), `/api/approve`, `/api/tools`, `/api/clear`, `/api/speak` |
| Voice output | `speech.py` | Cleans Markdown and makes speech with Edge TTS |
| Agent loop | `chat.py` | Talks to Gemini, routes tool calls, approvals, fallback, streaming |
| MCP server | `server.py` | The 12 `my-tools` tools |
| MCP server | `mcp-server-fetch` | The official web-page reader |

## 10. Success measures

- All 88 automated tests pass on every push (GitHub Actions).
- Multi-city questions run their tool calls in parallel (checked with `speed_check.py`).
- No tool that changes something runs without approval (covered by tests).
- A sandbox escape or a disabled injection guard makes the tests fail (checked by deliberately breaking the code).

## 11. Risks and how they are handled

| Risk | Mitigation |
| --- | --- |
| Free Gemini quota runs out | Model fallback and resting a model after its quota runs out |
| A public API blocks or slows down | Retries, a proper User-Agent for Wikipedia, friendly errors |
| Prompt injection from a web page or file | Approval before opening links the user didn't type |
| Leaking the API key | `.env` in `.gitignore`, `.env.example` as the template |
| Private files sent to the LLM | A sandboxed folder, and a note that free-tier data may be used by Google |
| The voice service is unavailable | The browser's built-in voice takes over |

## 12. Milestones

| Step | Delivered |
| --- | --- |
| 1 | MCP server with first tools and a test client |
| 2 | Tool calling: Gemini picks the tool |
| 3 | Agent loop |
| 4–5 | More tools, terminal chat, files folder |
| 6a–6b | Official `fetch` server and support for several servers |
| 7, 7b | Approval for changes and the prompt-injection guard |
| 9 | Live web dashboard |
| — | Fixes: model fallback, speed, offline errors, quota resting, parallel tools, memory limit |
| — | Polish: Markdown chat, tests, pinned versions |
| 11 | Charts and function plots |
| 12 | Search your files (RAG with BM25) |
| 13 | Streaming answers |
| 14 | Voice input |
| 15 | Voice output with Edge TTS |

## 13. Future work

- Connect `server.py` to VS Code Copilot as an MCP server
- Cache city locations for faster weather
- Dates on notes and a `delete_note` tool (with approval)
- A model picker in the dashboard
