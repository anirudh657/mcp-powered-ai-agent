"""
STEP 9: Animated web app.
STEP 6b: The web app uses the ToolBox too, so it gets the tools of EVERY
MCP server (our server.py + the ready-made fetch server), and tells the
page which server each tool belongs to.

The same agent as chat.py, but in the browser. While the agent works,
this server STREAMS live events to the page:

    thinking    -> the brain is deciding what to do
    tool_start  -> a tool is called (the scooter rides to the tool character)
    tool_end    -> the tool returned a result (the scooter rides back)
    answer      -> the final answer

The page (static/index.html) turns those events into animations.

Run:   python -m uvicorn web_app:app --host 127.0.0.1 --port 8080
       then open  http://127.0.0.1:8080
"""

import asyncio
import json
import os
from contextlib import AsyncExitStack, asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from google.genai import types
from pydantic import BaseModel

# Reuse the agent we already built in Step 4.
from chat import (
    FOLDER,
    LOG_FILE,
    MAX_STEPS,
    MODEL,
    SYSTEM_PROMPT,
    connect_all,
    count,
    make_gemini_client,
    run_agent,
)

PAGE = FOLDER / "static" / "index.html"

# Everything the app needs while it runs. This is a single-user app
# for your own computer, so one shared memory is fine.
state = {}


@asynccontextmanager
async def lifespan(app):
    """Runs once when the web server starts: connect to every MCP server
    and keep those connections open until the web server stops."""
    async with AsyncExitStack() as stack:
        toolbox = await connect_all(stack)
        api_key = os.getenv("GEMINI_API_KEY")
        state.update(
            toolbox=toolbox,
            llm=make_gemini_client(api_key) if api_key else None,
            config=types.GenerateContentConfig(
                # Gemini does not accept an empty tool list, so send none
                # if no server could start.
                tools=[toolbox.gemini_tools()] if toolbox.declarations else None,
                system_instruction=SYSTEM_PROMPT,
            ),
            tool_list=[
                {
                    "name": tool.name,
                    "description": tool.description,
                    "server": toolbox.owner[tool.name],
                }
                for tool in toolbox.declarations
            ],
            servers=toolbox.summary(),
            messages=[],          # the chat memory, same as chat.py
            lock=asyncio.Lock(),  # one question at a time
        )
        print()
        for server in state["servers"]:
            print(f"  Connected to {server['name']}: {count(len(server['tools']), 'tool')}")
        for problem in toolbox.problems:
            print(f"  Warning: {problem}  (details in {LOG_FILE.name})")
        print(f"  Agent ready with {count(len(state['tool_list']), 'tool')}.")
        print("  Open http://127.0.0.1:8080 in your browser.\n")
        yield


app = FastAPI(lifespan=lifespan)


class Question(BaseModel):
    text: str


@app.get("/")
async def home():
    return FileResponse(PAGE)


@app.get("/api/tools")
async def list_tools():
    """The page asks for this once, to draw one tile per tool, grouped by server."""
    return {
        "model": MODEL,
        "max_steps": MAX_STEPS,
        "servers": state["servers"],
        "tools": state["tool_list"],
    }


@app.post("/api/clear")
async def clear_memory():
    async with state["lock"]:
        state["messages"].clear()
    return {"ok": True}


@app.post("/api/chat")
async def chat(question: Question):
    """Run the agent and stream each event to the page as it happens."""
    events = asyncio.Queue()

    async def on_event(kind, data):
        await events.put({"type": kind, **data})

    async def work():
        try:
            if state["llm"] is None:
                raise RuntimeError(
                    "No API key found. Add GEMINI_API_KEY=your_key to the .env file."
                )
            async with state["lock"]:
                messages = state["messages"]
                start = len(messages)
                messages.append(
                    types.Content(role="user", parts=[types.Part(text=question.text)])
                )
                try:
                    answer = await run_agent(
                        state["llm"], state["toolbox"], state["config"], messages, on_event
                    )
                except BaseException:
                    # Same safety as chat.py: forget a half-finished question.
                    del messages[start:]
                    raise
            await events.put({"type": "answer", "text": answer})
        except Exception as error:
            message = getattr(error, "message", None) or str(error)
            code = getattr(error, "code", None)
            if code:
                message = f"Gemini error {code}: {message}"
            await events.put({"type": "error", "text": message})
        finally:
            await events.put(None)  # tells the stream below to finish

    task = asyncio.create_task(work())

    async def stream():
        # "Server-Sent Events": each event is one line starting with "data:".
        while (event := await events.get()) is not None:
            yield f"data: {json.dumps(event)}\n\n"
        await task

    return StreamingResponse(stream(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8080, log_level="warning")