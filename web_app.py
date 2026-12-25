"""
STEP 9: Animated web app.

The same agent as chat.py, but in the browser. While the agent works,
this server STREAMS live events to the page:

    thinking    -> the brain is deciding what to do
    tool_start  -> a tool is called (the scooter rides to the tool character)
    tool_end    -> the tool returned a result (the scooter rides back)
    answer      -> the final answer

The page (static/index.html) turns those events into animations.

Run:   python web_app.py      then open  http://127.0.0.1:8000
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from google.genai import types
from mcp import Client
from pydantic import BaseModel

# Reuse the agent we already built in Step 4.
from chat import (
    FOLDER,
    MAX_STEPS,
    MODEL,
    SYSTEM_PROMPT,
    get_tools,
    make_gemini_client,
    run_agent,
    server,
)

PAGE = FOLDER / "static" / "index.html"

# Everything the app needs while it runs. This is a single-user app
# for your own computer, so one shared memory is fine.
state = {}


@asynccontextmanager
async def lifespan(app):
    """Runs once when the web server starts: connect to the MCP server
    and keep that connection open until the web server stops."""
    async with Client(server) as mcp_client:
        tools = await get_tools(mcp_client)
        api_key = os.getenv("GEMINI_API_KEY")
        state.update(
            mcp=mcp_client,
            llm=make_gemini_client(api_key) if api_key else None,
            config=types.GenerateContentConfig(
                tools=[tools], system_instruction=SYSTEM_PROMPT
            ),
            tool_list=[
                {"name": tool.name, "description": tool.description}
                for tool in tools.function_declarations
            ],
            messages=[],          # the chat memory, same as chat.py
            lock=asyncio.Lock(),  # one question at a time
        )
        print(f"\n  Agent ready with {len(state['tool_list'])} tools.")
        print("  Open http://127.0.0.1:8000 in your browser.\n")
        yield


app = FastAPI(lifespan=lifespan)


class Question(BaseModel):
    text: str


@app.get("/")
async def home():
    return FileResponse(PAGE)


@app.get("/api/tools")
async def list_tools():
    """The page asks for this once, to create one character per tool."""
    return {"model": MODEL, "max_steps": MAX_STEPS, "tools": state["tool_list"]}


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
                        state["llm"], state["mcp"], state["config"], messages, on_event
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
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")