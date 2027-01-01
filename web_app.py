"""
STEP 9: Animated web app.
STEP 6b: The web app uses the ToolBox too, so it gets the tools of EVERY
MCP server (our server.py + the ready-made fetch server), and tells the
page which server each tool belongs to.
STEP 15: /api/speak turns an answer into MP3 audio with Edge TTS, so the
page can read answers aloud (speech.py does the work).
STEP 7: Before a tool that changes something, the agent PAUSES and the
page shows Approve / Deny. Your click is sent to /api/approve, and the
agent continues (or skips the tool if you said no).

The same agent as chat.py, but in the browser. While the agent works,
this server STREAMS live events to the page (Server-Sent Events):

    thinking    -> Gemini is deciding the next step
    model       -> which Gemini model answered (amber = backup model)
    usage       -> how many tokens this step used
    timing      -> how long Gemini took for this step
    approval    -> a tool waits for your Approve / Deny click
    tool_start  -> a tool is called (its tile lights up, a beam drops to it)
    tool_end    -> the tool returned a result (with how long it took)
    answer      -> the final answer
    error       -> something failed (shown as one clear sentence)

The page (static/index.html) turns those events into the live stack,
tool cards, metrics and log.

Run:   python -m uvicorn web_app:app --host 127.0.0.1 --port 8080
       then open  http://127.0.0.1:8080
"""

import asyncio
import json
import os
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from google.genai import types
from pydantic import BaseModel

# Reuse the agent we already built in Step 4.
import speech
from chat import (
    FOLDER,
    LOG_FILE,
    MAX_STEPS,
    MODEL,
    MODELS,
    SYSTEM_PROMPT,
    connect_all,
    count,
    forget_old_questions,
    friendly_error,
    make_gemini_client,
    run_agent,
    timing_line,
)

PAGE = FOLDER / "static" / "index.html"

# How long the agent waits for your Approve / Deny click (seconds).
# No answer in time counts as "no", so nothing changes by accident.
APPROVAL_TIMEOUT = 120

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
                    "needs_approval": toolbox.needs_approval(tool.name),
                }
                for tool in toolbox.declarations
            ],
            servers=toolbox.summary(),
            pending={},           # STEP 7: approval id -> waiting future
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


class SpeakRequest(BaseModel):
    text: str


class Decision(BaseModel):
    id: str
    allow: bool


@app.get("/")
async def home():
    return FileResponse(PAGE)


@app.get("/api/tools")
async def list_tools():
    """The page asks for this once, to draw one tile per tool, grouped by server."""
    return {
        "model": MODEL,
        "models": MODELS,  # main model first, then the backups
        "max_steps": MAX_STEPS,
        "servers": state["servers"],
        "tools": state["tool_list"],
    }


@app.post("/api/clear")
async def clear_memory():
    async with state["lock"]:
        state["messages"].clear()
    return {"ok": True}


@app.post("/api/speak")
async def speak(request: SpeakRequest):
    """STEP 15: read an answer aloud. Returns MP3 audio made by Edge TTS.
    If the voice service fails, it answers 503 and the page uses the
    browser's own voice instead, so reading aloud still works."""
    try:
        audio, voice = await speech.synthesize(request.text)
    except ValueError as error:
        return JSONResponse({"error": str(error)}, status_code=400)
    except Exception as error:  # no internet, or the service changed
        print(f"  [voice] Edge TTS failed: {error}", flush=True)
        return JSONResponse({"error": "The Edge TTS voice service is not available."}, status_code=503)
    return Response(audio, media_type="audio/mpeg", headers={"X-Voice": voice})


@app.post("/api/approve")
async def approve_tool(decision: Decision):
    """STEP 7: the page sends your Approve / Deny click here."""
    waiting = state["pending"].get(decision.id)
    if waiting is None or waiting.done():
        return {"ok": False}  # already answered, timed out, or unknown
    waiting.set_result(decision.allow)
    return {"ok": True}


@app.post("/api/chat")
async def chat(question: Question):
    """Run the agent and stream each event to the page as it happens."""
    events = asyncio.Queue()

    asked_at = time.perf_counter()  # TIMING: when the question arrived

    async def on_event(kind, data):
        await events.put({"type": kind, **data})
        # TIMING: also print where the time goes in this terminal.
        if kind == "timing" or (kind == "tool_end" and "seconds" in data):
            print(timing_line(kind, data), flush=True)

    my_requests = []  # approvals asked during THIS question

    async def approve(name, args, server, reason="", call_id=None):
        """STEP 7: pause the agent until you click Approve or Deny."""
        request_id = uuid.uuid4().hex
        decision = asyncio.get_running_loop().create_future()
        state["pending"][request_id] = decision
        my_requests.append(request_id)
        await events.put(
            {"type": "approval", "id": request_id, "name": name, "args": args,
             "server": server, "reason": reason, "call": call_id}
        )
        try:
            return await asyncio.wait_for(decision, APPROVAL_TIMEOUT)
        except TimeoutError:
            return False  # no answer counts as no
        finally:
            state["pending"].pop(request_id, None)

    async def work():
        try:
            if state["llm"] is None:
                raise RuntimeError(
                    "No API key found. Add GEMINI_API_KEY=your_key to the .env file."
                )
            async with state["lock"]:
                messages = state["messages"]
                forget_old_questions(messages)  # SPEED: keep the memory short
                start = len(messages)
                messages.append(
                    types.Content(role="user", parts=[types.Part(text=question.text)])
                )
                try:
                    answer = await run_agent(
                        state["llm"], state["toolbox"], state["config"], messages,
                        on_event, approve,
                    )
                except BaseException:
                    # Same safety as chat.py: forget a half-finished question.
                    del messages[start:]
                    raise
            await events.put({"type": "answer", "text": answer})
            print(f"  [time] whole question: {time.perf_counter() - asked_at:.2f} s\n", flush=True)
        except Exception as error:
            # The same clear sentence as the terminal (no internet, timeout, ...).
            await events.put({"type": "error", "text": friendly_error(error)})
        finally:
            await events.put(None)  # tells the stream below to finish

    task = asyncio.create_task(work())

    async def stream():
        # "Server-Sent Events": each event is one line starting with "data:".
        try:
            while (event := await events.get()) is not None:
                yield f"data: {json.dumps(event)}\n\n"
            await task
        finally:
            # If the page was closed or reloaded while a tool waited for
            # approval, answer "no" so the agent does not wait for nothing.
            for request_id in my_requests:
                waiting = state["pending"].get(request_id)
                if waiting and not waiting.done():
                    waiting.set_result(False)

    return StreamingResponse(stream(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8080, log_level="warning")