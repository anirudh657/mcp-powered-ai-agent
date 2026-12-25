"""
STEP 4: Chat mode with memory.

Step 3 answered ONE question, then forgot everything.
Now you can keep chatting, and the agent remembers the whole conversation.

The trick: we create the `messages` list ONCE, before the chat starts,
and keep adding to it. Every question, tool call, tool result and answer
goes into it. The whole list is sent to the AI each time, so it can
understand things like "save THAT".

Commands:  exit  -> quit      clear  -> forget the conversation
"""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from mcp import Client, StdioServerParameters

FOLDER = Path(__file__).parent
MODEL = "gemini-3.1-flash-lite"
MAX_STEPS = 8

SYSTEM_PROMPT = """You are a helpful assistant that can use tools.
If a task needs several steps, use the tools one after another until it is fully done.
Use earlier messages in the conversation to understand words like "that" or "it".
When everything is finished, give a short final answer.
Write plain text. Do not use LaTeX or $ signs for maths: write symbols directly, like π, x², √2, ×, ≤."""

load_dotenv(FOLDER / ".env")

server = StdioServerParameters(
    command=sys.executable,
    args=[str(FOLDER / "server.py")],
)


def make_gemini_client(api_key):
    """Wait at most 60s for a reply, and retry if Gemini is busy."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=60_000,
            retry_options=types.HttpRetryOptions(
                attempts=6, initial_delay=2, max_delay=30
            ),
        ),
    )


async def get_tools(mcp_client):
    """Ask the MCP server for its tools, in Gemini's format (same as Step 2)."""
    answer = await mcp_client.list_tools()
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.input_schema,
            )
            for tool in answer.tools
        ]
    )


async def run_agent(llm, mcp_client, config, messages, on_event=None):
    """The agent loop from Step 3. `messages` comes from outside, so everything
    added here is still there for the next question.

    on_event (Step 9): an optional function that is told what the agent is doing
    ("thinking", "tool_start", "tool_end"). The web page uses it for animations.
    Without it, tool calls are printed to the terminal as before."""

    async def report(kind, **data):
        if on_event:
            await on_event(kind, data)
        elif kind == "tool_start":
            print(f"  [tool] {data['name']} {data['args']}")

    for step in range(1, MAX_STEPS + 1):
        await report("thinking", step=step)
        response = await llm.aio.models.generate_content(
            model=MODEL, contents=messages, config=config
        )
        # How many tokens Gemini used for this step (the web page shows the total).
        usage = response.usage_metadata
        if usage and usage.total_token_count:
            await report("usage", tokens=usage.total_token_count)

        if not response.function_calls:
            # Save the AI's answer too, so it remembers what it said.
            messages.append(response.candidates[0].content)
            return response.text

        messages.append(response.candidates[0].content)

        results = []
        for call in response.function_calls:
            args = dict(call.args or {})
            await report("tool_start", name=call.name, args=args)
            result = await mcp_client.call_tool(call.name, args)
            text = result.content[0].text if result.content else ""
            if result.is_error:
                text = f"ERROR: {text}"
            await report("tool_end", name=call.name, result=text)

            part = types.Part.from_function_response(
                name=call.name, response={"result": text}
            )
            part.function_response.id = call.id
            results.append(part)

        messages.append(types.Content(role="user", parts=results))

    return f"Stopped after {MAX_STEPS} steps without finishing the task."


def short_error(group):
    """Find the real Gemini error inside an error group."""
    error = group.exceptions[0]
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


async def main():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("No API key found. Add GEMINI_API_KEY=your_key to the .env file.")
        return

    llm = make_gemini_client(api_key)

    async with Client(server) as mcp_client:
        tools = await get_tools(mcp_client)
        config = types.GenerateContentConfig(
            tools=[tools], system_instruction=SYSTEM_PROMPT
        )

        # THE MEMORY: created once, before the chat loop, and never reset
        # (unless you type "clear").
        messages = []

        print("Chat started. Type 'exit' to quit, 'clear' to forget the chat.")

        # THE CHAT LOOP: one round per question.
        while True:
            try:
                question = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not question:
                continue
            if question.lower() in ("exit", "quit"):
                break
            if question.lower() == "clear":
                messages.clear()
                print("Memory cleared. Starting a fresh conversation.")
                continue

            # Remember where this question starts, in case something fails.
            start = len(messages)
            messages.append(
                types.Content(role="user", parts=[types.Part(text=question)])
            )

            try:
                answer = await run_agent(llm, mcp_client, config, messages)
                print(f"AI: {answer}")
            except* errors.APIError as group:
                error = short_error(group)
                print(f"Gemini returned an error ({error.code}): {error.message}")
                print("This question was not saved. You can ask it again.")
                # Remove this half-finished question from memory,
                # so one failure doesn't break the rest of the chat.
                del messages[start:]

    print("\nGoodbye!")


# Run the terminal chat only when this file is started directly.
# This lets web_app.py import the functions above without starting a chat.
if __name__ == "__main__":
    asyncio.run(main())