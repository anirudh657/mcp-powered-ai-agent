"""
STEP 3: The agent loop.

In Step 2 the AI could use tools only ONCE, then it had to answer.
Now it works in a loop:

    think -> use a tool -> look at the result -> think again -> ...

It stops when the task is done (the AI answers with text instead of
asking for a tool), or when it hits MAX_STEPS, our safety limit.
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

# Safety limit: never loop more than this many times.
# Without it, a confused AI could keep calling tools forever.
MAX_STEPS = 8

# Instructions for the AI. They apply to the whole conversation.
SYSTEM_PROMPT = """You are a helpful assistant that can use tools.
If a task needs several steps, use the tools one after another until it is fully done.
Use a tool result in the next step when needed.
When everything is finished, give a short final answer."""

load_dotenv(FOLDER / ".env")

server = StdioServerParameters(
    command=sys.executable,
    args=[str(FOLDER / "server.py")],
)


def make_gemini_client(api_key):
    """Same as Step 2: wait at most 60s, retry if Gemini is busy."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=60_000,
            retry_options=types.HttpRetryOptions(
                attempts=6, initial_delay=2, max_delay=30
            ),
        ),
    )


async def run_agent(llm, mcp_client, question):
    # 1. Get the tools from the MCP server (same as Step 2).
    answer = await mcp_client.list_tools()
    tools = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.input_schema,
            )
            for tool in answer.tools
        ]
    )
    config = types.GenerateContentConfig(
        tools=[tools], system_instruction=SYSTEM_PROMPT
    )

    messages = [types.Content(role="user", parts=[types.Part(text=question)])]

    # 2. THE AGENT LOOP
    for step in range(1, MAX_STEPS + 1):
        print(f"\n--- Step {step}: AI is thinking...")

        response = await llm.aio.models.generate_content(
            model=MODEL, contents=messages, config=config
        )

        # 3. No tool requested? Then the task is done. Exit the loop.
        if not response.function_calls:
            return response.text

        messages.append(response.candidates[0].content)

        # 4. Run every tool the AI asked for, through MCP.
        results = []
        for call in response.function_calls:
            print(f"[AI chose]    {call.name} with {call.args}")
            result = await mcp_client.call_tool(call.name, call.args or {})
            text = result.content[0].text if result.content else ""
            if result.is_error:
                # Tell the AI the tool failed, so it can try something else.
                text = f"ERROR: {text}"
            print(f"[Tool result] {text.strip()}")

            part = types.Part.from_function_response(
                name=call.name, response={"result": text}
            )
            part.function_response.id = call.id
            results.append(part)

        messages.append(types.Content(role="user", parts=results))
        # 5. Go back to the top: the AI sees the results and decides again.

    return f"Stopped after {MAX_STEPS} steps without finishing the task."


async def main():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("No API key found. Add GEMINI_API_KEY=your_key to the .env file.")
        return

    llm = make_gemini_client(api_key)
    question = input("You: ")

    async with Client(server) as mcp_client:
        final_answer = await run_agent(llm, mcp_client, question)

    print("\nAI:", final_answer)


try:
    asyncio.run(main())
except* errors.APIError as group:
    error = group.exceptions[0]
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    print(f"\nGemini returned an error ({error.code}): {error.message}")
    if error.code == 503:
        print("Gemini is still busy after several tries. Wait a few minutes and run again.")