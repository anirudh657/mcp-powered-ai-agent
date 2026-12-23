"""
STEP 2: Tool calling. Now the AI chooses the tool, not us.

The LLM cannot run our tools itself. It can only ASK for one:
"please run get_weather with city=Delhi".
Our program runs the tool and gives the result back to the LLM.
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

# Read the secret key from the .env file, so it is never written in the code.
load_dotenv(FOLDER / ".env")

server = StdioServerParameters(
    command=sys.executable,
    args=[str(FOLDER / "server.py")],
)


async def main():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("No API key found. Add GEMINI_API_KEY=your_key to the .env file.")
        return

    llm = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            # Wait at most 60 seconds for each reply, instead of forever.
            timeout=60_000,
            # If Gemini is busy (error 503), wait and try again: up to 6 tries,
            # waiting a little longer each time (2s, 4s, 8s...).
            retry_options=types.HttpRetryOptions(
                attempts=6, initial_delay=2, max_delay=30
            ),
        ),
    )
    question = input("You: ")

    async with Client(server) as mcp_client:
        # 1. Get the tool list from our MCP server (same as Step 1),
        #    and rewrite it in the format Gemini understands.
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
        config = types.GenerateContentConfig(tools=[tools])

        # The LLM remembers nothing between calls.
        # This list is its memory, and we send the whole list every time.
        messages = [types.Content(role="user", parts=[types.Part(text=question)])]

        # 2. FIRST CALL: send the question and the tool list.
        response = await llm.aio.models.generate_content(
            model=MODEL, contents=messages, config=config
        )

        # 3. Did the LLM ask for a tool? If not, it has already answered.
        if not response.function_calls:
            print("\n[No tool needed]")
            print("AI:", response.text)
            return

        # Remember what the LLM asked for.
        messages.append(response.candidates[0].content)

        # 4. Run each tool it asked for, through MCP.
        results = []
        for call in response.function_calls:
            print(f"\n[AI chose]    {call.name} with {call.args}")
            result = await mcp_client.call_tool(call.name, call.args)
            text = result.content[0].text
            print(f"[Tool result] {text}")

            part = types.Part.from_function_response(
                name=call.name, response={"result": text}
            )
            part.function_response.id = call.id  # which request this answers
            results.append(part)

        # Remember the results too.
        messages.append(types.Content(role="user", parts=results))

        # 5. SECOND CALL: the LLM reads the results and writes the answer.
        response = await llm.aio.models.generate_content(
            model=MODEL, contents=messages, config=config
        )

        if response.function_calls:
            # It wants one more tool, but this program stops after one round.
            # The agent loop in Step 3 solves this.
            print(f"\n[AI wants another tool] {response.function_calls[0].name}")
            print("We stop here for now. Step 3 will let it continue.")
        else:
            print("\nAI:", response.text)


try:
    asyncio.run(main())
except* errors.APIError as group:
    # except* is needed because async code can wrap errors in a group.
    error = group.exceptions[0]
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    print(f"\nGemini returned an error ({error.code}): {error.message}")
    if error.code == 503:
        print("Gemini is still busy after several tries. Wait a few minutes and run again.")