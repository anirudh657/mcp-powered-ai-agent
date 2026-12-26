"""
STEP 4: Chat mode with memory.
STEP 6a: Connect to SEVERAL MCP servers at once.
STEP 6b: Tell the web page which server each tool comes from.

Step 4: the `messages` list is created ONCE and keeps growing, so the agent
remembers the whole conversation ("save THAT" works).

Step 6a: until now the agent used one MCP server: our own server.py.
Now it also connects to a READY-MADE server that someone else wrote:
the official "fetch" server, which reads any web page from a link.

    agent ──► my-tools  (server.py, written by us)   weather, notes, ...
          └─► fetch     (pip install mcp-server-fetch) reads web pages

The ToolBox below opens every server, collects all their tools into ONE
menu for Gemini, and remembers which server owns which tool. When Gemini
calls a tool, the ToolBox sends the call to the right server.
Gemini never knows (or cares) that there are two servers.

Commands:  exit  -> quit      clear  -> forget the conversation
"""

import asyncio
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent

FOLDER = Path(__file__).parent
MODEL = "gemini-3.1-flash-lite"
MAX_STEPS = 8

SYSTEM_PROMPT = """You are a helpful assistant that can use tools.
If a task needs several steps, use the tools one after another until it is fully done.
Use earlier messages in the conversation to understand words like "that" or "it".
When the user gives a web link (URL), read it with the fetch tool.
When everything is finished, give a short final answer.
Write plain text. Do not use LaTeX or $ signs for maths: write symbols directly, like π, x², √2, ×, ≤."""

load_dotenv(FOLDER / ".env")

# Our own MCP server (Steps 1 and 5).
server = StdioServerParameters(
    command=sys.executable,
    args=[str(FOLDER / "server.py")],
)

# STEP 6a: every MCP server the agent connects to.
# To add another ready-made server later, add one more line here.
SERVERS = {
    "my-tools": server,
    # The official fetch server. "-m mcp_server_fetch" runs the installed package.
    # --no-readability-js: use the pure-Python page cleaner, so it never starts
    # Node.js or downloads npm packages.
    "fetch": StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server_fetch", "--no-readability-js"],
    ),
}

# Servers we wrote ourselves. Every other server is a ready-made one.
OUR_SERVERS = {"my-tools"}

# Longest time one tool call may take before we give up on it (seconds).
TOOL_TIMEOUT = 90

# The servers' own log lines go to this file, so they don't fill the chat.
# If a server will not start, open this file to see why.
LOG_FILE = FOLDER / "mcp_servers.log"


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


# Schema words Gemini understands. Servers written by other people may use
# extra JSON Schema words; we drop the unknown ones so Gemini accepts the menu.
GEMINI_SCHEMA_KEYS = {
    "type", "format", "title", "description", "enum", "default", "nullable",
    "properties", "required", "items", "prefixItems", "minItems", "maxItems",
    "minimum", "maximum", "minLength", "maxLength", "pattern",
    "anyOf", "oneOf", "additionalProperties", "$defs", "$ref",
}
NAME_MAPS = {"properties", "$defs"}  # their keys are names we choose, not schema words


def clean_schema(schema):
    """Keep only the parts of a tool's input schema that Gemini understands."""
    if isinstance(schema, list):
        return [clean_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    clean = {}
    for key, value in schema.items():
        if key in NAME_MAPS and isinstance(value, dict):
            clean[key] = {name: clean_schema(sub) for name, sub in value.items()}
        elif key in GEMINI_SCHEMA_KEYS:
            clean[key] = clean_schema(value)
    return clean


def to_gemini(tool):
    """Turn one MCP tool into Gemini's format (same idea as Step 2)."""
    return types.FunctionDeclaration(
        name=tool.name,
        description=tool.description,
        parameters_json_schema=clean_schema(tool.input_schema),
    )


async def get_tools(mcp_client):
    """Ask ONE MCP server for its tools, in Gemini's format (Step 2)."""
    answer = await mcp_client.list_tools()
    return types.Tool(function_declarations=[to_gemini(t) for t in answer.tools])


class ToolBox:
    """STEP 6a: one menu of tools from MANY MCP servers.

    connect()   opens a server and adds its tools to the menu
    call_tool() sends a tool call to the server that owns that tool
    """

    def __init__(self):
        self.clients = {}       # server name -> open MCP connection
        self.owner = {}         # tool name   -> server name
        self.declarations = []  # every tool, in Gemini's format
        self.problems = []      # servers that could not start

    async def connect(self, stack, name, params, log):
        """Open one server. If it fails, the agent still runs with the others."""
        try:
            transport = stdio_client(params, errlog=log)
            client = await stack.enter_async_context(Client(transport))
            answer = await client.list_tools()
        except Exception as error:
            self.problems.append(f"{name}: {short_text(error)}")
            return
        self.clients[name] = client
        for tool in answer.tools:
            if tool.name in self.owner:
                # Two servers with the same tool name: keep the first one.
                self.problems.append(
                    f"{name}: skipped '{tool.name}' (already from {self.owner[tool.name]})"
                )
                continue
            self.owner[tool.name] = name
            self.declarations.append(to_gemini(tool))

    def tools_of(self, name):
        return [tool for tool, server in self.owner.items() if server == name]

    def summary(self):
        """The connected servers, for the web page (Step 6b)."""
        return [
            {
                "name": name,
                "kind": "yours" if name in OUR_SERVERS else "ready-made",
                "tools": self.tools_of(name),
            }
            for name in self.clients
        ]

    def gemini_tools(self):
        return types.Tool(function_declarations=self.declarations)

    async def call_tool(self, tool_name, args):
        """Find the server that owns this tool, and call the tool there."""
        server_name = self.owner.get(tool_name)
        if server_name is None:
            return error_result(f"There is no tool called '{tool_name}'.")
        try:
            return await self.clients[server_name].call_tool(
                tool_name, args, read_timeout_seconds=TOOL_TIMEOUT
            )
        except Exception as error:
            # A crashed or slow server becomes an error message for Gemini,
            # instead of stopping the whole chat.
            return error_result(f"The {server_name} server failed: {short_text(error)}")


def error_result(text):
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)


def short_text(error):
    """A one-line description of an error (looks inside error groups)."""
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return str(error) or type(error).__name__


def count(n, word):
    """count(1, "tool") -> "1 tool",  count(9, "tool") -> "9 tools"."""
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


async def connect_all(stack):
    """Open every server in SERVERS. The stack closes them all at the end."""
    toolbox = ToolBox()
    log = stack.enter_context(open(LOG_FILE, "a", encoding="utf-8"))
    for name, params in SERVERS.items():
        await toolbox.connect(stack, name, params, log)
    return toolbox


async def run_agent(llm, toolbox, config, messages, on_event=None):
    """The agent loop from Step 3. `messages` comes from outside, so everything
    added here is still there for the next question.

    toolbox: anything with call_tool(name, args): a ToolBox (many servers,
    Step 6a) or a single MCP Client (one server, Steps 4 and 9).

    on_event (Step 9): an optional function that is told what the agent is doing
    ("thinking", "tool_start", "tool_end"). The web page uses it for animations.
    Without it, tool calls are printed to the terminal as before."""

    # Which server owns each tool (a single MCP Client has no `owner`).
    owners = getattr(toolbox, "owner", {})

    async def report(kind, **data):
        if on_event:
            await on_event(kind, data)
        elif kind == "tool_start":
            print(f"  [tool] {data['name']} (from {data['server']}) {data['args']}")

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
            server_name = owners.get(call.name, "my-tools")
            await report("tool_start", name=call.name, args=args, server=server_name)
            result = await toolbox.call_tool(call.name, args)
            # A result can have several parts: join all the text parts.
            text = "\n".join(
                part.text for part in result.content if getattr(part, "text", None)
            )
            if result.is_error:
                text = f"ERROR: {text}"
            await report("tool_end", name=call.name, result=text, server=server_name)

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

    # AsyncExitStack keeps every server connection open while we chat,
    # and closes them all when the chat ends.
    async with AsyncExitStack() as stack:
        toolbox = await connect_all(stack)

        # Show what we connected to: this is the "many servers" idea.
        for name in toolbox.clients:
            tools = toolbox.tools_of(name)
            print(f"Connected to {name}: {count(len(tools), 'tool')} ({', '.join(tools)})")
        for problem in toolbox.problems:
            print(f"Warning: {problem}  (details in {LOG_FILE.name})")
        if "fetch" not in toolbox.clients:
            print("  Tip: install the fetch server with:  pip install mcp-server-fetch")
        if not toolbox.declarations:
            print("No tools available, so the agent cannot start.")
            return

        config = types.GenerateContentConfig(
            tools=[toolbox.gemini_tools()], system_instruction=SYSTEM_PROMPT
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
                answer = await run_agent(llm, toolbox, config, messages)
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