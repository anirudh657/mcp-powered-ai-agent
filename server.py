"""
Our MCP server (the "connector"), named "my-tools".

There is no AI in this file. It only says "here are the tools I have",
and runs a tool when asked. Any AI app that understands MCP can use it.

Its 9 tools, and the step that added each one:
    get_weather, save_note, read_notes          Step 1
    calculate                                   Step 5a
    get_current_time, days_between              Step 5b
    search_wikipedia                            Step 5c
    list_files, read_file                       Step 5d

Every tool carries an MCP label (Step 7): READ_ONLY tools run straight
away, CHANGES tools (save_note) wait for the user's OK in the agent.
"""

import ast
import math
import operator
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pypdf import PdfReader

mcp = MCPServer("my-tools")

NOTES_FILE = Path(__file__).parent / "notes.txt"


# STEP 7: every tool says whether it only READS or CHANGES something.
# These are standard MCP "annotations" that any MCP client can read.
# Our agent runs read-only tools straight away, and asks you first
# before any tool that changes something (or that has no label).
READ_ONLY = ToolAnnotations(read_only_hint=True)
CHANGES = ToolAnnotations(read_only_hint=False, destructive_hint=False)


# Internet services sometimes answer "busy, try again" (HTTP 429 or 5xx).
# These answers are worth one or two more tries; others (like 404) are not.
RETRY_STATUS = {429, 500, 502, 503, 504}


def get_json(service, url, params=None, headers=None, tries=3):
    """Ask an internet service for JSON. If it is busy or slow, wait a
    moment and try again (up to 3 tries). If it still fails, raise a
    ToolError: MCP then marks the result as an ERROR, so the agent and the
    web page both know the tool failed (instead of thinking it worked)."""
    for attempt in range(1, tries + 1):
        try:
            response = httpx.get(url, params=params, headers=headers, timeout=10)
            if response.status_code in RETRY_STATUS and attempt < tries:
                time.sleep(attempt)  # wait 1 s, then 2 s
                continue
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as error:
            code = error.response.status_code
            if code in RETRY_STATUS:
                problem = f"is busy right now (HTTP {code}). Try again in a minute."
            elif code == 403:
                problem = "refused the request (HTTP 403: blocked, often a missing or wrong User-Agent)."
            else:
                problem = f"refused the request (HTTP {code})."
            raise ToolError(f"The {service} {problem}") from None
        except httpx.HTTPError:
            if attempt < tries:
                time.sleep(attempt)
                continue
            raise ToolError(
                f"Could not reach the {service}. Check the internet connection."
            ) from None


# @mcp.tool() turns a normal Python function into a tool.
# The AI never sees the code inside. It only sees three things:
#   1. the function name      -> get_weather
#   2. the text in """ """    -> tells the AI WHEN to use this tool
#   3. the inputs             -> city, which must be text (str)
@mcp.tool(annotations=READ_ONLY)
def get_weather(city: str) -> str:
    """Get the current weather of a city. Use this for any weather question."""
    # First find where the city is on the map.
    places = get_json(
        "weather service",
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1},
    ).get("results")
    if not places:
        return f"Could not find a city called '{city}'."
    place = places[0]

    # Then ask for the live weather at that location.
    now = get_json(
        "weather service",
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        },
    )["current"]

    return (
        f"{place['name']}, {place.get('country', '')}: "
        f"{now['temperature_2m']} C, "
        f"humidity {now['relative_humidity_2m']}%, "
        f"wind {now['wind_speed_10m']} km/h"
    )


@mcp.tool(annotations=CHANGES)
def save_note(text: str) -> str:
    """Save a note for the user. Use this when they ask to remember or save something."""
    with NOTES_FILE.open("a", encoding="utf-8") as file:
        file.write(text + "\n")
    return f"Saved: {text}"


@mcp.tool(annotations=READ_ONLY)
def read_notes() -> str:
    """Read all the notes the user has saved."""
    if not NOTES_FILE.exists():
        return "There are no notes yet."
    return NOTES_FILE.read_text(encoding="utf-8")


# ---------------------------------------------------------------
# STEP 5a: Calculator
# ---------------------------------------------------------------
# LLMs guess at maths, so they often get big numbers wrong.
# This tool calculates exactly.
#
# We do NOT use Python's eval(). eval() runs ANY code, so a bad input
# could delete files. Instead we read the expression ourselves and
# allow only numbers, + - * / and a few safe maths functions.

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

FUNCTIONS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "abs": abs, "round": round,
}

CONSTANTS = {"pi": math.pi, "e": math.e}


class CalcError(Exception):
    """Our own calculator messages (they never depend on the Python version)."""


def safe_calculate(node):
    """Work out an expression piece by piece, allowing only safe parts."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in CONSTANTS:
        return CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](safe_calculate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left = safe_calculate(node.left)
        right = safe_calculate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise CalcError("That power is too big.")
        result = OPERATORS[type(node.op)](left, right)
        # Stop giant numbers (over ~300 digits) that would freeze the program.
        if isinstance(result, int) and result.bit_length() > 1000:
            raise CalcError("The result is too big.")
        return result
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCTIONS
    ):
        args = [safe_calculate(arg) for arg in node.args]
        return FUNCTIONS[node.func.id](*args)
    raise CalcError("Only numbers, + - * / ** % and maths functions are allowed.")


@mcp.tool(annotations=READ_ONLY)
def calculate(expression: str) -> str:
    """Calculate a maths expression exactly. Use this for ANY arithmetic instead of
    doing it yourself. Example: '(2500 * 18 / 100) + sqrt(144)'.
    Use ** for powers. Functions: sqrt, sin, cos, tan, log, log10, abs, round. Constants: pi, e."""
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
        result = safe_calculate(tree.body)
    except CalcError as error:
        return f"Error: {error}"
    except ZeroDivisionError:
        return "Error: cannot divide by zero."
    # Python's own maths errors are worded differently in each Python version
    # (log(0) says "math domain error" in 3.13 but "expected a positive input"
    # in 3.14), so we always answer with our own clear sentence instead.
    except ValueError:
        return "Error: that maths is not possible (for example log(0) or the square root of a negative number)."
    except OverflowError:
        return "Error: The result is too big."
    except (TypeError, SyntaxError):
        return "Error: that is not a valid maths expression. Example: (2500 * 18 / 100) + sqrt(144)"
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expression} = {result}"


# ---------------------------------------------------------------
# STEP 5b: Date and time
# ---------------------------------------------------------------
# An LLM has no clock. It only knows the past data it learned from,
# so without this tool it can only GUESS today's date.

@mcp.tool(annotations=READ_ONLY)
def get_current_time(timezone: str = "Asia/Kolkata") -> str:
    """Get today's date, the day of the week and the current time.
    Use this whenever the answer depends on today's date or the time now.
    timezone is a name like 'Asia/Kolkata', 'America/New_York' or 'Europe/London'.
    Use 'Asia/Kolkata' (India) unless the user asks about another place."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError):
        return f"Unknown timezone '{timezone}'. Use a name like 'Asia/Kolkata'."
    return now.strftime(f"%A, %d %B %Y, %I:%M %p ({timezone})")


@mcp.tool(annotations=READ_ONLY)
def days_between(start_date: str, end_date: str) -> str:
    """Count the days from start_date to end_date.
    Both dates must be in YYYY-MM-DD format, for example '2027-03-15'.
    Use the word 'today' for today's date (India time).
    Example: days until an exam -> start_date='today', end_date='2027-03-15'."""

    def read_date(text):
        if text.strip().lower() == "today":
            return datetime.now(ZoneInfo("Asia/Kolkata")).date()
        return date.fromisoformat(text.strip())

    try:
        start = read_date(start_date)
        end = read_date(end_date)
    except ValueError:
        return "Error: dates must look like 2027-03-15 (YYYY-MM-DD), or 'today'."

    days = (end - start).days
    if days >= 0:
        return f"From {start} to {end} is {days} days."
    return f"{end} was {-days} days before {start}."


# ---------------------------------------------------------------
# STEP 5c: Wikipedia search
# ---------------------------------------------------------------
# Gives the AI real, up-to-date facts with a source link,
# instead of answering only from memory. No API key needed.

WIKI_API = "https://en.wikipedia.org/w/api.php"
# Wikipedia asks every program to say who it is.
# Wikipedia's rules: every program must say who it is AND how to contact
# its owner (a website or email). Without contact details, Wikipedia
# answers 403 "Forbidden". Format: name/version (contact) library/version
WIKI_HEADERS = {
    "User-Agent": (
        "MCP-Powered-AI-Agent/1.0 "
        "(https://github.com/anirudh657/mcp-powered-ai-agent; student project) "
        f"httpx/{httpx.__version__}"
    )
}
MAX_SUMMARY = 1500  # characters; keeps the reply short for the AI


@mcp.tool(annotations=READ_ONLY)
def search_wikipedia(query: str) -> str:
    """Search Wikipedia and get a short summary of the best matching article.
    Use this for facts about people, places, history, science, companies and
    other topics, especially when you are not sure or the user wants a source.
    query: a short topic name, like 'Taj Mahal' or 'Model Context Protocol'."""
    data = get_json(
        "Wikipedia service",
        WIKI_API,
        params={
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "search",   # 1. search for the topic
            "gsrsearch": query,
            "gsrlimit": 3,           #    top 3 matches
            "prop": "extracts",      # 2. and get each article's text
            "exintro": 1,            #    only the opening section
            "explaintext": 1,        #    as plain text, not HTML
            "exlimit": 3,
            "redirects": 1,
        },
        headers=WIKI_HEADERS,
    )

    pages = data.get("query", {}).get("pages", [])
    if isinstance(pages, dict):  # older reply format
        pages = list(pages.values())
    if not pages:
        return f"No Wikipedia article found for '{query}'."

    # Wikipedia gives each match a rank ("index"). Put the best first.
    pages.sort(key=lambda page: page.get("index", 99))
    best = pages[0]
    title = best.get("title", query)
    summary = (best.get("extract") or "No summary available.").strip()
    if len(summary) > MAX_SUMMARY:
        summary = summary[:MAX_SUMMARY].rsplit(" ", 1)[0] + "..."

    link = "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
    reply = f"{title}\n{summary}\nSource: {link}"

    others = [page.get("title") for page in pages[1:] if page.get("title")]
    if others:
        reply += "\nOther matching articles: " + ", ".join(others)
    return reply


# ---------------------------------------------------------------
# STEP 5d: File reader
# ---------------------------------------------------------------
# The AI can read files, but ONLY inside the "files" folder of this project.
# It can never reach the rest of your computer: a safety boundary
# called a "sandbox".

FILES_FOLDER = Path(__file__).parent / "files"
FILES_FOLDER.mkdir(exist_ok=True)
TEXT_TYPES = {".txt", ".md", ".csv", ".json", ".py", ".html", ".log"}
PART_SIZE = 6000  # characters sent to the AI at a time


def find_file(filename):
    """Turn a file name into a path, and refuse anything outside FILES_FOLDER.
    This blocks tricks like '../.env' that try to escape the folder."""
    path = (FILES_FOLDER / filename).resolve()
    if not path.is_relative_to(FILES_FOLDER.resolve()):
        raise PermissionError("You can only read files inside the 'files' folder.")
    if not path.is_file():
        raise FileNotFoundError(f"No file called '{filename}'. Use list_files to see what exists.")
    return path


@mcp.tool(annotations=READ_ONLY)
def list_files() -> str:
    """List the files the user has put in their 'files' folder.
    Use this first when the user mentions a file, to find its exact name."""
    files = sorted(p for p in FILES_FOLDER.rglob("*") if p.is_file())
    if not files:
        return "The 'files' folder is empty. Ask the user to put a file in it."
    lines = [
        f"- {p.relative_to(FILES_FOLDER).as_posix()} ({p.stat().st_size // 1024 + 1} KB)"
        for p in files
    ]
    return "Files:\n" + "\n".join(lines)


@mcp.tool(annotations=READ_ONLY)
def read_file(filename: str, part: int = 1) -> str:
    """Read a text or PDF file from the user's 'files' folder.
    Works with .pdf, .txt, .md, .csv, .json, .py, .html and .log files.
    Long files are split into parts. Start with part 1; if the reply says
    there are more parts and you need them, read part 2, 3 and so on."""
    try:
        path = find_file(filename)
    except (PermissionError, FileNotFoundError) as error:
        return f"Error: {error}"

    kind = path.suffix.lower()
    try:
        if kind == ".pdf":
            pages = PdfReader(path).pages
            text = "\n\n".join(
                f"[Page {number}]\n{page.extract_text() or ''}"
                for number, page in enumerate(pages, start=1)
            )
        elif kind in TEXT_TYPES:
            text = path.read_text(encoding="utf-8", errors="replace")
        else:
            return f"Error: I can't read '{kind}' files. Supported: .pdf and {', '.join(sorted(TEXT_TYPES))}"
    except Exception as error:  # a broken or locked file
        return f"Error: could not read the file ({error})."

    if not text.replace("[Page", "").strip(" \n0123456789]"):
        return "The file has no readable text. It may be a scanned image."

    total_parts = max(1, -(-len(text) // PART_SIZE))  # rounds up
    if not 1 <= part <= total_parts:
        return f"Error: this file has {total_parts} part(s). Ask for part 1 to {total_parts}."

    chunk = text[(part - 1) * PART_SIZE : part * PART_SIZE]
    header = f"{path.name} (part {part} of {total_parts})\n"
    if part < total_parts:
        chunk += f"\n...[{total_parts - part} more part(s). Read part {part + 1} to continue.]"
    return header + chunk


if __name__ == "__main__":
    mcp.run()