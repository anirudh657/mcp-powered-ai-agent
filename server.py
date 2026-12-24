"""
STEP 1: Our MCP server (the "connector").

It offers 3 tools. Any AI app that understands MCP can use them.
There is no AI in this file. It only says: "here are the tools I have".
"""

import ast
import math
import operator
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("my-tools")

NOTES_FILE = Path(__file__).parent / "notes.txt"


# @mcp.tool() turns a normal Python function into a tool.
# The AI never sees the code inside. It only sees three things:
#   1. the function name      -> get_weather
#   2. the text in """ """    -> tells the AI WHEN to use this tool
#   3. the inputs             -> city, which must be text (str)
@mcp.tool()
def get_weather(city: str) -> str:
    """Get the current weather of a city. Use this for any weather question."""
    try:
        # First find where the city is on the map.
        places = httpx.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            timeout=10,
        ).raise_for_status().json().get("results")
        if not places:
            return f"Could not find a city called '{city}'."
        place = places[0]

        # Then ask for the live weather at that location.
        now = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            },
            timeout=10,
        ).raise_for_status().json()["current"]
    except httpx.HTTPError as error:
        # Return the problem as text, so the AI can explain it to the user.
        return f"The weather service did not work: {error}"

    return (
        f"{place['name']}, {place.get('country', '')}: "
        f"{now['temperature_2m']} C, "
        f"humidity {now['relative_humidity_2m']}%, "
        f"wind {now['wind_speed_10m']} km/h"
    )


@mcp.tool()
def save_note(text: str) -> str:
    """Save a note for the user. Use this when they ask to remember or save something."""
    with NOTES_FILE.open("a", encoding="utf-8") as file:
        file.write(text + "\n")
    return f"Saved: {text}"


@mcp.tool()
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
            raise ValueError("That power is too big.")
        result = OPERATORS[type(node.op)](left, right)
        # Stop giant numbers (over ~300 digits) that would freeze the program.
        if isinstance(result, int) and result.bit_length() > 1000:
            raise ValueError("The result is too big.")
        return result
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCTIONS
    ):
        args = [safe_calculate(arg) for arg in node.args]
        return FUNCTIONS[node.func.id](*args)
    raise ValueError("Only numbers, + - * / ** % and maths functions are allowed.")


@mcp.tool()
def calculate(expression: str) -> str:
    """Calculate a maths expression exactly. Use this for ANY arithmetic instead of
    doing it yourself. Example: '(2500 * 18 / 100) + sqrt(144)'.
    Use ** for powers. Functions: sqrt, sin, cos, tan, log, log10, abs, round. Constants: pi, e."""
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
        result = safe_calculate(tree.body)
    except ZeroDivisionError:
        return "Error: cannot divide by zero."
    except (ValueError, TypeError, SyntaxError, OverflowError) as error:
        return f"Error: {error}"
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expression} = {result}"


# ---------------------------------------------------------------
# STEP 5b: Date and time
# ---------------------------------------------------------------
# An LLM has no clock. It only knows the past data it learned from,
# so without this tool it can only GUESS today's date.

@mcp.tool()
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


@mcp.tool()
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
WIKI_HEADERS = {"User-Agent": "MCP-Powered-AI-Agent/1.0 (student project)"}
MAX_SUMMARY = 1500  # characters; keeps the reply short for the AI


@mcp.tool()
def search_wikipedia(query: str) -> str:
    """Search Wikipedia and get a short summary of the best matching article.
    Use this for facts about people, places, history, science, companies and
    other topics, especially when you are not sure or the user wants a source.
    query: a short topic name, like 'Taj Mahal' or 'Model Context Protocol'."""
    try:
        data = httpx.get(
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
            timeout=10,
        ).raise_for_status().json()
    except httpx.HTTPError as error:
        return f"Wikipedia did not work: {error}"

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


if __name__ == "__main__":
    mcp.run()
