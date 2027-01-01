"""
Our MCP server (the "connector"), named "my-tools".

There is no AI in this file. It only says "here are the tools I have",
and runs a tool when asked. Any AI app that understands MCP can use it.

Its 12 tools, and the step that added each one:
    get_weather, save_note, read_notes          Step 1
    calculate                                   Step 5a
    get_current_time, days_between              Step 5b
    search_wikipedia                            Step 5c
    list_files, read_file                       Step 5d
    plot_function, make_chart                   Step 11
    search_files                                Step 12

Every tool carries an MCP label (Step 7): READ_ONLY tools run straight
away, CHANGES tools (save_note) wait for the user's OK in the agent.
"""

import ast
import math
import operator
import re
import time
from collections import Counter
from datetime import date, datetime
from typing import Literal
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel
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


def safe_calculate(node, variables=None):
    """Work out an expression piece by piece, allowing only safe parts.
    variables (Step 11): extra names, like {"x": 2.5} when plotting a graph."""
    variables = variables or {}
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in variables:
        return variables[node.id]
    if isinstance(node, ast.Name) and node.id in CONSTANTS:
        return CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](safe_calculate(node.operand, variables))
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left = safe_calculate(node.left, variables)
        right = safe_calculate(node.right, variables)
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
        args = [safe_calculate(arg, variables) for arg in node.args]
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


# ---------------------------------------------------------------
# STEP 11: Charts
# ---------------------------------------------------------------
# A tool can return STRUCTURED data (a Pydantic model), not only text.
# MCP then sends it as real fields with a schema ("structured output").
# The agent shows the chart on the web page, and gives Gemini only the
# short summary, so a chart with 100 points does not cost 100s of tokens.

class Chart(BaseModel):
    kind: Literal["line", "bar"]
    title: str
    x_label: str = ""
    y_label: str = ""
    labels: list[str]            # one label per point (x value or category)
    values: list[float | None]   # None = a gap (e.g. log(x) where x <= 0)


class ChartResult(BaseModel):
    summary: str                 # what Gemini reads
    chart: Chart                 # what the web page draws


PLOT_POINTS = 101
MAX_BARS = 50


def short_number(value):
    """2.0 -> '2', 3.14159 -> '3.14' (for labels and summaries)."""
    return f"{value:.3g}" if abs(value) < 1e4 else f"{value:.4g}"


@mcp.tool(annotations=READ_ONLY)
def plot_function(expression: str, x_min: float = -10, x_max: float = 10) -> ChartResult:
    """Draw a line graph of a maths formula in x, for example 'sin(x)', 'x**2 - 3*x'
    or 'sqrt(x)'. Uses the same functions as calculate. Shows the graph to the user."""
    formula = expression.split("=")[-1].strip()  # "y = x**2" -> "x**2"
    if not x_min < x_max:
        raise ToolError("x_min must be smaller than x_max.")
    if abs(x_min) > 1e6 or abs(x_max) > 1e6:
        raise ToolError("Keep x between -1,000,000 and 1,000,000.")
    try:
        tree = ast.parse(formula.replace("^", "**"), mode="eval")
    except SyntaxError:
        raise ToolError("That is not a valid formula. Example: sin(x) or x**2 - 3*x") from None

    labels, values = [], []
    for i in range(PLOT_POINTS):
        x = x_min + (x_max - x_min) * i / (PLOT_POINTS - 1)
        try:
            y = safe_calculate(tree.body, {"x": x})
        except CalcError as error:
            raise ToolError(f"{error} Use x as the variable.") from None
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            y = None  # impossible here (like log of a negative): leave a gap
        if isinstance(y, complex) or (y is not None and (math.isnan(y) or abs(y) > 1e12)):
            y = None
        labels.append(short_number(x))
        values.append(None if y is None else round(float(y), 6))

    points = [(x, y) for x, y in zip(labels, values) if y is not None]
    if not points:
        raise ToolError(f"{formula} has no real values between {x_min} and {x_max}.")
    low = min(points, key=lambda p: p[1])
    high = max(points, key=lambda p: p[1])
    gaps = PLOT_POINTS - len(points)
    summary = (
        f"The graph of y = {formula} for x from {short_number(x_min)} to {short_number(x_max)} "
        f"is now shown to the user. Lowest y = {short_number(low[1])} at x = {low[0]}, "
        f"highest y = {short_number(high[1])} at x = {high[0]}."
        + (f" {gaps} of {PLOT_POINTS} points have no value (gaps)." if gaps else "")
    )
    return ChartResult(summary=summary, chart=Chart(
        kind="line", title=f"y = {formula}", x_label="x", y_label="y", labels=labels, values=values,
    ))


@mcp.tool(annotations=READ_ONLY)
def make_chart(
    title: str,
    labels: list[str],
    values: list[float],
    kind: Literal["bar", "line"] = "bar",
    y_label: str = "",
) -> ChartResult:
    """Show the user a bar or line chart of some numbers, for example the temperature
    in several cities (get the numbers with other tools first). One label per value."""
    if len(labels) != len(values):
        raise ToolError(f"Give one label per value (got {len(labels)} labels and {len(values)} values).")
    if not 1 <= len(values) <= MAX_BARS:
        raise ToolError(f"A chart needs between 1 and {MAX_BARS} values.")
    pairs = list(zip(labels, values))
    high = max(pairs, key=lambda p: p[1])
    low = min(pairs, key=lambda p: p[1])
    summary = (
        f"A {kind} chart '{title}' with {len(values)} values is now shown to the user. "
        f"Highest: {high[0]} ({short_number(high[1])}), lowest: {low[0]} ({short_number(low[1])})."
    )
    return ChartResult(summary=summary, chart=Chart(
        kind=kind, title=title, y_label=y_label, labels=[str(label) for label in labels],
        values=[float(v) for v in values],
    ))


# ---------------------------------------------------------------
# STEP 12: Search inside your files (simple RAG)
# ---------------------------------------------------------------
# RAG = Retrieval-Augmented Generation. Instead of giving Gemini whole files
# (slow, many tokens), we first RETRIEVE the few passages that match the
# question, and Gemini answers from those (it is AUGMENTED with them).
#
# How the search works, step by step:
#   1. Split every file into passages of about 700 characters. Passages
#      overlap a little, so a sentence cut in two still appears whole once.
#   2. Score every passage with BM25, the classic search-engine formula:
#      a word counts more if it appears often in the passage, and if it
#      is RARE in the other passages ("sales" beats "the").
#   3. Return the best 3 passages, with their file name and page number.
# No internet and no extra packages. Files already read are remembered,
# and read again only when they change.

PASSAGE_SIZE = 700
PASSAGE_OVERLAP = 120
TOP_PASSAGES = 3
STOP_WORDS = set(
    "a an and are as at be by for from has have he her his i in is it its me my of on or "
    "our she that the their them they this to was we were what when where which who why "
    "will with you your about can do does did how tell show find".split()
)
_passages_cache = {}  # file path -> (time it changed, size, its passages)


def search_words(text):
    """'Sales went UP in December!' -> ['sale', 'went', 'up', 'december']"""
    found = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP_WORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]  # "sales" and "sale" count as the same word
        found.append(word)
    return found


def split_into_passages(text):
    """Cut a long text into overlapping passages, ending at a sentence if possible."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    passages, start = [], 0
    while start < len(text):
        end = min(len(text), start + PASSAGE_SIZE)
        if end < len(text):
            cut = max(text.rfind(". ", start + PASSAGE_SIZE // 2, end),
                      text.rfind("\n", start + PASSAGE_SIZE // 2, end))
            if cut > start:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            passages.append(piece)
        if end >= len(text):
            break
        start = max(end - PASSAGE_OVERLAP, start + 1)
        space = text.find(" ", start)
        start = space + 1 if 0 <= space < end else start  # don't start mid-word
    return passages


def passages_of(path):
    """All passages of one file: [{file, page, text, words}]. Remembered until the file changes."""
    info = path.stat()
    stamp = (info.st_mtime, info.st_size)
    cached = _passages_cache.get(path)
    if cached and cached[0] == stamp:
        return cached[1]
    if path.suffix.lower() == ".pdf":
        pages = [(n, page.extract_text() or "") for n, page in enumerate(PdfReader(path).pages, 1)]
    else:
        pages = [(None, path.read_text(encoding="utf-8", errors="replace"))]
    name = path.relative_to(FILES_FOLDER).as_posix()
    passages = [
        {"file": name, "page": page, "text": piece, "words": Counter(search_words(piece))}
        for page, text in pages
        for piece in split_into_passages(text)
    ]
    _passages_cache[path] = (stamp, passages)
    return passages


@mcp.tool(annotations=READ_ONLY)
def search_files(query: str) -> str:
    """Search inside ALL the user's files (PDF and text) and return the passages that
    best match the question, with the file name and page. Use this first for any
    question about what the user's files say. Use read_file to read one whole file."""
    terms = search_words(query)
    if not terms:
        return "Error: give some words to search for, for example 'sales in December'."
    files = sorted(
        p for p in FILES_FOLDER.rglob("*")
        if p.is_file() and (p.suffix.lower() in TEXT_TYPES or p.suffix.lower() == ".pdf")
    )
    if not files:
        return "The 'files' folder is empty. Ask the user to put a file in it."

    passages, unreadable = [], []
    for path in files:
        try:
            passages += passages_of(path)
        except Exception:  # a broken or locked file: skip it, search the rest
            unreadable.append(path.name)
    if not passages:
        return "None of the files has readable text (scanned PDFs have no text)."

    # BM25 scoring
    count = len(passages)
    average_length = sum(sum(p["words"].values()) for p in passages) / count
    k1, b = 1.5, 0.75
    scored = []
    for passage in passages:
        length = sum(passage["words"].values())
        score = 0.0
        for term in set(terms):
            in_passage = passage["words"][term]
            if not in_passage:
                continue
            in_how_many = sum(1 for p in passages if p["words"][term])
            rarity = math.log((count - in_how_many + 0.5) / (in_how_many + 0.5) + 1)
            score += rarity * in_passage * (k1 + 1) / (
                in_passage + k1 * (1 - b + b * length / average_length)
            )
        if score > 0:
            scored.append((score, passage))
    scored.sort(key=lambda item: item[0], reverse=True)

    note = f" (could not read: {', '.join(unreadable)})" if unreadable else ""
    if not scored:
        return (f"No passage in your {len(files)} file(s) mentions '{query}'{note}. "
                "Try other words, or use read_file to read a whole file.")
    lines = [f"Best passages for '{query}' from your {len(files)} file(s){note}. "
             "Answer from them and name the file (and page) you used:"]
    for rank, (score, passage) in enumerate(scored[:TOP_PASSAGES], start=1):
        where = passage["file"] + (f", page {passage['page']}" if passage["page"] else "")
        lines.append(f"\n[{rank}] {where}\n{passage['text']}")
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run()