"""
STEP 1: Our MCP server (the "connector").

It offers 3 tools. Any AI app that understands MCP can use them.
There is no AI in this file. It only says: "here are the tools I have".
"""

import ast
import math
import operator
from pathlib import Path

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


if __name__ == "__main__":
    mcp.run()
