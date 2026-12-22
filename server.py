"""
STEP 1: Our MCP server (the "connector").

It offers 3 tools. Any AI app that understands MCP can use them.
There is no AI in this file. It only says: "here are the tools I have".
"""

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


if __name__ == "__main__":
    mcp.run()