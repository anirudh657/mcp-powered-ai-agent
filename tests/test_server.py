"""
Tests for server.py (our MCP server): the tools and their safety rules.
No internet and no Gemini key needed.

Run all tests:   .\\.venv\\Scripts\\python.exe -m pytest
"""

import asyncio

import httpx
import pytest
from mcp import Client

import server


# ---------- calculator: correct maths, and no way to run code ----------

@pytest.mark.parametrize("expression, answer", [
    ("2+3*4", "14"),                 # * before +
    ("(2+3)*4", "20"),
    ("2**10", "1024"),
    ("round(2.567, 1)", "2.6"),
    ("sqrt(16)+pi", "7.141592653589793"),
])
def test_calculate_gives_correct_answers(expression, answer):
    assert server.calculate(expression) == f"{expression} = {answer}"


@pytest.mark.parametrize("attack", [
    "__import__('os').system('dir')",   # trying to run a command
    "open('.env').read()",              # trying to read the API key
    "abc",
    "().__class__",
])
def test_calculate_refuses_code(attack):
    assert server.calculate(attack).startswith("Error: Only numbers")


@pytest.mark.parametrize("expression, problem", [
    ("10/0", "divide by zero"),
    ("9**99999", "too big"),            # would freeze the PC without the limit
    ("log(0)", "not possible"),         # same message on every Python version
    ("sqrt(-4)", "not possible"),
    ("2+", "not a valid maths expression"),
    ("round(1, 2, 3)", "not a valid maths expression"),
])
def test_calculate_explains_problems(expression, problem):
    result = server.calculate(expression)
    assert result.startswith("Error") and problem in result


# ---------- dates ----------

def test_days_between_counts_days():
    assert server.days_between("2027-01-01", "2027-03-15") == "From 2027-01-01 to 2027-03-15 is 73 days."


def test_days_between_works_backwards():
    assert server.days_between("2027-03-15", "2027-01-01") == "2027-01-01 was 73 days before 2027-03-15."


def test_days_between_rejects_wrong_format():
    assert server.days_between("15/03/2027", "today").startswith("Error: dates must look like")


# ---------- file reader: it must never leave the 'files' folder ----------

@pytest.fixture
def files_folder(tmp_path, monkeypatch):
    """A fresh, empty 'files' folder just for one test."""
    folder = tmp_path / "files"
    folder.mkdir()
    # A readable .txt file OUTSIDE the folder: only the sandbox stops it.
    (tmp_path / "secret.txt").write_text("GEMINI_API_KEY=do-not-leak")
    monkeypatch.setattr(server, "FILES_FOLDER", folder)
    return folder


def test_read_file_reads_a_file(files_folder):
    (files_folder / "hello.txt").write_text("Hello MCP")
    assert "Hello MCP" in server.read_file("hello.txt")


def test_list_files_lists_the_folder(files_folder):
    (files_folder / "hello.txt").write_text("Hello")
    assert "hello.txt" in server.list_files()


@pytest.mark.parametrize("escape", ["../secret.txt", "..\\secret.txt", "sub/../../secret.txt"])
def test_read_file_cannot_escape_the_folder(files_folder, escape):
    result = server.read_file(escape)
    assert "do-not-leak" not in result
    assert result.startswith("Error")


def test_read_file_missing_file(files_folder):
    assert "No file called" in server.read_file("nothing.txt")


# ---------- notes ----------

def test_notes_are_saved_and_read_back(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "NOTES_FILE", tmp_path / "notes.txt")
    server.save_note("buy milk")
    server.save_note("exam on 15 March")
    notes = server.read_notes()
    assert "buy milk" in notes and "exam on 15 March" in notes


# ---------- internet helper: retries when busy, clear errors when not ----------

def fake_internet(answers, monkeypatch):
    """Replace httpx.get with a fake that returns the given status codes in order."""
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(url)
        code = answers.pop(0)
        return httpx.Response(code, json={"ok": True}, request=httpx.Request("GET", url))

    monkeypatch.setattr(server.httpx, "get", fake_get)
    monkeypatch.setattr(server.time, "sleep", lambda seconds: None)  # no real waiting in tests
    return calls


def test_get_json_retries_when_busy(monkeypatch):
    calls = fake_internet([503, 429, 200], monkeypatch)
    assert server.get_json("test service", "https://example.com") == {"ok": True}
    assert len(calls) == 3


def test_get_json_gives_up_with_a_clear_error(monkeypatch):
    fake_internet([503, 503, 503], monkeypatch)
    with pytest.raises(server.ToolError, match="busy"):
        server.get_json("test service", "https://example.com")


def test_get_json_does_not_retry_a_refusal(monkeypatch):
    calls = fake_internet([404], monkeypatch)
    with pytest.raises(server.ToolError, match="refused"):
        server.get_json("test service", "https://example.com")
    assert len(calls) == 1


# ---------- MCP labels: only save_note may change something ----------

def test_only_save_note_is_marked_as_changing_something():
    async def labels():
        async with Client(server.mcp) as client:   # talks to the server in-process
            tools = (await client.list_tools()).tools
            return {tool.name: tool.annotations.read_only_hint for tool in tools}

    read_only = asyncio.run(labels())
    assert len(read_only) == 9
    assert [name for name, ro in read_only.items() if not ro] == ["save_note"]