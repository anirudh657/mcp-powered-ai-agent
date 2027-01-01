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
    assert len(read_only) == 12
    assert [name for name, ro in read_only.items() if not ro] == ["save_note"]


# ---------- STEP 11: charts ----------

def test_plot_function_draws_a_sine_wave():
    result = server.plot_function("sin(x)", -6.28, 6.28)
    chart = result.chart
    assert chart.kind == "line" and len(chart.values) == server.PLOT_POINTS
    assert max(chart.values) == pytest.approx(1, abs=0.01)
    assert min(chart.values) == pytest.approx(-1, abs=0.01)
    assert "shown to the user" in result.summary


def test_plot_function_leaves_gaps_where_maths_is_impossible():
    chart = server.plot_function("log(x)", -2, 5).chart
    assert chart.values[0] is None           # log(-2) does not exist: a gap
    assert chart.values[-1] == pytest.approx(1.609, abs=0.001)


@pytest.mark.parametrize("formula, x_min, x_max, problem", [
    ("__import__('os')", -1, 1, "Only numbers"),   # still no way to run code
    ("y + 1", -1, 1, "Use x as the variable"),
    ("sin(x", -1, 1, "not a valid formula"),
    ("x", 5, 1, "x_min must be smaller"),
    ("sqrt(x)", -5, -1, "no real values"),
])
def test_plot_function_explains_problems(formula, x_min, x_max, problem):
    with pytest.raises(server.ToolError, match=problem):
        server.plot_function(formula, x_min, x_max)


def test_make_chart_makes_a_bar_chart():
    result = server.make_chart("Temperature", ["Delhi", "Mumbai"], [11.1, 25.6])
    assert result.chart.kind == "bar" and result.chart.labels == ["Delhi", "Mumbai"]
    assert "Highest: Mumbai" in result.summary


def test_make_chart_needs_one_label_per_value():
    with pytest.raises(server.ToolError, match="one label per value"):
        server.make_chart("t", ["a"], [1, 2])


def test_calculate_still_has_no_variables():
    # x only exists inside plot_function, never in the normal calculator
    assert server.calculate("x+1").startswith("Error: Only numbers")


def test_chart_comes_back_as_structured_data():
    async def call():
        async with Client(server.mcp) as client:
            return await client.call_tool("make_chart", {"title": "T", "labels": ["a"], "values": [1]})

    result = asyncio.run(call())
    assert result.structured_content["chart"]["values"] == [1.0]
    assert "shown to the user" in result.structured_content["summary"]


# ---------- STEP 12: search inside your files (RAG) ----------

def make_pdf(path, pages):
    """Write a small real PDF with one page per text (for testing only)."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None,
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = "BT /F1 11 Tf 50 780 Td 14 TL " + " ".join(f"({line}) '" for line in text.split("\n")) + " ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {len(objects)} 0 R "
                       "/Resources << /Font << /F1 3 0 R >> >> >>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF"
    path.write_text(out, encoding="latin-1")


@pytest.fixture
def library(files_folder):
    """A 'files' folder with a 3-page PDF and two text files."""
    make_pdf(files_folder / "report.pdf", [
        "Team overview.\nWe have 42 employees in Pune and Delhi.",
        "Finance.\nSales went up 12% in December.",
        "Plans.\nWe will open a new office in Bengaluru."])
    (files_folder / "meeting.txt").write_text("The product launch moved to March 2027.")
    (files_folder / "chai.md").write_text("Masala chai: boil water with ginger and cardamom.")
    return files_folder


@pytest.mark.parametrize("question, best_place", [
    ("how much did sales go up in December", "report.pdf, page 2"),
    ("where is the new office", "report.pdf, page 3"),
    ("how many employees", "report.pdf, page 1"),
    ("when is the product launch", "meeting.txt"),
    ("chai with ginger", "chai.md"),
])
def test_search_finds_the_right_file_and_page(library, question, best_place):
    result = server.search_files(question)
    assert result.split("[1] ")[1].startswith(best_place)


def test_search_explains_when_nothing_matches(library):
    assert "No passage" in server.search_files("quantum physics")


def test_search_never_looks_outside_the_files_folder(library):
    # secret.txt (made by the files_folder fixture) sits NEXT TO the folder
    result = server.search_files("GEMINI_API_KEY")
    assert "No passage" in result and "do-not-leak" not in result


def test_search_notices_when_a_file_changes(library):
    assert "March" in server.search_files("product launch")
    (library / "meeting.txt").write_text("Update: the product launch is now in June, later than planned.")
    assert "June" in server.search_files("product launch")


def test_search_in_an_empty_folder(files_folder):
    assert "empty" in server.search_files("anything")


def test_long_text_is_split_into_overlapping_passages():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    passages = server.split_into_passages(text)
    assert len(passages) > 3
    assert all(len(p) <= server.PASSAGE_SIZE for p in passages)
    assert "Sentence number 199" in passages[-1]   # nothing at the end is lost
