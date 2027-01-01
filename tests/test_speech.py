"""
Tests for speech.py and /api/speak (Step 15: reading answers aloud).
Microsoft's voice service is replaced by a fake, so no internet is needed.

Run all tests:   .\\.venv\\Scripts\\python.exe -m pytest
"""

import pytest
from fastapi.testclient import TestClient

import speech
import web_app


# ---------- turning an answer into speakable text ----------

@pytest.mark.parametrize("answer, spoken", [
    ("## Delhi weather\nIt is **11 °C**.", "Delhi weather. It is 11 °C."),
    ("- Wear a jacket\n- Carry a scarf", "Wear a jacket. Carry a scarf."),
    ("1. First\n2. Second", "First. Second."),
    ("See [Wikipedia](https://en.wikipedia.org/wiki/Delhi).", "See Wikipedia."),
    ("Read https://example.com. Then stop.", "Read a link. Then stop."),
    ("Run `pip install x` now.", "Run pip install x now."),
    ("This is *very* good.", "This is very good."),
])
def test_markdown_is_removed_before_reading(answer, spoken):
    assert speech.clean_for_speech(answer) == spoken


def test_code_blocks_are_not_read_out():
    spoken = speech.clean_for_speech("Here:\n```python\nprint('hi')\n```")
    assert "print" not in spoken and "code shown on screen" in spoken


def test_long_answers_are_cut_at_a_sentence():
    spoken = speech.clean_for_speech("This is one sentence. " * 200)
    assert len(spoken) <= speech.MAX_SPEECH_CHARACTERS + 40
    assert spoken.endswith("The rest is on screen.")


def test_voice_follows_the_language():
    assert speech.pick_voice("It is cold in Delhi.") == "en-IN-NeerjaNeural"
    assert speech.pick_voice("दिल्ली में ठंड है।") == "hi-IN-SwaraNeural"


# ---------- making the audio (with a fake voice service) ----------

class FakeVoiceService:
    """Stands in for edge_tts.Communicate."""
    calls = []

    def __init__(self, text, voice, **options):
        FakeVoiceService.calls.append((text, voice))

    async def stream(self):
        yield {"type": "SentenceBoundary", "text": "..."}   # ignored
        yield {"type": "audio", "data": b"ID3-fake-"}
        yield {"type": "audio", "data": b"mp3"}


class BrokenVoiceService(FakeVoiceService):
    async def stream(self):
        raise ConnectionError("no internet")
        yield  # makes this an async generator


@pytest.fixture
def client():
    return TestClient(web_app.app)   # no "with": the MCP servers are not started


def test_speak_returns_mp3_audio(client, monkeypatch):
    monkeypatch.setattr(speech.edge_tts, "Communicate", FakeVoiceService)
    FakeVoiceService.calls.clear()
    res = client.post("/api/speak", json={"text": "## Hello\nIt is **sunny**."})
    assert res.status_code == 200
    assert res.headers["content-type"] == "audio/mpeg"
    assert res.headers["x-voice"] == "en-IN-NeerjaNeural"
    assert res.content == b"ID3-fake-mp3"
    assert FakeVoiceService.calls == [("Hello. It is sunny.", "en-IN-NeerjaNeural")]   # clean text was sent


def test_speak_says_503_when_the_voice_service_fails(client, monkeypatch):
    monkeypatch.setattr(speech.edge_tts, "Communicate", BrokenVoiceService)
    res = client.post("/api/speak", json={"text": "Hello"})
    assert res.status_code == 503   # the page then uses the browser voice


def test_speak_refuses_empty_text(client):
    assert client.post("/api/speak", json={"text": "   "}).status_code == 400
