"""
STEP 15: Voice output. The agent reads its answer aloud.

Uses edge-tts (pip install edge-tts): a Python library that sends text to
Microsoft Edge's online text-to-speech service and gets back MP3 audio.
Free, no API key, natural "Neural" voices. It needs the internet, and it is
not an official Microsoft API, so the web page falls back to the browser's
own voice if this ever fails.

    answer text -> clean_for_speech() -> pick_voice() -> synthesize() -> MP3
"""

import re

import edge_tts

# Natural Indian voices. The voice is chosen by the answer's script:
# Devanagari letters (Hindi) -> Hindi voice, otherwise Indian English.
VOICES = {
    "en": "en-IN-NeerjaNeural",
    "hi": "hi-IN-SwaraNeural",
}
MAX_SPEECH_CHARACTERS = 1500   # longer answers are cut, so speech starts quickly
DEVANAGARI = re.compile(r"[\u0900-\u097F]")


def clean_for_speech(text):
    """Turn a Markdown answer into plain text that sounds right when read aloud."""
    text = re.sub(r"```.*?```", " (code shown on screen) ", text, flags=re.S)  # code blocks
    text = re.sub(r"`([^`]*)`", r"\1", text)                                    # `code`
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)                        # [text](link) -> text
    text = re.sub(r"https?://\S*[^\s.,;:!?)]", "a link", text)                  # bare links (keep the full stop)
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.M)                       # # headings
    text = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", text, flags=re.M)            # list markers
    text = re.sub(r"\*\*|__|\*", "", text)                                      # bold / italic marks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", ". ", text.strip())                                # paragraph = pause
    text = text.replace("\n", ". ").replace("..", ".")
    if text and text[-1].isalnum():
        text += "."   # a final full stop makes the voice end naturally
    if len(text) > MAX_SPEECH_CHARACTERS:
        cut = text.rfind(". ", 0, MAX_SPEECH_CHARACTERS)
        text = text[: cut + 1 if cut > 0 else MAX_SPEECH_CHARACTERS] + " The rest is on screen."
    return text.strip()


def pick_voice(text):
    """Hindi script -> Hindi voice, anything else -> Indian English voice."""
    return VOICES["hi"] if DEVANAGARI.search(text) else VOICES["en"]


async def synthesize(text):
    """Return (mp3_bytes, voice_name) for the text. Raises an error if the
    voice service cannot be reached; the web page then uses the browser voice."""
    spoken = clean_for_speech(text)
    if not spoken:
        raise ValueError("There is nothing to read aloud.")
    voice = pick_voice(spoken)
    audio = bytearray()
    async for chunk in edge_tts.Communicate(spoken, voice, connect_timeout=8, receive_timeout=30).stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
    if not audio:
        raise RuntimeError("The voice service sent no audio.")
    return bytes(audio), voice
