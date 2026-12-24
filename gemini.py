"""Shared Gemini client. One optional GEMINI_API_KEY powers thinking and speaking (and backs up hearing).

The key is read from the environment / .env. Without one VIRA still runs, with whisper, a
fixed set of commands and the Windows voice (see offline.py). The first start at a terminal
offers to save a key; pressing Enter skips it, and an empty GEMINI_API_KEY= in .env remembers that.

.env settings (all optional except the key):
    GEMINI_API_KEY      Google AI Studio key (GOOGLE_API_KEY also accepted)
    GEMINI_CHAT_MODEL   model that hears you and writes replies (default below)
    GEMINI_SMART_MODEL  model for hard turns: math, code, screenshots (default gemini-flash-latest)
    VIRA_SMART_THINKING  its thinking level (default LOW: ~2 s; HIGH is far slower)
    VIRA_THINKING     thinking level for the chat model: low, medium, high ('' = model default).
                        Only matters for thinking models such as gemini-flash-latest.
    GEMINI_TTS_MODEL    model that speaks (default below; older fallbacks tried automatically)
    GEMINI_VOICE        prebuilt voice name, e.g. Charon, Kore, Puck, Fenrir, Orus

Speed (measured Dec 2026, VIRA's real prompt + tools): gemini-flash-lite-latest answers
in ~0.9 s; gemini-flash-latest (a thinking model) takes 4-9 s, or 2-4 s with
VIRA_THINKING=low. A tool turn makes two or three of these calls, so lite is the default.
"""

from __future__ import annotations

import codecs
import getpass
import io
import logging
import os
import sys
import threading
from pathlib import Path

log = logging.getLogger("vira.gemini")

ENV_PATH = Path(__file__).resolve().parent / ".env"

# Rolling alias for the newest Flash-Lite: no thinking pause, so replies start in under a second.
# (gemini-flash-latest moved to a thinking model and made every turn 4-9 s slower.)
CHAT_MODEL = "gemini-flash-lite-latest"
# Tried in order until one works; the first that succeeds is remembered.
TTS_MODELS = ("gemini-3.8-flash-tts", "gemini-3.1-flash-tts-preview", "gemini-2.5-flash-preview-tts")
VOICE = "Charon"
VOICE_STYLE = "calm, refined, slightly dry British style butler"

_client = None
_lock = threading.Lock()


def env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or "").strip() or default


def chat_config(**kwargs):
    """GenerateContentConfig for chat calls, with VIRA_THINKING applied if set."""
    from google.genai import types

    level = env("VIRA_THINKING").upper()
    if level and "thinking_config" not in kwargs:
        try:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=types.ThinkingLevel(level))
        except ValueError:
            log.warning("VIRA_THINKING=%s isn't a thinking level; ignoring it.", level.lower())
    return types.GenerateContentConfig(**kwargs)


def generate(model: str, contents, **config_kwargs):
    """generate_content with chat_config(); retries once without thinking if the model rejects it."""
    try:
        return client().models.generate_content(
            model=model, contents=contents, config=chat_config(**config_kwargs)
        )
    except Exception as e:
        if env("VIRA_THINKING") and "thinking" in str(e).lower():
            log.warning("%s doesn't accept VIRA_THINKING=%s; ignoring it.", model, env("VIRA_THINKING"))
            os.environ["VIRA_THINKING"] = ""
            return client().models.generate_content(
                model=model, contents=contents, config=chat_config(**config_kwargs)
            )
        raise


def generate_stream(model: str, contents, **config_kwargs):
    """generate_content_stream with chat_config(): yields chunks as the model writes them."""
    return client().models.generate_content_stream(
        model=model, contents=contents, config=chat_config(**config_kwargs)
    )


def _read_env() -> str:
    """The text of .env, however it was saved: PowerShell's echo > writes UTF-16, Notepad may add a BOM."""
    if not ENV_PATH.is_file():
        return ""
    raw = ENV_PATH.read_bytes()
    utf16 = raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    return raw.decode("utf-16" if utf16 else "utf-8-sig", errors="replace")


def load_env() -> None:
    """Put .env's settings in the environment (ones already set there win)."""
    from dotenv import load_dotenv

    load_dotenv(stream=io.StringIO(_read_env()))


def _at_terminal() -> bool:
    """True if someone can type an answer. isatty() alone says yes to NUL, which background runs get."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    if sys.platform != "win32":
        return True
    import ctypes
    import msvcrt

    handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
    return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(ctypes.c_ulong())))


def _save_key(key: str) -> None:
    lines = _read_env().splitlines()
    lines = [ln for ln in lines if not ln.strip().startswith("GEMINI_API_KEY=")]
    lines.append(f"GEMINI_API_KEY={key}")
    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def api_key() -> str:
    """The key, or '' if there isn't one."""
    return env("GEMINI_API_KEY") or env("GOOGLE_API_KEY")


def check_key(key: str) -> bool | None:
    """True if Google accepts the key, False if it refuses it, None if that can't be told (offline)."""
    from google import genai
    from google.genai import errors, types

    try:
        trial = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=10_000))  # named: a temporary closes early
        trial.models.list(config={"page_size": 1})
        return True
    except errors.ClientError as e:
        return False if e.code in (401, 403) or "API key" in str(e) else None
    except Exception as e:
        log.debug("Could not check the key: %s", e)
        return None


def offer_key() -> None:
    """Ask for a key once, at a terminal. Skipping is fine and is remembered."""
    if api_key() or "GEMINI_API_KEY" in os.environ or not _at_terminal():
        return
    import config

    print(
        f"\nA Gemini API key is optional. Without one, {config.assistant_name()} does a fixed set of commands on this PC."
        "\nWith one (free, about a minute) it also understands anything you say, answers questions,"
        "\nreads your screen, does multi-step jobs and has a far better voice."
        "\nGet one at https://aistudio.google.com/apikey\n"
    )
    print("Nothing appears while you paste (that's normal): right-click or Ctrl+V, then press Enter.")
    while True:
        key = getpass.getpass("Your key, or just Enter to skip: ").strip()
        if not key:
            told = "Skipped. You can add a key to .env any time."
            break
        print(f"Got {len(key)} characters. Checking with Google...")
        works = check_key(key)
        if works is False:
            print("Google didn't accept that key. Copy the whole key and try again.")
            continue
        told = "Your key works. Saved to .env." if works else "Saved to .env, but I couldn't check it with Google."
        break
    os.environ["GEMINI_API_KEY"] = key
    _save_key(key)
    print(told + "\n")


def client():
    """The shared google-genai client (created on first use)."""
    global _client
    with _lock:
        if _client is None:
            if not api_key():
                raise RuntimeError(f"this needs a Gemini API key; add GEMINI_API_KEY to {ENV_PATH.name} and restart")
            from google import genai
            from google.genai import types

            # v1beta is required: speech output and the *-latest aliases aren't on stable v1.
            _client = genai.Client(
                api_key=api_key(),
                http_options=types.HttpOptions(api_version=env("GEMINI_API_VERSION", "v1beta")),
            )
        return _client
