"""Text-to-speech with Gemini, plus a local WAV cache for phrases that repeat.

Speech is streamed: audio chunks are played as soon as Gemini sends them, so
VIRA starts talking ~0.7 s after the text is ready instead of waiting for the
whole clip (~3 s for a couple of sentences). Playback can be cut off at any
time with stop() (barge-in, hotkey).
"""

from __future__ import annotations

import hashlib
import logging
import queue
import re
import threading
import time
import wave
from pathlib import Path
from typing import Iterator

import numpy as np
import sounddevice as sd

import gemini

log = logging.getLogger("vira.tts")

# Save fixed phrases (greetings, errors) as WAV under .cache/speech/ so replays skip the API.
CACHE_ENABLED = True
_working_model: str | None = None  # first TTS model that succeeded

PLAYING = threading.Event()  # set while audio is actually coming out of the speakers
_interrupt = threading.Event()
WRITE_FRAMES = 1200  # write to the speaker in 50 ms slices so stop() takes effect quickly
# Gemini streams speech in uneven bursts. Starting playback on the first chunk made the
# speaker run dry whenever the next one was late (choppy speech), so hold this much first.
PREBUFFER_S = 0.4


def stop() -> None:
    """Cut off whatever is being said right now (the speaker notices within ~50 ms)."""
    _interrupt.set()
    try:
        sd.stop()  # beeps/chimes played with sd.play
    except Exception:
        pass


def voice_config() -> tuple[str, str, str]:
    """(model list head, voice, style) — for logging."""
    model = gemini.env("GEMINI_TTS_MODEL") or _working_model or gemini.TTS_MODELS[0]
    return model, gemini.env("GEMINI_VOICE", gemini.VOICE), gemini.env("VIRA_VOICE_STYLE", gemini.VOICE_STYLE)


def _cache_path(text: str, model: str, voice: str, style: str) -> Path:
    base = Path(gemini.env("VIRA_SPEECH_CACHE_DIR") or Path(__file__).resolve().parent / ".cache" / "speech")
    # "v2": words-only prompts. Clips cached with the old style prompt could contain the
    # style read aloud, so they're never reused.
    digest = hashlib.sha256(f"v2|{text}|{model}|{voice}|{style}".encode()).hexdigest()[:24]
    return base / f"{digest}.wav"


class _Speaker:
    """An output stream fed with 16-bit mono PCM as it arrives. Honors stop()."""

    def __init__(self, rate: int) -> None:
        self.rate = rate
        self._carry = b""
        self._stream = sd.OutputStream(samplerate=rate, channels=1, dtype="int16", latency="high")
        self._stream.start()

    def write(self, pcm: bytes) -> bool:
        """Queue audio for playback (blocks while the device buffer is full). False = stopped."""
        pcm = self._carry + pcm
        if len(pcm) % 2:  # a chunk can end mid-sample
            pcm, self._carry = pcm[:-1], pcm[-1:]
        else:
            self._carry = b""
        audio = np.frombuffer(pcm, dtype=np.int16).reshape(-1, 1)
        for i in range(0, len(audio), WRITE_FRAMES):
            if _interrupt.is_set():
                return False
            PLAYING.set()
            self._stream.write(audio[i : i + WRITE_FRAMES])
        return not _interrupt.is_set()

    def close(self) -> bool:
        """Let queued audio finish (or drop it if stopped). Returns False if stop() cut it off."""
        try:
            if _interrupt.is_set():
                self._stream.abort()
            else:
                self._stream.stop()  # waits for the buffer to play out
            self._stream.close()
        except Exception as e:
            log.debug("Speaker close: %s", e)
        finally:
            PLAYING.clear()
        return not _interrupt.is_set()


DEFAULT_RATE = 24000  # what Gemini TTS sends


def _try_open(rate: int) -> _Speaker | None:
    try:
        return _Speaker(rate)
    except Exception as e:
        log.debug("Could not pre-open speaker: %s", e)
        return None


def _play_pcm(pcm: bytes, rate: int) -> bool:
    """Play audio; returns False if stop() cut it off."""
    if _interrupt.is_set():
        return False
    out = _Speaker(rate)
    try:
        out.write(pcm)
    except Exception as e:
        log.warning("Could not play speech: %s", e)
    return out.close()


def _read_wav(path: Path) -> tuple[bytes, int] | None:
    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                return None
            return wf.readframes(wf.getnframes()), wf.getframerate()
    except (OSError, wave.Error):
        return None


def _write_wav(path: Path, pcm: bytes, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    tmp.replace(path)


def _tts_config(voice: str):
    from google.genai import types

    return types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
    )


def _prompt(text: str, style: str) -> str:
    # Only the words to say. Any style/instruction text in the prompt, even in a separate
    # "director's notes" block, sometimes gets read aloud ("dry English butler..."), so the
    # voice (GEMINI_VOICE) alone sets how VIRA sounds. `style` only keys the cache.
    return text


def _models() -> list[str]:
    """The TTS models to try, the one that last worked first.

    All of them stay on the list: when one runs out of its daily quota (429), VIRA keeps
    talking with the next instead of going silent until a restart.
    """
    pinned = gemini.env("GEMINI_TTS_MODEL")
    if pinned:
        return [pinned]
    models = list(gemini.TTS_MODELS)
    if _working_model in models:
        models.remove(_working_model)
        models.insert(0, _working_model)
    return models


def _is_transient(e: Exception) -> bool:
    return any(code in str(e) for code in ("500", "503", "INTERNAL", "UNAVAILABLE"))


def _stream_synth(text: str, voice: str, style: str) -> Iterator[tuple[bytes, int]]:
    """Yield (16-bit mono PCM chunk, sample rate) as Gemini produces the speech.

    Tries each TTS model in turn (and retries a server hiccup once) until one
    starts sending audio; the first that works is remembered.
    """
    global _working_model
    config = _tts_config(voice)
    prompt = _prompt(text, style)
    last_err: Exception | None = None
    models = _models()
    for model in models:
        for attempt in range(2):
            got_audio = False
            stream = None
            try:
                stream = gemini.client().models.generate_content_stream(
                    model=model, contents=prompt, config=config
                )
                for chunk in stream:
                    cand = (chunk.candidates or [None])[0]
                    parts = cand.content.parts if cand and cand.content and cand.content.parts else []
                    for part in parts:
                        blob = getattr(part, "inline_data", None)
                        if blob and blob.data:
                            m = re.search(r"rate=(\d+)", blob.mime_type or "")
                            got_audio = True
                            _working_model = model
                            yield blob.data, int(m.group(1)) if m else 24000
                    if _interrupt.is_set():
                        return
                if got_audio:
                    return
                last_err = RuntimeError(f"{model} returned no audio")
                break
            except Exception as e:
                if got_audio:  # dropped mid-sentence: keep what was said
                    log.warning("TTS stream ended early: %s", str(e)[:120])
                    return
                last_err = e
                if not (_is_transient(e) and attempt == 0):
                    break
                log.info("TTS hiccup on %s (%s); retrying once.", model, str(e)[:80])
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
        if len(models) > 1:
            log.warning("TTS model %s failed (%s); trying the next one.", model, last_err)
    raise RuntimeError(f"Gemini TTS failed: {last_err}")


# --- local voice (Windows SAPI): no API call, no quota -------------------------------


def _local_mode() -> str:
    """config.yaml local_voice: dictation (default), always, or never."""
    try:
        import config

        return config.load_settings().local_voice
    except Exception as e:
        log.debug("local_voice setting unreadable (%s); using dictation", e)
        return "dictation"


LOCAL_RATE = 24000  # SAPI renders at this rate (SAFT24kHz16BitMono), same as Gemini's voice


def _render_local(text: str) -> bytes:
    """Render text with the Windows voice to 16-bit mono PCM, silence trimmed. ~0.05 s."""
    import comtypes
    import comtypes.client

    comtypes.CoInitialize()  # each speech runs on its own thread
    try:
        voice = comtypes.client.CreateObject("SAPI.SpVoice")
        want = gemini.env("VIRA_LOCAL_VOICE", "David").lower()
        tokens = voice.GetVoices()
        for i in range(tokens.Count):
            if want in tokens.Item(i).GetDescription().lower():
                voice.Voice = tokens.Item(i)
                break
        voice.Rate = int(gemini.env("VIRA_LOCAL_VOICE_RATE", "1") or 1)
        stream = comtypes.client.CreateObject("SAPI.SpMemoryStream")
        fmt = comtypes.client.CreateObject("SAPI.SpAudioFormat")
        fmt.Type = 22  # SAFT24kHz16BitMono
        stream.Format = fmt
        voice.AudioOutputStream = stream
        voice.Speak(text, 0)
        pcm = bytes(stream.GetData())
    finally:
        comtypes.CoUninitialize()
    # SAPI pads about a second of silence around the words: trim it (keep a short tail).
    samples = np.frombuffer(pcm, dtype=np.int16)
    loud = np.flatnonzero(np.abs(samples) > 300)
    if loud.size:
        tail = int(0.12 * LOCAL_RATE)
        samples = samples[max(0, loud[0] - int(0.02 * LOCAL_RATE)) : min(samples.size, loud[-1] + tail)]
    return samples.tobytes()


def _sayable(text: str) -> str:
    """Write an all-capitals name as a word ("VIRA" -> "Vira"), so a voice doesn't spell it out."""
    import config

    name = config.assistant_name()
    return re.sub(rf"\b{re.escape(name)}\b", name.capitalize(), text) if name.isupper() and len(name) > 2 else text


def speak_local(text: str) -> bool:
    """Say text with the built-in Windows voice (VIRA_LOCAL_VOICE, default David).

    No API call and no quota: used for dictation, when local_voice: always, and whenever
    Gemini's voice fails (limit reached, offline). Played through the same speaker path as
    Gemini's voice, so stop() and barge-in work. False if it was cut off.
    """
    pcm = _render_local(_sayable(text))
    if not pcm:
        return True
    return _play_pcm(pcm, LOCAL_RATE)


def speak(text: str, cache: bool = True, local: bool = False) -> bool:
    """Say text out loud. Blocks until playback finishes; returns False if stop() cut it off.

    cache=True saves the audio so the same phrase replays without an API call;
    use cache=False for one-off text such as conversation replies.
    local=True marks dictation speech: said by the Windows voice unless local_voice: never.
    Without a Gemini key, the Windows voice says everything.
    """
    _interrupt.clear()
    text = _sayable((text or "").strip())
    if not text:
        return True
    mode = _local_mode()
    if mode == "always" or (local and mode != "never") or not gemini.api_key():
        try:
            return speak_local(text)
        except Exception as e:
            log.warning("Local voice failed (%s); using Gemini's.", e)
    model, voice, style = voice_config()
    if cache and CACHE_ENABLED:
        path = _cache_path(text, model, voice, style)
        cached = _read_wav(path) if path.is_file() else None
        if cached:
            try:
                return _play_pcm(*cached)
            except Exception as e:
                log.warning("Could not play speech: %s", e)
                return True
    # Opening the audio device can take ~0.3 s (Bluetooth), so do it while Gemini starts talking.
    opened: list = []
    opener = threading.Thread(target=lambda: opened.append(_try_open(DEFAULT_RATE)), daemon=True)
    opener.start()
    out: _Speaker | None = None
    saved = bytearray()
    rate = DEFAULT_RATE
    t0 = time.monotonic()

    # Download on its own thread so a full speaker buffer never stalls the network read.
    chunks: queue.Queue = queue.Queue()

    def pump() -> None:
        gen = _stream_synth(text, voice, style)
        try:
            for item in gen:
                chunks.put(item)
                if _interrupt.is_set():
                    break
        except Exception as e:
            chunks.put(e)
        finally:
            gen.close()  # stop downloading if we were cut off
            chunks.put(None)

    threading.Thread(target=pump, name="tts-stream", daemon=True).start()

    def open_speaker(r: int) -> _Speaker:
        opener.join()
        sp = opened[0] if opened else None
        if sp is not None and sp.rate == r:
            return sp
        if sp is not None:
            sp.close()
        return _Speaker(r)

    held = bytearray()  # the prebuffer, until playback starts
    failed = heard_any = False
    try:
        while True:
            item = chunks.get()
            if item is None:
                break
            if isinstance(item, Exception):
                log.warning("%s", item)
                failed = True
                break
            pcm, rate = item
            heard_any = True
            if cache:
                saved += pcm
            if out is None:
                held += pcm
                if len(held) < rate * 2 * PREBUFFER_S:
                    continue
                log.debug("Starting playback after %.2fs.", time.monotonic() - t0)
                out = open_speaker(rate)
                pcm, held = bytes(held), bytearray()
            if not out.write(pcm):
                break
        if out is None and held and not _interrupt.is_set():  # short phrase: all of it fit in the prebuffer
            out = open_speaker(rate)
            out.write(bytes(held))
    except Exception as e:
        log.warning("%s", e)
    finally:
        if out is None:
            opener.join()
            if opened and opened[0] is not None:
                opened[0].close()
        finished = out.close() if out is not None else not _interrupt.is_set()
    if failed and not heard_any and not _interrupt.is_set() and _local_mode() != "never":
        # Gemini's voice is out (daily quota, offline): say it locally rather than go silent.
        log.info("Saying it with the local voice instead.")
        try:
            return speak_local(text)
        except Exception as e:
            log.warning("Local voice failed too: %s", e)
    if cache and CACHE_ENABLED and finished and saved:
        try:
            _write_wav(_cache_path(text, _working_model or model, voice, style), bytes(saved), rate)
        except OSError as e:
            log.warning("Could not cache speech: %s", e)
    return finished
