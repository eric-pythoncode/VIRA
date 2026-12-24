"""How well whisper (and optionally Gemini) hears YOUR voice, mic and room.

    python hearing_test.py            record the phrases, then score them
    python hearing_test.py --score    score the recordings you already made
    python hearing_test.py --gemini   also ask Gemini (one request per phrase)

For each phrase: press Enter, say it, press Enter again. Type r + Enter to redo the last one,
s + Enter to skip one, q + Enter to stop early. Recordings go to data/voice_test/ (git ignores
data/), one WAV per phrase, so you can re-score after changing models without recording again.

The phrases are typical commands plus 'type <name>' for names in your config vocabulary.
Put your own phrases in data/voice_test/phrases.txt (one per line) to test those instead.
"""

from __future__ import annotations

import json
import queue
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "voice_test"
RATE = 16000

PHRASES = [
    "end", "yes", "cancel", "stop", "next", "goodbye",
    "open Claude on monitor two",
    "put Chrome on monitor one and Claude on monitor two",
    "set brightness to three percent",
    "look up tomorrow's weather while I work on something else",
    "make it one page max",
    "switch to the email tab",
    "undo your last action",
    "what is the derivative of x squared times e to the x",
    "read this email and put it on the calendar",
    "set it to arrive at 3:15 PM tomorrow",
    "turn Spotify down to thirty percent",
]

NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
       "seven": "7", "eight": "8", "nine": "9", "ten": "10", "thirty": "30", "fifteen": "15", "forty-five": "45"}


def phrases() -> list[str]:
    own = OUT / "phrases.txt"
    if own.is_file():
        return [ln.strip() for ln in own.read_text(encoding="utf-8").splitlines() if ln.strip()]
    try:
        import config

        shared = {str(w) for w in config._read_yaml(config.DEFAULT_CONFIG).get("vocabulary") or []}
        names = [n for n in config.load_settings().vocabulary if n not in shared][:6]  # config.local.yaml's
    except Exception:
        names = []
    return PHRASES + [f"type {n}" for n in names]


def slug(i: int, text: str) -> str:
    return f"{i:02d}_" + re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


def norm(t: str) -> list[str]:
    t = t.lower().replace("%", " percent").replace(":", " ").replace("p.m.", "pm").replace("-", " ")
    return [NUM.get(w, w) for w in re.findall(r"[a-z0-9']+", t)]


def word_errors(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(h)] / max(1, len(r))


def record(items: list[str]) -> None:
    import sounddevice as sd

    from brain import to_wav_bytes

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Mic: {sd.query_devices(kind='input')['name']}")
    print("For each phrase: Enter, say it, Enter. (r = redo last, s = skip, q = stop)\n")
    i = 0
    while i < len(items):
        text = items[i]
        cmd = input(f"[{i + 1}/{len(items)}] \"{text}\"  - press Enter to start ").strip().lower()
        if cmd == "q":
            break
        if cmd == "s":
            i += 1
            continue
        if cmd == "r" and i > 0:
            i -= 1
            continue
        blocks: queue.Queue = queue.Queue()
        with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", callback=lambda b, *_: blocks.put(b.copy())):
            input("    recording... press Enter when done ")
        audio = np.concatenate(list(blocks.queue) or [np.zeros((1, 1), np.float32)]).reshape(-1)
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        (OUT / f"{slug(i, text)}.wav").write_bytes(to_wav_bytes(audio, RATE))
        print(f"    saved {audio.size / RATE:.1f}s" + ("  (very quiet: is the right mic selected?)" if peak < 0.05 else ""))
        i += 1


def score(items: list[str], with_gemini: bool) -> None:
    import hearing
    import spelling

    hearing.start()
    if hearing._server is None:
        sys.exit(hearing.status())
    if not hearing._server.ready.wait(60):
        sys.exit("whisper didn't start; see .cache/whisper/server.log")
    b = None
    if with_gemini:
        import brain
        import gemini

        gemini.load_env()

        b = brain.Brain()
    rows = []
    for i, text in enumerate(items):
        f = OUT / f"{slug(i, text)}.wav"
        if not f.is_file():
            continue
        wav = f.read_bytes()
        t0 = time.perf_counter()
        heard = spelling.fix(hearing.transcribe(wav, timeout=30) or "")[0]  # as VIRA would use it
        row = {"said": text, "whisper": heard, "whisper_s": round(time.perf_counter() - t0, 2),
               "whisper_ok": word_errors(text, heard) == 0}
        if b is not None:
            t0 = time.perf_counter()
            try:
                g = b._transcribe(wav)
            except Exception as e:
                g = f"<failed: {str(e)[:60]}>"
            row.update(gemini=g, gemini_s=round(time.perf_counter() - t0, 2), gemini_ok=word_errors(text, g) == 0)
        rows.append(row)
        mark = "ok " if row["whisper_ok"] else "-- "
        line = f"{mark}{text!r:55} whisper {heard!r} ({row['whisper_s']}s)"
        if b is not None:
            line += f"   gemini {'ok' if row['gemini_ok'] else '--'} {row['gemini']!r} ({row['gemini_s']}s)"
        print(line)
    if not rows:
        sys.exit(f"No recordings in {OUT}; run without --score first.")
    times = sorted(r["whisper_s"] for r in rows)
    print(f"\nwhisper: {sum(r['whisper_ok'] for r in rows)}/{len(rows)} exact, median {times[len(times) // 2]}s, "
          f"max {times[-1]}s")
    if b is not None:
        gt = sorted(r["gemini_s"] for r in rows)
        print(f"gemini:  {sum(r['gemini_ok'] for r in rows)}/{len(rows)} exact, median {gt[len(gt) // 2]}s")
    print("whisper's column includes spelling.py's name fixes. A miss on a name is usually fine for"
          " commands (the brain works out what you meant); for dictation it gets typed. Say"
          " 'no, I meant <name>' in a conversation once and it's learned.")
    (OUT / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    hearing.stop()


def main(argv: list[str]) -> int:
    sys.path.insert(0, str(HERE))
    items = phrases()
    if "--score" not in argv:
        record(items)
    score(items, "--gemini" in argv)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
