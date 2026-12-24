"""Long-term memory: facts VIRA should keep, plus a transcript of every conversation.

    data/memory.json          facts ("prefers Celsius", "client: Acme Corp"), edited by
                              the remember/forget tools or by hand
    data/logs/YYYY-MM-DD.jsonl one line per exchange: what you said, the reply, tools used

Facts go into Gemini's instructions every turn. Transcripts let VIRA pick up
where you left off after a restart and answer "what did we do yesterday?".
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

log = logging.getLogger("vira.memory")

DATA_DIR = Path(__file__).resolve().parent / "data"
FACTS_PATH = DATA_DIR / "memory.json"
LOG_DIR = DATA_DIR / "logs"

MAX_FACTS_IN_PROMPT = 60
RESUME_WITHIN_H = 12  # on restart, reload recent turns if the last one was this recent

_lock = threading.Lock()


# --- facts -------------------------------------------------------------------
def load_facts() -> list[dict]:
    try:
        data = json.loads(FACTS_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError) as e:
        log.warning("Could not read %s: %s", FACTS_PATH, e)
        return []
    facts = data.get("facts", data) if isinstance(data, dict) else data
    return [f for f in facts if isinstance(f, dict) and f.get("fact")]


def _save_facts(facts: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = FACTS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({"facts": facts}, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(FACTS_PATH)


def add_fact(fact: str) -> str:
    fact = " ".join(fact.split())
    if not fact:
        raise ValueError("Nothing to remember")
    with _lock:
        facts = load_facts()
        if any(f["fact"].lower() == fact.lower() for f in facts):
            return f"Already known: {fact}"
        facts.append({"fact": fact, "added": datetime.now().isoformat(timespec="seconds")})
        _save_facts(facts)
    return f"Remembered: {fact}"


def forget_fact(text: str) -> str:
    needle = text.lower().strip()
    with _lock:
        facts = load_facts()
        keep = [f for f in facts if needle not in f["fact"].lower()]
        gone = [f["fact"] for f in facts if f not in keep]
        if gone:
            _save_facts(keep)
    return f"Forgot: {'; '.join(gone)}" if gone else f"No saved fact mentions {text!r}"


def facts_prompt() -> str:
    facts = load_facts()[-MAX_FACTS_IN_PROMPT:]
    if not facts:
        return ""
    return (
        "\n\nThings you know about the user (from earlier conversations; use them when "
        "relevant):\n" + "\n".join(f"- {f['fact']}" for f in facts)
    )


# --- transcripts -------------------------------------------------------------
def log_exchange(heard: str, reply: str, calls: list | None = None, results: list | None = None) -> None:
    entry = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "heard": heard,
        "reply": reply,
    }
    if calls:
        entry["calls"] = [{"name": c.name, "args": c.args} for c in calls]
    if results:
        entry["results"] = [r.describe()[:1000] for r in results]
    try:
        with _lock:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = LOG_DIR / f"{time.strftime('%Y-%m-%d')}.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        log.warning("Could not write the conversation log: %s", e)


def _read_log(path: Path) -> list[dict]:
    out = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    except OSError:
        pass
    return out


def _log_files() -> list[Path]:
    return sorted(LOG_DIR.glob("*.jsonl")) if LOG_DIR.is_dir() else []


def recent_exchanges(limit: int) -> list[dict]:
    """The last `limit` exchanges, if the newest is within RESUME_WITHIN_H hours."""
    entries: list[dict] = []
    for path in reversed(_log_files()[-2:]):
        entries = _read_log(path) + entries
        if len(entries) >= limit:
            break
    entries = [e for e in entries if e.get("heard") and e.get("reply")][-limit:]
    if not entries:
        return []
    try:
        newest = datetime.fromisoformat(entries[-1]["ts"])
    except (KeyError, ValueError):
        return []
    return entries if datetime.now() - newest < timedelta(hours=RESUME_WITHIN_H) else []


def search_history(query: str = "", day: str = "", limit: int = 20) -> list[dict]:
    """Past exchanges matching query (all words) and/or a day ('today', 'yesterday', 'YYYY-MM-DD')."""
    day = day.strip().lower()
    if day in ("today", ""):
        target = datetime.now().date() if day else None
    elif day == "yesterday":
        target = (datetime.now() - timedelta(days=1)).date()
    else:
        try:
            target = datetime.fromisoformat(day).date()
        except ValueError:
            target = None
    files = _log_files()
    if target:
        files = [p for p in files if p.stem == target.isoformat()]
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    hits = []
    for path in reversed(files[-60:]):
        for e in reversed(_read_log(path)):
            text = json.dumps(e, ensure_ascii=False).lower()
            if all(w in text for w in words):
                hits.append({k: e[k] for k in ("ts", "heard", "reply", "calls") if k in e})
                if len(hits) >= limit:
                    return list(reversed(hits))
    return list(reversed(hits))
