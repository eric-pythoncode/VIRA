"""Reminders and price alerts that fire in the background, even when you're not talking.

    "remind me in 20 minutes to check the build"   -> set_reminder
    "tell me if bitcoin drops below 60,000"        -> price_alert

Saved to data/schedule.json, so they survive a restart. A reminder that came
due while VIRA was off is announced as soon as it starts again.

vira.py calls start(announce=...) with a function that speaks safely (it
waits for any conversation to finish and pauses clap detection). Without that,
announcements just use tts.speak.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

log = logging.getLogger("vira.scheduler")

PATH = Path(__file__).resolve().parent / "data" / "schedule.json"
PRICE_POLL_S = 60.0
TICK_S = 1.0

COIN_NAMES = {
    "bitcoin": "BTC", "btc": "BTC", "ethereum": "ETH", "ether": "ETH", "eth": "ETH",
    "solana": "SOL", "sol": "SOL", "dogecoin": "DOGE", "doge": "DOGE", "xrp": "XRP",
    "ripple": "XRP", "cardano": "ADA", "bnb": "BNB", "litecoin": "LTC",
}

WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2, "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4, "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}

REPEAT_ALIASES = {
    "": "", "none": "", "once": "", "one-shot": "", "no": "",
    "hourly": "hourly", "every hour": "hourly", "hour": "hourly",
    "daily": "daily", "every day": "daily", "everyday": "daily", "day": "daily",
    "weekdays": "weekdays", "weekday": "weekdays", "every weekday": "weekdays", "workdays": "weekdays",
    "weekly": "weekly", "every week": "weekly", "week": "weekly",
}

_lock = threading.Lock()
_wake = threading.Event()
_started = False
_announce: Callable[[str], None] | None = None
_last_fired_reminder: dict | None = None


# --- storage -----------------------------------------------------------------
def _load() -> list[dict]:
    try:
        data = json.loads(PATH.read_text(encoding="utf-8"))
        return [x for x in data if isinstance(x, dict)]
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError) as e:
        log.warning("Could not read %s: %s", PATH, e)
        return []


def _save(items: list[dict]) -> None:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(PATH)


# --- prices ------------------------------------------------------------------
def pair_for(symbol: str) -> str:
    """'bitcoin' / 'BTC' / 'btc-usd' -> 'BTC' (prices are always in US dollars)."""
    s = re.sub(r"[^a-z0-9]", "", symbol.lower())
    for quote in ("usdt", "usdc", "usd"):
        if s.endswith(quote) and len(s) > len(quote):
            s = s[: -len(quote)]
            break
    return COIN_NAMES.get(s, s.upper()).upper()


def _get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "vira-assistant"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def crypto_price(symbol: str) -> float:
    """Spot price in USD: Coinbase first, Binance (USDT) as a fallback."""
    coin = pair_for(symbol)
    errors = []
    try:
        return float(_get_json(f"https://api.coinbase.com/v2/prices/{coin}-USD/spot")["data"]["amount"])
    except Exception as e:
        errors.append(f"Coinbase: {e}")
    try:
        return float(_get_json(f"https://api.binance.com/api/v3/ticker/price?symbol={coin}USDT")["price"])
    except Exception as e:
        errors.append(f"Binance: {e}")
    raise ValueError(f"couldn't get a price for {coin} ({'; '.join(errors)})")


# --- time parsing & recurrence -----------------------------------------------
def normalize_repeat(repeat: str | None) -> str:
    r = (repeat or "").strip().lower()
    if r not in REPEAT_ALIASES:
        raise ValueError(f"unknown repeat {repeat!r} (use none, hourly, daily, weekdays, or weekly)")
    return REPEAT_ALIASES[r]


def _parse_clock(text: str) -> tuple[int, int] | None:
    """Parse '9am', '4:30 pm', '16:30', '08:05' -> (hour, minute)."""
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", text.strip().lower())
    if not m:
        return None
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    ampm = m.group(3)
    if minute >= 60:
        return None
    if ampm:
        if not 1 <= hour <= 12:
            return None
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
    elif hour >= 24:
        return None
    return hour, minute


def parse_due(when: str, now: datetime | None = None) -> float:
    """Parse a clock time, date, weekday, or relative delay into a Unix timestamp."""
    now = now or datetime.now()
    s = " ".join((when or "").strip().lower().split())
    if not s:
        raise ValueError("specify when the reminder should fire")

    # Relative delay: "20", "in 20 minutes", "1.5 hours", "30 seconds"
    m = re.fullmatch(r"(?:in\s+)?(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)?", s)
    if m:
        val = float(m.group(1))
        unit = (m.group(2) or "m")[0]
        mult = {"s": 1.0, "m": 60.0, "h": 3600.0}[unit]
        if val <= 0:
            raise ValueError("delay must be greater than 0")
        return now.timestamp() + val * mult

    # Strip filler "at "
    cleaned = re.sub(r"\bat\b", " ", s)
    cleaned = " ".join(cleaned.split())

    # Plain clock time: "16:30", "4:30pm", "9 am"
    hm = _parse_clock(cleaned)
    if hm:
        dt = now.replace(hour=hm[0], minute=hm[1], second=0, microsecond=0)
        if dt <= now:
            dt += timedelta(days=1)
        return dt.timestamp()

    # Day prefix + clock time: "today 18:00", "tomorrow 9am", "monday 08:30"
    parts = cleaned.split(" ", 1)
    if len(parts) == 2:
        day_word, rest = parts
        hm = _parse_clock(rest)
        if hm:
            if day_word == "today":
                dt = now.replace(hour=hm[0], minute=hm[1], second=0, microsecond=0)
                if dt <= now:
                    raise ValueError(f"{when!r} has already passed today")
                return dt.timestamp()
            if day_word == "tomorrow":
                dt = (now + timedelta(days=1)).replace(hour=hm[0], minute=hm[1], second=0, microsecond=0)
                return dt.timestamp()
            if day_word in WEEKDAYS:
                target_wd = WEEKDAYS[day_word]
                delta_days = (target_wd - now.weekday()) % 7
                dt = (now + timedelta(days=delta_days)).replace(hour=hm[0], minute=hm[1], second=0, microsecond=0)
                if dt <= now:
                    dt += timedelta(days=7)
                return dt.timestamp()

    # ISO datetime or dateutil fallback
    try:
        dt = datetime.fromisoformat(when.strip().replace(" ", "T"))
    except ValueError:
        dt = None
    if dt is not None:
        if dt <= now:
            raise ValueError(f"{when!r} is in the past")
        return dt.timestamp()

    try:
        from dateutil import parser as du_parser

        dt = du_parser.parse(when, default=now.replace(second=0, microsecond=0))
        if dt <= now:
            dt += timedelta(days=1)
        if dt <= now:
            raise ValueError(f"{when!r} is in the past")
        return dt.timestamp()
    except Exception as e:
        raise ValueError(f"could not understand time {when!r}") from e


def _next_due(due_ts: float, repeat: str, now_ts: float) -> float:
    dt = datetime.fromtimestamp(due_ts)
    now_dt = datetime.fromtimestamp(now_ts)
    while dt <= now_dt:
        if repeat == "hourly":
            dt += timedelta(hours=1)
        elif repeat == "daily":
            dt += timedelta(days=1)
        elif repeat == "weekdays":
            dt += timedelta(days=1)
            while dt.weekday() >= 5:
                dt += timedelta(days=1)
        elif repeat == "weekly":
            dt += timedelta(days=7)
        else:
            break
    return dt.timestamp()


# --- public API --------------------------------------------------------------
def add_reminder(
    minutes: float | str | None = None,
    message: str = "",
    *,
    at: str = "",
    when: str = "",
    repeat: str = "",
) -> dict:
    rep = normalize_repeat(repeat)
    spec = (when or at or "").strip()
    if spec and spec.lower() not in ("none", "null"):
        due = parse_due(spec)
    elif minutes is not None and str(minutes).strip() not in ("", "none", "null"):
        due = parse_due(str(minutes).strip())
    else:
        raise ValueError("provide a delay or clock time (e.g. '20 minutes', '4:30pm', 'tomorrow 9am')")

    item = {
        "id": uuid.uuid4().hex[:8],
        "kind": "reminder",
        "due": due,
        "message": message.strip() or "Reminder",
        "repeat": rep,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    with _lock:
        _save(_load() + [item])
    _wake.set()
    return item


def snooze_last(minutes: float = 10.0) -> dict:
    """Reschedule the most recently announced reminder N minutes from now."""
    with _lock:
        last = _last_fired_reminder
    if not last:
        raise LookupError("there is no recent reminder to snooze")
    return add_reminder(minutes=float(minutes), message=last["message"])


def add_price_alert(symbol: str, direction: str, price: float) -> dict:
    direction = direction.lower().strip()
    if direction not in ("above", "below"):
        raise ValueError("direction must be 'above' or 'below'")
    pair = pair_for(symbol)
    now = crypto_price(pair)  # also checks the pair exists
    item = {
        "id": uuid.uuid4().hex[:8],
        "kind": "price",
        "pair": pair,
        "direction": direction,
        "price": float(price),
        "price_when_set": now,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    with _lock:
        _save(_load() + [item])
    _wake.set()
    return item


def describe(item: dict) -> str:
    if item["kind"] == "reminder":
        now_dt = datetime.now()
        due_dt = datetime.fromtimestamp(item["due"])
        left_min = max(0, round((item["due"] - time.time()) / 60))
        if due_dt.date() == now_dt.date():
            when = due_dt.strftime("%H:%M")
        elif due_dt.date() == (now_dt + timedelta(days=1)).date():
            when = f"tomorrow {due_dt.strftime('%H:%M')}"
        else:
            when = due_dt.strftime("%a %d %b %H:%M")
        left_txt = f"{left_min // 60}h {left_min % 60}m" if left_min >= 60 else f"{left_min} min"
        rep = f" [{item['repeat']}]" if item.get("repeat") else ""
        return f"reminder at {when} (in {left_txt}){rep}: {item['message']}"
    return f"alert when {item['pair']} goes {item['direction']} {item['price']:,.2f}"


def list_items() -> list[str]:
    return [describe(x) for x in _load()]


def cancel(text: str) -> list[str]:
    """Cancel reminders/alerts whose description contains text ('all' cancels everything)."""
    needle = text.lower().strip()
    with _lock:
        items = _load()
        gone = [x for x in items if needle in ("all", "everything") or needle in describe(x).lower()]
        if gone:
            _save([x for x in items if x not in gone])
    return [describe(x) for x in gone]


# --- background thread -------------------------------------------------------
def announce(text: str, title: str = "") -> None:
    """Say something once no conversation is using the mic or speakers (e.g. a background task's result)."""
    _say(text, title)


def _say(text: str, title: str = "Reminder") -> None:
    log.info("Announcing: %s", text)
    try:
        import status

        status.notify(text, title)
    except Exception:
        pass
    try:
        if _announce is not None:
            _announce(text)
        else:
            import tts

            tts.speak(text, cache=False)
    except Exception:
        log.exception("Could not announce %r", text)


def _run() -> None:
    global _last_fired_reminder
    last_poll = 0.0
    while True:
        _wake.wait(TICK_S)
        _wake.clear()
        now = time.time()
        fired: list[tuple[dict, str]] = []
        with _lock:
            items = _load()
        for item in items:
            if item["kind"] == "reminder" and item["due"] <= now:
                late = now - item["due"]
                prefix = "Sir, a reminder" + (" I missed while I was off" if late > 120 else "")
                fired.append((item, f"{prefix}: {item['message']}"))
        prices = [x for x in items if x["kind"] == "price"]
        if prices and now - last_poll >= PRICE_POLL_S:
            last_poll = now
            cache: dict[str, float] = {}
            for item in prices:
                try:
                    p = cache.get(item["pair"]) or crypto_price(item["pair"])
                except Exception as e:
                    log.warning("Price check for %s failed: %s", item["pair"], e)
                    continue
                cache[item["pair"]] = p
                hit = p >= item["price"] if item["direction"] == "above" else p <= item["price"]
                if hit:
                    fired.append((
                        item,
                        f"Sir, {item['pair']} is now {p:,.2f}, "
                        f"{item['direction']} your alert at {item['price']:,.2f}.",
                    ))
        if fired:
            fired_map = {x["id"]: x for x, _ in fired}
            with _lock:
                updated = []
                for x in _load():
                    if x["id"] in fired_map:
                        if x["kind"] == "reminder":
                            _last_fired_reminder = dict(x)
                            if x.get("repeat"):
                                x = dict(x)
                                x["due"] = _next_due(x["due"], x["repeat"], now)
                                updated.append(x)
                    else:
                        updated.append(x)
                _save(updated)
            for _, text in fired:
                _say(text)


def start(announce: Callable[[str], None] | None = None) -> None:
    """Start the background thread once. announce(text) speaks an alert."""
    global _started, _announce
    if announce is not None:
        _announce = announce
    with _lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_run, name="scheduler", daemon=True).start()
    pending = _load()
    if pending:
        log.info("Scheduler: %d pending reminder(s)/alert(s).", len(pending))
