"""Knowledge and workflow actions: web search, webpage reading, prices, calendar, email, files, shell, briefing.

Optional .env settings:
    VIRA_CALENDAR_ICS_URL   your calendar's private iCal link (Google Calendar:
                              Settings > your calendar > "Secret address in iCal format").
                              Several links can be separated with spaces.
    VIRA_IMAP_HOST          e.g. imap.gmail.com
    VIRA_IMAP_USER          your email address
    VIRA_IMAP_PASSWORD      an app password (Gmail: myaccount.google.com/apppasswords)
    VIRA_SMTP_HOST          optional; defaults to replacing imap. with smtp. (e.g. smtp.gmail.com)
    VIRA_SMTP_PORT          optional; default 587 (STARTTLS) or 465 (SSL)
"""

from __future__ import annotations

import email
import email.header
import email.utils
from email.message import EmailMessage
from html.parser import HTMLParser
import imaplib
import logging
import os
import re
import smtplib
import subprocess
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import gemini
import scheduler
from actions import Attachment, action

log = logging.getLogger("vira.actions")

MAX_FILE_CHARS = 20000
MAX_PDF_BYTES = 15 * 1024 * 1024
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_WEBPAGE_CHARS = 15000
MAX_EMAIL_BODY_CHARS = 8000
IMAGE_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
FIND_LIMIT = 25
FIND_TIME_S = 6.0
SKIP_DIRS = {
    "appdata", "node_modules", ".git", "__pycache__", ".venv", "venv", "site-packages",
    "$recycle.bin", "windows", "program files", "program files (x86)", ".cache",
}


class _HTMLTextExtractor(HTMLParser):
    """Strip scripts/styles/nav and extract clean readable text + title from HTML."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "iframe"}
    _BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "article", "section"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip += 1
        elif t == "title":
            self._in_title = True
        elif t in self._BLOCK_TAGS and not self._skip:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip:
            self._skip -= 1
        elif t == "title":
            self._in_title = False
        elif t in self._BLOCK_TAGS and not self._skip:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self.text_parts.append(data)

    def result(self) -> tuple[str, str]:
        title = " ".join("".join(self.title_parts).split())
        lines = [" ".join(ln.split()) for ln in "".join(self.text_parts).splitlines()]
        body = "\n".join(ln for ln in lines if ln)
        return title, body


def _html_to_text(raw_html: str) -> tuple[str, str]:
    parser = _HTMLTextExtractor()
    parser.feed(raw_html)
    parser.close()
    return parser.result()


# --- web ---------------------------------------------------------------------
@action("web_search")
def web_search(query: str) -> str:
    """Answer a question from a live Google search (weather, news, prices, current events)."""
    from google.genai import types

    resp = gemini.client().models.generate_content(
        model=gemini.env("GEMINI_SEARCH_MODEL") or gemini.env("GEMINI_CHAT_MODEL", gemini.CHAT_MODEL),
        contents=(
            f"Today is {datetime.now():%A %d %B %Y, %H:%M}. Search the web and answer concisely "
            f"with concrete facts and numbers: {query}"
        ),
        config=types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())]),
    )
    answer = (resp.text or "").strip()
    sources = []
    try:
        meta = resp.candidates[0].grounding_metadata
        for chunk in (meta.grounding_chunks or [])[:4]:
            if chunk.web and chunk.web.title:
                sources.append(chunk.web.title)
    except (AttributeError, IndexError, TypeError):
        pass
    if not answer:
        raise RuntimeError("the search returned nothing")
    return answer + (f"\n(Sources: {', '.join(sources)})" if sources else "")


@action("crypto_price")
def crypto_price(symbol: str = "BTC") -> str:
    """Current crypto price in US dollars, e.g. BTC, ETH, solana."""
    coin = scheduler.pair_for(symbol)
    return f"{coin}: ${scheduler.crypto_price(coin):,.4f}"


@action("read_url")
def read_url(url: str) -> dict:
    """Fetch a web page and extract its readable text (for summarizing articles, docs, or links)."""
    u = url.strip()
    if not u:
        raise ValueError("give a URL to read")
    if not re.match(r"^https?://", u, re.IGNORECASE):
        u = "https://" + u
    req = urllib.request.Request(
        u,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
            ),
            "Accept": "text/html,text/plain,application/json;q=0.9,*/*;q=0.5",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        final_url = resp.geturl()
        ctype = (resp.headers.get("Content-Type") or "").lower()
        charset = resp.headers.get_content_charset() or "utf-8"
        raw = resp.read(MAX_WEBPAGE_CHARS * 16)
    decoded = raw.decode(charset, errors="replace")
    if "html" in ctype or "<html" in decoded[:512].lower():
        title, text = _html_to_text(decoded)
    else:
        title, text = "", decoded.strip()
    if len(text) > MAX_WEBPAGE_CHARS:
        text = text[:MAX_WEBPAGE_CHARS] + " ...(truncated)"
    if not text:
        raise RuntimeError(f"could not extract readable text from {final_url}")
    return {"url": final_url, "title": title or "(no title)", "text": text}


# --- calendar ----------------------------------------------------------------
def _fetch(url: str) -> bytes:
    url = url.replace("webcal://", "https://", 1)
    req = urllib.request.Request(url, headers={"User-Agent": "vira-assistant"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read()


def calendar_events(days: int = 1) -> list[dict]:
    import icalendar
    import recurring_ical_events

    urls = gemini.env("VIRA_CALENDAR_ICS_URL").split()
    if not urls:
        raise RuntimeError(
            "no calendar is set up: add VIRA_CALENDAR_ICS_URL (your calendar's private iCal link) to .env"
        )
    start = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=max(1, int(days)))
    events = []
    for url in urls:
        cal = icalendar.Calendar.from_ical(_fetch(url))
        for ev in recurring_ical_events.of(cal).between(start, end):
            begin = ev.get("DTSTART").dt
            all_day = isinstance(begin, date) and not isinstance(begin, datetime)
            if not all_day:
                begin = begin.astimezone() if begin.tzinfo else begin.replace(tzinfo=start.tzinfo)
            events.append({
                "start": begin.strftime("%a %d %b") + ("" if all_day else begin.strftime(" %H:%M")),
                "all_day": all_day,
                "title": str(ev.get("SUMMARY") or "(no title)"),
                "location": str(ev.get("LOCATION") or "") or None,
                "_sort": begin.isoformat(),
            })
    events.sort(key=lambda e: e.pop("_sort"))
    return events


@action("calendar")
def calendar(days: int | str = 1) -> dict:
    """Events from today for the next N days (1 = today only)."""
    try:
        n = max(1, min(31, int(float(str(days)))))
    except ValueError:
        n = 1
    events = calendar_events(n)
    return {"days": n, "events": events or "nothing scheduled"}


def _when(value: str) -> tuple[datetime | date, bool]:
    """'2026-01-15 14:00' / '2026-01-15T14:00' -> (datetime, False); '2026-01-15' -> (date, True)."""
    v = " ".join(str(value or "").replace("T", " ").split())
    if not v:
        raise ValueError("no start time given")
    try:
        if len(v) <= 10:
            return date.fromisoformat(v), True
        return datetime.fromisoformat(v), False
    except ValueError:
        raise ValueError(f"couldn't read the time {value!r}; use YYYY-MM-DD HH:MM") from None


@action("add_calendar_event")
def add_calendar_event(title: str, start: str, end: str = "", location: str = "", details: str = "",
                       save: str | bool = True) -> str:
    """Add an event to Google Calendar in one go: opens its new-event page already filled in (exact
    time, no clicking a time grid) and presses Save. start/end: 'YYYY-MM-DD HH:MM' or 'YYYY-MM-DD' (all day)."""
    from urllib.parse import urlencode

    import winutil
    from actions import computer, truthy
    from actions.builtin import open_url

    begin, all_day = _when(start)
    if all_day:
        finish = _when(end)[0] if end else begin + timedelta(days=1)
        if isinstance(finish, datetime):
            finish = finish.date()
        if finish <= begin:
            finish = begin + timedelta(days=1)
        dates = f"{begin:%Y%m%d}/{finish:%Y%m%d}"
    else:
        finish = _when(end)[0] if end else begin + timedelta(hours=1)
        if not isinstance(finish, datetime) or finish <= begin:
            finish = begin + timedelta(hours=1)
        dates = f"{begin:%Y%m%dT%H%M%S}/{finish:%Y%m%dT%H%M%S}"  # no Z: the calendar's own time zone
    query = {"action": "TEMPLATE", "text": str(title or "").strip() or "(no title)", "dates": dates}
    if str(location or "").strip():
        query["location"] = str(location).strip()
    if str(details or "").strip():
        query["details"] = str(details).strip()
    open_url("https://calendar.google.com/calendar/render?" + urlencode(query, safe="/"), browser="chrome")
    when = begin.strftime("%a %d %b") + ("" if all_day else begin.strftime(" %I:%M %p").replace(" 0", " "))
    if not truthy(save, default=True):
        return f"opened a filled-in event '{query['text']}' on {when}; not saved yet"
    end_at = time.monotonic() + 12
    while time.monotonic() < end_at:  # wait for the editor to load, then press its Save button
        time.sleep(1.0)
        if "calendar" not in winutil.foreground()[1].lower():
            continue
        found, pt, _label = computer.locate("the blue 'Save' button of the Google Calendar event editor",
                                            computer.capture("window"))
        if found:
            winutil.click(pt[0], pt[1])
            time.sleep(1.2)
            return f"saved '{query['text']}' on {when}" + (f" at {query['location']}" if "location" in query else "")
    return f"opened a filled-in event '{query['text']}' on {when}, but couldn't find Save; it's on screen to save"


# --- email -------------------------------------------------------------------
def _decode(value: str | None) -> str:
    if not value:
        return ""
    parts = email.header.decode_header(value)
    return "".join(
        p.decode(enc or "utf-8", errors="replace") if isinstance(p, bytes) else p for p, enc in parts
    ).strip()


def _extract_email_body(msg: email.message.Message) -> str:
    plain_parts: list[str] = []
    html_parts: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            disp = (part.get("Content-Disposition") or "").lower()
            if "attachment" in disp:
                continue
            ctype = part.get_content_type()
            payload = part.get_payload(decode=True)
            if not payload:
                continue
            charset = part.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace")
            if ctype == "text/plain":
                plain_parts.append(decoded)
            elif ctype == "text/html":
                html_parts.append(decoded)
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace")
            if msg.get_content_type() == "text/html":
                html_parts.append(decoded)
            else:
                plain_parts.append(decoded)
    if plain_parts:
        text = "\n".join(plain_parts).strip()
    elif html_parts:
        _, text = _html_to_text("\n".join(html_parts))
    else:
        text = "(no readable text body)"
    if len(text) > MAX_EMAIL_BODY_CHARS:
        text = text[:MAX_EMAIL_BODY_CHARS] + " ...(truncated)"
    return text


def _imap_creds() -> tuple[str, str, str]:
    host, user, pw = (gemini.env(k) for k in ("VIRA_IMAP_HOST", "VIRA_IMAP_USER", "VIRA_IMAP_PASSWORD"))
    if not (host and user and pw):
        raise RuntimeError(
            "email isn't set up: add VIRA_IMAP_HOST, VIRA_IMAP_USER and VIRA_IMAP_PASSWORD "
            "(an app password) to .env"
        )
    return host, user, pw


def unread_emails(limit: int = 5) -> dict:
    host, user, pw = _imap_creds()
    with imaplib.IMAP4_SSL(host, timeout=20) as box:
        box.login(user, pw)
        box.select("INBOX", readonly=True)  # read-only: nothing gets marked as read
        _, data = box.search(None, "UNSEEN")
        ids = data[0].split()
        latest = []
        for idx, num in enumerate(reversed(ids[-int(limit):]), 1):
            _, msg_data = box.fetch(num, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
            msg = email.message_from_bytes(msg_data[0][1])
            sender = _decode(msg.get("From"))
            latest.append({
                "index": idx,
                "from": email.utils.parseaddr(sender)[0] or sender,
                "from_address": email.utils.parseaddr(sender)[1] or sender,
                "subject": _decode(msg.get("Subject")) or "(no subject)",
                "date": _decode(msg.get("Date")),
            })
    return {"unread_count": len(ids), "latest": latest}


@action("unread_email")
def unread_email(limit: int | str = 5) -> dict:
    """How many unread emails are in the inbox, and who the latest are from (read-only)."""
    try:
        n = max(1, min(20, int(float(str(limit)))))
    except ValueError:
        n = 5
    return unread_emails(n)


@action("read_email")
def read_email(query: str = "", index: int | str = 1) -> dict:
    """Read the full text of a recent email matching a sender/subject query (read-only)."""
    host, user, pw = _imap_creds()
    q = (query or "").strip().lower()
    if q in ("latest", "newest", "last", "any", "all", "none"):
        q = ""
    try:
        target_idx = max(1, int(float(str(index))))
    except ValueError:
        target_idx = 1

    with imaplib.IMAP4_SSL(host, timeout=20) as box:
        box.login(user, pw)
        box.select("INBOX", readonly=True)
        _, data = box.search(None, "ALL")
        ids = data[0].split()[-60:]  # scan 60 most recent inbox messages
        matched: list[bytes] = []
        for num in reversed(ids):
            if not q:
                matched.append(num)
                if len(matched) >= target_idx:
                    break
                continue
            _, hdr_data = box.fetch(num, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT)])")
            hdr = email.message_from_bytes(hdr_data[0][1])
            haystack = f"{_decode(hdr.get('From'))} {_decode(hdr.get('Subject'))}".lower()
            if all(w in haystack for w in q.split()):
                matched.append(num)
                if len(matched) >= target_idx:
                    break
        if len(matched) < target_idx:
            raise LookupError(f"no recent email matches {query!r}")
        chosen = matched[target_idx - 1]
        _, full_data = box.fetch(chosen, "(BODY.PEEK[])")
        msg = email.message_from_bytes(full_data[0][1])
        sender = _decode(msg.get("From"))
        return {
            "from": sender,
            "to": _decode(msg.get("To")),
            "subject": _decode(msg.get("Subject")) or "(no subject)",
            "date": _decode(msg.get("Date")),
            "body": _extract_email_body(msg),
        }


@action("send_email")
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email via SMTP (config.yaml marks this confirm: true)."""
    imap_host = gemini.env("VIRA_IMAP_HOST")
    smtp_host = gemini.env("VIRA_SMTP_HOST")
    if not smtp_host and imap_host:
        smtp_host = re.sub(r"^imap\.", "smtp.", imap_host, flags=re.IGNORECASE)
    user = gemini.env("VIRA_SMTP_USER") or gemini.env("VIRA_IMAP_USER")
    pw = gemini.env("VIRA_SMTP_PASSWORD") or gemini.env("VIRA_IMAP_PASSWORD")
    if not (smtp_host and user and pw):
        raise RuntimeError(
            "SMTP isn't set up: add VIRA_IMAP_HOST (or VIRA_SMTP_HOST), "
            "VIRA_IMAP_USER and VIRA_IMAP_PASSWORD to .env"
        )
    try:
        port = int(gemini.env("VIRA_SMTP_PORT") or "587")
    except ValueError:
        port = 587
    to_addr = to.strip()
    if "@" not in to_addr:
        raise ValueError(f"invalid recipient email address {to!r}")

    msg = EmailMessage()
    msg["From"] = user
    msg["To"] = to_addr
    msg["Subject"] = subject.strip() or "(no subject)"
    msg.set_content(body.strip())

    if port == 465:
        with smtplib.SMTP_SSL(smtp_host, port, timeout=20) as srv:
            srv.login(user, pw)
            srv.send_message(msg)
    else:
        with smtplib.SMTP(smtp_host, port, timeout=20) as srv:
            srv.ehlo()
            srv.starttls()
            srv.ehlo()
            srv.login(user, pw)
            srv.send_message(msg)
    return f"sent email to {to_addr} with subject {msg['Subject']!r}"


# --- briefing ----------------------------------------------------------------
def gather_briefing() -> dict:
    """Today's time, calendar and inbox (whatever is set up); failures are noted, not raised."""
    info: dict = {"now": f"{datetime.now():%A %d %B %Y, %H:%M}"}
    for key, fn in (("calendar_today", lambda: calendar_events(1)), ("email", lambda: unread_emails(3))):
        try:
            info[key] = fn()
        except Exception as e:
            info[key] = f"unavailable ({e})"
    try:
        import memory

        facts = [f["fact"] for f in memory.load_facts()[-20:]]
        if facts:
            info["known_about_user"] = facts
    except Exception as e:
        log.debug("briefing: no saved facts (%s)", e)
    try:
        items = scheduler.list_items()
        if items:
            info["pending_reminders"] = items
    except Exception as e:
        log.debug("briefing: no reminders (%s)", e)
    return info


@action("briefing")
def briefing() -> dict:
    """Today's date, meetings, unread email and reminders, for a spoken briefing."""
    return gather_briefing()


@action("speak_briefing")
def speak_briefing(fallback: str = "Welcome home, sir.") -> None:
    """Have Gemini write a short welcome from today's calendar and inbox, then say it."""
    import brain
    import tts

    try:
        text = brain.write_briefing(gather_briefing())
    except Exception as e:
        log.warning("Briefing failed (%s); using the fallback greeting.", e)
        text = ""
    tts.speak(text or fallback, cache=not text)


# --- files & shell -----------------------------------------------------------
def _resolve_folder(folder: str) -> Path:
    f = (folder or "home").strip().strip('"')
    home = Path.home()
    named = {
        "home": home, "~": home, "user": home, "desktop": home / "Desktop",
        "documents": home / "Documents", "downloads": home / "Downloads",
        "pictures": home / "Pictures", "music": home / "Music", "videos": home / "Videos",
    }
    path = named.get(f.lower()) or Path(os.path.expandvars(os.path.expanduser(f)))
    if not path.is_dir():
        raise FileNotFoundError(f"no folder {folder!r}")
    return path


@action("find_files")
def find_files(name: str = "", folder: str = "home") -> dict:
    """Find files whose name contains all the given words (no words: the newest files directly in folder). folder: home, desktop, documents, downloads, or a path."""
    root = _resolve_folder(folder)
    words = [w.lower() for w in name.replace("*", " ").split() if w]
    if not words:
        newest = sorted((p for p in root.iterdir() if p.is_file() and p.name.lower() != "desktop.ini"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
        return {"searched": str(root), "newest_files_first": [str(p) for p in newest[:FIND_LIMIT]] or "none"}
    deadline = time.monotonic() + FIND_TIME_S
    hits: list[tuple[float, str]] = []
    stack = [root]
    timed_out = False
    while stack:
        if time.monotonic() > deadline:
            timed_out = True
            break
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    low = e.name.lower()
                    if e.is_dir(follow_symlinks=False):
                        if low not in SKIP_DIRS and not low.startswith("."):
                            stack.append(Path(e.path))
                    if all(w in low for w in words):
                        try:
                            hits.append((e.stat().st_mtime, e.path + ("\\" if e.is_dir() else "")))
                        except OSError:
                            pass
        except OSError:
            continue
    hits.sort(reverse=True)  # newest first
    out = {
        "searched": str(root),
        "matches": [p for _, p in hits[:FIND_LIMIT]] or "none",
    }
    if len(hits) > FIND_LIMIT:
        out["note"] = f"{len(hits)} matches; showing the {FIND_LIMIT} most recently modified"
    if timed_out:
        out["note"] = (out.get("note", "") + " Search stopped early (time limit); try a narrower folder.").strip()
    return out


@action("read_file")
def read_file(path: str) -> str | list:
    """Return a text file's contents, or attach a PDF/image for Gemini to read natively."""
    p = Path(os.path.expandvars(os.path.expanduser(path.strip().strip('"'))))
    if not p.is_file():
        raise FileNotFoundError(f"no file {path!r}")
    if _is_private(str(p.resolve())):
        raise PermissionError(f"{p.name} may hold passwords or keys, so I won't read it; open it yourself")
    size = p.stat().st_size
    ext = p.suffix.lower()
    if ext == ".pdf":
        if size > MAX_PDF_BYTES:
            raise ValueError(f"{p.name} is too large ({size / 1e6:.1f} MB; max {MAX_PDF_BYTES // 1048576} MB)")
        return [Attachment(p.read_bytes(), "application/pdf", f"PDF document {p} ({size:,} bytes)")]
    if ext in IMAGE_MIMES:
        if size > MAX_IMAGE_BYTES:
            raise ValueError(f"{p.name} is too large ({size / 1e6:.1f} MB)")
        return [Attachment(p.read_bytes(), IMAGE_MIMES[ext], f"Image file {p} ({size:,} bytes)")]
    raw = p.read_bytes()[: MAX_FILE_CHARS * 4]
    if b"\x00" in raw[:4096]:
        raise ValueError(f"{p.name} is a binary file, not text")
    text = raw.decode("utf-8", errors="replace")
    more = " ...(truncated)" if len(text) > MAX_FILE_CHARS or size > len(raw) else ""
    return f"{p} ({size:,} bytes):\n{text[:MAX_FILE_CHARS]}{more}"


@action("open_file")
def open_file(path: str) -> str:
    """Open a local file or folder in its default application or File Explorer.

    Also takes folder names: desktop, documents, downloads, pictures, music, videos, home.
    """
    raw = path.strip().strip('"')
    known = {"home": "", "desktop": "Desktop", "documents": "Documents", "downloads": "Downloads",
             "pictures": "Pictures", "music": "Music", "videos": "Videos"}
    key = raw.lower().removesuffix(" folder").strip()
    if key in known:
        raw = str(Path.home() / known[key])
    p = Path(os.path.expandvars(os.path.expanduser(raw)))
    if not p.exists():
        raise FileNotFoundError(f"no file or folder {path!r}")
    if sys.platform == "win32":
        os.startfile(str(p))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])
    return f"opened {p}"


@action("run_command")
def run_command(command: str, timeout: int | str = 60) -> dict:
    """Run a PowerShell command and return its output. VIRA asks first unless it only reads (is_read_only)."""
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command",
         "[Console]::OutputEncoding=[Text.Encoding]::UTF8; " + command],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=max(1, min(600, int(float(str(timeout))))),
        cwd=str(Path.home()), creationflags=subprocess.CREATE_NO_WINDOW,
    )
    out = {"exit_code": r.returncode, "output": (r.stdout or "").strip()[-6000:] or "(no output)"}
    if r.stderr.strip():
        out["errors"] = r.stderr.strip()[-3000:]
    return out


# Read-only PowerShell runs without asking; anything that could change something still asks.
# Deliberately strict: an unknown command, a redirect or a sub-expression means "ask".
_SAFE_VERBS = {"get", "test", "measure", "select", "where", "sort", "group", "compare",
               "convertto", "convertfrom", "resolve", "find", "out", "show", "search", "read", "foreach"}
_SAFE_VERB_NOUNS = {"format-table", "format-list", "format-wide", "format-custom", "format-hex"}  # not format-volume
_UNSAFE_VERB_NOUNS = {"out-file", "out-printer", "read-host", "foreach-object"}  # writes, prompts, runs a script block
_SAFE_COMMANDS = {
    "dir", "ls", "gci", "cat", "type", "gc", "echo", "write-output", "whoami", "hostname", "ipconfig",
    "systeminfo", "tasklist", "ping", "nslookup", "where.exe", "ver", "date", "pwd", "gl", "gps", "ps",
    "gsv", "gwmi", "gcim", "select", "where", "sort", "measure", "ft", "fl", "fw", "group", "netstat",
    "driverquery", "getmac", "tracert", "pathping", "tree", "findstr", "winver",
}
_UNSAFE_WORDS = {"iex", "invoke-expression", "invoke-command", "icm", "start-process", "saps", "start",
                 "rm", "del", "erase", "rd", "rmdir", "ri", "mv", "move", "mi", "cp", "copy", "cpi", "ni",
                 "md", "mkdir", "sc", "ac", "kill", "spps", "taskkill", "shutdown", "format", "reg", "sv",
                 "set", "si", "clc", "clear-content", "diskpart", "bcdedit", "net", "netsh", "sudo", "runas"}


# Anything that can run code inside an otherwise read-only command: script blocks
# ({ $_.Delete() }), .NET calls ([IO.File]::WriteAllText), method calls, variables
# ($env:..., $x), sub-expressions, redirects, call operators, escapes.
_CODE_CHARS = re.compile(r"[{}\[\]()$@>&`<]|::")
# Files a read-only command still mustn't read without asking: secrets and browser data.
_SECRET_PATHS = re.compile(
    r"\.env\b|credential|token|secret|password|\.ssh|\.aws|\.git-credentials|login data|cookies"
    r"|background_browser|\.pem\b|\.key\b|id_rsa|\.kdbx\b",
    re.I,
)
# VIRA's own data folder (logs, transcripts, the background browser's logins).
_VIRA_DATA = Path(__file__).resolve().parent.parent / "data"


def _is_private(text: str) -> bool:
    """True if a path or command points at secrets or VIRA's own private data."""
    low = text.replace("/", "\\").lower()
    return bool(_SECRET_PATHS.search(text)) or str(_VIRA_DATA).lower() in low


# Safe commands whose switches change something.
_STATEFUL_SWITCHES = re.compile(r"/(release|renew|flushdns|registerdns|setclassid)\b", re.I)


def _safe_cmdlet(name: str) -> bool:
    return name in _SAFE_VERB_NOUNS or name.split("-")[0] in _SAFE_VERBS


def is_read_only(command: str) -> bool:
    """True if a PowerShell command only looks things up (Get-Process, dir, ipconfig...).

    This decides what runs WITHOUT asking, and text the model reads (emails, web pages,
    the screen) can suggest commands, so anything not plainly a lookup means "ask".
    """
    cmd = (command or "").strip()
    if not cmd or len(cmd) > 400 or "\n" in cmd or "\r" in cmd:
        return False
    if _CODE_CHARS.search(cmd) or _is_private(cmd) or _STATEFUL_SWITCHES.search(cmd):
        return False
    for token in re.findall(r"[A-Za-z][\w.-]*", cmd):
        t = token.lower()
        if t in _UNSAFE_WORDS or t in _UNSAFE_VERB_NOUNS:
            return False
        if re.fullmatch(r"[a-z]+-[a-z]+", t) and not _safe_cmdlet(t):
            return False  # Stop-Process, Remove-Item, Set-ItemProperty...
    for segment in re.split(r"[|;]", cmd):
        words = segment.strip().split()
        if not words:
            continue
        first = words[0].lower()
        if first in _SAFE_COMMANDS:
            continue
        if re.fullmatch(r"[a-z]+-[a-z]+", first) and _safe_cmdlet(first):
            continue
        return False
    return True
