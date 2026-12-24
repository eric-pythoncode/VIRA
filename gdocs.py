"""Google Docs through the Docs API: read and change a doc without it being open or in front.

VIRA used to edit docs by focusing the window, clicking, Ctrl+A and pasting, which takes
over your screen, mouse and clipboard. This edits the document on Google's side instead.

One-time setup (about 10 minutes):
  1. https://console.cloud.google.com -> create a project (any name).
  2. "APIs & Services" > Library: enable "Google Docs API" and "Google Drive API".
  3. "APIs & Services" > OAuth consent screen: External, add your own address as a test user.
  4. "APIs & Services" > Credentials > Create credentials > OAuth client ID > Desktop app.
     Download the JSON and save it as  data/google_credentials.json
  5. python gdocs.py --login        (a browser opens once; afterwards it stays signed in)

    python gdocs.py --find "Trip"   list matching docs (checks the setup works)
"""

from __future__ import annotations

import logging
import re
import sys
import threading
from pathlib import Path

log = logging.getLogger("vira.gdocs")

DATA = Path(__file__).resolve().parent / "data"
CREDENTIALS = DATA / "google_credentials.json"
TOKEN = DATA / "google_token.json"
# Edit docs; find them by name (titles and dates only, not other files' contents).
SCOPES = [
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/drive.metadata.readonly",
]
DOC_MIME = "application/vnd.google-apps.document"

_lock = threading.Lock()
_services: dict = {}


class NotSetUp(RuntimeError):
    pass


def _creds(interactive: bool = False):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    creds = Credentials.from_authorized_user_file(str(TOKEN), SCOPES) if TOKEN.is_file() else None
    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            TOKEN.write_text(creds.to_json(), encoding="utf-8")
            return creds
        except Exception as e:  # revoked or expired for good: sign in again
            log.warning("Google sign-in expired (%s).", e)
    if not interactive:
        if not CREDENTIALS.is_file():
            raise NotSetUp(
                "Google Docs isn't set up yet: save an OAuth desktop client as data/google_credentials.json, "
                "then run 'python gdocs.py --login' (steps at the top of gdocs.py)"
            )
        raise NotSetUp("Google Docs needs a one-time sign-in: run 'python gdocs.py --login'")
    if not CREDENTIALS.is_file():
        raise NotSetUp(f"save your OAuth desktop client JSON as {CREDENTIALS} first (steps at the top of gdocs.py)")
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS), SCOPES).run_local_server(port=0)
    TOKEN.write_text(creds.to_json(), encoding="utf-8")
    return creds


def _service(name: str, version: str):
    with _lock:
        if name not in _services:
            from googleapiclient.discovery import build

            _services[name] = build(name, version, credentials=_creds(), cache_discovery=False)
        return _services[name]


def find(name: str, limit: int = 5) -> list[dict]:
    """Docs whose title contains name, most recently changed first: [{id, name, modifiedTime}]."""
    words = [w for w in re.split(r"\s+", name.strip()) if w]
    q = [f"mimeType='{DOC_MIME}'", "trashed=false"]
    q += ["name contains '{}'".format(w.replace("\\", "\\\\").replace("'", "\\'")) for w in words]
    res = _service("drive", "v3").files().list(
        q=" and ".join(q), orderBy="modifiedTime desc", pageSize=limit,
        fields="files(id,name,modifiedTime)",
    ).execute()
    return res.get("files", [])


def resolve(doc: str) -> tuple[str, str]:
    """(document id, title) from a link, an id, or (part of) a title, e.g. 'Trip plan'."""
    doc = (doc or "").strip()
    doc = re.sub(r"\s+-\s+Google Docs.*$", "", doc)  # a window title: "Trip plan - Google Docs - Google Chrome"
    m = re.search(r"/document/d/([A-Za-z0-9_-]{20,})", doc)
    if m:
        return m.group(1), ""
    if re.fullmatch(r"[A-Za-z0-9_-]{30,}", doc):
        return doc, ""
    if not doc:
        raise ValueError("which Google Doc? give its name")
    hits = find(doc)
    if not hits:
        raise LookupError(f"no Google Doc called {doc!r} in your Drive")
    exact = [h for h in hits if h["name"].strip().lower() == doc.lower()]
    best = (exact or hits)[0]
    return best["id"], best["name"]


def _end_index(document: dict) -> int:
    content = document.get("body", {}).get("content", [])
    return content[-1]["endIndex"] if content else 1


def _text_of(elements: list) -> str:
    out = []
    for el in elements:
        if "paragraph" in el:
            out.append("".join(r.get("textRun", {}).get("content", "") for r in el["paragraph"].get("elements", [])))
        elif "table" in el:
            for row in el["table"].get("tableRows", []):
                cells = [_text_of(c.get("content", [])).strip() for c in row.get("tableCells", [])]
                out.append(" | ".join(cells) + "\n")
    return "".join(out)


def read(doc: str) -> tuple[str, str]:
    """(title, plain text) of a doc."""
    doc_id, _ = resolve(doc)
    d = _service("docs", "v1").documents().get(documentId=doc_id).execute()
    return d.get("title", ""), _text_of(d.get("body", {}).get("content", []))


def write(doc: str, text: str, mode: str = "replace") -> str:
    """Replace the whole doc with text, or append it at the end. Returns the doc's title."""
    doc_id, _ = resolve(doc)
    docs = _service("docs", "v1").documents()
    d = docs.get(documentId=doc_id).execute()
    end = _end_index(d)
    text = str(text or "")
    requests: list[dict] = []
    if mode == "append":
        current = _text_of(d.get("body", {}).get("content", []))
        if current.strip() and not current.endswith("\n\n") and not text.startswith("\n"):
            text = "\n" + text
        requests.append({"insertText": {"location": {"index": end - 1}, "text": text}})
    else:
        if end - 1 > 1:  # the final newline can't be deleted
            requests.append({"deleteContentRange": {"range": {"startIndex": 1, "endIndex": end - 1}}})
        requests.append({"insertText": {"location": {"index": 1}, "text": text}})
    if text:
        docs.batchUpdate(documentId=doc_id, body={"requests": requests}).execute()
    return d.get("title", "")


def create(title: str, text: str = "") -> tuple[str, str]:
    """A new doc in your Drive: (title, link)."""
    d = _service("docs", "v1").documents().create(body={"title": title or "Untitled"}).execute()
    if text:
        write(d["documentId"], text)
    return d.get("title", ""), f"https://docs.google.com/document/d/{d['documentId']}/edit"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = sys.argv[1:]
    try:
        if "--login" in args:
            _creds(interactive=True)
            print("Signed in to Google. VIRA can now read and edit your Docs.")
        elif "--find" in args:
            for f in find(" ".join(args[args.index("--find") + 1:])):
                print(f"{f['name']}  ({f['modifiedTime'][:10]})")
        else:
            print(__doc__)
    except NotSetUp as e:
        sys.exit(str(e))
