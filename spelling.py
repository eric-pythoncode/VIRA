"""Fix the spelling of names whisper mishears, on this PC, before the words are used.

whisper hears without a names list (one made it invent words), so it writes names the way
they sound: "Spatifa", "anti-gravity", "Love Lace". Commands survive that, because the
brain works out what was meant. Dictation types the words as heard, so it needs this.

Names come from config.yaml's vocabulary (config.local.yaml's too), learned aliases and
words (data/words.json) and the names on screen. A span of the transcript is replaced only if:
  - it was heard as this name before and the user corrected it (words.json 'misheard'),
    unless it's a single real word, or
  - it spells the name with different spacing, hyphens or case ("anti-gravity", "Love Lace"), or
  - it isn't an ordinary word (wordfreq) and sounds like the name: same consonants in the
    same order, similar spelling ("Spatifa" -> Spotify).
Ordinary words are never changed: "cloud" stays "cloud" even with Claude in the list, since
"save it to the cloud" is a real sentence. Say "no, I meant Claude" once and that's learned.

    python spelling.py "turn spatifa down"    shows what it would change, and why
"""

from __future__ import annotations

import difflib
import functools
import logging
import re
import sys

log = logging.getLogger("vira.spelling")

ORDINARY = 1.5  # wordfreq zipf: at or above this a word is real English (misheard names score 0; "clawed", "spatula" 2.9)
NAME_LIKE = 4.2  # names more common than this ("Subject", "Chrome") only get exact-spelling fixes
SOUND_MATCH = 0.85
SPELL_MATCH = 0.6
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’]*(?:-[A-Za-z0-9'’]+)*")


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _sound(text: str) -> str:
    """A rough sound key: vowels (and y, w, h between letters) become one mark, doubles collapse."""
    s = _squash(text)
    s = re.sub(r"ph", "f", s)
    s = re.sub(r"ck|q", "k", s)
    s = re.sub(r"(?<=.)[aeiouyhw]+", "*", s)
    s = re.sub(r"^[aeiouy]+", "*", s)
    return re.sub(r"(.)\1+", r"\1", s)


@functools.lru_cache(maxsize=4096)
def _rarity(text: str) -> float:
    import screenwords

    return screenwords.rarity(" ".join(re.findall(r"[a-z0-9']+", text.lower())))


def known_names() -> tuple[list[str], dict[str, str]]:
    """(names to spell, {misheard phrase: name}) from config, learned words and the screen."""
    import config
    import learned
    import screenwords

    names = [*config.load_settings().vocabulary, *learned.aliases().values(), *learned.words()]
    try:
        names += screenwords.words(0)  # whatever was read last; never waits
    except Exception:
        pass
    misheard: dict[str, str] = {}
    for entry in learned._load(learned.WORDS_PATH).values():
        if isinstance(entry, dict) and entry.get("word"):
            for wrong in entry.get("misheard") or []:
                misheard[learned.norm(wrong)] = entry["word"]
    seen: dict[str, str] = {}
    for n in names:
        n = str(n).strip()
        if 3 <= len(n) <= 40 and _squash(n) and len(n.split()) <= 4:
            seen.setdefault(_squash(n), n)
    return list(seen.values()), misheard


def fix(text: str, names: list[str] | None = None, misheard: dict[str, str] | None = None) -> tuple[str, list[str]]:
    """(text with names spelled right, ['Spatifa -> Spotify', ...])."""
    if not text.strip():
        return text, []
    if names is None or misheard is None:
        try:
            got_names, got_misheard = known_names()
        except Exception:
            log.exception("Couldn't load names to spell.")
            got_names, got_misheard = [], {}
        names = got_names if names is None else names
        misheard = got_misheard if misheard is None else misheard
    toks = list(WORD.finditer(text))
    if not toks:
        return text, []
    best: list[tuple[int, int, str, str]] = []  # (first token, end token, name, why)
    for i in range(len(toks)):
        for j in range(i + 1, min(len(toks), i + 5) + 1):
            span = text[toks[i].start(): toks[j - 1].end()]
            hit = _match(span, j - i, names, misheard)
            if hit:
                best.append((i, j, *hit))
    # Longest spans first, then left to right; never overlap.
    best.sort(key=lambda h: (-(h[1] - h[0]), h[0]))
    taken: set[int] = set()
    chosen = []
    for i, j, name, why in best:
        if taken.isdisjoint(range(i, j)):
            taken.update(range(i, j))
            chosen.append((i, j, name, why))
    out, changes = text, []
    for i, j, name, why in sorted(chosen, reverse=True):
        a, b = toks[i].start(), toks[j - 1].end()
        if out[a:b] != name:
            changes.append(f"{out[a:b]} -> {name} ({why})")
            out = out[:a] + name + out[b:]
    changes.reverse()
    if changes:
        log.info("Spelling: %s", "; ".join(changes))
    return out, changes


def _match(span: str, n_words: int, names: list[str], misheard: dict[str, str]) -> tuple[str, str] | None:
    import learned

    key = learned.norm(span)
    if key in misheard and (n_words > 1 or _rarity(key) < ORDINARY):
        # one real word ("cloud", "blocker") is left alone: "ad blocker" must not become a name
        return misheard[key], "corrected before"
    sq = _squash(span)
    if len(sq) < 3:
        return None
    for name in names:
        n_name = len(name.split())
        if not (n_name - 1 <= n_words <= n_name + 1):
            continue
        nsq = _squash(name)
        if sq == nsq:
            if span == name:
                return None
            # Same letters: fix spacing/hyphens always, but only capitalize names that aren't
            # everyday words ("the subject of" must stay lower case).
            if n_words != n_name or _rarity(name) < NAME_LIKE:
                return name, "same letters"
            continue
        if _rarity(name) >= NAME_LIKE or _rarity(span) >= ORDINARY:
            continue  # an ordinary word, or an ordinary-word name: leave it
        if sq[0] != nsq[0] and _sound(sq)[:1] != _sound(nsq)[:1]:
            continue
        sound = difflib.SequenceMatcher(None, _sound(sq), _sound(nsq)).ratio()
        spell = difflib.SequenceMatcher(None, sq, nsq).ratio()
        if sound >= SOUND_MATCH and spell >= SPELL_MATCH:
            return name, f"sounds alike {sound:.2f}/{spell:.2f}"
    return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    names, misheard = known_names()
    said = " ".join(sys.argv[1:]) or "turn spatifa down"
    fixed, why = fix(said, names, misheard)
    print(f"names known: {len(names)}  ({', '.join(names[:12])}{'...' if len(names) > 12 else ''})")
    print(fixed)
    for w in why:
        print("  " + w)
