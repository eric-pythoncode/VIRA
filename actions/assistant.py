"""VIRA's own state: long-term memory, conversation history, reminders and price alerts."""

from __future__ import annotations

import memory
import scheduler
from actions import action


@action("remember_fact")
def remember_fact(fact: str) -> str:
    """Save a fact about the user for future conversations (preferences, projects, names)."""
    return memory.add_fact(fact)


@action("forget_fact")
def forget_fact(text: str) -> str:
    """Delete saved facts that mention text."""
    return memory.forget_fact(text)


@action("recall_facts")
def recall_facts() -> list[str] | str:
    """Everything VIRA has saved about the user."""
    return [f["fact"] for f in memory.load_facts()] or "no saved facts yet"


@action("search_history")
def search_history(query: str = "", day: str = "") -> list[dict] | str:
    """Past conversations. query: words to look for ('' = any). day: today, yesterday, YYYY-MM-DD, or ''."""
    q = "" if query.strip().lower() in ("any", "all", "*", "none") else query
    d = "" if day.strip().lower() in ("any", "all", "none") else day
    return memory.search_history(q, d) or "no matching conversations"


@action("set_reminder")
def set_reminder(
    minutes: float | str = "",
    message: str = "",
    at: str = "",
    when: str = "",
    repeat: str = "",
) -> str:
    """Speak a reminder after a delay or at a clock time (e.g. '20 minutes', '4:30pm', 'tomorrow 9am'), optionally recurring."""
    item = scheduler.add_reminder(minutes=minutes, message=message, at=at, when=when, repeat=repeat)
    return "set " + scheduler.describe(item)


@action("snooze_reminder")
def snooze_reminder(minutes: float | str = 10) -> str:
    """Snooze the most recently announced reminder for N minutes."""
    item = scheduler.snooze_last(float(str(minutes)))
    return "snoozed — " + scheduler.describe(item)


@action("price_alert")
def price_alert(symbol: str, direction: str, price: float | str) -> str:
    """Speak up when a crypto price goes above/below a level (checked every minute)."""
    item = scheduler.add_price_alert(symbol, direction, float(str(price).replace(",", "")))
    return f"set {scheduler.describe(item)} (it's {item['price_when_set']:,.2f} now)"


@action("list_reminders")
def list_reminders() -> list[str] | str:
    """Pending reminders and price alerts."""
    return scheduler.list_items() or "no pending reminders or alerts"


@action("cancel_reminder")
def cancel_reminder(text: str) -> str:
    """Cancel reminders/alerts whose description contains text ('all' cancels everything)."""
    gone = scheduler.cancel(text)
    return ("cancelled: " + "; ".join(gone)) if gone else f"nothing pending matches {text!r}"


# --- learned names and routines (see learned.py) --------------------------------


@action("learn_name")
def learn_name(said: str, means: str) -> str:
    """Remember that a word or phrase means a specific app/window, e.g. 'the game' -> 'Minecraft Launcher'."""
    import learned

    return learned.add_alias(said, means)


@action("forget_name")
def forget_name(said: str) -> str:
    """Forget a learned name."""
    import learned

    words = learned.forget_word(said)
    if words and learned.norm(said) not in learned.aliases():
        return "forgot " + ", ".join(words)
    return learned.forget_alias(said)


@action("list_names")
def list_names() -> dict | str:
    """Every learned name and what it means."""
    import learned

    names: dict = dict(learned.aliases())
    if learned.words():
        names["names to listen for"] = learned.words()
    return names or "no learned names yet"


@action("save_routine")
def save_routine(name: str, steps: str = "") -> str:
    """Save a named routine. steps: a JSON list of tool calls, or '' / 'recent' for what was just done."""
    import json

    import learned

    raw = (steps or "").strip()
    if raw.lower() in ("", "recent", "that", "last", "what i just did", "none"):
        recorded = learned.recent_actions()
        if not recorded:
            raise ValueError("nothing has been done in this conversation yet to save; describe the steps instead")
        return learned.save_routine(name, recorded)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"steps must be a JSON list of tool calls: {e}") from e
    if isinstance(parsed, dict):
        parsed = parsed.get("steps", [parsed])
    return learned.save_routine(name, parsed)


@action("run_routine")
def run_routine(name: str) -> str:
    """Run a saved routine's steps in order (a failed step doesn't stop the rest)."""
    import learned

    found = learned.find_routine(name)
    if not found:
        saved = ", ".join(learned.routines()) or "none"
        raise LookupError(f"no routine called {name!r} (saved routines: {saved})")
    return _run_each(f"routine '{found[0]}'", found[1]["steps"], found[0])


def _run_each(label: str, steps: list, shown: str) -> str:
    """Run a list of {'tool', 'args'} in order; a step that fails doesn't stop the rest."""
    import config
    import hud
    import learned
    import runner

    tools = config.load_tools()
    done, failed = [], []
    for step in steps:
        what = learned.describe_step(step)
        hud.action(f"{shown}: {what}")
        tool = tools.get(step["tool"])
        if tool is None:
            failed.append(f"{what}: that tool no longer exists")
        elif tool.confirm or step["tool"] not in learned.ROUTINE_TOOLS:
            failed.append(f"{what}: can't run from a skill or routine (it needs a spoken OK, or only looks things up)")
        else:
            result = runner.run_tool(tool, step.get("args") or {})
            (done if result.ok else failed).append(what if result.ok else f"{what}: {result.error}")
    if failed:
        raise RuntimeError(f"{label}: {len(done)} step(s) worked, failed: " + "; ".join(failed))
    return f"ran {label}: " + "; ".join(done)


@action("run_tools")
def run_tools(steps: list, name: str = "skill") -> str:
    """What a skill made by voice does: its steps are tool calls, [{'tool': 'brightness', 'args': {'percent': '3'}}]."""
    if not isinstance(steps, list) or not all(isinstance(s, dict) and s.get("tool") for s in steps):
        raise ValueError("steps must be a list of {tool, args}")
    return _run_each(name, steps, name)


@action("list_routines")
def list_routines() -> dict | str:
    """Saved routines and their steps."""
    import learned

    saved = learned.routines()
    return {k: [learned.describe_step(s) for s in v["steps"]] for k, v in saved.items()} or "no routines saved yet"


@action("delete_routine")
def delete_routine(name: str) -> str:
    """Delete a saved routine."""
    import learned

    return learned.delete_routine(name)


# --- skills made by voice (see skills.py) ------------------------------------------


@action("create_skill")
def create_skill(name: str, description: str = "", steps: str = "recent") -> str:
    """Make a skill file from tool calls. steps: a JSON list of {tool, args}, or 'recent' for what was just done."""
    import json
    import time

    import yaml

    import config
    import learned
    import skills

    slug = skills.slug(name)
    if not slug:
        raise ValueError("the skill needs a name")
    raw = (steps or "").strip()
    if raw.lower() in ("", "recent", "that", "last", "what i just did", "none"):
        parsed = learned.recent_actions()
        if not parsed:
            raise ValueError("nothing has been done in this conversation yet to save; describe the steps instead")
    else:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"steps must be a JSON list of tool calls: {e}") from e
        if isinstance(parsed, dict):
            parsed = parsed.get("steps", [parsed])
    clean = learned._check_steps(parsed)  # real tools, real arguments, nothing that needs a yes
    path = skills.DIR / f"{slug}.md"
    existing = None
    if path.exists():
        try:
            existing = skills.read(path)
        except skills.SkillError:
            pass
        if not (existing and existing["voice"]):
            raise ValueError(f"skills/{path.name} was written by hand, so I won't overwrite it; pick another name")
    elif slug in config.load_tools():
        raise ValueError(f"there is already a tool called {slug}; pick another name")
    said = " ".join(name.split())
    text = " ".join((description or "").split()) or said.capitalize()
    if said.lower() not in text.lower():
        text += f', e.g. "{said.lower()}"'
    head = {
        "description": text,
        "voice": True,  # made by voice: VIRA may replace or delete it, never a file you wrote
        "steps": [{"run_tools": {"name": said, "steps": clean}}],
    }
    skills.DIR.mkdir(exist_ok=True)
    body = yaml.safe_dump(head, sort_keys=False, allow_unicode=True, width=100)
    path.write_text(f"---\n{body}---\nMade by voice on {time.strftime('%Y-%m-%d')}. Edit it freely.\n", encoding="utf-8")
    tools, _, broken = skills.load()
    if path.name in broken:  # never leave a file that can't load
        path.unlink()
        raise ValueError(f"that didn't make a working skill: {broken[path.name]}")
    what = "; ".join(learned.describe_step(s) for s in clean)
    return f"{'updated' if existing else 'made'} skill '{slug}' ({what}). It works from now on by name."


@action("list_skills")
def list_skills() -> dict | str:
    """Every skill, with what it does."""
    import skills

    tools, notes, broken = skills.load()
    found = {t.name: t.description for t in tools.values()}
    found.update({s["name"]: s["description"] for s in notes})
    if broken:
        found["(broken, not loaded)"] = broken
    return found or "no skills yet"


@action("delete_skill")
def delete_skill(name: str) -> str:
    """Delete a skill that was made by voice (ones you wrote by hand are left alone)."""
    import skills

    slug = skills.slug(name)
    path = skills.DIR / f"{slug}.md"
    if not slug or not path.is_file():
        raise LookupError(f"no skill called {name!r}")
    try:
        mine = skills.read(path)["voice"]
    except skills.SkillError:
        mine = False
    if not mine:
        raise PermissionError(f"skills/{path.name} was written by hand; delete the file yourself if you want it gone")
    path.unlink()
    return f"deleted skill '{slug}'"


@action("start_dictation")
def start_dictation(target: str = "") -> str:
    """Type everything the user says next, word for word, until they say done (see dictation.py)."""
    import dictation

    t = (target or "").strip()
    if t and t.lower() not in ("here", "cursor", "the cursor", "current", "this", "none"):
        from actions.computer import type_into

        type_into(t, "")  # click into the box first
    dictation.request(t)
    return "dictation on"
