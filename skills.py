"""Skills: abilities you add by dropping one Markdown file into skills/.

    python skills.py new "open my class"   makes skills/open_my_class.md to fill in
    python skills.py list                  every skill, and any that are broken
    python skills.py check                 same, exit code 1 if one is broken

A skill file is YAML between two '---' lines, then optional text. VIRA reads the folder
each turn, so a new or edited file works straight away, no restart. Files starting with _
are ignored (the shipped examples). Two kinds:

  A tool: has 'steps', exactly like a tool in config.yaml. VIRA runs it when you ask.

      ---
      description: Open my class page, e.g. "open my class".
      steps:
        - open_url: https://example.com/class
      ---

  Instructions: no 'steps'. The text below the second '---' is told to VIRA, who follows it
  whenever the description fits what you said. For things VIRA can already do with its
  tools, but your way ("when I say 'wrap up', save the doc and close the tab").

You can also just say "make a skill called dark mode where brightness goes to 3%": VIRA writes
the file (marked 'voice: true', so only those can be replaced or deleted by voice).

Other keys: name (default: the file name), params (name: what it is, for tools), confirm: true
(VIRA asks "shall I?" first). A skill never replaces a tool from config.yaml: rename it.
Skills run the same actions as config.yaml, so only add files you've read.
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import yaml

log = logging.getLogger("vira.skills")

DIR = Path(__file__).resolve().parent / "skills"
MAX_TEXT = 1500  # characters of one instructions skill sent to the model
MAX_PROMPT = 6000  # all of them together

TEMPLATE = '''---
description: {description}
# params: what VIRA fills in from what you say (use each as {{name}} in the steps)
#   place: The place to look up, e.g. Boston
params: {{}}
steps:
  - open_url: https://example.com
# confirm: true       # VIRA asks "shall I?" before running it
---
Delete 'steps' above to make this an instructions skill instead: write what VIRA should do
here, in plain words. Anything under the second --- line is read only for instructions skills.
'''


class SkillError(ValueError):
    pass


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def files() -> list[Path]:
    return sorted(p for p in DIR.glob("*.md") if not p.name.startswith("_")) if DIR.is_dir() else []


def stamp() -> tuple:
    """Changes whenever a skill is added, edited or removed (for config's cache)."""
    return tuple((p.name, p.stat().st_mtime_ns) for p in files())


def read(path: Path) -> dict:
    """{'name', 'description', 'params', 'steps' (or None), 'confirm', 'voice', 'text'} from one file."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except OSError as e:
        raise SkillError(f"can't read it: {e}") from e
    m = re.match(r"\s*---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n(.*))?\Z", raw, re.S)
    if not m:
        raise SkillError("it must start with a line of ---, then settings, then another line of ---")
    try:
        head = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as e:
        raise SkillError(f"the settings between the --- lines aren't valid YAML: {e}") from e
    if not isinstance(head, dict):
        raise SkillError("the settings between the --- lines must be 'key: value' lines")
    description = str(head.get("description") or "").strip()
    if not description:
        raise SkillError("it needs a 'description' (when should VIRA use it?)")
    name = slug(str(head.get("name") or path.stem))
    if not name:
        raise SkillError("it needs a name made of letters or numbers")
    params = head.get("params") or {}
    if not isinstance(params, dict):
        raise SkillError("'params' must be 'name: what it is' lines")
    return {
        "name": name, "description": description, "params": {str(k): str(v or "") for k, v in params.items()},
        "steps": head.get("steps"), "confirm": bool(head.get("confirm", False)), "voice": bool(head.get("voice", False)),
        "text": (m.group(2) or "").strip(),
    }


def load() -> tuple[dict, list[dict], dict[str, str]]:
    """(tools by name, instruction skills, {file: problem}) from skills/."""
    import config

    tools: dict = {}
    notes: list[dict] = []
    broken: dict[str, str] = {}
    seen: dict[str, str] = {}
    for path in files():
        try:
            s = read(path)
            if s["name"] in seen:
                raise SkillError(f"the name {s['name']!r} is already used by {seen[s['name']]}")
            seen[s["name"]] = path.name
            if s["steps"] is None:
                if not s["text"]:
                    raise SkillError("it has neither 'steps' (a tool) nor text below the --- (instructions)")
                notes.append(s)
                continue
            where = f"skills/{path.name}"
            tools[s["name"]] = config.Tool(
                name=s["name"], description=s["description"], params=s["params"],
                steps=config.parse_steps(s["steps"], where), confirm=s["confirm"],
            )
        except (SkillError, config.ConfigError) as e:
            broken[path.name] = str(e)
            log.error("Skipping skill %s: %s", path.name, e)
    return tools, notes, broken


def prompt() -> str:
    """The instructions skills, for the model's instructions each turn."""
    try:
        notes = load()[1]
    except Exception:
        log.exception("Couldn't read skills.")
        return ""
    if not notes:
        return ""
    out, room = [], MAX_PROMPT
    for s in notes:
        text = s["text"][:MAX_TEXT]
        block = f"- {s['name']}: {s['description']}\n  " + text.replace("\n", "\n  ")
        if len(block) > room:
            log.warning("Skill %s left out: skills' text is over %d characters in all.", s["name"], MAX_PROMPT)
            continue
        room -= len(block)
        out.append(block)
    return (
        "\n\nThe user's own skills. When what they ask fits one, do it the way it says, with your usual tools:\n"
        + "\n".join(out)
    )


def new(title: str) -> Path:
    name = slug(title)
    if not name:
        raise SkillError("give the skill a name, e.g. python skills.py new \"open my class\"")
    path = DIR / f"{name}.md"
    if path.exists():
        raise SkillError(f"{path.name} already exists")
    DIR.mkdir(exist_ok=True)
    path.write_text(TEMPLATE.format(description=f"{title.strip().capitalize()}, e.g. \"{title.strip().lower()}\"."), encoding="utf-8")
    return path


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "list"
    try:
        if cmd == "new":
            path = new(" ".join(argv[1:]))
            print(f"Made {path}\nEdit it, save, and VIRA can use it on your next request.")
            return 0
        if cmd in ("list", "check"):
            import actions

            actions.load_actions()
            tools, notes, broken = load()
            for t in tools.values():
                print(f"  tool          {t.name}: {t.description}")
            for s in notes:
                print(f"  instructions  {s['name']}: {s['description']}")
            for f, why in broken.items():
                print(f"  BROKEN        {f}: {why}")
            if not (tools or notes or broken):
                print("  no skills yet. Make one with: python skills.py new \"open my class\"")
            return 1 if broken and cmd == "check" else 0
    except SkillError as e:
        print(f"Error: {e}")
        return 1
    print(__doc__)
    return 0 if cmd in ("-h", "--help", "help") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
