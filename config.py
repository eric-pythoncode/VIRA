"""Load and validate config.yaml (+ your private config.local.yaml).

config.yaml has two sections, both made of steps ("- action_name: value"):
    on_clap:  steps that run when you double clap
    tools:    named step bundles VIRA can run when you ask for them

config.yaml is shared (it's in the repo). Personal settings go in config.local.yaml next to it,
which git ignores: any setting there replaces config.yaml's, 'vocabulary' adds to its list, and
'tools' adds tools (or replaces one with the same name). See config.local.example.yaml.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from actions import available_actions, get_action

log = logging.getLogger("vira.config")

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"
LOCAL_CONFIG = DEFAULT_CONFIG.with_name("config.local.yaml")  # private overrides, not in git

Step = tuple[str, Any]  # (action name, value from the yaml)

DEFAULT_NAME = "VIRA"  # VIRtual Assistant
DEFAULT_WAKE_PHRASES = ("wake up {name}",)  # {name} = the 'name' setting
# How a name sounds in everyday words, for speech recognizers that don't know it.
SOUNDS_LIKE = {"vira": ("veera", "viera", "vera")}
DEFAULT_HOTKEY = "ctrl+alt+j"


ALL_ASK_FIRST = ("send", "buy", "delete", "account", "run", "files", "links")


class ConfigError(ValueError):
    pass


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, str]  # param name -> description for the model
    steps: list[Step]
    confirm: bool = False  # ask "shall I proceed?" out loud before running


@dataclass
class Config:
    on_clap: list[Step]
    tools: dict[str, Tool]
    stop_on_error: bool = False
    name: str = DEFAULT_NAME  # what the assistant is called
    name_sounds_like: list[str] = field(default_factory=lambda: list(SOUNDS_LIKE["vira"]))
    wake_phrases: list[str] = field(default_factory=lambda: _with_name(DEFAULT_WAKE_PHRASES, DEFAULT_NAME))
    hotkey: str = DEFAULT_HOTKEY  # global talk/interrupt shortcut ('' = off)
    hotkey_greeting: bool = False  # False = instant listening chime on hotkey (skip "Yes, sir?")
    barge_in: bool = True  # talking over VIRA stops it
    screen_context: bool = True  # tell Gemini which window is in front each turn
    clap_trigger: bool = True  # double clap starts VIRA (false = hotkey / wake phrase only)
    hud: bool = True  # small on-screen panel: what was heard, what's running, Go ahead/Cancel
    live_words: bool = True  # write your words on the panel while you're still talking (needs whisper on the GPU)
    brain: str = "smart"  # which model decides what to do: smart (stronger, ~1-2 s slower) or fast
    screen_words: bool = True  # read names off the screen (locally) to help hear them
    vocabulary: list[str] = field(default_factory=list)  # names to listen for (people, apps, classes)
    local_voice: str = "dictation"  # Windows voice instead of Gemini's: dictation, always, or never
    hearing: str = "whisper"  # who writes down commands: whisper (on this PC, Gemini backup) or gemini
    ask_first: tuple = ALL_ASK_FIRST  # guard.py's categories that wait for a yes after outside content
    dictation_hearing: str = "whisper"  # same for dictation, which types names as heard (spelling.py fixes them)


_cache: dict[Path, tuple[tuple[float, float], Config]] = {}  # path -> (mtimes, parsed config)
BROKEN_TOOLS: dict[str, str] = {}  # tool name -> why it was skipped (see launcher.py --check)


def _with_name(phrases, name: str) -> list[str]:
    return [p.replace("{name}", name).strip() for p in phrases if p.strip()]


def _name(value) -> str:
    """The assistant's name on one line; missing or empty = the default."""
    return " ".join(str("" if value is None else value).split())[:40] or DEFAULT_NAME


def assistant_name() -> str:
    """What the assistant is called (config.yaml: name)."""
    return load_settings().name


def drop_name(text: str) -> str:
    """Text without the assistant's name at the start or end ("VIRA, take dictation" -> "take dictation")."""
    s = load_settings()
    names = "|".join(re.escape(n) for n in (s.name, *s.name_sounds_like))
    # At the end a sound-alike needs a comma: "remind me to call Vera" is about Vera.
    end = rf"[, ]+{re.escape(s.name)}(?=[.!?]*$)|, *({names})(?=[.!?]*$)"
    return re.sub(rf"^((hey|ok|okay)[, ]+)?({names})[, ]+|{end}", "", text.strip(), flags=re.I)


def _as_list(value) -> list:
    return value if isinstance(value, list) else [] if value is None else [value]


def _brain(value, path) -> str:
    v = str(value).strip().lower()
    if v not in ("smart", "fast"):
        log.warning("%s: brain must be smart or fast (got %r); using smart.", path, value)
        v = "smart"
    return v


def _hearing(value, path, key: str, default: str) -> str:
    v = str(value).strip().lower()
    if v not in ("whisper", "gemini"):
        log.warning("%s: %s must be whisper or gemini (got %r); using %s.", path, key, value, default)
        v = default
    return v


def _ask_first(data: dict, path) -> tuple:
    """The ask_first list. Missing or not a list = everything (the safe side); [] = nothing."""
    raw = data.get("ask_first", ALL_ASK_FIRST)
    if not isinstance(raw, (list, tuple)):
        log.warning("%s: ask_first must be a list; asking about everything on it.", path)
        return ALL_ASK_FIRST
    chosen = [str(c).strip().lower() for c in raw]
    unknown = [c for c in chosen if c not in ALL_ASK_FIRST]
    if unknown:  # probably a typo for something meant to be protected
        log.warning("%s: ask_first: unknown %s (known: %s); asking about everything.",
                    path, ", ".join(unknown), ", ".join(ALL_ASK_FIRST))
        return ALL_ASK_FIRST
    return tuple(chosen)


def _local_voice(value, path) -> str:
    v = str(value if value is not False else "never").strip().lower()
    if v in ("true", "yes", "on"):
        v = "always"
    if v not in ("dictation", "always", "never"):
        log.warning("%s: local_voice must be dictation, always or never (got %r); using dictation.", path, value)
        v = "dictation"
    return v


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """Read and validate a config file. Raises ConfigError on any problem.

    Parsed once per edit: re-reads only when the file's modification time changes,
    so edits still apply live but a turn doesn't re-parse the YAML half a dozen times.
    """
    path = Path(path)
    try:
        mtime = path.stat().st_mtime
    except OSError as e:
        raise ConfigError(f"Cannot read {path}: {e}") from e
    local = _local_for(path)
    stamp = (mtime, local.stat().st_mtime if local else 0.0, _skills_stamp(path))
    hit = _cache.get(path)
    if hit and hit[0] == stamp:
        return hit[1]
    cfg = _parse_config(path, local)
    _cache[path] = (stamp, cfg)
    return cfg


def _skills_stamp(path: Path) -> tuple:
    if path.resolve() != DEFAULT_CONFIG:
        return ()
    import skills

    return skills.stamp()


def _local_for(path: Path) -> Path | None:
    """config.local.yaml, if it exists and path is the main config.yaml."""
    if path.resolve() == DEFAULT_CONFIG and LOCAL_CONFIG.is_file():
        return LOCAL_CONFIG
    return None


def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except OSError as e:
        raise ConfigError(f"Cannot read {path}: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"Invalid YAML in {path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping with 'on_clap' and 'tools'")
    return data


def _merge_local(data: dict, local: dict, local_path: Path) -> dict:
    """config.local.yaml on top of config.yaml: settings replace, vocabulary and tools add."""
    merged = dict(data)
    for key, value in local.items():
        if key == "vocabulary":
            seen = [str(w) for w in _as_list(data.get("vocabulary"))]
            merged[key] = seen + [str(w) for w in _as_list(value) if str(w) not in seen]
        elif key == "tools":
            if not isinstance(value, dict):
                raise ConfigError(f"{local_path}: 'tools' must be a mapping of tool_name: {{...}}")
            merged[key] = {**(data.get("tools") or {}), **value}
        else:
            merged[key] = value
    return merged


def _parse_config(path: Path, local: Path | None = None) -> Config:
    data = _read_yaml(path)
    if local is not None:
        data = _merge_local(data, _read_yaml(local), local)
    # 'actions' is the old name for 'on_clap'.
    raw_steps = data.get("on_clap", data.get("actions")) or []
    tools = _parse_tools(data.get("tools") or {}, path)
    if path.resolve() == DEFAULT_CONFIG:  # skills/*.md add tools; none replaces one from config
        import skills

        for name, tool in skills.load()[0].items():
            if name in tools:
                log.warning("skills: %r is already a tool in config.yaml; rename the skill.", name)
                BROKEN_TOOLS[name] = "a skill with this name was ignored: config.yaml has a tool called that"
            else:
                tools[name] = tool
    name = _name(data.get("name"))
    sounds = [str(w).strip() for w in _as_list(data.get("name_sounds_like")) if str(w).strip()]
    vocabulary = [str(w) for w in _as_list(data.get("vocabulary"))]
    return Config(
        name=name,
        name_sounds_like=sounds or list(SOUNDS_LIKE.get(name.lower(), ())),
        on_clap=parse_steps(raw_steps, f"{path}: on_clap"),
        tools=tools,
        stop_on_error=bool(data.get("stop_on_error", False)),
        wake_phrases=_with_name(_parse_wake_phrases(data, path), name),
        hotkey=str(data.get("hotkey", DEFAULT_HOTKEY) or "").strip().lower(),
        hotkey_greeting=bool(data.get("hotkey_greeting", False)),
        barge_in=bool(data.get("barge_in", True)),
        screen_context=bool(data.get("screen_context", True)),
        clap_trigger=bool(data.get("clap_trigger", True)),
        hud=bool(data.get("hud", True)),
        live_words=bool(data.get("live_words", True)),
        brain=_brain(data.get("brain", "smart"), path),
        screen_words=bool(data.get("screen_words", True)),
        vocabulary=[name, *(w for w in vocabulary if w.lower() != name.lower())],
        ask_first=_ask_first(data, path),
        local_voice=_local_voice(data.get("local_voice", "dictation"), path),
        hearing=_hearing(data.get("hearing", "whisper"), path, "hearing", "whisper"),
        dictation_hearing=_hearing(data.get("dictation_hearing", "whisper"), path, "dictation_hearing", "whisper"),
    )


def load_settings(path: Path = DEFAULT_CONFIG) -> Config:
    """The whole config, or defaults if it's missing/broken (errors are logged)."""
    try:
        return load_config(path)
    except ConfigError as e:
        log.error("%s", e)
        return Config(on_clap=[], tools={})


def _parse_wake_phrases(data: dict, path: Path) -> list[str]:
    """wake_phrases: a phrase or list of phrases. Missing = the default; empty list = off."""
    if "wake_phrases" not in data:
        return list(DEFAULT_WAKE_PHRASES)
    raw = data["wake_phrases"]
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not all(isinstance(p, str) for p in raw):
        raise ConfigError(f"{path}: 'wake_phrases' must be a list of phrases")
    return [p.strip() for p in raw if p.strip()]


def load_tools(path: Path = DEFAULT_CONFIG) -> dict[str, Tool]:
    """Tools from config.yaml (re-read each call so edits apply without a restart)."""
    try:
        return load_config(path).tools
    except ConfigError as e:
        log.error("%s", e)
        return {}


def parse_steps(steps: Any, where: str) -> list[Step]:
    if not isinstance(steps, list):
        raise ConfigError(f"{where}: steps must be a list")
    parsed: list[Step] = []
    for i, step in enumerate(steps, 1):
        if isinstance(step, str):
            name, value = step, None
        elif isinstance(step, dict) and len(step) == 1:
            name, value = next(iter(step.items()))
        else:
            raise ConfigError(
                f"{where}: step {i} must look like '- action_name: value', got {step!r}"
            )
        if get_action(name) is None:
            known = ", ".join(available_actions())
            raise ConfigError(f"{where}: step {i}: unknown action {name!r} (known: {known})")
        parsed.append((name, value))
    return parsed


def _parse_tools(raw: Any, path: Path) -> dict[str, Tool]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: 'tools' must be a mapping of tool_name: {{...}}")
    tools: dict[str, Tool] = {}
    BROKEN_TOOLS.clear()
    for name, spec in raw.items():
        where = f"{path}: tool {name!r}"
        try:
            if not isinstance(spec, dict) or not spec.get("description") or "steps" not in spec:
                raise ConfigError(f"{where} needs a 'description' and 'steps'")
            params = spec.get("params") or {}
            if not isinstance(params, dict):
                raise ConfigError(f"{where}: 'params' must be a mapping of name: description")
            tools[str(name)] = Tool(
                name=str(name),
                description=str(spec["description"]).strip(),
                params={str(k): str(v or "") for k, v in params.items()},
                steps=parse_steps(spec["steps"], where),
                confirm=bool(spec.get("confirm", False)),
            )
        except ConfigError as e:
            # One broken tool used to take every tool down with it.
            log.error("Skipping tool: %s", e)
            BROKEN_TOOLS[str(name)] = str(e)
    return tools
