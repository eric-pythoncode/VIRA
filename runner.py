"""Run steps: look each action up in the registry and call it.

Actions may return a value (text, a dict, a list...). For on_clap steps it is
ignored; for tools it is collected into a ToolResult and sent back to the model.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actions import Attachment, get_action
from config import DEFAULT_CONFIG, ConfigError, Step, Tool, load_config

log = logging.getLogger("vira.runner")

# Longest tool output handed back to the model (characters).
MAX_OUTPUT_CHARS = 4000


@dataclass
class ToolResult:
    """What happened when a tool ran: sent back to the model so it can answer with it."""

    name: str
    ok: bool
    outputs: list[str] = field(default_factory=list)  # one per step that returned something
    error: str | None = None
    attachments: list[Attachment] = field(default_factory=list)  # e.g. screenshots

    @property
    def has_news(self) -> bool:
        """True if the model should see this (data came back, or it failed)."""
        return bool(self.outputs or self.attachments) or not self.ok

    def describe(self) -> str:
        if not self.ok:
            text = f"FAILED: {self.error or 'unknown error'}"
            if self.outputs:
                text += "\nOutput before the failure:\n" + "\n".join(self.outputs)
        else:
            notes = [f"(attached: {a.note or a.mime_type})" for a in self.attachments]
            text = "\n".join(self.outputs + notes) or "done (no output)"
        return f"[{self.name}]\n{text}"


def _as_text(value: Any) -> str | None:
    """An action's return value as text for the model (None = nothing to report)."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(value)
    text = text.strip()
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS] + " ...(truncated)"
    return text or None


def call_action(name: str, value: Any) -> Any:
    """Run one step and return whatever the action returned."""
    fn = get_action(name)
    if fn is None:
        raise ConfigError(f"Unknown action {name!r}")
    if value is None:
        return fn()
    if isinstance(value, dict):
        return fn(**value)
    if isinstance(value, list):
        return fn(*value)
    return fn(value)


def run_steps(steps: list[Step], stop_on_error: bool = False) -> bool:
    """Run steps in order. Returns True if every step succeeded."""
    ok = True
    for i, (name, value) in enumerate(steps, 1):
        log.info("Step %d/%d: %s %s", i, len(steps), name, "" if value is None else value)
        try:
            call_action(name, value)
        except Exception:
            ok = False
            log.exception("Step %d (%s) failed.", i, name)
            if stop_on_error:
                log.error("stop_on_error is set; skipping the remaining steps.")
                break
    return ok


_DROP = object()  # marks a step value whose placeholder had no argument


def _fill(value: Any, args: dict[str, str], missing: list[str] | None = None) -> Any:
    """Replace {param} placeholders in step values with the model's arguments.

    A value that is exactly "{param}" for a missing param is left out of a dict step
    (so the action's default is used) and becomes None for a single-value step.
    """
    missing = missing or []
    if isinstance(value, str):
        if value.strip() in {"{" + m + "}" for m in missing}:
            return _DROP
        for k, v in args.items():
            value = value.replace("{" + k + "}", v)
        for m in missing:
            value = value.replace("{" + m + "}", "")
        return value
    if isinstance(value, list):
        return [x for x in (_fill(v, args, missing) for v in value) if x is not _DROP]
    if isinstance(value, dict):
        filled = {k: _fill(v, args, missing) for k, v in value.items()}
        return {k: v for k, v in filled.items() if v is not _DROP}
    return value


def run_tool(tool: Tool, args: dict[str, str] | None = None) -> ToolResult:
    """Run a tool's steps with the model's arguments filled into {placeholders}.

    Stops at the first failing step. Returns the steps' outputs (or the error)
    so the model can answer with them.
    """
    args = {k: str(v).strip() for k, v in (args or {}).items() if k in tool.params}
    import learned

    args = learned.resolve(tool.name, args)  # "anti gravity" -> "Antigravity"
    missing = [p for p in tool.params if not args.get(p)]
    if missing:
        # Not fatal: a step value that is just "{param}" is dropped so the action's own
        # default applies; the action raises a clear error if it really needed it.
        log.info("Tool %s: no value for %s; using defaults.", tool.name, ", ".join(missing))
    log.info("Tool: %s %s", tool.name, args or "")
    result = ToolResult(tool.name, ok=True)
    steps = [(name, _fill(value, args, missing)) for name, value in tool.steps]
    steps = [(name, None if value is _DROP else value) for name, value in steps]
    for i, (name, value) in enumerate(steps, 1):
        log.info("Step %d/%d: %s %s", i, len(steps), name, "" if value is None else value)
        try:
            out = call_action(name, value)
            items = out if isinstance(out, list) and any(isinstance(x, Attachment) for x in out) else [out]
            result.attachments += [x for x in items if isinstance(x, Attachment)]
            rest = [x for x in items if not isinstance(x, Attachment)]
            text = _as_text(rest[0] if len(rest) == 1 else (rest or None))
        except Exception as e:
            log.exception("Step %d (%s) failed.", i, name)
            result.ok = False
            result.error = f"step {i} ({name}): {type(e).__name__}: {e}"
            break
        if text is not None:
            result.outputs.append(text)
    return result


def run_config(path: Path = DEFAULT_CONFIG) -> bool:
    """Run the on_clap steps. Re-read on every call, so edits apply without a restart."""
    try:
        cfg = load_config(path)
    except ConfigError as e:
        log.error("%s", e)
        return False
    return run_steps(cfg.on_clap, cfg.stop_on_error)
