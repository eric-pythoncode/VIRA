"""Action registry.

An action is a plain function registered under a name with ``@action``. The
runner looks names up here when it runs config.yaml steps.

Built-in actions live in actions/builtin.py; your own go in plugins/.

    from actions import action

    @action("open_url")
    def open_url(url: str) -> None:
        ...

How a config value is passed to the function:
    - open_url: https://x.com        -> open_url("https://x.com")
    - say: {text: Hi, wait: false}   -> say(text="Hi", wait=False)
    - move_mouse: [100, 200]         -> move_mouse(100, 200)
    - my_action:                     -> my_action()
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from dataclasses import dataclass
from typing import Callable

log = logging.getLogger("vira.actions")

_REGISTRY: dict[str, Callable[..., object]] = {}
_loaded = False

# Built-in action modules, imported in this order before plugins/.
BUILTIN_MODULES = (
    "actions.builtin",
    "actions.system",
    "actions.knowledge",
    "actions.assistant",
    "actions.computer",
    "actions.tabs",
    "actions.background",
)


@dataclass
class Attachment:
    """Return this (alone or in a list) from an action to show the model a file, e.g. a screenshot."""

    data: bytes
    mime_type: str
    note: str = ""  # short text the model sees alongside it


def action(name: str | None = None) -> Callable[[Callable[..., object]], Callable[..., object]]:
    """Register a function as an action. Defaults to the function's own name."""

    def decorator(fn: Callable[..., object]) -> Callable[..., object]:
        key = name or fn.__name__
        if key in _REGISTRY and _REGISTRY[key] is not fn:
            log.warning(
                "Action %r from %s overrides the one from %s.",
                key,
                fn.__module__,
                _REGISTRY[key].__module__,
            )
        _REGISTRY[key] = fn
        return fn

    return decorator


def truthy(value: object, default: bool = False) -> bool:
    """A tool argument the model sent as a yes/no ("true", "yes", "1", True...). Empty means default."""
    v = str(value if value is not None else "").strip().lower()
    if not v:
        return default
    return v in ("true", "yes", "1", "on")


def get_action(name: str) -> Callable[..., object] | None:
    load_actions()
    return _REGISTRY.get(name)


def available_actions() -> dict[str, Callable[..., object]]:
    load_actions()
    return dict(sorted(_REGISTRY.items()))


def load_actions() -> None:
    """Import built-ins, then every module in plugins/ (files starting with _ are skipped).

    Plugins load last, so one with the same action name replaces a built-in.
    A broken plugin file is logged and skipped instead of stopping VIRA.
    """
    global _loaded
    if _loaded:
        return
    _loaded = True
    for name in BUILTIN_MODULES:
        try:
            importlib.import_module(name)
        except Exception:
            log.exception("Failed to load built-in actions %r; skipping them.", name)
    try:
        pkg = importlib.import_module("plugins")
    except ImportError as e:
        log.warning("No plugins package found: %s", e)
        return
    for mod in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: m.name):
        if mod.name.startswith("_"):
            continue
        try:
            importlib.import_module(f"plugins.{mod.name}")
        except Exception:
            log.exception("Failed to load plugin %r; skipping it.", mod.name)
