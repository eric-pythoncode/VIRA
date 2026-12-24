#!/usr/bin/env python3
"""Command line for config.yaml.

    python launcher.py               # run the on_clap steps once (no clap needed)
    python launcher.py other.yaml    # run a different config
    python launcher.py --check       # validate the config without running it
    python launcher.py --list        # show every registered action
"""

from __future__ import annotations

import require_python  # noqa: F401  (first: stops an old Python with a clear message)
import inspect
import logging
import sys
from pathlib import Path

from actions import available_actions
from config import DEFAULT_CONFIG, ConfigError, load_config
from runner import run_config


def _print_actions() -> None:
    for name, fn in available_actions().items():
        doc = (inspect.getdoc(fn) or "").splitlines()
        print(f"{name}{inspect.signature(fn)}  [{fn.__module__}]")
        if doc:
            print(f"    {doc[0]}")


def _check(path: Path) -> int:
    try:
        cfg = load_config(path)
    except ConfigError as e:
        print(e)
        return 1
    print(f"{path}: OK, {len(cfg.on_clap)} on_clap step(s)")
    for name, value in cfg.on_clap:
        print(f"  - {name}: {value}")
    print(f"Name: {cfg.name}")
    if cfg.wake_phrases:
        print("Wake phrase(s): " + ", ".join(f'"{p}"' for p in cfg.wake_phrases))
    else:
        print("Wake phrase: off")
    import hearing

    print(f"Hearing: {cfg.hearing} (dictation: {cfg.dictation_hearing}); "
          + ("whisper installed" if hearing.installed() else "whisper not installed: run python setup_whisper.py"))
    from config import BROKEN_TOOLS

    for name, why in BROKEN_TOOLS.items():
        print(f"SKIPPED tool {name}: {why}")
    print(f"{len(cfg.tools)} tool(s) {cfg.name} can call:")
    for tool in cfg.tools.values():
        params = f"({', '.join(tool.params)})" if tool.params else ""
        print(f"  - {tool.name}{params}: {tool.description}")
    return 0


def main(argv: list[str]) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    flags = {a for a in argv if a.startswith("--")}
    paths = [a for a in argv if not a.startswith("--")]
    path = Path(paths[0]) if paths else DEFAULT_CONFIG
    if "--list" in flags:
        _print_actions()
        return 0
    if "--check" in flags:
        return _check(path)
    import gemini

    gemini.load_env()
    return 0 if run_config(path) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
