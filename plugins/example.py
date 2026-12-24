"""Example plugin. Copy this file to add your own actions.

1. Decorate a function with @action("name").
2. Use that name as a step in config.yaml (under on_clap or a tool's steps):

       on_clap:
         - hello: Ada               # hello("Ada")
         - hello: {name: Ada}       # hello(name="Ada")

3. Check it registered:  python launcher.py --list
   Run the config once:   python launcher.py

Raise an exception to report a failure. The launcher logs it and moves on
(or stops, if stop_on_error: true in config.yaml).
"""

import logging

from actions import action

log = logging.getLogger("vira.actions")


@action("hello")
def hello(name: str = "sir") -> None:
    log.info("Hello, %s!", name)
