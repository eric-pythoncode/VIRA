"""What VIRA is doing right now, plus Windows notifications. No tray icon.

VIRA runs in the background (see `python vira.py --help`): its state
(idle / listening / thinking / speaking) goes to the log, and notify() pops a
regular Windows notification for things worth seeing, such as a reminder
firing or a command waiting for your OK.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading

log = logging.getLogger("vira.status")

_state = "idle"
_lock = threading.Lock()

# Toasts are sent as PowerShell's app id: it is registered on every Windows install.
_APP_ID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
_TOAST_PS = r"""
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$t = [Security.SecurityElement]::Escape($env:VIRA_TOAST_TITLE)
$m = [Security.SecurityElement]::Escape($env:VIRA_TOAST_TEXT)
$xml.LoadXml("<toast><visual><binding template='ToastGeneric'><text>$t</text><text>$m</text></binding></visual><audio silent='true'/></toast>")
$toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($env:VIRA_TOAST_APP).Show($toast)
"""


def set_state(state: str) -> None:
    """Record 'idle', 'listening', 'thinking' or 'speaking'."""
    global _state
    with _lock:
        if state == _state:
            return
        _state = state
    log.debug("State: %s", state)
    try:
        import hud

        hud.state(state)
    except Exception as e:
        log.debug("Panel update failed: %s", e)


def notify(message: str, title: str = "") -> None:
    """Show a Windows notification (non-blocking; silently skipped if it can't)."""
    if sys.platform != "win32" or not message:
        return

    def run() -> None:
        import os

        import config

        env = dict(os.environ)
        env.update(
            VIRA_TOAST_TITLE=(title or config.assistant_name())[:60],
            VIRA_TOAST_TEXT=message[:250],
            VIRA_TOAST_APP=_APP_ID,
        )
        try:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", _TOAST_PS],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if r.returncode != 0:
                log.debug("Notification failed: %s", (r.stderr or "").strip()[:200])
        except Exception as e:
            log.debug("Notification failed: %s", e)

    threading.Thread(target=run, name="notify", daemon=True).start()
