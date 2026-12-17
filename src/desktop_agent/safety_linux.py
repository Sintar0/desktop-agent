"""Garde-fous Linux (Atlas Wayland) : kill-switch evdev Esc x2 + confirmation kdialog."""

from __future__ import annotations

import selectors
import shutil
import subprocess
import threading
import time
from typing import Protocol

from desktop_agent.policy import KillSwitch
from desktop_agent.schema import Action, PolicyDecision


class Confirmer(Protocol):
    """Interface de confirmation humaine pour les actions classées CONFIRM."""

    def confirm(self, action: Action, decision: PolicyDecision, target_desc: str) -> bool: ...


class AlwaysDenyConfirmer:
    """Confirmer fail-closed utilisé par défaut hors mode interactif."""

    def confirm(self, action: Action, decision: PolicyDecision, target_desc: str) -> bool:
        return False


class KDialogConfirmer:
    """Popup native KDE Plasma (kdialog) pour valider les actions sensibles.

    Fail-closed : toute erreur, annulation ou dépassement du timeout renvoie False.
    """

    def __init__(self, *, timeout_s: float = 30.0) -> None:
        self.timeout_s = timeout_s

    def confirm(self, action: Action, decision: PolicyDecision, target_desc: str) -> bool:
        if not shutil.which("kdialog"):
            return False
        msg = (
            f"Desktop Agent demande l'autorisation d'exécuter une action sensible :\n\n"
            f"• Action : {action.op.value}\n"
            f"• Cible : {target_desc or '(non précisée)'}\n"
            f"• Raison policy : {decision.reason}\n"
            f"{f'• Motif agent : {action.reason}' if action.reason else ''}\n\n"
            f"Autoriser cette action ?"
        )
        try:
            proc = subprocess.run(
                [
                    "kdialog",
                    "--title",
                    "Desktop Agent — Confirmation requise",
                    "--warningyesno",
                    msg,
                ],
                timeout=self.timeout_s,
                check=False,
            )
            return proc.returncode == 0
        except Exception:
            return False


class EvdevKillSwitchMonitor:
    """Écoute globale lecture seule sur /dev/input/event* : double appui Esc -> KillSwitch (< 5 ms).

    Fonctionne sous Wayland dès que l'utilisateur est dans le groupe `input`.
    Si aucun périphérique clavier n'est lisible, démarre en mode dégradé sans planter.
    """

    def __init__(
        self,
        kill_switch: KillSwitch,
        *,
        double_tap_window_s: float = 0.45,
        on_trigger_notify: bool = True,
    ) -> None:
        self.kill_switch = kill_switch
        self.double_tap_window_s = double_tap_window_s
        self.on_trigger_notify = on_trigger_notify
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.active_devices: int = 0
        self.available: bool = False

    def start(self) -> bool:
        if self._thread and self._thread.is_alive():
            return self.available
        devices = _open_keyboard_devices()
        self.active_devices = len(devices)
        self.available = self.active_devices > 0
        if not devices:
            return False
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(devices,),
            name="evdev-killswitch",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self, devices: list[object]) -> None:
        import evdev  # type: ignore[import-not-found]

        sel = selectors.DefaultSelector()
        for dev in devices:
            try:
                sel.register(dev, selectors.EVENT_READ)  # type: ignore[arg-type]
            except Exception:
                pass

        last_esc_ts: float = 0.0
        try:
            while not self._stop.is_set():
                events = sel.select(timeout=0.1)
                for key, _ in events:
                    dev = key.fileobj
                    try:
                        for ev in dev.read():  # type: ignore[attr-defined]
                            if ev.type == evdev.ecodes.EV_KEY and ev.code == evdev.ecodes.KEY_ESC and ev.value == 1:
                                now = time.monotonic()
                                if last_esc_ts > 0.0 and (now - last_esc_ts) <= self.double_tap_window_s:
                                    self.kill_switch.trigger("esc_x2")
                                    last_esc_ts = 0.0
                                    if self.on_trigger_notify and shutil.which("notify-send"):
                                        subprocess.Popen(
                                            [
                                                "notify-send",
                                                "-u",
                                                "critical",
                                                "-t",
                                                "2500",
                                                "Desktop Agent",
                                                "Arrêt d'urgence (Esc x2) déclenché.",
                                            ],
                                            stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL,
                                        )
                                else:
                                    last_esc_ts = now
                    except OSError:
                        try:
                            sel.unregister(dev)
                        except Exception:
                            pass
        finally:
            sel.close()
            for dev in devices:
                try:
                    dev.close()  # type: ignore[attr-defined]
                except Exception:
                    pass


def _open_keyboard_devices() -> list[object]:
    try:
        import evdev  # type: ignore[import-not-found]
    except Exception:
        return []

    found: list[object] = []
    for path in evdev.list_devices():
        try:
            dev = evdev.InputDevice(path)
            caps = dev.capabilities()
            keys = caps.get(evdev.ecodes.EV_KEY, [])
            # Ignorer nos propres claviers virtuels (dotool/uinput) pour éviter toute boucle
            if "dotool" in (dev.name or "").lower():
                dev.close()
                continue
            if evdev.ecodes.KEY_ESC in keys:
                found.append(dev)
            else:
                dev.close()
        except Exception:
            continue
    return found
