"""Driver Linux mince (KDE Plasma 6 Wayland + AT-SPI2 + cache RAM).

Principes :
- Accessibilité d'abord (Tier 1) via gi.repository.Atspi, 0 screenshot.
- Élagage agressif des sous-arbres non affichés (SHOWING) + budget temps strict (< 80 ms).
- Hygiène sécurité inspirée de Freefall : jamais de lecture de texte sur PASSWORD_TEXT,
  jamais d'invocation aveugle de l'action 0.
- Exécution Tier 0/1 en arrière-plan quand AT-SPI2 le supporte (do_action press/click),
  sinon `dotool` (uinput) — uniquement hors dry-run.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from desktop_agent.schema import Action, ActionOp, Rect, UIElement, UISnapshot

# Rôles interactifs utiles au pilotage UI -> alias compacts pour économiser les tokens
INTERACTIVE_ROLE_MAP: dict[str, str] = {
    "button": "btn",
    "push button": "btn",
    "push button menu": "btn",
    "split button": "btn",
    "toggle button": "toggle",
    "check box": "chk",
    "radio button": "radio",
    "combo box": "combo",
    "text": "edit",
    "entry": "edit",
    "search box": "edit",
    "password text": "pwd",
    "spin button": "spin",
    "slider": "slider",
    "menu": "menu",
    "menu item": "mitem",
    "check menu item": "mchk",
    "radio menu item": "mradio",
    "page tab": "tab",
    "link": "link",
    "list item": "item",
    "tree item": "tree",
    "table cell": "cell",
    "icon": "icon",
    "heading": "h",
}

# Rôles conteneurs à traverser sans les émettre eux-mêmes
CONTAINER_ROLES: set[str] = {
    "application",
    "frame",
    "window",
    "dialog",
    "panel",
    "filler",
    "scroll pane",
    "viewport",
    "grouping",
    "tool bar",
    "menu bar",
    "page tab list",
    "list",
    "list box",
    "tree",
    "tree table",
    "table",
    "document web",
    "document frame",
    "section",
    "article",
    "landmark",
    "form",
    "split pane",
    "layered pane",
    "root pane",
    "status bar",
    "header",
    "footer",
    "nav",
}

# Rôles ignorés d'emblée (bruit décoratif ou très coûteux)
SKIP_ROLES: set[str] = {
    "separator",
    "scroll bar",
    "image",
    "tooltip",
}

SAFE_PRESS_ACTIONS: set[str] = {"press", "click", "activate", "jump", "open"}
TOGGLE_ROLES: set[str] = {"chk", "toggle", "radio", "mchk", "mradio"}

# Apps système/arrière-plan à ignorer lors de la recherche de la fenêtre active
BACKGROUND_DAEMONS: set[str] = {
    "gmenudbusmenuproxy",
    "xembedsniproxy",
    "kaccess",
    "xdg-desktop-portal-gtk",
    "xdg-desktop-portal-kde",
    "voxtype-osd-gtk4",
    "activitymanager",
    "org_kde_powerdevil",
    "baloorunner",
    "polkit-kde-authentication-agent-1",
    "kded6",
    "kwin",
    "ksecretd",
    "kwalletd",
    "kdeconnect.daemon",
    "kalendarac",
    "plasmashell",
}


def _load_atspi() -> Any:
    import gi  # type: ignore[import-not-found]

    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi  # type: ignore[import-not-found]

    return Atspi


class LinuxAtspiDriver:
    """Driver AT-SPI2 lecture rapide + exécution contrôlée sur Atlas (KDE Wayland)."""

    name = "linux-atspi"

    def __init__(self) -> None:
        self._atspi = _load_atspi()

    def list_apps(self) -> list[dict[str, object]]:
        Atspi = self._atspi
        desk = Atspi.get_desktop(0)
        result: list[dict[str, object]] = []
        for i in range(desk.get_child_count()):
            app = desk.get_child_at_index(i)
            if not app:
                continue
            app_name = app.get_name() or ""
            pid = _safe_pid(app)
            windows: list[dict[str, object]] = []
            for j in range(app.get_child_count()):
                win = app.get_child_at_index(j)
                if not win:
                    continue
                st = _safe_states(win)
                windows.append(
                    {
                        "name": win.get_name() or "",
                        "active": bool(st and st.contains(Atspi.StateType.ACTIVE)),
                        "showing": bool(st and st.contains(Atspi.StateType.SHOWING)),
                        "children": _safe_child_count(win),
                    }
                )
            if windows or app_name.lower() not in BACKGROUND_DAEMONS:
                result.append({"app": app_name, "pid": pid, "windows": windows})
        return result

    def snapshot(
        self,
        *,
        app_filter: str | None = None,
        max_elements: int = 120,
        max_depth: int = 14,
        time_budget_ms: float = 80.0,
    ) -> UISnapshot:
        Atspi = self._atspi
        t0 = time.perf_counter()
        deadline = t0 + (time_budget_ms / 1000.0)

        target_app, target_win, app_name, win_name, pid = self._resolve_target(app_filter)
        kwin_windows = list_kwin_windows()
        open_win_lines: list[str] = []
        active_kwin: dict[str, Any] | None = None
        matched_kwin: dict[str, Any] | None = None
        app_norm = _norm_alnum(app_name) if app_name else ""
        win_norm = _norm_alnum(win_name) if win_name else ""
        for kw in kwin_windows:
            cls = str(kw.get("cls", ""))
            cap = str(kw.get("cap", ""))
            if kw.get("active"):
                active_kwin = kw
            else:
                tag = " (min)" if kw.get("min") else ""
                open_win_lines.append(f"[{cls}] {cap[:72]}{tag}")
            if matched_kwin is None and (app_norm or win_norm):
                cls_n = _norm_alnum(cls)
                cap_n = _norm_alnum(cap)
                if (win_norm and win_norm in cap_n) or (app_norm and app_norm in cls_n):
                    matched_kwin = kw
        if matched_kwin is None:
            matched_kwin = active_kwin

        # Offset absolu Wayland : AT-SPI2 donne souvent des coordonnées relatives (0,0) à la fenêtre
        win_offset_x = 0
        win_offset_y = 0
        if target_win is not None and matched_kwin is not None:
            kx = int(matched_kwin.get("x", 0))
            ky = int(matched_kwin.get("y", 0))
            atspi_win_rect = _safe_rect(Atspi, target_win)
            if atspi_win_rect is None or (atspi_win_rect.x == 0 and atspi_win_rect.y == 0):
                win_offset_x = kx
                win_offset_y = ky

        # Si AT-SPI2 n'a pas de fenêtre active, utiliser la VRAIE fenêtre active KWin
        if target_win is None:
            if active_kwin is not None:
                app_name = str(active_kwin.get("cls", "none"))
                win_name = str(active_kwin.get("cap", ""))
            elapsed = (time.perf_counter() - t0) * 1000.0
            return UISnapshot(
                app=app_name or (app_filter or "none"),
                window=win_name or "",
                pid=pid,
                elements=[],
                captured_at=time.monotonic(),
                elapsed_ms=elapsed,
                visited_nodes=0,
                truncated=False,
                source=self.name,
                open_windows=open_win_lines,
            )

        elements: list[UIElement] = []
        visited = 0
        truncated = False

        # Parcours itératif (DFS) pour éviter la récursion Python et contrôler finement le budget
        stack: list[tuple[Any, int]] = [(target_win, 0)]
        seen_signatures: set[tuple[str, str, int, int]] = set()

        while stack:
            if len(elements) >= max_elements or time.perf_counter() >= deadline:
                truncated = True
                break

            node, depth = stack.pop()
            if node is None or depth > max_depth:
                continue

            visited += 1
            role_raw = _safe_role_name(node)
            if role_raw in SKIP_ROLES:
                continue

            st = _safe_states(node)
            if depth > 0 and st is not None:
                # Élaguer tout ce qui n'est pas affiché à l'écran
                if not st.contains(Atspi.StateType.SHOWING):
                    continue

            is_password = role_raw == "password text"
            short_role = INTERACTIVE_ROLE_MAP.get(role_raw)

            if short_role is not None:
                name = (node.get_name() or "").strip()
                value = ""
                if not is_password and short_role in ("edit", "spin", "combo"):
                    value = _safe_text(node)

                actions = _safe_actions(node)
                state_tags = _extract_state_tags(Atspi, st)

                # Filtrer les nœuds interactifs vides sans nom, ni valeur, ni focus
                has_signal = bool(name or value or is_password or "focused" in state_tags)
                if has_signal:
                    rect = _safe_rect(Atspi, node)
                    if rect is not None and (win_offset_x or win_offset_y):
                        rect = Rect(rect.x + win_offset_x, rect.y + win_offset_y, rect.w, rect.h)
                    # Déduplication légère (ex. labels/items imbriqués au même emplacement)
                    sig = (
                        short_role,
                        name,
                        rect.x if rect else -1,
                        rect.y if rect else -1,
                    )
                    if sig not in seen_signatures:
                        seen_signatures.add(sig)
                        elements.append(
                            UIElement(
                                id=len(elements) + 1,
                                role=short_role,
                                name=name,
                                value=value,
                                states=state_tags,
                                actions=actions,
                                rect=rect,
                                is_password=is_password,
                                _handle=node,
                            )
                        )

                # Ne pas descendre dans les feuilles interactives simples (boutons, éditeurs, items)
                if short_role in ("btn", "toggle", "chk", "radio", "edit", "pwd", "spin", "slider", "mitem", "tab", "link"):
                    continue

            # Descendre dans les enfants (ordre inversé pour préserver l'ordre visuel en LIFO)
            if depth < max_depth:
                child_count = _safe_child_count(node)
                # Borner les listes géantes (ex. dossier avec 2000 fichiers)
                limit = min(child_count, 80)
                children: list[Any] = []
                for idx in range(limit):
                    if time.perf_counter() >= deadline:
                        truncated = True
                        break
                    child = _safe_child(node, idx)
                    if child is not None:
                        children.append(child)
                for child in reversed(children):
                    stack.append((child, depth + 1))

        elapsed = (time.perf_counter() - t0) * 1000.0
        return UISnapshot(
            app=app_name,
            window=win_name,
            pid=pid,
            elements=elements,
            captured_at=time.monotonic(),
            elapsed_ms=elapsed,
            visited_nodes=visited,
            truncated=truncated,
            source=self.name,
            open_windows=open_win_lines,
        )

    def _resolve_target(
        self, app_filter: str | None
    ) -> tuple[Any, Any, str, str, int | None]:
        Atspi = self._atspi
        desk = Atspi.get_desktop(0)
        needle = app_filter.lower().strip() if app_filter else None

        active_candidate: tuple[Any, Any, str, str, int | None] | None = None
        showing_candidate: tuple[Any, Any, str, str, int | None] | None = None

        for i in range(desk.get_child_count()):
            app = desk.get_child_at_index(i)
            if not app:
                continue
            app_name = app.get_name() or ""
            app_low = app_name.lower()

            if needle is None and app_low in BACKGROUND_DAEMONS:
                continue

            pid = _safe_pid(app)
            for j in range(app.get_child_count()):
                win = app.get_child_at_index(j)
                if not win:
                    continue
                win_name = win.get_name() or ""
                if needle is not None:
                    if needle not in app_low and needle not in win_name.lower():
                        continue
                st = _safe_states(win)
                is_active = bool(st and st.contains(Atspi.StateType.ACTIVE))
                is_showing = bool(st and st.contains(Atspi.StateType.SHOWING))

                if is_active:
                    return (app, win, app_name, win_name, pid)
                if is_showing and showing_candidate is None:
                    showing_candidate = (app, win, app_name, win_name, pid)
                elif active_candidate is None and needle is not None:
                    active_candidate = (app, win, app_name, win_name, pid)

        if showing_candidate is not None and needle is not None:
            return showing_candidate
        if active_candidate is not None:
            return active_candidate
        return (None, None, "", "", None)

    def execute(self, action: Action, snapshot: UISnapshot | None = None) -> str:
        """Exécute une action OS réelle (appelée uniquement hors dry-run et après policy)."""
        if action.op in (ActionOp.DONE, ActionOp.ASK):
            return action.op.value

        if action.op == ActionOp.WAIT:
            ms = min(max(action.amount or 200, 50), 3000)
            time.sleep(ms / 1000.0)
            return f"waited:{ms}ms"

        if action.op == ActionOp.OPEN_URL and action.target:
            subprocess.Popen(
                ["xdg-open", action.target],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return f"opened_url:{action.target}"

        if action.op == ActionOp.FOCUS_APP and action.target:
            resolved = _resolve_app_canonical(action.target)
            if _focus_kwin_window(action.target) or (resolved != action.target.lower() and _focus_kwin_window(resolved)):
                return f"kwin_focus:{resolved}"
            launched = _launch_application(resolved)
            return f"focus_launched:{launched}"

        if action.op == ActionOp.MINIMIZE_APP and action.target:
            resolved = _resolve_app_canonical(action.target)
            if _minimize_kwin_window(action.target) or (resolved != action.target.lower() and _minimize_kwin_window(resolved)):
                return f"kwin_minimize:{resolved}"
            return f"kwin_minimize_not_found:{resolved}"

        if action.op == ActionOp.CLOSE_APP and action.target:
            resolved = _resolve_app_canonical(action.target)
            if _close_kwin_window(action.target) or (resolved != action.target.lower() and _close_kwin_window(resolved)):
                return f"kwin_close:{resolved}"
            return f"kwin_close_not_found:{resolved}"

        if action.op == ActionOp.OPEN_APP and action.target:
            launched = _launch_application(action.target)
            return f"opened_app:{launched}"

        if action.op == ActionOp.TAKE_NOTE and action.text:
            from desktop_agent.context_skills import ContextualNoteWriter, capture_active_browser_context

            ctx = capture_active_browser_context(grab_url=True)
            writer = ContextualNoteWriter()
            writer.create_note_async(
                action.text,
                context=ctx,
                title_hint=action.target,
                dry_run=False,
            )
            return f"note_queued:{ctx.kind}:{ctx.url or ctx.window_title[:40]}"

        if action.op == ActionOp.QUEUE_HERMES:
            from desktop_agent.context_skills import HermesBridgeQueue, capture_active_browser_context

            kind = action.target or "ingest_media"
            ctx = capture_active_browser_context(grab_url=(kind == "ingest_media"))
            queue = HermesBridgeQueue()
            queue.enqueue(kind, action.text or action.reason, context=ctx)
            return f"hermes_queued:{kind}:{ctx.url or ctx.window_title[:40]}"

        if action.op in (ActionOp.CLICK, ActionOp.DOUBLE_CLICK):
            is_double = action.op == ActionOp.DOUBLE_CLICK
            if action.id is not None and snapshot is not None:
                el = snapshot.by_id(action.id)
                if el is None:
                    raise ValueError(f"Élément [{action.id}] introuvable dans le snapshot")
                # 1) Privilégier AT-SPI2 Action uniquement pour boutons/toggles sûrs
                #    (sur les `item`/`tree`/`cell` Qt/Dolphin, `toggle` ne fait que sélectionner sans ouvrir)
                allow_atspi_click = not is_double and el.role not in ("item", "tree", "cell")
                if allow_atspi_click and el._handle is not None and _try_atspi_press(el._handle, allow_toggle=el.role in TOGGLE_ROLES):
                    return f"atspi_press:[{el.id}] {el.name}"
                # 2) Fallback dotool sur le centre de la bounding box (normalisé 0.0..1.0)
                if el.rect and el.rect.valid():
                    cx, cy = el.rect.center
                    nx, ny = _pixels_to_screen_ratio(cx, cy)
                    # Dans Dolphin, une grande icône de la vue principale (h >= 60) s'ouvre par double-clic
                    effective_double = is_double or (
                        snapshot.app.lower() == "dolphin" and el.role == "item" and el.rect.h >= 60
                    )
                    click_cmd = "click left\nclick left\n" if effective_double else "click left\n"
                    _run_dotool(f"mouseto {nx:.5f} {ny:.5f}\n{click_cmd}")
                    return f"dotool_{'double_click' if effective_double else action.op.value}:[{el.id}] ({cx},{cy})->({nx:.3f},{ny:.3f})"
                raise RuntimeError(f"Aucune action AT-SPI2 ni bounding box valide pour [{el.id}]")
            if (
                snapshot is not None
                and snapshot.source == "vision"
                and action.x is not None
                and action.y is not None
            ):
                nx = min(max(action.x / 1000.0, 0.0), 1.0)
                ny = min(max(action.y / 1000.0, 0.0), 1.0)
                click_cmd = "click left\nclick left\n" if is_double else "click left\n"
                _run_dotool(f"mouseto {nx:.5f} {ny:.5f}\n{click_cmd}")
                return f"dotool_vision_{action.op.value}:({nx:.3f},{ny:.3f})"
            raise ValueError("Clic sans id ni coordonnées vision valides")

        if action.op == ActionOp.TYPE and action.text is not None:
            # KWin Wayland ne supporte pas wtype (zwp_virtual_keyboard_v1) : utiliser dotool (/dev/uinput)
            # avec le layout XKB actif, ou wl-copy + Ctrl+V pour les accents / multi-lignes
            text = action.text
            if "\n" in text or any(ord(c) > 127 for c in text):
                if shutil.which("wl-copy"):
                    subprocess.run(["wl-copy", "--", text], check=True)
                    _run_dotool("key ctrl+x:v\n")
                    return f"wlcopy_paste:{len(text)}chars"
            _run_dotool(f"type {text}\n")
            return f"dotool_type:{len(text)}chars"

        if action.op in (ActionOp.HOTKEY, ActionOp.KEY):
            keys = action.keys or ([action.target] if action.target else [])
            if not keys:
                raise ValueError("Aucune touche spécifiée")
            combo = "+".join(_normalize_dotool_key(k) for k in keys)
            _run_dotool(f"key {combo}\n")
            if action.op == ActionOp.HOTKEY:
                time.sleep(0.08)
            return f"dotool_key:{combo}"

        if action.op == ActionOp.SCROLL:
            amount = action.amount or 6
            delta = -abs(amount) if (action.direction or "down").lower() == "down" else abs(amount)
            # Placer la souris au centre de la fenêtre active KWin pour garantir le scroll au bon endroit
            center = _active_kwin_center_ratio()
            prefix = f"mouseto {center[0]:.5f} {center[1]:.5f}\n" if center is not None else ""
            _run_dotool(f"{prefix}wheel {delta}\n")
            return f"dotool_wheel:{delta}"

        raise NotImplementedError(f"Opération non supportée par {self.name}: {action.op.value}")


class SnapshotCache:
    """Thread local léger maintenant le dernier snapshot Tier 1 en RAM (0 ms à la lecture)."""

    def __init__(
        self,
        driver: LinuxAtspiDriver,
        *,
        interval_ms: float = 150.0,
        app_filter: str | None = None,
    ) -> None:
        self._driver = driver
        self._interval_s = max(interval_ms / 1000.0, 0.05)
        self._app_filter = app_filter
        self._lock = threading.Lock()
        self._latest: UISnapshot | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="atspi-cache", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def get(self, *, max_age_ms: float = 500.0) -> UISnapshot:
        with self._lock:
            snap = self._latest
        if snap is not None and (time.monotonic() - snap.captured_at) * 1000.0 <= max_age_ms:
            return snap
        fresh = self._driver.snapshot(app_filter=self._app_filter)
        with self._lock:
            self._latest = fresh
        return fresh

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                snap = self._driver.snapshot(app_filter=self._app_filter)
                with self._lock:
                    self._latest = snap
            except Exception:
                pass
            self._stop.wait(self._interval_s)


def _safe_pid(node: Any) -> int | None:
    try:
        pid = int(node.get_process_id())
        return pid if pid > 0 else None
    except Exception:
        return None


def _safe_role_name(node: Any) -> str:
    try:
        return (node.get_role_name() or "").lower()
    except Exception:
        return ""


def _safe_states(node: Any) -> Any:
    try:
        return node.get_state_set()
    except Exception:
        return None


def _safe_child_count(node: Any) -> int:
    try:
        return int(node.get_child_count())
    except Exception:
        return 0


def _safe_child(node: Any, index: int) -> Any:
    try:
        return node.get_child_at_index(index)
    except Exception:
        return None


def _safe_text(node: Any) -> str:
    try:
        iface = node.get_text_iface()
        if iface is None:
            return ""
        n = min(int(iface.get_character_count()), 120)
        if n <= 0:
            return ""
        return iface.get_text(0, n) or ""
    except Exception:
        return ""


def _safe_actions(node: Any) -> tuple[str, ...]:
    try:
        iface = node.get_action_iface()
        if iface is None:
            return ()
        n = min(int(iface.get_n_actions()), 6)
        names = [iface.get_action_name(i) or "" for i in range(n)]
        return tuple(a.lower() for a in names if a)
    except Exception:
        return ()


def _safe_rect(Atspi: Any, node: Any) -> Rect | None:
    try:
        comp = node.get_component_iface()
        if comp is None:
            return None
        ext = comp.get_extents(Atspi.CoordType.SCREEN)
        rect = Rect(int(ext.x), int(ext.y), int(ext.width), int(ext.height))
        return rect if rect.valid() else None
    except Exception:
        return None


def _extract_state_tags(Atspi: Any, st: Any) -> tuple[str, ...]:
    if st is None:
        return ()
    tags: list[str] = []
    if st.contains(Atspi.StateType.FOCUSED):
        tags.append("focused")
    if st.contains(Atspi.StateType.SELECTED):
        tags.append("selected")
    if st.contains(Atspi.StateType.CHECKED):
        tags.append("checked")
    if st.contains(Atspi.StateType.EXPANDED):
        tags.append("expanded")
    if not st.contains(Atspi.StateType.SENSITIVE):
        tags.append("disabled")
    return tuple(tags)


def _try_atspi_press(node: Any, *, allow_toggle: bool = False) -> bool:
    """Invoque uniquement une action nommée sûre (jamais aveuglément action 0)."""
    allowed = SAFE_PRESS_ACTIONS | ({"toggle"} if allow_toggle else set())
    try:
        iface = node.get_action_iface()
        if iface is None:
            return False
        n = int(iface.get_n_actions())
        for i in range(n):
            name = (iface.get_action_name(i) or "").strip().lower()
            if name in allowed:
                return bool(iface.do_action(i))
    except Exception:
        return False
    return False


def _normalize_dotool_key(key: str) -> str:
    """Convertit un nom de touche pour dotool en respectant le layout XKB actif (AZERTY/Ergol).

    Les lettres simples (`a`..`z`) sont préfixées par `x:` afin que `ctrl+x:q` envoie bien
    Ctrl+Q sur AZERTY (et non Ctrl+A comme un keycode Linux brut `q`).
    """
    mapping = {
        "ctrl": "ctrl",
        "control": "ctrl",
        "alt": "alt",
        "altgr": "altgr",
        "shift": "shift",
        "super": "super",
        "meta": "super",
        "enter": "enter",
        "return": "enter",
        "esc": "esc",
        "escape": "esc",
        "tab": "tab",
        "backspace": "backspace",
        "delete": "delete",
        "space": "space",
        "up": "up",
        "down": "down",
        "left": "left",
        "right": "right",
        "home": "home",
        "end": "end",
        "pageup": "pageup",
        "pagedown": "pagedown",
        "/": "x:slash",
        "x:/": "x:slash",
        "slash": "x:slash",
    }
    low = key.strip().lower()
    if low in mapping:
        return mapping[low]
    if re.fullmatch(r"f([1-9]|1[0-2])", low):
        return low
    if len(low) == 1 and low.isalnum():
        return f"x:{low}"
    return low


_SCREEN_SIZE_CACHE: tuple[int, int] | None = None
_GEOM_RE = re.compile(r"Geometry:\s*\d+,\d+\s+(\d+)x(\d+)")


def get_screen_size() -> tuple[int, int]:
    """Récupère la résolution de l'écran principal via kscreen-doctor (avec cache)."""
    global _SCREEN_SIZE_CACHE
    if _SCREEN_SIZE_CACHE is not None:
        return _SCREEN_SIZE_CACHE
    try:
        out = subprocess.check_output(["kscreen-doctor", "-o"], text=True, timeout=2.0)
        m = _GEOM_RE.search(out)
        if m:
            _SCREEN_SIZE_CACHE = (int(m.group(1)), int(m.group(2)))
            return _SCREEN_SIZE_CACHE
    except Exception:
        pass
    _SCREEN_SIZE_CACHE = (1920, 1080)
    return _SCREEN_SIZE_CACHE


def _pixels_to_screen_ratio(x: int, y: int) -> tuple[float, float]:
    sw, sh = get_screen_size()
    return (min(max(x / max(sw, 1), 0.0), 1.0), min(max(y / max(sh, 1), 0.0), 1.0))


APP_ALIASES: dict[str, list[str]] = {
    "dolphin": ["dolphin"],
    "dolphine": ["dolphin"],
    "dauphin": ["dolphin"],
    "fichiers": ["dolphin"],
    "explorateur": ["dolphin"],
    "gestionnaire de fichiers": ["dolphin"],
    "brave": ["brave", "brave-browser"],
    "brève": ["brave", "brave-browser"],
    "breve": ["brave", "brave-browser"],
    "warrive": ["brave", "brave-browser"],
    "antigravity": ["antigravity"],
    "anti-gravity": ["antigravity"],
    "anti gravity": ["antigravity"],
    "navigateur": ["brave", "firefox", "chromium"],
    "firefox": ["firefox"],
    "obsidian": ["obsidian"],
    "obsidienne": ["obsidian"],
    "obsidien": ["obsidian"],
    "terminal": ["konsole", "kitty", "alacritty"],
    "konsole": ["konsole"],
    "console": ["konsole"],
    "kitty": ["kitty"],
    "paramètres": ["systemsettings"],
    "parametres": ["systemsettings"],
    "paramètre": ["systemsettings"],
    "réglages": ["systemsettings"],
    "reglages": ["systemsettings"],
    "settings": ["systemsettings"],
    "kdenlive": ["kdenlive"],
    "montage": ["kdenlive"],
    "discord": ["vesktop", "discord"],
    "discorde": ["vesktop", "discord"],
    "vesktop": ["vesktop"],
    "whatsapp": ["zapzap"],
    "zapzap": ["zapzap"],
    "kate": ["kate"],
    "okular": ["okular"],
    "spectacle": ["spectacle"],
    "code": ["code"],
    "vscode": ["code"],
    "libreoffice": ["libreoffice"],
    "vlc": ["vlc"],
}


def _resolve_app_canonical(name: str) -> str:
    raw = name.strip().lower().strip(".!?,;:'\"")
    if raw in APP_ALIASES:
        return APP_ALIASES[raw][0]
    close = difflib.get_close_matches(raw, list(APP_ALIASES.keys()), n=1, cutoff=0.72)
    if close:
        return APP_ALIASES[close[0]][0]
    return raw


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _run_kwin_script(js: str, prefix: str) -> bool:
    if not shutil.which("qdbus6"):
        return False
    plugin_name = f"da_{prefix}_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
            tmp.write(js)
            tmp_path = tmp.name
        try:
            res = subprocess.run(
                ["qdbus6", "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting.loadScript", tmp_path, plugin_name],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode != 0:
                return False
            subprocess.run(
                ["qdbus6", "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting.start"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                check=False,
            )
            subprocess.run(
                ["qdbus6", "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting.unloadScript", plugin_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                check=False,
            )
            return True
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    except Exception:
        return False


def list_kwin_windows() -> list[dict[str, Any]]:
    """Retourne les fenêtres réelles (classe, titre, active, minimisée) vues par KWin Wayland."""
    if not shutil.which("qdbus6") or not shutil.which("journalctl"):
        return []
    tag = f"DA_WIN_{uuid.uuid4().hex[:8]}:"
    js = (
        "const list = workspace.windowList()"
        ".filter(w => !w.desktopWindow && !w.dock && w.caption && (w.resourceClass || '') !== 'plasmashell')"
        ".map(w => ({cls: String(w.resourceClass || ''), cap: String(w.caption || ''), "
        "x: Math.round(w.frameGeometry.x), y: Math.round(w.frameGeometry.y), "
        "w: Math.round(w.frameGeometry.width), h: Math.round(w.frameGeometry.height), "
        "active: w === workspace.activeWindow, min: Boolean(w.minimized)}));\n"
        f'console.info("{tag}" + JSON.stringify(list));\n'
    )
    if not _run_kwin_script(js, "list"):
        return []
    try:
        out = subprocess.check_output(
            [
                "journalctl",
                "--user",
                "-u",
                "plasma-kwin_wayland",
                "-n",
                "25",
                "--no-pager",
                "-o",
                "cat",
            ],
            text=True,
            timeout=1.5,
        )
        for line in reversed(out.splitlines()):
            idx = line.find(tag)
            if idx != -1:
                return list(json.loads(line[idx + len(tag) :]))
    except Exception:
        pass
    return []


def _focus_kwin_window(target: str) -> bool:
    """Met au premier plan une fenêtre KDE Plasma 6 Wayland (matching sans tirets/espaces sur classe et titre)."""
    needle = _norm_alnum(target)
    if not needle:
        return False
    # Vérifier d'abord dans les fenêtres réellement ouvertes (évite les faux positifs)
    wins = list_kwin_windows()
    matched = any(
        needle in _norm_alnum(str(w.get("cls", ""))) or needle in _norm_alnum(str(w.get("cap", "")))
        for w in wins
    )
    if wins and not matched:
        return False

    js = (
        f'const needle = "{needle}";\n'
        "const norm = s => (s || '').toLowerCase().replace(/[^a-z0-9]/g, '');\n"
        "for (const w of workspace.windowList()) {\n"
        "  if (w.desktopWindow || w.dock) continue;\n"
        "  if (norm(w.resourceClass).includes(needle) || norm(w.caption).includes(needle)) {\n"
        "    if (w.minimized) w.minimized = false;\n"
        "    workspace.activeWindow = w;\n"
        "    if (typeof workspace.raiseWindow === 'function') workspace.raiseWindow(w);\n"
        "    break;\n"
        "  }\n"
        "}\n"
    )
    return _run_kwin_script(js, "focus")


def _active_kwin_center_ratio() -> tuple[float, float] | None:
    """Retourne les coordonnées normalisées (0..1) du centre de la fenêtre active KWin."""
    wins = list_kwin_windows()
    active = next((w for w in wins if w.get("active")), None)
    if active is None:
        return None
    cx = int(active.get("x", 0)) + int(active.get("w", 0)) // 2
    cy = int(active.get("y", 0)) + int(active.get("h", 0)) // 2
    if cx <= 0 and cy <= 0:
        return None
    return _pixels_to_screen_ratio(cx, cy)


def _minimize_kwin_window(target: str) -> bool:
    """Réduit/minimise proprement la fenêtre ciblée via KWin."""
    needle = _norm_alnum(target)
    if not needle:
        return False
    js = (
        f'const needle = "{needle}";\n'
        "const norm = s => (s || '').toLowerCase().replace(/[^a-z0-9]/g, '');\n"
        "const list = workspace.windowList().filter(w => !w.desktopWindow && !w.dock);\n"
        "let hit = list.find(w => w === workspace.activeWindow && (norm(w.resourceClass).includes(needle) || norm(w.caption).includes(needle)));\n"
        "if (!hit) hit = list.find(w => norm(w.resourceClass).includes(needle) || norm(w.caption).includes(needle));\n"
        "if (hit) hit.minimized = true;\n"
    )
    return _run_kwin_script(js, "minimize")


def _close_kwin_window(target: str) -> bool:
    """Ferme proprement la fenêtre ciblée via KWin closeWindow() (sans dépendre de Ctrl+Q)."""
    needle = _norm_alnum(target)
    if not needle:
        return False
    wins = list_kwin_windows()
    matched = any(
        needle in _norm_alnum(str(w.get("cls", ""))) or needle in _norm_alnum(str(w.get("cap", "")))
        for w in wins
    )
    if wins and not matched:
        return False

    js = (
        f'const needle = "{needle}";\n'
        "const norm = s => (s || '').toLowerCase().replace(/[^a-z0-9]/g, '');\n"
        "const list = workspace.windowList().filter(w => !w.desktopWindow && !w.dock);\n"
        "// Préférer la fenêtre active si elle correspond, sinon la première correspondance\n"
        "let hit = list.find(w => w === workspace.activeWindow && (norm(w.resourceClass).includes(needle) || norm(w.caption).includes(needle)));\n"
        "if (!hit) hit = list.find(w => norm(w.resourceClass).includes(needle) || norm(w.caption).includes(needle));\n"
        "if (hit) hit.closeWindow();\n"
    )
    return _run_kwin_script(js, "close")


def _launch_application(name: str) -> str:
    """Lance une application Linux/KDE par alias (avec fuzzy phonétique FR), binaire PATH ou .desktop."""
    raw = name.strip().lower().strip(".!?,;:'\"")
    canonical = _resolve_app_canonical(raw)
    candidates: list[str] = []
    for key in (raw, canonical):
        for c in APP_ALIASES.get(key, [key, key.replace(" ", "-")]):
            if c not in candidates:
                candidates.append(c)

    # 1) Binaire direct dans PATH
    for cand in candidates:
        exe = shutil.which(cand)
        if exe:
            subprocess.Popen(
                [exe],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return cand

    # 2) Recherche exacte puis fuzzy d'un .desktop correspondant
    desktop_dirs = [
        Path.home() / ".local/share/applications",
        Path("/usr/share/applications"),
        Path("/var/lib/flatpak/exports/share/applications"),
    ]
    desktop_map: dict[str, Path] = {}
    for d in desktop_dirs:
        if not d.exists():
            continue
        for f in d.glob("*.desktop"):
            desktop_map[f.stem.lower()] = f

    matched_path: Path | None = None
    for stem, fpath in desktop_map.items():
        if any(c == stem or c in stem for c in candidates):
            matched_path = fpath
            break
    if matched_path is None and desktop_map:
        close = difflib.get_close_matches(canonical, list(desktop_map.keys()), n=1, cutoff=0.72)
        if close:
            matched_path = desktop_map[close[0]]

    if matched_path is not None:
        if shutil.which("gtk-launch"):
            subprocess.Popen(
                ["gtk-launch", matched_path.stem],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return matched_path.stem
        if shutil.which("kioclient"):
            subprocess.Popen(
                ["kioclient", "exec", str(matched_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return matched_path.stem

    raise FileNotFoundError(f"Application introuvable sur Atlas: {name!r}")


def _detect_kde_xkb_layout() -> tuple[str, str]:
    """Détecte dynamiquement le layout/variant XKB actif dans KDE Plasma 6."""
    layout = "fr"
    variant = ""
    try:
        idx_str = subprocess.check_output(
            ["qdbus6", "org.kde.keyboard", "/Layouts", "org.kde.KeyboardLayouts.getLayout"],
            text=True,
            timeout=0.5,
        ).strip()
        idx = int(idx_str)
        kxkb = Path.home() / ".config/kxkbrc"
        if kxkb.exists():
            txt = kxkb.read_text(encoding="utf-8", errors="ignore")
            m_l = re.search(r"^LayoutList=(.*)$", txt, re.MULTILINE)
            m_v = re.search(r"^VariantList=(.*)$", txt, re.MULTILINE)
            layouts = [x.strip() for x in m_l.group(1).split(",")] if m_l else ["fr"]
            variants = [x.strip() for x in m_v.group(1).split(",")] if m_v else [""]
            if 0 <= idx < len(layouts) and layouts[idx]:
                layout = layouts[idx]
            if 0 <= idx < len(variants):
                variant = variants[idx]
    except Exception:
        pass
    return (layout, variant)


def _run_dotool(script: str) -> None:
    if not shutil.which("dotool"):
        raise RuntimeError("dotool introuvable sur le système")
    env = os.environ.copy()
    layout, variant = _detect_kde_xkb_layout()
    env.setdefault("DOTOOL_XKB_LAYOUT", layout)
    if variant:
        env.setdefault("DOTOOL_XKB_VARIANT", variant)
    subprocess.run(["dotool"], input=script, text=True, env=env, check=True)
