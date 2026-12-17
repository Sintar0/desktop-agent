"""Garde-fous codés en dur (indépendants du prompt LLM).

- Mode `dry-run` par défaut.
- Matrice d'approbation hardcodée (SAFE / CONFIRM / DENY).
- Scoping par fenêtre/app optionnel (fail-closed si configuré).
- Kill-switch immédiat (< 1 ms en mémoire, prêt à être branché sur evdev Esc x2).
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field

from desktop_agent.schema import Action, ActionOp, PolicyDecision, RiskLevel, UISnapshot

TERMINAL_APPS: set[str] = {
    "konsole",
    "kitty",
    "alacritty",
    "wezterm",
    "ghostty",
    "foot",
    "xterm",
    "gnome-terminal",
    "tilix",
}

SENSITIVE_LABEL_RE = re.compile(
    r"\b("
    r"envoyer|send|publier|post|publish|supprimer|delete|remove|effacer|"
    r"corbeille|trash|vider|empty|payer|pay|acheter|buy|commander|order|"
    r"transf[eé]rer|transfer|virement|valider le paiement|ex[eé]cuter|run|"
    r"formater|format|[eé]teindre|red[eé]marrer|shutdown|reboot|d[eé]connecter|logout"
    r")\b",
    re.IGNORECASE,
)

CONFIRM_HOTKEYS: set[tuple[str, ...]] = {
    ("delete",),
    ("shift", "delete"),
    ("alt", "f4"),
    ("ctrl", "enter"),
    ("ctrl", "return"),
}

DENY_HOTKEYS: set[tuple[str, ...]] = {
    ("ctrl", "alt", "delete"),
    ("ctrl", "alt", "del"),
}


class KillSwitch:
    """Arrêt d'urgence thread-safe coupant le flux SSE et la file d'actions."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason: str = ""

    def trigger(self, reason: str = "user_kill_switch") -> None:
        self._reason = reason
        self._event.set()

    def reset(self) -> None:
        self._reason = ""
        self._event.clear()

    @property
    def triggered(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        return self._reason


@dataclass
class PolicyConfig:
    dry_run: bool = True
    allowed_apps: set[str] | None = None
    allow_confirm_interactive: bool = False


class PolicyEngine:
    """Évalue chaque action avant exécution selon la matrice codée en dur."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()

    def evaluate(self, action: Action, snapshot: UISnapshot | None = None) -> PolicyDecision:
        # Actions purement informatives ou terminales
        if action.op in (ActionOp.DONE, ActionOp.ASK, ActionOp.WAIT, ActionOp.NEED_VISION):
            return PolicyDecision(RiskLevel.SAFE, True, "no_side_effect")

        # Scoping par application (confidentialité / fail-closed)
        if self.config.allowed_apps is not None and snapshot is not None:
            app_low = snapshot.app.lower()
            allowed_low = {a.lower() for a in self.config.allowed_apps}
            if not any(a in app_low for a in allowed_low):
                return PolicyDecision(
                    RiskLevel.DENY,
                    False,
                    f"app '{snapshot.app}' hors périmètre autorisé ({sorted(self.config.allowed_apps)})",
                )

        # Ouverture d'URL : http/https uniquement
        if action.op == ActionOp.OPEN_URL:
            url = (action.target or "").strip()
            if not url.startswith(("http://", "https://")):
                return PolicyDecision(RiskLevel.DENY, False, f"schéma URL refusé: {url!r}")
            return PolicyDecision(RiskLevel.SAFE, True, "open_http_url")

        # Raccourcis clavier sensibles
        if action.op in (ActionOp.HOTKEY, ActionOp.KEY):
            norm = tuple(sorted(k.strip().lower() for k in action.keys))
            for denied in DENY_HOTKEYS:
                if norm == tuple(sorted(denied)):
                    return PolicyDecision(RiskLevel.DENY, False, f"raccourci interdit: {'+'.join(action.keys)}")
            for confirm_combo in CONFIRM_HOTKEYS:
                if norm == tuple(sorted(confirm_combo)):
                    return PolicyDecision(
                        RiskLevel.CONFIRM,
                        False,
                        f"raccourci potentiellement destructif/irréversible: {'+'.join(action.keys)}",
                        requires_confirmation=True,
                    )
            return PolicyDecision(RiskLevel.SAFE, True, "safe_hotkey")

        # Saisie clavier : interdit dans les champs mot de passe, confirmation dans un terminal
        if action.op == ActionOp.TYPE:
            if snapshot is not None:
                if _is_terminal(snapshot.app):
                    return PolicyDecision(
                        RiskLevel.CONFIRM,
                        False,
                        f"saisie dans un terminal ({snapshot.app}) soumise à confirmation",
                        requires_confirmation=True,
                    )
                for el in snapshot.elements:
                    if el.is_password and "focused" in el.states:
                        return PolicyDecision(
                            RiskLevel.DENY,
                            False,
                            "saisie dans un champ mot de passe bloquée par la policy",
                        )
            return PolicyDecision(RiskLevel.SAFE, True, "safe_type")

        # Clic sur un élément UI par ID (Tier 1) ou coordonnées normalisées (Tier 2 vision uniquement)
        if action.op in (ActionOp.CLICK, ActionOp.DOUBLE_CLICK):
            if action.id is None:
                if (
                    snapshot is not None
                    and snapshot.source == "vision"
                    and action.x is not None
                    and action.y is not None
                    and 0 <= action.x <= 1000
                    and 0 <= action.y <= 1000
                ):
                    if SENSITIVE_LABEL_RE.search(action.reason):
                        return PolicyDecision(
                            RiskLevel.CONFIRM,
                            False,
                            f"clic vision potentiellement sensible ({action.reason})",
                            requires_confirmation=True,
                        )
                    return PolicyDecision(
                        RiskLevel.SAFE,
                        True,
                        f"safe_vision_click:({action.x},{action.y})",
                    )
                return PolicyDecision(RiskLevel.DENY, False, "clic sans ID d'élément refusé en Tier 1")
            el = snapshot.by_id(action.id) if snapshot is not None else None
            if el is None:
                return PolicyDecision(
                    RiskLevel.DENY,
                    False,
                    f"élément [{action.id}] inexistant dans le snapshot courant",
                )
            if el.is_password:
                return PolicyDecision(
                    RiskLevel.DENY,
                    False,
                    f"interaction avec le champ mot de passe [{el.id}] refusée",
                )
            if SENSITIVE_LABEL_RE.search(el.name):
                return PolicyDecision(
                    RiskLevel.CONFIRM,
                    False,
                    f"action sensible détectée sur [{el.id}] \"{el.name}\"",
                    requires_confirmation=True,
                )
            return PolicyDecision(RiskLevel.SAFE, True, f"safe_click:[{el.id}]")

        # Actions contextuelles Jalon 4 : prise de note Obsidian sûre ; écriture agenda soumise à confirmation
        if action.op == ActionOp.TAKE_NOTE:
            return PolicyDecision(RiskLevel.SAFE, True, "safe_contextual_note")

        if action.op == ActionOp.QUEUE_HERMES:
            kind = (action.target or "").strip().lower()
            if kind == "calendar_event":
                return PolicyDecision(
                    RiskLevel.CONFIRM,
                    False,
                    "création d'événement agenda Radicale soumise à confirmation humaine",
                    requires_confirmation=True,
                )
            return PolicyDecision(RiskLevel.SAFE, True, f"safe_queue_hermes:{kind or 'default'}")

        # Scroll, focus, minimize, open_app, close_app (primitives KWin natives)
        if action.op in (ActionOp.SCROLL, ActionOp.FOCUS_APP, ActionOp.MINIMIZE_APP, ActionOp.OPEN_APP, ActionOp.CLOSE_APP):
            return PolicyDecision(RiskLevel.SAFE, True, f"safe_{action.op.value}")

        return PolicyDecision(
            RiskLevel.CONFIRM,
            False,
            f"opération non classée: {action.op.value}",
            requires_confirmation=True,
        )


def _is_terminal(app_name: str) -> bool:
    low = app_name.strip().lower()
    return any(t in low for t in TERMINAL_APPS)
