"""Tier 0 : raccourcis locaux déterministes (0 appel LLM, < 5 ms).

Court-circuite les commandes simples et univoques (scroll, undo, find, navigation
navigateur, ouverture d'URL et lancement d'application) avant d'interroger Citron.
"""

from __future__ import annotations

import re

from desktop_agent.schema import Action, ActionOp, UISnapshot

KNOWN_BROWSERS: set[str] = {
    "brave",
    "brave-browser",
    "brave-browser.desktop",
    "firefox",
    "firefox-esr",
    "chromium",
    "google-chrome",
    "vivaldi",
    "zen",
    "zen-browser",
    "librewolf",
}

# Mots UI qui indiquent un élément DANS la fenêtre active (ne pas traiter comme un nom d'app)
UI_NOUN_PREFIXES: tuple[str, ...] = (
    "l'",
    "le ",
    "la ",
    "les ",
    "un ",
    "une ",
    "des ",
    "mon ",
    "ma ",
    "mes ",
    "ce ",
    "cet ",
    "cette ",
    "the ",
    "a ",
    "an ",
    "this ",
    "my ",
)

UI_KEYWORDS: set[str] = {
    "recherche",
    "menu",
    "onglet",
    "corbeille",
    "dossier",
    "fichier",
    "lien",
    "fenêtre",
    "fenetre",
    "page",
    "vidéo",
    "video",
    "image",
    "document",
    "notification",
    "notifications",
    "panneau",
    "barre",
}

_URL_RE = re.compile(r"^(?:ouvre|open|va sur|go to)\s+(https?://\S+)\s*$", re.IGNORECASE)
_NOTE_RE = re.compile(
    r"^(?:prends?\s+une\s+note(?:\s+sur\s+(?:cette\s+vid[eé]o|ce\s+r[eé]el|cette\s+page))?|"
    r"note\s+(?:[çc]a|sur\s+(?:cette\s+vid[eé]o|ce\s+r[eé]el))|"
    r"ajoute\s+une\s+note(?:\s+sur\s+(?:cette\s+vid[eé]o|ce\s+r[eé]el))?)\s*[:,]?\s*(.+?)\s*$",
    re.IGNORECASE,
)
_INGEST_RE = re.compile(
    r"^(?:ing[eè]re|enregistre|sauvegarde)\s+(?:ce\s+r[eé]el|cette\s+vid[eé]o|ce\s+short)\b(.*)$",
    re.IGNORECASE,
)
_AGENDA_RE = re.compile(
    r"^(?:ajoute|cr[eé]e|mets?|note)\s+(?:dans|sur|[àa])\s+(?:mon\s+)?(?:agenda|calendrier)\s*[:,]?\s*(.+?)\s*$",
    re.IGNORECASE,
)
_APP_RE = re.compile(
    r"^(?:ouvre|ouvrir|lance|lancer|démarre|demarre|open|launch|start)\s+(.+?)\s*$",
    re.IGNORECASE,
)


def _is_browser(app_name: str) -> bool:
    low = app_name.strip().lower()
    return any(b in low for b in KNOWN_BROWSERS)


def match_instant_shortcut(instruction: str, snapshot: UISnapshot | None = None) -> list[Action] | None:
    """Retourne une liste d'actions Tier 0 si l'instruction est triviale et univoque."""
    text = " ".join(instruction.strip().split())
    low = text.lower().rstrip(".!?,;: ")
    app = snapshot.app if snapshot else ""

    # 1) Ouverture d'URL directe
    m_url = _URL_RE.match(text)
    if m_url:
        return [Action(op=ActionOp.OPEN_URL, target=m_url.group(1), reason="tier0:open_url")]

    # 1b) Actions contextuelles Jalon 4 (prise de note Obsidian, ingestion média, agenda Radicale)
    m_note = _NOTE_RE.match(text)
    if m_note and m_note.group(1).strip():
        return [Action(op=ActionOp.TAKE_NOTE, text=m_note.group(1).strip(), reason="tier0:take_note")]

    m_ingest = _INGEST_RE.match(text)
    if m_ingest:
        extra = m_ingest.group(1).strip(" .:,")
        return [
            Action(
                op=ActionOp.QUEUE_HERMES,
                target="ingest_media",
                text=extra or text,
                reason="tier0:ingest_media",
            )
        ]

    m_agenda = _AGENDA_RE.match(text)
    if m_agenda and m_agenda.group(1).strip():
        return [
            Action(
                op=ActionOp.QUEUE_HERMES,
                target="calendar_event",
                text=m_agenda.group(1).strip(),
                reason="tier0:calendar_event",
            )
        ]

    # 2) Scroll (formulations naturelles FR/EN + fautes STT courantes)
    if low in (
        "descends",
        "descend",
        "descends un peu",
        "descend un peu",
        "scroll",
        "scrolle",
        "scroll down",
        "scroll en bas",
        "scroll vers le bas",
        "scroll un peu",
        "scroll un petit peu",
        "scrolle un peu",
        "défile vers le bas",
        "plus bas",
    ):
        return [Action(op=ActionOp.SCROLL, direction="down", amount=6, reason="tier0:scroll_down")]
    if low in (
        "monte",
        "remonte",
        "monte un peu",
        "remonte un peu",
        "scroll up",
        "scroll en haut",
        "scroll vers le haut",
        "défile vers le haut",
        "plus haut",
    ):
        return [Action(op=ActionOp.SCROLL, direction="up", amount=6, reason="tier0:scroll_up")]

    # 3) Raccourcis universels non destructifs
    if low in ("annule", "undo", "annuler"):
        return [Action(op=ActionOp.HOTKEY, keys=["ctrl", "z"], reason="tier0:undo")]
    if low in ("recherche", "rechercher", "find", "ctrl f", "ouvre la recherche"):
        return [Action(op=ActionOp.HOTKEY, keys=["ctrl", "f"], reason="tier0:find")]
    if low in ("copie", "copier", "copy"):
        return [Action(op=ActionOp.HOTKEY, keys=["ctrl", "c"], reason="tier0:copy")]

    # 4) Raccourcis spécifiques navigateur (uniquement si un navigateur est actif)
    if _is_browser(app):
        if low in ("nouvel onglet", "new tab", "ouvre un onglet"):
            return [Action(op=ActionOp.HOTKEY, keys=["ctrl", "t"], reason="tier0:new_tab")]
        if low in ("recharge", "rafraîchis", "rafraichis", "reload", "refresh"):
            return [Action(op=ActionOp.HOTKEY, keys=["ctrl", "r"], reason="tier0:reload")]
        if low in ("page précédente", "précédent", "back", "retour"):
            return [Action(op=ActionOp.HOTKEY, keys=["alt", "left"], reason="tier0:back")]
        if low in ("page suivante", "suivant", "forward"):
            return [Action(op=ActionOp.HOTKEY, keys=["alt", "right"], reason="tier0:forward")]
        if low in ("barre d'adresse", "barre adresse", "address bar"):
            return [Action(op=ActionOp.HOTKEY, keys=["ctrl", "l"], reason="tier0:address_bar")]

    # 5) Lancement direct d'une application (ex. "Ouvre Dolphin", "Lance Obsidian")
    m_app = _APP_RE.match(low)
    if m_app:
        candidate = m_app.group(1).strip(" .!?,;:'\"")
        # Exclure les phrases longues/composées ("ouvre dolphin et va dans téléchargements")
        words = candidate.split()
        if (
            1 <= len(words) <= 3
            and " et " not in f" {candidate} "
            and " and " not in f" {candidate} "
            and not candidate.startswith(UI_NOUN_PREFIXES)
            and words[0] not in UI_KEYWORDS
            and not candidate.startswith(("http://", "https://", "/"))
        ):
            return [Action(op=ActionOp.OPEN_APP, target=candidate, reason=f"tier0:open_app:{candidate}")]

    return None
