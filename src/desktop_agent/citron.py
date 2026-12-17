"""Client streaming SSE pour Citron (OpenAI-compatible) avec parseur JSONL incrémental.

Conçu pour exploiter le débit ~250-316 tok/s de Swift-Qwen4-35B-A3B sur Atlas :
- Prompt système compact et constant (préfixe KV-cache stable).
- Lecture SSE ligne à ligne avec séparation propre de `reasoning_content` / `<think>...</think>`.
- Émission immédiate de chaque action JSONL dès la fin de sa ligne (sans attendre fin de génération).
- Interruption immédiate (< 10 ms) sur KillSwitch.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Iterator, Protocol

import httpx

from desktop_agent.policy import KillSwitch
from desktop_agent.schema import Action, UISnapshot
from desktop_agent.vision import VisionFrame

SYSTEM_PROMPT = """Tu es un contrôleur de bureau Linux (KDE Plasma 6 Wayland) autonome, rapide et contextuel.
Tu reçois une instruction vocale (tolère les petites fautes phonétiques STT : "Dolphine" = "Dolphin", "obsidienne" = "Obsidian", "Warrive" = "Brave", "Anti-Gravity" = "antigravity", "Abercam" = "Aberkane", "Calyclès" = "Calliclès") ainsi que :
- `ACTIVE WINDOW` : la VRAIE fenêtre actuellement au premier plan (classe + titre exact, ex. "YouTube – Brave", "exports — Dolphin", "Obsidian")
- `OPEN WINDOWS` : les autres fenêtres ouvertes
- `UI ELEMENTS` : les éléments AT-SPI2 actuellement visibles devant l'utilisateur

RÈGLES DE CONTEXTE ET DE VITESSE (PAR ORDRE DE PRIORITÉ) :
1. REGARDE D'ABORD CE QUI EST DEVANT TOI (`ACTIVE WINDOW` + `UI ELEMENTS`) :
   - Si la demande concorde avec un élément déjà présent dans `UI ELEMENTS` de la fenêtre active, AGIS SUR CET ÉLÉMENT par son ID !
     Exemple : si `ACTIVE WINDOW` est Dolphin et que `UI ELEMENTS` contient `[9] item "Musique"` ou `[8] item "Téléchargements"`, et que l'utilisateur dit "va dans ma musique" ou "va dans mes téléchargements", clique sur `[9]` ou `[8]` (NE LANCE PAS Spotify !).
   - Dans Dolphin, un simple `click` sur un `item` de la barre latérale (Téléchargements, Musique, Documents, Bureau...) ouvre le dossier ; pour un dossier dans la vue principale, utilise `double_click`.
2. RESPECTE LE CONTEXTE DU SITE / DE L'APP DANS `ACTIVE WINDOW` :
   - Si `ACTIVE WINDOW` est **YouTube** ("YouTube" dans le titre) et que l'utilisateur dit "sur la barre de recherche, cherche X" ou "cherche X" :
     NE FAIS JAMAIS `ctrl+l` (qui est la barre d'adresse du navigateur !).
     Utilise la recherche interne YouTube : `{"op":"key","keys":["/"]}` -> `{"op":"wait","amount":150}` -> `{"op":"type","text":"X"}` -> `{"op":"key","keys":["enter"]}` -> `{"op":"done"}` (ou directement `{"op":"open_url","target":"https://www.youtube.com/results?search_query=..."}` + `done`).
   - Sur un autre site web ou une app sans `UI ELEMENTS` où l'utilisateur vise un champ/élément précis de la page ("sur la barre de recherche", "clique sur la vidéo X", "ouvre la note devant moi") : émets `{"op":"need_vision","reason":"voir l'élément dans la fenêtre active"}` au lieu de deviner à l'aveugle !
   - Dans **Obsidian** : si la note est visible dans `UI ELEMENTS`, clique son ID. Sinon (arbre UI vide), si l'utilisateur demande une note précise par son titre, utilise `hotkey ["ctrl","o"]` -> `wait(150)` -> `type` avec seulement **2-3 mots-clés courts et sûrs** (ex. "vision justice" au lieu d'un long titre potentiellement écorché par le STT, pour que la recherche floue d'Obsidian matche !) -> `wait(150)` -> `key ["enter"]` -> `done` — ou `need_vision` si l'utilisateur parle d'une note visible devant lui.
3. NAVIGATION ENTRE FENÊTRES & RACCOURCIS CLAVIER :
   - Basculer sur une fenêtre existante de `OPEN WINDOWS` : `{"op":"focus_app","target":"..."}` (classe ou mot du titre). Si elle est DÉJÀ `ACTIVE WINDOW`, ne refais pas `focus_app`.
   - Fermer une app/fenêtre ("ferme Brave", "ferme Obsidian", "ferme Dolphin") : `{"op":"close_app","target":"..."}` puis `{"op":"done"}`.
   - Réduire / minimiser une fenêtre ("réduis le terminal", "minimise Brave") : `{"op":"minimize_app","target":"..."}` puis `{"op":"done"}`.
   - Raccourcis rapides : nouvel onglet `["ctrl","t"]`, fermer onglet `["ctrl","w"]`, tout sélectionner `["ctrl","a"]`, rechercher `["ctrl","f"]`, onglet suivant `["ctrl","tab"]`.
   - Prendre une note contextuelle Obsidian sur la vidéo/page en cours : `{"op":"take_note","text":"remarque de l'utilisateur","target":"titre optionnel"}` + `done`.
   - Mettre en file Hermès (ingestion réel/vidéo ou événement agenda Radicale) : `{"op":"queue_hermes","target":"ingest_media|calendar_event","text":"..."}` + `done`.
4. Enchaîne jusqu'à 5 actions sûres dans le MÊME tour et termine TOUJOURS par `{"op":"done","reason":"..."}` quand c'est accompli.

FORMAT STRICT : uniquement des lignes JSON valides (JSONL : 1 objet par ligne, aucun texte autour, aucun ```).
Actions autorisées : click (id), double_click (id), focus_app, minimize_app, close_app, open_app, open_url, hotkey, key, type, scroll (direction, amount), wait (amount ms), take_note, queue_hermes, need_vision, ask, done."""


VISION_SYSTEM_PROMPT = """Tu es un contrôleur de bureau Linux (KDE Wayland) en mode vision (1 capture d'écran).
Tu reçois une instruction vocale (tolère les petites fautes STT FR) et UNE image de l'écran.

STRATÉGIE :
1. Privilégie les raccourcis clavier quand ils sont plus rapides (ctrl+t, ctrl+l, ctrl+f, space, enter, flèches), et clique aux coordonnées normalisées (x, y sur 0..1000 depuis le coin haut-gauche) pour les éléments visuels (ex. une miniature vidéo YouTube, un bouton).
2. Ne réponds PAS par `ask` si une action raisonnable est visible à l'écran (ex. pour "mets une vidéo au hasard", clique directement sur une miniature vidéo visible !).
3. Termine par {"op":"done","reason":"..."} dès que la demande est accomplie.

FORMAT STRICT : uniquement des lignes JSON valides (JSONL : 1 objet par ligne, aucun texte autour, aucun ```).
Actions autorisées : click (x,y), double_click (x,y), hotkey, key, type, scroll, focus_app, open_app, open_url, wait, ask, done."""


@dataclass
class StreamMetrics:
    ttft_ms: float | None = None
    first_action_ms: float | None = None
    total_ms: float = 0.0
    think_chars: int = 0
    content_chars: int = 0
    actions_emitted: int = 0
    parse_errors: int = 0
    think_text: str = ""
    raw_content: str = ""
    aborted: bool = False


class LLMBackend(Protocol):
    def stream_actions(
        self,
        instruction: str,
        snapshot: UISnapshot,
        *,
        history: list[str] | None = None,
        kill_switch: KillSwitch | None = None,
        metrics: StreamMetrics | None = None,
    ) -> Iterator[Action]: ...

    def stream_vision_actions(
        self,
        instruction: str,
        frame: VisionFrame,
        *,
        history: list[str] | None = None,
        kill_switch: KillSwitch | None = None,
        metrics: StreamMetrics | None = None,
    ) -> Iterator[Action]: ...


class CitronClient:
    """Client HTTP keep-alive streaming SSE vers Citron sur Atlas."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11435/v1",
        model: str = "qwen4-35b-a3b",
        reasoning_effort: str = "high",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_s, connect=5.0),
            headers={"Content-Type": "application/json"},
        )

    def close(self) -> None:
        self._client.close()

    def build_messages(
        self,
        instruction: str,
        snapshot: UISnapshot,
        *,
        history: list[str] | None = None,
    ) -> list[dict[str, object]]:
        parts = [f"INSTRUCTION: {instruction}"]
        if history:
            parts.append("HISTORIQUE DES ÉTAPES DÉJÀ FAITES:\n" + "\n".join(f"- {h}" for h in history[-6:]))
        parts.append(f"UI:\n{snapshot.render_text()}")
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)},
        ]

    def build_vision_messages(
        self,
        instruction: str,
        frame: VisionFrame,
        *,
        history: list[str] | None = None,
    ) -> list[dict[str, object]]:
        """Construit une requête Citron T11 contenant STRICTEMENT 1 image (contexte glissant)."""
        parts = [f"INSTRUCTION: {instruction}", f"IMAGE: {frame.orig_w}x{frame.orig_h} ({frame.mode})"]
        if history:
            parts.append("HISTORIQUE DES ÉTAPES DÉJÀ FAITES:\n" + "\n".join(f"- {h}" for h in history[-6:]))
        return [
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "\n\n".join(parts)},
                    {"type": "image_url", "image_url": {"url": frame.data_uri}},
                ],
            },
        ]

    def stream_actions(
        self,
        instruction: str,
        snapshot: UISnapshot,
        *,
        history: list[str] | None = None,
        kill_switch: KillSwitch | None = None,
        metrics: StreamMetrics | None = None,
    ) -> Iterator[Action]:
        messages = self.build_messages(instruction, snapshot, history=history)
        yield from self._stream_messages(messages, kill_switch=kill_switch, metrics=metrics)

    def stream_vision_actions(
        self,
        instruction: str,
        frame: VisionFrame,
        *,
        history: list[str] | None = None,
        kill_switch: KillSwitch | None = None,
        metrics: StreamMetrics | None = None,
    ) -> Iterator[Action]:
        messages = self.build_vision_messages(instruction, frame, history=history)
        yield from self._stream_messages(messages, kill_switch=kill_switch, metrics=metrics)

    def _stream_messages(
        self,
        messages: list[dict[str, object]],
        *,
        kill_switch: KillSwitch | None = None,
        metrics: StreamMetrics | None = None,
    ) -> Iterator[Action]:
        stats = metrics if metrics is not None else StreamMetrics()
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        parser = IncrementalJSONLActionParser()
        t0 = time.perf_counter()

        with self._client.stream("POST", "/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                if kill_switch is not None and kill_switch.triggered:
                    stats.aborted = True
                    break
                if not raw_line:
                    continue
                if raw_line.startswith(":"):
                    continue
                if raw_line.startswith("data: "):
                    data_str = raw_line[6:].strip()
                else:
                    continue
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                reasoning_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                content_piece = delta.get("content") or ""

                if (reasoning_piece or content_piece) and stats.ttft_ms is None:
                    stats.ttft_ms = (time.perf_counter() - t0) * 1000.0

                if reasoning_piece:
                    stats.think_chars += len(reasoning_piece)
                    stats.think_text += reasoning_piece

                if content_piece:
                    stats.raw_content += content_piece
                    for action in parser.feed(content_piece):
                        if stats.first_action_ms is None:
                            stats.first_action_ms = (time.perf_counter() - t0) * 1000.0
                        stats.actions_emitted += 1
                        yield action

        if not stats.aborted:
            for action in parser.flush():
                if stats.first_action_ms is None:
                    stats.first_action_ms = (time.perf_counter() - t0) * 1000.0
                stats.actions_emitted += 1
                yield action

        stats.think_chars += parser.inline_think_chars
        if parser.inline_think_text:
            stats.think_text += parser.inline_think_text
        stats.content_chars = len(stats.raw_content)
        stats.parse_errors = parser.parse_errors
        stats.total_ms = (time.perf_counter() - t0) * 1000.0


class IncrementalJSONLActionParser:
    """Parse les actions JSONL au fil du flux SSE en filtrant `<think>...</think>`."""

    def __init__(self) -> None:
        self._buf: str = ""
        self._in_think: bool = False
        self.inline_think_chars: int = 0
        self.inline_think_text: str = ""
        self.parse_errors: int = 0

    def feed(self, chunk: str) -> list[Action]:
        self._buf += chunk
        actions: list[Action] = []

        while True:
            if self._in_think:
                end_idx = self._buf.find("</think>")
                if end_idx == -1:
                    # Garder les 7 derniers chars au cas où </think> serait coupé entre 2 chunks
                    if len(self._buf) > 7:
                        consumed = self._buf[:-7]
                        self.inline_think_chars += len(consumed)
                        self.inline_think_text += consumed
                        self._buf = self._buf[-7:]
                    break
                consumed = self._buf[:end_idx]
                self.inline_think_chars += len(consumed)
                self.inline_think_text += consumed
                self._buf = self._buf[end_idx + len("</think>") :]
                self._in_think = False
                continue

            think_idx = self._buf.find("<think>")
            nl_idx = self._buf.find("\n")

            if think_idx != -1 and (nl_idx == -1 or think_idx < nl_idx):
                before = self._buf[:think_idx].strip()
                if before:
                    act = self._parse_line(before)
                    if act is not None:
                        actions.append(act)
                self._buf = self._buf[think_idx + len("<think>") :]
                self._in_think = True
                continue

            if nl_idx == -1:
                break

            line = self._buf[:nl_idx]
            self._buf = self._buf[nl_idx + 1 :]
            act = self._parse_line(line)
            if act is not None:
                actions.append(act)

        return actions

    def flush(self) -> list[Action]:
        if self._in_think:
            self.inline_think_chars += len(self._buf)
            self.inline_think_text += self._buf
            self._buf = ""
            return []
        rest = self._buf.strip()
        self._buf = ""
        if not rest:
            return []
        act = self._parse_line(rest)
        return [act] if act is not None else []

    def _parse_line(self, line: str) -> Action | None:
        s = line.strip()
        if not s or s.startswith("```"):
            return None
        # Extraire l'objet JSON si jamais un préfixe parasite s'est glissé
        start = s.find("{")
        end = s.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            obj = json.loads(s[start : end + 1])
            if not isinstance(obj, dict) or "op" not in obj:
                return None
            return Action.from_dict(obj)
        except Exception:
            self.parse_errors += 1
            return None
