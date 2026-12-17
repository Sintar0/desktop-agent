"""Jalon 4 : actions contextuelles à la volée (URL navigateur, notes Obsidian, file Hermès).

Conçu pour tourner en arrière-plan sans jamais bloquer le pilotage vocal :
- Capture l'URL active du navigateur en ~150 ms sans screenshot (Ctrl+L -> Ctrl+C -> wl-paste -> Esc),
  en restaurant le presse-papiers précédent.
- Enrichit les vidéos YouTube/Reels (titre KWin + yt-dlp optionnel) et génère une note Markdown
  propre via Citron dans `La toile/` (ou `La toile/Réels/`), en respectant les conventions du vault
  (frontmatter minimaliste, interdiction stricte d'écrire dans le Journal).
- File d'attente locale (`~/.cache/desktop-agent/pending_hermes.jsonl`) pour les workflows Hermès
  (ingestion Reels/YouTube, agenda Radicale) lorsque le serveur Hermès est hors ligne.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable

import httpx

from desktop_agent.linux_atspi import _run_dotool, list_kwin_windows

DEFAULT_VAULT_ROOT = Path(os.environ.get("DESKTOP_AGENT_VAULT", str(Path.home() / "Obsidian")))
PENDING_HERMES_FILE = Path.home() / ".cache/desktop-agent/pending_hermes.jsonl"
BROWSER_CLASSES = ("brave", "firefox", "chromium", "chrome", "vivaldi", "zen", "librewolf")
SACRED_FOLDERS = ("journal des profondeurs", "journal archive")

NOTE_SYSTEM_PROMPT = """Tu es un assistant de prise de notes Obsidian concis, fidèle et structuré.
À partir du contexte actif (fenêtre, URL, métadonnées éventuelles) et de la note vocale de l'utilisateur, produis UNE fiche Markdown propre en français.

RÈGLES STRICTES :
1. Réponds en JSON valide avec exactement deux clés :
   {"title": "Titre court et clair (sans caractères / : * ? \" < > |)", "body": "Contenu Markdown complet SANS frontmatter YAML et SANS titre H1"}
2. Dans `body`, utilise des sections simples :
   - `## Source` (URL + chaîne/contexte si connus)
   - `## Points clés` (2 à 5 puces concises issues du contexte et de la remarque)
   - `## Note d'Ilyes` (reprise fidèle et clarifiée de ce que l'utilisateur a dicté)
3. N'invente AUCUN fait absent du contexte ou des métadonnées. Pas de blabla, pas de micro-tags."""


@dataclass(slots=True)
class ActiveMediaContext:
    app: str
    window_title: str
    url: str | None
    kind: str  # "youtube" | "instagram_reel" | "tiktok" | "web" | "desktop"
    captured_ms: float = 0.0


@dataclass(slots=True)
class NoteCreationResult:
    path: Path
    title: str
    context: ActiveMediaContext
    elapsed_ms: float
    used_ytdlp: bool = False


def classify_url(url: str | None) -> str:
    if not url:
        return "desktop"
    low = url.lower()
    if "youtube.com/" in low or "youtu.be/" in low:
        return "youtube"
    if "instagram.com/reel" in low or "instagram.com/p/" in low:
        return "instagram_reel"
    if "tiktok.com/" in low:
        return "tiktok"
    if low.startswith(("http://", "https://")):
        return "web"
    return "desktop"


def capture_active_browser_context(*, grab_url: bool = True) -> ActiveMediaContext:
    """Identifie la fenêtre active KWin et extrait l'URL du navigateur sans screenshot."""
    t0 = time.perf_counter()
    wins = list_kwin_windows()
    active = next((w for w in wins if w.get("active")), None)
    app = str(active.get("cls", "unknown")) if active else "unknown"
    title = str(active.get("cap", "")) if active else ""
    url: str | None = None

    is_browser = any(b in app.lower() for b in BROWSER_CLASSES)
    if grab_url and is_browser:
        url = _grab_browser_url_via_clipboard()

    elapsed = (time.perf_counter() - t0) * 1000.0
    return ActiveMediaContext(
        app=app,
        window_title=title,
        url=url,
        kind=classify_url(url),
        captured_ms=elapsed,
    )


def _grab_browser_url_via_clipboard() -> str | None:
    """Copie l'URL de la barre d'adresse via Ctrl+L -> Ctrl+C -> wl-paste -> Esc et restaure le presse-papiers."""
    if not shutil.which("wl-paste") or not shutil.which("dotool"):
        return None

    prev_clip: str | None = None
    try:
        prev = subprocess.run(["wl-paste", "--no-newline"], capture_output=True, text=True, timeout=0.6, check=False)
        if prev.returncode == 0:
            prev_clip = prev.stdout
    except Exception:
        pass

    try:
        _run_dotool("key ctrl+x:l\n")
        time.sleep(0.07)
        _run_dotool("key ctrl+x:c\n")
        time.sleep(0.07)
        _run_dotool("key esc\n")
        got = subprocess.run(["wl-paste", "--no-newline"], capture_output=True, text=True, timeout=0.6, check=False)
        candidate = got.stdout.strip() if got.returncode == 0 else ""
        if candidate.startswith(("http://", "https://")):
            return candidate
        return None
    except Exception:
        return None
    finally:
        if prev_clip is not None and shutil.which("wl-copy"):
            try:
                subprocess.run(["wl-copy", "--", prev_clip], timeout=0.6, check=False)
            except Exception:
                pass


def fetch_ytdlp_metadata(url: str, *, timeout_s: float = 8.0) -> dict[str, str] | None:
    """Récupère les métadonnées légères (titre, chaîne, durée, description) sans télécharger la vidéo."""
    if not shutil.which("yt-dlp"):
        return None
    try:
        proc = subprocess.run(
            ["yt-dlp", "--dump-single-json", "--no-playlist", "--skip-download", "--no-warnings", url],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        data = json.loads(proc.stdout)
        return {
            "title": str(data.get("title") or "").strip(),
            "uploader": str(data.get("uploader") or data.get("channel") or "").strip(),
            "duration": str(data.get("duration_string") or "").strip(),
            "description": str(data.get("description") or "").strip()[:600],
        }
    except Exception:
        return None


class ContextualNoteWriter:
    """Crée des notes contextuelles Obsidian en arrière-plan via Citron."""

    def __init__(
        self,
        *,
        vault_root: Path | str = DEFAULT_VAULT_ROOT,
        citron_url: str = "http://127.0.0.1:11435/v1",
        citron_model: str = "qwen4-35b-a3b",
        enable_ytdlp: bool = True,
    ) -> None:
        self.vault_root = Path(vault_root)
        self.citron_url = citron_url.rstrip("/")
        self.citron_model = citron_model
        self.enable_ytdlp = enable_ytdlp

    def create_note(
        self,
        comment: str,
        *,
        context: ActiveMediaContext | None = None,
        title_hint: str | None = None,
        dry_run: bool = False,
    ) -> NoteCreationResult:
        t0 = time.perf_counter()
        ctx = context if context is not None else capture_active_browser_context(grab_url=not dry_run)

        meta: dict[str, str] | None = None
        if self.enable_ytdlp and ctx.url and ctx.kind in ("youtube", "instagram_reel", "tiktok"):
            meta = fetch_ytdlp_metadata(ctx.url)

        title, body = self._synthesize_with_citron(comment, ctx, meta, title_hint=title_hint)
        if ctx.kind == "instagram_reel" and not title.lower().startswith("réel -"):
            title = f"Réel - {title}"

        target_dir = self._select_target_dir(ctx)
        out_path = _unique_note_path(target_dir, title)
        _assert_not_sacred(out_path)

        content = _render_markdown_note(title=title, body=body)
        if not dry_run:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(content, encoding="utf-8")
            _notify("Desktop Agent — Note enregistrée", f"{out_path.relative_to(self.vault_root)}")

        elapsed = (time.perf_counter() - t0) * 1000.0
        return NoteCreationResult(
            path=out_path,
            title=title,
            context=ctx,
            elapsed_ms=elapsed,
            used_ytdlp=meta is not None,
        )

    def create_note_async(
        self,
        comment: str,
        *,
        context: ActiveMediaContext,
        title_hint: str | None = None,
        dry_run: bool = False,
        on_done: Callable[[NoteCreationResult], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ) -> threading.Thread:
        """Lance l'enrichissement + rédaction Citron en arrière-plan sans bloquer la voix."""

        def _worker() -> None:
            try:
                res = self.create_note(comment, context=context, title_hint=title_hint, dry_run=dry_run)
                if on_done:
                    on_done(res)
            except Exception as exc:
                _notify("Desktop Agent — Erreur note", str(exc))
                if on_error:
                    on_error(exc)

        t = threading.Thread(target=_worker, name="contextual-note", daemon=True)
        t.start()
        return t

    def _select_target_dir(self, ctx: ActiveMediaContext) -> Path:
        if ctx.kind == "instagram_reel":
            return self.vault_root / "La toile" / "Réels"
        return self.vault_root / "La toile"

    def _synthesize_with_citron(
        self,
        comment: str,
        ctx: ActiveMediaContext,
        meta: dict[str, str] | None,
        *,
        title_hint: str | None = None,
    ) -> tuple[str, str]:
        fallback_title = _clean_title(title_hint or (meta["title"] if meta and meta.get("title") else "") or ctx.window_title or "Note contextuelle")
        user_payload = [
            f"FENÊTRE ACTIVE : [{ctx.app}] {ctx.window_title}",
            f"TYPE : {ctx.kind}",
            f"URL : {ctx.url or '(non capturée)'}",
        ]
        if meta:
            user_payload.append(f"MÉTADONNÉES YT-DLP : {json.dumps(meta, ensure_ascii=False)}")
        if title_hint:
            user_payload.append(f"TITRE SUGGÉRÉ : {title_hint}")
        user_payload.append(f"NOTE DICTÉE PAR ILYES : {comment}")

        try:
            resp = httpx.post(
                f"{self.citron_url}/chat/completions",
                json={
                    "model": self.citron_model,
                    "messages": [
                        {"role": "system", "content": NOTE_SYSTEM_PROMPT},
                        {"role": "user", "content": "\n".join(user_payload)},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 1024,
                    "reasoning_effort": "low",
                },
                timeout=25.0,
            )
            resp.raise_for_status()
            msg = resp.json()["choices"][0]["message"]["content"] or ""
            # Retirer d'éventuelles balises <think>...</think>
            msg = re.sub(r"<think>.*?</think>", "", msg, flags=re.DOTALL).strip()
            start = msg.find("{")
            end = msg.rfind("}")
            if start != -1 and end > start:
                parsed = json.loads(msg[start : end + 1])
                t = _clean_title(str(parsed.get("title") or fallback_title))
                b = str(parsed.get("body") or "").strip()
                if b:
                    return (t, b)
        except Exception:
            pass

        # Fallback déterministe propre si Citron est indisponible
        src_lines = [f"- Fenêtre : `{ctx.app}` — {ctx.window_title}"]
        if ctx.url:
            src_lines.append(f"- URL : {ctx.url}")
        if meta and meta.get("uploader"):
            src_lines.append(f"- Chaîne / auteur : {meta['uploader']} ({meta.get('duration', '')})")
        body = (
            "## Source\n\n"
            + "\n".join(src_lines)
            + "\n\n## Note d'Ilyes\n\n"
            + comment.strip()
            + "\n"
        )
        return (fallback_title, body)


class HermesBridgeQueue:
    """File d'attente locale pour les workflows Hermès (Reels / YouTube / Agenda Radicale).

    Lorsque Hermès est en maintenance / hors ligne, les actions sont stockées localement
    en JSONL pour être rejouées dès le retour réseau.
    """

    def __init__(self, *, queue_file: Path | str = PENDING_HERMES_FILE) -> None:
        self.queue_file = Path(queue_file)

    def enqueue(
        self,
        kind: str,
        instruction: str,
        *,
        context: ActiveMediaContext | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "kind": kind,
            "instruction": instruction,
            "context": asdict(context) if context is not None else None,
            "status": "pending",
        }
        self.queue_file.parent.mkdir(parents=True, exist_ok=True)
        with self.queue_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        _notify("Desktop Agent — File Hermès", f"En attente ({kind}) : {instruction[:70]}")
        return entry

    def list_pending(self) -> list[dict[str, Any]]:
        if not self.queue_file.exists():
            return []
        items: list[dict[str, Any]] = []
        for line in self.queue_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return items

    def clear(self) -> int:
        count = len(self.list_pending())
        if self.queue_file.exists():
            self.queue_file.unlink()
        return count


def _clean_title(raw: str) -> str:
    # Retirer les suffixes navigateur (" – Brave", " - YouTube", "(123) ")
    cleaned = re.sub(r"^\(\d+\)\s*", "", raw.strip())
    cleaned = re.sub(r"\s+[–—-]\s+(Brave|Firefox|Chromium|YouTube|Obsidian.*)$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'[\\/:*?"<>|#\[\]]+', " ", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" .-")
    return cleaned[:90] or "Note contextuelle"


def _unique_note_path(directory: Path, title: str) -> Path:
    base = directory / f"{title}.md"
    if not base.exists():
        return base
    stamp = time.strftime("%Y-%m-%d_%H%M")
    return directory / f"{title} ({stamp}).md"


def _assert_not_sacred(path: Path) -> None:
    low = str(path).lower()
    for sacred in SACRED_FOLDERS:
        if sacred in low:
            raise PermissionError(f"Écriture interdite dans le dossier sacré : {path}")


def _render_markdown_note(*, title: str, body: str) -> str:
    today = date.today().isoformat()
    safe_title = title.replace('"', '\\"')
    return (
        f"---\n"
        f'title: "{safe_title}"\n'
        f"date: {today}\n"
        f"status: actif\n"
        f"---\n\n"
        f"# {title}\n\n"
        f"{body.strip()}\n"
    )


def _notify(title: str, body: str) -> None:
    if shutil.which("notify-send"):
        subprocess.Popen(
            ["notify-send", "-t", "3500", title, body],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
