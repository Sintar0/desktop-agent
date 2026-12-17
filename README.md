# Desktop Agent

Harnais local, minimaliste et ultra-réactif de pilotage du bureau par la voix, les raccourcis clavier, l'arbre d'accessibilité et la vision écran de secours — conçu comme alternative 100 % locale et souveraine à OpenAI Skydive.

Cible V1 opérationnelle : **Arch Linux / KDE Plasma 6 Wayland** (driver Windows 11 UI Automation prévu en V2).

## Architecture (3 tiers + actions contextuelles + 0 VRAM ajoutée)

```text
Voix (parecord + VAD adaptatif / PTT + Cohere 2.0-nano CPU)  ou  Client MCP (stdio)
                                    |
                                    v
             Cœur Python (orchestrateur + policy hardcodée + JSONL SSE)
                     |                              |
                     v                              v
         Driver Linux mince (KDE Wayland)      Backend LLM pluggable
         - Tier 0 : raccourcis / KWin / apps   - Défaut : serveur OpenAI-compatible
         - Tier 1 : KWin windows + AT-SPI2       (testé sur Citron + DFlash2, ~300 tok/s)
         - Tier 2 : spectacle -> Vision 1 img  - Vision fallback : 1 image glissante max
         - Jalon 4 : URL active + notes Obsidian + file d'attente Hermès
```

## Latences mesurées en 100 % local (RX 7900 XT + Ryzen 7800X3D)

| Étape | Latence mesurée |
|---|---:|
| STT local (`parecord --raw` + `Cohere Transcribe 2.0-nano` CPU AVX-512, 0 VRAM) | **30 à 60 ms** |
| Contexte bureau (`KWin` fenêtres + géométrie + `AT-SPI2` filtré) | **23 à 48 ms** |
| 1re action JSONL streamée (`Citron` + `Swift-Qwen4-35B-A3B`, `effort=high`) | **230 à 680 ms** |
| Commandes Tier 0 (scroll, lancement app, prise de note) | **< 10 ms** |
| Fallback Tier 2 Vision (`spectacle` + JPEG 1280px + Citron T11, 1 image) | **2,6 à 3,2 s** |

## Sécurité et garde-fous (codés en dur, hors prompt)

- **`dry-run` par défaut** : aucune action OS n'est exécutée sans `--execute` (ou `dry_run=false` en MCP).
- **Matrice d'approbation hardcodée** (`SAFE` / `CONFIRM` / `DENY`) :
  - Champs mot de passe (`PASSWORD_TEXT`) masqués et bloqués en écriture.
  - Actions sensibles (envoi, suppression, paiement, terminal, création d'événement agenda) soumises à confirmation native KDE (`kdialog`, fail-closed).
  - Scoping optionnel par application (`--allow-app`).
- **Kill-switch global `< 5 ms`** : double appui `Esc` via `evdev` (coupe instantanément le flux SSE et la file d'actions) + *barge-in* vocal.
- **Zéro persistance** : aucun fichier audio ni screenshot conservé sur disque.

## Prérequis (Arch / KDE Plasma 6 Wayland)

- Python 3.11+, `uv`, `python-gobject`, `at-spi2-core`
- `dotool` (utilisateur dans le groupe `input` pour `/dev/uinput` et le kill-switch `evdev`)
- `wl-clipboard` (`wl-copy`/`wl-paste`), `kdialog`, `spectacle`, `parecord` (PipeWire/PulseAudio), `qdbus6`
- Un serveur LLM OpenAI-compatible local (défaut : `http://127.0.0.1:11435/v1`)
- Pour la voix : `voxtype-gguf-worker` + `cohere-transcribe-2.0-nano-Q8_0.gguf` (CPU, 0 VRAM)

## Installation & commandes

```bash
uv venv --system-site-packages --python /usr/bin/python3 .venv
uv pip install -e ".[dev]"

# 1. Diagnostic complet de l'environnement
.venv/bin/desktop-agent doctor

# 2. Sonde KWin + AT-SPI2 (lecture seule)
.venv/bin/desktop-agent probe

# 3. Pilotage vocal mains libres (VAD auto-calibré, effort=high, Esc x2 = stop)
.venv/bin/desktop-agent voice --execute --vision

# 4. Pilotage vocal Push-To-Talk (0 ms d'attente VAD, maintiens AltGr)
.venv/bin/desktop-agent voice --execute --vision --ptt RIGHTALT

# 5. Commande directe (dry-run par défaut, ajouter --execute pour agir)
.venv/bin/desktop-agent run "Ouvre ma note de grand oral" --execute

# 6. Actions contextuelles (Jalon 4)
.venv/bin/desktop-agent note "Point clé sur l'architecture" --grab-url --execute
.venv/bin/desktop-agent queue

# 7. Serveur MCP stdio (ui_apps, ui_snapshot, ui_act, ui_screenshot, ui_run_task, ui_take_note)
.venv/bin/desktop-agent-mcp

# 8. Tests unitaires et d'intégration (FakeDriver, zéro effet de bord)
.venv/bin/pytest -v
```

### Commandes vocales de contrôle du micro
- **Mettre en pause l'écoute** : *« Pause écoute »*, *« Pause micro »*, *« Arrête d'écouter »*, *« Silence »*
- **Reprendre l'écoute** : *« Reprends l'écoute »*, *« Réveille-toi »*, *« Active l'écoute »*
- **Quitter proprement** : *« Arrête l'agent »*, *« Stop agent »*, *« Quitte l'agent »*

## Licence

MIT — voir [LICENSE](LICENSE).
