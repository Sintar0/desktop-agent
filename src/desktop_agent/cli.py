"""CLI complète : apps, probe, run (multi-tours + vision T11), voice (Cohere CPU), stt-check, mcp."""

from __future__ import annotations

import argparse
import json
import sys

from desktop_agent.citron import CitronClient
from desktop_agent.core import DesktopAgentCore, TurnReport
from desktop_agent.linux_atspi import LinuxAtspiDriver
from desktop_agent.mcp_server import DesktopAgentMCPServer
from desktop_agent.policy import KillSwitch, PolicyConfig, PolicyEngine
from desktop_agent.safety_linux import AlwaysDenyConfirmer, EvdevKillSwitchMonitor, KDialogConfirmer
from desktop_agent.vision import capture_screen_jpeg
from desktop_agent.voice import CohereWorkerSTT, EnergyVAD, TranscriptionResult, VoiceLoop

LOG_FILE = None


def _log_turn(report: TurnReport, *, execute: bool, stt_ms: float | None = None, audio_ms: float | None = None) -> None:
    import time
    from pathlib import Path

    try:
        log_path = Path.home() / ".cache/desktop-agent/turns.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "mode": "execute" if execute else "dry-run",
            "instruction": report.instruction,
            "tier": report.tier,
            "app": report.snapshot.app,
            "snap_ms": round(report.snapshot.elapsed_ms, 1),
            "audio_ms": round(audio_ms, 1) if audio_ms is not None else None,
            "stt_ms": round(stt_ms, 1) if stt_ms is not None else None,
            "first_action_ms": (
                round(report.stream_metrics.first_action_ms, 1)
                if report.stream_metrics and report.stream_metrics.first_action_ms is not None
                else None
            ),
            "total_ms": round(report.total_ms, 1),
            "actions": [
                {
                    "op": r.action.op.value,
                    "target": r.target_desc,
                    "risk": r.decision.risk.value,
                    "executed": r.executed,
                    "error": r.error,
                }
                for r in report.records
            ],
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def cmd_apps(_args: argparse.Namespace) -> int:
    drv = LinuxAtspiDriver()
    for entry in drv.list_apps():
        wins = entry["windows"]
        win_summary = ", ".join(
            f"{w['name']!r}{'*' if w['active'] else ''}" for w in wins  # type: ignore[index]
        )
        print(f"{entry['app']} (pid={entry['pid']}): {win_summary or '(aucune fenêtre)'}")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    drv = LinuxAtspiDriver()
    snap = drv.snapshot(
        app_filter=args.app,
        max_elements=args.max_elements,
        time_budget_ms=args.budget_ms,
    )
    if args.json:
        payload = {
            "app": snap.app,
            "window": snap.window,
            "pid": snap.pid,
            "elapsed_ms": round(snap.elapsed_ms, 2),
            "visited_nodes": snap.visited_nodes,
            "elements_count": len(snap.elements),
            "est_tokens": snap.estimate_tokens(),
            "truncated": snap.truncated,
            "go_j0": snap.elapsed_ms < 100.0 and snap.estimate_tokens() < 1500 and len(snap.elements) > 0,
            "elements": [e.to_dict() for e in snap.elements],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    go_time = "OK" if snap.elapsed_ms < 100.0 else "KO"
    go_tok = "OK" if snap.estimate_tokens() < 1500 else "KO"
    print(
        f"[{snap.source}] elapsed={snap.elapsed_ms:.1f}ms ({go_time} <100ms) | "
        f"visited={snap.visited_nodes} | elements={len(snap.elements)} | "
        f"est_tokens={snap.estimate_tokens()} ({go_tok} <1500) | truncated={snap.truncated}"
    )
    print("-" * 72)
    print(snap.render_text())
    return 0


def _print_turn(report: TurnReport, *, execute: bool, step_num: int | None = None) -> None:
    mode = "EXECUTE" if execute else "DRY-RUN"
    prefix = f"[step {step_num}] " if step_num is not None else ""
    print(
        f"{prefix}[{mode}] tier={report.tier} | app={report.snapshot.app} | "
        f"snap={report.snapshot.elapsed_ms:.1f}ms ({len(report.snapshot.elements)} el, ~{report.snapshot.estimate_tokens()} tok) | "
        f"total={report.total_ms:.1f}ms"
    )
    if report.vision_frame is not None:
        vf = report.vision_frame
        print(
            f"  [VISION T11] mode={vf.mode} {vf.orig_w}x{vf.orig_h}->{vf.scaled_w}x{vf.scaled_h} "
            f"({vf.bytes_len // 1024} KiB, cap={vf.capture_ms:.0f}ms, enc={vf.encode_ms:.0f}ms)"
        )
    if report.stream_metrics is not None:
        m = report.stream_metrics
        ttft = f"{m.ttft_ms:.0f}ms" if m.ttft_ms is not None else "n/a"
        first_a = f"{m.first_action_ms:.0f}ms" if m.first_action_ms is not None else "n/a"
        print(
            f"  [SSE] ttft={ttft} | first_action={first_a} | sse_total={m.total_ms:.0f}ms | "
            f"think_chars={m.think_chars} | actions={m.actions_emitted} | parse_err={m.parse_errors}"
        )
    if report.vision_fallback_recommended:
        print("  [INFO] Arbre AT-SPI2 vide : relancer avec --vision pour activer Citron T11.")
    for idx, rec in enumerate(report.records, 1):
        status = (
            "EXEC"
            if rec.executed
            else ("PLAN" if rec.dry_run and rec.decision.allowed else rec.decision.risk.value.upper())
        )
        reason_extra = f" — {rec.action.reason}" if rec.action.op.value == "ask" and rec.action.reason else ""
        print(
            f"  {idx}. [{status}] {rec.action.op.value} {rec.target_desc}{reason_extra} "
            f"| policy={rec.decision.risk.value} ({rec.decision.reason})"
        )
        if rec.error:
            print(f"     ERROR: {rec.error}")


def cmd_run(args: argparse.Namespace) -> int:
    drv = LinuxAtspiDriver()
    client = CitronClient(
        base_url=args.url,
        model=args.model,
        reasoning_effort=args.effort,
    )
    allowed = {a.strip() for a in args.allow_app} if args.allow_app else None
    policy = PolicyEngine(PolicyConfig(dry_run=not args.execute, allowed_apps=allowed))
    ks = KillSwitch()
    monitor = EvdevKillSwitchMonitor(ks) if (args.execute and not args.no_killswitch) else None
    if monitor is not None:
        ok = monitor.start()
        if ok:
            print(f"[SAFE] Kill-switch Esc x2 actif ({monitor.active_devices} claviers evdev)")
        else:
            print("[WARN] Kill-switch evdev indisponible (groupe input requis)")

    confirmer = KDialogConfirmer() if args.execute else AlwaysDenyConfirmer()
    core = DesktopAgentCore(
        driver=drv,
        llm=client,
        policy=policy,
        kill_switch=ks,
        confirmer=confirmer,
        vision_capturer=lambda: capture_screen_jpeg(active_window=not args.fullscreen_vision),
    )
    try:
        task = core.run_task(
            args.instruction,
            app_filter=args.app,
            max_steps=args.max_steps,
            allow_vision_fallback=args.vision,
        )
    finally:
        client.close()
        if monitor is not None:
            monitor.stop()

    for i, turn in enumerate(task.turns, 1):
        _log_turn(turn, execute=args.execute)
        _print_turn(turn, execute=args.execute, step_num=i if len(task.turns) > 1 else None)
    if task.aborted:
        print(f"[ABORTED] Raison: {ks.reason or 'interrupted'}")
    return 0


def cmd_stt_check(_args: argparse.Namespace) -> int:
    stt = CohereWorkerSTT()
    try:
        load_ms = stt.start()
        silence = b"\x00\x00" * 8000  # 0.5 s de silence 16 kHz mono
        res = stt.transcribe_pcm_s16(silence)
        print(
            f"[STT OK] model={stt.model_path.name} | load={load_ms:.1f}ms | "
            f"infer_0.5s={res.stt_ms:.1f}ms | text={res.text!r}"
        )
    finally:
        stt.close()
    return 0


def cmd_voice(args: argparse.Namespace) -> int:
    drv = LinuxAtspiDriver()
    client = CitronClient(base_url=args.url, model=args.model, reasoning_effort=args.effort)
    allowed = {a.strip() for a in args.allow_app} if args.allow_app else None
    policy = PolicyEngine(PolicyConfig(dry_run=not args.execute, allowed_apps=allowed))
    ks = KillSwitch()
    monitor = EvdevKillSwitchMonitor(ks)
    monitor.start()
    confirmer = KDialogConfirmer() if args.execute else AlwaysDenyConfirmer()
    core = DesktopAgentCore(driver=drv, llm=client, policy=policy, kill_switch=ks, confirmer=confirmer)
    stt = CohereWorkerSTT()

    def _on_utterance(res: TranscriptionResult) -> None:
        print(f"\n[VOIX] ({res.audio_ms:.0f}ms audio -> {res.stt_ms:.0f}ms STT) \"{res.text}\"", flush=True)
        task = core.run_task(
            res.text,
            app_filter=args.app,
            max_steps=args.max_steps,
            allow_vision_fallback=args.vision,
        )
        for i, turn in enumerate(task.turns, 1):
            _log_turn(turn, execute=args.execute, stt_ms=res.stt_ms, audio_ms=res.audio_ms)
            _print_turn(turn, execute=args.execute, step_num=i if len(task.turns) > 1 else None)

    vad = (
        EnergyVAD(threshold_rms=args.vad_threshold, auto_calibrate_frames=0)
        if args.vad_threshold is not None
        else EnergyVAD(auto_calibrate_frames=25)
    )
    loop = VoiceLoop(
        stt=stt,
        on_utterance=_on_utterance,
        kill_switch=ks,
        vad=vad,
        ptt_key=args.ptt,
        on_status=lambda s: print(s, flush=True),
    )
    mode = "EXECUTE" if args.execute else "DRY-RUN"
    print(f"[VOICE {mode}] Cohere nano CPU (0 VRAM) | Esc x2 = stop | Ctrl+C = quitter", flush=True)
    try:
        loop.run_forever()
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
    finally:
        loop.stop()
        stt.close()
        client.close()
        monitor.stop()
    return 0


def cmd_note(args: argparse.Namespace) -> int:
    from desktop_agent.context_skills import ContextualNoteWriter, capture_active_browser_context

    ctx = capture_active_browser_context(grab_url=args.grab_url and args.execute)
    writer = ContextualNoteWriter(
        citron_url=args.url,
        citron_model=args.model,
        enable_ytdlp=not args.no_ytdlp,
    )
    res = writer.create_note(
        args.comment,
        context=ctx,
        title_hint=args.title,
        dry_run=not args.execute,
    )
    mode = "WRITE" if args.execute else "DRY-RUN"
    print(
        f"[NOTE {mode}] title={res.title!r} | path={res.path} | "
        f"ctx={res.context.kind} ({res.context.app}) | {res.elapsed_ms:.0f}ms"
    )
    return 0


def cmd_queue(args: argparse.Namespace) -> int:
    from desktop_agent.context_skills import HermesBridgeQueue

    q = HermesBridgeQueue()
    if args.clear:
        n = q.clear()
        print(f"File Hermès vidée ({n} éléments supprimés).")
        return 0
    items = q.list_pending()
    if not items:
        print("(file Hermès vide)")
        return 0
    for idx, it in enumerate(items, 1):
        ctx = it.get("context") or {}
        url = ctx.get("url") or ctx.get("window_title") or ""
        print(f"{idx}. [{it['ts']}] {it['kind']} | {it['instruction']} | {url}")
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    from pathlib import Path

    log_path = Path.home() / ".cache/desktop-agent/turns.jsonl"
    if not log_path.exists():
        print("(aucun log enregistré dans ~/.cache/desktop-agent/turns.jsonl)")
        return 0
    lines = log_path.read_text(encoding="utf-8").splitlines()[-args.n :]
    for line in lines:
        print(line)
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    import os
    import shutil
    import subprocess
    import httpx
    from desktop_agent.voice import DEFAULT_COHERE_MODEL, DEFAULT_WORKER_BIN

    def _row(name: str, ok: bool, detail: str) -> None:
        mark = "OK" if ok else "WARN"
        print(f"  [{mark:4s}] {name:20s} {detail}")

    print("=== Desktop Agent Doctor (Atlas / KDE Wayland) ===")
    try:
        out = subprocess.check_output(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                "org.a11y.Bus",
                "--object-path",
                "/org/a11y/bus",
                "--method",
                "org.freedesktop.DBus.Properties.Get",
                "org.a11y.Status",
                "IsEnabled",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        a11y_on = "true" in out.lower()
        _row("AT-SPI2 IsEnabled", a11y_on, out)
    except Exception as exc:
        _row("AT-SPI2 IsEnabled", False, str(exc))

    ks = KillSwitch()
    mon = EvdevKillSwitchMonitor(ks)
    ev_ok = mon.start()
    ev_n = mon.active_devices
    mon.stop()
    _row("Kill-switch evdev", ev_ok, f"{ev_n} claviers surveillables (Esc x2)")

    for tool in ("dotool", "wtype", "kdialog", "spectacle", "pw-record"):
        path = shutil.which(tool)
        _row(f"Outil {tool}", bool(path), path or "absent")

    _row(
        "STT Cohere worker",
        DEFAULT_WORKER_BIN.exists() and DEFAULT_COHERE_MODEL.exists(),
        f"{DEFAULT_COHERE_MODEL.name} (0 VRAM)",
    )

    try:
        r = httpx.get("http://127.0.0.1:11435/v1/models", timeout=2.0)
        r.raise_for_status()
        models = [m.get("id") for m in r.json().get("data", [])]
        _row("Citron LLM", bool(models), ", ".join(str(m) for m in models))
    except Exception as exc:
        _row("Citron LLM", False, str(exc))

    _row("Session", os.environ.get("XDG_SESSION_TYPE") == "wayland", f"{os.environ.get('XDG_CURRENT_DESKTOP')}/{os.environ.get('XDG_SESSION_TYPE')}")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    server = DesktopAgentMCPServer(citron_url=args.url, citron_model=args.model)
    return server.serve_stdio()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="desktop-agent", description="Harnais Desktop Agent (AT-SPI2 + Citron SSE)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_apps = sub.add_parser("apps", help="Lister les apps visibles sur AT-SPI2")
    p_apps.set_defaults(func=cmd_apps)

    p_probe = sub.add_parser("probe", help="Capturer un snapshot AT-SPI2 et mesurer J0")
    p_probe.add_argument("--app", help="Filtrer par nom d'app ou titre de fenêtre")
    p_probe.add_argument("--max-elements", type=int, default=120)
    p_probe.add_argument("--budget-ms", type=float, default=80.0)
    p_probe.add_argument("--json", action="store_true")
    p_probe.set_defaults(func=cmd_probe)

    p_run = sub.add_parser("run", help="Exécuter une tâche (dry-run par défaut)")
    p_run.add_argument("instruction", help="Instruction en langage naturel")
    p_run.add_argument("--app", help="Filtrer par nom d'app ou titre de fenêtre")
    p_run.add_argument("--allow-app", action="append", help="Restreindre la policy à cette app (répétable)")
    p_run.add_argument("--execute", action="store_true", help="Activer l'exécution OS réelle (désactive dry-run)")
    p_run.add_argument("--vision", action="store_true", help="Autoriser le fallback vision Tier 2 Citron T11")
    p_run.add_argument("--fullscreen-vision", action="store_true", help="Capturer tout l'écran en Tier 2")
    p_run.add_argument("--max-steps", type=int, default=4)
    p_run.add_argument("--no-killswitch", action="store_true")
    p_run.add_argument("--url", default="http://127.0.0.1:11435/v1")
    p_run.add_argument("--model", default="qwen4-35b-a3b")
    p_run.add_argument("--effort", default="high", choices=["off", "low", "high", "xhigh"])
    p_run.set_defaults(func=cmd_run)

    p_stt = sub.add_parser("stt-check", help="Tester le worker Cohere Transcribe 2.0-nano CPU (0 VRAM)")
    p_stt.set_defaults(func=cmd_stt_check)

    p_voice = sub.add_parser("voice", help="Lancer l'écoute vocale continue avec barge-in")
    p_voice.add_argument("--app", help="Filtrer par nom d'app ou titre de fenêtre")
    p_voice.add_argument("--allow-app", action="append")
    p_voice.add_argument("--execute", action="store_true")
    p_voice.add_argument("--vision", action="store_true")
    p_voice.add_argument("--ptt", help="Touche push-to-talk evdev (ex: RIGHTALT, PAUSE, F13)")
    p_voice.add_argument("--vad-threshold", type=float, help="Forcer le seuil RMS du VAD (désactive auto-calibration)")
    p_voice.add_argument("--max-steps", type=int, default=4)
    p_voice.add_argument("--url", default="http://127.0.0.1:11435/v1")
    p_voice.add_argument("--model", default="qwen4-35b-a3b")
    p_voice.add_argument("--effort", default="high", choices=["off", "low", "high", "xhigh"])
    p_voice.set_defaults(func=cmd_voice)

    p_note = sub.add_parser("note", help="Créer une note contextuelle Obsidian (Jalon 4, dry-run par défaut)")
    p_note.add_argument("comment", help="Remarque ou idée à consigner")
    p_note.add_argument("--title", help="Titre suggéré")
    p_note.add_argument("--grab-url", action="store_true", help="Copier l'URL de l'onglet actif du navigateur")
    p_note.add_argument("--no-ytdlp", action="store_true", help="Ne pas enrichir les métadonnées via yt-dlp")
    p_note.add_argument("--execute", action="store_true", help="Écrire réellement le fichier dans le vault Obsidian")
    p_note.add_argument("--url", default="http://127.0.0.1:11435/v1")
    p_note.add_argument("--model", default="qwen4-35b-a3b")
    p_note.set_defaults(func=cmd_note)

    p_queue = sub.add_parser("queue", help="Afficher ou vider la file d'attente Hermès (hors ligne)")
    p_queue.add_argument("--clear", action="store_true")
    p_queue.set_defaults(func=cmd_queue)

    p_logs = sub.add_parser("logs", help="Afficher les derniers tours enregistrés (latences & actions)")
    p_logs.add_argument("-n", type=int, default=15)
    p_logs.set_defaults(func=cmd_logs)

    p_doc = sub.add_parser("doctor", help="Vérifier AT-SPI2, evdev, dotool, kdialog, spectacle, STT et Citron")
    p_doc.set_defaults(func=cmd_doctor)

    p_mcp = sub.add_parser("mcp", help="Démarrer le serveur MCP JSON-RPC 2.0 sur stdio")
    p_mcp.add_argument("--url", default="http://127.0.0.1:11435/v1")
    p_mcp.add_argument("--model", default="qwen4-35b-a3b")
    p_mcp.set_defaults(func=cmd_mcp)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
