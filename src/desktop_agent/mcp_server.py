"""Serveur MCP fin sur stdio (JSON-RPC 2.0) pour Hermès, Antigravity et Pi.

Outils exposés :
- `ui_apps`       : liste les applications et fenêtres visibles sur AT-SPI2
- `ui_snapshot`   : capture un instantané compact KWin + AT-SPI2 (Tier 1, 0 screenshot)
- `ui_act`        : évalue (et exécute si dry_run=false) une action atomique via la policy hardcodée
- `ui_screenshot` : capture ponctuelle Tier 2 (fenêtre active ou écran, 1 image JPEG)
- `ui_run_task`   : délègue une instruction complète au pipeline Tier 0 -> Tier 1 -> Tier 2 Citron SSE
- `ui_take_note`  : crée une note contextuelle Obsidian (Jalon 4, dry_run=true par défaut)
"""

from __future__ import annotations

import json
import sys
from typing import Any

from desktop_agent import __version__
from desktop_agent.citron import CitronClient
from desktop_agent.core import DesktopAgentCore
from desktop_agent.driver import OSDriver
from desktop_agent.linux_atspi import LinuxAtspiDriver
from desktop_agent.policy import KillSwitch, PolicyConfig, PolicyEngine
from desktop_agent.safety_linux import AlwaysDenyConfirmer, Confirmer, KDialogConfirmer
from desktop_agent.schema import Action, RiskLevel
from desktop_agent.vision import capture_screen_jpeg

PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "ui_apps",
        "description": "Liste les applications et fenêtres visibles sur le bus d'accessibilité AT-SPI2.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "ui_snapshot",
        "description": "Capture un snapshot texte compact KWin + AT-SPI2 (Tier 1, sans screenshot).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "app": {"type": "string", "description": "Filtre optionnel sur le nom d'app ou titre de fenêtre."},
                "max_elements": {"type": "integer", "default": 120},
                "budget_ms": {"type": "number", "default": 80.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ui_act",
        "description": "Évalue et exécute une action atomique derrière la policy de sécurité codée en dur (dry_run=true par défaut).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {
                    "type": "string",
                    "enum": [
                        "click",
                        "double_click",
                        "type",
                        "hotkey",
                        "key",
                        "scroll",
                        "focus_app",
                        "minimize_app",
                        "close_app",
                        "open_url",
                        "open_app",
                        "take_note",
                        "queue_hermes",
                        "wait",
                    ],
                },
                "id": {"type": "integer", "description": "ID d'élément issu de ui_snapshot (Tier 1)."},
                "text": {"type": "string"},
                "keys": {"type": "array", "items": {"type": "string"}},
                "direction": {"type": "string", "enum": ["up", "down"]},
                "amount": {"type": "integer"},
                "target": {"type": "string"},
                "app": {"type": "string", "description": "App/fenêtre cible à sonder avant l'action."},
                "dry_run": {"type": "boolean", "default": True},
            },
            "required": ["op"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ui_screenshot",
        "description": "Capture ponctuelle Tier 2 (fenêtre active ou écran) encodée en JPEG base64 sans persistance disque.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "active_window": {"type": "boolean", "default": True},
                "max_dim": {"type": "integer", "default": 1280},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ui_run_task",
        "description": "Exécute un plan complet via Desktop Agent (Tier 0 -> Tier 1 AT-SPI2 -> Citron SSE, dry_run=true par défaut).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "instruction": {"type": "string"},
                "app": {"type": "string"},
                "dry_run": {"type": "boolean", "default": True},
                "allow_vision": {"type": "boolean", "default": False},
                "max_steps": {"type": "integer", "default": 3},
                "effort": {"type": "string", "enum": ["off", "low", "high", "xhigh"], "default": "high"},
            },
            "required": ["instruction"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ui_take_note",
        "description": "Crée une note contextuelle Obsidian (dans La toile/) à partir de la fenêtre/URL active et d'un commentaire (dry_run=true par défaut).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "comment": {"type": "string"},
                "title": {"type": "string"},
                "grab_url": {"type": "boolean", "default": False},
                "dry_run": {"type": "boolean", "default": True},
            },
            "required": ["comment"],
            "additionalProperties": False,
        },
    },
]


class DesktopAgentMCPServer:
    """Routeur JSON-RPC 2.0 MCP testable en mémoire ou sur stdio."""

    def __init__(
        self,
        *,
        driver: OSDriver | None = None,
        confirmer: Confirmer | None = None,
        citron_url: str = "http://127.0.0.1:11435/v1",
        citron_model: str = "qwen4-35b-a3b",
    ) -> None:
        self._driver = driver
        self._confirmer = confirmer
        self._citron_url = citron_url
        self._citron_model = citron_model

    def _get_driver(self) -> OSDriver:
        if self._driver is None:
            self._driver = LinuxAtspiDriver()
        return self._driver

    def _get_confirmer(self) -> Confirmer:
        if self._confirmer is None:
            self._confirmer = KDialogConfirmer()
        return self._confirmer

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
            return None

        try:
            if method == "initialize":
                return _ok(
                    req_id,
                    {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "desktop-agent", "version": __version__},
                    },
                )
            if method == "ping":
                return _ok(req_id, {})
            if method == "tools/list":
                return _ok(req_id, {"tools": TOOLS_SPEC})
            if method == "tools/call":
                name = str(params.get("name", ""))
                args = params.get("arguments") or {}
                result = self._call_tool(name, args)
                return _ok(req_id, result)
            return _err(req_id, -32601, f"Méthode inconnue: {method}")
        except Exception as exc:
            return _err(req_id, -32000, str(exc))

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        drv = self._get_driver()

        if name == "ui_apps":
            apps = drv.list_apps()
            return _text_result(json.dumps({"apps": apps}, ensure_ascii=False))

        if name == "ui_snapshot":
            snap = drv.snapshot(
                app_filter=args.get("app"),
                max_elements=int(args.get("max_elements", 120)),
                time_budget_ms=float(args.get("budget_ms", 80.0)),
            )
            payload = {
                "app": snap.app,
                "window": snap.window,
                "pid": snap.pid,
                "elapsed_ms": round(snap.elapsed_ms, 2),
                "elements_count": len(snap.elements),
                "est_tokens": snap.estimate_tokens(),
                "truncated": snap.truncated,
                "text": snap.render_text(),
            }
            return _text_result(json.dumps(payload, ensure_ascii=False))

        if name == "ui_act":
            dry_run = bool(args.get("dry_run", True))
            snap = drv.snapshot(app_filter=args.get("app"))
            action = Action.from_dict(args)
            policy = PolicyEngine(PolicyConfig(dry_run=dry_run))
            decision = policy.evaluate(action, snap)
            executed = False
            detail = ""
            if not dry_run:
                permitted = decision.allowed
                if not permitted and decision.risk == RiskLevel.CONFIRM and decision.requires_confirmation:
                    permitted = self._get_confirmer().confirm(action, decision, str(action.to_dict()))
                if permitted:
                    detail = drv.execute(action, snap)
                    executed = True
            return _text_result(
                json.dumps(
                    {
                        "dry_run": dry_run,
                        "action": action.to_dict(),
                        "policy": {
                            "risk": decision.risk.value,
                            "allowed": decision.allowed,
                            "requires_confirmation": decision.requires_confirmation,
                            "reason": decision.reason,
                        },
                        "executed": executed,
                        "detail": detail,
                    },
                    ensure_ascii=False,
                )
            )

        if name == "ui_screenshot":
            frame = capture_screen_jpeg(
                active_window=bool(args.get("active_window", True)),
                max_dim=int(args.get("max_dim", 1280)),
            )
            b64_data = frame.data_uri.split(",", 1)[1]
            meta = {
                "mode": frame.mode,
                "orig": [frame.orig_w, frame.orig_h],
                "scaled": [frame.scaled_w, frame.scaled_h],
                "bytes": frame.bytes_len,
                "capture_ms": round(frame.capture_ms, 1),
                "encode_ms": round(frame.encode_ms, 1),
            }
            return {
                "content": [
                    {"type": "text", "text": json.dumps(meta, ensure_ascii=False)},
                    {"type": "image", "data": b64_data, "mimeType": "image/jpeg"},
                ],
                "isError": False,
            }

        if name == "ui_run_task":
            dry_run = bool(args.get("dry_run", True))
            client = CitronClient(
                base_url=self._citron_url,
                model=self._citron_model,
                reasoning_effort=str(args.get("effort", "high")),
            )
            try:
                core = DesktopAgentCore(
                    driver=drv,
                    llm=client,
                    policy=PolicyEngine(PolicyConfig(dry_run=dry_run)),
                    kill_switch=KillSwitch(),
                    confirmer=AlwaysDenyConfirmer() if dry_run else self._get_confirmer(),
                )
                task = core.run_task(
                    str(args["instruction"]),
                    app_filter=args.get("app"),
                    max_steps=int(args.get("max_steps", 3)),
                    allow_vision_fallback=bool(args.get("allow_vision", False)),
                )
            finally:
                client.close()

            summary = {
                "instruction": task.instruction,
                "dry_run": dry_run,
                "completed": task.completed,
                "aborted": task.aborted,
                "total_ms": round(task.total_ms, 1),
                "turns": [
                    {
                        "tier": t.tier,
                        "app": t.snapshot.app,
                        "snap_ms": round(t.snapshot.elapsed_ms, 1),
                        "first_action_ms": (
                            round(t.stream_metrics.first_action_ms, 1)
                            if t.stream_metrics and t.stream_metrics.first_action_ms is not None
                            else None
                        ),
                        "records": [
                            {
                                "action": r.action.to_dict(),
                                "target": r.target_desc,
                                "risk": r.decision.risk.value,
                                "executed": r.executed,
                                "error": r.error,
                            }
                            for r in t.records
                        ],
                    }
                    for t in task.turns
                ],
            }
            return _text_result(json.dumps(summary, ensure_ascii=False))

        if name == "ui_take_note":
            from desktop_agent.context_skills import ContextualNoteWriter, capture_active_browser_context

            dry_run = bool(args.get("dry_run", True))
            grab_url = bool(args.get("grab_url", False))
            ctx = capture_active_browser_context(grab_url=grab_url and not dry_run)
            writer = ContextualNoteWriter(
                citron_url=self._citron_url,
                citron_model=self._citron_model,
            )
            res = writer.create_note(
                str(args["comment"]),
                context=ctx,
                title_hint=args.get("title"),
                dry_run=dry_run,
            )
            return _text_result(
                json.dumps(
                    {
                        "dry_run": dry_run,
                        "title": res.title,
                        "path": str(res.path),
                        "kind": res.context.kind,
                        "url": res.context.url,
                        "elapsed_ms": round(res.elapsed_ms, 1),
                    },
                    ensure_ascii=False,
                )
            )

        return {
            "content": [{"type": "text", "text": f"Outil inconnu: {name}"}],
            "isError": True,
        }

    def serve_stdio(self) -> int:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError as exc:
                resp = _err(None, -32700, f"JSON invalide: {exc}")
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
        return 0


def _text_result(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": False}


def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def main() -> int:
    server = DesktopAgentMCPServer()
    return server.serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
