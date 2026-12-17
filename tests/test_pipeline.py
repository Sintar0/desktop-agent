"""Tests unitaires et d'intégration J1/J2/J3 (zéro effet de bord sur le bureau)."""

from __future__ import annotations

import json
import struct
import time
from typing import Iterator

from desktop_agent.citron import CitronClient, IncrementalJSONLActionParser, StreamMetrics
from desktop_agent.core import DesktopAgentCore
from desktop_agent.driver import FakeDriver
from desktop_agent.mcp_server import DesktopAgentMCPServer
from desktop_agent.policy import KillSwitch, PolicyConfig, PolicyEngine
from desktop_agent.schema import Action, ActionOp, PolicyDecision, RiskLevel, UIElement, UISnapshot
from desktop_agent.shortcuts import match_instant_shortcut
from desktop_agent.vision import VisionFrame
from desktop_agent.voice import EnergyVAD, FRAME_SAMPLES


class FakeStreamingLLM:
    def __init__(self, turns_actions: list[list[Action]]) -> None:
        self._turns = list(turns_actions)
        self.calls = 0
        self.vision_calls = 0

    def stream_actions(
        self,
        instruction: str,
        snapshot: UISnapshot,
        *,
        history: list[str] | None = None,
        kill_switch: KillSwitch | None = None,
        metrics: StreamMetrics | None = None,
    ) -> Iterator[Action]:
        idx = min(self.calls, len(self._turns) - 1)
        self.calls += 1
        for act in self._turns[idx]:
            if kill_switch and kill_switch.triggered:
                if metrics:
                    metrics.aborted = True
                break
            yield act

    def stream_vision_actions(
        self,
        instruction: str,
        frame: VisionFrame,
        *,
        history: list[str] | None = None,
        kill_switch: KillSwitch | None = None,
        metrics: StreamMetrics | None = None,
    ) -> Iterator[Action]:
        self.vision_calls += 1
        yield Action(op=ActionOp.CLICK, x=420, y=310, reason="bouton Lecture")
        yield Action(op=ActionOp.DONE, reason="fait")


class StubConfirmer:
    def __init__(self, allow: bool) -> None:
        self.allow = allow
        self.prompts: list[str] = []

    def confirm(self, action: Action, decision: PolicyDecision, target_desc: str) -> bool:
        self.prompts.append(f"{action.op.value}:{target_desc}:{decision.reason}")
        return self.allow


def test_tier0_shortcuts_universal_and_browser_scoped() -> None:
    dolphin = FakeDriver().snapshot()
    assert match_instant_shortcut("descends", dolphin)[0].op == ActionOp.SCROLL  # type: ignore[index]
    assert match_instant_shortcut("annule", dolphin)[0].keys == ["ctrl", "z"]  # type: ignore[index]
    assert match_instant_shortcut("nouvel onglet", dolphin) is None

    brave = UISnapshot(
        app="brave-browser",
        window="GitHub",
        pid=99,
        elements=[],
        captured_at=0.0,
        elapsed_ms=1.0,
    )
    tab_actions = match_instant_shortcut("nouvel onglet", brave)
    assert tab_actions is not None and tab_actions[0].keys == ["ctrl", "t"]

    url_actions = match_instant_shortcut("ouvre https://example.com", dolphin)
    assert url_actions is not None and url_actions[0].op == ActionOp.OPEN_URL

    # Tier 0 scroll naturel & open_app
    assert match_instant_shortcut("scroll un petit peu", dolphin)[0].op == ActionOp.SCROLL  # type: ignore[index]
    assert match_instant_shortcut("remonte un peu", dolphin)[0].direction == "up"  # type: ignore[index]

    from desktop_agent.voice import match_voice_control

    assert match_voice_control("Pause écoute.") == "pause"
    assert match_voice_control("Reprends l'écoute !") == "resume"
    assert match_voice_control("Arrête l'agent") == "stop"
    assert match_voice_control("Mets en pause la vidéo") is None

    # Tier 0 open_app : ouvre les apps directes sans jamais avaler les commandes UI internes
    app_actions = match_instant_shortcut("Ouvre Dolphin.", dolphin)
    assert app_actions is not None and app_actions[0].op == ActionOp.OPEN_APP and app_actions[0].target == "dolphin"
    assert match_instant_shortcut("Lance Obsidian", dolphin)[0].target == "obsidian"  # type: ignore[index]
    assert match_instant_shortcut("Ouvre la Corbeille", dolphin) is None
    assert match_instant_shortcut("Ouvre l'onglet Téléchargements", dolphin) is None
    assert match_instant_shortcut("Ouvre Dolphin et va dans Téléchargements", dolphin) is None


def test_policy_hardcoded_guardrails_tier1_and_tier2() -> None:
    snap = FakeDriver().snapshot()
    policy = PolicyEngine(PolicyConfig(dry_run=True))

    assert policy.evaluate(Action(op=ActionOp.CLICK, id=1), snap).risk == RiskLevel.SAFE
    assert policy.evaluate(Action(op=ActionOp.CLICK, id=6), snap).risk == RiskLevel.CONFIRM
    assert policy.evaluate(Action(op=ActionOp.CLICK, id=7), snap).risk == RiskLevel.DENY
    assert policy.evaluate(Action(op=ActionOp.CLICK, id=999), snap).risk == RiskLevel.DENY
    assert policy.evaluate(Action(op=ActionOp.OPEN_URL, target="file:///etc/passwd"), snap).risk == RiskLevel.DENY

    # Coordonnées brutes refusées en Tier 1, autorisées en Tier 2 vision uniquement
    assert policy.evaluate(Action(op=ActionOp.CLICK, x=500, y=500), snap).risk == RiskLevel.DENY
    vis_snap = UISnapshot("app", "win", 1, [], time.monotonic(), 5.0, source="vision")
    assert policy.evaluate(Action(op=ActionOp.CLICK, x=500, y=500, reason="bouton lecture"), vis_snap).risk == RiskLevel.SAFE
    assert policy.evaluate(Action(op=ActionOp.CLICK, x=500, y=500, reason="Supprimer tout"), vis_snap).risk == RiskLevel.CONFIRM

    # Scoping fenêtre
    scoped = PolicyEngine(PolicyConfig(dry_run=True, allowed_apps={"obsidian"}))
    assert scoped.evaluate(Action(op=ActionOp.CLICK, id=1), snap).risk == RiskLevel.DENY

    # Terminal typing -> CONFIRM
    term_snap = UISnapshot(
        app="konsole",
        window="bash — Konsole",
        pid=42,
        elements=[UIElement(id=1, role="edit", name="Terminal", states=("focused",))],
        captured_at=0.0,
        elapsed_ms=1.0,
    )
    assert policy.evaluate(Action(op=ActionOp.TYPE, text="rm -rf /"), term_snap).risk == RiskLevel.CONFIRM


def test_incremental_jsonl_parser_with_split_think_tags() -> None:
    parser = IncrementalJSONLActionParser()
    chunks = [
        "<thi",
        "nk>Je vais cliquer sur Rechercher puis taper.</thi",
        'nk>{"op":"click","id":3,"reason":"ouvrir recherche"}\n',
        '{"op":"type","text":"sanofi"}\n{"op":"done"}',
    ]
    emitted: list[Action] = []
    for ch in chunks:
        emitted.extend(parser.feed(ch))
    emitted.extend(parser.flush())

    assert [a.op for a in emitted] == [ActionOp.CLICK, ActionOp.TYPE, ActionOp.DONE]
    assert emitted[0].id == 3 and emitted[1].text == "sanofi"
    assert parser.parse_errors == 0


def test_multi_turn_execution_confirmer_and_kill_switch() -> None:
    drv = FakeDriver()
    llm = FakeStreamingLLM(
        [
            [Action(op=ActionOp.CLICK, id=3)],
            [Action(op=ActionOp.CLICK, id=6), Action(op=ActionOp.DONE)],  # Supprimer -> CONFIRM
        ]
    )
    # 1) Refus utilisateur sur CONFIRM -> bloque l'action 6 et stoppe
    deny_conf = StubConfirmer(allow=False)
    core = DesktopAgentCore(
        driver=drv,
        llm=llm,
        policy=PolicyEngine(PolicyConfig(dry_run=False)),
        confirmer=deny_conf,
    )
    task = core.run_task("cherche puis supprime", max_steps=3, step_settle_ms=0)
    assert len(task.turns) == 2
    assert len(drv.executed_actions) == 1 and drv.executed_actions[0].id == 3
    assert len(deny_conf.prompts) == 1
    assert task.turns[1].denied_by_user and not task.completed

    # 2) Acceptation utilisateur -> exécute les 2 étapes
    drv2 = FakeDriver()
    llm2 = FakeStreamingLLM(
        [
            [Action(op=ActionOp.CLICK, id=3)],
            [Action(op=ActionOp.CLICK, id=6), Action(op=ActionOp.DONE)],
        ]
    )
    allow_conf = StubConfirmer(allow=True)
    core2 = DesktopAgentCore(
        driver=drv2,
        llm=llm2,
        policy=PolicyEngine(PolicyConfig(dry_run=False)),
        confirmer=allow_conf,
    )
    task2 = core2.run_task("cherche puis supprime", max_steps=3, step_settle_ms=0)
    assert task2.completed
    assert [a.id for a in drv2.executed_actions] == [3, 6]

    # 3) Kill-switch coupe immédiatement
    ks = KillSwitch()
    ks.trigger("esc_x2")
    core_ks = DesktopAgentCore(driver=drv2, llm=llm2, kill_switch=ks)
    r_ks = core_ks.run_turn("clique rechercher")
    assert r_ks.aborted and r_ks.records == []


def test_tier2_vision_fallback_and_single_image_invariant() -> None:
    empty_snap = UISnapshot("opaque-app", "Canvas", 55, [], time.monotonic(), 5.0)
    drv = FakeDriver(snapshot=empty_snap)
    # Le LLM texte demande explicitement need_vision quand il doit voir l'écran
    llm = FakeStreamingLLM([[Action(op=ActionOp.NEED_VISION, reason="besoin de voir la page")]])
    fake_frame = VisionFrame(
        data_uri="data:image/jpeg;base64,AAAA",
        orig_w=1920,
        orig_h=1080,
        scaled_w=1280,
        scaled_h=720,
        bytes_len=12345,
        capture_ms=40.0,
        encode_ms=10.0,
    )
    core = DesktopAgentCore(
        driver=drv,
        llm=llm,
        policy=PolicyEngine(PolicyConfig(dry_run=True)),
        vision_capturer=lambda: fake_frame,
    )
    rep = core.run_turn("clique sur Lecture", allow_vision_fallback=True)
    assert rep.tier == "tier2_vision"
    assert llm.vision_calls == 1
    assert rep.records[0].action.x == 420 and rep.records[0].decision.risk == RiskLevel.SAFE

    # Un ask doit stopper run_task dès le 1er tour (jamais boucler 4 fois)
    llm_ask = FakeStreamingLLM([[Action(op=ActionOp.ASK, reason="Quelle vidéo ?")]])
    core_ask = DesktopAgentCore(
        driver=drv,
        llm=llm_ask,
        policy=PolicyEngine(PolicyConfig(dry_run=False)),
    )
    task_ask = core_ask.run_task("mets une vidéo", max_steps=4, step_settle_ms=0)
    assert len(task_ask.turns) == 1 and task_ask.turns[0].asked

    # Résolution phonétique FR (Dolphine -> dolphin, obsidienne -> obsidian)
    from desktop_agent.linux_atspi import _resolve_app_canonical

    assert _resolve_app_canonical("Dolphine.") == "dolphin"
    assert _resolve_app_canonical("obsidienne") == "obsidian"

    # Vérifier l'invariant Citron T11 : strictement 1 image par requête
    citron = CitronClient()
    msgs = citron.build_vision_messages("clique", fake_frame, history=["etape 1", "etape 2"])
    citron.close()
    img_parts = [
        p
        for m in msgs
        if isinstance(m.get("content"), list)
        for p in m["content"]  # type: ignore[union-attr]
        if isinstance(p, dict) and p.get("type") == "image_url"
    ]
    assert len(img_parts) == 1


def test_energy_vad_detects_speech_and_endpoint() -> None:
    vad = EnergyVAD(threshold_rms=0.05, start_trigger_frames=2, end_silence_frames=3, min_speech_frames=4)
    silence = struct.pack("<" + "h" * FRAME_SAMPLES, *([0] * FRAME_SAMPLES))
    speech = struct.pack("<" + "h" * FRAME_SAMPLES, *([6000] * FRAME_SAMPLES))

    assert vad.feed(silence) == (False, None)
    started, utt = vad.feed(speech)
    assert not started and utt is None
    started, utt = vad.feed(speech)
    assert started and utt is None
    for _ in range(4):
        assert vad.feed(speech) == (False, None)
    assert vad.feed(silence) == (False, None)
    assert vad.feed(silence) == (False, None)
    started, utt = vad.feed(silence)
    assert not started and utt is not None and len(utt) >= 6 * FRAME_SAMPLES * 2

    # Auto-calibration sur bruit ambiant élevé (0.04 RMS) : le seuil doit monter au-dessus du bruit
    noisy = struct.pack("<" + "h" * FRAME_SAMPLES, *([1300] * FRAME_SAMPLES))
    vad_auto = EnergyVAD(auto_calibrate_frames=5)
    for _ in range(5):
        assert vad_auto.feed(noisy) == (False, None)
    assert vad_auto.calibrated
    assert vad_auto.threshold_rms > 0.08
    # Le bruit ambiant ne doit plus déclencher la parole
    for _ in range(10):
        started_n, utt_n = vad_auto.feed(noisy)
        assert not started_n and utt_n is None


def test_mcp_server_protocol_and_tools() -> None:
    drv = FakeDriver()
    srv = DesktopAgentMCPServer(driver=drv)

    init_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "desktop-agent"

    list_resp = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"ui_apps", "ui_snapshot", "ui_act", "ui_screenshot", "ui_run_task", "ui_take_note"} <= names

    snap_resp = srv.handle_request(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "ui_snapshot", "arguments": {}}}
    )
    assert snap_resp is not None and not snap_resp["result"]["isError"]
    snap_data = json.loads(snap_resp["result"]["content"][0]["text"])
    assert snap_data["app"] == "dolphin" and snap_data["elements_count"] == 7

    # ui_act en dry-run par défaut ne doit jamais exécuter
    act_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "ui_act", "arguments": {"op": "click", "id": 6}},
        }
    )
    assert act_resp is not None
    act_data = json.loads(act_resp["result"]["content"][0]["text"])
    assert act_data["dry_run"] is True and act_data["executed"] is False
    assert act_data["policy"]["risk"] == "confirm"
    assert drv.executed_actions == []


def test_j4_contextual_shortcuts_policy_notes_and_hermes_queue(tmp_path) -> None:
    import pytest
    from desktop_agent.context_skills import (
        ActiveMediaContext,
        ContextualNoteWriter,
        HermesBridgeQueue,
        _assert_not_sacred,
        classify_url,
    )

    assert classify_url("https://www.youtube.com/watch?v=abc") == "youtube"
    assert classify_url("https://www.instagram.com/reel/XYZ/") == "instagram_reel"
    assert classify_url(None) == "desktop"

    # Tier 0 patterns J4
    note_act = match_instant_shortcut("Prends une note sur cette vidéo : le pipeline SSE est super rapide")
    assert note_act is not None and note_act[0].op == ActionOp.TAKE_NOTE
    assert "SSE" in (note_act[0].text or "")

    ingest_act = match_instant_shortcut("Ingère ce réel")
    assert ingest_act is not None and ingest_act[0].op == ActionOp.QUEUE_HERMES and ingest_act[0].target == "ingest_media"

    agenda_act = match_instant_shortcut("Ajoute dans mon agenda : kiné demain 18h")
    assert agenda_act is not None and agenda_act[0].op == ActionOp.QUEUE_HERMES and agenda_act[0].target == "calendar_event"

    # Policy : note & ingest SAFE, agenda CONFIRM (jamais d'écriture CalDAV silencieuse)
    policy = PolicyEngine(PolicyConfig(dry_run=True))
    assert policy.evaluate(note_act[0]).risk == RiskLevel.SAFE
    assert policy.evaluate(ingest_act[0]).risk == RiskLevel.SAFE
    assert policy.evaluate(agenda_act[0]).risk == RiskLevel.CONFIRM

    # Journal sacré strictement protégé
    with pytest.raises(PermissionError):
        _assert_not_sacred(tmp_path / "Journal des profondeurs📖" / "2026-12-17.md")

    # Écriture note YouTube -> La toile/ et Reel -> La toile/Réels/Réel - ...
    writer = ContextualNoteWriter(vault_root=tmp_path, citron_url="http://127.0.0.1:1", enable_ytdlp=False)
    yt_ctx = ActiveMediaContext("brave-browser", "Demo Skydive – YouTube – Brave", "https://youtu.be/abc", "youtube")
    res_yt = writer.create_note("Très bon exemple de latence vocale", context=yt_ctx, dry_run=False)
    assert res_yt.path.exists()
    assert res_yt.path.parent == tmp_path / "La toile"
    md = res_yt.path.read_text(encoding="utf-8")
    assert "status: actif" in md and "https://youtu.be/abc" in md and "latence vocale" in md

    reel_ctx = ActiveMediaContext("brave-browser", "Instagram", "https://www.instagram.com/reel/123/", "instagram_reel")
    res_reel = writer.create_note("Idée de montage", context=reel_ctx, title_hint="Montage rapide", dry_run=False)
    assert res_reel.path.exists()
    assert res_reel.path.parent == tmp_path / "La toile" / "Réels"
    assert res_reel.title.startswith("Réel - ")

    # File Hermès hors ligne
    q = HermesBridgeQueue(queue_file=tmp_path / "pending.jsonl")
    q.enqueue("ingest_media", "Ingère ce réel", context=reel_ctx)
    assert len(q.list_pending()) == 1
    assert q.list_pending()[0]["context"]["url"] == "https://www.instagram.com/reel/123/"
    assert q.clear() == 1
    assert q.list_pending() == []
