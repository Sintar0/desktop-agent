"""Orchestrateur cœur : Tier 0 -> Tier 1 AT-SPI2 -> Tier 2 Vision T11 -> Policy -> Multi-tours."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from desktop_agent.citron import LLMBackend, StreamMetrics
from desktop_agent.driver import OSDriver
from desktop_agent.policy import KillSwitch, PolicyEngine
from desktop_agent.safety_linux import AlwaysDenyConfirmer, Confirmer
from desktop_agent.schema import Action, ActionOp, ExecutionRecord, RiskLevel, UISnapshot
from desktop_agent.shortcuts import match_instant_shortcut
from desktop_agent.vision import VisionFrame, capture_screen_jpeg

VisionCapturer = Callable[[], VisionFrame]


@dataclass
class TurnReport:
    instruction: str
    tier: str
    snapshot: UISnapshot
    records: list[ExecutionRecord] = field(default_factory=list)
    stream_metrics: StreamMetrics | None = None
    vision_frame: VisionFrame | None = None
    total_ms: float = 0.0
    vision_fallback_recommended: bool = False
    aborted: bool = False
    done: bool = False
    asked: bool = False
    needs_vision: bool = False
    denied_by_user: bool = False


@dataclass
class TaskReport:
    instruction: str
    turns: list[TurnReport] = field(default_factory=list)
    total_ms: float = 0.0
    completed: bool = False
    aborted: bool = False


class DesktopAgentCore:
    """Boucle d'exécution minimale, pluggable, multi-tours et sûre par défaut (dry-run)."""

    def __init__(
        self,
        driver: OSDriver,
        llm: LLMBackend | None,
        policy: PolicyEngine | None = None,
        kill_switch: KillSwitch | None = None,
        confirmer: Confirmer | None = None,
        vision_capturer: VisionCapturer | None = None,
    ) -> None:
        self.driver = driver
        self.llm = llm
        self.policy = policy or PolicyEngine()
        self.kill_switch = kill_switch or KillSwitch()
        self.confirmer = confirmer or AlwaysDenyConfirmer()
        self.vision_capturer = vision_capturer or (lambda: capture_screen_jpeg(active_window=False))

    def run_turn(
        self,
        instruction: str,
        *,
        app_filter: str | None = None,
        snapshot: UISnapshot | None = None,
        history: list[str] | None = None,
        allow_vision_fallback: bool = False,
    ) -> TurnReport:
        t0 = time.perf_counter()
        if self.kill_switch.triggered:
            empty = snapshot or UISnapshot("none", "", None, [], time.monotonic(), 0.0)
            return TurnReport(instruction=instruction, tier="aborted", snapshot=empty, aborted=True)

        # 0) Tier 0 global (sans même attendre AT-SPI2 : ex. "Ouvre Dolphin", "Ouvre https://...")
        if not history:
            instant_global = match_instant_shortcut(instruction, snapshot)
            if instant_global is not None:
                empty_or_snap = snapshot or UISnapshot("global", "", None, [], time.monotonic(), 0.0, source="tier0")
                records, _, _, _, denied = self._process_actions(instant_global, empty_or_snap)
                return TurnReport(
                    instruction=instruction,
                    tier="tier0",
                    snapshot=empty_or_snap,
                    records=records,
                    total_ms=(time.perf_counter() - t0) * 1000.0,
                    aborted=self.kill_switch.triggered,
                    done=not denied,
                    denied_by_user=denied,
                )

        snap = snapshot if snapshot is not None else self.driver.snapshot(app_filter=app_filter)

        # 1) Tier 0 dépendant de l'app active (ex. raccourcis navigateur "nouvel onglet")
        if not history:
            instant_actions = match_instant_shortcut(instruction, snap)
            if instant_actions is not None:
                records, _, _, _, denied = self._process_actions(instant_actions, snap)
                return TurnReport(
                    instruction=instruction,
                    tier="tier0",
                    snapshot=snap,
                    records=records,
                    total_ms=(time.perf_counter() - t0) * 1000.0,
                    aborted=self.kill_switch.triggered,
                    done=not denied,
                    denied_by_user=denied,
                )

        if self.llm is None:
            if not snap.elements:
                return TurnReport(
                    instruction=instruction,
                    tier="tier2_needed",
                    snapshot=snap,
                    total_ms=(time.perf_counter() - t0) * 1000.0,
                    vision_fallback_recommended=True,
                )
            raise RuntimeError("Aucun backend LLM configuré pour traiter une requête Tier 1")

        # 2) Tier 1 (ou clavier/OS global même si l'arbre UI est vide : ~500 ms sans screenshot !)
        metrics = StreamMetrics()
        stream = self.llm.stream_actions(
            instruction,
            snap,
            history=history,
            kill_switch=self.kill_switch,
            metrics=metrics,
        )
        records, done, asked, needs_vision, denied = self._process_actions(stream, snap)

        # Si le LLM demande la vision (ou n'a émis aucune action sur un arbre vide), bascule immédiate Tier 2
        if needs_vision or (not records and not snap.elements and not self.kill_switch.triggered):
            if allow_vision_fallback and not self.kill_switch.triggered:
                return self._run_vision_turn(instruction, snap, history=history, t0=t0)
            return TurnReport(
                instruction=instruction,
                tier="tier2_needed",
                snapshot=snap,
                records=records,
                stream_metrics=metrics,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                vision_fallback_recommended=True,
                needs_vision=True,
            )

        return TurnReport(
            instruction=instruction,
            tier="tier1",
            snapshot=snap,
            records=records,
            stream_metrics=metrics,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            aborted=self.kill_switch.triggered or metrics.aborted,
            done=done,
            asked=asked,
            denied_by_user=denied,
        )

    def run_task(
        self,
        instruction: str,
        *,
        app_filter: str | None = None,
        max_steps: int = 5,
        step_settle_ms: float = 180.0,
        allow_vision_fallback: bool = True,
    ) -> TaskReport:
        """Boucle multi-tours : re-snapshot AT-SPI2 après chaque étape jusqu'à `done` ou arrêt."""
        t0 = time.perf_counter()
        turns: list[TurnReport] = []
        history: list[str] = []

        for step_idx in range(max_steps):
            if self.kill_switch.triggered:
                break
            turn = self.run_turn(
                instruction,
                app_filter=app_filter,
                history=history if history else None,
                allow_vision_fallback=allow_vision_fallback,
            )
            turns.append(turn)

            if turn.aborted or turn.done or turn.asked or turn.denied_by_user or not turn.records:
                break
            # En dry-run, l'écran ne change pas réellement : inutile de boucler plusieurs tours
            if self.policy.config.dry_run:
                break

            for rec in turn.records:
                if rec.executed:
                    history.append(f"{rec.action.op.value} {rec.target_desc}".strip())

            if step_idx + 1 < max_steps and step_settle_ms > 0:
                time.sleep(step_settle_ms / 1000.0)

        completed = bool(turns and turns[-1].done and not turns[-1].aborted)
        aborted = self.kill_switch.triggered or any(t.aborted for t in turns)
        return TaskReport(
            instruction=instruction,
            turns=turns,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            completed=completed,
            aborted=aborted,
        )

    def _run_vision_turn(
        self,
        instruction: str,
        base_snap: UISnapshot,
        *,
        history: list[str] | None,
        t0: float,
    ) -> TurnReport:
        assert self.llm is not None
        frame = self.vision_capturer()
        vision_snap = UISnapshot(
            app=base_snap.app,
            window=base_snap.window,
            pid=base_snap.pid,
            elements=[],
            captured_at=time.monotonic(),
            elapsed_ms=frame.capture_ms + frame.encode_ms,
            source="vision",
        )
        metrics = StreamMetrics()
        stream = self.llm.stream_vision_actions(
            instruction,
            frame,
            history=history,
            kill_switch=self.kill_switch,
            metrics=metrics,
        )
        records, done, asked, _, denied = self._process_actions(stream, vision_snap)
        return TurnReport(
            instruction=instruction,
            tier="tier2_vision",
            snapshot=vision_snap,
            records=records,
            stream_metrics=metrics,
            vision_frame=frame,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            aborted=self.kill_switch.triggered or metrics.aborted,
            done=done,
            asked=asked,
            denied_by_user=denied,
        )

    def _process_actions(
        self,
        actions: object,
        snapshot: UISnapshot,
    ) -> tuple[list[ExecutionRecord], bool, bool, bool, bool]:
        records: list[ExecutionRecord] = []
        dry_run = self.policy.config.dry_run
        done = False
        asked = False
        needs_vision = False
        denied_by_user = False

        for action in actions:  # type: ignore[attr-defined]
            if self.kill_switch.triggered:
                break
            a_t0 = time.perf_counter()
            decision = self.policy.evaluate(action, snapshot)
            target_desc = _describe_target(action, snapshot)
            executed = False
            error: str | None = None

            if action.op == ActionOp.DONE:
                done = True
            elif action.op == ActionOp.ASK:
                asked = True
            elif action.op == ActionOp.NEED_VISION:
                needs_vision = True
            elif not dry_run:
                permitted = decision.allowed
                if not permitted and decision.risk == RiskLevel.CONFIRM and decision.requires_confirmation:
                    permitted = self.confirmer.confirm(action, decision, target_desc)
                    if not permitted:
                        denied_by_user = True
                if permitted and not self.kill_switch.triggered:
                    try:
                        self.driver.execute(action, snapshot)
                        executed = True
                    except Exception as exc:
                        error = str(exc)

            records.append(
                ExecutionRecord(
                    action=action,
                    decision=decision,
                    executed=executed,
                    dry_run=dry_run,
                    elapsed_ms=(time.perf_counter() - a_t0) * 1000.0,
                    target_desc=target_desc,
                    error=error,
                )
            )

            if action.op in (ActionOp.DONE, ActionOp.ASK, ActionOp.NEED_VISION) or denied_by_user:
                break
        return records, done, asked, needs_vision, denied_by_user


def _describe_target(action: Action, snapshot: UISnapshot) -> str:
    if action.id is not None:
        el = snapshot.by_id(action.id)
        if el is not None:
            box = f" @({el.rect.x},{el.rect.y},{el.rect.w}x{el.rect.h})" if el.rect else ""
            return f'[{el.id}] {el.role} "{el.name}"{box}'
        return f"[{action.id}] <introuvable>"
    if action.x is not None and action.y is not None:
        return f"vision({action.x},{action.y})"
    if action.keys:
        return "+".join(action.keys)
    if action.text is not None:
        return repr(action.text)
    if action.target is not None:
        return action.target
    return ""
