"""Schémas de données partagés entre drivers OS, policy, LLM et orchestrateur."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


@dataclass(slots=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    def valid(self) -> bool:
        return self.w > 0 and self.h > 0


@dataclass(slots=True)
class UIElement:
    """Élément interactif filtré de l'arbre d'accessibilité (Tier 1)."""

    id: int
    role: str
    name: str
    value: str = ""
    states: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
    rect: Rect | None = None
    is_password: bool = False
    # Référence interne opaque au driver OS (ex. objet Atspi.Accessible) — jamais sérialisée.
    _handle: Any = field(default=None, repr=False, compare=False)

    def to_compact_line(self) -> str:
        parts = [f"[{self.id}] {self.role}"]
        if self.name:
            parts.append(f'"{_clip(self.name, 60)}"')
        if self.is_password:
            parts.append("val=<REDACTED>")
        elif self.value:
            parts.append(f'val="{_clip(self.value, 48)}"')
        if self.states:
            parts.append(f"({','.join(self.states)})")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "name": self.name,
            "value": "<REDACTED>" if self.is_password else self.value,
            "states": list(self.states),
            "actions": list(self.actions),
            "rect": (
                {"x": self.rect.x, "y": self.rect.y, "w": self.rect.w, "h": self.rect.h}
                if self.rect
                else None
            ),
        }


@dataclass(slots=True)
class UISnapshot:
    """Instantané texte compact de la fenêtre active ou ciblée."""

    app: str
    window: str
    pid: int | None
    elements: list[UIElement]
    captured_at: float
    elapsed_ms: float
    visited_nodes: int = 0
    truncated: bool = False
    source: str = "atspi"
    open_windows: list[str] = field(default_factory=list)

    def render_text(self) -> str:
        header = f"ACTIVE WINDOW: [{self.app}] {_clip(self.window, 90)}"
        lines = [header]
        if self.open_windows:
            lines.append("OPEN WINDOWS:")
            lines.extend(f"  - {w}" for w in self.open_windows[:12])
        if not self.elements:
            lines.append("UI ELEMENTS: (aucun élément AT-SPI2 — utilise raccourcis clavier / primitives KWin ou need_vision)")
            return "\n".join(lines)
        lines.append("UI ELEMENTS:")
        lines.extend(el.to_compact_line() for el in self.elements)
        if self.truncated:
            lines.append("... (tronqué par budget)")
        return "\n".join(lines)

    def estimate_tokens(self) -> int:
        # Approximation conservative pour tokenizer BPE FR/EN (~3.5 chars/token)
        text = self.render_text()
        return max(1, int(len(text) / 3.5))

    def by_id(self, element_id: int) -> UIElement | None:
        for el in self.elements:
            if el.id == element_id:
                return el
        return None


class ActionOp(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    TYPE = "type"
    HOTKEY = "hotkey"
    KEY = "key"
    SCROLL = "scroll"
    FOCUS_APP = "focus_app"
    MINIMIZE_APP = "minimize_app"
    CLOSE_APP = "close_app"
    OPEN_URL = "open_url"
    OPEN_APP = "open_app"
    TAKE_NOTE = "take_note"
    QUEUE_HERMES = "queue_hermes"
    WAIT = "wait"
    NEED_VISION = "need_vision"
    ASK = "ask"
    DONE = "done"


@dataclass(slots=True)
class Action:
    """Action atomique émise par Tier 0 ou par le flux JSONL SSE du LLM."""

    op: ActionOp
    id: int | None = None
    x: int | None = None
    y: int | None = None
    text: str | None = None
    keys: list[str] = field(default_factory=list)
    direction: str | None = None
    amount: int | None = None
    target: str | None = None
    reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Action":
        raw_op = str(data.get("op", "")).strip().lower()
        op = ActionOp(raw_op)
        raw_id = data.get("id")
        el_id = int(raw_id) if raw_id is not None else None
        raw_x = data.get("x")
        raw_y = data.get("y")
        raw_keys = data.get("keys") or []
        if isinstance(raw_keys, str):
            raw_keys = [k.strip() for k in raw_keys.split("+") if k.strip()]
        raw_amount = data.get("amount")
        return cls(
            op=op,
            id=el_id,
            x=int(round(float(raw_x))) if raw_x is not None else None,
            y=int(round(float(raw_y))) if raw_y is not None else None,
            text=str(data["text"]) if data.get("text") is not None else None,
            keys=[str(k) for k in raw_keys],
            direction=str(data["direction"]) if data.get("direction") is not None else None,
            amount=int(raw_amount) if raw_amount is not None else None,
            target=str(data["target"]) if data.get("target") is not None else None,
            reason=str(data.get("reason", "")),
            raw=dict(data),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op.value}
        if self.id is not None:
            out["id"] = self.id
        if self.x is not None and self.y is not None:
            out["x"] = self.x
            out["y"] = self.y
        if self.text is not None:
            out["text"] = self.text
        if self.keys:
            out["keys"] = self.keys
        if self.direction is not None:
            out["direction"] = self.direction
        if self.amount is not None:
            out["amount"] = self.amount
        if self.target is not None:
            out["target"] = self.target
        if self.reason:
            out["reason"] = self.reason
        return out


class RiskLevel(str, Enum):
    SAFE = "safe"
    CONFIRM = "confirm"
    DENY = "deny"


@dataclass(slots=True)
class PolicyDecision:
    risk: RiskLevel
    allowed: bool
    reason: str
    requires_confirmation: bool = False


@dataclass(slots=True)
class ExecutionRecord:
    action: Action
    decision: PolicyDecision
    executed: bool
    dry_run: bool
    elapsed_ms: float
    target_desc: str = ""
    error: str | None = None


def _clip(text: str, limit: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1] + "…"
