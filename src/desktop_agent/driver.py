"""Interface OSDriver mince et FakeDriver pour les tests sans toucher au bureau."""

from __future__ import annotations

import time
from typing import Protocol

from desktop_agent.schema import Action, UIElement, UISnapshot


class OSDriver(Protocol):
    """Contrat minimal implémenté par chaque driver OS (Linux AT-SPI2, futur Windows UIA)."""

    name: str

    def list_apps(self) -> list[dict[str, object]]:
        """Liste les applications et fenêtres visibles sur le bus d'accessibilité."""
        ...

    def snapshot(
        self,
        *,
        app_filter: str | None = None,
        max_elements: int = 120,
        max_depth: int = 14,
        time_budget_ms: float = 80.0,
    ) -> UISnapshot:
        """Capture un instantané compact de la fenêtre active ou de l'app filtrée."""
        ...

    def execute(self, action: Action, snapshot: UISnapshot | None = None) -> str:
        """Exécute une action OS (ne doit jamais être appelé en dry-run)."""
        ...


class FakeDriver:
    """Driver simulé pour tester orchestrateur, policy et SSE sans effets de bord."""

    name = "fake"

    def __init__(self, snapshot: UISnapshot | None = None) -> None:
        self._snapshot = snapshot or UISnapshot(
            app="dolphin",
            window="rushs_bruts — Dolphin",
            pid=1234,
            elements=[
                UIElement(id=1, role="btn", name="Précédent", actions=("press",)),
                UIElement(id=2, role="btn", name="Suivant", actions=("press",)),
                UIElement(id=3, role="btn", name="Rechercher", actions=("press",)),
                UIElement(
                    id=4,
                    role="edit",
                    name="Filtre",
                    value="",
                    states=("focused",),
                ),
                UIElement(id=5, role="item", name="rush_sanofi_01.mp4", actions=("press",)),
                UIElement(id=6, role="btn", name="Supprimer", actions=("press",)),
                UIElement(
                    id=7,
                    role="pwd",
                    name="Mot de passe",
                    value="",
                    is_password=True,
                ),
            ],
            captured_at=time.monotonic(),
            elapsed_ms=4.2,
            visited_nodes=42,
            source="fake",
        )
        self.executed_actions: list[Action] = []

    def list_apps(self) -> list[dict[str, object]]:
        return [
            {
                "app": self._snapshot.app,
                "pid": self._snapshot.pid,
                "windows": [{"name": self._snapshot.window, "active": True, "showing": True}],
            }
        ]

    def snapshot(
        self,
        *,
        app_filter: str | None = None,
        max_elements: int = 120,
        max_depth: int = 14,
        time_budget_ms: float = 80.0,
    ) -> UISnapshot:
        return self._snapshot

    def execute(self, action: Action, snapshot: UISnapshot | None = None) -> str:
        self.executed_actions.append(action)
        return f"fake_executed:{action.op.value}"
