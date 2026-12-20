"""任務基礎類別與執行結果結構."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from al_bot.game.navigator import GameNavigator


@dataclass
class TaskResult:
    """單一模組執行摘要."""

    name: str
    success: bool
    summary: str
    actions: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "success": self.success,
            "summary": self.summary,
            "actions": self.actions,
            "details": self.details,
        }


class BaseTask(ABC):
    """所有碧藍航線自動化任務的共同基底."""

    task_id: str = "base"
    display_name: str = "基礎任務"

    def __init__(self, nav: GameNavigator, config: dict[str, Any]) -> None:
        self.nav = nav
        self.device = nav.device
        self.vision = nav.vision
        self.config = config

    @abstractmethod
    def run(self) -> TaskResult:
        """執行任務並回傳結構化結果."""
