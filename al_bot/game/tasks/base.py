"""任務基礎類別與執行結果結構."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from al_bot.game.navigator import GameNavigator


def seconds_to_daily_reset(now: datetime | None = None) -> float:
    """離半夜 12 點換日還有幾秒；換日後沒領的任務獎勵就沒了，也不會寄到信箱."""
    cur = now or datetime.now()
    midnight = (cur + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return (midnight - cur).total_seconds()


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
