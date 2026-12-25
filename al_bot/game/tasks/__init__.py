"""自動化任務模組集合."""

from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.game.tasks.daily_hard import DailyHardTask
from al_bot.game.tasks.daily_raids import DailyRaidsTask
from al_bot.game.tasks.daily_routine import DailyRoutineTask, MissionClaimTask
from al_bot.game.tasks.dock_cleanup import DockCleanupTask
from al_bot.game.tasks.event_shop import EventShopTask
from al_bot.game.tasks.meta_assist import MetaAssistTask
from al_bot.game.tasks.opsi import OperationSirenTask
from al_bot.game.tasks.opsi_shop import OpsiShopTask
from al_bot.game.tasks.pvp import DailyPvpTask
from al_bot.game.tasks.research import ResearchTask

__all__ = [
    "BaseTask",
    "DailyHardTask",
    "DailyPvpTask",
    "DailyRaidsTask",
    "DailyRoutineTask",
    "DockCleanupTask",
    "EventShopTask",
    "MetaAssistTask",
    "MissionClaimTask",
    "OperationSirenTask",
    "OpsiShopTask",
    "ResearchTask",
    "TaskResult",
]
