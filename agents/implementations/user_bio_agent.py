"""
UserBioAgent -- cold 30-use-day background sweep that synthesizes the <user> bio.

Replaces the fixed 20-activity-day summary dump in portrait_service with an
agentic sweep across months of segment precis/summaries and stored memories.
Starting cold each cycle eliminates recursive drift: enduring facts are dense
in the record and rediscovered every run, while transient one-offs wash out.

Atomic publish: on_completion only overwrites users.portrait when the run ends
with status == 'success' and contains a non-empty <user_bio>...</user_bio>
block. Failed, timed-out, or unparseable runs leave the existing bio intact.
"""

from __future__ import annotations

import logging
import re
from typing import Any, TYPE_CHECKING

from agents.base import SidebarAgent, load_agent_prompt
from utils.user_context import get_current_user_id

if TYPE_CHECKING:
    from agents.sidebar import WorkItem
    from cns.integration.event_bus import EventBus
    from tools.repo import ToolRepository

logger = logging.getLogger(__name__)

_BIO_TAG_RE = re.compile(r"<user_bio>(.*?)</user_bio>", re.DOTALL)


def extract_user_bio(summary: str) -> str:
    """Extract the trimmed prose bio from <user_bio>...</user_bio> tags."""
    match = _BIO_TAG_RE.search(summary or "")
    return match.group(1).strip() if match else ""


class UserBioAgent(SidebarAgent):
    agent_id = "user_bio"
    model_config_name = "batch"
    available_tools = ["continuum_tool", "memory_tool"]
    inherit_base_prompt = False
    sanitize_untrusted_input = False
    max_iterations = 20
    overwatch_model_config_name = "fast"

    _PROGRESS_BAR_WIDTH = 20

    def __init__(self, tool_repo: 'ToolRepository'):
        super().__init__(tool_repo)

    def get_agent_prompt(self, work_item: 'WorkItem') -> str:
        return load_agent_prompt("user_bio_system.txt")

    def _iteration_status(self, iteration: int) -> str:
        if iteration > self.max_iterations:
            return (
                "# Research Progress\n\n"
                f"Turn {iteration} (grace)\n\n"
                "This is the final turn. Call sidebar_tool complete_task "
                "now with your structured findings and <user_bio>...</user_bio>."
            )
        width = self._PROGRESS_BAR_WIDTH
        filled = round(width * iteration / self.max_iterations)
        filled = max(0, min(width, filled))
        bar = "█" * filled + "░" * (width - filled)
        pct = round(100 * iteration / self.max_iterations)
        return (
            "# Research Progress\n\n"
            f"Turn {iteration} of {self.max_iterations}  "
            f"[{bar}]  {pct}%\n\n"
            "Wind down exploration and consolidate your findings before "
            "reaching 100%. Call sidebar_tool complete_task with your report "
            "and <user_bio>...</user_bio> block before the final turn."
        )

    def build_initial_message(self, work_item: 'WorkItem') -> str:
        activity_days = work_item.context.get("activity_days")
        is_bootstrap = bool(work_item.context.get("bootstrap"))
        mode_note = (
            "This is an early bootstrap bio for a newer user — keep it brief "
            "and only include what is clearly supported."
            if is_bootstrap
            else "This is a periodic 30-use-day refresh — cast a wide net across months of history."
        )
        return (
            f"Build a fresh, grounded user bio (activity_days={activity_days}).\n\n"
            f"{mode_note}\n\n"
            "Use continuum_tool (precis and summaries across diverse topics/timeframes) "
            "and memory_tool to gather verified, recurring facts across all 8 deliverables, "
            "then call sidebar_tool complete_task with your structured profile and final "
            "<user_bio>...</user_bio> block."
        )

    def on_completion(
        self,
        event_bus: 'EventBus',
        work_item: 'WorkItem',
        status: str,
        summary: str,
    ) -> None:
        if status == "success":
            bio = extract_user_bio(summary)
            if bio:
                user_id = get_current_user_id()
                activity_days = work_item.context.get("activity_days")
                try:
                    from cns.services.portrait_service import save_and_record_bio

                    save_and_record_bio(user_id, bio, activity_days=activity_days)
                    logger.info(
                        "UserBioAgent published bio for user %s (%d chars)",
                        user_id,
                        len(bio),
                    )
                except Exception:
                    logger.error(
                        "UserBioAgent failed to persist bio for user %s",
                        user_id,
                        exc_info=True,
                    )
            else:
                logger.warning(
                    "UserBioAgent completed without <user_bio> block; preserving existing bio"
                )
        else:
            logger.warning(
                "UserBioAgent ended with status=%s; preserving existing bio",
                status,
            )

        super().on_completion(event_bus, work_item, status, summary)
