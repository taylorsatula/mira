"""
Viewcard tool — appends one immutable card to the browser's artifact lane.

The card is the tool result itself: `run()` returns `{"success": True,
"card": {...}}`, and the browser builds the card from that JSON wherever it
already receives tool results — the live `tool_completed` frame and the
history row whose `metadata.tool_name` is `viewcard_tool`. No other server
code knows a card exists. The terminal client shows the call as an ordinary
tool row.

Both browser paths parse the same `json.dumps(result)` string, and the
orchestrator cuts any persisted tool result longer than `TOOL_RESULT_MAX_CHARS`
mid-JSON. A card over that bound would render live and silently vanish on
reload, so `run()` refuses it with a shorten-and-retry error instead.
"""

from __future__ import annotations

import json
from datetime import date as CalendarDate, timedelta
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tools.implementations.viewcard_content import normalize_content
from tools.repo import Tool
from tools.registry import registry
from utils.user_context import get_current_segment_id


class ViewcardToolConfig(BaseModel):
    """Configuration for the viewcard_tool tool."""

    enabled: bool = Field(default=True, description="Whether this tool is enabled by default")


registry.register("viewcard_tool", ViewcardToolConfig)


class CardDataModel(BaseModel):
    """Strict base for structured card data."""

    model_config = ConfigDict(extra="forbid")


class ConfirmationCardData(CardDataModel):
    """Durable confirmation copy."""

    message: str = Field(min_length=1, description="Literal confirmation sentence shown on the card")
    icon: str | None = Field(default=None, description="One emoji or symbol shown in the seal; omit for a check mark")


class NotificationCardData(CardDataModel):
    """Durable informational or warning copy."""

    message: str = Field(min_length=1, description="Literal notice sentence shown on the card")
    level: Literal["info", "success", "warning", "error"]


class CalendarActivity(CardDataModel):
    """One visible day of calendar activity."""

    date: CalendarDate = Field(description="ISO calendar date YYYY-MM-DD inside the visible range")
    dots: int = Field(default=1, ge=1, le=3, description="One to three activity dots for this day")


class CalendarCardData(CardDataModel):
    """A 7-day or month calendar with activity dots supplied by the caller."""

    view: Literal["seven_days", "month"] = Field(
        description="'seven_days' renders anchor_date through the next six days; 'month' renders anchor_date's full month"
    )
    anchor_date: CalendarDate = Field(
        description="ISO date YYYY-MM-DD: first visible day for seven_days, or any date in the visible month"
    )
    activities: list[CalendarActivity] = Field(
        default_factory=list,
        description="Days that carry activity dots; every date must fall inside the visible range",
    )

    @model_validator(mode="after")
    def validate_activity_dates(self) -> "CalendarCardData":
        """Refuse dots the renderer would have no cell for."""
        start_date, end_date = _calendar_window(self.anchor_date, self.view)
        for activity in self.activities:
            if not start_date <= activity.date <= end_date:
                raise ValueError(
                    f"Calendar activity date {activity.date.isoformat()} is outside the visible range "
                    f"{start_date.isoformat()} to {end_date.isoformat()}"
                )
        return self


class ContentCardData(CardDataModel):
    """Canonical content payload returned after server validation."""

    content: str = Field(description="Literal text or canonical validated HTML")
    content_mode: Literal["text", "html"] = Field(description="Canonical browser rendering mode")


StructuredCardData = Annotated[
    ConfirmationCardData | NotificationCardData | CalendarCardData,
    Field(description="Typed data whose model must match card_type"),
]

_DATA_MODEL_BY_CARD_TYPE: dict[str, type[CardDataModel]] = {
    "confirmation": ConfirmationCardData,
    "notification": NotificationCardData,
    "calendar": CalendarCardData,
}


class CardAction(BaseModel):
    """A conversational action displayed on a card."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, description="Literal button label")
    prompt: str = Field(
        min_length=1,
        description="Exact user message sent as a new chat turn when the user presses the button",
    )


class ViewcardRequest(BaseModel):
    """One immutable card append request."""

    model_config = ConfigDict(extra="forbid")

    card_type: Literal["content", "confirmation", "notification", "calendar"] = Field(
        description=(
            "'content' renders your own text, markdown, or HTML body; 'confirmation' and "
            "'notification' render one sentence; 'calendar' renders a day grid with activity dots"
        )
    )
    title: str = Field(min_length=1, description="Literal card heading")
    data: StructuredCardData | None = Field(
        default=None,
        description="Required for confirmation, notification, and calendar cards; omit for content cards",
    )
    content: str | None = Field(
        default=None,
        description="Content-card body; required only when card_type is content",
    )
    content_mode: Literal["text", "markdown", "html"] | None = Field(
        default=None,
        description=(
            "Required only when card_type is content. html allows a fixed tag and attribute allowlist "
            "plus <style>; links must be absolute http(s), images must be base64 data URIs, and CSS "
            "may reference only local url(#fragment) targets"
        ),
    )
    supersedes_card_id: str | None = Field(
        default=None,
        description="card_id of an older card this one replaces; the older card is marked superseded",
    )
    actions: list[CardAction] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_card_payload(self) -> "ViewcardRequest":
        """Require the one payload shape selected by card_type."""
        if self.card_type == "content":
            if self.content is None or self.content_mode is None:
                raise ValueError("content cards require content and content_mode")
            if self.data is not None:
                raise ValueError("content cards use content, not data")
            return self

        if self.data is None:
            raise ValueError(f"{self.card_type} cards require typed data")
        if self.content is not None or self.content_mode is not None:
            raise ValueError(f"{self.card_type} cards use data, not content")
        expected_type = _DATA_MODEL_BY_CARD_TYPE[self.card_type]
        if not isinstance(self.data, expected_type):
            # The union picks a member by shape, not by card_type, so a payload
            # meant for one type can parse as another; validating against the
            # card_type's own model yields the error that names what is missing.
            self.data = expected_type.model_validate(self.data.model_dump())
        return self


def _calendar_window(anchor_date: CalendarDate, view: Literal["seven_days", "month"]) -> tuple[CalendarDate, CalendarDate]:
    """Return the inclusive visible date range for one calendar card."""
    if view == "seven_days":
        return anchor_date, anchor_date + timedelta(days=6)
    month_start = anchor_date.replace(day=1)
    next_month = (month_start.replace(day=28) + timedelta(days=4)).replace(day=1)
    return month_start, next_month - timedelta(days=1)


class ViewcardTool(Tool):
    """Validate and return one append-only card for the current segment."""

    name = "viewcard_tool"
    simple_description = (
        "Show the user a card in the browser's artifact lane: your own text, markdown, or HTML, "
        "a confirmation, a notification, or a calendar, with optional reply buttons."
    )
    # Card append order is user-visible and must match provider and history order.
    parallel_safe = False
    tool_schema = {
        "name": "viewcard_tool",
        "description": (
            "Append one immutable card to the artifact lane of the user's browser window, beside "
            "the conversation. Use it for content that reads badly as chat text: tables, "
            "structured summaries, diagrams, reference material the user will look back at. "
            "A card exists only when this call succeeds. Cards are immutable: to change one, "
            "append a new card with supersedes_card_id set to the old card's card_id from its "
            "tool result. Each new card collapses the previous one. Each action is a button that "
            "sends its prompt as the user's next message. The terminal client does not render "
            "cards; there the user sees only that the tool ran."
        ),
        "input_schema": ViewcardRequest.model_json_schema(),
    }

    def run(self, **kwargs: object) -> dict[str, object]:
        """Return one canonical card or raise an actionable validation error."""
        from cns.services.orchestrator import TOOL_RESULT_MAX_CHARS

        request = ViewcardRequest.model_validate(kwargs)
        segment_id = get_current_segment_id()
        if segment_id is None:
            raise RuntimeError("viewcard_tool requires an active conversation segment")

        if request.card_type == "content":
            assert request.content is not None
            assert request.content_mode is not None
            canonical_content, canonical_mode = normalize_content(request.content, request.content_mode)
            data = ContentCardData(content=canonical_content, content_mode=canonical_mode).model_dump()
        else:
            assert request.data is not None
            data = request.data.model_dump(mode="json")

        result: dict[str, object] = {
            "success": True,
            "card": {
                "card_id": f"vcd_{uuid4().hex}",
                "segment_id": segment_id,
                "supersedes_card_id": request.supersedes_card_id,
                "card_type": request.card_type,
                "title": request.title,
                "data": data,
                "actions": [action.model_dump() for action in request.actions],
            },
        }
        # CROSS-FILE-COUPLING: cns/services/tool_loop.py serializes a dict result with
        # this exact json.dumps call; the measured length must be the persisted one.
        serialized_length = len(json.dumps(result))
        if serialized_length > TOOL_RESULT_MAX_CHARS:
            raise ValueError(
                f"Card is {serialized_length} characters once serialized; the limit is "
                f"{TOOL_RESULT_MAX_CHARS}. Shorten the content or split it across several cards."
            )
        return result
