"""History replay: REST history rows to scrollback blocks.

Pure — rows in, Rich renderables out, no I/O. Replayed text goes through
the same ``text.display_lines`` sanitize/tag-filter path as live turns and
uses the same ``transcript`` elements, so a replayed conversation looks like
a live one: a ``user`` row is the user's box, and the ``assistant`` and
``tool`` rows that share a ``turn_id`` (metadata) form one MIRA box — text,
a ``tool_line`` per tool row (``metadata.tool_name``, ``is_error``), the
tool-count footer, a paragraph break before text that follows earlier
text. Rows without a ``turn_id`` are a box each. A collapsed sentinel
(``metadata.status``) carries its segment's summary in ``content`` and
renders as the dim ``transcript.segment_summary`` block — in
``session_plus_summary`` mode the newest one is the block above the
replayed session, and when no active segment has messages it is the only
block. Active/paused boundaries, other roles, and rows with no displayable
text are skipped. Not recoverable from history: the reasoning view and the
``stopped`` row of a halted turn.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from rich.console import RenderableType
from rich.text import Text

from . import transcript
from .client import _is_sentinel
from .protocol import HistoryMessage
from .text import display_lines


def _display_text(content: object) -> str:
    """Extract displayable text from one row's content: a plain string, or a
    JSON-stringified array of provider content blocks (join the ``text``
    blocks; ``reasoning`` and ``tool_call`` blocks are not conversation)."""
    if not isinstance(content, str) or not content.strip():
        return ""
    try:
        parsed = json.loads(content)
    except ValueError:
        return content
    if not isinstance(parsed, list):
        return content
    # Only a non-empty list of typed blocks is provider content; anything
    # else is the user's own text that happens to parse as JSON.
    if not parsed or not all(isinstance(block, dict) and isinstance(block.get("type"), str) for block in parsed):
        return content
    parts = [
        block.get("text", "")
        for block in parsed
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    return "\n".join(str(part) for part in parts if isinstance(part, str) and part)


def _segment_summary(row: HistoryMessage) -> Text | None:
    """A collapsed sentinel as its summary block — its ``content`` is the
    segment's summary, its ``display_title`` the header. None for
    active/paused boundaries and for a collapsed row with nothing to show."""
    if row.metadata.get("status") != "collapsed":
        return None
    title = row.metadata.get("display_title")
    title = title if isinstance(title, str) else ""
    body = _display_text(row.content)
    if not title and not body:
        return None
    return transcript.segment_summary(title, body)


@dataclass
class _Reply:
    """MIRA's box for one turn while its rows are read."""

    turn_id: str | None
    bodies: list[Text] = field(default_factory=list)
    tools: set[str] = field(default_factory=set)
    shown: bool = False  # text already in the box: the next text starts a paragraph


def _close(reply: _Reply | None, blocks: list[RenderableType]) -> None:
    if reply is None or not reply.bodies:
        return
    if reply.tools:
        reply.bodies.append(transcript.reply_footer(len(reply.tools)))
    blocks.extend(transcript.mira_box(reply.bodies))


def replay_blocks(rows: list[HistoryMessage]) -> list[RenderableType]:
    """Scrollback blocks for one chronological run of history rows."""
    blocks: list[RenderableType] = []
    reply: _Reply | None = None
    for row in rows:
        if _is_sentinel(row):
            summary = _segment_summary(row)
            if summary is not None:
                _close(reply, blocks)
                reply = None
                blocks.append(summary)
            continue
        if row.role not in ("user", "assistant", "tool"):
            continue
        if row.role == "user":
            _close(reply, blocks)
            reply = None
            text = _display_text(row.content)
            if text:
                blocks.append(transcript.you(text))
            continue
        turn_id = row.metadata.get("turn_id")
        if not isinstance(turn_id, str):
            turn_id = None
        if reply is None or turn_id is None or turn_id != reply.turn_id:
            _close(reply, blocks)
            reply = _Reply(turn_id)
        if row.role == "tool":
            name = row.metadata.get("tool_name")
            if isinstance(name, str):
                arguments = row.metadata.get("tool_arguments")
                ok = not row.is_error
                reply.bodies.append(transcript.tool_line(
                    name, ok, arguments if isinstance(arguments, dict) else None, None
                ))
                if not ok and isinstance(row.content, str) and row.content.strip():
                    reply.bodies.append(transcript.tool_error(row.content))
                reply.tools.add(row.tool_call_id or row.id)
            continue
        lines = display_lines(_display_text(row.content))
        if lines:
            reply.bodies.append(transcript.mira_lines([""] + lines if reply.shown else lines))
            reply.shown = True
    _close(reply, blocks)
    return blocks
