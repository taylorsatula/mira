"""
Renders the long-term memories surfaced for this turn, and holds them.

`generate_content` reads `context['memories']` when the orchestrator supplies
it and otherwise re-renders the previous turn's list, so the section survives
a compose that carries no new surfacing. The same per-user cache backs
`get_cached_memories()`, which the orchestrator reads to decide whether last
turn's memories are still relevant.

The cache is per-user in memory and segment collapse does not flush it — the
trinket is stateless by base class for exactly that reason. That is correct
only while the orchestrator republishes every turn; a reader of the cache on
any other cadence sees memories from before the collapse.
"""
import html
import logging
from typing import List, Dict, Any, TYPE_CHECKING

from utils.untrusted_content import wrap_untrusted
from utils.user_context import get_current_user_id
from lt_memory.models import extract_link_bond
from utils.tag_parser import format_memory_id
from .base import EventAwareTrinket

if TYPE_CHECKING:
    from cns.integration.event_bus import EventBus
    from working_memory.core import WorkingMemory

logger = logging.getLogger(__name__)


class _LinkRenderState:
    """Per-render sets: who is a primary, what a passenger already showed, which pairs were printed."""

    __slots__ = ("primary_ids", "seen_passenger_ids", "seen_primary_pairs")

    def __init__(self, primary_ids: set[str]):
        self.primary_ids = primary_ids
        self.seen_passenger_ids: set[str] = set()
        self.seen_primary_pairs: set[frozenset[str]] = set()


class ProactiveMemoryTrinket(EventAwareTrinket):
    """
    Displays surfaced memories in the notification center.

    This trinket formats memories passed via context into
    a structured section for the sliding notification center.
    """

    variable_name = "relevant_memories"

    def __init__(self, event_bus: 'EventBus', working_memory: 'WorkingMemory'):
        """Initialize with per-user memory cache."""
        super().__init__(event_bus, working_memory)
        self._user_memories: dict[str, list[dict[str, Any]]] = {}

    def get_cached_memories(self) -> List[Dict[str, Any]]:
        """
        Get the currently cached memories for the active user.

        Used by the orchestrator for memory retention evaluation —
        previous turn's surfaced memories are evaluated for continued relevance.

        Returns:
            List of memory dicts from the previous turn
        """
        return self._user_memories.get(get_current_user_id(), [])
    
    def generate_content(self, context: Dict[str, Any]) -> str:
        """
        Generate memory content from context.

        Args:
            context: Update context containing 'memories' list

        Returns:
            Formatted memories section or empty string if no memories
        """
        user_id = get_current_user_id()

        if 'memories' in context:
            self._user_memories[user_id] = context['memories']

        memories = self._user_memories.get(user_id, [])
        if not memories:
            return ""

        memory_content = self._format_memories_for_prompt(memories)

        logger.debug(f"Formatted {len(memories)} memories for display")
        return memory_content
    
    def _format_memories_for_prompt(self, memories: List[Dict[str, Any]]) -> str:
        """Format memories as XML with their bonded neighbours."""
        if not memories:
            return ""

        parts = ["<surfaced_memories>"]
        state = _LinkRenderState(
            primary_ids={m.get('id', '') for m in memories if m.get('id')}
        )

        for memory in memories:
            parts.append(self._format_primary_memory_xml(memory, state))

        parts.append("</surfaced_memories>")
        return "\n".join(parts)

    def _format_primary_memory_xml(
        self,
        memory: Dict[str, Any],
        state: '_LinkRenderState',
    ) -> str:
        """Format a primary memory as XML with nested linked_memories."""
        from utils.timezone_utils import format_relative_time, parse_time_string, format_datetime

        raw_id = memory.get('id', '')
        formatted_id = format_memory_id(raw_id) if raw_id else 'unknown'
        text = memory.get('text', '')

        attrs = [f'id="{formatted_id}"']

        # A global row was written by another user on another instance: at this
        # user's boundary its text is external content, so it crosses the wrap
        # (which escapes markup itself) instead of the bare escape.
        is_global = memory.get('source') == 'global'

        # Mark global memories for clear identification — Mira must be able to recognize them as global.
        if is_global:
            attrs.append('source="global"')

        similarity = memory.get('similarity_score')
        if similarity is not None and similarity > 0.75:
            attrs.append(f'relevance="{int(similarity * 100)}"')

        parts = [f"<memory {' '.join(attrs)}>"]
        rendered_text = (
            wrap_untrusted(text, 'global_memory_shared') if is_global else html.escape(text)
        )
        parts.append(f"<text>{rendered_text}</text>")

        if memory.get('created_at'):
            created_dt = parse_time_string(memory['created_at'])
            relative_time = format_relative_time(created_dt)
            parts.append(f"<created>{relative_time}</created>")

        temporal_attrs = []
        if memory.get('expires_at'):
            expires_dt = parse_time_string(memory['expires_at'])
            expiry_date = format_datetime(expires_dt, 'date')
            temporal_attrs.append(f'expires="{expiry_date}"')
        if memory.get('happens_at'):
            happens_dt = parse_time_string(memory['happens_at'])
            event_date = format_datetime(happens_dt, 'date')
            temporal_attrs.append(f'happens="{event_date}"')
        if temporal_attrs:
            parts.append(f"<temporal {' '.join(temporal_attrs)}/>")

        annotations = memory.get('annotations', [])
        if annotations:
            parts.append("<annotations>")
            for ann in annotations:
                text = ann.get('text', '')
                created = ann.get('created_at', '')
                escaped_text = html.escape(text)
                if created:
                    ann_dt = parse_time_string(created)
                    relative = format_relative_time(ann_dt)
                    parts.append(f'<note added="{relative}">{escaped_text}</note>')
                else:
                    parts.append(f'<note>{escaped_text}</note>')
            parts.append("</annotations>")

        linked_memories = memory.get('linked_memories', [])
        if linked_memories:
            linked_context = self._format_linked_context(raw_id, linked_memories, state)
            if linked_context:
                parts.append(linked_context)

        parts.append("</memory>")
        return "\n".join(parts)

    def _format_linked_context(
        self,
        primary_id: str,
        linked_memories: List[Dict[str, Any]],
        state: '_LinkRenderState',
    ) -> str:
        """
        Format a primary's bonded neighbours as compact lines.

        Two shapes, because the bond is a relation between two visible things:

        - The neighbour is another surfaced primary. Both texts are already on
          the page, so the line carries only the reference and the bond. It is
          also exempt from the passenger cap — it holds its own place in the
          list — and rendered once per pair, under whichever primary comes first.
        - The neighbour is second-hand context. It gets its text, because
          nothing else on the page shows it, and its text is never repeated
          under a later primary.

        A pre-v2 edge carries its words under `type`; the bond read falls back
        to it so an old link renders with what it knows instead of an empty
        parenthesis.
        """
        if not linked_memories:
            return ""

        lines = []
        for linked in linked_memories:
            target_id = linked.get('id', '')
            if not target_id:
                continue

            link_meta = linked.get('link_metadata') or {}
            bond = extract_link_bond(link_meta)
            arrow = '\u2190' if link_meta.get('direction') == 'inbound' else '\u2192'
            label = f"{arrow} {html.escape(bond)}" if bond else ""
            formatted_id = format_memory_id(target_id)

            if target_id in state.primary_ids:
                if target_id == primary_id:
                    continue
                pair = frozenset((primary_id, target_id))
                if pair in state.seen_primary_pairs:
                    continue
                state.seen_primary_pairs.add(pair)
                lines.append(
                    f"Related: {formatted_id} ({label})" if label
                    else f"Related: {formatted_id}"
                )
                continue

            if target_id in state.seen_passenger_ids:
                continue
            state.seen_passenger_ids.add(target_id)

            text = html.escape(linked.get('text', ''))
            if label:
                lines.append(f"Also: {text} ({label}, {formatted_id})")
            else:
                lines.append(f"Also: {text} ({formatted_id})")

        return "<context>\n" + "\n".join(lines) + "\n</context>" if lines else ""
