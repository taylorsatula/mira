"""
MemoryCuratorAgent -- agentic memory-graph curation on the SidebarAgent base.

One class, two modes, selected per work item by `work_item.context['mode']`:
  - 'integration': a segment just collapsed; tend each new memory (link /
    merge / stand-alone) before the user's next conversation. Spawned at the
    collapse hook.
  - 'floor': a random sample of low-value memories not tended in a while;
    walk each one's neighbourhood and either fold its knowledge into a living
    memory or archive it. Dispatcher-driven on a use-day cadence.

`get_agent_prompt` and `build_initial_message` raise ValueError on any other
mode, which the base `run()` turns into a 'failed' exit -- a mis-keyed producer
fails loud instead of running the wrong rubric.

The context shapes are the TypedDicts in this module (`CandidateRef`,
`NewMemory`, `IntegrationContext`, `FloorMemory`, `FloorContext`): producers
populate exactly those fields. `candidate_hints` is keyed by the new memory's
full UUID string, and a mismatch renders "(none)" for every hint without
raising. Two identity forms ride the shapes on purpose: a discovery-side
`CandidateRef.memory_id` is a SHORT id, while `NewMemory`/`FloorMemory`
memory_ids are FULL UUID strings, because `on_completion` stamps
`last_tended_at` from them and a short id is an irreversible prefix.
`_build_integration_message` and `_build_floor_message` show the model only
the short form, the one memory_tool's results speak; memory_tool refuses a
short id that matches more than one memory and names each match's full UUID.

This agent authors every bond it writes: about three words saying why two
memories belong together. Deterministic discovery hands it candidates with
their texts; the words are the judgment here, and a link without a bond is not
a link. It never creates memories -- `CURATOR_MEMORY_SCHEMA` excludes
`create_memory` and `touch` -- so curation cannot manufacture silt, and the
curator's own attention is not recorded as conversational uptake.

`on_completion` stamps `last_tended_at` only on `status == 'success'`; that
stamp is what the floor trigger samples against, so a failed run leaving
memories un-tended is correct (they age back in through the never-tended
branch). A stamp failure is swallowed with a log line: it must never report a
successful curation run as failed.
"""
import logging
from typing import Any, TypedDict, TYPE_CHECKING

from agents.base import SidebarAgent, load_agent_prompt
from tools.implementations.memory_tool import CURATOR_MEMORY_SCHEMA

if TYPE_CHECKING:
    from cns.integration.event_bus import EventBus
    from agents.sidebar import WorkItem
    from tools.repo import ToolRepository

logger = logging.getLogger(__name__)


# Work-item context contract
# These TypedDicts are the contract between the triggers (MemoryFloorTrigger,
# segment-collapse spawn) and this agent. The triggers populate
# work_item.context to one of these shapes; build_initial_message renders it
# for the LLM and on_completion reads the memory IDs back out to stamp
# last_tended_at.
#
# Full UUID strings are carried (not short IDs) because last_tended_at updates
# need full UUIDs and short IDs are an irreversible prefix. build_initial_message
# renders only the mem_XXXXXXXX form: a model copying a 36-character UUID can
# mis-copy its tail, and memory_tool resolves the short form unless it collides.

class CandidateRef(TypedDict):
    """A pre-computed candidate relationship for the agent to judge.

    Deterministic discovery (LinkingService.find_candidate_hints +
    extraction-time related_memory_ids) produces these. The discovery code can
    see that two memories touch; it cannot say HOW they relate -- those words
    are the agent's job. `text` is carried inline so judging a candidate never
    costs a search iteration.
    """
    memory_id: str               # SHORT id (mem_XXXXXXXX) — discovery-side pointer to an existing memory
    text: str
    bond: str
    discovery_signal: str
    similarity: float | None


class ExistingLink(TypedDict):
    """One edge a floor memory already has, for the fold-or-archive judgment."""
    memory_id: str               # SHORT id of the counterparty
    bond: str
    direction: str               # "outbound" | "inbound"
    text: str


class NewMemory(TypedDict):
    """A freshly extracted memory for the integration agent to tend."""
    memory_id: str               # FULL UUID string — on_completion's last_tended stamp; the model sees only its short form
    text: str


class IntegrationContext(TypedDict):
    """work_item.context shape for mode='integration'."""
    mode: str                    # "integration"
    segment_id: str
    new_memories: list[NewMemory]
    candidate_hints: dict[str, list[CandidateRef]]  # full-UUID-string(new memory) -> candidates


class FloorMemory(TypedDict):
    """A sampled low-value memory for the floor agent to triage."""
    memory_id: str               # FULL UUID string — on_completion's last_tended stamp; the model sees only its short form
    text: str
    importance_score: float
    existing_links: list[ExistingLink]
    candidate_hints: list[CandidateRef]


class FloorContext(TypedDict):
    """work_item.context shape for mode='floor'."""
    mode: str                    # "floor"
    memories: list[FloorMemory]


class MemoryCuratorAgent(SidebarAgent):
    """Agentic curator of the memory graph (integration + floor modes)."""

    agent_id = "memory_curator"
    # Curation judgment shares the chat substrate rather than having its own
    # route -- it is the same kind of reflective work, on the same model.
    model_config_name = "batch"
    available_tools = ["memory_tool"]  # sidebar_tool auto-appended by the base

    # The curator operates on existing memories only -- never creates new ones.
    # This override replaces the memory_tool schema handed to the LLM with a
    # surface that excludes create_memory (prevents manufactured silt).
    tool_schema_overrides = {"memory_tool": CURATOR_MEMORY_SCHEMA}

    # Self-contained rubric prompts (include their own loop/complete_task framing).
    inherit_base_prompt = False

    # The rubric drives early complete_task; this ceiling is generous
    # enough for ~8 memories (multiple tool calls per turn).
    max_iterations = 8

    # No sentry gate in v2 -- the floor trigger bounds volume via deterministic
    # SQL heuristics; the agent judges the surfaced items. No overwatch -- the
    # trinket completion event is the observability surface.
    sanitize_untrusted_input = False

    def __init__(self, tool_repo: 'ToolRepository'):
        super().__init__(tool_repo)

    def get_agent_prompt(self, work_item: 'WorkItem') -> str:
        mode = work_item.context.get('mode')
        if mode == 'integration':
            return load_agent_prompt("memory_curator_integration.txt")
        if mode == 'floor':
            return load_agent_prompt("memory_curator_floor.txt")
        raise ValueError(
            f"MemoryCuratorAgent: work_item.context['mode'] must be "
            f"'integration' or 'floor', got {mode!r}"
        )

    def build_initial_message(self, work_item: 'WorkItem') -> str:
        mode = work_item.context.get('mode')
        if mode == 'integration':
            return self._build_integration_message(work_item)
        if mode == 'floor':
            return self._build_floor_message(work_item)
        raise ValueError(
            f"MemoryCuratorAgent: work_item.context['mode'] must be "
            f"'integration' or 'floor', got {mode!r}"
        )

    def _build_integration_message(self, work_item: 'WorkItem') -> str:
        ctx: IntegrationContext = work_item.context  # type: ignore[assignment]
        segment_id = ctx.get('segment_id', 'unknown')
        new_memories: list[NewMemory] = ctx.get('new_memories', [])
        hints: dict[str, list[CandidateRef]] = ctx.get('candidate_hints', {})

        lines: list[str] = [
            f"You are tending {len(new_memories)} new "
            f"{'memories' if len(new_memories) != 1 else 'memory'} from segment "
            f"{segment_id} (integration mode).",
            "",
            "For each, candidate hints are pre-computed suggestions of existing "
            "memories that might relate; each shows the candidate's own text. "
            "Evaluate each hint, optionally use memory_tool search to confirm or "
            "expand the neighborhood, then decide: MERGE, LINK (with a ~3-word "
            "bond), or STAND ALONE. Decide every memory, then call sidebar_tool "
            "complete_task.",
            "",
            "Pass each memory's mem_XXXXXXXX id exactly as shown to "
            "memory_tool operations.",
            "",
        ]

        for mem in new_memories:
            full_id = mem['memory_id']
            lines.append(f"## {_short(full_id)}")
            lines.append(mem['text'].strip())
            lines.append("")

            mem_hints = hints.get(full_id, [])
            if not mem_hints:
                lines.append("Candidate hints: (none — search if you suspect a duplicate)")
            else:
                lines.append("Candidate hints:")
                for h in mem_hints:
                    header = [f"- {h['memory_id']} [{h['discovery_signal']}]"]
                    if h.get('similarity') is not None:
                        header.append(f"(sim {h['similarity']:.2f})")
                    if h.get('bond'):
                        header.append(f"[hint bond: \"{h['bond']}\"]")
                    text = (h.get('text') or '').strip()
                    lines.append(f"{' '.join(header)}: {text}" if text else " ".join(header))
            lines.append("")

        return "\n".join(lines).strip()

    def _build_floor_message(self, work_item: 'WorkItem') -> str:
        ctx: FloorContext = work_item.context  # type: ignore[assignment]
        memories: list[FloorMemory] = ctx.get('memories', [])

        lines: list[str] = [
            f"You are tending {len(memories)} low-value "
            f"{'memories' if len(memories) != 1 else 'memory'} sampled from the "
            "store (floor mode).",
            "",
            "Each one has decayed to the bottom of the store: nothing has "
            "reached for it in a long time. The question is not whether it is "
            "true — it is whether its knowledge still lives somewhere. For each, inspect the "
            "neighbourhood shown (its existing links and nearby memories, with "
            "texts), search if you need more, then decide:"
            "\n  1. FOLD via memory_tool merge_memories — the knowledge genuinely "
            "belongs inside a living memory and can be folded in without "
            "distorting it. After folding, optionally author a fresh bond "
            "(link_memories) to any neighbour whose relationship changed, or "
            "leave those edges separate."
            "\n  2. ARCHIVE via memory_tool archive — there is nowhere the "
            "knowledge belongs without shoehorning it in, or the fact is "
            "redundant, stale, trivial, or replaced. Archiving is a good "
            "outcome for a memory that has sunk this far."
            "\n  3. SALVAGE via memory_tool link_memories with a ~3-word bond — "
            "rare: the memory is worth keeping on its own and merely lacked a "
            "link to a living neighbourhood."
            "\nDecide every memory, then call sidebar_tool complete_task.",
            "",
            "Pass each memory's mem_XXXXXXXX id exactly as shown to "
            "memory_tool operations.",
            "",
        ]

        for mem in memories:
            score = mem.get('importance_score', 0.0)
            lines.append(f"## {_short(mem['memory_id'])} (score {score:.2f})")
            lines.append(mem['text'].strip())

            existing = mem.get('existing_links') or []
            if existing:
                lines.append("Existing links:")
                for link in existing:
                    arrow = "\u2190" if link.get('direction') == 'inbound' else "\u2192"
                    bond = link.get('bond') or ''
                    label = f"{arrow} {bond}" if bond else arrow
                    lines.append(
                        f"  - {link['memory_id']} ({label}): {(link.get('text') or '').strip()}"
                    )
            else:
                lines.append("Existing links: (none)")

            candidates = mem.get('candidate_hints') or []
            if candidates:
                lines.append("Nearby memories:")
                for h in candidates:
                    header = [f"  - {h['memory_id']} [{h['discovery_signal']}]"]
                    if h.get('similarity') is not None:
                        header.append(f"(sim {h['similarity']:.2f})")
                    text = (h.get('text') or '').strip()
                    lines.append(f"{' '.join(header)}: {text}" if text else " ".join(header))
            lines.append("")

        return "\n".join(lines).strip()

    def on_completion(
        self,
        event_bus: 'EventBus',
        work_item: 'WorkItem',
        status: str,
        summary: str,
    ) -> None:
        """Stamp tended memories and publish a completion event.

        Only stamps last_tended_at on a successful run. A failed/timeout run
        leaves memories un-tended so the floor trigger re-samples them later
        (new memories stay NULL until tended and age into floor eligibility
        via the NULL+age branch).
        """
        tended_uuids = self._tended_uuids_for_status(work_item, status)
        if tended_uuids:
            self._stamp_tended(tended_uuids)

        super().on_completion(event_bus, work_item, status, summary)

    def _tended_uuids_for_status(
        self, work_item: 'WorkItem', status: str
    ) -> list[Any]:
        """Return the full UUIDs to stamp, or [] if the run shouldn't stamp."""
        if status != 'success':
            return []

        mode = work_item.context.get('mode')
        if mode == 'integration':
            raw = [m['memory_id'] for m in work_item.context.get('new_memories', [])]
        elif mode == 'floor':
            raw = [m['memory_id'] for m in work_item.context.get('memories', [])]
        else:
            return []

        uuids: list[Any] = []
        for mid in raw:
            try:
                from uuid import UUID
                uuids.append(UUID(mid))
            except (ValueError, TypeError):
                logger.warning(
                    "MemoryCuratorAgent: skipping unparseable memory_id %r in "
                    "last_tended stamp", mid,
                )
        return uuids

    def _stamp_tended(self, uuids: list[Any]) -> None:
        """Stamp last_tended_at on the tended memories (RLS-scoped, ambient user)."""
        try:
            from utils.database_session_manager import get_shared_session_manager
            from lt_memory.db_access import LTMemoryDB
            db = LTMemoryDB(get_shared_session_manager())
            db.update_last_tended(uuids)
        except Exception:
            # Observability only — never let the stamp failure mask a
            # successful curation run. Un-stamped memories will re-surface via
            # the floor trigger's NULL+age branch.
            logger.exception("MemoryCuratorAgent: last_tended stamp failed")

    def _get_completion_trinket(self) -> str:
        return 'SubagentResultsTrinket'

    def _build_completion_context(
        self,
        status: str,
        summary: str,
        work_item: 'WorkItem',
    ) -> dict[str, Any]:
        ctx: dict[str, Any] = {
            'task_id': work_item.item_id,
            'status': status,
            'agent_type': 'memory_curator',
            'mode': work_item.context.get('mode'),
            'summary': summary,
        }
        if work_item.context.get('mode') == 'integration':
            ctx['segment_id'] = work_item.context.get('segment_id', '')
        return ctx


def _short(full_uuid: str) -> str:
    """Format a full UUID string to the mem_XXXXXXXX display form."""
    from utils.tag_parser import format_memory_id
    return format_memory_id(full_uuid)
