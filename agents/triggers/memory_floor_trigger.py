"""
MemoryFloorTrigger — dispatcher-driven floor-mode curation trigger.

Surfaces a random sample of low-value memories not tended recently as a single
floor-mode work-item for the MemoryCuratorAgent. Pure deterministic discovery:
no LLM, no graph scanning — just SQL heuristics over importance_score +
last_tended_at staleness. The agent makes all judgment decisions (archive /
salvage) on the surfaced sample.

Cadence: use-day gated. The floor fires only on activity days where
MOD(cumulative_activity_days, floor_use_days) == 0, mirroring the stateless
get_users_due_for_job() modular condition but checked inline per user (the
dispatcher already iterates users, so a per-user modular check is cheaper and
semantically correct here than re-querying all users each poll).

Dedup: item_id is stable per activity-day cycle (floor_{user_id}_{activity_days}),
so the dispatcher's sidebar_activity table skips re-dispatch after the first
successful floor run that day. A failed run is not retried (max_retries=0); the
next due activity day re-samples.

Three declarations span files and move in one commit: the `mode` context key
(built here, rendered by FloorContext in the curator agent), the `memories`
list (built here, pre-fetched so the agent judges without a search round
trip), and FILTERABLE_FIELDS = ("mode",) — the only scalar string key, which
is what the rules API validates a rule's `field` against and what rule_filter
matches. `memories` is a list, so it is not matchable and stays undeclared.

LTMemoryDB and the LinkingService are constructed once in __init__ (the trigger
instance lives for the process; a per-poll construct would rebuild the session
manager every tick). The LinkingService's VectorOps is built lazily on the first
tick that actually has candidates, so an idle poll never touches the embeddings
provider. agent_class stays a lazy property so registering the trigger does not
pull MemoryCuratorAgent's tool chain — hybrid embeddings, Valkey — into
utils/sidebar_jobs.py's import path.

Every due activity day logs its candidate count, including zero. The floor had
never run once in production: its threshold sat below the old formula's lowest
possible score, so the trigger returned [] forever and said nothing. A line that
prints the count against the threshold makes a dead gate visible on the first
due day instead of on the day someone goes looking.
"""
import logging

from agents.sidebar import SidebarTrigger, WorkItem
from agents.triggers.rule_filter import apply_trigger_rules

logger = logging.getLogger(__name__)


class MemoryFloorTrigger(SidebarTrigger):
    """Surfaces floor-mode curation work-items for the MemoryCuratorAgent."""

    trigger_id = "memory_floor"
    interface_name = "memory_curator_floor"

    # Filterable work-item context fields, derived from FloorContext
    # (agents/implementations/memory_curator_agent.py): 'mode' is the only
    # scalar string key — 'memories' is a list and not regex-matchable. This
    # declaration is what the trigger-rules API validates 'field' against
    # (agents/triggers/registry.py) and what rule_filter matches on.
    FILTERABLE_FIELDS = ("mode",)

    # agent_class is resolved lazily at class-access time so registering this
    # trigger does not eagerly initialize the heavy infra clients that
    # MemoryCuratorAgent -> tools.implementations.memory_tool pull in at module
    # load (hybrid embeddings, Valkey). The dispatcher reads trigger.agent_class
    # per dispatch. There is no import cycle — lt_memory never imports agents/.

    def __init__(self):
        from utils.database_session_manager import get_shared_session_manager
        from lt_memory.db_access import LTMemoryDB
        self._db = LTMemoryDB(get_shared_session_manager())
        self._linking = None

    def _get_linking(self):
        if self._linking is None:
            from clients.embeddings_provider import get_embeddings_provider
            from lt_memory.linking import LinkingService
            from lt_memory.vector_ops import VectorOps
            self._linking = LinkingService(
                vector_ops=VectorOps(get_embeddings_provider(), self._db),
                db=self._db,
            )
        return self._linking

    @property
    def agent_class(self) -> type:
        from agents.implementations.memory_curator_agent import MemoryCuratorAgent
        return MemoryCuratorAgent

    def check_for_new_items(self, user_id: str) -> list[WorkItem]:
        """Return at most one floor work-item for this user, or []."""
        from config.config_manager import config
        from utils.user_context import get_user_cumulative_activity_days

        cfg = config.memory_curator
        if not cfg.enabled:
            return []

        # Use-day cadence gate (inline modular check for THIS user; the
        # dispatcher already iterates users, so this is cheaper than calling
        # get_users_due_for_job() per poll and semantically correct).
        activity_days = get_user_cumulative_activity_days()
        if activity_days <= 0 or activity_days % cfg.floor_use_days != 0:
            return []

        # Deterministic sample — no LLM, no graph scan.
        uuids = self._db.get_floor_candidates(
            floor_threshold=cfg.floor_threshold,
            unseen_days=cfg.floor_unseen_days,
            sample_size=cfg.floor_sample_size,
            user_id=user_id,
        )
        logger.info(
            "MemoryFloorTrigger: %d floor candidates (threshold < %.3f, unseen %dd) "
            "for user %s (activity day %d)",
            len(uuids), cfg.floor_threshold, cfg.floor_unseen_days, user_id, activity_days,
        )
        if not uuids:
            return []

        # Fetch texts + scores so the agent can judge without a search round-trip
        # just to read the memories it was handed (bounded, pre-computed context).
        memories = self._db.get_memories_by_ids(uuids, user_id=user_id)
        if not memories:
            return []

        # The floor decision is "does this knowledge belong somewhere alive?" —
        # a question about the neighbourhood. Hand the curator the existing
        # edges and the strongest nearby candidates with their texts inline, so
        # walking out into the graph costs no search iterations.
        linking = self._get_linking()
        floor_memories = []
        for m in memories:
            try:
                existing_links = linking.get_existing_link_summaries(m.id)
                candidate_hints = linking.find_candidate_hints(m.id, max_candidates=6)
            except Exception:
                logger.warning(
                    "Floor neighbourhood fetch failed for memory %s; the curator "
                    "sees this silt memory with no links or neighbours and judges "
                    "it on its text alone",
                    m.id, exc_info=True,
                )
                existing_links, candidate_hints = [], []
            floor_memories.append({
                "memory_id": str(m.id),
                "text": m.text,
                "importance_score": m.importance_score,
                "existing_links": existing_links,
                "candidate_hints": candidate_hints,
            })

        # Stable per-cycle key: same activity day → same item_id → dispatcher
        # dedup prevents re-dispatch after the first successful run.
        item_id = f"floor_{user_id}_{activity_days}"

        logger.info(
            "MemoryFloorTrigger: surfacing %d floor memories for user %s "
            "(activity day %d)",
            len(floor_memories), user_id, activity_days,
        )

        # The user's trigger-rules filter (opt-in: no rules → item passes
        # unchanged). Discovery shaping, not a dispatch decision — the
        # dispatcher still owns dedup below.
        items = [WorkItem(
            item_id=item_id,
            interface_name=self.interface_name,
            context={
                "mode": "floor",
                "memories": floor_memories,
            },
        )]
        return apply_trigger_rules(user_id, self.trigger_id, items)
