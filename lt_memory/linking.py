"""
Candidate discovery for the Memory Curator, and link traversal for surfacing.

`find_candidate_hints()` runs three axes — vector neighbours, entity
co-occurrence above an embedding floor, and TF-IDF term overlap — and returns
each candidate with its text inline, tagged with the axis that found it, so the
curator reads a neighbourhood instead of searching for it. It writes no links:
the agent decides whether a candidate relates, and how; a link is a judgment,
not a similarity score. `traverse_related()` walks links in both directions
(the relationship is recorded one way and holds both ways), carries each
entry's bond and direction, and removes the links whose target no longer loads.

The TF-IDF matrices live per user on this process-global service, keyed by
active-memory count and the newest write stamp. The count alone misses churn
that keeps the count fixed — a rewritten text, or one archived beside one
added — and would serve the curator a matrix of stale text. A corpus too small
or too sparse to vectorize caches a disabled state and falls back to the other
two axes instead of raising, because a raise here aborts extraction storage.
"""
import logging
from datetime import datetime
from typing import List, Optional
from uuid import UUID

from lt_memory.models import LinkDirection, Memory, TraversalResult, extract_link_bond
from lt_memory.vector_ops import VectorOps
from lt_memory.db_access import LTMemoryDB
from utils.tag_parser import format_memory_id
from utils.user_context import get_current_user_id

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD_FOR_LINKING = 0.75
MAX_CANDIDATES_PER_MEMORY = 20
ENTITY_SIMILARITY_FLOOR = 0.55     # pg_trgm floor for entity co-occurrence candidates
TFIDF_SIMILARITY_THRESHOLD = 0.20  # TF-IDF cosine floor for term-based discovery
TFIDF_MAX_CANDIDATES = 10


class _TfidfState:
    """TF-IDF matrix state scoped to a single user."""

    def __init__(
        self,
        vectorizer,
        matrix,
        memory_ids: List[UUID],
        memory_count: int,
        freshness_stamp: Optional[datetime]
    ):
        self.vectorizer = vectorizer
        self.matrix = matrix
        self.memory_ids = memory_ids
        self.memory_count = memory_count
        # Non-count freshness signal — the max write timestamp
        # (updated_at, falling back to created_at) over the active corpus.
        # Count-preserving churn (text rewritten, one archived + one added)
        # changes this stamp even when memory_count does not, so a stale
        # matrix can never be served to the curator.
        self.freshness_stamp = freshness_stamp


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Cosine similarity between two embedding vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = sum(a * a for a in vec_a) ** 0.5 or 1e-8
    norm_b = sum(b * b for b in vec_b) ** 0.5 or 1e-8
    return dot / (norm_a * norm_b)


class LinkingService:
    """
    Service for discovering and managing memory relationships.

    Provides:
    - Similarity-based candidate discovery
    - Typeless relationship candidate discovery for Memory Curator
    - Bidirectional link creation and management
    - Link traversal for graph navigation
    """

    def __init__(
        self,
        vector_ops: VectorOps,
        db: LTMemoryDB
    ):
        self.vector_ops = vector_ops
        self.db = db

        self._tfidf_states: dict[str, _TfidfState] = {}

    def find_candidate_hints(
        self,
        memory_id: UUID,
        max_candidates: int = 8
    ) -> List[dict]:
        """
        Typeless candidate discovery for the MemoryCuratorAgent.

        Runs three discovery axes (vector similarity, entity co-occurrence,
        TF-IDF term overlap), deduplicates across them in that priority order,
        and returns CandidateRef-shaped dicts carrying the candidate's text.
        No typed relationship classification: the agent decides how — or
        whether — each candidate relates.

        This is the programmatic half of the curation delineation:
        deterministic code finds *that* memories touch; the agent classifies
        *how*. No links are written here.

        Args:
            memory_id: Source memory UUID
            max_candidates: Cap on returned hints, bounding the curator's prompt

        Returns:
            List of candidate dicts: {memory_id, text, bond, discovery_signal,
            similarity}. bond is always "" here (extraction bonds are merged
            in by the caller, not discovered by this service).
        """
        vector_candidates = self.vector_ops.find_similar_to_memory(
            memory_id=memory_id,
            limit=MAX_CANDIDATES_PER_MEMORY,
            similarity_threshold=SIMILARITY_THRESHOLD_FOR_LINKING,
            min_importance=0.001
        )
        # Global rows have no per-user link rows; offering them as link
        # candidates would create links to memories the user cannot traverse.
        vector_candidates = [m for m in vector_candidates if m.source != 'global']
        entity_candidates = self._find_entity_candidates(memory_id)
        tfidf_candidates = self._find_tfidf_candidates(memory_id)

        seen_ids = set()
        hints: List[dict] = []

        for mem in vector_candidates:
            if mem.id not in seen_ids and mem.id != memory_id:
                seen_ids.add(mem.id)
                hints.append({
                    "memory_id": format_memory_id(str(mem.id)),
                    "text": mem.text,
                    "bond": "",
                    "discovery_signal": "vector",
                    "similarity": getattr(mem, "similarity_score", None),
                })
        for mem in entity_candidates:
            if mem.id not in seen_ids and mem.id != memory_id:
                seen_ids.add(mem.id)
                hints.append({
                    "memory_id": format_memory_id(str(mem.id)),
                    "text": mem.text,
                    "bond": "",
                    "discovery_signal": "entity",
                    "similarity": None,
                })
        for mem in tfidf_candidates:
            if mem.id not in seen_ids and mem.id != memory_id:
                seen_ids.add(mem.id)
                hints.append({
                    "memory_id": format_memory_id(str(mem.id)),
                    "text": mem.text,
                    "bond": "",
                    "discovery_signal": "tfidf",
                    "similarity": None,
                })

        hints = hints[:max_candidates]

        logger.debug(
            f"find_candidate_hints: {len(hints)} candidates for memory "
            f"{memory_id} (vector={len(vector_candidates)}, "
            f"entity={len(entity_candidates)}, tfidf={len(tfidf_candidates)})"
        )
        return hints

    def _find_entity_candidates(
        self,
        memory_id: UUID
    ) -> List[Memory]:
        """
        Find memories that share entities with the source memory.

        For each entity linked to the source memory, retrieves other memories
        also linked to that entity, filtered by embedding similarity floor to
        suppress O(N²) noise from common entities like "MIRA".

        Args:
            memory_id: Source memory UUID

        Returns:
            List of candidate Memory objects (excludes source, cold storage,
            and candidates below entity_similarity_floor)
        """
        source_memory = self.db.get_memory(memory_id)
        if not source_memory:
            return []

        source_embedding = source_memory.embedding
        if not source_embedding:
            return []

        source_links = self.db.get_entity_links([memory_id])
        if not source_links.get(memory_id):
            return []

        seen_ids = {memory_id}
        candidates = []
        floor = ENTITY_SIMILARITY_FLOOR

        for entity_link in source_links[memory_id]:
            entity_uuid = UUID(entity_link["uuid"])

            co_occurring = self.db.get_memories_for_entity(entity_uuid)

            for mem in co_occurring:
                if mem.id in seen_ids:
                    continue
                if mem.importance_score is not None and mem.importance_score <= 0.0:
                    continue
                # Similarity floor: suppress noise from common entities
                if floor > 0 and mem.embedding:
                    if _cosine_similarity(source_embedding, mem.embedding) < floor:
                        continue
                seen_ids.add(mem.id)
                candidates.append(mem)

        return candidates

    def _ensure_tfidf(self) -> _TfidfState:
        """Rebuild TF-IDF matrix for the current user if stale or uninitialized.

        Falls back to a disabled state (warning logged) when the corpus is
        too small or too sparse for the vectorizer — never raises into the
        extraction storage path. A disabled state is cached like a fresh one
        and rebuilt once the corpus grows.
        """
        user_id = get_current_user_id()
        state = self._tfidf_states.get(user_id)

        memories = self.db.get_all_memories()
        active = [
            m for m in memories
            if m.importance_score and m.importance_score > 0
            and m.embedding is not None
            and not m.is_archived
        ]

        # Freshness key = (active count, max write timestamp). The
        # count alone misses count-preserving churn — a rewritten text or an
        # archive-plus-add pair keeps len(active) identical and would serve
        # the stale matrix (including archived memories) to the curator. The
        # stamp is computed in the same pass over `active` and compared in
        # O(1) against the cached state.
        freshness_stamp = max(
            (m.updated_at or m.created_at for m in active),
            default=None,
        )

        if (
            state is not None
            and len(active) == state.memory_count
            and freshness_stamp == state.freshness_stamp
        ):
            return state

        memory_ids = [m.id for m in active]
        texts = [m.text for m in active]

        # Small-corpus guard: TfidfVectorizer(min_df=2) cannot fit a
        # corpus with fewer than two documents — sklearn raises and the raise
        # would abort extraction storage downstream (fresh accounts hit this
        # on their first memory). Skip TF-IDF scoring for this run instead.
        if len(texts) < 2:
            logger.warning(
                "TF-IDF corpus too small to fit (%d active memories); "
                "TF-IDF discovery falls back to embedding and entity axes "
                "for this run",
                len(texts),
            )
            state = _TfidfState(
                vectorizer=None,
                matrix=None,
                memory_ids=[],
                memory_count=len(active),
                freshness_stamp=freshness_stamp,
            )
            self._tfidf_states[user_id] = state
            return state

        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(
            max_features=10000, stop_words='english', min_df=2, max_df=0.8
        )
        try:
            matrix = vectorizer.fit_transform(texts)
        except ValueError as exc:
            # Same hazard at >= 2 documents: min_df/max_df pruning can empty
            # the vocabulary (guaranteed for a 2-document corpus). Fall back
            # rather than raise into the extraction storage path.
            logger.warning(
                "TF-IDF fit failed on %d-memory corpus (%s); "
                "TF-IDF discovery falls back to embedding and entity axes "
                "for this run",
                len(texts), exc,
            )
            state = _TfidfState(
                vectorizer=None,
                matrix=None,
                memory_ids=[],
                memory_count=len(active),
                freshness_stamp=freshness_stamp,
            )
            self._tfidf_states[user_id] = state
            return state

        state = _TfidfState(
            vectorizer=vectorizer,
            matrix=matrix,
            memory_ids=memory_ids,
            memory_count=len(active),
            freshness_stamp=freshness_stamp,
        )
        self._tfidf_states[user_id] = state
        logger.info(f"Rebuilt TF-IDF matrix: {len(active)} memories, {len(vectorizer.vocabulary_)} terms")
        return state

    def _find_tfidf_candidates(
        self,
        memory_id: UUID
    ) -> List[Memory]:
        """
        Find candidate memories via TF-IDF term overlap.

        Rescues orphan memories (no entities, distant embeddings) that share
        rare terms the embedding model smooths over — e.g., wine preference
        and specific bottle, water filtration research and system plan.

        Args:
            memory_id: Source memory UUID

        Returns:
            List of candidate Memory objects above tfidf_similarity_threshold,
            capped at tfidf_max_candidates
        """
        source_memory = self.db.get_memory(memory_id)
        if not source_memory:
            return []

        state = self._ensure_tfidf()

        if state.vectorizer is None or state.matrix is None:
            return []

        source_vector = state.vectorizer.transform([source_memory.text])

        from sklearn.metrics.pairwise import cosine_similarity
        similarities = cosine_similarity(source_vector, state.matrix).flatten()

        threshold = TFIDF_SIMILARITY_THRESHOLD
        max_candidates = TFIDF_MAX_CANDIDATES
        scored = []

        for idx, sim in enumerate(similarities):
            mid = state.memory_ids[idx]
            if mid == memory_id:
                continue
            if sim >= threshold:
                scored.append((sim, mid))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_ids = [mid for _, mid in scored[:max_candidates]]

        if not top_ids:
            return []

        # Batch-fetch Memory objects (RLS-filtered by user context)
        return self.db.get_memories_by_ids(top_ids)

    def traverse_related(
        self,
        memory_id: UUID,
        depth: int = 1
    ) -> List[TraversalResult]:
        """
        Traverse memory graph from starting memory with link metadata.

        Follows both outbound and inbound links up to the requested depth.
        A link is stored on both rows, but the stored direction says only which
        memory named the relationship — not which one the other still matters
        to. Reading one direction would hide a newer memory from the older one
        it points at.

        Args:
            memory_id: Starting memory UUID
            depth: Hops to follow, defaulting to one

        Returns:
            List of TraversalResult dicts carrying the Memory object, its bond,
            the direction it was reached from, its depth, and which memory
            named it.
        """
        if depth < 1:
            return []

        visited_ids = {memory_id}
        current_level = [(memory_id, None, 0)]
        all_related: List[TraversalResult] = []

        # The frontier is expanded one level per turn, and an entry is recorded
        # on the turn that loads its row. One extra turn drains the last level:
        # a requested depth of 1 must return the root's neighbours, not the
        # frontier that was about to be read.
        for _ in range(depth + 1):
            if not current_level:
                break

            level_uuids = [item[0] for item in current_level]
            current_memories = self.db.get_memories_by_ids(level_uuids)

            # Heal-on-read: detect and remove dead links
            found_memory_ids = {m.id for m in current_memories}
            dead_links = [uuid for uuid in level_uuids if uuid not in found_memory_ids]

            if dead_links:
                removed_count = self.db.remove_dead_links(dead_links)
                if removed_count > 0:
                    logger.info(
                        f"Heal-on-read removed {removed_count} dead link references "
                        f"for {len(dead_links)} UUIDs during traversal"
                    )

            memory_lookup = {m.id: m for m in current_memories}

            next_level = []
            for uuid, link_meta, depth_level in current_level:
                memory = memory_lookup.get(uuid)
                if not memory:
                    continue

                if uuid != memory_id and link_meta is not None:
                    all_related.append({
                        "memory": memory,
                        "bond": link_meta["bond"],
                        "direction": link_meta["direction"],
                        "depth": depth_level,
                        "linked_from_id": link_meta["linked_from_id"]
                    })

                if depth_level >= depth:
                    continue

                edges: List[tuple[dict, LinkDirection]] = [
                    (link, "outbound") for link in memory.outbound_links
                ]
                edges.extend((link, "inbound") for link in memory.inbound_links)

                for link, direction in edges:
                    target_uuid = UUID(link["uuid"])

                    if target_uuid not in visited_ids:
                        visited_ids.add(target_uuid)
                        next_level.append((
                            target_uuid,
                            {
                                "bond": extract_link_bond(link),
                                "direction": direction,
                                "linked_from_id": uuid
                            },
                            depth_level + 1
                        ))

            current_level = next_level

        return all_related

    def get_existing_link_summaries(
        self,
        memory_id: UUID
    ) -> List[dict]:
        """
        Describe a memory's existing 1-hop links for the curator.

        Reads both JSONB sides, batch-loads the counterparty texts, and returns
        one entry per edge so the curator can judge a neighbourhood without a
        search round trip. An entry whose counterparty no longer loads is
        dropped rather than rendered as a bare id.

        Args:
            memory_id: Memory whose links to summarize

        Returns:
            List of {memory_id, bond, direction, text}
        """
        memory = self.db.get_memory(memory_id)
        if not memory:
            return []

        edges: List[tuple[dict, LinkDirection]] = [
            (link, "outbound") for link in memory.outbound_links
        ]
        edges.extend((link, "inbound") for link in memory.inbound_links)
        if not edges:
            return []

        counterpart_ids = []
        for link, _ in edges:
            try:
                counterpart_ids.append(UUID(link["uuid"]))
            except (KeyError, ValueError):
                logger.warning("Skipping malformed link entry on memory %s", memory_id)

        counterparts = {
            str(m.id): m for m in self.db.get_memories_by_ids(counterpart_ids)
        }

        summaries = []
        for link, direction in edges:
            counterpart = counterparts.get(link.get("uuid"))
            if counterpart is None:
                continue
            summaries.append({
                "memory_id": format_memory_id(str(counterpart.id)),
                "bond": extract_link_bond(link),
                "direction": direction,
                "text": counterpart.text
            })
        return summaries

    def cleanup(self) -> None:
        """
        Clean up resources.

        No-op: Dependencies managed by factory lifecycle.
        Nulling references breaks in-flight scheduler jobs.
        """
        logger.debug("LinkingService cleanup completed (no-op)")
