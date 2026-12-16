"""
Hub discovery service for entity-driven memory retrieval.

Uses extracted entities as stable anchors to find related memories.
Entities mentioned in conversation lead directly to memories - no intermediate
hub filtering step that would second-guess the LLM's entity extraction.

Flow:
1. Match extracted entity names to database entities via pg_trgm fuzzy matching
2. Get memories linked to matched entities (capped per entity)
3. Score memories by expansion similarity (ranking, not gating)
4. Return top N memories

Key insight: The LLM already decided these entities are relevant when it
extracted them. We trust that decision and let expansion similarity
rank the memories, rather than filtering at the hub level.

Matching and fetching are batched: both queries take the whole name list or
entity set at once, so cost does not grow with how many names the turn
extracted. Nothing here raises on a miss — no extracted entities, no matched
entity, or no linked memory each return an empty list, which the caller reads
as "this arm had nothing", so a broken match is indistinguishable from a quiet
turn and belongs in the logs, not in an exception.
"""
import logging
from typing import Dict, List, Set
from uuid import UUID

import numpy as np

from lt_memory.db_access import LTMemoryDB
from utils.user_context import get_current_user_id
from lt_memory.models import Memory

logger = logging.getLogger(__name__)


class HubDiscoveryService:
    """
    Discovers memories through entity-based hub navigation.

    Uses extracted entities as anchors to navigate the memory graph. Entities
    mentioned in conversation lead to memories linked to those entities.
    """

    def __init__(
        self,
        db: LTMemoryDB,
    ):
        """
        Initialize hub discovery service.

        Args:
            db: Database access layer
        """
        self.db = db

    def discover_hub_memories(
        self,
        extracted_entities: List[str],
        expansion_embedding: np.ndarray,
        limit_per_entity: int = 15,
        max_matched_entities: int = 5,
        entity_similarity_threshold: float = 0.3,
        top_n: int = 20
    ) -> List[Memory]:
        """
        Discover memories through entity-based navigation.

        Trust the LLM's entity extraction, then rank memories by expansion
        similarity rather than filtering hubs.

        Args:
            extracted_entities: Entity names from subcortical layer
            expansion_embedding: Query embedding for memory ranking
            limit_per_entity: Max memories to collect per matched entity
            max_matched_entities: Max entities to match
            entity_similarity_threshold: Minimum trigram similarity threshold
            top_n: Final number of memories to return after ranking

        Returns:
            List of Memory objects ranked by expansion similarity
        """

        if not extracted_entities:
            logger.debug("No extracted entities, skipping hub discovery")
            return []

        matched_entity_ids = self._match_entities(
            extracted_entities,
            similarity_threshold=entity_similarity_threshold
        )

        if not matched_entity_ids:
            logger.debug("No matching entities found in database")
            return []

        # Cap matched entities to prevent explosion; the list is in extraction
        # order, so the cap keeps the entities the extractor named first.
        if len(matched_entity_ids) > max_matched_entities:
            matched_entity_ids = matched_entity_ids[:max_matched_entities]
            logger.debug(f"Capped matched entities to {max_matched_entities}")
        matched_entity_ids = set(matched_entity_ids)

        logger.debug(f"Matched {len(matched_entity_ids)} entities from {len(extracted_entities)} extracted")

        candidate_memories = self._get_entity_linked_memories(
            matched_entity_ids,
            limit_per_entity=limit_per_entity
        )

        if not candidate_memories:
            logger.debug("No memories linked to matched entities")
            return []

        logger.debug(f"Found {len(candidate_memories)} candidate memories from matched entities")

        ranked_memories = self._rank_memories(
            candidate_memories,
            expansion_embedding,
            top_n=top_n
        )

        logger.info(
            f"Hub discovery: {len(extracted_entities)} entities → "
            f"{len(matched_entity_ids)} matched → {len(candidate_memories)} candidates → "
            f"{len(ranked_memories)} returned"
        )

        return ranked_memories

    def _match_entities(
        self,
        entity_names: List[str],
        similarity_threshold: float
    ) -> List[UUID]:
        """
        Match extracted entity names to database entities using pg_trgm fuzzy matching.

        Tries exact match first (fast path), then trigram similarity fallback.

        Args:
            entity_names: List of entity names from subcortical extraction
            similarity_threshold: Minimum trigram similarity (0.0-1.0)

        Returns:
            List of matched entity UUIDs, in extraction order (exact matches
            first, then fuzzy matches, each in the order the names were
            extracted).
        """
        matched_ids: List[UUID] = []
        seen: Set[UUID] = set()

        def _add(entity_id: UUID) -> None:
            if entity_id not in seen:
                seen.add(entity_id)
                matched_ids.append(entity_id)

        if not entity_names:
            return matched_ids

        # One session and two statements total, regardless of how many entity
        # names were extracted — the per-name loop cost a pool checkout plus a
        # set_config RLS round-trip per name.
        with self.db.session_manager.get_session(get_current_user_id()) as session:
            # DISTINCT ON keeps one row per name when duplicate names exist.
            lowered = [n.lower() for n in entity_names]
            exact_rows = session.execute_query("""
                SELECT DISTINCT ON (lower(name)) id, name
                FROM entities
                WHERE lower(name) = ANY(%(names)s)
                  AND is_archived = FALSE
            """, {'names': lowered})
            exact_by_lower: Dict[str, UUID] = {}
            for row in exact_rows:
                exact_by_lower[row['name'].lower()] = row['id']
            exact_names: Set[str] = set()
            for name in entity_names:
                entity_id = exact_by_lower.get(name.lower())
                if entity_id is not None:
                    _add(entity_id)
                    exact_names.add(name.lower())
                    logger.debug(f"Exact matched entity '{name}'")

            # Trigram similarity fallback: best match per unmatched name via
            # a lateral join — one statement instead of one query per name.
            remaining = [n for n in entity_names if n.lower() not in exact_names]
            if remaining:
                fuzzy_rows = session.execute_query("""
                    SELECT n.name AS query_name, e.id, e.name,
                           similarity(e.name, n.name) AS sim_score
                    FROM unnest(%(names)s::text[]) AS n(name)
                    JOIN LATERAL (
                        SELECT id, name
                        FROM entities
                        WHERE similarity(name, n.name) > %(threshold)s
                          AND is_archived = FALSE
                        ORDER BY similarity(name, n.name) DESC
                        LIMIT 1
                    ) e ON TRUE
                """, {
                    'names': remaining,
                    'threshold': similarity_threshold
                })
                fuzzy_by_query: Dict[str, UUID] = {}
                for row in fuzzy_rows:
                    fuzzy_by_query[row['query_name']] = row['id']
                    logger.debug(
                        f"Fuzzy matched '{row['query_name']}' → '{row['name']}' "
                        f"(similarity: {row['sim_score']:.3f})"
                    )
                for name in remaining:
                    entity_id = fuzzy_by_query.get(name)
                    if entity_id is not None:
                        _add(entity_id)

        return matched_ids

    def _get_entity_linked_memories(
        self,
        entity_ids: Set[UUID],
        limit_per_entity: int
    ) -> List[Memory]:
        """
        Get memories linked to matched entities with per-entity cap.

        Prevents explosion when an entity has many linked memories.
        Takes first N per entity.

        Args:
            entity_ids: Set of entity UUIDs
            limit_per_entity: Max memories to collect per entity

        Returns:
            Deduplicated list of Memory objects
        """
        memories: List[Memory] = []
        seen_ids: Set[UUID] = set()
        if not entity_ids:
            return memories

        # One batched statement: per-entity top-N via a lateral join.
        with self.db.session_manager.get_session(get_current_user_id()) as session:
            rows = session.execute_query("""
                SELECT m.*
                FROM unnest(%(ids)s::uuid[]) AS e(entity_id)
                JOIN LATERAL (
                    SELECT m.*
                    FROM memory_entities me
                    JOIN memories m ON m.id = me.memory_id
                    WHERE me.entity_id = e.entity_id
                      AND m.is_archived = FALSE
                    ORDER BY m.created_at DESC
                    LIMIT %(per_entity)s
                ) m ON TRUE
            """, {
                'ids': [str(entity_id) for entity_id in entity_ids],
                'per_entity': limit_per_entity
            })
            for row in rows:
                memory = Memory(**row)
                if memory.id not in seen_ids:
                    memories.append(memory)
                    seen_ids.add(memory.id)

        return memories

    def _rank_memories(
        self,
        memories: List[Memory],
        expansion_embedding: np.ndarray,
        top_n: int
    ) -> List[Memory]:
        """
        Score and rank memories by expansion similarity, return top N.

        Expansion similarity is used for RANKING (which memories to return)
        rather than GATING. Low scores compete rather than get rejected.

        Args:
            memories: Candidate memories to rank
            expansion_embedding: Query embedding
            top_n: Number of memories to return

        Returns:
            Top N memories sorted by expansion similarity (descending)
        """
        scored_memories = []

        # Hoisted query norm: recomputing it per memory is a wasted allocation
        # and BLAS call per candidate row.
        expansion_norm = np.linalg.norm(expansion_embedding)

        for memory in memories:
            if memory.embedding is None:
                logger.debug(f"Memory {memory.id} has no embedding, skipping")
                continue

            mem_embedding = np.array(memory.embedding)
            dot_product = np.dot(expansion_embedding, mem_embedding)
            norm_product = expansion_norm * np.linalg.norm(mem_embedding)
            similarity = float(dot_product / (norm_product + 1e-9))

            memory._hub_similarity = similarity
            scored_memories.append((memory, similarity))

        scored_memories.sort(key=lambda x: x[1], reverse=True)
        top_memories = [m for m, _ in scored_memories[:top_n]]

        if scored_memories:
            logger.debug(
                f"Ranked {len(scored_memories)} memories by expansion, "
                f"top score: {scored_memories[0][1]:.3f}, "
                f"bottom score: {scored_memories[-1][1]:.3f}"
            )

        return top_memories
