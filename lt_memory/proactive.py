"""
Memory surfacing for a chat turn: the call the CNS makes with the turn's query
expansion embedding and the entities the subcortical layer extracted.

Two pools are fetched concurrently on a pool whose worker contexts are copied
— hybrid similarity search, and entity-driven hub discovery — then merged,
extended with each primary's one-hop neighbours in both directions, and
reranked. Everything here ranks; nothing here persists. Nothing here re-ranks
on link kind either: a link carries only its bond, so a neighbour is ordered by
its own score and by the score of the primary that lives beside it.

The importance caps near the top of this file are imported by the orchestrator
and the subcortical layer rather than restated there, so the three agree on one
budget. Access tracking runs after the result list is final and logs rather
than raising: it is enrichment, and a search must not fail because a counter
update did.
"""
import logging
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Dict, List, Optional, TYPE_CHECKING
from uuid import UUID
import numpy as np

from lt_memory.db_access import LTMemoryDB
from lt_memory.linking import LinkingService
from lt_memory.models import EntityLink, Memory, MemoryDict
from lt_memory.vector_ops import VectorOps

from config import config

if TYPE_CHECKING:
    from lt_memory.hub_discovery import HubDiscoveryService

logger = logging.getLogger(__name__)


def _collect_linked_ids(memories: List[Memory]) -> List[UUID]:
    """All memory ids in the result tree, linked traversal included."""
    ids = []
    stack = list(memories)
    while stack:
        memory = stack.pop()
        ids.append(memory.id)
        stack.extend(getattr(memory, 'linked_memories', None) or [])
    return ids


PROACTIVE_SIMILARITY_THRESHOLD = 0.42
PROACTIVE_MAX_MEMORIES = 10
MIN_IMPORTANCE_SCORE = 0.1
SEARCH_OVERSAMPLE_FACTOR = 2

# Context window caps (cross-module: also imported by orchestrator, subcortical)
# MAX_SURFACED_MEMORIES is the authoritative hard cap on primary memories shown
# to the model/frontend each turn. The orchestrator enforces it after the
# pinned+fresh merge, so the ProactiveMemoryTrinket cache (and thus next-turn's
# subcortical retention input) is also capped to this count.
#
# Tuned for attention, not tokens: 15-20 memories dilute attention so each
# becomes noise; a small curated subset means each one earns integration into
# the response. The ranking pipeline (RRF + effective_score + link rerank)
# already does the curation — this cap just bounds how many survive to the
# window. 8 keeps the subset small while leaving room for pinned continuity plus
# fresh discovery. MAX_PINNED is intentionally below MAX_SURFACED so the pinned
# cap can bind and preserve MIN_FRESH slots.
MAX_SURFACED_MEMORIES = 8    # Hard cap on primary memories shown per turn
MAX_PINNED_MEMORIES = 6      # Max retained from the previous cache; also pressure warning trigger
MIN_FRESH_MEMORIES = 2       # Min fresh fetched; sliding budget = max(this, MAX_SURFACED - pinned)
MAX_LINKED_PER_PRIMARY = 2

NUM_ASSISTANT_MESSAGES = 2
ASSISTANT_SIMILARITY_THRESHOLD = 0.75
MAX_ASSISTANT_MEMORIES = 3

# A non-primary neighbour is ranked by how strong it is on its own and how
# strong the primary it hangs from is: (linked * weight) + (primary * 1-weight).
# Neighbours that are themselves primaries are never dropped by the cap.
PASSENGER_LINKED_WEIGHT = 0.7


class ProactiveService:
    """
    Service for proactive memory surfacing in conversations.

    Finds relevant memories using pre-computed subcortical embeddings,
    hub-based entity discovery, and automatically includes linked memories
    for richer context.
    """

    def __init__(
        self,
        vector_ops: VectorOps,
        linking_service: LinkingService,
        db: LTMemoryDB,
        hub_discovery: 'HubDiscoveryService'
    ):
        self.vector_ops = vector_ops
        self.linking = linking_service
        self.db = db
        self.hub_discovery = hub_discovery

    def search_with_embedding(
        self,
        embedding: np.ndarray,
        query_expansion: str,
        limit: Optional[int] = None,
        extracted_entities: Optional[List[str]] = None
    ) -> List[MemoryDict]:
        """
        Search for relevant memories using expansion embedding and hub discovery.

        Combines two retrieval paths:
        1. Similarity Pool: Hybrid search (BM25 + vector similarity)
        2. Hub-Derived Pool: Entity-driven discovery via hub navigation

        Args:
            embedding: Pre-computed expansion embedding
            query_expansion: Expanded query text (for BM25 and reranking)
            limit: Maximum number of memories to return
            extracted_entities: Entity names from subcortical layer for hub discovery

        Returns:
            List of relevant memory dictionaries with metadata

        Raises:
            Exception: If search operations fail
        """
        if limit is None:
            limit = PROACTIVE_MAX_MEMORIES

        # One context copy per thread: a single Context cannot be entered by
        # two threads at once ("already entered")

        def _fetch_similarity_pool():
            """Fetch similarity-based memories via hybrid search."""
            return self.vector_ops.hybrid_search(
                query_text=query_expansion,
                query_embedding=embedding,
                search_intent="general",
                limit=limit * SEARCH_OVERSAMPLE_FACTOR,
                similarity_threshold=PROACTIVE_SIMILARITY_THRESHOLD,
                min_importance=MIN_IMPORTANCE_SCORE
            )

        def _fetch_hub_pool():
            """Fetch hub-derived memories via entity navigation."""
            if not extracted_entities:
                return []
            return self.hub_discovery.discover_hub_memories(
                extracted_entities=extracted_entities,
                expansion_embedding=embedding
            )

        with ThreadPoolExecutor(max_workers=config.lt_memory.proactive_search_workers) as executor:
            ctx_similarity = copy_context()
            ctx_hub = copy_context()
            similarity_future = executor.submit(ctx_similarity.run, _fetch_similarity_pool)
            hub_future = executor.submit(ctx_hub.run, _fetch_hub_pool)

            similarity_pool = similarity_future.result()
            hub_pool = hub_future.result()

        return self._enrich_pools(similarity_pool, hub_pool, limit)

    def search_text(
        self,
        query_text: str,
        limit: Optional[int] = None
    ) -> List[MemoryDict]:
        """
        Lite surfacing: BM25-only candidates through the shared enrichment tail.

        No embedding, no vector arm, no hub discovery. The text arm runs on the
        caller's context (a single query, no fan-out), so RLS scoping rides the
        ambient contextvar. Graph traversal, rerank, and access tracking are the
        same machinery the embedding path uses; only candidate generation differs.

        Args:
            query_text: The lite BM25 query (the current message)
            limit: Maximum number of memories to return

        Returns:
            List of relevant memory dictionaries with metadata
        """
        if limit is None:
            limit = PROACTIVE_MAX_MEMORIES

        similarity_pool = self.vector_ops.bm25_search(
            query_text=query_text,
            limit=limit,
            min_importance=MIN_IMPORTANCE_SCORE
        )
        return self._enrich_pools(similarity_pool, [], limit)

    def _enrich_pools(
        self,
        similarity_pool: List[Memory],
        hub_pool: List[Memory],
        limit: int
    ) -> List[MemoryDict]:
        """
        The shared enrichment tail: importance filter, pool merge, graph
        traversal, link rerank, access tracking, and dict conversion. One home
        for both the embedding path (search_with_embedding) and the lite path
        (search_text), so enrichment cannot fork between modes.

        Args:
            similarity_pool: Candidate memories from the similarity arm
            hub_pool: Candidate memories from hub discovery (empty for lite)
            limit: Maximum number of memories to return

        Returns:
            List of relevant memory dictionaries with metadata
        """
        similarity_pool = [
            memory for memory in similarity_pool
            if memory.importance_score >= MIN_IMPORTANCE_SCORE
        ]

        # Merge pools (deduplicate, similarity pool takes precedence for scores)
        merged_results = self._merge_memory_pools(similarity_pool, hub_pool)

        if not merged_results:
            logger.debug("No relevant memories found")
            return []

        # (Hub chain already provides some traversal, but this adds explicit link metadata)
        expanded_results = self._include_linked_memories(merged_results[:limit])

        reranked_results = self._rerank_with_links(expanded_results)
        final_results = reranked_results[:limit]

        logger.info(
            f"Found {len(final_results)} relevant memories "
            f"(similarity: {len(similarity_pool)}, hub: {len(hub_pool)})"
        )

        self._track_memory_access(final_results)

        link_ids = _collect_linked_ids(final_results)
        links_by_id = self.db.get_entity_links(link_ids) if link_ids else {}
        return [self._memory_to_dict(m, links_by_id) for m in final_results]

    def _merge_memory_pools(
        self,
        similarity_pool: List[Memory],
        hub_pool: List[Memory]
    ) -> List[Memory]:
        """
        Merge similarity and hub-derived pools into one ranked list.

        Ordering is the stored importance score alone. Newness grace and the
        superseded cap both live inside the scoring formula, so a second
        adjustment here would either double-count the grace or re-implement the
        cap in a place the next reader would not look.

        Args:
            similarity_pool: Memories from hybrid search
            hub_pool: Memories from hub discovery

        Returns:
            Merged, deduplicated list of Memory objects sorted by importance score
        """
        merged = list(similarity_pool)
        seen_ids = {m.id for m in similarity_pool}

        for memory in hub_pool:
            if memory.id not in seen_ids:
                merged.append(memory)
                seen_ids.add(memory.id)

        merged.sort(key=lambda memory: memory.importance_score, reverse=True)
        return merged

    def _track_memory_access(self, memories: List[Memory]) -> None:
        """
        Track access for retrieved memories to update importance scores.

        Updates access_count, last_accessed, and recalculates importance
        scores for each retrieved memory. Only tracks primary memories,
        not linked memories (which are secondary context).

        Args:
            memories: List of Memory objects that were retrieved
        """
        for memory in memories:
            # Global memories are system-curated and have no user row in
            # update_access_stats' scope — attempting the update only produces
            # spurious "failed" warnings for every surfaced global memory.
            if memory.source == 'global':
                continue
            try:
                self.db.update_access_stats(memory.id)
            except Exception as e:
                # Log but don't fail the search - access tracking is enhancement
                logger.warning(
                    f"Failed to update access stats for memory {memory.id}: {e}"
                )

    def _include_linked_memories(
        self,
        primary_memories: List[Memory]
    ) -> List[Memory]:
        """
        Include memories linked to primary search results.

        Traverses memory graph and attaches related memories as children
        of primary memories, preserving link metadata.

        Args:
            primary_memories: List of primary memory search results

        Returns:
            List of primary memories with linked_memories populated
        """
        if not primary_memories:
            return []

        for primary_memory in primary_memories:
            if primary_memory.source == 'global':
                # Global rows live outside the per-user memories table; a
                # traversal finds nothing and would run remove_dead_links.
                primary_memory.linked_memories = []
                continue

            linked_with_metadata = self.linking.traverse_related(
                memory_id=primary_memory.id
            )

            primary_memory.linked_memories = []

            for linked_data in linked_with_metadata:
                linked_memory = linked_data["memory"]
                linked_memory.link_metadata = {
                    "bond": linked_data["bond"],
                    "direction": linked_data["direction"],
                    "depth": linked_data["depth"],
                    "linked_from_id": linked_data["linked_from_id"]
                }
                primary_memory.linked_memories.append(linked_memory)

            logger.debug(
                f"Attached {len(primary_memory.linked_memories)} linked memories "
                f"to primary memory {primary_memory.id}"
            )

        return primary_memories

    def _rerank_with_links(self, primary_memories: List[Memory]) -> List[Memory]:
        """
        Cap each primary's non-primary neighbours, keeping every primary link.

        A neighbour that is itself a primary is part of the answer already: it
        holds its own place in the list and appears in no one's cap. Only
        second-hand memories compete for the two passenger slots, ranked by
        their own score blended with the primary they were reached from.
        """
        primary_ids = {m.id for m in primary_memories}

        for primary_memory in primary_memories:
            linked_memories = getattr(primary_memory, 'linked_memories', None)
            if not linked_memories:
                continue

            primary_links = []
            seen_primary_links = set()
            scored_passengers = []

            for linked in linked_memories:
                if linked.id in primary_ids:
                    if linked.id in seen_primary_links:
                        continue
                    seen_primary_links.add(linked.id)
                    primary_links.append(linked)
                    continue

                linked_importance = getattr(linked, 'importance_score', 0.5)
                primary_importance = getattr(primary_memory, 'importance_score', 0.5)
                score = (
                    PASSENGER_LINKED_WEIGHT * linked_importance
                    + (1 - PASSENGER_LINKED_WEIGHT) * primary_importance
                )
                scored_passengers.append((linked, score))

            scored_passengers.sort(key=lambda pair: pair[1], reverse=True)
            passengers = [
                linked for linked, _ in scored_passengers[:MAX_LINKED_PER_PRIMARY]
            ]
            primary_memory.linked_memories = primary_links + passengers

        return primary_memories

    def _memory_to_dict(self, memory: Memory,
                        links_by_id: Optional[Dict[UUID, List[EntityLink]]] = None) -> MemoryDict:
        """Convert Memory model to dictionary with hierarchical structure."""
        links_by_id = links_by_id if links_by_id is not None else self.db.get_entity_links([memory.id])
        result = {
            "id": str(memory.id),
            "text": memory.text,
            "importance_score": memory.importance_score,
            "similarity_score": memory.similarity_score,  # Sigmoid-normalized RRF score (0-1)
            "vector_similarity": getattr(memory, '_vector_similarity', None),  # Raw cosine similarity
            "_raw_rrf_score": getattr(memory, '_raw_rrf_score', None),  # Raw RRF before sigmoid
            "source": getattr(memory, 'source', 'personal'),  # 'personal' or 'global'
            "created_at": memory.created_at.isoformat() if memory.created_at else None,
            "last_accessed": memory.last_accessed.isoformat() if memory.last_accessed else None,
            "access_count": memory.access_count,
            "happens_at": memory.happens_at.isoformat() if memory.happens_at else None,
            "expires_at": memory.expires_at.isoformat() if memory.expires_at else None,
            "inbound_links": memory.inbound_links if hasattr(memory, 'inbound_links') else [],
            "outbound_links": memory.outbound_links if hasattr(memory, 'outbound_links') else [],
            # Entity links for self-improving loop - shows which hubs this memory connects to
            "entity_links": links_by_id.get(memory.id, []),
            "annotations": memory.annotations if hasattr(memory, 'annotations') else [],
        }

        if hasattr(memory, 'link_metadata'):
            result['link_metadata'] = memory.link_metadata

        if hasattr(memory, 'linked_memories') and memory.linked_memories:
            result['linked_memories'] = [
                self._memory_to_dict(linked, links_by_id)
                for linked in memory.linked_memories
            ]
        else:
            result['linked_memories'] = []

        return result
