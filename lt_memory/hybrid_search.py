"""
Hybrid retrieval over personal and global memories: a BM25 arm and a vector
arm, fused by Reciprocal Rank Fusion with per-intent weights.

`_reciprocal_rank_fusion` scores each arm by the position it assigned, never
by the value, so rescaling `ts_rank` or cosine before the fusion changes
nothing downstream — the knobs are the intent weights and the fusion constant.
Both arms run on a two-worker pool with copied context, because RLS scoping
rides the contextvar and a worker without the copy reads zero rows.

Raw fusion scores cluster in a narrow band near zero, so `similarity_score` on
a fused result is a sigmoid normalization, not the cosine the vector arm
measured; a threshold tuned against one of the two lies on the other.
`_bm25_search` projects `embedding` as NULL, so a result arriving through that
arm carries no embedding and its vector-sourced duplicate is what restores one.
"""
import logging
import math
from typing import List, Tuple, Optional, TYPE_CHECKING
from collections import defaultdict

if TYPE_CHECKING:
    from lt_memory.db_access import LTMemoryDB
    from lt_memory.models import Memory

logger = logging.getLogger(__name__)

HYBRID_DEFAULT_LIMIT = 20
HYBRID_DEFAULT_SIMILARITY_THRESHOLD = 0.5
HYBRID_DEFAULT_MIN_IMPORTANCE = 0.1
HYBRID_OVERSAMPLE_MULTIPLIER = 2
# Ceiling on one search's two concurrent halves. A memory search is interactive:
# a healthy one answers in well under a second, and a stalled database or
# embedding provider never answers at all. The bound turns the second case into
# a named error instead of a turn that hangs with no diagnostic.
SEARCH_FUTURE_CEILING_SECONDS = 120

# Intent-based weights: (bm25_weight, vector_weight)
INTENT_RECALL_BM25 = 0.6
INTENT_RECALL_VECTOR = 0.4
INTENT_EXPLORE_BM25 = 0.3
INTENT_EXPLORE_VECTOR = 0.7
INTENT_EXACT_BM25 = 0.8
INTENT_EXACT_VECTOR = 0.2
INTENT_GENERAL_BM25 = 0.4
INTENT_GENERAL_VECTOR = 0.6

RRF_K = 60


class HybridSearcher:
    """
    Combines BM25 text search with vector similarity for optimal retrieval.

    Uses Reciprocal Rank Fusion (RRF) to combine results from both methods,
    with intent-aware weighting to optimize for different query types.

    Note: Entity-based retrieval is handled separately by HubDiscoveryService,
    which provides a proper retrieval path rather than score boosting.
    """

    def __init__(self, db_access: 'LTMemoryDB'):
        self.db = db_access

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: List[float],
        search_intent: str = "general",
        limit: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        min_importance: Optional[float] = None
    ) -> List['Memory']:
        """
        Perform hybrid search combining BM25 and vector similarity.

        Args:
            query_text: Text query for BM25 search
            query_embedding: Embedding for vector search
            search_intent: Intent type (recall/explore/exact/general)
            limit: Maximum results to return (default from config)
            similarity_threshold: Minimum similarity for vector search (default from config)
            min_importance: Minimum importance score (default from config)

        Returns:
            List of Memory objects ranked by hybrid score
        """
        limit = limit if limit is not None else HYBRID_DEFAULT_LIMIT
        similarity_threshold = similarity_threshold if similarity_threshold is not None else HYBRID_DEFAULT_SIMILARITY_THRESHOLD
        min_importance = min_importance if min_importance is not None else HYBRID_DEFAULT_MIN_IMPORTANCE
        oversample = HYBRID_OVERSAMPLE_MULTIPLIER

        # Run searches in parallel. BM25 (tsvector/GIN) and vector (pgvector)
        # are independent Postgres round-trips; each opens its own pooled
        # session, so no shared-connection hazard. Context is copied so RLS
        # user scoping travels into the worker threads.
        from concurrent.futures import ThreadPoolExecutor, wait
        from contextvars import copy_context

        def _run_bm25():
            return self._bm25_search(
                query_text,
                limit=limit * oversample,
                min_importance=min_importance
            )

        def _run_vector():
            return self._vector_search(
                query_embedding,
                limit=limit * oversample,
                similarity_threshold=similarity_threshold,
                min_importance=min_importance
            )

        # Constructed, not used as a context manager: __exit__ shuts down with
        # wait=True, which would block on the very thread the ceiling stops
        # waiting for.
        executor = ThreadPoolExecutor(max_workers=2)
        try:
            bm25_future = executor.submit(copy_context().run, _run_bm25)
            vector_future = executor.submit(copy_context().run, _run_vector)
            _, not_done = wait([bm25_future, vector_future], timeout=SEARCH_FUTURE_CEILING_SECONDS)
            if not_done:
                stalled = ", ".join(
                    name
                    for future, name in ((bm25_future, "BM25"), (vector_future, "vector"))
                    if future in not_done
                )
                raise RuntimeError(
                    f"Hybrid search gave no answer within "
                    f"{SEARCH_FUTURE_CEILING_SECONDS}s waiting on {stalled}. That is "
                    "an unresponsive database or embedding provider, not an empty "
                    "result set."
                )
            bm25_results = bm25_future.result()
            vector_results = vector_future.result()
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        weights = {
            "recall": (INTENT_RECALL_BM25, INTENT_RECALL_VECTOR),
            "explore": (INTENT_EXPLORE_BM25, INTENT_EXPLORE_VECTOR),
            "exact": (INTENT_EXACT_BM25, INTENT_EXACT_VECTOR),
            "general": (INTENT_GENERAL_BM25, INTENT_GENERAL_VECTOR),
        }

        bm25_weight, vector_weight = weights.get(search_intent, weights["general"])

        fused_results = self._reciprocal_rank_fusion(
            bm25_results,
            vector_results,
            bm25_weight,
            vector_weight,
            limit
        )

        logger.info(
            f"Hybrid search: {len(bm25_results)} BM25 + {len(vector_results)} vector "
            f"-> {len(fused_results)} fused results (intent: {search_intent})"
        )

        return fused_results

    def bm25_search(
        self,
        query_text: str,
        limit: int,
        min_importance: float = HYBRID_DEFAULT_MIN_IMPORTANCE,
    ) -> List['Memory']:
        """
        BM25-only candidate generation for the lite surfacing path.

        The text arm alone: no vector arm and no fusion, because the caller has
        no query embedding. The lexemes are OR-matched (match_all=False): a
        natural-language message carries framing words no memory contains, and
        AND-matching them would retrieve nothing. `similarity_score` is left
        unset (None): lite has no similarity measure, and the proactive trinket's
        relevance gate guards None, so it renders no relevance attribute.

        Args:
            query_text: Text query for BM25 search
            limit: Maximum results to return (before the arm's oversample)
            min_importance: Minimum importance score filter

        Returns:
            List of Memory models ranked by text rank
        """
        tuples = self._bm25_search(
            query_text,
            limit=limit * HYBRID_OVERSAMPLE_MULTIPLIER,
            min_importance=min_importance,
            match_all=False,
        )
        return [memory for memory, _rank in tuples]

    def _bm25_search(
        self,
        query_text: str,
        limit: int,
        min_importance: float,
        match_all: bool = True,
    ) -> List[Tuple['Memory', float]]:
        """
        Perform BM25 text search using PostgreSQL full-text search.

        Searches both personal memories (RLS-filtered) and global memories (no RLS)
        via UNION. Results are tagged with source='personal' or source='global'.
        The embedding column is projected as NULL: the per-row embedding jsonb decode per
        row is pure dead weight here — RRF fusion uses only ranks and scores,
        and vector-sourced duplicates overwrite the map entry with the
        vector-search row (which carries the embedding).

        match_all=True ANDs the query lexemes (plainto_tsquery), the hybrid arm's
        behavior. match_all=False ORs them for the lite arm: a whole message
        carries framing words no memory contains, and AND-matching them would
        retrieve nothing, so the lite arm matches any lexeme and ranks by ts_rank.

        Returns list of (Memory, score) tuples.
        """
        resolved_user_id = self.db._resolve_user_id()

        if match_all:
            tsquery = "plainto_tsquery('english', %(query)s)"
        else:
            tsquery = "to_tsquery('english', replace(plainto_tsquery('english', %(query)s)::text, '&', '|'))"

        with self.db.session_manager.get_session(resolved_user_id) as session:
            query = f"""
            (
                SELECT m.id, m.user_id, m.text, NULL::jsonb AS embedding, m.importance_score,
                       m.created_at, m.updated_at, m.expires_at, m.access_count,
                       m.mention_count, m.last_accessed, m.happens_at,
                       m.inbound_links, m.outbound_links,
                       m.is_archived, m.archived_at,
                       m.activity_days_at_creation, m.activity_days_at_last_access,
                       m.annotations, m.source_segment_id,
                       ts_rank(m.search_vector, {tsquery}) as rank,
                       'personal' as source
                FROM memories m
                WHERE m.search_vector @@ {tsquery}
                  AND m.importance_score >= %(min_importance)s
                  AND (m.expires_at IS NULL OR m.expires_at > NOW())
                  AND m.is_archived = FALSE
            )
            UNION ALL
            (
                SELECT gm.id, NULL::uuid as user_id, gm.text, NULL::jsonb AS embedding, gm.importance_score,
                       gm.created_at, gm.updated_at, NULL::timestamptz as expires_at, 0 as access_count,
                       0 as mention_count, NULL::timestamptz as last_accessed, gm.happens_at,
                       gm.inbound_links, gm.outbound_links,
                       gm.is_archived, gm.archived_at,
                       NULL::int as activity_days_at_creation, NULL::int as activity_days_at_last_access,
                       '[]'::jsonb as annotations,
                       NULL::uuid as source_segment_id,
                       ts_rank(gm.search_vector, {tsquery}) as rank,
                       'global' as source
                FROM global_memories_runtime gm
                WHERE gm.search_vector @@ {tsquery}
                  AND gm.is_archived = FALSE
            )
            ORDER BY rank DESC
            LIMIT %(limit)s
            """

            results = session.execute_query(query, {
                'query': query_text,
                'limit': limit,
                'min_importance': min_importance
            })

            from lt_memory.models import Memory  # Runtime import to avoid circular
            tuples = []
            for row in results:
                source = row.pop('source', 'personal')
                memory = Memory(**row)
                memory.source = source
                tuples.append((memory, row['rank']))
            return tuples

    def _vector_search(
        self,
        query_embedding: List[float],
        limit: int,
        similarity_threshold: float,
        min_importance: float
    ) -> List[Tuple['Memory', float]]:
        """
        Perform vector similarity search.

        Returns list of (Memory, score) tuples.
        """
        memories = self.db.search_similar(
            query_embedding=query_embedding,
            limit=limit,
            similarity_threshold=similarity_threshold,
            min_importance=min_importance
        )

        results = []
        for memory in memories:
            if memory.similarity_score is None:
                raise RuntimeError(
                    f"Memory {memory.id} missing similarity_score - "
                    f"this indicates db.search_similar() did not populate the transient field"
                )
            results.append((memory, memory.similarity_score))

        return results

    def _reciprocal_rank_fusion(
        self,
        bm25_results: List[Tuple['Memory', float]],
        vector_results: List[Tuple['Memory', float]],
        bm25_weight: float,
        vector_weight: float,
        limit: int
    ) -> List['Memory']:
        """
        Combine results using Reciprocal Rank Fusion (RRF) with sigmoid normalization.

        RRF formula: score(d) = Σ(1 / (k + rank(d)))
        where k is a constant (typically 60) that determines how quickly scores decay.

        Raw RRF scores are compressed into ~0.007-0.016 range which provides poor
        discrimination. We apply sigmoid transformation to spread scores into
        a useful 0-1 range for meaningful thresholding and interpretability.
        """
        k = RRF_K

        rrf_scores = defaultdict(float)
        memory_map = {}

        for rank, (memory, _) in enumerate(bm25_results, 1):
            rrf_scores[memory.id] += bm25_weight * (1.0 / (k + rank))
            memory_map[memory.id] = memory

        for rank, (memory, cosine_sim) in enumerate(vector_results, 1):
            rrf_scores[memory.id] += vector_weight * (1.0 / (k + rank))
            memory._vector_similarity = cosine_sim  # Preserve for logging
            memory_map[memory.id] = memory

        sorted_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        # Apply sigmoid transformation to spread scores into useful 0-1 range
        # Raw RRF scores cluster around 0.007-0.016; sigmoid with k=1000 and
        # midpoint=0.009 spreads this to ~0.1-0.85 for meaningful discrimination
        def sigmoid_normalize(raw_score: float) -> float:
            # k=1000 provides good spread, midpoint=0.009 centers on typical RRF range
            return 1.0 / (1.0 + math.exp(-1000 * (raw_score - 0.009)))

        results = []
        for memory_id, raw_rrf_score in sorted_ids[:limit]:
            memory = memory_map[memory_id]
            # Store sigmoid-normalized score for interpretable thresholding
            memory.similarity_score = sigmoid_normalize(raw_rrf_score)
            memory._raw_rrf_score = raw_rrf_score  # Preserve raw for debugging
            results.append(memory)
        return results

