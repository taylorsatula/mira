"""
The storage gateway: every statement that inserts or updates `memories` and
`entities`, plus the reads shared across the retrieval paths. `hybrid_search`
and `hub_discovery` issue their own read statements against the same tables,
so SQL in this package is not confined to this file.

`_resolve_user_id()` decides whose rows a statement can see: an explicit
`user_id` wins, the ambient contextvar is next, and with neither it raises
`ValueError` instead of querying. Row visibility is the database's RLS policy,
so a method that skips the resolver does not widen the result — it returns zero
rows, which reads downstream as "nothing stored", and that is why the resolver
raises rather than falling back. `get_users_with_memory_enabled()` is the one
method on an admin (BYPASSRLS) session.

`update_memory()` wraps the `_JSONB_MEMORY_FIELDS` columns in `Jsonb()`; a raw
list or dict for one of those columns is the only reason that frozenset
exists — the driver cannot adapt it alone. Every parameter used inside a
variadic jsonb function here carries an explicit cast, because Postgres cannot
infer one and fails the statement at parse time.

`_SCORING_FORMULA_SQL` is read from `scoring_formula.sql` once at import and
interpolated into `_recalculate_importance_scores()`.

`apply_pin_boost`, `get_memories_by_segment_id`, and the `transaction()`
context manager have no caller in this repo; re-activating one needs a real
consumer, not just a signature that looks useful.
"""
import logging
import json
from contextlib import contextmanager
from pathlib import Path
from typing import List, Dict, Any, Optional
from uuid import UUID

import numpy as np
from psycopg.types.json import Jsonb

from lt_memory.models import (
    DEFAULT_IMPORTANCE_SCORE,
    GlobalMemoryRow,
    Memory,
    ExtractedMemory,
    MemoryLink,
    MemoryLinkEntry,
    UserMemorySettings,
    MemoryPageResult,
    EntityPairRow,
    Entity,
    EntityLink,
)

from utils.timezone_utils import utc_now, format_utc_iso
from utils.user_context import get_current_user_id
from utils.tag_parser import parse_memory_id
from utils.database_session_manager import LTMemorySessionManager, LTMemorySession

from config import config

logger = logging.getLogger(__name__)

# memories-table columns stored as JSONB: values passed to update_memory for
# these fields are raw Python lists/dicts and must be wrapped in Jsonb() for
# psycopg — the driver cannot adapt them on its own.
_JSONB_MEMORY_FIELDS = frozenset(
    {"inbound_links", "outbound_links", "annotations"}
)


def _load_scoring_formula() -> str:
    """
    Load scoring formula SQL from dedicated file.

    The formula is stored in lt_memory/scoring_formula.sql for easy viewing
    and version control. This function is called once at module initialization.

    Returns:
        SQL expression for importance_score calculation
    """
    formula_path = Path(__file__).parent / 'scoring_formula.sql'
    with open(formula_path, 'r') as f:
        return f.read().strip()


_SCORING_FORMULA_SQL = _load_scoring_formula()


class LTMemoryDB:
    """
    Database gateway for LT_Memory operations.

    Provides type-safe database access with Pydantic model returns.
    All operations support both ambient user context and explicit user_id parameters.
    """

    def __init__(self, session_manager: LTMemorySessionManager):
        """
        Initialize database gateway.

        Args:
            session_manager: Session manager for database connections
        """
        self.session_manager = session_manager

    def _resolve_user_id(self, user_id: Optional[str] = None) -> str:
        """
        Resolve effective user_id from explicit parameter or ambient context.

        Args:
            user_id: Explicit user ID (takes precedence)

        Returns:
            Resolved user ID

        Raises:
            ValueError: If no user_id available from either source
            RuntimeError: If ambient context lookup fails when user_id is None
        """
        if user_id is not None:
            return str(user_id)

        try:
            return get_current_user_id()
        except RuntimeError:
            raise ValueError(
                "No user_id provided and no ambient user context available. "
                "Scheduled tasks must pass explicit user_id."
            )

    @contextmanager
    def _session_scope(self, user_id: str, session: Optional['LTMemorySession']):
        """Reuse the caller's session, or own one for the duration of one write.

        Every write method takes an optional `session` so a multi-step operation
        (memory consolidation) can put its writes in one transaction. Passing
        None keeps the previous behaviour exactly: a fresh pooled session, its
        own transaction, committed on exit.
        """
        if session is not None:
            yield session
            return
        with self.session_manager.get_session(user_id) as owned:
            with owned.transaction():
                yield owned

    @contextmanager
    def transaction(self, user_id: Optional[str] = None):
        """
        Provide transaction context for multi-step operations.

        Usage:
            with db.transaction(user_id) as session:
                # Multiple operations in single transaction
                pass

        Args:
            user_id: User ID for session context

        Yields:
            Database session with active transaction
        """
        resolved_user_id = self._resolve_user_id(user_id)
        with self.session_manager.get_session(resolved_user_id) as session:
            with session.transaction():
                yield session


    def store_memories(
        self,
        memories: List[ExtractedMemory],
        embeddings: Optional[List[List[float]]] = None,
        user_id: Optional[str] = None,
        session: Optional['LTMemorySession'] = None,
    ) -> List[UUID]:
        """
        Bulk insert extracted memories with optional embeddings.

        Args:
            memories: List of ExtractedMemory objects
            embeddings: Optional list of embedding vectors (must match length of memories)
            user_id: User ID (uses ambient context if None)

        Returns:
            List of created memory UUIDs

        Raises:
            ValueError: If embeddings provided but length doesn't match memories
        """
        if not memories:
            return []

        if embeddings is not None and len(embeddings) != len(memories):
            raise ValueError(
                f"Embeddings length ({len(embeddings)}) must match memories length ({len(memories)})"
            )

        resolved_user_id = self._resolve_user_id(user_id)

        # Capture current activity days for snapshots (vacation-proof scoring)
        from utils.user_context import get_user_cumulative_activity_days
        current_activity_days = get_user_cumulative_activity_days()

        if embeddings is None:
            embeddings = [None] * len(memories)

        with self._session_scope(resolved_user_id, session) as using_session:
            params: Dict[str, Any] = {
                'user_id': resolved_user_id,
                'created_at': utc_now(),
                'activity_days_at_creation': current_activity_days,
                'activity_days_at_last_access': current_activity_days,
            }
            values_clauses = []

            for idx, memory in enumerate(memories):
                values_clauses.append(
                    f"(%(user_id)s, %(text_{idx})s, %(embedding_{idx})s, "
                    f"%(importance_score_{idx})s, %(expires_at_{idx})s, "
                    f"%(happens_at_{idx})s, %(created_at)s, "
                    f"%(activity_days_at_creation)s, %(activity_days_at_last_access)s, "
                    f"%(source_segment_id_{idx})s)"
                )
                params[f'text_{idx}'] = memory.text
                params[f'embedding_{idx}'] = embeddings[idx]
                params[f'importance_score_{idx}'] = memory.importance_score
                params[f'expires_at_{idx}'] = memory.expires_at
                params[f'happens_at_{idx}'] = memory.happens_at
                params[f'source_segment_id_{idx}'] = (
                    str(memory.source_segment_id) if memory.source_segment_id else None
                )

            insert_sql = f"""
            INSERT INTO memories (
                user_id, text, embedding, importance_score,
                expires_at, happens_at, created_at,
                activity_days_at_creation, activity_days_at_last_access,
                source_segment_id
            ) VALUES {', '.join(values_clauses)}
            RETURNING id
            """

            results = using_session.execute_query(insert_sql, params)
            created_ids = [row['id'] for row in results]

            logger.info(f"Created {len(created_ids)} memories for user {resolved_user_id}")
            return created_ids

    def get_memory(
        self,
        memory_id: UUID,
        user_id: Optional[str] = None
    ) -> Optional[Memory]:
        """
        Fetch single memory by ID.

        Args:
            memory_id: Memory UUID
            user_id: User ID (uses ambient context if None)

        Returns:
            Memory model or None if not found
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            query = """
            SELECT * FROM memories
            WHERE id = %(memory_id)s
            LIMIT 1
            """

            result = session.execute_single(query, {'memory_id': memory_id})

            if not result:
                return None

            return Memory(**result)

    def get_memories_by_ids(
        self,
        memory_ids: List[UUID],
        user_id: Optional[str] = None
    ) -> List[Memory]:
        """
        Fetch multiple memories by IDs.

        Args:
            memory_ids: List of memory UUIDs
            user_id: User ID (uses ambient context if None)

        Returns:
            List of Memory models (may be fewer than requested if some not found)
        """
        if not memory_ids:
            return []

        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            query = """
            SELECT * FROM memories
            WHERE id = ANY(%s::uuid[])
            ORDER BY importance_score DESC
            """

            results = session.execute_query(query, (
                list(memory_ids),
            ))

            return [Memory(**row) for row in results]

    def get_memories_by_segment_id(
        self,
        segment_id: UUID,
        user_id: Optional[str] = None
    ) -> List[Memory]:
        """
        Fetch all memories extracted from a specific segment.

        Args:
            segment_id: Source segment UUID (message ID of segment boundary)
            user_id: User ID (uses ambient context if None)

        Returns:
            List of Memory models ordered by creation time
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            query = """
            SELECT * FROM memories
            WHERE source_segment_id = %(segment_id)s
            ORDER BY created_at ASC
            """

            results = session.execute_query(query, {'segment_id': segment_id})
            return [Memory(**row) for row in results]

    def update_memory(
        self,
        memory_id: UUID,
        updates: Dict[str, Any],
        user_id: Optional[str] = None,
        session: Optional['LTMemorySession'] = None,
    ) -> Memory:
        """
        Update memory fields.

        Args:
            memory_id: Memory UUID
            updates: Dictionary of field -> value updates
            user_id: User ID (uses ambient context if None)

        Returns:
            Updated Memory model

        Raises:
            ValueError: If memory not found
        """
        resolved_user_id = self._resolve_user_id(user_id)

        set_clauses = []
        params = {'memory_id': memory_id}

        for field, value in updates.items():
            param_name = f'update_{field}'
            set_clauses.append(f"{field} = %({param_name})s")
            # Raw lists/dicts raise `cannot adapt type 'dict'` at the driver boundary
            # (the memory curator's merge_memories died to this in the wild)
            params[param_name] = Jsonb(value) if field in _JSONB_MEMORY_FIELDS else value

        set_clauses.append("updated_at = NOW()")

        set_clause = ", ".join(set_clauses)

        with self._session_scope(resolved_user_id, session) as using_session:
            query = f"""
            UPDATE memories
            SET {set_clause}
            WHERE id = %(memory_id)s
            RETURNING *
            """

            result = using_session.execute_single(query, params)

            if not result:
                raise ValueError(f"Memory {memory_id} not found")

            return Memory(**result)

    def archive_memory(
        self,
        memory_id: UUID,
        user_id: Optional[str] = None,
        session: Optional['LTMemorySession'] = None,
    ) -> None:
        """
        Archive a memory (soft delete).

        Args:
            memory_id: Memory UUID
            user_id: User ID (uses ambient context if None)
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self._session_scope(resolved_user_id, session) as using_session:
            using_session.execute_update("""
                UPDATE memories
                SET is_archived = TRUE,
                    archived_at = NOW(),
                    updated_at = NOW()
                WHERE id = %(memory_id)s
            """, {'memory_id': memory_id})

            self._recount_entity_link_counts([memory_id], using_session)

        if session is None:
            # Dead-link cleanup opens its own transactions; a caller that owns
            # the transaction runs it after commit, not inside the caller's.
            self.remove_dead_links([memory_id], user_id=resolved_user_id)

        logger.info(f"Archived memory {memory_id} and cleaned up dead links")


    def update_last_tended(
        self,
        memory_ids: List[UUID],
        user_id: Optional[str] = None
    ) -> None:
        """
        Mark memories as tended by the curator at the current time.

        Called by MemoryCuratorAgent.on_completion after a curation run so the
        floor trigger's 'random among unseen' sampling can exclude recently-
        tended memories. RLS-scoped via the session manager.

        Args:
            memory_ids: Memory UUIDs tended in this run
            user_id: User ID (uses ambient context if None)
        """
        if not memory_ids:
            return

        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            session.execute_update("""
                UPDATE memories
                SET last_tended_at = NOW()
                WHERE id = ANY(%(memory_ids)s::uuid[])
            """, {'memory_ids': list(memory_ids)})

        logger.info(f"Updated last_tended_at for {len(memory_ids)} memories")

    def get_floor_candidates(
        self,
        floor_threshold: float,
        unseen_days: int,
        sample_size: int,
        user_id: Optional[str] = None
    ) -> List[UUID]:
        """
        Random sample of low-value memories not tended recently.

        The floor trigger's bounded surface: deterministic, no LLM. A memory is
        eligible when it is below the importance threshold AND either it was
        tended before the cutoff OR it was never tended (NULL) but was created
        before the cutoff (integration never ran for it). Random ordering caps
        cost by giving coverage without a full sweep. RLS-scoped via the
        session manager.

        Args:
            floor_threshold: importance_score strictly below this value
            unseen_days: wall-clock staleness window (days)
            sample_size: maximum number of memories to return
            user_id: User ID (uses ambient context if None)

        Returns:
            Up to sample_size memory UUIDs, randomly ordered.
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            query = """
                SELECT id
                FROM memories
                WHERE is_archived = FALSE
                  AND importance_score < %(floor_threshold)s
                  AND (
                        last_tended_at < NOW() - make_interval(days => %(unseen_days)s)
                     OR (last_tended_at IS NULL
                         AND created_at < NOW() - make_interval(days => %(unseen_days)s))
                  )
                ORDER BY random()
                LIMIT %(sample_size)s
            """
            results = session.execute_query(query, {
                'floor_threshold': floor_threshold,
                'unseen_days': unseen_days,
                'sample_size': sample_size,
            })

            return [row['id'] for row in results]

    # The UNION queries below use explicit column lists; a compatibility VIEW
    # over global_memories that adds default columns could allow SELECT *
    # branches instead. Consider if these queries are ever restructured.

    def search_similar(
        self,
        query_embedding: List[float],
        limit: int = 10,
        similarity_threshold: float = 0.7,
        min_importance: float = 0.1,
        user_id: Optional[str] = None
    ) -> List[Memory]:
        """
        Vector similarity search using cosine distance.

        Searches both personal memories (RLS-filtered) and global memories (no RLS)
        via UNION. Results are tagged with source='personal' or source='global'.

        Args:
            query_embedding: Query vector from the install's embeddings provider
            limit: Maximum results to return
            similarity_threshold: Minimum cosine similarity (0-1)
            min_importance: Minimum importance score filter (personal only)
            user_id: User ID (uses ambient context if None)

        Returns:
            List of Memory models sorted by similarity, with source attribute set
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            query = """
            (
                SELECT m.id, m.user_id, m.text, m.embedding, m.importance_score,
                       m.created_at, m.updated_at, m.expires_at, m.access_count,
                       m.mention_count, m.last_accessed, m.happens_at,
                       m.inbound_links, m.outbound_links,
                       m.is_archived, m.archived_at,
                       m.activity_days_at_creation, m.activity_days_at_last_access,
                       m.annotations, m.source_segment_id,
                       1 - (m.embedding <=> %(query_embedding)s::vector) as similarity_score,
                       'personal' as source
                FROM memories m
                WHERE m.importance_score >= %(min_importance)s
                  AND (m.expires_at IS NULL OR m.expires_at > NOW())
                  AND m.is_archived = FALSE
                  AND m.embedding IS NOT NULL
                  AND (m.embedding <=> %(query_embedding)s::vector) <= %(max_distance)s
            )
            UNION ALL
            (
                SELECT gm.id, NULL::uuid as user_id, gm.text, gm.embedding, gm.importance_score,
                       gm.created_at, gm.updated_at, NULL::timestamptz as expires_at, 0 as access_count,
                       0 as mention_count, NULL::timestamptz as last_accessed, gm.happens_at,
                       gm.inbound_links, gm.outbound_links,
                       gm.is_archived, gm.archived_at,
                       NULL::int as activity_days_at_creation, NULL::int as activity_days_at_last_access,
                       '[]'::jsonb as annotations, NULL::uuid as source_segment_id,
                       1 - (gm.embedding <=> %(query_embedding)s::vector) as similarity_score,
                       'global' as source
                FROM global_memories_runtime gm
                WHERE gm.is_archived = FALSE
                  AND gm.embedding IS NOT NULL
                  AND (gm.embedding <=> %(query_embedding)s::vector) <= %(max_distance)s
            )
            ORDER BY similarity_score DESC
            LIMIT %(limit)s
            """

            results = session.execute_query(query, {
                'query_embedding': query_embedding,
                'limit': limit,
                # Distance spelling of the similarity threshold — algebraically
                # identical (`1 - d >= t ⟺ d <= 1 - t`), one fewer computed
                # expression in the WHERE clause; both forms filter after the
                # scan, so neither is index-driven.
                'max_distance': 1.0 - similarity_threshold,
                'min_importance': min_importance
            })

            memories = []
            for row in results:
                source = row.pop('source', 'personal')
                memory = Memory(**row)
                memory.source = source
                memories.append(memory)

            return memories

    def get_all_memories(
        self,
        include_archived: bool = False,
        user_id: Optional[str] = None
    ) -> List[Memory]:
        """
        Fetch all memories for a user.

        Args:
            include_archived: Whether to include archived memories
            user_id: User ID (uses ambient context if None)

        Returns:
            List of all Memory objects
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            if include_archived:
                query = "SELECT * FROM memories ORDER BY created_at DESC"
            else:
                query = """
                SELECT * FROM memories
                WHERE is_archived = FALSE
                ORDER BY created_at DESC
                """
            results = session.execute_query(query, {})
            return [Memory(**row) for row in results]

    def get_memories_paginated(
        self,
        limit: int,
        offset: int = 0,
        include_archived: bool = False,
        user_id: Optional[str] = None,
        search: Optional[str] = None
    ) -> MemoryPageResult:
        """
        Fetch memories with pagination.

        Args:
            limit: Maximum number of records to return
            offset: Number of records to skip
            include_archived: Whether to include archived memories
            user_id: User ID (uses ambient context if None)
            search: Optional full-text query matched against search_vector

        Returns:
            MemoryPageResult with memories, has_more, next_offset, search_query
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            conditions = [] if include_archived else ["is_archived = FALSE"]
            if search:
                conditions.append(
                    "search_vector @@ plainto_tsquery('english', %(search)s)"
                )
            where = f" WHERE {' AND '.join(conditions)}" if conditions else ""

            # Fetch limit + 1 to check if more results exist
            query = f"SELECT * FROM memories{where} ORDER BY created_at DESC LIMIT %(limit)s OFFSET %(offset)s"
            params: dict = {'limit': limit + 1, 'offset': offset}
            if search:
                params['search'] = search
            results = session.execute_query(query, params)

            has_more = len(results) > limit
            memories = [Memory(**row) for row in results[:limit]]

            return {
                'memories': [m.model_dump() for m in memories],
                'has_more': has_more,
                'next_offset': offset + limit if has_more else None,
                'search_query': search
            }


    def _recalculate_importance_scores(
        self,
        memory_ids: List[UUID],
        session: LTMemorySession
    ) -> int:
        """
        Recalculate importance scores for given memories using activity-based decay formula.

        The formula is loaded from lt_memory/scoring_formula.sql (see that file for
        complete documentation of the scoring algorithm).

        Args:
            memory_ids: List of memory UUIDs to recalculate
            session: Database session

        Returns:
            Number of memories updated
        """
        if not memory_ids:
            return 0

        # Use positional param %s with tuple for PostgreSQL array type
        recalc_query = f"""
        UPDATE memories m
        SET
            importance_score = {_SCORING_FORMULA_SQL},
            updated_at = NOW()
        FROM users u
        WHERE m.id = ANY(%s::uuid[])
          AND m.user_id = u.id
        """

        result = session.execute_update(recalc_query, (
            list(memory_ids),
        ))

        return result if result else 0

    def _recount_entity_link_counts(
        self,
        memory_ids: List[UUID],
        session: LTMemorySession
    ) -> None:
        """
        Recount link_count for every entity linked by the given memories.

        Recount, not decrement: link_count is a live tally of non-archived
        linked memories (mirrors merge_entities), so archived memories stop
        inflating entity hub scores and merge-prompt link counts. Called after
        memories are archived, inside the archiving transaction.

        Args:
            memory_ids: Memory UUIDs whose linked entities need a recount
            session: Database session
        """
        session.execute_update("""
            UPDATE entities
            SET link_count = (
                    SELECT COUNT(*)
                    FROM memory_entities me
                    JOIN memories m ON m.id = me.memory_id
                    WHERE me.entity_id = entities.id
                      AND m.is_archived = FALSE
                ),
                updated_at = NOW()
            WHERE id IN (
                SELECT DISTINCT entity_id
                FROM memory_entities
                WHERE memory_id = ANY(%(memory_ids)s::uuid[])
            )
        """, {'memory_ids': list(memory_ids)})

    def update_access_stats(
        self,
        memory_id: UUID,
        user_id: Optional[str] = None
    ) -> Memory:
        """
        Record memory access and recalculate importance score.

        Args:
            memory_id: Memory UUID
            user_id: User ID (uses ambient context if None)

        Returns:
            Updated Memory model

        Raises:
            ValueError: If memory not found
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            with session.transaction():
                access_update = """
                UPDATE memories m
                SET
                    access_count = access_count + 1,
                    last_accessed = NOW(),
                    activity_days_at_last_access = u.cumulative_activity_days
                FROM users u
                WHERE m.id = %(memory_id)s
                  AND m.user_id = u.id
                RETURNING m.id
                """

                result = session.execute_single(access_update, {
                    'memory_id': memory_id
                })

                if not result:
                    raise ValueError(f"Memory {memory_id} not found")

                self._recalculate_importance_scores([memory_id], session)

                # Fetch in THIS transaction: get_memory opens a second pooled
                # connection and would miss the uncommitted UPDATE above
                result = session.execute_single("""
                    SELECT * FROM memories
                    WHERE id = %(memory_id)s
                    LIMIT 1
                """, {'memory_id': memory_id})
                if not result:
                    raise RuntimeError(
                        f"Memory {memory_id} disappeared between UPDATE and SELECT"
                    )
                return Memory(**result)

    def apply_pin_boost(
        self,
        short_ids: List[str],
        user_id: Optional[str] = None
    ) -> int:
        if not short_ids:
            return 0

        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            with session.transaction():
                like_patterns = [f"{parse_memory_id(sid).lower()}%" for sid in short_ids]

                update_query = """
                UPDATE memories m
                SET
                    access_count = access_count + 1,
                    last_accessed = NOW(),
                    activity_days_at_last_access = u.cumulative_activity_days
                FROM users u
                WHERE m.user_id = u.id
                  AND (""" + " OR ".join([
                    f"REPLACE(m.id::text, '-', '') LIKE %(pattern_{i})s"
                    for i in range(len(like_patterns))
                ]) + """)
                RETURNING m.id
                """

                params = {f'pattern_{i}': p for i, p in enumerate(like_patterns)}
                result = session.execute_query(update_query, params)
                updated_count = len(result)

                if updated_count > 0:
                    memory_ids = [row['id'] for row in result]
                    self._recalculate_importance_scores(memory_ids, session)
                    logger.info(f"Applied pin boost to {updated_count} memories")

                return updated_count

    def apply_mention_boost(
        self,
        memory_ids: List[str],
        user_id: Optional[str] = None
    ) -> int:
        if not memory_ids:
            return 0

        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            with session.transaction():
                update_query = """
                UPDATE memories
                SET mention_count = mention_count + 1
                WHERE id = ANY(%(memory_ids)s::uuid[])
                RETURNING id
                """

                result = session.execute_query(update_query, {
                    'memory_ids': memory_ids
                })
                updated_count = len(result)

                if updated_count > 0:
                    updated_ids = [row['id'] for row in result]
                    self._recalculate_importance_scores(updated_ids, session)
                    logger.info(f"Applied mention boost to {updated_count} memories")

                return updated_count

    def bulk_recalculate_scores(
        self,
        user_id: Optional[str] = None,
        batch_size: int = 1000
    ) -> int:
        """
        Recalculate importance scores for stale memories.

        Used for periodic maintenance - recalculates scores for memories
        that haven't been accessed in 7+ days using the shared scoring formula.

        Args:
            user_id: User ID (uses ambient context if None)
            batch_size: Number of memories to process

        Returns:
            Number of memories updated
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            stale_query = """
            SELECT id FROM memories
            WHERE (last_accessed < NOW() - INTERVAL '7 days' OR last_accessed IS NULL)
              AND importance_score > 0.001
              AND is_archived = FALSE
            LIMIT %(batch_size)s
            """

            stale_ids = [row['id'] for row in session.execute_query(stale_query, {
                'batch_size': batch_size
            })]

            if not stale_ids:
                return 0

            updated_count = self._recalculate_importance_scores(stale_ids, session)

            # Use positional param %s with tuple for PostgreSQL array type
            archive_query = """
            UPDATE memories
            SET is_archived = TRUE,
                archived_at = NOW()
            WHERE id = ANY(%s::uuid[])
              AND importance_score <= 0.001
              AND is_archived = FALSE
            RETURNING id
            """

            archived = session.execute_query(archive_query, (
                list(stale_ids),
            ))
            archived_count = len(archived)
            archived_ids = [row['id'] for row in archived]

            if archived_ids:
                # Mirror archive_memory: link_count tracks non-archived links only
                self._recount_entity_link_counts(archived_ids, session)

        # Mirror archive_memory: remove_dead_links outside our transaction (opens its own session)
        if archived_ids:
            self.remove_dead_links(archived_ids, user_id=resolved_user_id)

        logger.info(
            f"Bulk recalculated {updated_count} memories, archived {archived_count}"
        )

        return updated_count

    def recalculate_temporal_scores(
        self,
        user_id: Optional[str] = None,
        batch_size: int = 1000
    ) -> int:
        """
        Recalculate importance scores for memories with temporal fields.

        Ensures memories with happens_at or expires_at dates get score updates
        even if not accessed. Focuses on temporal windows where multipliers matter:
        - 30 days before event (a month to build up importance)
        - 7 days after event (a week of decay before dropping off)

        Args:
            user_id: User ID (uses ambient context if None)
            batch_size: Maximum memories to process per call

        Returns:
            Number of memories updated
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            temporal_query = """
            SELECT id FROM memories
            WHERE is_archived = FALSE
              AND (
                (happens_at IS NOT NULL
                 AND happens_at BETWEEN NOW() - INTERVAL '7 days' AND NOW() + INTERVAL '30 days')
                OR
                (expires_at IS NOT NULL
                 AND expires_at BETWEEN NOW() - INTERVAL '7 days' AND NOW() + INTERVAL '30 days')
              )
            LIMIT %(batch_size)s
            """

            temporal_ids = [row['id'] for row in session.execute_query(
                temporal_query,
                {'batch_size': batch_size}
            )]

            if not temporal_ids:
                logger.debug("No temporal memories in relevant windows")
                return 0

            updated_count = self._recalculate_importance_scores(temporal_ids, session)

            # Use positional param %s with tuple for PostgreSQL array type
            archive_query = """
            UPDATE memories
            SET is_archived = TRUE,
                archived_at = NOW()
            WHERE id = ANY(%s::uuid[])
              AND importance_score <= 0.001
              AND is_archived = FALSE
            RETURNING id
            """

            archived = session.execute_query(archive_query, (
                list(temporal_ids),
            ))
            archived_count = len(archived)
            archived_ids = [row['id'] for row in archived]

            if archived_ids:
                # Mirror archive_memory: link_count tracks non-archived links only
                self._recount_entity_link_counts(archived_ids, session)

        # Mirror archive_memory: remove_dead_links outside our transaction (opens its own session)
        if archived_ids:
            self.remove_dead_links(archived_ids, user_id=resolved_user_id)

        logger.info(
            f"Temporal recalculation: updated {updated_count} memories, "
            f"archived {archived_count}"
        )

        return updated_count


    def create_links(
        self,
        links: List[MemoryLink],
        user_id: Optional[str] = None
    ) -> None:
        """
        Create bidirectional links between memories.

        Links are stored in JSONB arrays (inbound_links, outbound_links)
        on each memory for efficient hub score calculation.

        Args:
            links: List of MemoryLink objects
            user_id: User ID (uses ambient context if None)
        """
        if not links:
            return

        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            with session.transaction():
                for link in links:
                    outbound_obj = {
                        'uuid': str(link.target_id),
                        'type': link.link_type,
                        'reasoning': link.reasoning,
                        'created_at': format_utc_iso(link.created_at)
                    }
                    if link.extraction_bond:
                        outbound_obj['extraction_bond'] = link.extraction_bond

                    inbound_obj = {
                        'uuid': str(link.source_id),
                        'type': link.link_type,
                        'reasoning': link.reasoning,
                        'created_at': format_utc_iso(link.created_at)
                    }
                    if link.extraction_bond:
                        inbound_obj['extraction_bond'] = link.extraction_bond

                    # Add or replace outbound link to source (one link per target UUID)
                    session.execute_update("""
                        UPDATE memories
                        SET outbound_links = (
                            SELECT COALESCE(jsonb_agg(elem), '[]'::jsonb)
                            FROM jsonb_array_elements(COALESCE(outbound_links, '[]'::jsonb)) AS elem
                            WHERE elem->>'uuid' != %(target_id)s
                        ) || %(outbound_obj)s::jsonb,
                        updated_at = NOW()
                        WHERE id = %(source_id)s
                          AND is_archived = FALSE
                    """, {
                        'source_id': str(link.source_id),
                        'target_id': str(link.target_id),
                        'outbound_obj': json.dumps(outbound_obj)
                    })

                    # Add or replace inbound link on target (one link per source UUID)
                    session.execute_update("""
                        UPDATE memories
                        SET inbound_links = (
                            SELECT COALESCE(jsonb_agg(elem), '[]'::jsonb)
                            FROM jsonb_array_elements(COALESCE(inbound_links, '[]'::jsonb)) AS elem
                            WHERE elem->>'uuid' != %(source_id)s
                        ) || %(inbound_obj)s::jsonb,
                        updated_at = NOW()
                        WHERE id = %(target_id)s
                          AND is_archived = FALSE
                    """, {
                        'target_id': str(link.target_id),
                        'source_id': str(link.source_id),
                        'inbound_obj': json.dumps(inbound_obj)
                    })

                logger.info(f"Created {len(links)} bidirectional links")

    def get_links_for_memory(
        self,
        memory_id: UUID,
        user_id: Optional[str] = None
    ) -> Dict[str, List[MemoryLinkEntry]]:
        """
        Get all links for a memory.

        Args:
            memory_id: Memory UUID
            user_id: User ID (uses ambient context if None)

        Returns:
            Dictionary with 'inbound' and 'outbound' link lists
        """
        memory = self.get_memory(memory_id, user_id)

        if not memory:
            return {'inbound': [], 'outbound': []}

        return {
            'inbound': memory.inbound_links,
            'outbound': memory.outbound_links
        }

    def remove_dead_links(
        self,
        dead_uuids: List[UUID],
        user_id: Optional[str] = None
    ) -> int:
        """
        Remove dead UUIDs from all memory link arrays.

        LAZY CLEANUP PATTERN: This method should be called opportunistically
        when dead links are detected during traversal, not proactively.

        Example usage:
            # During link traversal, when UUIDs don't return memories:
            dead_links = [uuid for uuid in requested_ids if uuid not in found_ids]
            if dead_links:
                self.remove_dead_links(dead_links)

        This approach is more efficient than proactive database scans,
        as it only fixes problems when encountered during normal operations.

        FUTURE ENHANCEMENT: A weekly scheduled cleanup job scanning for dead links
        would tighten hub score accuracy, but the current lazy approach provides
        acceptable variance (±1-2 phantom links per memory). Weekly cleanup is
        recommended but not critical for system operation.

        Args:
            dead_uuids: List of dead memory UUIDs to remove from link arrays
            user_id: User ID (uses ambient context if None)

        Returns:
            Number of memories updated
        """
        if not dead_uuids:
            return 0

        resolved_user_id = self._resolve_user_id(user_id)
        dead_uuid_strs = [str(uuid) for uuid in dead_uuids]

        with self.session_manager.get_session(resolved_user_id) as session:
            query = """
            UPDATE memories
            SET
                inbound_links = (
                    SELECT COALESCE(jsonb_agg(elem), '[]'::jsonb)
                    FROM jsonb_array_elements(COALESCE(inbound_links, '[]'::jsonb)) AS elem
                    WHERE elem->>'uuid' != ALL(%(dead_uuids)s)
                ),
                outbound_links = (
                    SELECT COALESCE(jsonb_agg(elem), '[]'::jsonb)
                    FROM jsonb_array_elements(COALESCE(outbound_links, '[]'::jsonb)) AS elem
                    WHERE elem->>'uuid' != ALL(%(dead_uuids)s)
                ),
                updated_at = NOW()
            WHERE EXISTS (
                SELECT 1 FROM jsonb_array_elements(COALESCE(inbound_links, '[]'::jsonb)) AS elem
                WHERE elem->>'uuid' = ANY(%(dead_uuids)s)
            ) OR EXISTS (
                SELECT 1 FROM jsonb_array_elements(COALESCE(outbound_links, '[]'::jsonb)) AS elem
                WHERE elem->>'uuid' = ANY(%(dead_uuids)s)
            )
            """

            updated_count = session.execute_update(query, {'dead_uuids': dead_uuid_strs})

            if updated_count > 0:
                logger.info(f"Removed {len(dead_uuids)} dead links from {updated_count} memories")

            return updated_count


    def find_similar_entity_pairs(
        self,
        similarity_threshold: float,
        user_id: Optional[str] = None
    ) -> List[EntityPairRow]:
        """Find pairs of entities with similar names via pg_trgm self-join.

        Returns deduplicated pairs (a.id < b.id) over non-archived entities,
        ordered by trigram similarity. Used by the entity-merge service to
        surface candidate duplicates for LLM review.
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            query = """
            SELECT a.id AS id_a, a.name AS name_a, a.entity_type AS type_a,
                   (SELECT COUNT(*)
                    FROM memory_entities me
                    JOIN memories m ON m.id = me.memory_id
                    WHERE me.entity_id = a.id
                      AND m.is_archived = FALSE) AS links_a,
                   b.id AS id_b, b.name AS name_b, b.entity_type AS type_b,
                   (SELECT COUNT(*)
                    FROM memory_entities me
                    JOIN memories m ON m.id = me.memory_id
                    WHERE me.entity_id = b.id
                      AND m.is_archived = FALSE) AS links_b,
                   similarity(a.name, b.name) AS sim
            FROM entities a
            JOIN entities b ON a.id < b.id
            WHERE a.is_archived = FALSE AND b.is_archived = FALSE
              AND similarity(a.name, b.name) > %(threshold)s
            ORDER BY sim DESC
            LIMIT %(limit)s
            """
            return session.execute_query(query, {'threshold': similarity_threshold, 'limit': config.lt_memory.entity_merge_candidate_limit})

    def get_or_create_entity(
        self,
        name: str,
        entity_type: str,
        user_id: Optional[str] = None,
        similarity_threshold: float = 0.3
    ) -> Entity:
        """
        Get existing entity or create new one using fuzzy name matching.

        Uses PostgreSQL trigram similarity (pg_trgm) for fuzzy matching.
        Tries exact match first (fast), then trigram similarity.

        Entity type is stored as metadata but not used for matching - prevents
        fragmentation where "GPT-4o" extracted as different types creates duplicates.

        Args:
            name: Entity name to find or create
            entity_type: Entity type for new entities (PERSON, ORG, GPE, etc.) - stored as metadata only
            user_id: User ID (uses ambient context if None)
            similarity_threshold: Minimum trigram similarity (0.0-1.0, default 0.3)

        Returns:
            Entity model (existing or newly created)
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            # Archived entities are dead links — a name matching one creates fresh
            exact_query = """
            SELECT * FROM entities
            WHERE user_id = %(user_id)s AND name = %(name)s
              AND is_archived = FALSE
            LIMIT 1
            """
            existing = session.execute_single(exact_query, {
                'user_id': resolved_user_id,
                'name': name
            })

            if existing:
                session.execute_update(
                    "UPDATE entities SET updated_at = NOW() WHERE id = %(id)s",
                    {'id': existing['id']}
                )
                return Entity(**existing)

            fuzzy_query = """
            SELECT *, similarity(name, %(name)s) AS sim_score
            FROM entities
            WHERE user_id = %(user_id)s
              AND is_archived = FALSE
              AND similarity(name, %(name)s) > %(threshold)s
            ORDER BY sim_score DESC
            LIMIT 1
            """
            fuzzy_match = session.execute_single(fuzzy_query, {
                'user_id': resolved_user_id,
                'name': name,
                'threshold': similarity_threshold
            })

            if fuzzy_match:
                logger.debug(
                    f"Fuzzy matched '{name}' to existing entity '{fuzzy_match['name']}' "
                    f"(similarity: {fuzzy_match.get('sim_score', 'N/A'):.3f})"
                )
                session.execute_update(
                    "UPDATE entities SET updated_at = NOW() WHERE id = %(id)s",
                    {'id': fuzzy_match['id']}
                )
                fuzzy_match.pop('sim_score', None)
                return Entity(**fuzzy_match)

            # The unique constraint includes archived rows — resurrect the slot's
            # archived row instead of violating
            insert_query = """
            INSERT INTO entities (
                user_id, name, entity_type, created_at
            ) VALUES (
                %(user_id)s, %(name)s, %(entity_type)s, NOW()
            )
            ON CONFLICT (user_id, name, entity_type)
            DO UPDATE SET is_archived = FALSE,
                          archived_at = NULL,
                          updated_at = NOW()
            RETURNING *
            """

            result = session.execute_single(insert_query, {
                'user_id': resolved_user_id,
                'name': name,
                'entity_type': entity_type
            })

            if not result:
                raise RuntimeError(
                    f"INSERT...RETURNING failed for entity {name} ({entity_type})"
                )

            return Entity(**result)

    def link_memory_to_entity(
        self,
        memory_id: UUID,
        entity_id: UUID,
        user_id: Optional[str] = None
    ) -> None:
        """
        Link memory to entity.

        Inserts one junction row; a repeat call is a no-op. The insert
        re-reads the memory row, so a memory_id outside the caller's RLS
        visibility inserts nothing — the foreign key's RI check bypasses
        RLS, and without the re-read a foreign memory would link. The
        entity's link_count and last_linked_at move only on a real insert,
        so re-linking the same memory cannot inflate the tally.

        Args:
            memory_id: Memory UUID
            entity_id: Entity UUID
            user_id: User ID (uses ambient context if None)
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            with session.transaction():
                inserted = session.execute_update("""
                    INSERT INTO memory_entities (memory_id, entity_id, user_id)
                    SELECT %(memory_id)s, %(entity_id)s, %(user_id)s::uuid
                    FROM memories
                    WHERE id = %(memory_id)s
                    ON CONFLICT (memory_id, entity_id) DO NOTHING
                """, {
                    'memory_id': memory_id,
                    'entity_id': entity_id,
                    'user_id': resolved_user_id
                })

                if inserted:
                    session.execute_update("""
                        UPDATE entities
                        SET link_count = link_count + 1,
                            last_linked_at = NOW(),
                            updated_at = NOW()
                        WHERE id = %(entity_id)s
                    """, {
                        'entity_id': entity_id
                    })

    def get_memories_for_entity(
        self,
        entity_id: UUID,
        user_id: Optional[str] = None,
        limit: Optional[int] = None
    ) -> List[Memory]:
        """
        Get memories linking to an entity.

        Joins through the junction table. When limit is given, the cap is
        applied in SQL (ORDER BY created_at DESC LIMIT N) so unbounded rows
        are never fetched then discarded.

        Args:
            entity_id: Entity UUID
            user_id: User ID (uses ambient context if None)
            limit: Optional cap on rows returned (most recent first)

        Returns:
            List of Memory models
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            query = """
            SELECT m.* FROM memories m
            JOIN memory_entities me ON me.memory_id = m.id
            WHERE me.entity_id = %(entity_id)s
              AND m.is_archived = FALSE
            ORDER BY m.created_at DESC
            """

            params: dict = {'entity_id': entity_id}
            if limit is not None:
                query += " LIMIT %(limit)s"
                params['limit'] = int(limit)

            results = session.execute_query(query, params)
            return [Memory(**row) for row in results]

    def get_entity_links(
        self,
        memory_ids: List[UUID],
        user_id: Optional[str] = None
    ) -> Dict[UUID, List[EntityLink]]:
        """Bulk-fetch the entity links of many memories in one statement.

        Returns a dict keyed by memory_id; memories with no links are absent.
        Each entry carries the entity's current uuid/name/type — the junction
        stores only the pair, so a renamed entity reads fresh.
        """
        if not memory_ids:
            return {}

        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            rows = session.execute_query("""
                SELECT me.memory_id, e.id AS entity_id, e.name, e.entity_type
                FROM memory_entities me
                JOIN entities e ON e.id = me.entity_id
                WHERE me.memory_id = ANY(%(memory_ids)s::uuid[])
            """, {'memory_ids': list(memory_ids)})

        links: Dict[UUID, List[EntityLink]] = {}
        for row in rows:
            links.setdefault(row['memory_id'], []).append(
                EntityLink(uuid=str(row['entity_id']), name=row['name'], type=row['entity_type'])
            )
        return links

    def get_entity_link_counts(
        self,
        memory_ids: List[UUID],
        user_id: Optional[str] = None
    ) -> Dict[UUID, int]:
        """Bulk-fetch the entity-link count per memory in one statement."""
        if not memory_ids:
            return {}

        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            rows = session.execute_query("""
                SELECT memory_id, COUNT(*) AS link_count
                FROM memory_entities
                WHERE memory_id = ANY(%(memory_ids)s::uuid[])
                GROUP BY memory_id
            """, {'memory_ids': list(memory_ids)})

        return {row['memory_id']: row['link_count'] for row in rows}

    def copy_entity_links(
        self,
        target_id: UUID,
        source_ids: List[UUID],
        user_id: Optional[str] = None,
        session: Optional['LTMemorySession'] = None,
    ) -> int:
        """Carry every entity link of the source memories onto a target memory.

        Used by consolidation to give the merged rollup the union of its
        sources' links. Returns the number of junction rows inserted; the
        archived sources' recount settles entity link_count afterwards.
        """
        if not source_ids:
            return 0

        resolved_user_id = self._resolve_user_id(user_id)

        with self._session_scope(resolved_user_id, session) as using_session:
            return using_session.execute_update("""
                INSERT INTO memory_entities (memory_id, entity_id, user_id, created_at)
                SELECT DISTINCT %(target_id)s, entity_id, %(user_id)s::uuid, NOW()
                FROM memory_entities
                WHERE memory_id = ANY(%(source_ids)s::uuid[])
                ON CONFLICT (memory_id, entity_id) DO NOTHING
            """, {
                'target_id': target_id,
                'user_id': resolved_user_id,
                'source_ids': [str(source_id) for source_id in source_ids],
            })

    def get_entity(
        self,
        entity_id: UUID,
        user_id: Optional[str] = None
    ) -> Optional[Entity]:
        """Fetch an entity by ID (None if not found)."""

        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            result = session.execute_single(
                "SELECT * FROM entities WHERE id = %(entity_id)s LIMIT 1",
                {'entity_id': entity_id}
            )
            return Entity(**result) if result else None

    def merge_entities(
        self,
        source_id: UUID,
        target_id: UUID,
        user_id: Optional[str] = None
    ) -> None:
        """Merge the source entity into the target entity.

        Re-points every junction row from source to target. Rows whose
        memory was already linked to target are deleted first, then the
        rest re-point, so no (memory, entity) pair ever lands twice. Then
        recounts target's link_count from non-archived linked memories,
        zeroes the source's count, and archives the source entity. The
        target keeps its name/type; the source is soft-deleted.
        """
        resolved_user_id = self._resolve_user_id(user_id)

        with self.session_manager.get_session(resolved_user_id) as session:
            with session.transaction():
                target = self.get_entity(target_id, user_id=resolved_user_id)
                if not target:
                    raise ValueError(f"Target entity {target_id} not found")

                session.execute_update("""
                    DELETE FROM memory_entities src
                    WHERE src.entity_id = %(source_id)s
                      AND EXISTS (
                          SELECT 1 FROM memory_entities tgt
                          WHERE tgt.memory_id = src.memory_id
                            AND tgt.entity_id = %(target_id)s
                      )
                """, {'source_id': source_id, 'target_id': target_id})

                affected_count = session.execute_update("""
                    UPDATE memory_entities
                    SET entity_id = %(target_id)s
                    WHERE entity_id = %(source_id)s
                """, {'source_id': source_id, 'target_id': target_id})

                # Recount, not increment: a memory linked to both entities would double-count
                session.execute_update("""
                    UPDATE entities
                    SET link_count = (
                        SELECT COUNT(*)
                        FROM memory_entities me
                        JOIN memories m ON m.id = me.memory_id
                        WHERE me.entity_id = %(target_id)s
                          AND m.is_archived = FALSE
                    ),
                        last_linked_at = NOW(),
                        updated_at = NOW()
                    WHERE id = %(target_id)s
                """, {'target_id': target_id})

                session.execute_update("""
                    UPDATE entities
                    SET link_count = 0,
                        is_archived = TRUE,
                        archived_at = NOW(),
                        updated_at = NOW()
                    WHERE id = %(source_id)s
                """, {'source_id': source_id})

                logger.info(
                    f"Merged entity {source_id} into {target_id}: "
                    f"re-pointed {affected_count} links"
                )

    def replace_global_memories(self, rows: List[GlobalMemoryRow]) -> int:
        """
        Replace the local copy of the shared store's memories.

        One transaction: delete every row, then insert the given rows. Used by
        the boot pull; the local copy is a mirror of the store, never a union.
        Ids present locally but absent from the store are logged after the
        commit — those, and only those, may have been curated locally.
        Returns the number of rows inserted.
        """
        with self.session_manager.get_admin_session() as session:
            local_ids = {
                str(row["id"])
                for row in session.execute_query("SELECT id FROM global_memories")
            }
            removed = session.execute_update("DELETE FROM global_memories")
            rows = list(rows)
            for start in range(0, len(rows), 200):
                chunk = rows[start:start + 200]
                values, params = [], {}
                for i, row in enumerate(chunk):
                    values.append(
                        f"(%(id_{i})s, %(text_{i})s, %(embedding_{i})s, "
                        f"%(importance_score_{i})s, %(created_at_{i})s, %(happens_at_{i})s)"
                    )
                    params.update({
                        f"id_{i}": str(row["id"]),
                        f"text_{i}": row["text"],
                        f"embedding_{i}": np.asarray(row["embedding"], dtype=np.float32),
                        f"importance_score_{i}": DEFAULT_IMPORTANCE_SCORE,
                        f"created_at_{i}": row["created_at"],
                        f"happens_at_{i}": row["happens_at"],
                    })
                if values:
                    session.execute_update(
                        f"""
                        INSERT INTO global_memories (id, text, embedding, importance_score, created_at, happens_at)
                        VALUES {", ".join(values)}
                        """,
                        params,
                    )
            inserted = len(rows)

        logger.info(
            "Global memory copy replaced: %d local rows removed, %d inserted from the store",
            removed, inserted,
        )
        lost = local_ids - {str(row["id"]) for row in rows}
        if lost:
            logger.warning(
                "%d locally stored global memories are absent from the store and were "
                "deleted; a locally curated row is now gone", len(lost),
            )
        return inserted

    def insert_global_memory(self, row: GlobalMemoryRow) -> None:
        """Insert one row into the local copy; a repeated id is a no-op."""
        with self.session_manager.get_admin_session() as session:
            session.execute_update(
                """
                INSERT INTO global_memories (id, text, embedding, importance_score, created_at, happens_at)
                VALUES (%(id)s, %(text)s, %(embedding)s, %(importance_score)s, %(created_at)s, %(happens_at)s)
                ON CONFLICT (id) DO NOTHING
                """,
                {
                    "id": str(row["id"]),
                    "text": row["text"],
                    "embedding": np.asarray(row["embedding"], dtype=np.float32),
                    "importance_score": DEFAULT_IMPORTANCE_SCORE,
                    "created_at": row["created_at"],
                    "happens_at": row["happens_at"],
                },
            )

    def get_users_with_memory_enabled(self) -> List[UserMemorySettings]:
        """
        Get all users with memory extraction enabled.

        Returns:
            List of user dictionaries with id, email, and memory settings
        """
        with self.session_manager.get_admin_session() as session:
            return session.execute_query("""
                SELECT id, email, memory_manipulation_enabled, daily_manipulation_last_run, timezone
                FROM users
                WHERE memory_manipulation_enabled = TRUE
                AND is_active = TRUE
            """)

    def cleanup(self) -> None:
        """
        Clean up database resources.

        No-op: Session manager is shared singleton, managed separately.
        Nulling reference breaks in-flight scheduler jobs.
        """
        logger.debug("LTMemoryDB cleanup completed (no-op)")
