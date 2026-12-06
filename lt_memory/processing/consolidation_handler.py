"""
Consolidation: fold several memories into one without losing their links.

``execute_consolidation`` loads every source first and raises if any is missing,
before a single write, so a partial merge never persists. The new memory carries
the median importance of its sources, keeps the earliest source segment for the
provenance column, and sums exposure and uptake while taking one uptake of its
own — the fold is the curator using the knowledge, and the survivor is alive at
that moment. The full source-id and source-segment sets are recorded in the
consolidation annotation only when ``merge_note`` is supplied; without it,
provenance is the single earliest ``source_segment_id``.

The mechanism that makes the merge lossless is link transfer in two directions:
link bundles pointing at the sources are rewritten onto the new id, and every
memory that linked to a source — inbound or outbound — is re-read and rewritten
on its own side. When several sources collapse onto the one new target, a side
keeps the most recent entry (compared by ``created_at``), the same dedupe rule
the bundle collection uses. Sources are archived last, so a failure before that
point leaves both the new memory and the old ones readable.
"""
import logging
import statistics
from typing import List, Dict, Any
from uuid import UUID

from lt_memory.models import ExtractedMemory, extract_link_bond
from lt_memory.vector_ops import VectorOps
from lt_memory.db_access import LTMemoryDB
from utils.timezone_utils import utc_now

logger = logging.getLogger(__name__)


class ConsolidationHandler:
    """
    Handle memory consolidation with link bundle transfer.

    Single Responsibility: Consolidate multiple memories into one,
    preserving all relationship information.

    Writes directly: link arrays on both sides, counter sums, the annotation,
    and the source archives all go through ``db.update_memory`` /
    ``db.archive_memory``. Callers own the precondition and the post-merge
    tending stamp.
    """

    def __init__(self, vector_ops: VectorOps, db: LTMemoryDB):
        """
        Initialize consolidation handler.

        Args:
            vector_ops: Vector operations for memory storage
            db: Database access for memory queries and updates
        """
        self.vector_ops = vector_ops
        self.db = db

    def execute_consolidation(
        self,
        old_memory_ids: List[UUID],
        consolidated_text: str,
        user_id: str,
        merge_note: str | None = None,
    ) -> UUID:
        """
        Consolidate multiple memories into one with link preservation.

        Creates new consolidated memory with median importance from source
        memories, transfers all link bundles (inbound, outbound, entity),
        rewrites source memory references to point to new memory, and
        archives old memories.

        Args:
            old_memory_ids: Memory UUIDs to consolidate
            consolidated_text: Text of consolidated memory
            user_id: User ID
            merge_note: LLM's note on what was preserved/elided (stored as annotation)

        Returns:
            UUID of newly created consolidated memory

        Raises:
            ValueError: If old memories cannot be loaded
            RuntimeError: If consolidated memory storage fails
        """
        old_memories = self.db.get_memories_by_ids(old_memory_ids, user_id=user_id)

        if len(old_memories) != len(old_memory_ids):
            found_ids = {m.id for m in old_memories}
            missing_ids = set(old_memory_ids) - found_ids
            raise ValueError(
                f"Failed to load {len(missing_ids)} of {len(old_memory_ids)} memories for consolidation. "
                f"Missing IDs: {missing_ids}. Cannot consolidate with incomplete memory set."
            )

        importance_scores = [m.importance_score for m in old_memories if m.importance_score]
        median_importance = statistics.median(importance_scores) if importance_scores else 0.5

        logger.debug(
            f"Consolidating {len(old_memories)} memories with median importance {median_importance:.3f}"
        )

        all_inbound_links = []
        all_outbound_links = []

        for memory in old_memories:
            all_inbound_links.extend(memory.inbound_links)
            all_outbound_links.extend(memory.outbound_links)

        old_memory_id_strs = {str(mid) for mid in old_memory_ids}

        # ACCEPTED-RESIDUAL (2026-12-06): consolidation copies bond strings
        # verbatim onto the merged memory id, recency-dedupes colliding external
        # edges, and drops internal edges between merged sources without
        # re-evaluating each bond against consolidated_text. FALSIFICATION-HOOK:
        # revisit once routine floor-mode folding produces stale or false bonds
        # on rollups; the curator may re-author any changed edge via
        # link_memories immediately after merge_memories.
        unique_inbound = {}
        for link in all_inbound_links:
            uuid = link['uuid']
            if uuid in old_memory_id_strs:
                continue
            if uuid not in unique_inbound:
                unique_inbound[uuid] = link
            else:
                if link.get('created_at', '') > unique_inbound[uuid].get('created_at', ''):
                    unique_inbound[uuid] = link

        unique_outbound = {}
        for link in all_outbound_links:
            uuid = link['uuid']
            if uuid in old_memory_id_strs:
                continue
            if uuid not in unique_outbound:
                unique_outbound[uuid] = link
            else:
                if link.get('created_at', '') > unique_outbound[uuid].get('created_at', ''):
                    unique_outbound[uuid] = link

        logger.debug(
            f"Collected link bundles: {len(unique_inbound)} inbound, "
            f"{len(unique_outbound)} outbound"
        )

        # A pre-v2 entry carries its bond under `extraction_bond` or `type`;
        # stamp the canonical key so the survivor's edges read the same way as
        # ones the curator authors.
        for entry in (*unique_inbound.values(), *unique_outbound.values()):
            entry['bond'] = extract_link_bond(entry)

        # Pick earliest source segment for primary tracing column;
        # full set is recorded in the consolidation annotation.
        source_segment_ids = [
            m.source_segment_id for m in old_memories
            if m.source_segment_id is not None
        ]
        # Earliest by creation time — old_memories are sorted by importance_score DESC
        # from get_memories_by_ids, so find the earliest created_at explicitly
        earliest_segment_id = None
        if source_segment_ids:
            segment_by_created = sorted(
                [(m.created_at, m.source_segment_id) for m in old_memories if m.source_segment_id],
                key=lambda x: x[0]
            )
            earliest_segment_id = segment_by_created[0][1]

        consolidated_memory = ExtractedMemory(
            text=consolidated_text,
            importance_score=median_importance,
            source_segment_id=earliest_segment_id,
        )

        new_ids = self.vector_ops.store_memories_with_embeddings(
            [consolidated_memory]
        )

        if not new_ids:
            raise RuntimeError("Failed to store consolidated memory")

        new_memory_id = new_ids[0]
        new_memory_id_str = str(new_memory_id)

        copied_entity_links = self.db.copy_entity_links(
            new_memory_id, list(old_memory_ids), user_id=user_id
        )

        if unique_inbound or unique_outbound:
            self.db.update_memory(new_memory_id, {
                'inbound_links': list(unique_inbound.values()),
                'outbound_links': list(unique_outbound.values())
            }, user_id=user_id)

        logger.info(
            f"Transferred links to consolidated memory {new_memory_id}: "
            f"{len(unique_inbound)} inbound, {len(unique_outbound)} outbound, "
            f"{copied_entity_links} entities"
        )

        # The survivor inherits every source's exposure and use, plus one
        # uptake of its own: folding several memories into one is the curator
        # using the knowledge, and the survivor is alive right now by
        # definition. record_uptake then stamps the current activity day and
        # recalculates the score from the merged counters.
        self.db.update_memory(new_memory_id, {
            'access_count': sum(m.access_count for m in old_memories),
            'uptake_count': sum(m.uptake_count for m in old_memories),
            'last_accessed': utc_now(),
        }, user_id=user_id)
        self.db.record_uptake([new_memory_id], user_id=user_id)

        if merge_note:
            source_uuids = [str(mid) for mid in old_memory_ids]
            annotation: Dict[str, Any] = {
                'text': merge_note,
                'created_at': utc_now().isoformat(),
                'source': 'consolidation',
                'archived_source_ids': source_uuids,
            }
            # Preserve all source segment IDs for full lineage tracing
            if source_segment_ids:
                annotation['source_segment_ids'] = list({str(sid) for sid in source_segment_ids})
            self.db.update_memory(new_memory_id, {
                'annotations': [annotation]
            }, user_id=user_id)

        # Outbound side: memories that linked TO old memories.
        # Inbound side: targets of the old memories' outbound links still
        # record the old (soon-archived) ids in their inbound_links.
        affected_ids = {
            UUID(link['uuid']) for link in all_inbound_links
            if link['uuid'] not in old_memory_id_strs
        }
        affected_ids.update(
            UUID(link['uuid']) for link in unique_outbound.values()
        )

        for affected_id in affected_ids:
            affected = self.db.get_memory(affected_id, user_id=user_id)
            if not affected:
                continue

            updates = {}

            rewritten_outbound = []
            for link in affected.outbound_links:
                if link['uuid'] in old_memory_id_strs:
                    updated_link = link.copy()
                    updated_link['uuid'] = new_memory_id_str
                    rewritten_outbound.append(updated_link)
                else:
                    rewritten_outbound.append(link)
            if rewritten_outbound != affected.outbound_links:
                # Links to multiple consolidated sources collapse onto the single
                # new target; keep the most recent link (mirrors the Step 4 dedupe).
                deduped_outbound = []
                for link in rewritten_outbound:
                    if link['uuid'] == new_memory_id_str:
                        existing = next(
                            (l for l in deduped_outbound if l['uuid'] == new_memory_id_str),
                            None
                        )
                        if existing is None:
                            deduped_outbound.append(link)
                        elif link.get('created_at', '') > existing.get('created_at', ''):
                            deduped_outbound[deduped_outbound.index(existing)] = link
                    else:
                        deduped_outbound.append(link)
                updates['outbound_links'] = deduped_outbound

            rewritten_inbound = []
            for link in affected.inbound_links:
                if link['uuid'] in old_memory_id_strs:
                    updated_link = link.copy()
                    updated_link['uuid'] = new_memory_id_str
                    rewritten_inbound.append(updated_link)
                else:
                    rewritten_inbound.append(link)
            if rewritten_inbound != affected.inbound_links:
                # Same dedupe as the outbound side: two old memories both
                # linking here collapse to one inbound entry for the target.
                deduped_inbound = []
                for link in rewritten_inbound:
                    if link['uuid'] == new_memory_id_str:
                        existing = next(
                            (l for l in deduped_inbound if l['uuid'] == new_memory_id_str),
                            None
                        )
                        if existing is None:
                            deduped_inbound.append(link)
                        elif link.get('created_at', '') > existing.get('created_at', ''):
                            deduped_inbound[deduped_inbound.index(existing)] = link
                    else:
                        deduped_inbound.append(link)
                updates['inbound_links'] = deduped_inbound

            if updates:
                self.db.update_memory(affected_id, updates, user_id=user_id)

        if affected_ids:
            logger.debug(f"Rewrote links for {len(affected_ids)} affected memories")

        for old_id in old_memory_ids:
            self.db.archive_memory(old_id, user_id=user_id)

        logger.info(
            f"Consolidated {len(old_memory_ids)} memories into {new_memory_id} "
            f"(median importance: {median_importance:.3f}): {consolidated_text[:80]}..."
        )

        return new_memory_id
