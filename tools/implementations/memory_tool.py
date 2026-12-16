"""
Long-term memory management: graph-aware search, queued creation, typed links,
annotations, use-touch, archive, and merge.

A search runs two pools concurrently — hybrid vector+BM25 similarity, and
entity hub discovery, which only runs when the caller names entities — merges
them without duplicates, and applies the supersedes penalty (a memory another
one supersedes scores at 30% of its importance) before paginating. Link
traversal then attaches each top result's related memories with their link
type, bond, and reasoning.

`create_memory` deliberately writes nothing: it pushes a PendingManualMemory
onto the Valkey queue keyed by user and segment, and the collapse-time
extraction pipeline does the embedding and entity work later. The queue key
therefore has to outlive a Valkey flush, which the root map's preserve
whitelist covers.

A memory reference resolves by either identity form — a full UUID is an exact
match, a short id is a UUID-prefix match under a LIMIT 2 collision check that
raises on ambiguity rather than guessing. `_OPERATION_REQUIRED_FIELDS` gates
each operation's required parameters before dispatch, so a missing argument
raises this tool's recoverable ValueError instead of a raw TypeError from
argument binding.

`CURATOR_MEMORY_SCHEMA` is this tool's schema with `create_memory` removed: the
MemoryCuratorAgent works on existing memories only and must never manufacture
new ones.
"""

import copy
import logging
import re
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import copy_context
from typing import Dict, Any, Optional, List
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from tools.repo import Tool
from tools.registry import registry
from clients.embeddings_provider import get_embeddings_provider
from clients.valkey_client import get_valkey_client
from lt_memory.db_access import LTMemoryDB
from lt_memory.hybrid_search import HybridSearcher
from lt_memory.models import Memory, MemoryLink, TraversalResult, VALID_RELATIONSHIP_TYPES, PendingManualMemory
from utils.database_session_manager import get_shared_session_manager
from utils.timezone_utils import utc_now, format_utc_iso
from utils.tag_parser import format_memory_id, parse_memory_id
from utils.untrusted_content import wrap_untrusted
from utils.user_context import get_current_segment_id


logger = logging.getLogger(__name__)

PENDING_MEMORIES_KEY_PREFIX = "pending_memories"
PENDING_MEMORIES_TTL = 86400

# Ceiling on one memory search's two concurrent halves (lt_memory/hybrid_search.py
# carries the same bound for the searcher's own pair).
MEMORY_SEARCH_CEILING_SECONDS = 120


class MemoryToolConfig(BaseModel):
    """Configuration for the memory_tool."""

    min_text_length: int = Field(
        default=10,
        description="Minimum characters for memory text"
    )
    default_importance_user_requested: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Default importance for user-requested memories"
    )
    default_importance_self_directed: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Default importance for MIRA-initiated memories"
    )
    max_search_results: int = Field(
        default=20,
        ge=1,
        le=50,
        description="Maximum results to return from search"
    )


registry.register("memory_tool", MemoryToolConfig)


# Hex only: a short ID becomes a SQL LIKE prefix, where `_` and `%` are wildcards.
_SHORT_ID_PATTERN = re.compile(r"[0-9a-fA-F]{8,32}")


def _memory_id_form(memory_id: str) -> str:
    """Classify a memory reference for identity resolution.

    Returns "full" when the reference parses as a complete UUID (with or
    without dashes, optionally mem_-prefixed) — the exact, unambiguous
    identity. Returns "short" for an 8+ character hex prefix (the reversible
    lookup form). Returns "invalid" for anything else (too short, non-hex,
    empty). Short IDs are an irreversible prefix of the full UUID, so "full"
    is the actionable identity: callers holding it must pass it through
    (extract-by-identity rule), and a "short" reference resolves by prefix
    only when unambiguous.
    """
    clean = parse_memory_id(memory_id) if memory_id else ""
    if not clean:
        return "invalid"
    try:
        UUID(clean)
        return "full"
    except ValueError:
        return "short" if _SHORT_ID_PATTERN.fullmatch(clean) else "invalid"


class MemoryTool(Tool):
    """
    Memory management tool for search, creation, linking, and annotation.

    Provides manual control over long-term memories with graph-aware search
    and relationship management capabilities.

    Architecture note: Memory creation is queued (not immediate). The tool
    stores pending memories in Valkey, which are processed at segment collapse
    by the existing LT_Memory pipeline.
    """

    name = "memory_tool"

    # Operations without ordering dependencies — safe for concurrent execution.
    # create_memory only queues to Valkey, touch applies an independent boost.
    _parallel_safe_operations = frozenset({"search", "touch", "create_memory"})

    # Per-operation mandatory parameters, validated in run() BEFORE dispatch.
    # The JSON schema requires only 'operation' (conditional per-operation
    # requirements are not portable across providers), so without this gate a
    # missing operation-specific argument surfaces as a raw TypeError from
    # Python argument binding — before this tool's ValueError-with-recovery-
    # guidance channel can run. The gate owns PRESENCE (missing or explicit
    # null); each _op method keeps owning well-formedness (emptiness, min
    # length, allowed values).
    _OPERATION_REQUIRED_FIELDS: Dict[str, tuple] = {
        "search": ("query",),
        "create_memory": ("content",),
        "link_memories": ("source_memory_id", "target_memory_id", "link_type", "reasoning"),
        "annotate_memory": ("memory_id", "annotation"),
        "touch": ("memory_ids",),
        "archive": ("memory_id",),
        "merge_memories": ("memory_ids", "consolidated_text"),
    }

    @classmethod
    def is_call_parallel_safe(cls, tool_input: Dict[str, Any]) -> bool:
        return tool_input.get("operation") in cls._parallel_safe_operations

    simple_description = (
        "Manage long-term memories: search with graph traversal, create memories, "
        "link related memories, add annotations, touch referenced memories."
    )

    tool_schema = {
        "name": "memory_tool",
        "description": (
            "Search and manage long-term memories. Required arguments by operation: "
            "search needs query; create_memory needs content; link_memories needs "
            "source_memory_id, target_memory_id, link_type, and reasoning; "
            "annotate_memory needs memory_id and annotation; touch needs memory_ids; "
            "archive needs memory_id; merge_memories needs memory_ids and "
            "consolidated_text. A call missing its operation's required arguments "
            "is rejected and must be retried with every field present."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["search", "create_memory", "link_memories", "annotate_memory", "touch", "archive", "merge_memories"],
                    "description": "Operation to perform: search (find memories), create_memory (queue a new memory), link_memories (write a typed relationship), annotate_memory (add a note), touch (record memories used in your response), archive (soft-delete a memory), merge_memories (consolidate 2+ memories into one)"
                },
                "query": {
                    "type": "string",
                    "description": "Natural language search query (required for 'search')"
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum primary results per page, 1-20, default 10"
                },
                "page": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Page number for pagination, default 1"
                },
                "entities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Names of specific people, places, organizations, or products the search is about, "
                        "spelled and capitalized as they would appear in the memory (e.g. ['Nana Ruth', 'Honda Civic']). "
                        "Each name is fuzzy-matched against the entity names stored with memories, and memories linked "
                        "to a matched entity join the results. Omit when the query names none. Used by 'search' only"
                    )
                },
                "content": {
                    "type": "string",
                    "description": "The memory content to store. Minimum 10 characters after whitespace trimming. Required for 'create_memory'"
                },
                "user_requested": {
                    "type": "boolean",
                    "description": "True if user explicitly asked to remember this. Sets importance to 0.7 if true, 0.5 if false. Default false"
                },
                "happens_at": {
                    "type": "string",
                    "description": "ISO 8601 datetime or past-relative phrase (e.g. '6 months ago', 'last Tuesday') for when the remembered event occurred"
                },
                "expires_at": {
                    "type": "string",
                    "description": "ISO 8601 datetime or future-relative phrase (e.g. 'in 3 months') after which this memory should be considered expired"
                },
                "supersedes_memory_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "mem_XXXXXXXX IDs of existing memories this new memory replaces. Superseded memories receive a 70% score penalty in search results"
                },
                "source_memory_id": {
                    "type": "string",
                    "description": "Identity of the source memory in the link: full UUID or mem_XXXXXXXX short ID (a short ID works only when unambiguous). The link reads as: source [link_type] target. Required for 'link_memories'"
                },
                "target_memory_id": {
                    "type": "string",
                    "description": "Identity of the memory the relationship points to: full UUID or mem_XXXXXXXX short ID (short works only when unambiguous). Required for 'link_memories'"
                },
                "link_type": {
                    "type": "string",
                    "enum": ["corroborates", "conflicts", "supersedes", "refines", "precedes", "contextualizes", "exemplifies"],
                    "description": "Directional relationship from source to target. The link reads: source [link_type] target. Required for 'link_memories'"
                },
                "reasoning": {
                    "type": "string",
                    "description": "Explanation for why this link exists. Min 5 chars. Stored with the link for future reference. Required for 'link_memories'"
                },
                "bond": {
                    "type": "string",
                    "description": "Optional 3-word relationship descriptor carried from extraction (e.g. 'annoyance became comfort'). Preserved on the link and surfaced when the memory is referenced elsewhere. Omit or empty when no extraction bond exists."
                },
                "memory_id": {
                    "type": "string",
                    "description": "Identity of the memory to act on: full UUID or mem_XXXXXXXX short ID (short works only when unambiguous). Required for 'annotate_memory' and 'archive'"
                },
                "annotation": {
                    "type": "string",
                    "description": "Annotation content appended to the memory's annotation list. Min 3 chars. Required for 'annotate_memory'"
                },
                "memory_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of memory identities: full UUIDs or mem_XXXXXXXX short IDs (short works only when unambiguous). Required for 'touch' (memories referenced in your response) and 'merge_memories' (memories to consolidate into one)"
                },
                "consolidated_text": {
                    "type": "string",
                    "description": "The unified memory text that replaces the merged memories. Captures what was preserved across the sources. Required for 'merge_memories'"
                },
                "merge_note": {
                    "type": "string",
                    "description": "Optional note on what the merge preserved or elided. Stored as a provenance annotation on the new memory. For 'merge_memories'"
                }
            },
            "required": ["operation"]
        }
    }

    def __init__(self):
        """Initialize the memory tool with lightweight services only."""
        super().__init__()
        self.logger = logging.getLogger(__name__)

        from config import config

        self._config = config.get_tool_config("memory_tool")

        self._embeddings_provider = get_embeddings_provider()
        session_manager = get_shared_session_manager()
        self._memory_db = LTMemoryDB(session_manager)
        self._hybrid_searcher = HybridSearcher(self._memory_db)
        self._valkey = get_valkey_client()

        # HubDiscoveryService is lazy-loaded only when a search supplies entities
        self._hub_discovery = None

    def _get_hub_discovery(self):
        """Lazy-load HubDiscoveryService for search operations."""
        if self._hub_discovery is None:
            from lt_memory.hub_discovery import HubDiscoveryService

            self._hub_discovery = HubDiscoveryService(
                db=self._memory_db,
            )
        return self._hub_discovery

    def run(self, operation: str, **kwargs) -> Dict[str, Any]:
        """
        Execute a memory operation.

        Args:
            operation: Operation to perform (search, create_memory, link_memories, annotate_memory)
            **kwargs: Parameters for the specific operation

        Returns:
            Response data for the operation

        Raises:
            ValueError: If operation fails or parameters are invalid
        """
        # Presence gate BEFORE dispatch: a missing operation-specific field
        # must raise this tool's ValueError (recovery guidance channel), never
        # a raw TypeError from the _op method's argument binding.
        required = self._OPERATION_REQUIRED_FIELDS.get(operation)
        if required:
            missing = [field for field in required if kwargs.get(field) is None]
            if missing:
                raise ValueError(
                    f"memory_tool operation '{operation}' is missing required "
                    f"parameter(s): {', '.join(missing)}. Provide all of: "
                    f"{', '.join(required)}, then retry the operation."
                )
        try:
            if operation == "search":
                return self._search(**kwargs)
            elif operation == "create_memory":
                return self._create_memory(**kwargs)
            elif operation == "link_memories":
                return self._link_memories(**kwargs)
            elif operation == "annotate_memory":
                return self._annotate_memory(**kwargs)
            elif operation == "touch":
                return self._touch(**kwargs)
            elif operation == "archive":
                return self._archive(**kwargs)
            elif operation == "merge_memories":
                return self._merge_memories(**kwargs)
            else:
                raise ValueError(
                    f"Unknown operation: {operation}. "
                    f"Valid operations are: search, create_memory, link_memories, annotate_memory, touch, archive, merge_memories"
                )
        except Exception as e:
            self.logger.error(f"Error executing {operation} in memory_tool: {e}")
            raise

    def _search(
        self,
        query: str,
        max_results: int = 10,
        page: int = 1,
        entities: Optional[List[str]] = None,
        include_link_traversal: bool = True,
        traversal_depth: int = 1,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Comprehensive graph-aware memory search.

        Combines hybrid search, entity hub discovery, and link traversal
        to find the most relevant memories.

        Args:
            query: Natural language search query
            max_results: Number of primary results (default 10)
            page: Page number for pagination (default 1)
            entities: Entity names supplied by the calling model; hub discovery
                runs only when at least one is given
            include_link_traversal: Traverse links on top results (default true)
            traversal_depth: How many link hops to follow (default 1)

        Returns:
            Search results with primary and related memories
        """
        if not query or not query.strip():
            raise ValueError("Query is required for search operation")

        query = query.strip()
        # Coerce numeric parameters (tool inputs may come as strings/lists from JSON)
        max_results = max_results or 10
        page = page or 1
        traversal_depth = traversal_depth or 1
        limit = min(max_results, self._config.max_search_results)
        offset = (page - 1) * limit

        query_embedding = self._embeddings_provider.encode_realtime(query)

        extracted_entities = [name.strip() for name in entities or [] if name and name.strip()]

        def _fetch_similarity_pool():
            """Fetch similarity-based memories via hybrid search."""
            return self._hybrid_searcher.hybrid_search(
                query_text=query,
                query_embedding=query_embedding.tolist(),
                search_intent="general",
                limit=limit * 2,  # Oversample for filtering
                similarity_threshold=0.5,
                min_importance=0.1
            )

        def _fetch_hub_pool():
            """Fetch hub-derived memories via entity navigation."""
            if not extracted_entities:
                return []
            hub_discovery = self._get_hub_discovery()
            return hub_discovery.discover_hub_memories(
                extracted_entities=extracted_entities,
                expansion_embedding=query_embedding,
                top_n=limit * 2
            )

        # Constructed, not used as a context manager: __exit__ shuts down with
        # wait=True, which would block on the very thread the ceiling stops
        # waiting for. Both pools are required, so a stall is an error, never an
        # empty half-result — "no memories" and "the store never answered" are
        # different answers and only one of them is true.
        executor = ThreadPoolExecutor(max_workers=2)
        try:
            ctx_similarity = copy_context()
            ctx_hub = copy_context()
            similarity_future = executor.submit(ctx_similarity.run, _fetch_similarity_pool)
            hub_future = executor.submit(ctx_hub.run, _fetch_hub_pool)

            _, not_done = wait([similarity_future, hub_future], timeout=MEMORY_SEARCH_CEILING_SECONDS)
            if not_done:
                stalled = ", ".join(
                    name
                    for future, name in (
                        (similarity_future, "similarity search"),
                        (hub_future, "entity hub discovery"),
                    )
                    if future in not_done
                )
                raise RuntimeError(
                    f"Memory search gave no answer within "
                    f"{MEMORY_SEARCH_CEILING_SECONDS}s waiting on {stalled}. That is "
                    "an unresponsive database or embedding provider, not an empty "
                    "result set."
                )
            similarity_pool: List[Memory] = similarity_future.result()
            hub_pool: List[Memory] = hub_future.result()
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        # Merge pools (deduplicate, similarity pool takes precedence)
        merged_results = self._merge_memory_pools(similarity_pool, hub_pool)

        paginated_results = merged_results[offset:offset + limit]

        if not paginated_results:
            return {
                "status": "no_results",
                "query": query,
                "results": [],
                "result_count": 0,
                "page": page,
                "has_more_pages": False
            }

        if include_link_traversal:
            from lt_memory.linking import LinkingService
            from lt_memory.vector_ops import VectorOps

            vector_ops = VectorOps(self._embeddings_provider, self._memory_db)
            linking_service = LinkingService(
                vector_ops=vector_ops,
                db=self._memory_db
            )

            for memory in paginated_results[:5]:
                if getattr(memory, 'source', 'personal') == 'global':
                    # Global rows live outside the per-user memories table; a
                    # traversal finds nothing and would run remove_dead_links.
                    memory.linked_memories = []
                    continue
                related: List[TraversalResult] = linking_service.traverse_related(memory.id, depth=traversal_depth)
                memory.linked_memories = [r["memory"] for r in related]
                for i, linked in enumerate(memory.linked_memories):
                    linked.link_metadata = {
                        "link_type": related[i]["link_type"],
                        "bond": related[i].get("bond", ""),
                        "reasoning": related[i]["reasoning"],
                        "depth": related[i]["depth"],
                        "linked_from_id": related[i]["linked_from_id"]
                    }

        page_ids = []
        id_stack = list(paginated_results)
        while id_stack:
            mem = id_stack.pop()
            page_ids.append(mem.id)
            id_stack.extend(getattr(mem, 'linked_memories', None) or [])
        links_by_id = self._memory_db.get_entity_links(page_ids)

        formatted_results = []
        for memory in paginated_results:
            result = self._format_memory_for_output(memory, links_by_id)
            if include_link_traversal and hasattr(memory, 'linked_memories') and memory.linked_memories:
                result["related_memories"] = [
                    self._format_memory_for_output(linked, links_by_id)
                    for linked in memory.linked_memories
                ]
            formatted_results.append(result)

        return {
            "status": "results",
            "query": query,
            "results": formatted_results,
            "result_count": len(formatted_results),
            "page": page,
            "has_more_pages": len(merged_results) > offset + limit,
            "meta": {
                "similarity_pool_size": len(similarity_pool),
                "hub_pool_size": len(hub_pool),
                "entities_extracted": extracted_entities
            }
        }

    def _merge_memory_pools(self, similarity_pool: List, hub_pool: List) -> List:
        """
        Merge similarity and hub-derived pools with supersedes penalty.

        Args:
            similarity_pool: Memories from hybrid search
            hub_pool: Memories from hub discovery

        Returns:
            Merged, deduplicated list sorted by effective score
        """
        merged = list(similarity_pool)
        seen_ids = {m.id for m in similarity_pool}

        for memory in hub_pool:
            if memory.id not in seen_ids:
                merged.append(memory)
                seen_ids.add(memory.id)

        def effective_score(memory) -> float:
            score = memory.importance_score

            if memory.inbound_links:
                has_supersedes = any(
                    link.get('type') == 'supersedes'
                    for link in memory.inbound_links
                )
                if has_supersedes:
                    score *= 0.3  # 70% reduction
                    self.logger.debug(f"Supersedes penalty for {memory.id}")

            return score

        merged.sort(key=effective_score, reverse=True)
        return merged

    def _format_memory_for_output(self, memory, links_by_id=None) -> Dict[str, Any]:
        """Format a Memory model for API output."""
        source = getattr(memory, 'source', 'personal')
        text = (
            wrap_untrusted(memory.text, 'global_memory_shared')
            if source == 'global'
            else memory.text
        )
        if links_by_id is None:
            links_by_id = self._memory_db.get_entity_links([memory.id])
        result = {
            "memory_id": format_memory_id(str(memory.id)),
            "full_uuid": str(memory.id),
            "source": source,
            "text": text,
            "importance_score": round(memory.importance_score, 3),
            "similarity_score": round(memory.similarity_score, 3) if memory.similarity_score else None,
            "created_at": format_utc_iso(memory.created_at),
            "happens_at": format_utc_iso(memory.happens_at) if memory.happens_at else None,
            "expires_at": format_utc_iso(memory.expires_at) if memory.expires_at else None,
            "entity_links": links_by_id.get(memory.id, []),
            "inbound_links_count": len(memory.inbound_links) if memory.inbound_links else 0,
            "outbound_links_count": len(memory.outbound_links) if memory.outbound_links else 0,
            "annotations": memory.annotations if hasattr(memory, 'annotations') and memory.annotations else [],
            # source_segment_id supports a future "investigate" op reading the
            # source segment via continuum_tool — deferred: rare need, extra parameter.
            "source_segment_id": str(memory.source_segment_id) if hasattr(memory, 'source_segment_id') and memory.source_segment_id else None
        }

        if hasattr(memory, 'link_metadata') and memory.link_metadata:
            result["link_metadata"] = memory.link_metadata

        return result

    def _create_memory(
        self,
        content: str,
        user_requested: bool = False,
        importance_score: Optional[float] = None,
        happens_at: Optional[str] = None,
        expires_at: Optional[str] = None,
        supersedes_memory_ids: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Queue a new memory for processing at segment collapse.

        Memory is stored in Valkey and will be processed (embedding generation,
        entity extraction, linking) when the conversation segment closes.
        This keeps tool invocation fast and defers heavy operations.

        Args:
            content: Memory content (min 10 chars)
            user_requested: True if user explicitly said "remember this"
            importance_score: Override importance (0.0-1.0)
            happens_at: ISO timestamp for event
            expires_at: ISO timestamp for expiration
            supersedes_memory_ids: List of 8-char IDs to supersede

        Returns:
            Queue confirmation with pending_id for tracking
        """
        if not content or len(content.strip()) < self._config.min_text_length:
            raise ValueError(
                f"Content must be at least {self._config.min_text_length} characters"
            )
        content = content.strip()

        # Determine importance score (cast to float - tool inputs may be strings from JSON)
        if importance_score is not None:
            score = max(0.0, min(1.0, float(importance_score)))
        elif user_requested:
            score = self._config.default_importance_user_requested
        else:
            score = self._config.default_importance_self_directed

        segment_id = get_current_segment_id()

        pending = PendingManualMemory(
            text=content,
            importance_score=score,
            user_requested=user_requested,
            happens_at=happens_at,
            expires_at=expires_at,
            supersedes_memory_ids=supersedes_memory_ids or [],
            queued_at=format_utc_iso(utc_now()),
            pending_id=str(uuid4())
        )

        if segment_id:
            queue_key = f"{PENDING_MEMORIES_KEY_PREFIX}:{self.user_id}:{segment_id}"
        else:
            # No segment yet (first message) - use user-level queue
            # Will be processed when first segment collapses
            queue_key = f"{PENDING_MEMORIES_KEY_PREFIX}:{self.user_id}:presegment"

        self._valkey.rpush(queue_key, pending.to_json())
        self._valkey.expire(queue_key, PENDING_MEMORIES_TTL)

        self.logger.info(
            f"Queued memory {pending.pending_id} for user {self.user_id}, "
            f"segment {segment_id or 'presegment'}"
        )

        return {
            "status": "queued",
            "pending_id": pending.pending_id,
            "will_process_at": "segment_collapse",
            "text_preview": content[:50] + "..." if len(content) > 50 else content,
            "importance_score": score,
            "message": "Memory queued for processing when conversation segment closes"
        }

    def _link_memories(
        self,
        source_memory_id: str,
        target_memory_id: str,
        link_type: str,
        reasoning: str,
        bond: str = "",
        **kwargs
    ) -> Dict[str, Any]:
        """
        Create a relationship link between two memories.

        Args:
            source_memory_id: Full UUID or short ID of source memory
            target_memory_id: Full UUID or short ID of target memory
            link_type: Relationship type (supports, conflicts, supersedes, refines, precedes, contextualizes)
            reasoning: Explanation for the link (min 5 chars)
            bond: Optional 3-word relationship descriptor carried from extraction
                (preserved on the link and surfaced when the memory is referenced)

        Returns:
            Link creation confirmation
        """
        allowed_types = VALID_RELATIONSHIP_TYPES - {"null"}  # null means no relationship
        if link_type not in allowed_types:
            raise ValueError(f"link_type must be one of {allowed_types}, got '{link_type}'")

        if not reasoning or len(reasoning.strip()) < 5:
            raise ValueError("Reasoning must be at least 5 characters")
        reasoning = reasoning.strip()
        bond = bond.strip() if bond else ""

        source = self._resolve_memory(source_memory_id)
        target = self._resolve_memory(target_memory_id)

        if not source:
            raise ValueError(f"Source memory '{source_memory_id}' not found")
        if not target:
            raise ValueError(f"Target memory '{target_memory_id}' not found")
        if source.id == target.id:
            raise ValueError("Cannot link memory to itself")

        # Create the typed link. The 3-word extraction bond is carried onto the
        # link as extraction_bond so it survives and surfaces on reference.
        link = MemoryLink(
            source_id=source.id,
            target_id=target.id,
            link_type=link_type,
            reasoning=reasoning,
            extraction_bond=bond,
            created_at=utc_now()
        )

        self._memory_db.create_links([link])

        self.logger.info(f"Created {link_type} link: {source.id} <-> {target.id}")

        return {
            "status": "linked",
            "source_memory_id": format_memory_id(str(source.id)),
            "target_memory_id": format_memory_id(str(target.id)),
            "link_type": link_type,
            "message": f"Created '{link_type}' link between {format_memory_id(str(source.id))} and {format_memory_id(str(target.id))}"
        }

    def _annotate_memory(
        self,
        memory_id: str,
        annotation: str,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Add an annotation to an existing memory.

        Args:
            memory_id: Full UUID or short ID of memory to annotate
            annotation: Note to add (min 3 chars)

        Returns:
            Annotation confirmation
        """
        if not annotation or len(annotation.strip()) < 3:
            raise ValueError("Annotation must be at least 3 characters")
        annotation = annotation.strip()

        memory = self._resolve_memory(memory_id)
        if not memory:
            raise ValueError(f"Memory '{memory_id}' not found")

        annotation_entry = {
            "text": annotation,
            "created_at": format_utc_iso(utc_now()),
            "source": "mira"
        }

        existing = memory.annotations if hasattr(memory, 'annotations') and memory.annotations else []
        updated = existing + [annotation_entry]

        # Update via db_access — pass the list raw; update_memory wraps
        # JSONB columns for the driver (pre-serializing here double-encodes)
        self._memory_db.update_memory(memory.id, {"annotations": updated})

        self.logger.info(f"Added annotation to memory {memory.id}")

        return {
            "status": "annotated",
            "memory_id": format_memory_id(str(memory.id)),
            "annotation_count": len(updated),
            "annotation": annotation,
            "message": f"Added annotation to {format_memory_id(str(memory.id))} ({len(updated)} total annotations)"
        }

    def _archive(
        self,
        memory_id: str,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Archive (soft-delete) a memory.

        Used by the MemoryCuratorAgent floor mode to retire low-value, redundant,
        or stale memories. Archives the memory and prunes its dead links.

        Args:
            memory_id: Full UUID or mem_XXXXXXXX short ID of the memory to archive

        Returns:
            Archive confirmation
        """
        memory = self._resolve_memory(memory_id)
        if not memory:
            raise ValueError(f"Memory '{memory_id}' not found (or already archived)")

        self._memory_db.archive_memory(memory.id, user_id=self.user_id)

        self.logger.info(f"Archived memory {memory.id}")

        return {
            "status": "archived",
            "memory_id": format_memory_id(str(memory.id)),
            "message": f"Archived {format_memory_id(str(memory.id))}"
        }

    def _merge_memories(
        self,
        memory_ids: List[str],
        consolidated_text: str,
        merge_note: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Merge multiple memories into one, preserving links.

        Delegates to ConsolidationHandler.execute_consolidation: creates a new
        memory with median importance from the sources, transfers all link
        bundles (inbound, outbound, entity), rewrites source references to point
        to the new memory, and archives the source memories. The new memory is
        stamped last_tended_at (a freshly merged memory is by definition just
        tended).

        Args:
            memory_ids: Full UUIDs or short IDs of 2+ memories to merge (must be distinct, non-archived)
            consolidated_text: Unified text capturing what was preserved (min 10 chars)
            merge_note: Optional note on what the merge preserved/elided (provenance)

        Returns:
            Merge confirmation with the new memory's ID
        """
        if not memory_ids or len(memory_ids) < 2:
            raise ValueError("merge_memories requires at least 2 memory IDs")
        if not consolidated_text or len(consolidated_text.strip()) < self._config.min_text_length:
            raise ValueError(
                f"consolidated_text must be at least {self._config.min_text_length} characters"
            )
        consolidated_text = consolidated_text.strip()
        merge_note = merge_note.strip() if merge_note else None

        # Resolve IDs (full UUID or short) to full UUIDs (excludes archived memories)
        resolved: List[UUID] = []
        for memory_ref in memory_ids:
            memory = self._resolve_memory(memory_ref)
            if not memory:
                raise ValueError(f"Memory '{memory_ref}' not found (or already archived)")
            resolved.append(memory.id)

        if len(set(resolved)) < 2:
            raise ValueError("merge_memories requires 2 distinct memories")

        # Lazy-load the consolidation handler from the factory singleton
        # (initialized at app startup; no construction cost here)
        from lt_memory.factory import get_lt_memory_factory
        consolidation_handler = get_lt_memory_factory().consolidation_handler

        new_id = consolidation_handler.execute_consolidation(
            old_memory_ids=resolved,
            consolidated_text=consolidated_text,
            user_id=self.user_id,
            merge_note=merge_note,
        )

        # A freshly merged memory is by definition just tended; stamp it so the
        # floor trigger's unseen sampling won't re-tread it immediately.
        self._memory_db.update_last_tended([new_id], user_id=self.user_id)

        self.logger.info(f"Merged {len(resolved)} memories into {new_id}")

        return {
            "status": "merged",
            "new_memory_id": format_memory_id(str(new_id)),
            "source_count": len(resolved),
            "message": f"Merged {len(resolved)} memories into {format_memory_id(str(new_id))}"
        }

    def _resolve_memory(self, memory_id: str):
        """Resolve a memory reference to a Memory row (full UUID or short id).

        Accepts either identity form:
        - Full UUID (dashed or dash-less, optionally mem_-prefixed): exact
          match against memories.id.
        - Short id (mem_XXXXXXXX or raw 8+ hex): UUID-prefix match with a
          LIMIT 2 collision check; an ambiguous prefix raises instead of
          guessing, naming each match's full UUID and opening text so the
          caller can pass the one it means.

        Args:
            memory_id: Full UUID or mem_XXXXXXXX short ID

        Returns:
            Memory model or None if not found
        """
        if _memory_id_form(memory_id) == "full":
            with self._memory_db.session_manager.get_session(self.user_id) as session:
                row = session.execute_single(
                    "SELECT * FROM memories WHERE id = %(id)s AND is_archived = FALSE",
                    {'id': UUID(parse_memory_id(memory_id))},
                )
                return Memory(**row) if row else None

        if _memory_id_form(memory_id) != "short":
            return None
        clean_id = parse_memory_id(memory_id)

        with self._memory_db.session_manager.get_session(self.user_id) as session:
            query = """
            SELECT * FROM memories
            WHERE REPLACE(id::text, '-', '') LIKE %(pattern)s
              AND is_archived = FALSE
            LIMIT 2
            """
            result = session.execute_query(query, {'pattern': f"{clean_id.lower()}%"})

            if len(result) > 1:
                matches = "; ".join(f"{row['id']} (\"{row['text'][:60]}\")" for row in result)
                raise ValueError(
                    f"Ambiguous short ID '{memory_id}' matches more than one memory, "
                    f"including {matches}. Pass the full UUID of the one you mean."
                )
            if result:
                return Memory(**result[0])
            return None

    def _touch(
        self,
        memory_ids: List[str],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Record that surfaced memories were referenced in the response.

        Resolves memory references (full UUID or short ID) to full UUIDs and
        applies mention_count boost immediately. Called as a post-response
        tool call instead of inline XML tags, which have low LLM compliance.

        Args:
            memory_ids: List of full UUIDs or mem_XXXXXXXX short IDs that were referenced

        Returns:
            Touch confirmation with resolved UUIDs and any failed IDs

        Raises:
            ValueError: If memory_ids is empty or missing
        """
        if not memory_ids:
            raise ValueError("memory_ids is required and must be non-empty")

        resolved_uuids: List[str] = []
        failed_ids: List[str] = []

        for memory_ref in memory_ids:
            memory = self._resolve_memory(memory_ref)
            if memory:
                resolved_uuids.append(str(memory.id))
            else:
                failed_ids.append(memory_ref)

        if failed_ids:
            self.logger.warning(f"Touch: could not resolve IDs: {failed_ids}")

        if resolved_uuids:
            self._memory_db.apply_mention_boost(resolved_uuids)

        return {
            "status": "touched",
            "resolved_uuids": resolved_uuids,
            "boosted_count": len(resolved_uuids),
            "failed_ids": failed_ids,
        }


# ============================================================================
# Curator-restricted memory tool schema
# ============================================================================
# The MemoryCuratorAgent operates on existing memories only: it may search the
# graph, write typed links, annotate, touch, archive, and merge — but it must
# NEVER create new memories (that would let it manufacture silt, defeating its
# purpose). This schema is the full MemoryTool.tool_schema surface with
# create_memory removed from the operation enum and the descriptions scoped to
# the curator's role. It is consumed by MemoryCuratorAgent.tool_schema_overrides
# (see agents/base.py:_get_tool_schemas — an override replaces the entire
# tool_schema dict handed to the LLM).

_CURATOR_OPERATIONS = [
    "search", "link_memories", "annotate_memory", "touch",
    "archive", "merge_memories",
]

CURATOR_MEMORY_SCHEMA = copy.deepcopy(MemoryTool.tool_schema)
CURATOR_MEMORY_SCHEMA["description"] = (
    "Memory curation tool for the MemoryCuratorAgent. Search the memory graph, "
    "write typed relationship links, add provenance annotations, record use via "
    "touch, archive low-value memories, or merge redundant memories into one. "
    "Cannot create new memories — new memories arrive only via extraction at "
    "segment collapse. Required arguments by operation: search needs query; "
    "link_memories needs source_memory_id, target_memory_id, link_type, and "
    "reasoning; annotate_memory needs memory_id and annotation; touch needs "
    "memory_ids; archive needs memory_id; merge_memories needs memory_ids and "
    "consolidated_text. A call missing its operation's required arguments is "
    "rejected and must be retried with every field present."
)
_CURATOR_OP_PROPS = CURATOR_MEMORY_SCHEMA["input_schema"]["properties"]
_CURATOR_OP_PROPS["operation"]["enum"] = _CURATOR_OPERATIONS
_CURATOR_OP_PROPS["operation"]["description"] = (
    "Curator operation. 'search' finds memories by similarity/keyword/hub; "
    "'link_memories' writes a directional typed relationship; 'annotate_memory' "
    "adds a provenance note; 'touch' records that memories were used; 'archive' "
    "soft-deletes a low-value/redundant/stale memory; 'merge_memories' consolidates "
    "2+ redundant memories into one (sources archived, links transferred). "
    "create_memory is intentionally unavailable."
)