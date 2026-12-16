"""
The turn engine: one user message in, a streamed model turn out.

`process_message` is the entry both transports call. It commits the accepted
user message before any model work — a crash mid-turn must not erase what the
user typed, and the assistant rows still commit as one batch at turn end —
surfaces memories,
composes the system prompt, runs the model behind the `primary` route plus the
local tool loop, and then persists one assistant message per provider step,
under that step's own `entry_id`. Timestamps are monotonic microsecond offsets
from the user message so provider order survives the repository's
`created_at DESC, id DESC` keyset.

Three mechanisms a reader cannot recover from the call site:

- Compose is a round-trip, not a call. `_compose_llm_messages` publishes
  `ComposeSystemPromptEvent` inside `working_memory.core._compose_lock` and
  reads back what `_handle_system_prompt_composed` stored. `_cached_content` is
  tested against None and never for falsiness, because a trinket section may
  legitimately be empty; a failed compose raises instead of shipping an empty
  system prompt.
- Cancellation is a stop, not an error. A `GenerationCancelled` raised during
  memory surfacing or the stream ends the turn as stopped: the partial
  assistant text is kept, the staged user message is committed, and no
  `TurnCompletedEvent` is published.
- `TurnCompletedEvent` is registered through `UnitOfWork.add_post_commit_callback`,
  so its subscribers observe committed state only. Publishing it inline would
  hand them a message that is still in flight.

The live-context compaction baseline (`_last_turn_prompt_tokens`) stores the
terminal step's own input tokens, not the work's accumulated sum, because it
measures the context size of the last request.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Callable, TypedDict, TYPE_CHECKING
from uuid import UUID, uuid4
import numpy as np

if TYPE_CHECKING:
    from cns.infrastructure.continuum_repository import ContinuumRepository
    from cns.infrastructure.continuum_pool import UnitOfWork
    from cns.core.message import Message, MessageMetadata
    from cns.services.memory_relevance_service import MemoryRelevanceService
    from cns.services.subcortical import SubcorticalLayer
    from cns.integration.event_bus import EventBus
    from tools.repo import ToolRepository
    from working_memory.core import WorkingMemory
    from cns.services.live_context_compaction_service import LiveContextCompactionService
    from utils.tag_parser import TagParser

from config import config
from cns.core.continuum import Continuum
from cns.core.events import (
    ContinuumEvent,
    TurnCompletedEvent,
)
from clients.llm.events import (
    CircuitBreakerEvent,
    CompleteEvent,
    FileArtifactEvent,
    GenerationCancelled,
    ModelStepCompletedEvent,
    ProviderNoticeEvent,
    StreamEvent,
    TextEvent,
    ThinkingEvent,
    ToolDetectedEvent,
    ToolCompletedEvent,
    ToolErrorEvent,
    ToolExecutingEvent,
)
from clients.llm_provider import LLMProvider, ContextOverflowError
from clients.llm.tool_messages import (
    append_tool_result_messages,
    assistant_message_from_result,
)
from clients.llm.types import Result, ToolCall, ToolDefinition, ToolResult, Usage
from cns.services.tool_loop import CircuitBreaker, ToolLoopExecutor
from clients.embeddings_provider import get_embeddings_provider
from cns.services.subcortical import (
    CONTEXT_PAIRS,
    recent_turns_plain,
    SubcorticalAnalysisError,
    SurfacedMemory,
)
from lt_memory.models import MemoryDict
from lt_memory.proactive import (
    MAX_PINNED_MEMORIES,
    MAX_SURFACED_MEMORIES,
    MIN_FRESH_MEMORIES,
    NUM_ASSISTANT_MESSAGES,
    ASSISTANT_SIMILARITY_THRESHOLD,
    MAX_ASSISTANT_MEMORIES,
)
from utils.tag_parser import match_memory_id
from utils.user_context import get_cancel_reason, get_current_segment_id, get_current_user_id
from utils.skill_files import load_skill, SkillNotFoundError

CONTEXT_OVERFLOW_FALLBACK_TEXT_LIMIT = 400
CONTEXT_OVERFLOW_RECENT_USER_TURNS = 10

TOOL_RESULT_MAX_CHARS = 31999  # Max chars for single tool result before truncation

TOMBSTONE_MODE = False  # When True, tool results not persisted to history

# Ceiling on local tool calls in one user turn. Reaching it disables tools and
# gives the model one final generation step to answer from what it gathered, so
# this bounds turn length alongside api.timeout (per model step) rather than
# standing in for a wall-clock deadline. Derived consumers: the HTTP chat lock
# TTL and the websocket/MCP timeout rationales (cns/api/chat.py, mcp.py),
# which size themselves from this plus the provider timeouts.
MAX_LOCAL_TOOL_CALLS_PER_TURN = 1000

logger = logging.getLogger(__name__)


def tool_stream_frame(event: StreamEvent) -> dict[str, object] | None:
    """Serialize a provider-neutral tool event without discarding lifecycle data."""
    if not isinstance(
        event,
        (ToolDetectedEvent, ToolExecutingEvent, ToolCompletedEvent, ToolErrorEvent),
    ):
        return None
    frame: dict[str, object] = {
        "type": "tool_event",
        "event": event.type,
        "tool_name": event.tool_name,
        "tool_id": event.tool_id,
    }
    if isinstance(event, ToolExecutingEvent):
        frame["arguments"] = event.arguments
    elif isinstance(event, ToolCompletedEvent):
        frame["result"] = event.result
        frame["is_error"] = False
    elif isinstance(event, ToolErrorEvent):
        frame["result"] = event.result
        frame["is_error"] = True
    return frame


def _try_json_list_truncation(result: str, limit: int) -> tuple[str, str] | None:
    """Try to truncate a JSON array to N complete elements that fit within limit.

    Returns (truncated_json, description) on success, None if result isn't a JSON list.
    """
    try:
        parsed = json.loads(result)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(parsed, list) or len(parsed) <= 1:
        return None

    total = len(parsed)

    lo, hi = 0, total
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(json.dumps(parsed[:mid])) <= limit:
            lo = mid
        else:
            hi = mid - 1

    if lo == 0:
        return None

    return json.dumps(parsed[:lo]), f"{lo} of {total} items"


def _truncate_tool_result(result: str, limit: int, tool_name: str) -> str:
    """Truncate an oversized tool result, preserving structure when possible.

    Tries format-aware handlers (JSON list slicing) before falling back to
    raw character truncation. Always appends a truncation marker.
    """
    original_len = len(result)

    json_result = _try_json_list_truncation(result, limit)
    if json_result is not None:
        truncated, description = json_result
        marker = (
            f"\n\n[Truncated: {tool_name} returned {description} "
            f"({original_len:,} chars). Request smaller result sets for full data.]"
        )
        logger.warning(
            "Truncated tool result from %s: %d -> %d chars (JSON list: %s)",
            tool_name, original_len, len(truncated), description
        )
        return truncated + marker

    truncated = result[:limit]
    marker = (
        f"\n\n[Truncated: {tool_name} returned {original_len:,} chars, "
        f"exceeding {limit:,} char limit. Request smaller result sets for full data.]"
    )
    logger.warning(
        "Truncated tool result from %s: %d -> %d chars (raw)",
        tool_name, original_len, len(truncated)
    )
    return truncated + marker


class TurnMetadata(TypedDict, total=False):
    """Metadata accumulated during process_message() and returned to the caller."""
    tools_used: list[str]
    referenced_memories: list[str]
    surfaced_memories: list[str]
    pinned_memory_ids: list[str]
    memory_surfacing_mode: str
    emotion: str
    thinking: str
    model_error: bool
    model_error_reason: str
    stopped: bool
    stop_reason: str


class LLMKwargs(TypedDict, total=False):
    """Keyword arguments matching LLMProvider.stream_events() explicit params.

    ``model_config`` is required by the provider and is always present by the
    time these kwargs reach the stream; the remaining keys are per-request
    overrides that win over the ``model_configs`` row defaults.
    """
    model_config: str
    effort: str
    container_id: str
    temperature: float
    max_tokens: int
    system_prompt: str


@dataclass
class MemorySurfacingResult:
    """Output of the memory surfacing pipeline.

    `mode` names the path that produced it and is recorded in the persisted
    message metadata: "normal" (the LLM analysis ran), "lite" (the subcortical
    flag is off; text-only BM25 retrieval on the current message, no
    embeddings or LLM call), "degraded" (the analysis call failed mid-turn; the
    same text-only retrieval), or "none" (surfacing never ran; the turn was
    cancelled).
    """
    surfaced_memories: list[SurfacedMemory]
    pinned_ids: set[str]
    mode: str


@dataclass
class ToolInteraction:
    """Tracks a single tool use/result pair during the LLM turn."""
    tool_name: str
    tool_id: str
    arguments: dict[str, object]
    result: str | list[dict[str, object]] = ""
    completed: bool = False
    is_error: bool = False


@dataclass
class AssistantStep:
    """One provider assistant step and its durable message identity."""

    entry_id: UUID = field(default_factory=uuid4)
    text: str = ""
    result: Result | None = None
    partial: bool = False


@dataclass
class TurnAccumulator:
    """Accumulates state during the LLM streaming event loop."""
    # User-visible text assembled from streamed TextEvent chunks. If a model
    # emits text before requesting a tool, that text is intentionally retained:
    # the browser already received it, and the completed turn must match what
    # was streamed.
    response_text: str = ""
    thinking_content: str = ""
    raw_response: Result | None = None
    touch_resolved_uuids: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    events: list[StreamEvent] = field(default_factory=list)
    tool_interactions: list[ToolInteraction] = field(default_factory=list)
    # Intermediate Results from tool-call iterations. Each entry is one model
    # step that produced tool_calls (stop_reason="tool_use"). The final Result
    # for the user turn is stored in raw_response.
    tool_call_results: list[Result] = field(default_factory=list)
    assistant_steps: list[AssistantStep] = field(default_factory=list)
    current_step: AssistantStep | None = None

    def append_text(self, content: str) -> UUID:
        """Append visible text to the current provider step and return its stable ID."""
        if self.current_step is None:
            self.current_step = AssistantStep()
        self.current_step.text += content
        self.response_text += content
        return self.current_step.entry_id

    def finish_step(self, result: Result) -> AssistantStep:
        """Finish the current provider step, creating an empty tool-call step when needed."""
        step = self.current_step or AssistantStep()
        step.result = result
        self.assistant_steps.append(step)
        self.current_step = None
        return step

    def finish_partial_step(self) -> AssistantStep | None:
        """Close non-empty streamed text for Halt persistence."""
        if self.current_step is None or not self.current_step.text:
            return None
        self.current_step.partial = True
        step = self.current_step
        self.assistant_steps.append(step)
        self.current_step = None
        return step

    def finish_text_step(self) -> AssistantStep | None:
        """Close non-empty synthetic text as a normal assistant message."""
        if self.current_step is None or not self.current_step.text:
            return None
        step = self.current_step
        self.assistant_steps.append(step)
        self.current_step = None
        return step

    def reset(self):
        """Reset for overflow retry — clears all accumulated state."""
        self.response_text = ""
        self.thinking_content = ""
        self.raw_response = None
        self.touch_resolved_uuids = []
        self.tools_used = []
        self.events = []
        self.tool_interactions = []
        self.tool_call_results = []
        self.assistant_steps = []
        self.current_step = None


class ContinuumOrchestrator:
    """
    Main orchestration service for continuum processing.
    
    Coordinates the entire continuum flow from user input to final response,
    managing all system interactions through clean interfaces.
    """
    
    def __init__(
        self,
        llm_provider: LLMProvider,
        continuum_repo: ContinuumRepository,
        working_memory: WorkingMemory,
        tool_repo: ToolRepository,
        tag_parser: TagParser,
        subcortical_layer: SubcorticalLayer | None,
        event_bus: EventBus,
        memory_relevance_service: MemoryRelevanceService,
        live_context_compaction_service: LiveContextCompactionService,
    ) -> None:
        """
        Initialize orchestrator with dependencies.

        All parameters are REQUIRED. The orchestrator will fail immediately
        if any required dependency is missing or used incorrectly.

        Args:
            llm_provider: LLM provider for generating responses (required)
            continuum_repo: Repository for message persistence (required)
            working_memory: Working memory system for prompt composition (required)
            tool_repo: Tool repository for tool definitions (required)
            tag_parser: Tag parser for response parsing (required)
            subcortical_layer: Subcortical layer for retrieval query expansion, or None when
                              the deliberate no-memory fast path is configured. Enabled-path
                              generation failures propagate.
            event_bus: Event bus for publishing/subscribing to events (required)
            memory_relevance_service: Memory relevance service for surfacing long-term memories (required).
                                     Raises exceptions on infrastructure failures - no degraded state.
            live_context_compaction_service: Background live compaction service (required).
        """
        self.llm_provider = llm_provider
        self.continuum_repo = continuum_repo
        self.working_memory = working_memory
        self.tool_repo = tool_repo
        self.tag_parser = tag_parser
        self.subcortical_layer = subcortical_layer
        self.memory_relevance_service = memory_relevance_service
        self.live_context_compaction_service = live_context_compaction_service
        self.event_bus = event_bus

        self.embeddings_provider = get_embeddings_provider()

        self._cached_content = None
        self._non_cached_content = None
        self._post_history_items = ()  # After history, before HUD (domaindoc, BP4)
        self._notification_center = None

        self._last_turn_prompt_tokens: dict[str, int] = {}

        self.event_bus.subscribe('SystemPromptComposedEvent', self._handle_system_prompt_composed)
        self.event_bus.subscribe('SegmentCollapsedEvent', self._invalidate_on_segment_collapse)

        logger.info("ContinuumOrchestrator initialized")

    def _build_turn_messages(
        self,
        acc: TurnAccumulator,
        assistant_metadata: MessageMetadata,
        *,
        turn_id: UUID,
        segment_id: str,
        base_time: datetime,
        stop_reason: str | None = None,
    ) -> list[Message]:
        """Build assistant/tool messages in exact provider-step order.

        Each assistant step carries only the text streamed under its own durable
        entry_id, so a step's message can never duplicate text already persisted
        for another step. Timestamps are monotonic microsecond offsets from the
        accepted user message, which keeps provider order stable under the
        repository's `ORDER BY created_at DESC, id DESC` keyset.
        """
        from cns.core.message import Message, MessageMetadata

        messages: list[Message] = []
        offset = 1
        completed_by_tool_id = {
            interaction.tool_id: interaction
            for interaction in acc.tool_interactions
            if interaction.completed and interaction.tool_name != "code_execution"
        }

        for step in acc.assistant_steps:
            result = step.result
            # An invalid_reason call was never executable, so persisting it as an
            # assistant tool_call would replay schema-invalid arguments to the
            # provider on every later turn.
            persisted_tool_ids = {
                tool_call.id
                for tool_call in (result.tool_calls if result is not None else ())
                if (
                    tool_call.tool_name != "code_execution"
                    and tool_call.invalid_reason is None
                    and tool_call.id in completed_by_tool_id
                )
            }
            step_metadata: MessageMetadata = {
                **assistant_metadata,
                "turn_id": str(turn_id),
                "segment_id": segment_id,
            }

            if result is not None and persisted_tool_ids and not TOMBSTONE_MODE:
                assistant_dict = assistant_message_from_result(
                    replace(result, text=step.text),
                    include_tool_call_ids=persisted_tool_ids,
                )
                content = assistant_dict["content"]
                step_metadata["has_tool_calls"] = True
                if assistant_dict.get("thinking_signatures"):
                    step_metadata["thinking_signatures"] = assistant_dict["thinking_signatures"]
                if assistant_dict.get("reasoning_details"):
                    step_metadata["reasoning_details"] = assistant_dict["reasoning_details"]
            else:
                content = step.text

            if step.partial:
                step_metadata["partial_response"] = True
                if stop_reason is not None:
                    step_metadata["stop_reason"] = stop_reason

            if isinstance(content, str) and not content.strip():
                continue

            assistant_message = Message(
                id=step.entry_id,
                content=content,
                role="assistant",
                metadata=step_metadata,
                created_at=base_time + timedelta(microseconds=offset),
            )
            offset += 1
            messages.append(assistant_message)

            if not persisted_tool_ids or TOMBSTONE_MODE:
                continue
            if result is None:
                raise RuntimeError("tool-loop step missing its CompleteEvent result at persist time")
            for tool_call in result.tool_calls:
                interaction = completed_by_tool_id.get(tool_call.id)
                if interaction is None or tool_call.id not in persisted_tool_ids:
                    continue
                tool_result = interaction.result
                if isinstance(tool_result, list):
                    tool_result = json.dumps(tool_result)
                if isinstance(tool_result, str) and len(tool_result) > TOOL_RESULT_MAX_CHARS:
                    tool_result = _truncate_tool_result(
                        tool_result,
                        TOOL_RESULT_MAX_CHARS,
                        interaction.tool_name,
                    )

                tool_metadata: MessageMetadata = {
                    "turn_id": str(turn_id),
                    "segment_id": segment_id,
                    "tool_name": interaction.tool_name,
                    "tool_arguments": interaction.arguments,
                }

                messages.append(Message(
                    id=uuid4(),
                    content=tool_result,
                    role="tool",
                    metadata=tool_metadata,
                    tool_call_id=interaction.tool_id,
                    is_error=interaction.is_error,
                    created_at=base_time + timedelta(microseconds=offset),
                ))
                offset += 1

        return messages

    def _cached_tool_definitions(self) -> list[ToolDefinition]:
        """Get tool definitions for the LLM request."""
        return self.tool_repo.get_all_tool_definitions()

    def _compose_llm_messages(
        self,
        continuum: Continuum,
        system_prompt: str,
    ) -> list[dict[str, object]]:
        from cns.core.events import ComposeSystemPromptEvent
        from working_memory.core import _compose_lock

        with _compose_lock:
            self._cached_content = None
            self._non_cached_content = None
            self._post_history_items = ()
            self._notification_center = None
            self.event_bus.publish(ComposeSystemPromptEvent.create(
                continuum_id=str(continuum.id),
                base_prompt=system_prompt,
            ))
            # _cached_content None = compose handler failed; never proceed on an
            # empty system prompt. is-None not falsy: trinket sections may be empty strings.
            if self._cached_content is None:
                raise RuntimeError(
                    f"System prompt composition failed for continuum {continuum.id}"
                )

            cached_content = self._cached_content or ""
            non_cached_content = self._non_cached_content or ""
            post_history_items = self._post_history_items or ()
            notification_center = self._notification_center or ""

        system_blocks = []
        all_system_parts = []
        if cached_content:
            all_system_parts.append(cached_content)
        if non_cached_content:
            all_system_parts.append(non_cached_content)

        if all_system_parts:
            system_blocks.append({
                "type": "text",
                "text": "\n\n".join(all_system_parts),
            })

        # Post-history messages are recomposed before every local tool follow-up
        # turn so tool mutations to domaindocs/reminders are visible immediately.
        post_history_messages = []
        for i, item in enumerate(post_history_items):
            call_id = f"dd_{i:04d}"
            post_history_messages.append({
                "role": "assistant",
                "content": [{
                    "type": "tool_call",
                    "id": call_id,
                    "name": "domaindoc_tool",
                    "input": {"operation": "overview"},
                }],
            })
            post_history_messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": item,
            })

        messages = self.live_context_compaction_service.format_messages_for_api(continuum)
        current_user_msg = messages[-1]
        history_messages = messages[:-1]

        stable_messages = [
            {"role": "system", "content": system_blocks},
            *history_messages,
            *post_history_messages,
        ]

        # The notification center changes every turn, so it sits after the
        # stable prefix and immediately before the current user message.
        complete_messages = [
            *stable_messages,
            {"role": "assistant", "content": [{"type": "text", "text": notification_center, "cache": "1h"}]},
            current_user_msg,
        ]
        logger.debug(
            f"Injected {len(history_messages)} history msgs + "
            f"{len(post_history_messages)} post-history msgs + "
            f"notification center ({len(notification_center)} chars)"
        )
        return complete_messages

    def _stream_model_tool_loop(
        self,
        *,
        base_messages: list[dict[str, object]],
        compose_messages: Callable[[], list[dict[str, object]]],
        llm_kwargs: LLMKwargs,
    ) -> Iterator[StreamEvent]:
        tool_executor = ToolLoopExecutor(self.tool_repo)
        breaker = CircuitBreaker()
        continuation_messages: list[dict[str, object]] = []
        messages_for_llm = [*base_messages]
        active_llm_kwargs = dict(llm_kwargs)
        available_tools = self._cached_tool_definitions()
        accumulated_usage: Usage | None = None
        executed_local_tool_calls = 0
        tool_limit_finalization_attempted = False
        circuit_breaker_finalization_reason: str | None = None

        while True:
            result: Result | None = None
            for event in self.llm_provider.stream_events(
                messages=messages_for_llm,
                tools=available_tools,
                **active_llm_kwargs,
            ):
                if isinstance(event, CompleteEvent):
                    result = event.response
                    continue
                yield event

            if result is None:
                raise RuntimeError("No completion event received from LLM stream")

            if result.usage is not None:
                accumulated_usage = (
                    result.usage
                    if accumulated_usage is None
                    else accumulated_usage + result.usage
                )

            local_tool_calls = [
                tool_call for tool_call in result.tool_calls
                if tool_call.tool_name != "code_execution"
            ]
            if not local_tool_calls:
                final_usage = accumulated_usage if accumulated_usage is not None else result.usage
                yield CompleteEvent(response=result.with_usage(final_usage))
                return
            if circuit_breaker_finalization_reason is not None:
                # The breaker tripped and tools were disabled, but the model
                # asked for another tool anyway. Say so and terminate the turn:
                # without this the loop just stops, and the user gets no text.
                reason = (
                    f"{circuit_breaker_finalization_reason}; "
                    "model requested another tool after tools were disabled"
                )
                fallback_text = (
                    "I stopped the tool sequence because it repeated a failing or "
                    "identical call. I can continue from the information already gathered, "
                    "or you can send a follow-up message to start a new turn."
                )
                yield CircuitBreakerEvent(reason=reason)
                for tool_call in local_tool_calls:
                    yield ToolErrorEvent(
                        tool_name=tool_call.tool_name,
                        tool_id=tool_call.id,
                        error=reason,
                        result="Tool call was not executed because the circuit breaker is open.",
                    )
                yield TextEvent(content=fallback_text)
                final_usage = accumulated_usage if accumulated_usage is not None else result.usage
                yield CompleteEvent(response=Result(
                    text=fallback_text,
                    usage=final_usage,
                    stop_reason="end_turn",
                    provider_metadata=result.provider_metadata,
                    container_id=result.container_id,
                ))
                return
            if (
                executed_local_tool_calls >= MAX_LOCAL_TOOL_CALLS_PER_TURN
                and tool_limit_finalization_attempted
            ):
                reason = (
                    f"Local tool call limit reached ({MAX_LOCAL_TOOL_CALLS_PER_TURN}); "
                    "model requested additional tools after tools were disabled"
                )
                fallback_text = (
                    "I reached the local tool call limit for this turn, so I need to stop "
                    "using tools here. I can continue from the information already gathered, "
                    "or you can send a follow-up message to start a new turn."
                )
                yield CircuitBreakerEvent(reason=reason)
                yield TextEvent(content=fallback_text)
                final_usage = accumulated_usage if accumulated_usage is not None else result.usage
                yield CompleteEvent(response=Result(
                    text=fallback_text,
                    usage=final_usage,
                    stop_reason="end_turn",
                    provider_metadata=result.provider_metadata,
                    container_id=result.container_id,
                ))
                return

            # Surface the intermediate tool-call Result so the accumulator
            # can persist reasoning metadata (thinking_signatures, etc).
            yield ModelStepCompletedEvent(response=result)

            remaining_tool_calls = MAX_LOCAL_TOOL_CALLS_PER_TURN - executed_local_tool_calls
            executable_tool_calls = local_tool_calls[:max(remaining_tool_calls, 0)]
            skipped_tool_calls = local_tool_calls[max(remaining_tool_calls, 0):]

            if executable_tool_calls:
                tool_results = yield from tool_executor.execute_tools(executable_tool_calls, breaker)
                executed_local_tool_calls += len(executable_tool_calls)
            else:
                tool_results = ()

            if skipped_tool_calls:
                reason = (
                    f"Local tool call limit reached ({MAX_LOCAL_TOOL_CALLS_PER_TURN}); "
                    f"skipped {len(skipped_tool_calls)} requested tool call(s)"
                )
                yield CircuitBreakerEvent(reason=reason)
                tool_results = (
                    *tool_results,
                    *self._tool_limit_results(skipped_tool_calls),
                )
                tool_limit_finalization_attempted = True
                available_tools = []
            elif executed_local_tool_calls >= MAX_LOCAL_TOOL_CALLS_PER_TURN:
                reason = (
                    f"Local tool call limit reached ({MAX_LOCAL_TOOL_CALLS_PER_TURN}); "
                    "no more local tool calls are available for this turn"
                )
                yield CircuitBreakerEvent(reason=reason)
                tool_results = self._append_tool_loop_notice(tool_results, reason)
                tool_limit_finalization_attempted = True
                available_tools = []
            else:
                should_continue, reason = breaker.should_continue()
                if not should_continue:
                    yield CircuitBreakerEvent(reason=reason)
                    tool_results = self._append_tool_loop_notice(
                        tool_results,
                        (
                            f"Tool call issue detected - {reason}. No more tool calls "
                            "available. Provide your response to the user based on "
                            "information gathered so far."
                        ),
                    )
                    circuit_breaker_finalization_reason = reason
                    available_tools = []
                else:
                    available_tools = self._cached_tool_definitions()

            continuation_messages = append_tool_result_messages(
                continuation_messages,
                result,
                tool_results,
            )
            base_messages = compose_messages()
            messages_for_llm = [*base_messages, *continuation_messages]
            active_llm_kwargs = self._continuation_llm_kwargs(active_llm_kwargs, result)

    def _tool_limit_results(self, tool_calls: list[ToolCall]) -> tuple[ToolResult, ...]:
        notice = (
            f"[Automated system message: Local tool call limit reached "
            f"({MAX_LOCAL_TOOL_CALLS_PER_TURN} per user turn). This tool call was not "
            "executed. No more tool calls are available. Provide your response to the "
            "user based on information gathered so far.]"
        )
        return tuple(
            ToolResult(tool_call_id=tool_call.id, content=notice)
            for tool_call in tool_calls
        )

    def _append_tool_loop_notice(
        self,
        tool_results: tuple[ToolResult, ...],
        notice: str,
    ) -> tuple[ToolResult, ...]:
        if not tool_results:
            return tool_results
        formatted_notice = f"[Automated system message: {notice}]"
        *earlier_results, last_result = tool_results
        if isinstance(last_result.content, list):
            content: str | list[dict[str, object]] = [
                *last_result.content,
                {"type": "text", "text": formatted_notice},
            ]
        else:
            content = f"{last_result.content}\n\n{formatted_notice}"
        return (
            *earlier_results,
            ToolResult(
                tool_call_id=last_result.tool_call_id,
                content=content,
                is_error=last_result.is_error,
            ),
        )

    def _continuation_llm_kwargs(self, llm_kwargs: LLMKwargs, result: Result) -> LLMKwargs:
        metadata = result.provider_metadata
        continuation = dict(llm_kwargs)
        if metadata.model_config_name:
            continuation["model_config"] = metadata.model_config_name
        return continuation

    def _consume_stream(
        self,
        stream_events: Iterator[StreamEvent],
        acc: TurnAccumulator,
        continuum_id: str,
        stream: bool,
        stream_callback: Callable[[dict[str, object]], None] | None,
        show_thinking_stream: bool,
    ) -> None:
        """
        Consume LLM stream events, accumulating results into the TurnAccumulator.

        Handles tool execution logging, response text accumulation, stream callback
        dispatch, container persistence, and cache metric tracking.
        """
        from utils.user_context import check_cancelled
        from clients.valkey_client import get_valkey
        valkey = get_valkey()

        # Input tokens reported by intermediate model steps of this turn; the
        # terminal CompleteEvent carries usage accumulated across every step,
        # so this running total lets the accounting recover the last step's
        # own input tokens (the live context size) from that sum.
        intermediate_prompt_tokens = 0

        for event in stream_events:
            # A tool invocation that has already started is allowed to finish.
            # Record its terminal event before honoring a concurrent Halt.
            if not isinstance(event, (ToolExecutingEvent, ToolCompletedEvent, ToolErrorEvent)):
                check_cancelled()

            synthetic_text: str | None = None

            if isinstance(event, ToolExecutingEvent):
                acc.tool_interactions.append(ToolInteraction(
                    tool_name=event.tool_name,
                    tool_id=event.tool_id,
                    arguments=event.arguments
                ))
                if event.tool_name not in acc.tools_used:
                    acc.tools_used.append(event.tool_name)

                if event.tool_name == "code_execution":
                    logger.info("=" * 80)
                    logger.info("🐍 CODE_EXECUTION INVOKED")
                    logger.info("=" * 80)
                    code = event.arguments.get("code", "")
                    logger.info("Python code to execute: %s characters", len(code))
                    logger.info("=" * 80)
                else:
                    logger.info(
                        "Tool executing: %s with argument keys: %s",
                        event.tool_name,
                        sorted(event.arguments.keys())
                    )

            if isinstance(event, ToolCompletedEvent):
                for interaction in acc.tool_interactions:
                    if interaction.tool_id == event.tool_id:
                        interaction.result = event.result
                        interaction.completed = True
                        break
                if event.tool_name == "code_execution":
                    logger.info("=" * 80)
                    logger.info("✅ CODE_EXECUTION COMPLETED")
                    logger.info("=" * 80)
                    logger.info("Code execution result length: %s", len(event.result))
                    logger.info("=" * 80)
                elif event.tool_name == "memory_tool":
                    logger.info(
                        "Tool completed: %s with result length %s",
                        event.tool_name,
                        len(event.result)
                    )
                    try:
                        tool_result = json.loads(event.result) if isinstance(event.result, str) else event.result
                        if tool_result.get("status") == "touched":
                            # Accumulate across touches in the same turn:
                            # a later touch (even one resolving zero IDs)
                            # must not erase earlier touches' provenance.
                            for uuid in tool_result.get("resolved_uuids", []):
                                if uuid not in acc.touch_resolved_uuids:
                                    acc.touch_resolved_uuids.append(uuid)
                    except (json.JSONDecodeError, AttributeError):
                        logger.warning("Failed to parse memory_tool touch result")
                elif isinstance(event.result, list):
                    text_block_count = sum(1 for b in event.result if b.get('type') == 'text')
                    logger.info(
                        "Tool completed: %s with %s content blocks and %s text blocks",
                        event.tool_name,
                        len(event.result),
                        text_block_count
                    )
                else:
                    logger.info(
                        "Tool completed: %s with result type %s",
                        event.tool_name,
                        type(event.result).__name__
                    )

                try:
                    tool_result = json.loads(event.result) if isinstance(event.result, str) else event.result
                    image_artifact = tool_result.get("_image_artifact") if isinstance(tool_result, dict) else None
                    if image_artifact and stream and stream_callback:
                        alt = image_artifact.get("alt_text", "Generated image")
                        fid = image_artifact["file_id"]
                        image_tag = f"\n\n![{alt}](/v1/api/images/{fid})\n\n📥 [Download full resolution](/v1/api/files/{fid})\n\n"
                        synthetic_text = image_tag
                except (json.JSONDecodeError, KeyError, TypeError):
                    pass

            if isinstance(event, ToolErrorEvent):
                for interaction in acc.tool_interactions:
                    if interaction.tool_id == event.tool_id:
                        interaction.result = event.result
                        interaction.completed = True
                        interaction.is_error = True
                        break
                if event.tool_name == "code_execution":
                    logger.error("=" * 80)
                    logger.error("❌ CODE_EXECUTION FAILED")
                    logger.error("=" * 80)
                    logger.error(f"Error:\n{event.error}")
                    logger.error("=" * 80)
                else:
                    logger.error(f"Tool error: {event.tool_name} -> {event.error}")

            # Accumulate user-visible text exactly as it was streamed. Text
            # emitted before a model asks for a tool is still visible output.
            if isinstance(event, TextEvent):
                entry_id = acc.append_text(event.content)

            if stream and stream_callback:
                if isinstance(event, TextEvent):
                    stream_callback({
                        "type": "text",
                        "entry_id": str(entry_id),
                        "content": event.content,
                    })
                elif isinstance(event, ThinkingEvent) and show_thinking_stream:
                    stream_callback({"type": "thinking", "content": event.content})
                elif (tool_frame := tool_stream_frame(event)) is not None:
                    stream_callback(tool_frame)
                elif isinstance(event, CircuitBreakerEvent):
                    # "failed on repeated attempt" — model-misuse trip reason emitted by
                    # CircuitBreaker.should_continue (cns/services/tool_loop.py); matched here
                    # and in the blank-response guard, never by tool-budget finalization.
                    if "failed on repeated attempt" in event.reason:
                        stream_callback({
                            "type": "model_error",
                            "reason": event.reason
                        })
                elif isinstance(event, ProviderNoticeEvent):
                    # Retry/fallback status from the provider boundary: rendered
                    # as a transient status frame, never persisted as content.
                    stream_callback({
                        "type": "provider_notice",
                        "message": event.message,
                        "attempt": event.attempt,
                        "retry_in_seconds": event.retry_in_seconds,
                        "using_fallback": event.using_fallback,
                    })
                elif isinstance(event, FileArtifactEvent):
                    size = event.size_bytes
                    if size < 1024:
                        size_str = f"{size} B"
                    elif size < 1024 * 1024:
                        size_str = f"{size / 1024:.1f} KB"
                    else:
                        size_str = f"{size / (1024 * 1024):.1f} MB"

                    safe_display = event.filename.replace('[', '\\[').replace(']', '\\]')
                    download_link = f"\n\n\ud83d\udcce **[{safe_display}](/v1/api/files/{event.file_id})** ({size_str})\n\n"

                    synthetic_text = download_link

            if synthetic_text is not None:
                synthetic_entry_id = acc.append_text(synthetic_text)
                if stream and stream_callback:
                    stream_callback({
                        "type": "text",
                        "entry_id": str(synthetic_entry_id),
                        "content": synthetic_text,
                    })
            acc.events.append(event)

            # CompleteEvent is terminal for this orchestrator stream;
            # ModelStepCompletedEvent is not.
            if isinstance(event, ModelStepCompletedEvent):
                acc.tool_call_results.append(event.response)
                acc.finish_step(event.response)
            elif isinstance(event, CompleteEvent):
                acc.raw_response = event.response
                acc.thinking_content = self.llm_provider.extract_thinking_content(event.response)
                acc.finish_step(event.response)

            if isinstance(event, (ModelStepCompletedEvent, CompleteEvent)):
                if event.response.container_id:
                    valkey_key = f"container:{continuum_id}"
                    valkey.setex(valkey_key, 3600, event.response.container_id)
                    logger.info(f"📦 Stored container ID in Valkey: {event.response.container_id}")

                if event.response.usage:
                    usage = event.response.usage
                    if isinstance(event, ModelStepCompletedEvent):
                        # Intermediate step: usage is this step's own bill.
                        intermediate_prompt_tokens += usage.total_input_tokens
                        self._last_turn_prompt_tokens[continuum_id] = usage.total_input_tokens
                    else:
                        # Terminal event: usage is accumulated across every
                        # step of the turn. The compaction baseline must
                        # measure the turn's context size, so store the final
                        # step's prompt size (last-value), not the sum.
                        self._last_turn_prompt_tokens[continuum_id] = (
                            usage.total_input_tokens - intermediate_prompt_tokens
                        )
                    cache_created = usage.cache_creation_input_tokens
                    cache_read = usage.cache_read_input_tokens
                    if cache_created > 0:
                        logger.info(f"Cache created: {cache_created} tokens")
                    if cache_read > 0:
                        logger.debug(f"Cache read: {cache_read} tokens")

    def _ensure_voice_mode_skill(self, user_message: str | list[dict[str, object]]) -> None:
        """Audio-origin turns get the voice-mode skill auto-activated (once per
        segment) so brevity / TTS hygiene / screen-mirrors-speech rules are in the
        context before the model replies, without relying on the model to invoke it."""
        text = user_message if isinstance(user_message, str) else ""
        if "<mira:sent_via_audio>" not in text:
            return
        trinket = self.working_memory.get_trinket("ActiveSkillsTrinket")
        if trinket is None:
            return
        user_id = get_current_user_id()
        if trinket.is_active(user_id, "voice-mode"):
            return
        try:
            record, body = load_skill(user_id, "voice-mode")
        except SkillNotFoundError:
            logger.warning("voice-mode skill not found; cannot auto-activate for audio turn")
            return
        trinket.activate(user_id, record.name, body)
        logger.info("Auto-activated voice-mode skill for audio turn (user=%s)", user_id)

    def process_message(
        self,
        continuum: Continuum,
        user_message: str | list[dict[str, object]],
        system_prompt: str,
        stream: bool = False,
        stream_callback: Callable[[dict[str, object]], None] | None = None,
        unit_of_work: UnitOfWork | None = None,
        storage_content: str | list[dict[str, object]] | None = None,
        segment_turn_number: int = 1,
        message_id: UUID | None = None,
        turn_id: UUID | None = None,
        user_metadata_extra: MessageMetadata | None = None,
    ) -> tuple[Continuum, str, TurnMetadata]:
        """
        Process user message through complete continuum flow.

        Args:
            continuum: Current continuum state
            user_message: User's input message (string or multimodal content array).
                         For images, this should be the inference tier (1200px).
            system_prompt: Base system prompt
            stream: Whether to stream response
            stream_callback: Callback for streaming chunks
            unit_of_work: Optional UnitOfWork for batching persistence operations
            storage_content: Content for persistence (optional). For images, this should
                           be the storage tier (512px WebP). If not provided, user_message
                           is used for persistence.
            segment_turn_number: Turn number within current segment (1-indexed).
                               Incremented at API entry point for real user messages.
            message_id: Client-supplied identity for the accepted user message,
                        so the browser's optimistic id reconciles with the row.
            turn_id: Transport-assigned identity for this turn, stamped on every
                     durable message so frames and rows correlate.
            user_metadata_extra: Extra metadata merged into the persisted user
                        message (e.g. the heartbeat marker). Callers other than
                        the heartbeat service leave it unset.

        Returns:
            Tuple of (updated_continuum, final_response, metadata)
        """
        metadata: TurnMetadata = {}
        active_turn_id = turn_id or uuid4()
        segment_id = get_current_segment_id()
        if segment_id is None:
            raise RuntimeError("Message processing requires an active segment ID")
        if unit_of_work is None:
            raise ValueError("Unit of Work is required for message persistence")
        from cns.services.follow_up_service import cancel_follow_up
        cancel_follow_up(get_current_user_id())

        self._ensure_voice_mode_skill(user_message)

        user_metadata: MessageMetadata = {
            "turn_id": str(active_turn_id),
            "segment_id": segment_id,
        }
        if user_metadata_extra:
            user_metadata.update(user_metadata_extra)

        user_msg_obj, user_events = continuum.add_user_message(
            user_message,
            message_id=message_id,
            metadata=user_metadata,
        )
        self._publish_events(user_events)

        # Stage the accepted user message before any model work, so a later
        # failure still commits what the user was told was received.
        if isinstance(user_msg_obj.content, list):
            has_image = any(item.get('type') == 'image' for item in user_msg_obj.content)
            if has_image and storage_content is None:
                raise ValueError(
                    "storage_content is required when user_message contains images. "
                    "Callers must provide the 512px WebP storage tier for image persistence."
                )
        persist_content = storage_content if storage_content is not None else user_msg_obj.content
        from cns.core.message import Message
        persist_user_msg = Message(
            content=persist_content,
            role=user_msg_obj.role,
            id=user_msg_obj.id,
            created_at=user_msg_obj.created_at,
            metadata=user_msg_obj.metadata,
        )
        unit_of_work.add_messages(persist_user_msg)
        # Commit it now, not at turn end. A crash or a database failure mid-turn
        # used to erase the user's message with no server-side record; the
        # assistant rows still commit as one batch at turn end, so a dead turn
        # leaves an unanswered user message that history shows and the user can
        # resend. The request's consecutive-user-turn merge
        # (live_context_compaction_service._coalesce_adjacent_user_turns) is
        # what keeps that orphan from wedging every later turn on providers
        # that reject two user turns in a row.
        unit_of_work.commit()

        text_for_context = user_message
        if isinstance(user_message, list):
            text_parts = [item['text'] for item in user_message if item.get('type') == 'text']
            text_for_context = ' '.join(text_parts) if text_parts else 'Image uploaded'

        # Cancellation is intent-based: a halt the user sent or a disconnect
        # the user caused must end this turn as a stopped turn (partial
        # assistant response retained, staged user message committed, no
        # TurnCompletedEvent) no matter which phase it interrupts. Every
        # phase that can observe the cancel signal — memory surfacing (its
        # subcortical LLM call) and the stream/tool loop below — sits inside
        # one GenerationCancelled handler, so cancellation converts to
        # stopped-turn semantics here instead of escaping to the transport
        # as a turn_error. `mem` starts as the empty surfacing result — the
        # same shape the subcortical fast path returns — so post-loop
        # persistence stays well-defined when cancellation lands before
        # surfacing completes.
        mem = MemorySurfacingResult(
            surfaced_memories=[],
            pinned_ids=set(),
            mode="none",
        )
        acc = TurnAccumulator()
        continuum_id = str(continuum.id)
        stopped = False
        stop_reason: str | None = None
        try:
            previous_memories = self._get_previous_memories()
            mem = self._surface_memories(continuum, text_for_context, previous_memories)

            from cns.core.events import UpdateTrinketEvent
            self.event_bus.publish(UpdateTrinketEvent.create(
                continuum_id=str(continuum.id),
                target_trinket="ProactiveMemoryTrinket",
                context={"memories": mem.surfaced_memories}
            ))

            # Chat runs on the fixed `primary` route. 2.0 removed the per-user
            # conversation tier, so there is no preference to resolve here.
            from utils.user_context import get_model_config

            llm_kwargs: LLMKwargs = {"model_config": "primary"}
            primary_config = get_model_config("primary")
            show_thinking_stream = not (
                primary_config.dialect_name != "anthropic"
                and not config.api.show_openai_compat_thinking
            )

            try:
                from clients.valkey_client import get_valkey_client

                valkey = get_valkey_client()
                override_value = valkey.get(f"effort_override:{get_current_user_id()}")
                if override_value is not None:
                    effort_str = (
                        override_value.decode()
                        if isinstance(override_value, bytes)
                        else override_value
                    )
                    llm_kwargs["effort"] = effort_str
                    logger.info(f"Effort override active: {effort_str}")
            except Exception:
                # The override is optional — a Valkey outage must not stop the turn.
                logger.warning("effort override read failed; proceeding without it", exc_info=True)

            def compose_messages() -> list[dict[str, object]]:
                return self._compose_llm_messages(continuum, system_prompt)

            complete_messages = compose_messages()
            messages_for_llm = complete_messages

            continuum_id_str = str(continuum.id)
            last_prompt_tokens = self._last_turn_prompt_tokens.get(continuum_id_str)
            self._maybe_prefetch_context_compaction(
                continuum_id=continuum_id_str,
                prompt_tokens=last_prompt_tokens,
            )

            overflow_attempt = 0
            deep_fallback_active = False

            def compose_messages_for_tool_loop() -> list[dict[str, object]]:
                base_messages = compose_messages()
                if deep_fallback_active:
                    return self._apply_deep_context_overflow_fallback(base_messages)
                return base_messages

            while True:
                try:
                    self._consume_stream(
                        self._stream_model_tool_loop(
                            base_messages=messages_for_llm,
                            compose_messages=compose_messages_for_tool_loop,
                            llm_kwargs=llm_kwargs,
                        ),
                        acc, continuum_id, stream, stream_callback, show_thinking_stream,
                    )
                    break

                except ContextOverflowError as e:
                    overflow_attempt += 1
                    logger.warning(
                        "Context overflow from API: %s (attempt %d)",
                        e,
                        overflow_attempt,
                    )
                    if overflow_attempt == 1:
                        deep_fallback_active = True
                        if stream and stream_callback:
                            stream_callback({"type": "context_reset"})
                        messages_for_llm = self._apply_deep_context_overflow_fallback(messages_for_llm)
                        acc.reset()
                        continue

                    if stream and stream_callback:
                        stream_callback({"type": "context_reset"})
                    acc.reset()
                    fallback = "collapse the segment, please. incremental compaction failed"
                    fallback_entry_id = acc.append_text(fallback)
                    acc.finish_text_step()
                    metadata["model_error"] = True
                    metadata["model_error_reason"] = "incremental_compaction_failed"
                    if stream and stream_callback:
                        stream_callback({
                            "type": "text",
                            "entry_id": str(fallback_entry_id),
                            "content": fallback,
                        })
                    break
        except GenerationCancelled:
            stopped = True
            stop_reason = get_cancel_reason()
            acc.finish_partial_step()
            metadata["stopped"] = True
            metadata["stop_reason"] = stop_reason
            logger.warning(
                "Turn stopped by %s: turn_id=%s continuum_id=%s "
                "segment_id=%s - turn cancelled before completion; partial "
                "assistant response retained; staged user message committed; "
                "no TurnCompletedEvent published",
                stop_reason, active_turn_id, continuum_id, segment_id,
            )

        # Normalise every provider step the same way so each step's persisted
        # text matches the text streamed under its own entry_id. The retired
        # synthetic tool-usage marker accumulated in durable history and
        # polluted the context it was meant to inform.
        parsed_tags = self.tag_parser.parse_response(acc.response_text, preserve_tags=['my_emotion'])
        for step in acc.assistant_steps:
            step.text = self.tag_parser.parse_response(
                step.text,
                preserve_tags=['my_emotion'],
            )['clean_text']
        clean_response_text = parsed_tags['clean_text']

        if parsed_tags.get('checkin_response'):
            self._process_checkin_response(parsed_tags['checkin_response'])

        logger.debug(f"Emotion extracted: {parsed_tags.get('emotion')}")
        logger.debug(f"Emotion tag in clean_text: {'<mira:my_emotion>' in clean_response_text}")

        model_tool_error = next(
            (e for e in acc.events if isinstance(e, CircuitBreakerEvent)
             and "failed on repeated attempt" in e.reason),
            None
        )
        if model_tool_error and (not clean_response_text or not clean_response_text.strip()):
            logger.warning(f"Model returned blank after tool error: {model_tool_error.reason}")
            clean_response_text = (
                "I encountered an issue with this request. The AI model made an invalid "
                "tool call that couldn't be corrected. This is a limitation of the model, "
                "not MIRA. Please try rephrasing your request."
            )
            if acc.assistant_steps:
                acc.assistant_steps[-1].text = clean_response_text
            else:
                acc.assistant_steps.append(AssistantStep(text=clean_response_text))
            metadata["model_error"] = True
            metadata["model_error_reason"] = str(model_tool_error.reason)

        # A halted turn may end with only partial text — that is not a blank response.
        if not stopped and (not clean_response_text or not clean_response_text.strip()):
            logger.error("Attempted to save blank assistant response - rejecting")
            raise ValueError("Assistant response cannot be blank or empty. This may indicate an API error.")

        assistant_metadata = {
            "referenced_memories": acc.touch_resolved_uuids,
            "surfaced_memories": [m['id'] for m in mem.surfaced_memories],
            "pinned_memory_ids": list(mem.pinned_ids),
            "memory_surfacing_mode": mem.mode,
        }

        if acc.tools_used:
            assistant_metadata["has_tool_calls"] = True
            assistant_metadata["tools_used"] = acc.tools_used

        if parsed_tags.get('emotion'):
            assistant_metadata["emotion"] = parsed_tags['emotion']

        if acc.thinking_content:
            assistant_metadata["thinking"] = acc.thinking_content

        if acc.raw_response:
            assistant_metadata["provider_stop_reason"] = acc.raw_response.stop_reason

        if metadata.get("model_error"):
            assistant_metadata["model_error"] = True
            assistant_metadata["model_error_reason"] = metadata["model_error_reason"]

        final_response = clean_response_text

        metadata["tools_used"] = acc.tools_used
        metadata["referenced_memories"] = acc.touch_resolved_uuids
        metadata["surfaced_memories"] = [m['id'] for m in mem.surfaced_memories]
        metadata["pinned_memory_ids"] = list(mem.pinned_ids)
        metadata["memory_surfacing_mode"] = mem.mode

        if parsed_tags.get('emotion'):
            metadata["emotion"] = parsed_tags['emotion']

        if acc.thinking_content:
            metadata["thinking"] = acc.thinking_content

        turn_messages = self._build_turn_messages(
            acc,
            assistant_metadata,
            turn_id=active_turn_id,
            segment_id=segment_id,
            base_time=user_msg_obj.created_at,
            stop_reason=stop_reason,
        )
        continuum.add_tool_history(turn_messages)
        unit_of_work.add_messages(*turn_messages)
        unit_of_work.mark_metadata_updated()

        # A stopped turn ends without a completed-turn event: subscribers
        # must not observe a halted turn as completed.
        if not stopped:
            # Warm the provider cache before registering successful-completion
            # callbacks. A warm failure must not publish TurnCompletedEvent.
            if self.subcortical_layer is not None:
                self.subcortical_layer.warm_cache(continuum, mem.surfaced_memories)

            # Turn numbering counts user-role rows only: tool and assistant rows
            # must not inflate it.
            user_message_count = sum(
                1 for m in continuum.messages
                if m.role == "user"
            )
            turn_number = user_message_count
            completed_event = TurnCompletedEvent.create(
                continuum_id=continuum_id,
                turn_number=turn_number,
                segment_turn_number=segment_turn_number,
                continuum=continuum,
            )
            unit_of_work.add_post_commit_callback(
                lambda event=completed_event: self._publish_events([event])
            )

        return continuum, final_response, metadata

    def _handle_system_prompt_composed(self, event: ContinuumEvent) -> None:
        """Handle system prompt composed event."""
        from cns.core.events import SystemPromptComposedEvent
        assert isinstance(event, SystemPromptComposedEvent)
        self._cached_content = event.cached_content
        self._non_cached_content = event.non_cached_content
        self._post_history_items = event.post_history_items
        self._notification_center = event.notification_center
        logger.debug(
            f"Received system prompt: cached {len(event.cached_content)} chars, "
            f"non-cached {len(event.non_cached_content)} chars, "
            f"{len(event.post_history_items)} post-history items, "
            f"notification center {len(event.notification_center)} chars"
        )


    def _publish_events(self, events: list[ContinuumEvent]):
        """Publish events to event bus."""
        for event in events:
            self.event_bus.publish(event)

    def _get_previous_memories(self) -> list[MemoryDict]:
        """
        Get previously surfaced memories from the trinket cache.

        Returns:
            List of memory dicts from the previous turn, or empty list if none
        """
        trinket = self.working_memory.get_trinket('ProactiveMemoryTrinket')
        if trinket and hasattr(trinket, 'get_cached_memories'):
            return trinket.get_cached_memories()
        return []

    def _surface_memories(
        self,
        continuum: Continuum,
        text_for_context: str,
        previous_memories: list[MemoryDict],
    ) -> MemorySurfacingResult:
        """
        Surface memories for this turn: LLM analysis, or lite text-only retrieval.

        Three entries converge on one retrieval tail. The normal path runs the
        subcortical analysis and retrieves on its expanded query. The flag-off
        path (no layer constructed) and the failed-analysis path both retrieve
        lite on the current message instead: BM25 text search plus graph
        traversal, no embeddings and no LLM call. The lite mode and the mid-turn
        fallback are the same code, differing only in mode string and log
        severity. Infrastructure failures propagate from every entry: the
        fallback triggers on SubcorticalAnalysisError and the absent layer, never
        on a dead endpoint.

        Args:
            continuum: Current continuum state (passed to subcortical layer)
            text_for_context: Text content for query expansion
            previous_memories: Memories from the previous turn's trinket cache

        Returns:
            MemorySurfacingResult with surfaced_memories, pinned_ids, and mode
        """
        if self.subcortical_layer is None:
            return self._surface_best_effort(
                continuum, text_for_context, previous_memories, mode="lite"
            )

        try:
            subcortical_result = self.subcortical_layer.generate(
                continuum,
                text_for_context,
                previous_memories=previous_memories
            )
        except SubcorticalAnalysisError as error:
            logger.warning(
                "Subcortical analysis unusable (%s); falling back to best-effort retrieval",
                error,
            )
            return self._surface_best_effort(
                continuum, text_for_context, previous_memories, mode="degraded"
            )

        # The retention union's one home: the model's own picks plus every
        # memory ID the recent conversation cites, harvested by
        # recent_turns_plain over raw assistant content.
        _, cited_ids = recent_turns_plain(continuum)
        pinned_ids = subcortical_result.pinned_memory_ids | cited_ids
        pinned_memories = self._apply_retention(previous_memories, pinned_ids)

        surfaced_memories = self._retrieve_fresh_and_merge(
            continuum, subcortical_result.query_expansion, pinned_memories,
            extracted_entities=subcortical_result.entities,
        )

        return MemorySurfacingResult(
            surfaced_memories=surfaced_memories,
            pinned_ids=pinned_ids,
            mode="normal",
        )

    def _surface_best_effort(
        self,
        continuum: Continuum,
        text_for_context: str,
        previous_memories: list[MemoryDict],
        *,
        mode: str,
    ) -> MemorySurfacingResult:
        """
        Retrieve lite on the current message: the flag-off and fallback path.

        No LLM call, no embeddings, no rewritten query, no entity hub discovery:
        BM25 text search on the current message, then the same graph traversal,
        merging, and capping the normal path uses. The query is the current
        message alone, not the recent turns composed with it: plainto_tsquery
        ANDs every term, so a multi-turn query requires words from every turn
        and matches nothing. The recent turns feed only the cited-ID retention
        harvest. A memory not cited must re-earn its place by lexical match.
        """
        _, cited_ids = recent_turns_plain(continuum, max_pairs=CONTEXT_PAIRS)
        query_text = text_for_context
        pinned_memories = self._apply_retention(previous_memories, cited_ids)

        if mode == "lite":
            logger.debug("Memory surfacing: lite (text-only retrieval, subcortical flag off)")

        surfaced_memories = self._retrieve_fresh_and_merge(
            continuum, query_text, pinned_memories, extracted_entities=None, lite=True
        )

        return MemorySurfacingResult(
            surfaced_memories=surfaced_memories,
            pinned_ids=cited_ids,
            mode=mode,
        )

    def _retrieve_fresh_and_merge(
        self,
        continuum: Continuum,
        query_text: str,
        pinned_memories: list[MemoryDict],
        *,
        extracted_entities: list[str] | None,
        lite: bool = False,
    ) -> list[SurfacedMemory]:
        """
        The one retrieval tail both surfacing paths share.

        Cap arithmetic lives here and nowhere else: the pinned hard cap, the
        sliding fresh budget, and the surfaced cap apply identically to the
        normal path and the lite path, so a cap change cannot fork between
        modes. Only candidate generation forks: lite runs one BM25 text search
        with no embeddings and no assistant search; the normal path embeds the
        query and assistant text and runs the hybrid plus assistant searches.
        Failures here propagate: a dead embeddings provider or a failed search
        kills the turn from either entry.
        """
        max_pinned = MAX_PINNED_MEMORIES
        max_surfaced = MAX_SURFACED_MEMORIES
        min_fresh = MIN_FRESH_MEMORIES

        if len(pinned_memories) > max_pinned:
            pinned_memories = sorted(
                pinned_memories,
                key=lambda m: m.get('importance_score', 0.5),
                reverse=True,
            )[:max_pinned]
            logger.info(f"Hard cap: truncated pinned to {max_pinned}")

        fresh_limit = max(min_fresh, max_surfaced - len(pinned_memories))

        if lite:
            fresh_memories = self.memory_relevance_service.get_relevant_memories_text(
                query_text=query_text,
                limit=fresh_limit,
            )
        else:
            assistant_text = self._format_assistant_messages(continuum, NUM_ASSISTANT_MESSAGES)

            expansion_embedding, assistant_embedding = self._compute_embeddings_parallel(
                query_text, assistant_text
            )

            fresh_memories = self.memory_relevance_service.get_relevant_memories(
                query_expansion=query_text,
                expansion_embedding=expansion_embedding,
                limit=fresh_limit,
                extracted_entities=extracted_entities
            )

            assistant_memories: list[MemoryDict] = []
            if assistant_text and assistant_embedding is not None:
                assistant_memories = self.memory_relevance_service.get_relevant_memories(
                    query_expansion=assistant_text,
                    expansion_embedding=assistant_embedding,
                    limit=MAX_ASSISTANT_MEMORIES,
                    extracted_entities=None
                )
                assistant_memories = [
                    m for m in assistant_memories
                    if m.get('similarity_score', 0) >= ASSISTANT_SIMILARITY_THRESHOLD
                ]
                if assistant_memories:
                    logger.debug(
                        f"Assistant surfacing: {len(assistant_memories)} passed "
                        f"threshold ({ASSISTANT_SIMILARITY_THRESHOLD})"
                    )
                    fresh_memories = self._merge_assistant_memories(fresh_memories, assistant_memories)

        surfaced_memories = self._merge_memories(pinned_memories, fresh_memories)

        # Hard cap on memories shown to the model/frontend this turn. The merge
        # above is positional (pinned-first, then fresh by effective score), so
        # this slice keeps the most relevant: retained pinned fill first, fresh
        # fills the remaining slots. This also bounds next-turn's retention cache.
        if len(surfaced_memories) > max_surfaced:
            surfaced_memories = surfaced_memories[:max_surfaced]

        logger.info(
            f"Memory surfacing: {len(pinned_memories)} pinned + "
            f"{len(fresh_memories)} fresh = {len(surfaced_memories)} shown "
            f"(cap {max_surfaced})"
        )
        return surfaced_memories

    def _apply_retention(
        self,
        previous_memories: list[MemoryDict],
        pinned_ids: set[str]
    ) -> list[MemoryDict]:
        """
        Filter previous memories to keep only those marked for retention.

        Matches by 8-char ID prefix since the LLM outputs shortened IDs.

        Args:
            previous_memories: All memories from previous turn
            pinned_ids: Set of 8-char memory IDs marked [x] by the LLM

        Returns:
            List of memories that should be pinned (retained)
        """
        if not previous_memories or not pinned_ids:
            return []

        pinned = []
        for memory in previous_memories:
            memory_id = memory.get('id', '')
            if memory_id and any(match_memory_id(memory_id, pid) for pid in pinned_ids):
                pinned.append(memory)

        logger.debug(
            f"Retention: {len(pinned)}/{len(previous_memories)} memories retained"
        )
        return pinned

    def _merge_memories(
        self,
        pinned_memories: list[MemoryDict],
        fresh_memories: list[MemoryDict]
    ) -> list[MemoryDict]:
        """
        Merge pinned and fresh memories, deduplicating by ID.

        Pinned memories appear first and take precedence.

        Args:
            pinned_memories: Memories retained from previous turn
            fresh_memories: Newly retrieved memories

        Returns:
            Merged list with pinned first, then fresh (no duplicates)
        """
        merged = list(pinned_memories)
        seen_ids = {m.get('id') for m in pinned_memories if m.get('id')}

        for memory in fresh_memories:
            memory_id = memory.get('id')
            if memory_id and memory_id not in seen_ids:
                merged.append(memory)
                seen_ids.add(memory_id)

        return merged

    def _compute_embeddings_parallel(
        self,
        query_expansion: str,
        assistant_text: str,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Compute embeddings for query expansion and assistant messages in parallel.

        Returns:
            Tuple of (expansion_embedding, assistant_embedding). Either may be None
            if the corresponding text is empty.
        """
        if not assistant_text:
            expansion_embedding = self.embeddings_provider.encode_realtime(query_expansion)
            return expansion_embedding, None

        # Both encodes run concurrently, so each gets the provider's full
        # single-encode bound. shutdown(wait=False) keeps a timed-out encode
        # from holding the turn at executor exit.
        wait_seconds = self.embeddings_provider.max_encode_seconds
        executor = ThreadPoolExecutor(max_workers=config.worker_pools.orchestrator_encode_workers)
        try:
            ctx_expansion = copy_context()
            ctx_assistant = copy_context()
            expansion_future = executor.submit(
                ctx_expansion.run,
                lambda: self.embeddings_provider.encode_realtime(query_expansion)
            )
            assistant_future = executor.submit(
                ctx_assistant.run,
                lambda: self.embeddings_provider.encode_realtime(assistant_text)
            )
            try:
                expansion_embedding = expansion_future.result(timeout=wait_seconds)
                assistant_embedding = assistant_future.result(timeout=wait_seconds)
            except TimeoutError as e:
                raise TimeoutError(
                    f"Memory-surfacing embeddings exceeded the {wait_seconds}s bound of "
                    f"{type(self.embeddings_provider).__name__}"
                ) from e
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        return expansion_embedding, assistant_embedding

    def _merge_assistant_memories(
        self,
        fresh_memories: list[MemoryDict],
        assistant_memories: list[MemoryDict],
    ) -> list[MemoryDict]:
        """
        Merge assistant memories into fresh memories with union deduplication.

        Assistant memories that aren't already in fresh are appended, then the
        combined list is sorted by similarity score descending.

        Args:
            fresh_memories: Primary retrieved memories
            assistant_memories: Secondary memories from assistant text search (pre-filtered)

        Returns:
            Merged list sorted by similarity score
        """
        if not assistant_memories:
            return fresh_memories

        merged = list(fresh_memories)
        seen_ids = {m.get('id') for m in fresh_memories if m.get('id')}

        assistant_added = 0
        for memory in assistant_memories:
            memory_id = memory.get('id')
            if memory_id and memory_id not in seen_ids:
                merged.append(memory)
                seen_ids.add(memory_id)
                assistant_added += 1

        # Hub-discovered memories carry similarity_score None (lt_memory/hub_discovery.py ranks by _hub_similarity).
        merged.sort(key=lambda m: m.get('similarity_score') or 0.0, reverse=True)

        if assistant_added > 0:
            logger.info(f"Assistant memories added to surfacing: {assistant_added}")

        return merged

    def _format_assistant_messages(self, continuum: Continuum, limit: int = 2) -> str:
        """Extract and concatenate last N assistant messages."""
        assistant_messages = [m for m in continuum.messages if m.role == "assistant"]
        recent = assistant_messages[-limit:] if len(assistant_messages) >= limit else assistant_messages
        return " ".join(
            m.content if isinstance(m.content, str) else ""
            for m in recent
        )


    def _invalidate_on_segment_collapse(self, event: "ContinuumEvent") -> None:
        """Drop the prompt-size baseline and the segment's compaction report on segment collapse."""
        self._last_turn_prompt_tokens.pop(event.continuum_id, None)
        self.live_context_compaction_service.clear_report(event.user_id)

    def _maybe_prefetch_context_compaction(
        self,
        *,
        continuum_id: str,
        prompt_tokens: int | None,
    ) -> None:
        """Schedule a background compaction when the previous turn's full prompt size reached the trigger."""
        if prompt_tokens is None:
            return
        try:
            if not self.live_context_compaction_service.should_schedule(prompt_tokens):
                return
            scheduled = self.live_context_compaction_service.schedule(continuum_id)
            if scheduled:
                logger.info(
                    "Scheduled live context compaction: prompt_tokens=%d trigger=%d",
                    prompt_tokens,
                    config.api.compaction_trigger_tokens,
                )
        except Exception:
            logger.error("Live context compaction scheduling failed", exc_info=True)

    def _apply_deep_context_overflow_fallback(
        self,
        messages: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        """
        Aggressively shrink an already composed provider request after overflow.

        System and assistant prefix text scaffolding are preserved. Tool calls
        and role=tool results are tombstoned everywhere to avoid orphaned
        provider-structural messages.
        """
        recent_user_indices = [
            i for i, m in enumerate(messages)
            if m.get("role") == "user"
        ][-CONTEXT_OVERFLOW_RECENT_USER_TURNS:]
        recent_start = recent_user_indices[0] if recent_user_indices else len(messages)

        shaped: list[dict[str, object]] = []
        for index, message in enumerate(messages):
            if message.get("role") == "tool":
                continue

            keep_text_intact = (
                message.get("role") == "system"
                or message.get("_is_scaffold")
                or index >= recent_start
            )
            shaped_message = self._shape_message_for_context_overflow(
                message,
                keep_text_intact=keep_text_intact,
            )
            shaped.append(shaped_message)

        logger.info(
            "Applied deep context overflow fallback: before=%d after=%d recent_user_turns=%d",
            len(messages),
            len(shaped),
            len(recent_user_indices),
        )
        return shaped

    def _shape_message_for_context_overflow(
        self,
        message: dict[str, object],
        *,
        keep_text_intact: bool,
    ) -> dict[str, object]:
        shaped = dict(message)
        shaped.pop("_is_scaffold", None)
        shaped.pop("thinking_signatures", None)
        shaped.pop("reasoning_details", None)

        content = message.get("content")
        if isinstance(content, str):
            shaped_content = (
                content
                if keep_text_intact
                else self._truncate_fallback_text(content)
            )
            shaped["content"] = shaped_content
            return shaped

        if not isinstance(content, list):
            shaped["content"] = str(content)
            return shaped

        new_blocks: list[dict[str, object]] = []
        removed_tool_calls = 0
        omitted_non_text = 0

        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "tool_call":
                removed_tool_calls += 1
                continue
            if block_type in {"text", "reasoning"}:
                new_block = dict(block)
                text = str(new_block.get("text", ""))
                if not keep_text_intact:
                    text = self._truncate_fallback_text(text)
                new_block["text"] = text
                new_blocks.append(new_block)
                continue
            if keep_text_intact:
                new_blocks.append(dict(block))
            else:
                omitted_non_text += 1

        if removed_tool_calls:
            new_blocks.append({
                "type": "text",
                "text": (
                    f"[Omitted {removed_tool_calls} prior tool call(s) during "
                    "context overflow fallback.]"
                ),
            })
            shaped.pop("has_tool_calls", None)
        if omitted_non_text:
            new_blocks.append({
                "type": "text",
                "text": (
                    f"[Omitted {omitted_non_text} older non-text content block(s) "
                    "during context overflow fallback.]"
                ),
            })

        if not new_blocks:
            new_blocks.append({
                "type": "text",
                "text": "[Omitted prior non-text content during context overflow fallback.]",
            })

        shaped["content"] = new_blocks
        return shaped

    def _truncate_fallback_text(self, text: str) -> str:
        if len(text) <= CONTEXT_OVERFLOW_FALLBACK_TEXT_LIMIT:
            return text
        return (
            text[:CONTEXT_OVERFLOW_FALLBACK_TEXT_LIMIT]
            + "\n[Truncated older text during context overflow fallback.]"
        )

    def _process_checkin_response(self, checkin_response: str) -> None:
        """
        Store check-in feedback and invalidate the LoRA trinket cache.

        Non-fatal: logs errors but doesn't fail the conversation turn.

        Args:
            checkin_response: Extracted feedback text from <mira:checkin_response> tag
        """
        try:
            from cns.infrastructure.feedback_tracker import FeedbackTracker
            from utils.user_context import get_current_user_id
            from clients.valkey_client import get_valkey_client
            from working_memory.trinkets.base import TRINKET_KEY_PREFIX

            user_id = get_current_user_id()
            tracker = FeedbackTracker()
            tracker.acknowledge_checkin(user_id, checkin_response)

            # Invalidate LoRA trinket cache so next turn omits <behavioral_checkin>
            valkey = get_valkey_client()
            valkey.hdel_with_retry(f"{TRINKET_KEY_PREFIX}:{user_id}", "behavioral_directives")

            logger.info("Check-in response processed for user %s", user_id)
        except Exception as e:
            logger.error("Failed to process check-in response: %s", e, exc_info=True)


_orchestrator_instance = None


def initialize_orchestrator(orchestrator_instance: ContinuumOrchestrator) -> None:
    """
    Initialize the global orchestrator instance.
    
    This should be called once during application startup after creating
    the orchestrator with all its dependencies.
    
    Args:
        orchestrator_instance: The configured ConversationOrchestrator instance
    """
    global _orchestrator_instance
    if _orchestrator_instance is not None:
        logger.warning("Orchestrator already initialized, replacing existing instance")
    _orchestrator_instance = orchestrator_instance
    logger.info("Global orchestrator instance initialized")


def get_orchestrator() -> ContinuumOrchestrator:
    """
    Get the global orchestrator instance.
    
    Returns:
        The singleton ConversationOrchestrator instance
        
    Raises:
        RuntimeError: If orchestrator has not been initialized
    """
    if _orchestrator_instance is None:
        raise RuntimeError(
            "Orchestrator not initialized. Ensure initialize_orchestrator() "
            "is called during application startup."
        )
    return _orchestrator_instance
