"""
The working-memory coordinator: the event-driven compose round-trip.

`__init__` subscribes four bus handlers. A `ComposeSystemPromptEvent` enters
`_handle_compose_prompt`, which personalizes the base prompt, clears the
composer, publishes one `UpdateTrinketEvent` per registered trinket, then
composes the accumulated sections and publishes `SystemPromptComposedEvent`.
Each update is routed by `_handle_update_trinket` to the trinket named by
`target_trinket`; the trinket answers with a `TrinketContentEvent`, which
`_handle_trinket_content` adds to the composer. The whole compose path runs
synchronously on the publisher's thread under the module-level
`_compose_lock` — a re-entrant lock, because that thread takes it again inside
each nested handler. A section arriving after `compose()` has run misses this
prompt.

`_handle_update_trinket` catches every trinket exception, logs it, and
returns: one failing trinket loses its section for that compose while the turn
still runs. `publish_trinket_update` is the externally callable refresh path,
and it is a logged no-op until the user's first compose records a continuum
id. `get_trinket_state` and `get_all_trinket_states` read the
`trinkets:{user_id}` hash back; a field holding invalid JSON is logged and
reported as absent, which the API layer turns into a not-found.

`_flush_stateful_trinkets` runs on `SegmentCollapsedEvent` and clears three
stores per `StatefulTrinket` in a fixed order — `_clear_all_state()`, then
`clear_user_turn(user_id)`, then `_clear_from_valkey()` — then calls
`invalidate_portrait(user_id)`. A skipped in-memory clear renders prior-segment
items into the next segment; a skipped Valkey clear leaves pre-collapse content
served to the API reads. `invalidate_trinket` reaches a trinket's Valkey cache
for another user by swapping the user contextvar to that user, calling
`_clear_from_valkey()`, and restoring the previous value in a `finally` — the
only path in this module that rewrites the contextvar.
"""
import json
import logging
from threading import RLock
from typing import Any, Dict, TYPE_CHECKING

from clients.valkey_client import get_valkey_client
from utils.user_context import get_current_user_id, get_user_preferences, set_current_user_id
from utils.timezone_utils import utc_now, format_utc_iso, format_relationship_duration
from .composer import SystemPromptComposer
from .trinkets.base import EventAwareTrinket, TRINKET_KEY_PREFIX, StatefulTrinket
from .types import AllTrinketStates, TrinketState

if TYPE_CHECKING:
    from cns.core.events import (
        ComposeSystemPromptEvent,
        SegmentCollapsedEvent,
        TrinketContentEvent,
        UpdateTrinketEvent,
    )
    from cns.integration.event_bus import EventBus

logger = logging.getLogger(__name__)

# Compose mutates per-user state on process-global singletons (orchestrator
# composed-prompt fields, shared composer) across a synchronous event round-trip;
# RLock because the same thread re-enters via synchronous event handlers.
_compose_lock = RLock()


class WorkingMemory:
    """
    Event-driven working memory coordinator.
    
    This class orchestrates the system prompt composition by:
    1. Managing trinket registrations
    2. Routing UpdateTrinketEvent to specific trinkets
    3. Collecting trinket content via TrinketContentEvent
    4. Composing and publishing the final system prompt
    
    All operations are synchronous to maintain simplicity.
    """
    
    def __init__(self, event_bus: 'EventBus'):
        """
        Initialize working memory with event bus connection.

        Args:
            event_bus: CNS event bus for subscribing and publishing
        """
        self.event_bus = event_bus
        self.composer = SystemPromptComposer()
        self._trinkets: Dict[str, EventAwareTrinket] = {}
        self._current_continuum_ids: Dict[str, str] = {}
        self._portrait_cache: dict[str, str] = {}

        self.event_bus.subscribe('ComposeSystemPromptEvent', self._handle_compose_prompt)
        
        self.event_bus.subscribe('UpdateTrinketEvent', self._handle_update_trinket)
        
        self.event_bus.subscribe('TrinketContentEvent', self._handle_trinket_content)

        self.event_bus.subscribe('SegmentCollapsedEvent', self._flush_stateful_trinkets)

        logger.debug("Subscribed to working memory events")
        logger.info("WorkingMemory initialized")
        
    def register_trinket(self, trinket: EventAwareTrinket) -> None:
        """
        Register a trinket with working memory.

        Args:
            trinket: Trinket instance to register
        """
        trinket_name = trinket.__class__.__name__
        self._trinkets[trinket_name] = trinket
        logger.info(f"Registered trinket: {trinket_name}")
    
    def _handle_compose_prompt(self, event: 'ComposeSystemPromptEvent') -> None:
        """
        Handle request to compose system prompt.

        This triggers all trinkets to update and then composes the final prompt.
        """
        from cns.core.events import UpdateTrinketEvent, SystemPromptComposedEvent

        with _compose_lock:
            # Keyed per user — this dict lives on a process-global singleton
            # shared by concurrent composes for different users.
            self._current_continuum_ids[get_current_user_id()] = event.continuum_id

            prefs = get_user_preferences()
            first_name = (prefs.first_name or '').strip() or "friend"
            logger.debug(f"Personalizing system prompt for '{first_name}'")

            personalized_prompt = event.base_prompt.replace("{first_name}", first_name)

            user_id = get_current_user_id()
            if user_id not in self._portrait_cache:
                from cns.services.portrait_service import read_portrait
                portrait = read_portrait(user_id)
                self._portrait_cache[user_id] = portrait or ""
            portrait = self._portrait_cache[user_id]
            portrait_text = f"\n{portrait}" if portrait else ""
            personalized_prompt = personalized_prompt.replace("{user_context}", portrait_text)

            if prefs.created_at:
                duration = format_relationship_duration(prefs.created_at)
            else:
                duration = "some time"
            personalized_prompt = personalized_prompt.replace(
                "{relative time since account creation}", duration
            )

            # Resolve the fixed chat substrate; per-user model switching is not a
            # feature, so this is stable for the lifetime of the route table.
            # {model_name} carries the route label: ModelConfig has no
            # description field, and the route name is the operator-facing label.
            from utils.user_context import get_model_config
            llm_config = get_model_config("primary")
            personalized_prompt = personalized_prompt.replace("{model_id}", llm_config.model)
            personalized_prompt = personalized_prompt.replace("{model_name}", llm_config.name)

            self.composer.set_base_prompt(personalized_prompt)

            self.composer.clear_sections(preserve_base=True)

            for trinket_name in self._trinkets.keys():
                self.event_bus.publish(UpdateTrinketEvent.create(
                    continuum_id=event.continuum_id,
                    target_trinket=trinket_name,
                    context={}
                ))

            structured = self.composer.compose()

            self.event_bus.publish(SystemPromptComposedEvent.create(
                continuum_id=event.continuum_id,
                cached_content=structured['cached_content'],
                non_cached_content=structured['non_cached_content'],
                post_history_items=tuple(structured['post_history_items']),
                notification_center=structured['notification_center']
            ))

            logger.info(
                f"Composed system prompt: cached {len(structured['cached_content'])} chars, "
                f"non-cached {len(structured['non_cached_content'])} chars, "
                f"{len(structured['post_history_items'])} post-history items, "
                f"notification center {len(structured['notification_center'])} chars"
            )
    
    def _handle_update_trinket(self, event: 'UpdateTrinketEvent') -> None:
        """
        Route update request to specific trinket.

        Held under _compose_lock: this handler mutates the shared composer when
        reached mid-compose (publish_trinket_update during memory surfacing).

        Event handler continues processing even if individual trinkets fail,
        but distinguishes infrastructure failures from logic errors for observability.
        """
        with _compose_lock:
            trinket = self._trinkets.get(event.target_trinket)
            if not trinket:
                logger.warning(f"No trinket registered with name: {event.target_trinket}")
                return

            try:
                trinket.handle_update_request(event)
                logger.debug(f"Routed update to {event.target_trinket}")
            except Exception as e:
                # Event handler continues - isolate trinket failures
                error_type = type(e).__name__
                if 'Database' in error_type or 'Valkey' in error_type or 'Connection' in error_type:
                    logger.error(
                        f"Infrastructure failure in trinket {event.target_trinket}: {e}",
                        exc_info=True,
                        extra={'error_category': 'infrastructure'}
                    )
                else:
                    logger.error(
                        f"Trinket {event.target_trinket} failed: {e}",
                        exc_info=True,
                        extra={'error_category': 'logic'}
                    )
    
    def _handle_trinket_content(self, event: 'TrinketContentEvent') -> None:
        """
        Handle trinket content updates.

        Trinkets publish their sections which we add to the composer.
        Placement is determined by SECTION_LAYOUT in the composer.
        """
        with _compose_lock:
            self.composer.add_section(
                event.variable_name,
                event.content,
                cache_policy=event.cache_policy,
            )
            logger.debug(f"Received content for '{event.variable_name}' from {event.trinket_name}")
    
    def _flush_stateful_trinkets(self, event: 'SegmentCollapsedEvent') -> None:
        """
        Centralized flush of all stateful trinkets on segment collapse.

        Clears in-memory state and Valkey cache for every StatefulTrinket,
        scoped to the current user. Also invalidates the portrait cache
        so re-synthesized portraits are picked up on next compose.

        Held under _compose_lock: the flush must serialize against
        _handle_update_trinket and compose, or a late trinket update can
        interleave with the clear that is supposed to drop it.
        """
        user_id = get_current_user_id()
        with _compose_lock:
            flushed = []
            for name, trinket in self._trinkets.items():
                if isinstance(trinket, StatefulTrinket):
                    trinket._clear_all_state()
                    trinket.clear_user_turn(user_id)
                    trinket._clear_from_valkey()
                    flushed.append(name)

            self.invalidate_portrait(user_id)

        if flushed:
            logger.info(f"Flushed {len(flushed)} stateful trinkets on segment collapse: {', '.join(flushed)}")

    def invalidate_portrait(self, user_id: str) -> None:
        """Invalidate the portrait cache for a user after external mutation."""
        self._portrait_cache.pop(user_id, None)

    def invalidate_trinket(self, trinket_name: str, user_id: str) -> None:
        """
        Invalidate a trinket's Valkey cache for a specific user.

        Used by external services (lora_service, etc.) after persisting changes
        that would otherwise require a restart or segment collapse to pick up.
        No-op if the trinket name is unknown.
        """
        trinket = self._trinkets.get(trinket_name)
        if not isinstance(trinket, EventAwareTrinket):
            logger.warning("Cannot invalidate unknown trinket: %s", trinket_name)
            return

        # _clear_from_valkey reads user_id from contextvar — temporarily swap it
        prev_user_id = get_current_user_id()
        try:
            set_current_user_id(user_id)
            trinket._clear_from_valkey()
        finally:
            if prev_user_id is not None:
                set_current_user_id(prev_user_id)

    def publish_trinket_update(self, target_trinket: str, context: dict[str, Any] | None = None) -> None:
        """
        Publish an update request for a specific trinket.

        This is used when external events need to trigger specific trinket updates.
        For example, when memories are surfaced, we update ProactiveMemoryTrinket.
        
        Args:
            target_trinket: Name of the trinket class to update
            context: Optional context data for the trinket
        """
        if not self._current_continuum_ids.get(get_current_user_id()):
            logger.warning("No active continuum context for trinket update")
            return
        
        from cns.core.events import UpdateTrinketEvent

        self.event_bus.publish(UpdateTrinketEvent.create(
            continuum_id=self._current_continuum_ids[get_current_user_id()],
            target_trinket=target_trinket,
            context=context or {}
        ))
    
    def get_trinket(self, name: str) -> EventAwareTrinket | None:
        """
        Get a registered trinket by name.

        Used when components need direct access to trinket state (e.g., orchestrator
        accessing ProactiveMemoryTrinket's cached memories for retention evaluation).

        Args:
            name: Trinket class name (e.g., 'ProactiveMemoryTrinket')

        Returns:
            Trinket instance or None if not found
        """
        return self._trinkets.get(name)

    def get_trinket_state(self, section_name: str) -> TrinketState | None:
        """
        Get cached state of a single trinket from Valkey.

        Args:
            section_name: The trinket's section name (e.g., 'user_information')

        Returns:
            Dict with section_name, content, cache_policy, last_updated
            or None if not found
        """
        user_id = get_current_user_id()
        hash_key = f"{TRINKET_KEY_PREFIX}:{user_id}"

        valkey = get_valkey_client()
        json_value = valkey.hget_with_retry(hash_key, section_name)

        if json_value is None:
            return None

        try:
            data = json.loads(json_value)
            return {
                "section_name": section_name,
                "content": data.get("content", ""),
                "cache_policy": data.get("cache_policy", False),
                "last_updated": data.get("updated_at")
            }
        except json.JSONDecodeError:
            logger.warning(f"Invalid JSON in trinket cache for section: {section_name}")
            return None

    def get_all_trinket_states(self) -> AllTrinketStates:
        """
        Get cached state of all trinkets from Valkey.

        Queries each section individually and compiles results.

        Returns:
            Dict with trinkets list and metadata
        """
        user_id = get_current_user_id()
        hash_key = f"{TRINKET_KEY_PREFIX}:{user_id}"

        valkey = get_valkey_client()
        section_names = valkey._client.hkeys(hash_key)

        trinkets = []
        for section_name in section_names:
            state = self.get_trinket_state(section_name)
            if state:
                trinkets.append(state)

        return {
            "trinkets": trinkets,
            "meta": {
                "trinket_count": len(trinkets),
                "loaded_at": format_utc_iso(utc_now())
            }
        }