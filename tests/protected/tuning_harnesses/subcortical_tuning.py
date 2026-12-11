#!/usr/bin/env python3
"""
Subcortical tuning test: the analysis turn, measured through the service that sends it.

What it measures, per sample, over one 7-message window of the user's real history:

  1. Seed turn — `SubcorticalLayer.generate()` on the window's last user message
     before the measured one, with no previous memories, the shape a fresh
     conversation produces.
  2. Retrieval — the seed turn's expansion run through `VectorOps.hybrid_search`
     with `lt_memory/proactive.py`'s own thresholds, returning the user's real
     memories as the layer's `SurfacedMemory` rows. The seed turn's entities are
     reported but not searched on, because hub discovery is omitted below.
  3. Measured turn — `SubcorticalLayer.generate()` on the window's last user
     message with those memories offered for retention. This is the production
     turn end to end: system prompt, the two worked-example turns, the recent
     pairs at `CONTEXT_PAIRS`, the passage block with its 15-word truncation and
     its pressure alerts, and one `record_subcortical_analysis` call whose schema
     enumerates only the offered IDs.

Seams driven, never replicated:

  - prompt assembly, the analysis tool definition, and response parsing:
    `SubcorticalLayer.generate` / `_build_user_prompt` / `_analysis_tool` /
    `_parse_response`.
  - both prompt templates: the layer's own `config.prompts.loader.load_prompt`.
  - transport, tool-call decoding, argument validation, retries: `LLMProvider`
    and the dialect named by the route row. A returned call reaches the harness
    only by passing the same validation production applies.
  - memory IDs in the retention block and in this file's comparison:
    `utils.tag_parser.format_memory_id`.
  - message rows to `Message` objects: `ContinuumRepository._parse_message_rows`,
    so the `content_type` identity tag is honoured by the repo's own rule.

Seams replaced or replicated, and why:

  - Route resolution. `ModelResolver` derives the model from the `model_configs`
    row alone, which would leave no way to point this instrument at a different
    model — the sweep these harnesses exist for. `CliTransportProvider` overrides
    `_resolve_selection` (transport from `--model`/`--endpoint`/`--api-key`/
    `--max-tokens`) and `_build_request` (sampling from `--temperature`/
    `--effort`). Both default to the `--route` row's values and to the layer's own
    pinned sampling (temperature 0.1, effort `none`), so a bare run measures
    production.

Production members this file reads or sets, each a seam the measurement depends
on: `SubcorticalLayer._build_user_prompt` (prints the prompt the report carries),
`SubcorticalLayer._build_demonstration` and `_demonstration` (rebuilt only when a
revised user template is passed, because `__init__` renders the worked examples
from the template it loaded), `ContinuumRepository._parse_message_rows`, and
`cns.services.subcortical._extract_text_content`. A rename on any of them breaks
this instrument loudly at start-up rather than by measuring the wrong prompt.
  - Surfacing. Only the similarity arm of `ProactiveService` runs: `hybrid_search`
    at `PROACTIVE_SIMILARITY_THRESHOLD` and `MIN_IMPORTANCE_SCORE`, capped the way
    `Orchestrator._retrieve_fresh_and_merge` caps it (`MAX_SURFACED_MEMORIES`
    through a `SEARCH_OVERSAMPLE_FACTOR` search). Hub discovery, graph expansion,
    and link rerank are
    omitted, and access tracking is omitted because it writes to the database and
    this instrument is read-only. A sample therefore surfaces a thinner set than a
    live turn would; the memories are input to the measurement, not its subject.
  - `warm_cache()` is not driven. It no-ops unless `prefill_warmup_enabled`, and
    when it does fire it is a `max_tokens=1` request whose only effect is a vLLM
    prefix cache — it returns nothing to measure. The seed turn stands in for it.

What makes a result untrustworthy:

  - A measured turn that raised `SubcorticalAnalysisError` is a shape failure, not
    a quality data point: the model answered with prose, two calls, another tool,
    or arguments the schema refused. Failures are counted and named per sample,
    and the summary reports the rate. Provider and network failures are not caught
    here — they raise, because an unreachable endpoint produces no measurement.
  - `--context-pairs` other than the production value (3) or `--system-prompt` /
    `--user-template` files that are not the shipped templates measure a prompt
    the application does not send. That is the intended use for a prompt revision;
    it is a fact to record next to any number taken that way.
  - The corpus is one user's history. A sample whose history lacks a user message
    for the seed turn is filtered out during selection, so the two turns always
    have distinct current messages. A window holding a message stored past
    `MAX_MESSAGE_JSON_CHARS` is also filtered out: that is a base64 media blob,
    which the layer would send whole into the request without telling you
    anything about expansion or retention.
  - `generate()` runs production's `_save_output`, which appends the raw call to
    `data/users/<user_id>/subcortical_debuglogs/<date>.jsonl`. That file is the
    only place the raw tool call survives — the parsed result discards the response
    body. It is gitignored production output, not a harness artifact.

Read-only against the database: it opens one RLS-bound connection for message rows
and reads memories through the application's own query paths. No write path is
invoked.

Usage:
    python tests/protected/tuning_harnesses/subcortical_tuning.py --seed 1 --limit 5
    python tests/protected/tuning_harnesses/subcortical_tuning.py --model <id> --endpoint <url>

Output (with --save or --out):
    - data/tuning_test_results/subcortical/YYYY-MM-DD/md/subcortical_HHMMSS.md
    - data/tuning_test_results/subcortical/YYYY-MM-DD/json/subcortical_HHMMSS.json
"""
import argparse
import json
import random
import statistics
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import cns.services.subcortical as subcortical_module
from cns.core.continuum import Continuum
from cns.core.message import Message
from cns.infrastructure.continuum_repository import ContinuumRepository
from cns.services.subcortical import (
    SubcorticalAnalysisError,
    SubcorticalLayer,
    SubcorticalResult,
    SurfacedMemory,
    _extract_text_content,
)
from clients.embeddings_provider import get_embeddings_provider
from clients.llm.dialect_registry import get_registry
from clients.llm.resolver import ModelSelection
from clients.llm.types import EffortLevel, ThinkingConfig
from clients.llm_provider import LLMProvider
from lt_memory.db_access import LTMemoryDB
from lt_memory.proactive import (
    MIN_IMPORTANCE_SCORE,
    MIN_FRESH_MEMORIES,
    MAX_SURFACED_MEMORIES,
    SEARCH_OVERSAMPLE_FACTOR,
    PROACTIVE_SIMILARITY_THRESHOLD,
)
from lt_memory.vector_ops import VectorOps
from utils.tag_parser import format_memory_id
from utils.timezone_utils import utc_now
from utils.user_context import get_model_config, load_model_configs

from harness_substrate import (
    app_session_manager,
    add_llm_args,
    add_output_args,
    get_rls_connection,
    load_prompt,
    resolve_call,
    save_output,
    setup_app_user_context,
)

# Messages per sample: a history that ends in an assistant turn plus the user
# message whose subcortical analysis is measured. Production never sends the
# current message inside the continuum, so the window is split, not appended.
SAMPLE_WINDOW = 7

# The layer's pinned sampling, restated here only as the CLI defaults so that a
# bare run reproduces the call production makes.
PRODUCTION_TEMPERATURE = 0.1
PRODUCTION_EFFORT = "none"

# A message whose stored content serializes past this size is a base64 image or
# document blob, not a subcortical analysis subject: the layer sends the current
# message whole and the history turns truncated at 2000 characters, so a blob
# would dominate the request without saying anything about expansion or retention.
MAX_MESSAGE_JSON_CHARS = 8000


# ============================================================================
# SAMPLE DATA
# ============================================================================

@dataclass
class SampleResult:
    """One sample: the two turns, what retrieval offered, and how the turn ended."""
    sample_num: int
    current_message: str
    seed_current_message: str
    seed_expansion: str
    seed_entities: List[str]
    memories: List[SurfacedMemory]
    measured: Optional[SubcorticalResult] = None
    analysis_error: Optional[str] = None
    assembled_user_prompt: str = ""
    history_length: int = 0


# ============================================================================
# ROUTING AND PROVIDER
# ============================================================================

class CliTransportProvider(LLMProvider):
    """LLMProvider whose transport and sampling come from this instrument's flags.

    The provider path is untouched: request construction, tool normalization,
    dialect selection, argument validation, retries, and the traffic tap all run
    as they do in a turn. Only the two inputs production takes from configuration
    — the `model_configs` row and the layer's pinned temperature/effort — are
    supplied from the command line instead, so a different model or endpoint can
    be measured. With the defaults they equal the route row and the layer's own
    values.
    """

    def __init__(
        self,
        *,
        model: str,
        endpoint: str,
        dialect_name: str,
        max_tokens: int,
        api_key: Optional[str],
        temperature: float,
        effort: Optional[EffortLevel],
    ):
        super().__init__(api_key=api_key)
        self._model = model
        self._endpoint = endpoint
        self._dialect_name = dialect_name
        self._max_tokens = max_tokens
        self._temperature_override = temperature
        self._effort_override = effort

    def _resolve_selection(
        self,
        *,
        model_config: str,
        max_tokens: Optional[int],
        effort: Optional[EffortLevel],
    ) -> ModelSelection:
        return ModelSelection(
            dialect_name=self._dialect_name,
            model=self._model,
            endpoint_url=self._endpoint,
            api_key_name=None,
            max_tokens=max_tokens or self._max_tokens,
            effort=effort,
            model_config_name=model_config,
        )

    def _build_request(
        self,
        messages: List[Dict[str, Any]],
        tools: Any,
        *,
        selection: ModelSelection,
        system_prompt: Any,
        thinking: ThinkingConfig,
        temperature: Optional[float],
        container_id: Optional[str],
    ) -> Any:
        thinking_used = thinking
        if self._effort_override is not None:
            thinking_used = ThinkingConfig(
                effort=self._effort_override,
                budget_tokens=thinking.budget_tokens,
            )
        return super()._build_request(
            messages,
            tools,
            selection=selection,
            system_prompt=system_prompt,
            thinking=thinking_used,
            temperature=self._temperature_override,
            container_id=container_id,
        )


# ============================================================================
# SERVICES
# ============================================================================

def setup_services() -> Dict[str, Any]:
    """Build the read-only retrieval stack: embeddings, DB gateway, vector ops."""
    session_manager = app_session_manager()
    lt_memory_db = LTMemoryDB(session_manager)
    embeddings = get_embeddings_provider(cache_enabled=False)
    return {
        "session_manager": session_manager,
        "lt_memory_db": lt_memory_db,
        "embeddings": embeddings,
        "vector_ops": VectorOps(embeddings, lt_memory_db),
        "repository": ContinuumRepository(),
    }


def build_layer(
    *,
    model: str,
    endpoint: str,
    dialect_name: str,
    max_tokens: int,
    api_key: Optional[str],
    temperature: float,
    effort: Optional[EffortLevel],
    system_prompt: Optional[str],
    user_template: Optional[str],
) -> SubcorticalLayer:
    """Construct the layer production constructs, with the instrument's transport.

    Replacing the user template after construction requires rebuilding the
    worked examples: `__init__` renders them from the template it loaded, and
    `_analysis_messages` replays them ahead of every real request.
    """
    provider = CliTransportProvider(
        model=model,
        endpoint=endpoint,
        dialect_name=dialect_name,
        max_tokens=max_tokens,
        api_key=api_key,
        temperature=temperature,
        effort=effort,
    )
    layer = SubcorticalLayer(provider, prefill_warmup_enabled=False)
    # `generate()` calls `_save_output`, which appends a prompt/response pair to
    # data/users/<id>/subcortical_debuglogs/<date>.jsonl for fine-tuning
    # curation. That is a write outside the artifact root, so the instrument
    # silences it for the life of this layer; the pairs it would have written
    # are the ones the report already carries.
    layer._save_output = lambda **_kwargs: None
    if system_prompt is not None or user_template is not None:
        if system_prompt is not None:
            layer.system_prompt = system_prompt
        if user_template is not None:
            layer.user_prompt_template = user_template
        layer._demonstration = layer._build_demonstration()
    return layer


def fetch_message_windows(
    user_id: str,
    repository: ContinuumRepository,
    *,
    limit: int,
) -> List[List[Message]]:
    """Read the user's history and cut non-overlapping 7-message windows.

    A window qualifies when its last message is a user message — the subcortical
    layer only runs on user turns — and when the seed turn can be taken from the
    six messages before it, which needs a user message with history ahead of it.
    Segment-boundary sentinels and system notices are excluded, matching what the
    layer's recent-turn walk treats as conversation.
    """
    conn, _ = get_rls_connection(user_id)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM messages
                WHERE role IN ('user', 'assistant')
                  AND COALESCE(metadata->>'is_segment_boundary', 'false') = 'false'
                  AND COALESCE(metadata->>'system_notification', 'false') = 'false'
                ORDER BY created_at ASC, id ASC
                """
            )
            columns = [description.name for description in cur.description]
            rows = [dict(zip(columns, row)) for row in cur.fetchall()]
    finally:
        conn.close()

    if len(rows) < SAMPLE_WINDOW:
        raise SystemExit(
            f"Not enough messages: {len(rows)} (need at least {SAMPLE_WINDOW})"
        )

    oversized = [
        len(json.dumps(row["content"], default=str)) > MAX_MESSAGE_JSON_CHARS
        for row in rows
    ]
    valid_starts = [
        start
        for start in range(len(rows) - SAMPLE_WINDOW + 1)
        if rows[start + SAMPLE_WINDOW - 1]["role"] == "user"
        and any(row["role"] == "user" for row in rows[start + 2:start + SAMPLE_WINDOW - 1])
        and not any(oversized[start:start + SAMPLE_WINDOW])
    ]
    if not valid_starts:
        raise SystemExit("No 7-message window ends on a user message with a seed turn available")

    random.shuffle(valid_starts)
    selected: List[int] = []
    for candidate in valid_starts:
        if len(selected) >= limit:
            break
        if all(abs(candidate - chosen) >= SAMPLE_WINDOW for chosen in selected):
            selected.append(candidate)

    return [
        repository._parse_message_rows(rows[start:start + SAMPLE_WINDOW])
        for start in selected
    ]


def split_turns(window: Sequence[Message]) -> tuple[List[Message], Message, List[Message], Message]:
    """Split one window into (seed history, seed current, measured history, measured current).

    The measured turn is the window's last message with the six before it as
    history. The seed turn is the last user message inside that history, with
    everything before it as its own history — a real earlier turn, so the seed
    turn reads as a distinct point in the same conversation.
    """
    measured_history = list(window[:-1])
    measured_current = window[-1]

    seed_index = max(
        index for index, message in enumerate(measured_history) if message.role == "user"
    )
    return (
        measured_history[:seed_index],
        measured_history[seed_index],
        measured_history,
        measured_current,
    )


def build_continuum(user_id: str, history: Sequence[Message]) -> Continuum:
    """A Continuum holding only the message cache the layer's walk reads."""
    continuum = Continuum.create_new(user_id)
    continuum.apply_cache(list(history))
    return continuum


def current_text(message: Message) -> str:
    """The current message's text, as the API hands it to the layer."""
    if isinstance(message.content, str):
        return message.content
    return _extract_text_content(message.content)


def surface_memories(
    *,
    expansion: str,
    embeddings: Any,
    vector_ops: VectorOps,
) -> List[SurfacedMemory]:
    """Retrieve the user's memories for one expansion, capped as a turn caps them.

    Mirrors two production sites: the similarity arm of
    `ProactiveService.search_with_embedding` (the expansion is embedded with the
    query encoder — `encode_realtime`, since `encode_deep` compares against a
    different vector space — and searched with the module's own thresholds and
    oversample factor), and the cap arithmetic of
    `Orchestrator._retrieve_fresh_and_merge`, which searches
    `fresh_limit * SEARCH_OVERSAMPLE_FACTOR` and then hard-caps what reaches the
    layer at `MAX_SURFACED_MEMORIES`. With no pinned memories the fresh budget is
    the surfaced cap, so the search runs at twice it and the slice lands on it.

    Both numbers matter to what this instrument measures: the layer's
    pressure block counts against `MAX_SURFACED_MEMORIES`, so offering more
    memories than a turn ever shows puts every sample in a truncation regime
    production never reaches. Returned rows are the layer's own `SurfacedMemory`
    shape, so `_format_previous_memories` truncates, escapes, and wraps them
    exactly as it does a live turn's.
    """
    fresh_limit = max(MIN_FRESH_MEMORIES, MAX_SURFACED_MEMORIES)
    query_embedding = embeddings.encode_realtime(expansion)
    memories = vector_ops.hybrid_search(
        query_text=expansion,
        query_embedding=query_embedding,
        search_intent="general",
        limit=fresh_limit * SEARCH_OVERSAMPLE_FACTOR,
        similarity_threshold=PROACTIVE_SIMILARITY_THRESHOLD,
        min_importance=MIN_IMPORTANCE_SCORE,
    )[:MAX_SURFACED_MEMORIES]
    return [
        SurfacedMemory(
            id=str(memory.id),
            text=memory.text,
            importance_score=memory.importance_score,
            source=memory.source,
        )
        for memory in memories
    ]


# ============================================================================
# TEST RUNNER
# ============================================================================

def run_sample(
    sample_num: int,
    window: Sequence[Message],
    *,
    user_id: str,
    layer: SubcorticalLayer,
    services: Dict[str, Any],
    quiet: bool,
) -> SampleResult:
    """Run the seed turn, retrieve, then run and parse the measured turn."""
    seed_history, seed_current, measured_history, measured_current = split_turns(window)

    if not quiet:
        print("  Seed turn: expanding the earlier user message...")
    seed = layer.generate(
        build_continuum(user_id, seed_history),
        current_text(seed_current),
        previous_memories=None,
    )
    if not quiet:
        print(f"    Expansion: {seed.query_expansion[:90]}")

    memories = surface_memories(
        expansion=seed.query_expansion,
        embeddings=services["embeddings"],
        vector_ops=services["vector_ops"],
    )
    if not quiet:
        print(f"  Retrieved {len(memories)} memories for the seed expansion")

    continuum = build_continuum(user_id, measured_history)
    measured_text = current_text(measured_current)
    assembled_prompt, _ = layer._build_user_prompt(continuum, measured_text, memories)

    result = SampleResult(
        sample_num=sample_num,
        current_message=measured_text,
        seed_current_message=current_text(seed_current),
        seed_expansion=seed.query_expansion,
        seed_entities=list(seed.entities),
        memories=memories,
        assembled_user_prompt=assembled_prompt,
        history_length=len(measured_history),
    )

    if not quiet:
        print("  Measured turn: expanding with the retrieved memories offered...")
    try:
        result.measured = layer.generate(continuum, measured_text, previous_memories=memories)
    except SubcorticalAnalysisError as error:
        result.analysis_error = str(error)
        if not quiet:
            print(f"    SHAPE FAILURE: {error}")
        return result

    if not quiet:
        print(f"    Expansion: {result.measured.query_expansion[:90]}")
        print(
            f"    Retention: {len(result.measured.pinned_memory_ids)}/{len(memories)} offered"
        )
    return result


# ============================================================================
# OUTPUT GENERATION
# ============================================================================

def _retained_short_ids(result: SampleResult) -> set:
    """The 8-char IDs the model pinned, from `SubcorticalResult`'s prefix-free set."""
    if result.measured is None:
        return set()
    return set(result.measured.pinned_memory_ids)


def generate_markdown(results: List[SampleResult], timestamp: str, model: str) -> str:
    """Generate the human-readable report."""
    lines = [
        "# Subcortical Layer Tuning Test Results",
        f"Generated: {timestamp}",
        f"Model: {model}",
        "",
        "---",
        "",
    ]

    for result in results:
        lines.append(f"## Sample {result.sample_num} of {len(results)}")
        lines.append("")
        lines.append(f"**History messages:** {result.history_length}")
        lines.append(f"**Seed turn message:** \"{_clip(result.seed_current_message, 100)}\"")
        lines.append(f"**Measured turn message:** \"{_clip(result.current_message, 100)}\"")
        lines.append("")

        lines.append("### Seed Turn")
        lines.append(f"**Query expansion:** {result.seed_expansion}")
        lines.append(f"**Entities:** {', '.join(result.seed_entities) or '(none)'}")
        lines.append("")

        lines.append(f"### Retrieved Memories ({len(result.memories)})")
        retained = _retained_short_ids(result)
        if result.memories:
            lines.append("| Short ID | Importance | Retained | Text |")
            lines.append("|----------|------------|----------|------|")
            for memory in result.memories:
                short_id = format_memory_id(memory["id"])
                pinned = short_id.removeprefix("mem_") in retained
                lines.append(
                    f"| {short_id} | {memory['importance_score']:.2f} | "
                    f"{'yes' if pinned else 'no'} | {_clip(memory['text'], 80)} |"
                )
        else:
            lines.append("_No memories retrieved._")
        lines.append("")

        lines.append("### Measured Turn")
        if result.measured is None:
            lines.append(f"**Shape failure:** {result.analysis_error}")
        else:
            lines.append(f"**Query expansion:** {result.measured.query_expansion}")
            lines.append(f"**Word count:** {len(result.measured.query_expansion.split())}")
            lines.append(f"**Entities:** {', '.join(result.measured.entities) or '(none)'}")
            lines.append(
                f"**Passages retained:** {len(result.measured.pinned_memory_ids)}"
                f" / {len(result.memories)} offered"
            )
        lines.append("")

        lines.append("### Assembled User Prompt")
        lines.append("```")
        lines.append(result.assembled_user_prompt)
        lines.append("```")
        lines.append("")
        lines.append("---")
        lines.append("")

    measured = [result for result in results if result.measured is not None]
    failures = len(results) - len(measured)
    lines.append("## Summary Statistics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Samples | {len(results)} |")
    lines.append(f"| Shape failures | {failures} |")
    if measured:
        word_counts = [len(r.measured.query_expansion.split()) for r in measured]
        entity_counts = [len(r.measured.entities) for r in measured]
        retained_counts = [len(r.measured.pinned_memory_ids) for r in measured]
        empty = sum(1 for r in measured if not r.measured.query_expansion.strip())
        lines.append(f"| Avg query expansion words | {statistics.mean(word_counts):.1f} |")
        lines.append(f"| Min/Max word count | {min(word_counts)} / {max(word_counts)} |")
        lines.append(f"| Avg entities | {statistics.mean(entity_counts):.1f} |")
        lines.append(f"| Avg passages retained | {statistics.mean(retained_counts):.1f} |")
        lines.append(f"| Empty expansions | {empty} |")
    lines.append("")
    return "\n".join(lines)


def generate_json(results: List[SampleResult], timestamp: str, model: str) -> Dict[str, Any]:
    """Generate the structured report."""
    measured = [result for result in results if result.measured is not None]
    summary: Dict[str, Any] = {
        "samples": len(results),
        "shape_failures": len(results) - len(measured),
    }
    if measured:
        summary.update(
            {
                "avg_word_count": statistics.mean(
                    len(r.measured.query_expansion.split()) for r in measured
                ),
                "avg_entity_count": statistics.mean(len(r.measured.entities) for r in measured),
                "avg_retained_count": statistics.mean(
                    len(r.measured.pinned_memory_ids) for r in measured
                ),
                "empty_expansions": sum(
                    1 for r in measured if not r.measured.query_expansion.strip()
                ),
            }
        )

    return {
        "timestamp": timestamp,
        "model": model,
        "sample_count": len(results),
        "summary": summary,
        "samples": [
            {
                "sample_num": result.sample_num,
                "history_length": result.history_length,
                "seed_current_message": result.seed_current_message,
                "seed_query_expansion": result.seed_expansion,
                "seed_entities": result.seed_entities,
                "memories": [
                    {
                        "id": memory["id"],
                        "short_id": format_memory_id(memory["id"]),
                        "importance_score": memory["importance_score"],
                        "source": memory.get("source", "personal"),
                        "text": memory["text"],
                        "retained": format_memory_id(memory["id"]).removeprefix("mem_")
                        in _retained_short_ids(result),
                    }
                    for memory in result.memories
                ],
                "current_message": result.current_message,
                "measured_query_expansion": (
                    result.measured.query_expansion if result.measured else None
                ),
                "measured_entities": result.measured.entities if result.measured else None,
                "measured_retained_ids": (
                    sorted(result.measured.pinned_memory_ids) if result.measured else None
                ),
                "analysis_error": result.analysis_error,
                "assembled_user_prompt": result.assembled_user_prompt,
            }
            for result in results
        ],
    }


def _clip(text: str, length: int) -> str:
    """One-line excerpt for report tables."""
    flat = " ".join(text.split())
    return flat if len(flat) <= length else flat[:length] + "..."


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Subcortical Layer Tuning Test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tests/protected/tuning_harnesses/subcortical_tuning.py --seed 1 --limit 5
  python tests/protected/tuning_harnesses/subcortical_tuning.py --seed 3 --model <id> --endpoint <url>
  python tests/protected/tuning_harnesses/subcortical_tuning.py --seed 1 --save
        """,
    )
    add_llm_args(
        parser,
        default_max_tokens=None,
        default_temperature=PRODUCTION_TEMPERATURE,
    )
    add_output_args(parser)
    parser.add_argument("--user-id", type=str, default=None,
                        help="User whose history and memories are read (default: the install's single user)")
    parser.add_argument("--system-prompt", type=str, default=None,
                        help="Path to a revised system prompt (default: config/prompts/subcortical_system.txt)")
    parser.add_argument("--user-template", type=str, default=None,
                        help="Path to a revised user template (default: config/prompts/subcortical_user.txt)")
    parser.add_argument("--context-pairs", type=int, default=subcortical_module.CONTEXT_PAIRS,
                        help=f"Recent user/assistant pairs the layer includes "
                             f"(default: production's {subcortical_module.CONTEXT_PAIRS})")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed for deterministic window selection (default: 1)")
    parser.add_argument("--limit", type=int, default=20,
                        help="Number of samples to run (default: 20)")
    parser.add_argument("--quiet", action="store_true",
                        help="Print one progress mark per sample instead of the full trace")
    args = parser.parse_args()

    print("=" * 70)
    print("Subcortical Layer Tuning Test")
    print("=" * 70)

    print("Setting up user context...")
    user_id = setup_app_user_context(args.user_id)
    print(f"  User ID: {user_id[:8]}...")

    load_model_configs()
    route_config = get_model_config(args.route)
    get_registry().discover()

    call = resolve_call(
        args,
        default_max_tokens=None,
        default_temperature=PRODUCTION_TEMPERATURE,
    )
    # The layer pins reasoning effort to 'none'. Only an explicit different value
    # is an override; anything else leaves the layer's own value in place.
    effort: Optional[EffortLevel] = (
        args.effort if args.effort and args.effort != PRODUCTION_EFFORT else None
    )

    print(f"Route:  {args.route} ({route_config.dialect_name} dialect)")
    print(f"Model:  {call.model}")
    print(f"Endpoint: {call.endpoint}")
    print(f"Max tokens: {call.max_tokens}")
    print(f"Temperature: {call.temperature}"
          f"{' (production)' if call.temperature == PRODUCTION_TEMPERATURE else ' (override)'}")
    if effort is not None:
        print(f"Reasoning effort: {effort} (override; production pins '{PRODUCTION_EFFORT}')")
    print(f"Context pairs: {args.context_pairs}"
          f"{' (production)' if args.context_pairs == subcortical_module.CONTEXT_PAIRS else ' (override)'}")
    print(f"Seed:   {args.seed}")
    print()

    print("Initializing services...")
    services = setup_services()

    system_prompt = (
        load_prompt(args.system_prompt, "subcortical system prompt")
        if args.system_prompt else None
    )
    user_template = (
        load_prompt(args.user_template, "subcortical user template")
        if args.user_template else None
    )
    if args.system_prompt:
        print(f"  System prompt override: {args.system_prompt}")
    if args.user_template:
        print(f"  User template override: {args.user_template}")

    layer = build_layer(
        model=call.model,
        endpoint=call.endpoint,
        dialect_name=route_config.dialect_name,
        max_tokens=call.max_tokens,
        api_key=call.api_key,
        temperature=call.temperature,
        effort=effort,
        system_prompt=system_prompt,
        user_template=user_template,
    )

    random.seed(args.seed)
    print(f"Fetching message windows (seed={args.seed})...")
    windows = fetch_message_windows(user_id, services["repository"], limit=args.limit)
    print(f"  Selected {len(windows)} windows of {SAMPLE_WINDOW} messages")
    if len(windows) < args.limit:
        print(f"  WARNING: only {len(windows)} windows available (requested {args.limit})")

    production_pairs = subcortical_module.CONTEXT_PAIRS
    subcortical_module.CONTEXT_PAIRS = args.context_pairs
    results: List[SampleResult] = []
    try:
        for index, window in enumerate(windows, 1):
            if not args.quiet:
                print(f"\n{'=' * 70}")
                print(f"Sample {index}/{len(windows)}")
                print(f"{'=' * 70}")
            else:
                print(f"  [{index}/{len(windows)}]", end=" ", flush=True)

            results.append(
                run_sample(
                    index,
                    window,
                    user_id=user_id,
                    layer=layer,
                    services=services,
                    quiet=args.quiet,
                )
            )
    finally:
        subcortical_module.CONTEXT_PAIRS = production_pairs

    if args.quiet:
        print()

    if args.save or args.out:
        now = utc_now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        save_output(
            harness_name="subcortical",
            json_data=generate_json(results, timestamp, model=call.model),
            markdown_text=generate_markdown(results, timestamp, model=call.model),
            model_slug=call.model.split("/")[-1],
            out_dir=args.out,
        )

    measured = [result for result in results if result.measured is not None]
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"\nSamples: {len(results)}")
    print(f"Shape failures: {len(results) - len(measured)}")
    if measured:
        word_counts = [len(r.measured.query_expansion.split()) for r in measured]
        entity_counts = [len(r.measured.entities) for r in measured]
        retained_counts = [len(r.measured.pinned_memory_ids) for r in measured]
        print(
            f"\nQuery expansion words: avg={statistics.mean(word_counts):.1f}, "
            f"min={min(word_counts)}, max={max(word_counts)}"
        )
        print(f"Entities per sample:   avg={statistics.mean(entity_counts):.1f}")
        print(f"Passages retained:     avg={statistics.mean(retained_counts):.1f}")
        print(f"Empty expansions:      "
              f"{sum(1 for r in measured if not r.measured.query_expansion.strip())}/{len(measured)}")
    for result in results:
        if result.analysis_error:
            print(f"  sample {result.sample_num}: {result.analysis_error}")
    print(f"\nLLM calls made: {len(results) * 2} (seed + measured per sample)")


if __name__ == "__main__":
    main()
