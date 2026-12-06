#!/usr/bin/env python3
"""
Memory Extraction Tuning Test: measure extraction prompt quality end to end.

What it measures: one collapsed conversation segment out of Postgres, put
through the prompts `config/prompts/memory_extraction_system.txt` and
`memory_extraction_user.txt` hold right now, through whichever
`model_configs` route the caller names (default `batch`, the route production
extraction runs on), reporting what the model returned and what survives the
production parse chain.

Which seams it hooks, and why that matters. The payload is built by the
shipped `ExtractionEngine.build_extraction_payload` against a real
`ProcessingChunk`, not by a copy of its formatting logic, so the
`<user>`/`<assistant>` escaping, the skipped `tool` role and
`metadata.system_notification` messages, the image-count marker, and the
`<meta><references_memory>` attribution block on assistant messages are all
whatever the application emits this commit. The response is read back by the
shipped `MemoryProcessor` parse chain (bare list, `{"memories": [...]}`
wrapper, single memory object, `json_repair` fallback, degenerate-response
raise), and then remapped against `payload.short_to_uuid` and run through the
per-memory validator. `ExtractionEngine.__init__` takes an `LTMemoryDB`, which
is why one is built over the shared session manager; the extraction path
touches it only on a memory-context cache miss, and this harness always
supplies the snapshot, so no pool is opened and nothing is written.

The two seams NOT hooked, and why. Segment message loading replicates
`ExtractionOrchestrator.submit_segment_extraction`'s walk (boundary row,
`created_at >` boundary, `system_notification` filter, stop at the next
boundary) because the production entry point also marks the boundary extracted
and submits work — both database writes. Segment prose is read from the
sentinel row's `content` (where `collapse_segment_sentinel` writes the full
summary); `metadata.precis` is a separate short precis carried by 186 of the
478 collapsed sentinels and is only printed for comparison. The memory-context
snapshot replicates `ExtractionOrchestrator._build_memory_context`'s four keys
with one read of `memories` over the RLS connection, because that method is
private to an orchestrator whose other members do the LLM call and the storage.
Messages are
built exactly as the orchestrator builds them: `content` arrives as the raw
column text, so a row tagged `content_type = "json"` reaches the formatter as
its JSON string, not as reconstituted content blocks.

Global scope: the extraction engine offers the `<memory_scope>` section only
when `lt_memory.global_store.global_store_is_active()` reports a store this
process pulled at boot, which a harness process never does. So every run here
measures the no-scope variant and an empty `{speaker_line}` — exactly what an
install with no shared store emits. There is no flag to force the scope
variant, because the only way to raise that module state is to run the boot
pull against a live store.

Memory deduplication is deliberately not run: `_is_duplicate_memory` embeds
each candidate and drops near-identical stored memories, which is production's
behaviour but makes prompt yield unmeasurable and varies with store contents.

A result is untrustworthy when: the model returned empty content with
`finish_reason="length"` (the answer starved, see STATS); the parse state is
`degenerate` (production would leave the segment unextracted and retry, so
this run says nothing about the prompt); the segment carries raw
`content_type = "json"` message text, which inflates and derails the transcript
the model reads; or `--temperature` differs from the install's configured sampling, since the
scores are then not comparable across runs.

Read-only. Run from the repository root as a script:

    python tests/protected/tuning_harnesses/extraction_tuning.py --seed 1
    python tests/protected/tuning_harnesses/extraction_tuning.py --seed 1 --long
    python tests/protected/tuning_harnesses/extraction_tuning.py --seed 5 --short --temperature 0.5
    python tests/protected/tuning_harnesses/extraction_tuning.py --seed 1 --route primary --save

Output (with --save or --out):
    - data/tuning_test_results/extraction/YYYY-MM-DD/md/extraction_HHMMSS_<model>.md
    - data/tuning_test_results/extraction/YYYY-MM-DD/json/extraction_HHMMSS_<model>.json
"""

import argparse
import random
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from uuid import UUID

from harness_substrate import (
    app_session_manager,
    add_llm_args,
    add_output_args,
    call_llm,
    get_rls_connection,
    print_stats,
    resolve_call,
    save_output,
)

from cns.core.message import Message
from lt_memory.db_access import LTMemoryDB
from lt_memory.models import MemoryContextSnapshot, ProcessingChunk
from lt_memory.processing.extraction_engine import ExtractionEngine, ExtractionPayload
from lt_memory.processing.memory_processor import (
    LLMResponseFormatError,
    MemoryProcessor,
)

# Segment length filter boundaries over metadata.segment_turn_count. 65 of the
# 478 collapsed sentinels carry no turn count at all, so a filter drops them
# instead of reading the absence as zero turns.
LENGTH_FILTERS = {
    "short": (1, 5),
    "medium": (6, 20),
    "long": (21, float("inf")),
}


# ============================================================================
# DATA STRUCTURES
# ============================================================================


@dataclass
class SegmentSample:
    """A collapsed segment selected for extraction testing."""
    segment_id: str
    continuum_id: str
    sentinel_id: str
    message_count: int
    turn_count: Optional[int]
    complexity_score: int
    summary: str
    display_title: str
    precis: str = ""
    messages: List[Message] = field(default_factory=list)


@dataclass
class ExtractionResult:
    """Result from one extraction run on a segment."""
    segment: SegmentSample
    memories: List[Dict]
    parsed_count: int
    parse_state: str
    raw_response: str
    elapsed_ms: int
    finish_reason: str
    system_prompt_chars: int
    user_prompt_chars: int
    scope_offered: bool
    attribution_blocks: int
    error: Optional[str] = None


# ============================================================================
# DATABASE
# ============================================================================


def query(conn, sql: str, params: tuple = ()) -> List[Dict]:
    """Execute one read and return the rows as dicts."""
    from psycopg.rows import dict_row

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return cur.fetchall()


# ============================================================================
# SETUP
# ============================================================================


def build_engine() -> ExtractionEngine:
    """Build the shipped payload builder over a real, unopened DB gateway.

    `ExtractionEngine` needs an `LTMemoryDB` to load referenced memory texts
    when a chunk arrives without a context snapshot; this harness always sets
    the snapshot, so the pool behind the shared session manager is never
    opened and nothing here can write.
    """
    return ExtractionEngine(LTMemoryDB(app_session_manager()))


# ============================================================================
# SEGMENT SAMPLING
# ============================================================================


def get_collapsed_segment(
    conn,
    seed: int,
    length_filter: Optional[str] = None,
) -> SegmentSample:
    """Select one collapsed segment deterministically using seed.

    Queries all collapsed sentinels, optionally filters by turn count, then
    uses seeded random selection for reproducibility.
    """
    sentinels = query(conn, """
        SELECT id, continuum_id, content, metadata, created_at
        FROM messages
        WHERE metadata->>'is_segment_boundary' = 'true'
          AND metadata->>'status' = 'collapsed'
        ORDER BY created_at ASC
    """)

    if not sentinels:
        raise RuntimeError("No collapsed segments found. Has segment collapse run?")

    print(f"Found {len(sentinels)} collapsed segments total")

    if length_filter:
        low, high = LENGTH_FILTERS[length_filter]
        counted = [s for s in sentinels if "segment_turn_count" in s["metadata"]]
        filtered = [
            s for s in counted
            if low <= s["metadata"]["segment_turn_count"] <= high
        ]

        high_str = str(int(high)) if high != float('inf') else '+'
        print(f"Segments carrying a turn count: {len(counted)} "
              f"({len(sentinels) - len(counted)} have none and no length filter can place them)")
        print(f"After {length_filter} filter ({low}-{high_str} turns): {len(filtered)} segments")

        if not filtered:
            all_turns = sorted(s["metadata"]["segment_turn_count"] for s in counted)
            raise RuntimeError(
                f"No segments match {length_filter} filter. "
                f"Available turn counts: {all_turns}"
            )
        sentinels = filtered

    random.seed(seed)
    selected = random.choice(sentinels)

    metadata = selected["metadata"]
    continuum_id = selected["continuum_id"]

    # Same walk the orchestrator makes: everything after this boundary, minus
    # system notifications, up to the next boundary sentinel. A boundary row is
    # never part of its own segment.
    rows = query(conn, """
        SELECT id, role, content, created_at, metadata, tool_call_id, is_error
        FROM messages
        WHERE continuum_id = %s
          AND created_at > %s
          AND (metadata->>'system_notification' IS NULL
               OR metadata->>'system_notification' = 'false')
        ORDER BY created_at ASC
    """, (continuum_id, selected["created_at"]))

    messages: List[Message] = []
    for row in rows:
        if (row["metadata"] or {}).get("is_segment_boundary"):
            break
        messages.append(Message(
            id=row["id"],
            content=row["content"],
            role=row["role"],
            created_at=row["created_at"],
            metadata=row["metadata"] or {},
            tool_call_id=row["tool_call_id"],
            is_error=row["is_error"],
        ))

    return SegmentSample(
        segment_id=metadata.get("segment_id", "unknown"),
        continuum_id=str(continuum_id),
        sentinel_id=str(selected["id"]),
        message_count=len(messages),
        turn_count=metadata.get("segment_turn_count"),
        complexity_score=metadata.get("complexity_score", 2),
        # The sentinel's prose lives in `content`; `metadata.precis` is a
        # separate short summary present on 186 of the 478 sentinels.
        summary=selected.get("content") or "",
        display_title=metadata.get("display_title", "Untitled"),
        precis=metadata.get("precis", "") or "",
        messages=messages,
    )


def build_memory_context(
    conn,
    messages: List[Message],
    payload_label: str = "segment",
) -> MemoryContextSnapshot:
    """Build the extraction memory-context snapshot from message metadata.

    Mirrors `ExtractionOrchestrator._build_memory_context`: the union of
    `referenced_memories` across the chunk's messages, their texts read once
    from `memories`, and the lowercased 8-char pinned ids. The texts are what
    the formatter looks up to emit `<references_memory>` blocks.
    """
    referenced_ids: set[str] = set()
    pinned_short_ids: set[str] = set()

    for msg in messages:
        metadata = msg.metadata or {}
        if isinstance(metadata.get("referenced_memories"), list):
            for ref in metadata["referenced_memories"]:
                if isinstance(ref, str):
                    referenced_ids.add(ref)
        if isinstance(metadata.get("pinned_memory_ids"), list):
            for pin_id in metadata["pinned_memory_ids"]:
                if isinstance(pin_id, str) and pin_id:
                    pinned_short_ids.add(pin_id.lower())

    memory_texts: Dict[str, str] = {}
    if referenced_ids:
        rows = query(
            conn,
            "SELECT id, text FROM memories WHERE id = ANY(%s)",
            (sorted(UUID(ref) for ref in referenced_ids),),
        )
        memory_texts = {str(row["id"]): row["text"] for row in rows}
        print(f"Referenced memories in {payload_label}: {len(referenced_ids)}, "
              f"texts loaded: {len(memory_texts)}")

    return {
        "memory_ids": list(referenced_ids),
        "referenced_memory_ids": sorted(referenced_ids),
        "memory_texts": memory_texts,
        "pinned_short_ids": sorted(pinned_short_ids),
    }


def build_payload(
    engine: ExtractionEngine,
    sample: SegmentSample,
    memory_context: MemoryContextSnapshot,
) -> ExtractionPayload:
    """Build the segment's extraction payload through the shipped engine."""
    chunk = ProcessingChunk.from_conversation_messages(
        sample.messages,
        chunk_index=0,
        segment_id=UUID(sample.segment_id) if _is_uuid(sample.segment_id) else None,
    )
    chunk.memory_context_snapshot = memory_context
    return engine.build_extraction_payload(chunk)


def _is_uuid(value: str) -> bool:
    try:
        UUID(value)
    except (ValueError, TypeError, AttributeError):
        return False
    return True


# ============================================================================
# RESPONSE PARSING
# ============================================================================


def parse_extraction_response(
    response_text: str,
    payload: ExtractionPayload,
) -> tuple[List[Dict], int, str]:
    """Run the shipped parse chain, then the id remap and per-memory validator.

    Returns `(kept_memories, parsed_count, parse_state)` where `parse_state` is
    `parsed` or `degenerate`. A degenerate response is a failure, not a zero:
    production raises `LLMResponseFormatError` and the sweep retries the segment.
    """
    # `vector_ops` is read only by the dedup step, which this harness skips.
    processor = MemoryProcessor(vector_ops=None)

    try:
        parsed = processor._parse_extraction_response(response_text)
    except LLMResponseFormatError as exc:
        print(f"\n  Parse state: degenerate — {exc}")
        return [], 0, "degenerate"

    remapped = processor._remap_short_ids_to_full(parsed, payload.short_to_uuid)
    kept = [
        memory for memory in remapped
        if processor._validate_extracted_memory(memory, payload.global_scope_offered)
    ]
    return kept, len(parsed), "parsed"


# ============================================================================
# CONSOLE OUTPUT
# ============================================================================


def print_segment_info(sample: SegmentSample) -> None:
    """Print segment metadata header."""
    print("\n" + "=" * 70)
    print("SEGMENT INFO")
    print("=" * 70)
    print(f"  Title:       {sample.display_title}")
    print(f"  Segment ID:  {sample.segment_id}")
    print(f"  Continuum:   {sample.continuum_id}")
    print(f"  Complexity:  {sample.complexity_score}/3")
    print(f"  Turns:       {sample.turn_count if sample.turn_count is not None else 'not recorded'}")
    print(f"  Messages:    {sample.message_count}")
    summary_display = sample.summary[:120] + "..." if len(sample.summary) > 120 else sample.summary
    print(f"  Prose:       {summary_display}")
    if sample.precis:
        print(f"  Precis:      {sample.precis[:120]}")
    else:
        print("  Precis:      (none on this sentinel)")


def count_attribution_blocks(user_prompt: str) -> int:
    """Count `<meta>` blocks the formatter injected into the transcript.

    The user template mentions the pattern in prose (`<meta><references_memory>`
    with no newline between them); an injected block always opens `<meta>` on
    its own line, so the newline is what tells an injection from the instruction.
    """
    return user_prompt.count("<meta>\n")


def print_payload_info(payload: ExtractionPayload) -> None:
    """Print what the shipped engine actually built."""
    print("\n" + "=" * 70)
    print("EXTRACTION PAYLOAD")
    print("=" * 70)
    print(f"  System prompt:      {len(payload.system_prompt)} chars")
    print(f"  Global scope block: {'offered' if payload.global_scope_offered else 'not offered'}")
    print(f"  User prompt:        {len(payload.user_prompt)} chars")
    print(f"  Speaker line:       {payload.user_prompt.splitlines()[0] or '(empty)'}")
    print(f"  Narrative refs:     {len(payload.short_to_uuid)} short ids offered")
    print(f"  Attribution blocks: {count_attribution_blocks(payload.user_prompt)}")


def print_conversation_preview(text: str, max_lines: int = 20) -> None:
    """Print a preview of the prompt the model will read."""
    lines = text.split("\n")
    print(f"\n--- User Prompt Preview ({len(lines)} lines total) ---")
    for line in lines[:max_lines]:
        display = line[:120] + "..." if len(line) > 120 else line
        print(f"  {display}")
    if len(lines) > max_lines:
        print(f"  ... ({len(lines) - max_lines} more lines)")
    print("--- End Preview ---")


def print_extracted_memories(result: ExtractionResult) -> None:
    """Print extracted memories with formatting."""
    print("\n" + "=" * 70)
    print("EXTRACTED MEMORIES")
    print("=" * 70)

    if result.error:
        print(f"\n  ERROR: {result.error}")
        print(f"  Raw response (first 500 chars):\n    {result.raw_response[:500]}")
        return

    if not result.memories:
        print("\n  No surviving memories")
        print(f"  Parse state: {result.parse_state} ({result.parsed_count} parsed)")
        if result.parsed_count == 0:
            print(f"  Raw response (first 500 chars):\n    {result.raw_response[:500]}")
        return

    for i, memory in enumerate(result.memories, 1):
        print(f"\n  [{i}] {memory.get('text', '(no text)')}")

        scope = memory.get("scope")
        if scope and scope != "personal":
            print(f"      Scope: {scope}")

        related = memory.get("related_memory_ids", [])
        if related:
            print(f"      External links: {related}")

        happens_at = memory.get("happens_at")
        if happens_at:
            print(f"      Happens at: {happens_at}")

        expires_at = memory.get("expires_at")
        if expires_at:
            print(f"      Expires at: {expires_at}")

        entities = memory.get("entities", [])
        if entities:
            print(f"      Entities: {entities}")

    print("\n  --- Summary ---")
    print(f"  Memories parsed:     {result.parsed_count}")
    print(f"  Memories surviving:  {len(result.memories)}")
    print(f"  Parse state:         {result.parse_state}")
    print(f"  LLM latency:         {result.elapsed_ms}ms")


# ============================================================================
# SAVE OUTPUT
# ============================================================================


def build_reports(result: ExtractionResult, call, args) -> tuple[dict, str]:
    """Build JSON and markdown report content for saving."""
    json_report = {
        "config": {
            "route": args.route,
            "model": call.model,
            "endpoint": call.endpoint,
            "effort": call.effort,
            "temperature": call.temperature,
            "max_tokens": call.max_tokens,
            "seed": args.seed,
            "length_filter": args.length_filter,
        },
        "segment": {
            "segment_id": result.segment.segment_id,
            "continuum_id": result.segment.continuum_id,
            "display_title": result.segment.display_title,
            "turn_count": result.segment.turn_count,
            "message_count": result.segment.message_count,
            "complexity_score": result.segment.complexity_score,
            "summary": result.segment.summary,
        },
        "payload": {
            "system_prompt_chars": result.system_prompt_chars,
            "user_prompt_chars": result.user_prompt_chars,
            "scope_offered": result.scope_offered,
            "attribution_blocks": result.attribution_blocks,
        },
        "results": {
            "memories_parsed": result.parsed_count,
            "memories_surviving": len(result.memories),
            "parse_state": result.parse_state,
            "finish_reason": result.finish_reason,
            "elapsed_ms": result.elapsed_ms,
            "error": result.error,
            "memories": result.memories,
        },
        "raw_response": result.raw_response,
    }

    md_lines = [
        "# Extraction Tuning Results",
        "",
        f"**Route**: {args.route}",
        f"**Model**: {call.model}",
        f"**Effort**: {call.effort or 'none'}",
        f"**Temperature**: {call.temperature}",
        f"**Seed**: {args.seed}",
        f"**Length filter**: {args.length_filter or 'none'}",
        "",
        "## Segment",
        "",
        f"- **Title**: {result.segment.display_title}",
        f"- **Turns**: {result.segment.turn_count}",
        f"- **Messages**: {result.segment.message_count}",
        f"- **Complexity**: {result.segment.complexity_score}/3",
        f"- **Summary**: {result.segment.summary}",
        "",
        "## Payload",
        "",
        f"- **System prompt**: {result.system_prompt_chars} chars",
        f"- **User prompt**: {result.user_prompt_chars} chars",
        f"- **Global scope block**: {'offered' if result.scope_offered else 'not offered'}",
        f"- **Attribution blocks**: {result.attribution_blocks}",
        "",
        "## Results",
        "",
        f"- **Memories parsed**: {result.parsed_count}",
        f"- **Memories surviving validation**: {len(result.memories)}",
        f"- **Parse state**: {result.parse_state}",
        f"- **Stop reason**: {result.finish_reason}",
        f"- **LLM latency**: {result.elapsed_ms}ms",
        "",
        "## Extracted Memories",
        "",
    ]

    for i, memory in enumerate(result.memories, 1):
        md_lines.append(f"### Memory {i}")
        md_lines.append("")
        md_lines.append(f"**Text**: {memory.get('text', '(no text)')}")
        scope = memory.get("scope")
        if scope:
            md_lines.append(f"**Scope**: {scope}")
        entities = memory.get("entities", [])
        if entities:
            md_lines.append(f"**Entities**: {entities}")
        rel = memory.get("related_memory_ids")
        if rel:
            md_lines.append(f"**Related**: {rel}")
        for label in ("happens_at", "expires_at"):
            if memory.get(label):
                md_lines.append(f"**{label}**: {memory[label]}")
        md_lines.append("")

    return json_report, "\n".join(md_lines)


# ============================================================================
# MAIN
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Memory Extraction Tuning Harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tests/protected/tuning_harnesses/extraction_tuning.py --seed 1
  python tests/protected/tuning_harnesses/extraction_tuning.py --seed 1 --long
  python tests/protected/tuning_harnesses/extraction_tuning.py --seed 5 --short --temperature 0.5
  python tests/protected/tuning_harnesses/extraction_tuning.py --seed 1 --route primary --save
        """,
    )
    # Production extraction runs on the `batch` route, and `execute_extraction`
    # passes neither temperature nor a token ceiling, so both come from the row.
    add_llm_args(parser, default_route="batch")
    add_output_args(parser)
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed for deterministic segment selection (default: 1)")
    parser.add_argument("--user-id", type=str, default=None,
                        help="Read as this user id (default: the install's single user)")
    parser.add_argument("--short", dest="length_filter", action="store_const", const="short",
                        help="Filter: 1-5 turns (quick Q&A)")
    parser.add_argument("--medium", dest="length_filter", action="store_const", const="medium",
                        help="Filter: 6-20 turns (multi-turn)")
    parser.add_argument("--long", dest="length_filter", action="store_const", const="long",
                        help="Filter: 21+ turns (deep sessions)")

    args = parser.parse_args()
    call = resolve_call(args)

    print("=" * 70)
    print("MEMORY EXTRACTION TUNING HARNESS")
    print("=" * 70)
    print(f"Route:       {args.route}")
    print(f"Model:       {call.model}")
    print(f"Endpoint:    {call.endpoint}")
    print(f"Effort:      {call.effort or 'None'}")
    print(f"Temperature: {call.temperature}")
    print(f"Max tokens:  {call.max_tokens}")
    print(f"Seed:        {args.seed}")
    print(f"Filter:      {args.length_filter or 'all segments'}")

    print("\nConnecting to database...")
    conn, user_id = get_rls_connection(args.user_id)
    print(f"Connected (RLS user: {user_id[:8]}...)")

    try:
        print(f"\nSelecting segment (seed={args.seed})...")
        sample = get_collapsed_segment(conn, args.seed, args.length_filter)
        print_segment_info(sample)

        if not sample.messages:
            print("\nERROR: No messages loaded for this segment. Exiting.")
            sys.exit(1)

        print("\nLoading extraction engine (prompts) and building payload...")
        engine = build_engine()
        memory_context = build_memory_context(conn, sample.messages)
        payload = build_payload(engine, sample, memory_context)
    finally:
        conn.close()

    print_payload_info(payload)
    print_conversation_preview(payload.user_prompt)

    print(f"\nCalling {call.model}...")
    try:
        llm_result = call_llm(
            messages=[
                {"role": "system", "content": payload.system_prompt},
                {"role": "user", "content": payload.user_prompt},
            ],
            model=call.model,
            endpoint=call.endpoint,
            api_key=call.api_key,
            max_tokens=call.max_tokens,
            temperature=call.temperature,
            effort=call.effort,
            timeout=call.timeout,
        )
    except Exception as exc:
        print_extracted_memories(ExtractionResult(
            segment=sample,
            memories=[],
            parsed_count=0,
            parse_state="call-failed",
            raw_response="",
            elapsed_ms=0,
            finish_reason="unknown",
            system_prompt_chars=len(payload.system_prompt),
            user_prompt_chars=len(payload.user_prompt),
            scope_offered=payload.global_scope_offered,
            attribution_blocks=count_attribution_blocks(payload.user_prompt),
            error=f"{type(exc).__name__}: {exc}",
        ))
        sys.exit(1)

    print_stats(llm_result, model=call.model)

    memories, parsed_count, parse_state = parse_extraction_response(
        llm_result.text, payload)

    result = ExtractionResult(
        segment=sample,
        memories=memories,
        parsed_count=parsed_count,
        parse_state=parse_state,
        raw_response=llm_result.text,
        elapsed_ms=llm_result.elapsed_ms,
        finish_reason=llm_result.finish_reason,
        system_prompt_chars=len(payload.system_prompt),
        user_prompt_chars=len(payload.user_prompt),
        scope_offered=payload.global_scope_offered,
        attribution_blocks=count_attribution_blocks(payload.user_prompt),
    )

    print_extracted_memories(result)

    if args.save or args.out:
        model_slug = call.model.split("/")[-1]
        json_report, md_text = build_reports(result, call, args)
        save_output(
            harness_name="extraction",
            json_data=json_report,
            markdown_text=md_text,
            model_slug=model_slug,
            out_dir=args.out,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
