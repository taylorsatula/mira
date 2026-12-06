"""
Segment Summary Tuning Test: measure the segment-summary prompt on real segments.

Picks collapsed segments by seeded random selection, rebuilds the exact prompt
`SummaryGenerator` would build for each one, sends it to the `batch` route's
endpoint, and parses the response with the summarizer's own parser. Read-only:
it issues SELECTs and one chat-completion POST, and writes nothing to the
database.

## What it measures

The prompt text, not the service. Each run prints the two messages the
production summarizer would send (system prompt with the user-local date
anchor, user prompt with previous traces, conversation digest, and tools used),
the model's answer, and the components `_extract_summary_components` derives
from it. Next to that it prints the summary the live collapse actually stored,
so a prompt or model change can be judged against a known-good row.

## Production seams it calls instead of copying

- `SummaryGenerator(repository=ContinuumRepository())` — constructed for its
  prompt table and pure methods only. No summarizer thread, scheduler, or event
  bus is involved, and `generate_response` is never reached, so the harness can
  run while the instance serves.
- `SummaryGenerator.PROMPTS[SummaryType.SEGMENT]` — the two prompt templates as
  `_load_prompts` loaded them, which is also the placeholder contract: the
  system template takes `{current_time}`, the user template takes
  `{previous_summaries}`, `{conversation_text}`, and `{tools_used}`. A template
  gaining a placeholder it is not given raises `KeyError` here exactly as it
  would in production.
- `SummaryGenerator._prepare_prompt` — conversation digest, previous-trace
  block, and tools line.
- `SummaryGenerator._get_segment_time` — the `{current_time}` anchor, converted
  to the user's timezone from the first message's timestamp.
- `SummaryGenerator._extract_summary_components` — tag validation. It raises
  `ValueError` when `<mira:display_title>` is missing, defaults an invalid
  complexity to 2, and leaves a missing precis empty; the harness records which
  of those happened rather than re-deciding them.
- `ContinuumRepository._parse_message_rows` and `find_collapsed_segments` — row
  to `Message` reconstitution (including the `content_type` JSON identity tag)
  and the previous-trace lookup.

## What it must mirror, and why

- **Route**: `generate_summary` calls `generate_response(..., model_config="batch")`,
  so the harness default route is `batch`; `--route` overrides it to measure a
  candidate model. Temperature default 1.0 matches `config.api.temperature`.
- **Segment message loading**: `SegmentCollapseHandler._load_segment_messages`
  owns this query and it is a method of the handler, which cannot be built
  without the orchestrator. `load_segment_messages()` below repeats its SQL and
  hands the rows to the repository's parser, so the divergence is one query
  string rather than a second formatting pipeline, plus one added bound: a
  replay of an old sentinel must stop at the next segment boundary, since that
  handler's unbounded read is exact only for the newest sentinel. CROSS-FILE-COUPLING:
  a change to that handler method's filters must be mirrored here.
- **Tools used**: `_generate_summary` passes `sentinel.metadata['tools_used']`,
  the list the orchestrator stamped at turn time, so the harness reads the same
  key. It does not re-derive tools from message blocks.

## What makes a result untrustworthy

- The POST goes through `harness_substrate.call_llm`, not `LLMProvider`, so the
  retry/backoff, stall handling, and failover target of the live path are
  absent. The wire body is model, messages, max_tokens, temperature, and
  reasoning_effort and nothing else. A response produced here is evidence about
  the prompt and the model, never about the transport.
- The request is bounded by `--timeout`, which defaults to production's own
  HTTP bound (`config.api.timeout`), but production puts up to
  `provider_retry_max_attempts` retries behind that bound and this harness has
  none. A route that stalls once is a timeout here and a success there; re-run
  before reading a single timeout as a prompt failure.
- Production catches `ContextOverflowError` and falls back to hierarchical
  summarization (`_chunk_messages`, `_summarize_chunk`,
  `_synthesize_chunk_summaries`). The harness has no such fallback: an oversized
  segment either fits the endpoint's window or fails there. A failure on a long
  segment says nothing about the chunked path, which this harness never runs.
- Previous traces are filtered to those created before the target sentinel.
  `find_collapsed_segments` returns the five most recent collapsed sentinels
  with no lower bound, which is right while collapse runs live (the target is
  still active and therefore uncollapsed) but wrong for a replay, where later
  collapses would be fed in as history.
- The stored row was produced by whatever prompt was deployed when that segment
  collapsed. It is a comparison point, not ground truth for the current
  template. Its prose is the sentinel message's `content`; the metadata carries
  `display_title`, `precis`, and `complexity_score`, and most collapsed
  sentinels carry no `precis` at all, so the precis comparison is usually
  empty-to-generated. `segment_turn_count` is likewise absent on some
  sentinels; a length-filtered run reports how many it excluded for that
  reason rather than counting them as zero-turn segments.
- `_get_segment_time` reads the user's timezone through `get_user_preferences`,
  which falls back to UTC when the preferences read fails. On that fallback the
  date anchor is shifted and the prompt is not the one production would build.

Usage:
    # One segment, default route (batch)
    python tests/protected/tuning_harnesses/segment_summary_tuning.py --seed 1

    # Three short segments on a candidate model on another configured route
    python tests/protected/tuning_harnesses/segment_summary_tuning.py --seed 1 \
      --limit 3 --short --route other

    # Custom system prompt (variant testing)
    python tests/protected/tuning_harnesses/segment_summary_tuning.py --seed 1 \
      --system-prompt config/prompts/variants/segment_summary_v2.txt

Output (with --save, or --out to pick the directory):
    - data/tuning_test_results/segment_summary/YYYY-MM-DD/md/segment_summary_HHMMSS.md
    - data/tuning_test_results/segment_summary/YYYY-MM-DD/json/segment_summary_HHMMSS.json
"""

import argparse
import random
import re
import sys
from typing import Optional

from harness_substrate import (
    app_session_manager,
    add_llm_args,
    add_output_args,
    call_llm,
    load_prompt,
    print_stats,
    resolve_call,
    save_output,
    setup_app_user_context,
)

from cns.infrastructure.continuum_repository import ContinuumRepository
from cns.services.summary_generator import SummaryGenerator, SummaryType
from config import config


DEFAULT_SYSTEM_PROMPT = "config/prompts/segment_summary_system.txt"
DEFAULT_USER_PROMPT = "config/prompts/segment_summary_user.txt"

# `generate_summary` routes the summarizer on model_config="batch".
DEFAULT_ROUTE = "batch"

LENGTH_FILTERS = {
    "short": (1, 5),
    "medium": (6, 20),
    "long": (21, 9999),
}


# ============================================================================
# SEGMENT SELECTION AND LOADING
# ============================================================================

def load_segment_messages(
    repo: ContinuumRepository,
    user_id: str,
    continuum_id: str,
    sentinel,
) -> list:
    """Load the messages belonging to one segment, as `Message` objects.

    Mirrors `SegmentCollapseHandler._load_segment_messages` with one added
    bound. That method reads every message after the sentinel rows unfiltered,
    which is exact while collapse runs live because the sentinel being
    collapsed is the newest one in the continuum. A replay reads a sentinel
    that has successors, so the read is bounded by the next segment boundary's
    timestamp; without that bound the segment swallows every later segment in
    the continuum.
    """
    db = repo.get_user_db_client(user_id)

    next_boundaries = db.execute_query(
        """
        SELECT created_at FROM messages
        WHERE continuum_id = %s
            AND metadata->>'is_segment_boundary' = 'true'
            AND created_at > %s
        ORDER BY created_at ASC
        LIMIT 1
        """,
        (continuum_id, sentinel.created_at),
    )

    if next_boundaries:
        rows = db.execute_query(
            """
            SELECT * FROM messages
            WHERE continuum_id = %s
                AND created_at > %s
                AND created_at < %s
                AND COALESCE(metadata->>'is_segment_boundary', 'false') != 'true'
                AND COALESCE(metadata->>'system_notification', 'false') != 'true'
            ORDER BY created_at ASC
            """,
            (continuum_id, sentinel.created_at, next_boundaries[0]["created_at"]),
        )
    else:
        rows = db.execute_query(
            """
            SELECT * FROM messages
            WHERE continuum_id = %s
                AND created_at > %s
                AND COALESCE(metadata->>'is_segment_boundary', 'false') != 'true'
                AND COALESCE(metadata->>'system_notification', 'false') != 'true'
            ORDER BY created_at ASC
            """,
            (continuum_id, sentinel.created_at),
        )

    return repo._parse_message_rows([dict(row) for row in rows])


def load_previous_traces(
    repo: ContinuumRepository,
    user_id: str,
    continuum_id: str,
    sentinel,
) -> list:
    """The collapsed sentinels that existed when this segment collapsed.

    `SegmentCollapseHandler._generate_summary` reads
    `find_collapsed_segments(continuum_id, user_id, limit=5)`, which takes the
    five newest collapsed sentinels with no lower bound. That is exact during a
    live collapse, where the sentinel being summarized is among the newest. A
    replay runs with every sentinel already collapsed, so the same call returns
    segments that came after the one being replayed and the five that preceded
    it are dropped — silently, because an empty list renders the same
    `{previous_summaries}` placeholder block production fills. The bound below
    restores the five traces that preceded this sentinel, parsed by the
    repository's own row parser.
    """
    rows = repo.get_user_db_client(user_id).execute_query(
        """
        SELECT * FROM messages
        WHERE continuum_id = %s
            AND metadata->>'is_segment_boundary' = 'true'
            AND metadata->>'status' = 'collapsed'
            AND created_at < %s
        ORDER BY created_at DESC
        LIMIT 5
        """,
        (str(continuum_id), sentinel.created_at),
    )
    if rows:
        rows.reverse()
    return repo._parse_message_rows(rows)


def select_segments(
    repo: ContinuumRepository,
    user_id: str,
    seed: int,
    limit: int,
    length_filter: Optional[str] = None,
) -> list[dict]:
    """Pick collapsed segments deterministically and load each one's material."""
    db = repo.get_user_db_client(user_id)
    sentinel_rows = db.execute_query(
        """
        SELECT * FROM messages
        WHERE metadata->>'is_segment_boundary' = 'true'
            AND metadata->>'status' = 'collapsed'
        ORDER BY created_at ASC
        """
    )

    if not sentinel_rows:
        print("No collapsed segments found.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(sentinel_rows)} collapsed segments total")

    if length_filter:
        low, high = LENGTH_FILTERS[length_filter]
        with_turns = [row for row in sentinel_rows
                      if (row.get("metadata") or {}).get("segment_turn_count") is not None]
        without_turns = len(sentinel_rows) - len(with_turns)
        sentinel_rows = [
            row for row in with_turns
            if low <= row["metadata"]["segment_turn_count"] <= high
        ]
        print(
            f"After {length_filter} filter: {len(sentinel_rows)} segments "
            f"({without_turns} excluded for carrying no segment_turn_count)"
        )
        if not sentinel_rows:
            print(f"No segments match {length_filter} filter.", file=sys.stderr)
            sys.exit(1)

    random.seed(seed)
    random.shuffle(sentinel_rows)
    selected_rows = sentinel_rows[:limit]

    results = []
    for row in selected_rows:
        continuum_id = str(row["continuum_id"])
        sentinel = repo._parse_message_rows([dict(row)])[0]

        messages = load_segment_messages(repo, user_id, continuum_id, sentinel)
        if not messages:
            print(
                f"Segment {sentinel.id} has no messages between sentinels; skipping.",
                file=sys.stderr,
            )
            continue

        previous_summaries = load_previous_traces(repo, user_id, continuum_id, sentinel)
        if not previous_summaries:
            print(
                f"  {sentinel.id}: no earlier collapsed sentinel in this continuum; "
                "the {previous_summaries} block renders its empty placeholder",
                file=sys.stderr,
            )

        results.append({
            "sentinel": sentinel,
            "continuum_id": continuum_id,
            "messages": messages,
            "previous_summaries": previous_summaries,
        })

    return results


# ============================================================================
# PROMPT ASSEMBLY
# ============================================================================

def build_prompts(
    generator: SummaryGenerator,
    segment_data: dict,
    system_prompt_path: Optional[str],
    user_prompt_path: Optional[str],
) -> tuple[str, str]:
    """Assemble the system and user messages the summarizer would send.

    With no overrides the user text comes from `_prepare_prompt` untouched. A
    variant template is formatted here with the same values that method would
    have supplied, so a variant still fails on a placeholder it is not given.
    """
    prompt_config = generator.PROMPTS[SummaryType.SEGMENT]
    messages = segment_data["messages"]
    sentinel = segment_data["sentinel"]
    tools_used = sentinel.metadata.get("tools_used", [])

    if user_prompt_path is None:
        user_template = prompt_config.user_template
        user_text = generator._prepare_prompt(
            messages,
            SummaryType.SEGMENT,
            prompt_config,
            tools_used,
            segment_data["previous_summaries"],
        )
    else:
        user_template = load_prompt(user_prompt_path, label="user prompt")
        user_text = user_template.format(
            conversation_text=generator._format_messages_for_llm(messages),
            previous_summaries=generator._format_previous_summaries(
                segment_data["previous_summaries"]
            ),
            tools_used="None" if not tools_used else ", ".join(tools_used),
        )

    system_template = prompt_config.system_prompt
    if system_prompt_path is not None:
        system_template = load_prompt(system_prompt_path, label="system prompt")

    system_text = system_template.format(
        current_time=generator._get_segment_time(messages)
    )

    return system_text, user_text


# ============================================================================
# OUTPUT INSPECTION
# ============================================================================

def inspect_output(generator: SummaryGenerator, output: str) -> dict:
    """Parse the response with the summarizer's own parser.

    `_extract_summary_components` raises when `<mira:display_title>` is absent,
    which is the failure that sends a segment into the collapse retry budget.
    That raise is recorded, not swallowed: an unusable response is a result.
    """
    try:
        result = generator._extract_summary_components(output)
    except ValueError as exc:
        return {
            "usable": False,
            "error": str(exc),
            "synopsis": None,
            "display_title": None,
            "precis": None,
            "complexity": None,
            "precis_sentence_count": 0,
            "observations": ["_extract_summary_components raised: display_title missing"],
        }

    observations = []
    if result.complexity not in (0.5, 1, 2, 3):
        observations.append("complexity outside {0.5, 1, 2, 3}")
    if not result.precis:
        observations.append("precis empty")

    sentences = [s.strip() for s in re.split(r"[.!?]+", result.precis) if s.strip()]
    if result.precis and len(sentences) != 2:
        observations.append(f"precis has {len(sentences)} sentences (prompt requires 2)")
    if result.display_title and len(result.display_title.split()) > 8:
        observations.append(
            f"display_title has {len(result.display_title.split())} words (prompt caps at 8)"
        )
    if not result.synopsis:
        observations.append("synopsis (clean text) is empty")

    return {
        "usable": True,
        "error": None,
        "synopsis": result.synopsis,
        "display_title": result.display_title,
        "precis": result.precis,
        "complexity": result.complexity,
        "precis_sentence_count": len(sentences),
        "observations": observations,
    }


# ============================================================================
# RUNNER
# ============================================================================

def run_summary(
    args,
    generator: SummaryGenerator,
    call,
    segment_data: dict,
    index: int,
) -> dict:
    """Generate one summary and compare it against the stored row."""
    sentinel = segment_data["sentinel"]
    messages = segment_data["messages"]

    system_text, user_text = build_prompts(
        generator,
        segment_data,
        args.system_prompt,
        args.user_prompt,
    )

    stored = {
        "title": sentinel.metadata.get("display_title"),
        # The segment's prose is the sentinel message's content: the collapse
        # writes `content=summary` and stores only the two-sentence precis in
        # metadata. Most collapsed sentinels carry no precis at all.
        "precis": sentinel.metadata.get("precis"),
        "complexity": sentinel.metadata.get("complexity_score"),
        "synopsis": sentinel.content if isinstance(sentinel.content, str) else str(sentinel.content),
        "tools_used": sentinel.metadata.get("tools_used", []),
        "segment_end_time": sentinel.metadata.get("segment_end_time"),
        "summary_generated_at": sentinel.metadata.get("summary_generated_at"),
        "processing_failed": sentinel.metadata.get("processing_failed"),
    }

    if not args.quiet:
        print(f"\n{'=' * 60}")
        print(f"SEGMENT {index + 1}")
        print(f"{'=' * 60}")
        print(f"Sentinel: {sentinel.id}")
        print(f"Stored title: {stored['title']}")
        print(f"Stored complexity: {stored['complexity']}")
        print(f"Stored precis: {stored['precis'] or '(none)'}")
        print(f"Stored generated at: {stored['summary_generated_at']}")
        print(f"Messages: {len(messages)}")
        print(f"Turns (metadata): {sentinel.metadata.get('segment_turn_count')}")
        print(f"Previous traces: {len(segment_data['previous_summaries'])}")
        print(f"Tools used: {', '.join(stored['tools_used']) or 'None'}")
        anchor = next(
            (line for line in system_text.splitlines() if "Current time" in line),
            "(no current_time line in system prompt)",
        )
        print(f"Anchor: {anchor}")
        print(f"System prompt words: ~{len(system_text.split())}")
        print(f"User prompt words: ~{len(user_text.split())}")
        print("-" * 60)

    result = call_llm(
        messages=[
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ],
        model=call.model,
        endpoint=call.endpoint,
        api_key=call.api_key,
        max_tokens=call.max_tokens,
        temperature=call.temperature,
        effort=call.effort,
        timeout=call.timeout,
    )

    inspection = inspect_output(generator, result.text)

    if not args.quiet:
        print(f"\n=== OUTPUT ===\n")
        print(result.text or "(empty content)")
        print_stats(result, model=call.model)

        if not inspection["usable"]:
            print(f"\nUNUSABLE: {inspection['error']}")
        else:
            print(f"\nParsed components:")
            print(f"  Title: {inspection['display_title']}")
            print(f"  Complexity: {inspection['complexity']}")
            print(f"  Precis: {inspection['precis']}")
            print(f"  Synopsis chars: {len(inspection['synopsis'] or '')}")
        if inspection["observations"]:
            print("\nObservations:")
            for observation in inspection["observations"]:
                print(f"  - {observation}")

    return {
        "segment_index": index,
        "sentinel_id": str(sentinel.id),
        "stored": stored,
        "generated": {
            "raw_output": result.text,
            "reasoning": result.reasoning,
            **inspection,
        },
        "stats": {
            "finish_reason": result.finish_reason,
            "elapsed_ms": result.elapsed_ms,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
        },
        "config": {
            "message_count": len(messages),
            "previous_summary_count": len(segment_data["previous_summaries"]),
            "system_prompt_words": len(system_text.split()),
            "user_prompt_words": len(user_text.split()),
        },
    }


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Segment summary tuning test harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tests/protected/tuning_harnesses/segment_summary_tuning.py --seed 1
  python tests/protected/tuning_harnesses/segment_summary_tuning.py --seed 1 --limit 3
  python tests/protected/tuning_harnesses/segment_summary_tuning.py --seed 1 --route other
  python tests/protected/tuning_harnesses/segment_summary_tuning.py --seed 1 --long
        """,
    )
    add_llm_args(parser, default_route=DEFAULT_ROUTE)
    add_output_args(parser)
    parser.add_argument("--system-prompt", type=str, default=None,
                        help=f"Path to system prompt (default: {DEFAULT_SYSTEM_PROMPT})")
    parser.add_argument("--user-prompt", type=str, default=None,
                        help=f"Path to user prompt (default: {DEFAULT_USER_PROMPT})")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed for segment selection (default: 1)")
    parser.add_argument("--limit", type=int, default=1,
                        help="Number of segments to test (default: 1)")
    parser.add_argument("--short", action="store_const", const="short", dest="length_filter",
                        help="Only segments with 1-5 turns")
    parser.add_argument("--medium", action="store_const", const="medium", dest="length_filter",
                        help="Only segments with 6-20 turns")
    parser.add_argument("--long", action="store_const", const="long", dest="length_filter",
                        help="Only segments with 21+ turns")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-segment detail; print only the roll-up")
    args = parser.parse_args()

    call = resolve_call(args)

    user_id = setup_app_user_context()
    # Constructing the repository opens the app's connection pools; the
    # substrate's manager registers their close at exit.
    app_session_manager()
    repo = ContinuumRepository()
    generator = SummaryGenerator(repository=repo)

    segments = select_segments(repo, user_id, args.seed, args.limit, args.length_filter)

    print(f"Selected {len(segments)} segment(s) for testing.\n")
    print(f"Model: {call.model}")
    print(f"Endpoint: {call.endpoint}")
    print(f"Effort: {call.effort}")
    print(f"Max tokens: {call.max_tokens}")

    all_results = []
    for i, segment_data in enumerate(segments):
        all_results.append(run_summary(args, generator, call, segment_data, i))

    unusable = sum(1 for r in all_results if not r["generated"]["usable"])
    total_observations = sum(len(r["generated"]["observations"]) for r in all_results)
    print(f"\n{'=' * 60}")
    print(
        f"SUMMARY: {len(all_results)} segment(s), {unusable} unusable, "
        f"{total_observations} observation(s)"
    )
    print(f"{'=' * 60}")

    if args.save or args.out:
        model_slug = call.model.split("/")[-1]
        save_output(
            harness_name="segment_summary",
            json_data={
                "config": {
                    "route": args.route,
                    "model": call.model,
                    "endpoint": call.endpoint,
                    "effort": call.effort,
                    "temperature": call.temperature,
                    "max_tokens": call.max_tokens,
                    "seed": args.seed,
                    "limit": args.limit,
                    "length_filter": args.length_filter,
                },
                "results": all_results,
            },
            markdown_text="\n".join([
                "# Segment Summary Tuning Test",
                "",
                f"**Route**: {args.route}",
                f"**Model**: {call.model}",
                f"**Seed**: {args.seed}",
                f"**Segments**: {len(all_results)}",
                f"**Unusable**: {unusable}",
                "",
            ] + [
                "\n".join([
                    f"## Segment {r['segment_index'] + 1}",
                    "",
                    f"**Sentinel**: {r['sentinel_id']}",
                    f"**Stored title**: {r['stored']['title']}",
                    f"**Generated title**: {r['generated']['display_title']}",
                    f"**Complexity**: {r['generated']['complexity']}",
                    f"**Precis**: {r['generated']['precis']}",
                    f"**Observations**: {', '.join(r['generated']['observations']) or 'None'}",
                    f"**Unusable**: {r['generated']['error'] or 'no'}",
                    "",
                    "### Raw Output",
                    "",
                    r["generated"]["raw_output"],
                    "",
                    f"**Tokens**: {r['stats']['prompt_tokens']} in / {r['stats']['completion_tokens']} out",
                    f"**Elapsed**: {r['stats']['elapsed_ms']}ms",
                    "",
                ])
                for r in all_results
            ]),
            model_slug=model_slug,
            out_dir=args.out,
        )


if __name__ == "__main__":
    main()
