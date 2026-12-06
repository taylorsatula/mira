#!/usr/bin/env python3
"""
Assessment Extraction Tuning Test: measure assessment-extraction prompt quality.

Picks a collapsed conversation segment out of Postgres, builds the assessment
messages exactly as production builds them, calls the model, and prints the
section-anchored signals parsed back out of the response. Read-only: no
database writes, no signals saved, no user model touched.

What it measures: step one of the user-model pipeline — the prompt pair in
`config/prompts/assessment_extraction_system.txt` +
`assessment_extraction_user.txt`, compiled and parsed by
`cns/services/assessment_extractor.py`.

Which production seam it hooks, and why: `AssessmentExtractor()` is constructed
for real (it needs no database, no Vault, and no event bus — its `LLMProvider`
comes from `get_llm_provider()` and is never called here), so the harness reads
the shipped templates, the shipped section vocabulary, the shipped anonymized
system prompt, and the shipped thinking-instruction addendum. The message
compiler (`_compile_system_prompt`, `_format_messages`, `_format_user_model`),
the user-template substitution, and the response parser
(`_parse_assessment_xml`) are then called on that instance, so the text sent to
the model and the parsing of its answer are the shipped code, not a copy. Only
the completion itself is the harness's own: it goes through
`harness_substrate.call_llm` so the route, temperature, effort, and token
budget stay visible and adjustable.

Replicated, deliberately, and only these:
- The message load: `SegmentCollapseHandler._load_segment_messages` is a private
  method of the collapse handler, which would need the whole app wired to
  construct. The SQL below mirrors its query and feeds the rows to the
  repository's own `ContinuumRepository._parse_message_rows`, so the row ->
  `Message` conversion (including the `content_type` reconstitution tag) is the
  shipped one.
- The upper time bound. Production's query has no `created_at <` clause because
  it runs while the segment is still the newest one in the continuum; for a
  segment collapsed months ago the same unbounded query would sweep in every
  later message, so the bound is restored here.

What makes a result untrustworthy:
- The completion does not run through `LLMProvider`, so there is no retry, no
  failover divert, and no lifecycle accounting. A transport error is reported
  as an error by this harness where production would have retried.
- `--with-model` supplies the *current* `last_synthesis_output`, not the user
  model as it stood when the segment collapsed. An old segment is therefore
  assessed against a newer model of the user than production would have used.
- Thinking traces appear only in the `reasoning` block type, and only when they
  exceed the inclusion threshold — a segment whose assistant turns carry no
  reasoning blocks measures a prompt the thinking instructions never reach.
- A segment is picked by `--seed` over a candidate list ordered by sentinel
  time. The candidate set moves as conversation accrues, so the same seed does
  not name the same segment across days.

Usage:
    python tests/protected/tuning_harnesses/assessment_extraction_tuning.py --seed 1
    python tests/protected/tuning_harnesses/assessment_extraction_tuning.py --seed 1 --without-user-model
    python tests/protected/tuning_harnesses/assessment_extraction_tuning.py --seed 1 --length long

Output (with --save):
    data/tuning_test_results/assessment_extraction/YYYY-MM-DD/json/*.json
"""

import argparse
import random
import string
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
from uuid import UUID

from psycopg.rows import dict_row

sys.path.insert(0, '.')

from cns.core.message import Message
from cns.infrastructure.continuum_repository import ContinuumRepository
from cns.services.assessment_extractor import AssessmentExtractor, AssessmentSignal, THINKING_INCLUSION_THRESHOLD
from harness_substrate import (
    LLMResult,
    add_llm_args,
    app_session_manager,
    add_output_args,
    call_llm,
    get_rls_connection,
    print_stats,
    resolve_call,
    save_output,
)

# Segment size in stored messages: short 1-25, medium 26-60, long 61+
LENGTH_FILTERS = {
    "short": (1, 25),
    "medium": (26, 60),
    "long": (61, float("inf")),
}

USER_TEMPLATE_FIELDS = {
    "anonymized_system_prompt",
    "user_model_observations",
    "section_id_list",
    "conversation_text",
}

THINKING_SLOT = "{{THINKING_BLOCK_INSTRUCTIONS}}"


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class SegmentSample:
    segment_id: str
    continuum_id: UUID
    sentinel_id: str
    sentinel_created_at: datetime
    message_count: int
    summary: str
    display_title: str
    messages: List[Message] = field(default_factory=list)


@dataclass
class ExtractionResult:
    segment: SegmentSample
    signals: List[AssessmentSignal]
    raw_response: str
    elapsed_ms: int
    sections_assessed: List[str] = field(default_factory=list)
    user_model_included: bool = False
    error: Optional[str] = None


# ============================================================================
# DATABASE (reads only)
# ============================================================================

def query(conn, sql: str, params: tuple = ()) -> List[Dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def list_collapsed_sentinels(conn) -> List[Dict]:
    """Every collapsed segment sentinel with its message count.

    The count covers the messages production would have handed the extractor:
    those strictly after the sentinel and strictly before the next boundary.
    """
    return query(conn, """
        WITH ordered AS (
            SELECT id, continuum_id, created_at, content, metadata,
                   LEAD(created_at) OVER (
                       PARTITION BY continuum_id ORDER BY created_at
                   ) AS next_boundary_at
            FROM messages
            WHERE metadata->>'is_segment_boundary' = 'true'
        )
        SELECT o.id, o.continuum_id, o.created_at, o.content, o.metadata,
               (SELECT count(*)
                  FROM messages m
                 WHERE m.continuum_id = o.continuum_id
                   AND m.created_at > o.created_at
                   AND (o.next_boundary_at IS NULL OR m.created_at < o.next_boundary_at)
                   AND COALESCE(m.metadata->>'is_segment_boundary', 'false') != 'true'
                   AND COALESCE(m.metadata->>'system_notification', 'false') != 'true'
               ) AS message_count
        FROM ordered o
        WHERE o.metadata->>'status' = 'collapsed'
        ORDER BY o.created_at ASC
    """)


def load_segment_rows(conn, continuum_id: UUID, sentinel_created_at: datetime,
                      next_boundary_at: Optional[datetime]) -> List[Dict]:
    """Mirror of `SegmentCollapseHandler._load_segment_messages`'s query.

    The upper bound is the one production gets for free by running at collapse
    time, when nothing later exists in the continuum yet.
    """
    sql = """
        SELECT * FROM messages
        WHERE continuum_id = %s
          AND created_at > %s
          {upper_bound}
          AND COALESCE(metadata->>'is_segment_boundary', 'false') != 'true'
          AND COALESCE(metadata->>'system_notification', 'false') != 'true'
        ORDER BY created_at ASC
    """
    if next_boundary_at is None:
        return query(conn, sql.format(upper_bound=""), (continuum_id, sentinel_created_at))
    return query(
        conn,
        sql.format(upper_bound="AND created_at < %s"),
        (continuum_id, sentinel_created_at, next_boundary_at),
    )


def get_user_model(conn, user_id: str) -> Optional[str]:
    """The same row `FeedbackTracker.get_last_synthesis_output` returns."""
    rows = query(conn, """
        SELECT last_synthesis_output
        FROM feedback_synthesis_tracking
        WHERE user_id = %s
    """, (user_id,))
    if rows and rows[0].get('last_synthesis_output'):
        return rows[0]['last_synthesis_output']
    return None


# ============================================================================
# SEGMENT SAMPLING
# ============================================================================

def get_collapsed_segment(conn, seed: int, length_filter: Optional[str] = None) -> SegmentSample:
    candidates = list_collapsed_sentinels(conn)
    if not candidates:
        raise RuntimeError("No collapsed segments found.")

    print(f"Found {len(candidates)} collapsed segments total")

    if length_filter:
        low, high = LENGTH_FILTERS[length_filter]
        candidates = [c for c in candidates if low <= c["message_count"] <= high]
        print(f"After {length_filter} filter ({low}-{high} messages): {len(candidates)} segments")
        if not candidates:
            raise RuntimeError(f"No segments match {length_filter} filter.")

    random.seed(seed)
    selected = random.choice(candidates)

    meta = selected["metadata"]
    continuum_id = selected["continuum_id"]
    sentinel_created_at = selected["created_at"]
    next_boundary = query(conn, """
        SELECT created_at FROM messages
        WHERE continuum_id = %s
          AND metadata->>'is_segment_boundary' = 'true'
          AND created_at > %s
        ORDER BY created_at ASC
        LIMIT 1
    """, (continuum_id, sentinel_created_at))
    next_boundary_at = next_boundary[0]["created_at"] if next_boundary else None

    rows = load_segment_rows(conn, continuum_id, sentinel_created_at, next_boundary_at)
    # Constructing the repository opens the app's connection pools; the
    # substrate's manager registers their close at exit.
    app_session_manager()
    messages = ContinuumRepository()._parse_message_rows(rows)

    summary = selected["content"]
    return SegmentSample(
        segment_id=meta.get("segment_id", "unknown"),
        continuum_id=continuum_id,
        sentinel_id=str(selected["id"]),
        sentinel_created_at=sentinel_created_at,
        message_count=len(messages),
        summary=(summary if isinstance(summary, str) else str(summary))[:200],
        display_title=meta.get("display_title", "untitled"),
        messages=messages,
    )


# ============================================================================
# PROMPT COMPOSITION
# ============================================================================

def build_messages(extractor: AssessmentExtractor, messages: List[Message],
                   user_model_xml: Optional[str]) -> tuple[str, str]:
    """Compile the (system, user) pair through the extractor's own methods.

    The placeholder check runs first: a template that asks for a field this
    function does not supply would either raise a KeyError or silently measure
    text the model never sees in production.
    """
    supplied = USER_TEMPLATE_FIELDS
    required = {name for _, name, _, _ in string.Formatter().parse(extractor._user_template) if name}
    if required != supplied:
        raise RuntimeError(
            "assessment_extraction_user.txt placeholders drifted from this harness: "
            f"template requires {sorted(required)}, harness supplies {sorted(supplied)}. "
            "Update build_messages() before trusting any measurement."
        )
    if THINKING_SLOT not in extractor._system_template:
        raise RuntimeError(
            f"assessment_extraction_system.txt no longer contains {THINKING_SLOT}; "
            "the thinking-inclusion branch of _compile_system_prompt cannot be measured."
        )

    system_prompt = extractor._compile_system_prompt(messages)
    user_prompt = extractor._user_template.format(
        anonymized_system_prompt=extractor._anonymized_prompt,
        user_model_observations=extractor._format_user_model(user_model_xml),
        section_id_list=extractor._section_list,
        conversation_text=extractor._format_messages(messages),
    )
    return system_prompt, user_prompt


# ============================================================================
# MAIN
# ============================================================================

def run_assessment(args) -> ExtractionResult:
    conn, user_id = get_rls_connection()

    extractor = AssessmentExtractor()
    sections = [s.section_id for s in extractor._sections]
    print(f"\nAssessable sections: {', '.join(sections)}")

    segment = get_collapsed_segment(conn, args.seed, args.length)
    print(f"\nSelected segment: {segment.display_title}")
    print(f"  ID: {segment.segment_id}")
    print(f"  Sentinel: {segment.sentinel_id} at {segment.sentinel_created_at}")
    print(f"  Messages: {segment.message_count}")

    thinking_pct = extractor._calculate_thinking_percentage(segment.messages)
    print(
        f"  Thinking content: {thinking_pct:.1%} "
        f"(threshold {THINKING_INCLUSION_THRESHOLD:.0%}, "
        f"{'included' if thinking_pct >= THINKING_INCLUSION_THRESHOLD else 'excluded'})"
    )

    user_model_xml = None
    if not args.without_user_model:
        user_model_xml = get_user_model(conn, user_id)
        print(f"  User model: {'loaded' if user_model_xml else 'not available'}")

    system_prompt, user_prompt = build_messages(extractor, segment.messages, user_model_xml)
    print(f"\nPrompt sizes: system={len(system_prompt):,} chars, user={len(user_prompt):,} chars"
          f" (session-prompt block {len(extractor._anonymized_prompt):,} chars)")

    call = resolve_call(args)
    print(
        f"Calling {call.model} on route '{args.route}' "
        f"(temp={call.temperature}, effort={call.effort}, max_tokens={call.max_tokens})..."
    )

    try:
        result: LLMResult = call_llm(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=call.model,
            endpoint=call.endpoint,
            api_key=call.api_key,
            max_tokens=call.max_tokens,
            temperature=call.temperature,
            effort=call.effort,
            timeout=call.timeout,
        )
    except Exception as e:
        return ExtractionResult(
            segment=segment, signals=[], raw_response="",
            elapsed_ms=0, sections_assessed=sections, error=str(e)
        )

    print_stats(result, model=call.model)

    signals = extractor._parse_assessment_xml(
        result.text,
        segment_id=UUID(segment.segment_id),
        continuum_id=segment.continuum_id,
    )

    return ExtractionResult(
        segment=segment,
        signals=signals,
        raw_response=result.text,
        elapsed_ms=result.elapsed_ms,
        sections_assessed=sections,
        user_model_included=user_model_xml is not None,
    )


def print_result(result: ExtractionResult) -> None:
    print(f"\n{'='*70}")
    print(f"ASSESSMENT RESULT  ({result.elapsed_ms}ms)")
    print(f"{'='*70}")

    if result.error:
        print(f"\nERROR: {result.error}")
        return

    print(f"\nSignals extracted: {len(result.signals)}")
    if result.user_model_included:
        print("User model context: included")

    by_section: Dict[str, List[AssessmentSignal]] = {}
    for s in result.signals:
        by_section.setdefault(s.section_id, []).append(s)

    for section_id in result.sections_assessed:
        signals = by_section.get(section_id, [])
        if not signals:
            print(f"\n  [{section_id}] - no signals (contextual pass)")
            continue

        for sig in signals:
            mark = {"alignment": "+", "misalignment": "-", "contextual_pass": "~"}.get(sig.signal_type, "?")
            print(f"\n  [{section_id}] {mark} {sig.signal_type} ({sig.strength})")
            for line in sig.evidence.split('\n'):
                while len(line) > 76:
                    print(f"    {line[:76]}")
                    line = line[76:]
                print(f"    {line}")

    unknown_sections = sorted(set(by_section) - set(result.sections_assessed))
    if unknown_sections:
        print(f"\n  WARNING: signals anchored to non-assessable sections: {', '.join(unknown_sections)}")

    print(f"\n{'-'*70}")
    print("RAW RESPONSE:")
    print(f"{'-'*70}")
    print(result.raw_response)


def save_result(result: ExtractionResult, args) -> None:
    data = {
        "segment_id": result.segment.segment_id,
        "sentinel_id": result.segment.sentinel_id,
        "display_title": result.segment.display_title,
        "message_count": result.segment.message_count,
        "route": args.route,
        "signal_count": len(result.signals),
        "elapsed_ms": result.elapsed_ms,
        "user_model_included": result.user_model_included,
        "error": result.error,
        "signals": [
            {
                "type": s.signal_type,
                "section": s.section_id,
                "strength": s.strength,
                "evidence": s.evidence,
            }
            for s in result.signals
        ],
        "raw_response": result.raw_response,
    }

    save_output(
        harness_name="assessment_extraction",
        json_data=data,
        out_dir=args.out,
    )


def main():
    parser = argparse.ArgumentParser(description="Assessment extraction tuning harness")

    parser.add_argument("--seed", type=int, default=1, help="Seed for deterministic segment selection")
    parser.add_argument("--length", choices=["short", "medium", "long"],
                        help="Segment size filter in messages (short 1-25, medium 26-60, long 61+)")
    parser.add_argument("--without-user-model", action="store_true",
                        help="Omit the user model, which production always supplies when one exists")

    add_llm_args(parser, default_route="assessment")
    add_output_args(parser)

    args = parser.parse_args()

    result = run_assessment(args)
    print_result(result)

    if args.save:
        save_result(result, args)


if __name__ == "__main__":
    main()
