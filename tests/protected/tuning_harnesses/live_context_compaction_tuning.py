#!/usr/bin/env python3
"""
Live context compaction tuning harness: measure the brief the shipped compactor produces.

It picks one range of active-segment history, renders it the way the compaction
service renders it, runs the two production prompts against one endpoint, and
checks the returned brief against the output contract the system prompt states.
Read-only: nothing here writes to Postgres or Valkey.

What is measured, and against what
----------------------------------
The subject is `cns/services/live_context_compaction_service.py` — the models,
prompt text, prompts' required structure, and message rendering all come from
the application, not from copies held here:

* `format_messages_for_live_compaction()` — called directly. Role-tag XML,
  HTML escaping, tool-result truncation at `TOOL_TEXT_TRUNCATION_LIMIT`,
  assistant tool calls rendered with their arguments, and the skip of segment
  boundaries and system notifications all come from the shipped function.
* `wrap_report()` — called directly, fed a real `LiveContextCompactionArtifact`,
  so the tag attributes, header sentence, precedence sentence, and the
  `continuum_tool` recovery instruction are the production string.
* `LiveCompactionRange`, `LiveContextCompactionArtifact`, and
  `LiveContextCompactionStore` — the production dataclasses and the production
  Valkey reader. A prior brief loaded from the live store is read through
  `LiveContextCompactionArtifact.from_dict`, so the harness resumes from
  exactly the fields the app writes.
* Both prompt templates load through `config.prompts.loader.load_prompt()`,
  the sanctioned reader, when the default prompt is used.
* Range reads go through `ContinuumRepository.find_active_segment()` and
  `ContinuumRepository.load_messages_for_live_compaction_range()`, so the row
  predicates (boundary and notification exclusion, half-open window, ordering)
  are the production ones.
* The required sections and bullets are parsed out of the rendered system
  prompt's "Output exactly this structure" block rather than transcribed here,
  so the validator tracks whatever the prompt demands — including a
  `--system-prompt` variant.

Two replicas remain, each because calling in would drag the harness into
service construction or a write:

* `select_production_range()` re-derives `LiveContextCompactionService.select_range()`.
  The method needs a constructed service (an `LLMProvider`, a thread pool) and,
  on a stale artifact, calls `store.clear()` — a Valkey delete. The harness
  performs the same repository reads, the same
  `config.api.compaction_raw_user_turns_to_preserve` cut, and the same
  prior-artifact continuity rule, then ignores a mismatched artifact instead of
  deleting it. CROSS-FILE-COUPLING: a change to select_range's predicate,
  cut, or boundary propagation must be mirrored here.
* `build_compactor_messages()` re-derives
  `LiveContextCompactionService._build_compactor_messages()` — a private method
  on the same service. The harness also asserts that neither template carries a
  placeholder production does not fill, which is the drift this replica can
  suffer.

Selection modes
---------------
Auto (default) follows production: one continuum's active or paused segment,
with the newest N user turns preserved raw. `--seed/--limit` spreads the same
selection over a shuffled sample of every live segment on the install, which is
a tuning convenience production has no equivalent of.

Window (`--window-start/--window-end/--continuum-id`) compacts an explicit
half-open date range. This exists because the useful tuning question is
"where should the interval break?", and a collapsed segment's boundaries are
the only historical interval boundaries an install has. It reads through the
production range loader, so its message set matches production's; it is not a
production path. Its `covered_end` is the last message in the window, so a
window that resumes from a brief must extend past that brief's `covered_end`
or it selects nothing.

Chained compaction
------------------
`--repeat` resumes a rolling brief. The prior artifact comes from
`--prior-brief-path` (the JSON that `LiveContextCompactionArtifact.to_dict()`
writes, which is what the app persists) or from `--prior-brief-from-store`
(the live Valkey artifact for the user). `--brief-output-path` writes the
updated artifact in that same JSON shape, so its output is the input of the
next run. Auto mode starts the new range at the prior artifact's `covered_end`
and keeps its `covered_start`, which is production's continuity rule.

What makes a result untrustworthy
---------------------------------
* The route, not the app, is the thing under test. The default `--route batch`
  is the route the service calls; any other `--route` measures a candidate
  model and its output is a comparison, never this install's compaction. Read a
  quality comparison across routes, never as this install's compaction quality.
* A first-compaction measurement on an install that already holds an artifact:
  auto mode with no prior brief supplied behaves as an empty store, so what it
  produces is the brief a fresh segment would get, not the next brief this
  segment would get. Pass `--prior-brief-from-store` for the real continuation.
* A prior artifact whose `segment_id` no longer matches the live segment is
  ignored here and deleted in production. A run that prints that warning is
  measuring a first compaction.
* Window mode over a collapsed segment measures a compaction that never
  happened at that boundary, with the whole range's raw turns visible.
* Validation is structural only: sections present, bullets filled, TOOLS USED
  parsing as a JSON array. A brief can satisfy every check and still invent
  facts; nothing here reads the range back to compare.
* Auto mode needs a live segment. An install whose segments are all collapsed
  has none, so `--continuum-id` auto selection finds nothing, the harness says
  so and exits, and `select_production_range()` goes unmeasured — window mode
  is then the only path that runs.
* The range is one continuum chosen by seed or by flag. A single warning-free
  brief says nothing about the other 477 segments.

Usage
-----
    # Auto mode: production range selection for one live continuum
    python tests/protected/tuning_harnesses/live_context_compaction_tuning.py --continuum-id <uuid>

    # Auto mode: three continuums from a shuffled sample of live segments
    python tests/protected/tuning_harnesses/live_context_compaction_tuning.py --seed 1 --limit 3

    # Window mode: a collapsed segment's own interval boundaries
    python tests/protected/tuning_harnesses/live_context_compaction_tuning.py \
        --continuum-id <uuid> --window-start 2026-12-05T23:27:05Z --window-end 2026-12-06T07:55:56Z

    # Rolling compaction: resume the live artifact, keep the updated one
    python tests/protected/tuning_harnesses/live_context_compaction_tuning.py \
        --continuum-id <uuid> --repeat --prior-brief-from-store --brief-output-path /tmp/brief.json

    # Rolling compaction: resume the saved artifact instead
    python tests/protected/tuning_harnesses/live_context_compaction_tuning.py \
        --continuum-id <uuid> --repeat --prior-brief-path /tmp/brief.json

    # A local OpenAI-compatible model with no API key
    python tests/protected/tuning_harnesses/live_context_compaction_tuning.py --continuum-id <uuid> \
        --endpoint http://localhost:11434/v1/chat/completions --model qwen3:1.7b --no-api-key

    # A prompt variant outside config/prompts/
    python tests/protected/tuning_harnesses/live_context_compaction_tuning.py --continuum-id <uuid> \
        --system-prompt config/prompts/variants/live_context_compaction_system_v2.txt

Artifacts (`--save`, or `--out <dir>` to place them elsewhere) carry the
rendered prompt sizes, the range, the raw and wrapped brief, the artifact
payload production would store, and the validation report.
"""
import argparse
import json
import random
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from psycopg.rows import dict_row

from harness_substrate import (
    app_session_manager,
    add_llm_args,
    add_output_args,
    call_llm,
    get_rls_connection,
    load_prompt as load_prompt_file,
    print_stats,
    resolve_call,
    resolve_user_id,
    save_output,
)
from cns.infrastructure.continuum_repository import ContinuumRepository
from cns.services.live_context_compaction_service import (
    LiveCompactionRange,
    LiveContextCompactionArtifact,
    LiveContextCompactionStore,
    format_messages_for_live_compaction,
    wrap_report,
)
from config.config_manager import config
from config.prompts.loader import load_prompt as load_production_prompt
from utils.timezone_utils import format_utc_iso, parse_utc_time_string, utc_now
from utils.user_context import set_current_user_id


# ============================================================================
# CONSTANTS
# ============================================================================

SYSTEM_PROMPT_NAME = "live_context_compaction_system.txt"
USER_PROMPT_NAME = "live_context_compaction_user.txt"

CONTRACT_MARKER = "Output exactly this structure"

# The output-contract block is the only place in the prompt whose lines carry no
# lowercase letters: section headers are upper case and end in a colon, bullets
# are "- Label:" with the label capitalized.
SECTION_LINE_RE = re.compile(r"^([^a-z]+):$")
BULLET_LINE_RE = re.compile(r"^- ([^:]+):$")
PLACEHOLDER_RE = re.compile(r"\{([a-z_]+)\}")
FENCE_RE = re.compile(r"^```[a-z]*\s*$", re.MULTILINE)

TOOLS_SECTION = "TOOLS USED"


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass(frozen=True)
class Selection:
    """One chosen range plus the bookkeeping production does not carry."""
    mode: str
    continuum_id: str
    range: LiveCompactionRange
    user_turn_count: int
    preserved_message_count: int


@dataclass(frozen=True)
class Contract:
    """The output structure one rendered system prompt demands."""
    sections: list[str]
    bullets: list[tuple[str, str]]  # (section, bullet label), prompt order


@dataclass
class ValidationReport:
    """Structural conformance of one brief to the prompt's output contract."""
    sections_present: list[str] = field(default_factory=list)
    sections_missing: list[str] = field(default_factory=list)
    bullets_filled: list[str] = field(default_factory=list)
    bullets_empty: list[str] = field(default_factory=list)
    bullets_missing: list[str] = field(default_factory=list)
    # Bullets whose section header is absent: unchecked, not passed.
    bullets_unverified: list[str] = field(default_factory=list)
    tools_json_valid: bool = False
    tools_parsed: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def all_sections_present(self) -> bool:
        return not self.sections_missing

    @property
    def all_bullets_filled(self) -> bool:
        return not self.bullets_missing and not self.bullets_empty

    @property
    def total_warnings(self) -> int:
        return len(self.warnings)


@dataclass
class CompactionResult:
    """One compaction run: what was sent, what came back, what it violates."""
    selection: Selection
    raw_brief: str
    wrapped_brief: str
    artifact: LiveContextCompactionArtifact | None
    validation: ValidationReport
    rendered_prompt_chars: int
    rendered_user_chars: int
    elapsed_ms: int
    error: Optional[str] = None


# ============================================================================
# PROMPT LOADING AND OUTPUT CONTRACT
# ============================================================================

def resolve_system_template(system_prompt_path: str | None) -> str:
    """Return the system template: the shipped one, or a variant at a path."""
    if system_prompt_path:
        return load_prompt_file(system_prompt_path, label="system prompt")
    return load_production_prompt(SYSTEM_PROMPT_NAME)


def resolve_user_template(user_prompt_path: str | None) -> str:
    """Return the user template: the shipped one, or a variant at a path."""
    if user_prompt_path:
        return load_prompt_file(user_prompt_path, label="user prompt")
    return load_production_prompt(USER_PROMPT_NAME)


def parse_contract(rendered_system_prompt: str) -> Contract:
    """Parse the required sections and bullets out of the rendered system prompt.

    Reads the "Output exactly this structure" block: an all-uppercase line
    ending in a colon is a section, a "- Label:" line is a bullet of the
    section above it. Trailing parenthetical detail on a section header is the
    boundary timestamp, so the section is named without it.
    """
    lines = rendered_system_prompt.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if CONTRACT_MARKER in line),
        None,
    )
    if start is None:
        raise ValueError(
            f"System prompt has no '{CONTRACT_MARKER}' block; cannot derive the "
            "output contract to validate against"
        )

    sections: list[str] = []
    bullets: list[tuple[str, str]] = []
    current: str | None = None
    for line in lines[start + 1:]:
        section_match = SECTION_LINE_RE.match(line.strip())
        if section_match:
            current = section_match.group(1).split(" (")[0].strip()
            sections.append(current)
            continue
        bullet_match = BULLET_LINE_RE.match(line.strip())
        if bullet_match and current is not None:
            bullets.append((current, bullet_match.group(1).strip()))

    if not sections:
        raise ValueError("Output-contract block names no sections")
    return Contract(sections=sections, bullets=bullets)


def assert_placeholders_filled(rendered: str, template: str, label: str) -> None:
    """Refuse a template carrying a placeholder production does not substitute.

    `_build_compactor_messages()` fills `{covered_end}` in the system template
    and `{new_history}` in the user one. Any other `{name}` survives into the
    prompt and the model reads it as literal text.
    """
    leftover = sorted(set(PLACEHOLDER_RE.findall(rendered)))
    if leftover:
        raise ValueError(
            f"{label} template leaves {leftover} unsubstituted; production "
            "substitutes only {covered_end} (system) and {new_history} (user)"
        )
    unused = sorted(set(PLACEHOLDER_RE.findall(template)) - {"covered_end", "new_history"})
    if unused:
        raise ValueError(f"{label} template declares {unused}, which nothing fills")


def _bullet_value(output: str, label: str) -> str | None:
    """Return the text after one bullet's colon, or None when absent."""
    pattern = re.compile(
        r"^[\s>*\-]*" + re.escape(label) + r":\s*(.*)$",
        re.IGNORECASE | re.MULTILINE,
    )
    match = pattern.search(output)
    if match is None:
        return None
    value = match.group(1).strip()
    if value:
        return value
    # A model that wraps after the colon puts the value on the next line.
    tail = output[match.end():].lstrip("\n")
    next_line = tail.splitlines()[0].strip() if tail.splitlines() else ""
    if next_line and not BULLET_LINE_RE.match(next_line) and not SECTION_LINE_RE.match(next_line):
        return next_line
    return ""


def parse_tools_used(output: str) -> tuple[list[dict], bool]:
    """Parse the TOOLS USED array. Accepts a stray code fence."""
    if TOOLS_SECTION not in output:
        return [], False
    tail = output.split(TOOLS_SECTION, 1)[1]
    tail = FENCE_RE.sub("", tail).strip()
    for candidate in (tail, tail[tail.find("["): tail.rfind("]") + 1] if "[" in tail else ""):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return parsed, True
    return [], False


def validate_output(raw_brief: str, contract: Contract) -> ValidationReport:
    """Check one brief against the contract the prompt states."""
    report = ValidationReport()
    lowered = raw_brief.lower()

    for section in contract.sections:
        if section.lower() in lowered:
            report.sections_present.append(section)
        else:
            report.sections_missing.append(section)
            report.warnings.append(f"MISSING section: {section}")

    for section, label in contract.bullets:
        if section.lower() not in lowered:
            # Counted once as a missing section; the bullet itself is unchecked.
            report.bullets_unverified.append(label)
            continue
        value = _bullet_value(raw_brief, label)
        if value is None:
            report.bullets_missing.append(label)
            report.warnings.append(f"MISSING bullet: {label}")
        elif not value:
            report.bullets_empty.append(label)
            report.warnings.append(f"EMPTY bullet: {label} (nothing after the colon)")
        elif value.startswith("[") and value.endswith("]"):
            report.bullets_empty.append(label)
            report.warnings.append(f"PLACEHOLDER bullet: {label} -> {value}")
        else:
            report.bullets_filled.append(label)

    report.tools_parsed, report.tools_json_valid = parse_tools_used(raw_brief)
    if not report.tools_json_valid:
        report.warnings.append(
            f"{TOOLS_SECTION} is not a JSON array (the prompt requires one, empty when unused)"
        )
    return report


# ============================================================================
# PRIOR ARTIFACT
# ============================================================================

def load_prior_artifact_from_path(path: str) -> LiveContextCompactionArtifact:
    """Load the artifact JSON the app persists, through its own parser."""
    text = Path(path).read_text()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Prior brief at {path} is not the artifact JSON "
            f"LiveContextCompactionArtifact.to_dict() writes: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Prior artifact at {path} must be a JSON object")
    return LiveContextCompactionArtifact.from_dict(payload)


def load_prior_artifact_from_store(user_id: str) -> LiveContextCompactionArtifact | None:
    """Read the user's live rolling artifact. Reading only; nothing is cleared."""
    return LiveContextCompactionStore().get(user_id)


# ============================================================================
# RANGE SELECTION
# ============================================================================

def select_production_range(
    *,
    repo: ContinuumRepository,
    continuum_id: str,
    user_id: str,
    preserve_turns: int,
    prior_artifact: LiveContextCompactionArtifact | None,
) -> Selection | None:
    """Re-derive LiveContextCompactionService.select_range() without the service.

    Same sentinel lookup, same prior-artifact continuity rule (a mismatched
    artifact is dropped, production deletes it), same preserve cut off
    `preserve_turns` newest user turns, same covered_end taken from the last
    compacted message. CROSS-FILE-COUPLING: keep in step with select_range.
    """
    active_sentinel = repo.find_active_segment(continuum_id, user_id)
    if active_sentinel is None:
        return None
    segment_id = active_sentinel.metadata.get("segment_id")
    if not segment_id:
        raise ValueError(
            f"Active segment sentinel {active_sentinel.id} has no segment_id; "
            "production refuses to tag a report without one"
        )

    if prior_artifact is not None and prior_artifact.segment_id != segment_id:
        print(
            f"  Prior artifact belongs to segment {prior_artifact.segment_id[:8]}..., "
            f"live segment is {segment_id[:8]}...: ignoring it (production would delete it)",
            file=sys.stderr,
        )
        prior_artifact = None

    new_range_start = (
        prior_artifact.covered_end if prior_artifact is not None
        else active_sentinel.created_at
    )
    artifact_covered_start = (
        prior_artifact.covered_start if prior_artifact is not None
        else new_range_start
    )

    candidates = repo.load_messages_for_live_compaction_range(
        continuum_id=continuum_id,
        user_id=user_id,
        covered_start=new_range_start,
        covered_end=utc_now(),
    )
    user_messages = [message for message in candidates if message.role == "user"]
    if len(user_messages) <= preserve_turns:
        return None

    preserve_from = user_messages[-preserve_turns].created_at
    compactable_messages = [
        message for message in candidates if message.created_at < preserve_from
    ]
    if not compactable_messages:
        return None

    return Selection(
        mode="auto",
        continuum_id=continuum_id,
        range=LiveCompactionRange(
            segment_id=str(segment_id),
            new_range_start=new_range_start,
            artifact_covered_start=artifact_covered_start,
            covered_end=compactable_messages[-1].created_at,
            messages=compactable_messages,
            prior_artifact=prior_artifact,
        ),
        user_turn_count=len(user_messages),
        preserved_message_count=len(candidates) - len(compactable_messages),
    )


def select_window_range(
    *,
    repo: ContinuumRepository,
    conn,
    continuum_id: str,
    user_id: str,
    window_start: datetime,
    window_end: datetime,
    prior_artifact: LiveContextCompactionArtifact | None,
) -> Selection | None:
    """Compact an explicit half-open range through the production range loader.

    Tuning-only: production has no window mode. The message set is still the
    production one, and the artifact's segment_id comes from the segment
    sentinel that owns the range's first message, because the artifact is
    tagged with a segment and the tag must be a real one.
    """
    messages = repo.load_messages_for_live_compaction_range(
        continuum_id=continuum_id,
        user_id=user_id,
        covered_start=window_start,
        covered_end=window_end,
    )
    if not messages:
        return None
    segment_id = find_segment_id(conn, continuum_id, messages[0].created_at)

    if prior_artifact is not None and prior_artifact.segment_id != segment_id:
        print(
            f"  Prior artifact belongs to segment {prior_artifact.segment_id[:8]}..., "
            f"window belongs to {segment_id[:8]}...: ignoring it",
            file=sys.stderr,
        )
        prior_artifact = None

    artifact_covered_start = (
        prior_artifact.covered_start if prior_artifact is not None else window_start
    )
    return Selection(
        mode="window",
        continuum_id=continuum_id,
        range=LiveCompactionRange(
            segment_id=segment_id,
            new_range_start=window_start,
            artifact_covered_start=artifact_covered_start,
            covered_end=messages[-1].created_at,
            messages=list(messages),
            prior_artifact=prior_artifact,
        ),
        user_turn_count=len([m for m in messages if m.role == "user"]),
        preserved_message_count=0,
    )


def find_segment_id(conn, continuum_id: str, at: datetime) -> str:
    """Return the segment_id of the newest sentinel that starts at or before `at`."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT metadata->>'segment_id' AS segment_id
            FROM messages
            WHERE continuum_id = %s
              AND metadata->>'is_segment_boundary' = 'true'
              AND created_at <= %s
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (continuum_id, at),
        )
        row = cur.fetchone()
        if row is None or not row["segment_id"]:
            cur.execute(
                """
                SELECT metadata->>'segment_id' AS segment_id
                FROM messages
                WHERE continuum_id = %s
                  AND metadata->>'is_segment_boundary' = 'true'
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (continuum_id,),
            )
            row = cur.fetchone()
    if row is None or not row["segment_id"]:
        raise ValueError(
            f"Continuum {continuum_id} has no segment sentinel; cannot tag a brief"
        )
    return str(row["segment_id"])


def list_live_continua(conn, seed: int, limit: int, continuum_id: str | None) -> list[str]:
    """List the continuums whose segment is live, shuffled by seed.

    Tuning-only: production compacts one continuum it was handed. This picks
    which ones to hand the harness.
    """
    if continuum_id is not None:
        return [continuum_id]
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT DISTINCT continuum_id
            FROM messages
            WHERE metadata->>'is_segment_boundary' = 'true'
              AND metadata->>'status' IN ('active', 'paused')
            """
        )
        rows = cur.fetchall()
    if not rows:
        return []
    continuums = [str(row["continuum_id"]) for row in rows]
    print(f"  {len(continuums)} continuum(s) with an active or paused segment")
    random.seed(seed)
    random.shuffle(continuums)
    return continuums[:limit]


# ============================================================================
# MESSAGE BUILDING
# ============================================================================

def build_compactor_messages(
    *,
    system_template: str,
    user_template: str,
    compaction_range: LiveCompactionRange,
    new_history: str,
) -> list[dict[str, str]]:
    """Re-derive LiveContextCompactionService._build_compactor_messages().

    Production substitutes {covered_end} in the system template and
    {new_history} in the user one, inserts the prior brief as an assistant
    message when resuming, and sends the user prompt last.
    CROSS-FILE-COUPLING: keep in step with _build_compactor_messages.
    """
    covered_end = format_utc_iso(compaction_range.covered_end)
    system_prompt = system_template.replace("{covered_end}", covered_end)
    user_prompt = user_template.replace("{new_history}", new_history)
    assert_placeholders_filled(system_prompt, system_template, "System")
    assert_placeholders_filled(user_prompt, user_template, "User")

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if compaction_range.prior_artifact is not None:
        messages.append({
            "role": "assistant",
            "content": compaction_range.prior_artifact.report_text,
        })
    messages.append({"role": "user", "content": user_prompt})
    return messages


def build_artifact(
    *,
    compaction_range: LiveCompactionRange,
    report_text: str,
) -> LiveContextCompactionArtifact:
    """Build the artifact LiveContextCompactionStore.store_replacement() would store.

    Same rule: a resumed compaction keeps the prior covered_start and
    increments the count; a first one starts at count 1. The Valkey write is
    the only part omitted. CROSS-FILE-COUPLING: keep in step with
    store_replacement.
    """
    prior = compaction_range.prior_artifact
    return LiveContextCompactionArtifact(
        segment_id=compaction_range.segment_id,
        covered_start=prior.covered_start if prior is not None else compaction_range.artifact_covered_start,
        covered_end=compaction_range.covered_end,
        report_text=report_text,
        compaction_count=prior.compaction_count + 1 if prior is not None else 1,
        updated_at=utc_now(),
    )


# ============================================================================
# CONSOLE OUTPUT
# ============================================================================

def print_selection(selection: Selection) -> None:
    rng = selection.range
    print(f"{'=' * 70}")
    print("COMPACTION RANGE")
    print(f"{'=' * 70}")
    print(f"  Mode:                 {selection.mode}")
    print(f"  Continuum:            {selection.continuum_id}")
    print(f"  Segment:              {rng.segment_id}")
    print(f"  Artifact start:       {format_utc_iso(rng.artifact_covered_start)}")
    print(f"  Range start:          {format_utc_iso(rng.new_range_start)}")
    print(f"  Covered end:          {format_utc_iso(rng.covered_end)}")
    print(f"  User turns loaded:    {selection.user_turn_count}")
    print(f"  Messages to compact:  {len(rng.messages)}")
    print(f"  Messages preserved:   {selection.preserved_message_count}")
    if rng.prior_artifact is not None:
        prior = rng.prior_artifact
        print(
            f"  Prior artifact:       count={prior.compaction_count} "
            f"{format_utc_iso(prior.covered_start)} -> {format_utc_iso(prior.covered_end)}"
        )


def print_preview(text: str, max_lines: int = 20) -> None:
    lines = text.split("\n")
    print(f"--- Rendered history ({len(lines)} lines, {len(text)} chars) ---")
    for line in lines[:max_lines]:
        print("  " + (line[:120] + "..." if len(line) > 120 else line))
    if len(lines) > max_lines:
        print(f"  ... ({len(lines) - max_lines} more lines)")
    print("--- End preview ---")


def print_validation(validation: ValidationReport, contract: Contract) -> None:
    print(f"{'=' * 70}")
    print("VALIDATION (against the rendered system prompt's contract)")
    print(f"{'=' * 70}")
    print(
        f"  Sections:  {len(validation.sections_present)}/{len(contract.sections)} present"
        + ("" if validation.all_sections_present
           else f"  missing: {', '.join(validation.sections_missing)}")
    )
    print(
        f"  Bullets:   {len(validation.bullets_filled)} filled, "
        f"{len(validation.bullets_empty)} unfilled, "
        f"{len(validation.bullets_missing)} missing, "
        f"{len(validation.bullets_unverified)} unchecked (section header absent)"
    )
    print(
        f"  TOOLS USED JSON: "
        f"{'valid, ' + str(len(validation.tools_parsed)) + ' tool(s)' if validation.tools_json_valid else 'invalid or missing'}"
    )
    print(f"  Warnings:  {validation.total_warnings}")
    for warning in validation.warnings:
        print(f"    - {warning}")


# ============================================================================
# RUNNER
# ============================================================================

def run_compaction(
    *,
    args,
    call,
    selection: Selection,
    contract: Contract,
    system_template: str,
    user_template: str,
    index: int,
) -> CompactionResult:
    """Render one range, call the model, and validate the brief it returns."""
    new_history = format_messages_for_live_compaction(selection.range.messages)
    if not new_history.strip():
        raise ValueError(
            "Range rendered to empty history; production treats this as no "
            "work to do and would not call the model"
        )

    messages = build_compactor_messages(
        system_template=system_template,
        user_template=user_template,
        compaction_range=selection.range,
        new_history=new_history,
    )

    if not args.quiet:
        print(f"{'=' * 70}")
        print(f"COMPACTION {index + 1}")
        print(f"{'=' * 70}")
        print_selection(selection)
        print_preview(new_history)
        print(f"  Compactor roles: {[message['role'] for message in messages]}")
        print(f"  System prompt:   {len(messages[0]['content'])} chars")
        print(f"  User prompt:     {len(messages[-1]['content'])} chars")
        if selection.range.prior_artifact is not None:
            print(f"  Prior brief:     {len(selection.range.prior_artifact.report_text)} chars")

    result = call_llm(
        messages=messages,
        model=call.model,
        endpoint=call.endpoint,
        api_key=call.api_key,
        max_tokens=call.max_tokens,
        temperature=call.temperature,
        effort=call.effort,
        timeout=call.timeout,
    )

    raw_brief = result.text.strip()
    if not raw_brief:
        empty = ValidationReport(
            sections_missing=list(contract.sections),
            bullets_missing=[label for _, label in contract.bullets],
            warnings=["EMPTY BRIEF: the model returned no visible content"],
        )
        return CompactionResult(
            selection=selection,
            raw_brief="",
            wrapped_brief="",
            artifact=None,
            validation=empty,
            rendered_prompt_chars=len(messages[0]["content"]),
            rendered_user_chars=len(messages[-1]["content"]),
            elapsed_ms=result.elapsed_ms,
            error="Live context compactor returned an empty brief",
        )

    artifact = build_artifact(compaction_range=selection.range, report_text=raw_brief)
    validation = validate_output(raw_brief, contract)

    compaction = CompactionResult(
        selection=selection,
        raw_brief=raw_brief,
        wrapped_brief=wrap_report(artifact),
        artifact=artifact,
        validation=validation,
        rendered_prompt_chars=len(messages[0]["content"]),
        rendered_user_chars=len(messages[-1]["content"]),
        elapsed_ms=result.elapsed_ms,
    )

    if not args.quiet:
        print(f"{'=' * 70}")
        print("RAW BRIEF")
        print(f"{'=' * 70}")
        print(raw_brief)
        print(f"{'=' * 70}")
        print("WRAPPED BRIEF (as the provider request carries it)")
        print(f"{'=' * 70}")
        print(compaction.wrapped_brief[:1200])
        if len(compaction.wrapped_brief) > 1200:
            print(f"  ... ({len(compaction.wrapped_brief) - 1200} more chars)")
        print_validation(validation, contract)
        print_stats(result, model=call.model)

    return compaction


# ============================================================================
# MAIN
# ============================================================================

def parse_datetime_arg(value: str) -> datetime:
    """Parse a CLI boundary as UTC. Uses the app's own parser."""
    try:
        return parse_utc_time_string(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Cannot parse datetime {value!r}; expected YYYY-MM-DD or an ISO "
            "8601 timestamp"
        ) from exc


def close_db_pools() -> None:
    """Release the repository's pooled connections before the process exits.

    Left open, the pool's worker threads are joined at interpreter shutdown,
    which Python 3.12+ reports as `PythonFinalizationError` noise after the
    harness has already printed its result.
    """
    from clients.postgres_client import PostgresClient

    PostgresClient.close_all_pools()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live Context Compaction Tuning Harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tests/protected/tuning_harnesses/live_context_compaction_tuning.py --continuum-id <uuid>
  python tests/protected/tuning_harnesses/live_context_compaction_tuning.py --seed 1 --limit 3
  python tests/protected/tuning_harnesses/live_context_compaction_tuning.py --continuum-id <uuid> \\
      --window-start 2026-12-05T23:27:05Z --window-end 2026-12-06T07:55:56Z
  python tests/protected/tuning_harnesses/live_context_compaction_tuning.py --continuum-id <uuid> \\
      --repeat --prior-brief-from-store --brief-output-path /tmp/brief.json
""",
    )
    # Production compacts on the `batch` route; `--route` measures a candidate model instead.
    add_llm_args(parser, default_route="batch")
    add_output_args(parser)

    database = parser.add_argument_group("Database selection")
    database.add_argument(
        "--user-id", type=str, default=None,
        help="RLS user ID. Defaults to the install's single user.",
    )
    database.add_argument(
        "--continuum-id", type=str, default=None,
        help="Continuum to compact. Required for window and repeat mode.",
    )

    window = parser.add_argument_group("Window mode (explicit date range)")
    window.add_argument(
        "--window-start", type=str, default=None,
        help="Range start, exclusive. Requires --window-end and --continuum-id.",
    )
    window.add_argument(
        "--window-end", type=str, default=None,
        help="Range end, inclusive. Requires --window-start and --continuum-id.",
    )

    auto = parser.add_argument_group("Auto mode (production select_range logic)")
    auto.add_argument("--seed", type=int, default=1,
                      help="Shuffle seed for picking livable continuums (default: 1)")
    auto.add_argument("--limit", type=int, default=1,
                      help="How many livable continuums to compact (default: 1)")
    auto.add_argument(
        "--preserve-turns", type=int, default=None,
        help="Newest user turns left raw (default: config.api."
             "compaction_raw_user_turns_to_preserve, the value production uses)",
    )

    chain = parser.add_argument_group("Chained compaction")
    chain.add_argument(
        "--repeat", action="store_true",
        help="Compaction building on a prior brief (needs a prior-brief source)",
    )
    chain.add_argument(
        "--prior-brief-path", type=str, default=None,
        help="Artifact JSON to resume from, as written by --brief-output-path",
    )
    chain.add_argument(
        "--prior-brief-from-store", action="store_true",
        help="Resume from the user's live Valkey artifact (read only)",
    )
    chain.add_argument(
        "--brief-output-path", type=str, default=None,
        help="Write the updated artifact JSON here, ready for --prior-brief-path",
    )

    parser.add_argument(
        "--system-prompt", type=str, default=None,
        help=f"System prompt path for variant testing (default: {SYSTEM_PROMPT_NAME})",
    )
    parser.add_argument(
        "--user-prompt", type=str, default=None,
        help=f"User prompt path for variant testing (default: {USER_PROMPT_NAME})",
    )
    parser.add_argument("--quiet", action="store_true",
                        help="Print only the summary and validation totals")

    args = parser.parse_args()

    preserve_turns = (
        args.preserve_turns
        if args.preserve_turns is not None
        else config.api.compaction_raw_user_turns_to_preserve
    )

    has_window = args.window_start is not None or args.window_end is not None
    if has_window and not (args.window_start and args.window_end):
        parser.error("Window mode requires both --window-start and --window-end")
    if has_window and args.continuum_id is None:
        parser.error("Window mode requires --continuum-id")
    prior_sources = [args.prior_brief_path, args.prior_brief_from_store]
    if args.repeat and not any(prior_sources):
        parser.error("--repeat needs --prior-brief-path or --prior-brief-from-store")
    if any(prior_sources) and not args.repeat:
        parser.error("A prior-brief source requires --repeat")
    if args.prior_brief_path and args.prior_brief_from_store:
        parser.error("Give at most one of --prior-brief-path and --prior-brief-from-store")
    if args.repeat and args.continuum_id is None:
        parser.error("--repeat requires --continuum-id")

    system_template = resolve_system_template(args.system_prompt)
    user_template = resolve_user_template(args.user_prompt)

    user_id = resolve_user_id(args.user_id)
    set_current_user_id(user_id)

    prior_artifact: LiveContextCompactionArtifact | None = None
    if args.prior_brief_path:
        try:
            prior_artifact = load_prior_artifact_from_path(args.prior_brief_path)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.prior_brief_from_store:
        prior_artifact = load_prior_artifact_from_store(user_id)
        if prior_artifact is None:
            parser.error(
                f"No live artifact for user {user_id[:8]}...; that user's store "
                "holds no rolling brief right now"
            )

    call = resolve_call(args)

    mode_label = "window" if has_window else "auto"
    print(f"{'=' * 70}")
    print("LIVE CONTEXT COMPACTION TUNING HARNESS")
    print(f"{'=' * 70}")
    print(f"  Mode:              {mode_label}")
    print(f"  Route:             {args.route}")
    print(f"  Model:             {call.model}")
    print(f"  Endpoint:          {call.endpoint}")
    print(f"  Effort:            {call.effort}")
    print(f"  Temperature:       {call.temperature}")
    print(f"  Max tokens:        {call.max_tokens}")
    print(f"  User:              {user_id[:8]}...")
    print(f"  Preserve turns:    {preserve_turns}")
    if has_window:
        print(f"  Continuum:         {args.continuum_id}")
        print(f"  Window:            {args.window_start} -> {args.window_end}")
    else:
        print(f"  Seed / limit:      {args.seed} / {args.limit}")
    print(f"  Prior artifact:    "
          + (f"segment {prior_artifact.segment_id[:8]}..., count {prior_artifact.compaction_count}"
             if prior_artifact is not None else "none (first compaction)"))

    # Constructing the repository opens the app's connection pools; the
    # substrate's manager registers their close at exit.
    app_session_manager()
    repo = ContinuumRepository()
    conn, user_id = get_rls_connection(user_id)
    selections: list[Selection] = []
    skipped = 0
    try:
        if has_window:
            window_start = parse_datetime_arg(args.window_start)
            window_end = parse_datetime_arg(args.window_end)
            if window_start >= window_end:
                parser.error("--window-start must be before --window-end")
            if prior_artifact is not None and window_start != prior_artifact.covered_end:
                parser.error(
                    "A repeated window must start at the prior artifact's covered_end "
                    f"({format_utc_iso(prior_artifact.covered_end)})"
                )
            selection = select_window_range(
                repo=repo,
                conn=conn,
                continuum_id=args.continuum_id,
                user_id=user_id,
                window_start=window_start,
                window_end=window_end,
                prior_artifact=prior_artifact,
            )
            if selection is None:
                close_db_pools()
                print(
                    f"No messages in window ({args.window_start}, {args.window_end}].",
                    file=sys.stderr,
                )
                sys.exit(1)
            selections.append(selection)
        else:
            continuums = list_live_continua(conn, args.seed, args.limit, args.continuum_id)
            if not continuums:
                print(
                    "No active or paused segment on this install; production has "
                    "nothing to compact right now. Use window mode over a collapsed "
                    "segment's interval boundaries.",
                    file=sys.stderr,
                )
                sys.exit(1)
            for continuum_id in continuums:
                selection = select_production_range(
                    repo=repo,
                    continuum_id=continuum_id,
                    user_id=user_id,
                    preserve_turns=preserve_turns,
                    prior_artifact=prior_artifact,
                )
                if selection is None:
                    skipped += 1
                    print(f"  Skipped {continuum_id[:8]}... (no compactable range)")
                else:
                    selections.append(selection)
                    print(
                        f"  Selected {continuum_id[:8]}... "
                        f"({len(selection.range.messages)} messages to compact)"
                    )
    finally:
        conn.close()

    if not selections:
        close_db_pools()
        print(
            f"No compactable range found ({skipped} continuum(s) skipped). "
            f"Lower --preserve-turns (currently {preserve_turns}) or widen the window.",
            file=sys.stderr,
        )
        sys.exit(1)

    results: list[CompactionResult] = []
    for index, selection in enumerate(selections):
        rendered_system = system_template.replace(
            "{covered_end}", format_utc_iso(selection.range.covered_end)
        )
        contract = parse_contract(rendered_system)
        result = run_compaction(
            args=args,
            call=call,
            selection=selection,
            contract=contract,
            system_template=system_template,
            user_template=user_template,
            index=index,
        )
        results.append(result)

        if args.brief_output_path and result.artifact is not None:
            out_path = Path(args.brief_output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result.artifact.to_dict(), indent=2))
            print(f"Artifact written to: {out_path}")

    total_warnings = sum(result.validation.total_warnings for result in results)
    print(f"{'=' * 70}")
    print(f"SUMMARY: {len(results)} compaction(s), {total_warnings} warning(s)")
    for index, result in enumerate(results):
        print(
            f"  {index + 1}. {result.selection.continuum_id[:8]}... "
            f"{len(result.selection.range.messages)} msgs, "
            f"brief {len(result.raw_brief)} chars, "
            f"{result.elapsed_ms}ms, "
            f"{result.validation.total_warnings} warning(s)"
            + (f", ERROR: {result.error}" if result.error else "")
        )
    print(f"{'=' * 70}")
    close_db_pools()

    if args.save or args.out:
        json_data = {
            "config": {
                "mode": mode_label,
                "route": args.route,
                "model": call.model,
                "endpoint": call.endpoint,
                "effort": call.effort,
                "temperature": call.temperature,
                "max_tokens": call.max_tokens,
                "user_id": user_id,
                "continuum_id": args.continuum_id,
                "preserve_turns": preserve_turns,
                "seed": args.seed,
                "limit": args.limit,
                "repeat": args.repeat,
                "prior_brief_path": args.prior_brief_path,
                "prior_brief_from_store": args.prior_brief_from_store,
                "system_prompt": args.system_prompt or SYSTEM_PROMPT_NAME,
                "user_prompt": args.user_prompt or USER_PROMPT_NAME,
            },
            "results": [
                {
                    "range": {
                        "mode": result.selection.mode,
                        "continuum_id": result.selection.continuum_id,
                        "segment_id": result.selection.range.segment_id,
                        "new_range_start": format_utc_iso(result.selection.range.new_range_start),
                        "artifact_covered_start": format_utc_iso(result.selection.range.artifact_covered_start),
                        "covered_end": format_utc_iso(result.selection.range.covered_end),
                        "user_turn_count": result.selection.user_turn_count,
                        "messages_compacted": len(result.selection.range.messages),
                        "messages_preserved": result.selection.preserved_message_count,
                        "prior_artifact": (
                            result.selection.range.prior_artifact.to_dict()
                            if result.selection.range.prior_artifact is not None else None
                        ),
                    },
                    "prompt_chars": {
                        "system": result.rendered_prompt_chars,
                        "user": result.rendered_user_chars,
                    },
                    "raw_brief": result.raw_brief,
                    "wrapped_brief": result.wrapped_brief,
                    "artifact": result.artifact.to_dict() if result.artifact else None,
                    "validation": {
                        "all_sections_present": result.validation.all_sections_present,
                        "all_bullets_filled": result.validation.all_bullets_filled,
                        "sections_missing": result.validation.sections_missing,
                        "bullets_filled": result.validation.bullets_filled,
                        "bullets_missing": result.validation.bullets_missing,
                        "bullets_empty": result.validation.bullets_empty,
                        "bullets_unverified": result.validation.bullets_unverified,
                        "tools_json_valid": result.validation.tools_json_valid,
                        "tools_parsed": result.validation.tools_parsed,
                        "warnings": result.validation.warnings,
                    },
                    "elapsed_ms": result.elapsed_ms,
                    "error": result.error,
                }
                for result in results
            ],
        }

        md_lines = [
            "# Live Context Compaction Tuning Test", "",
            f"**Mode**: {mode_label}",
            f"**Route**: {args.route}",
            f"**Model**: {call.model}",
            f"**Preserve turns**: {preserve_turns}",
            f"**Repeat**: {args.repeat}",
            f"**Compactions**: {len(results)}",
            f"**Warnings**: {total_warnings}", "",
        ]
        for index, result in enumerate(results):
            rng = result.selection.range
            md_lines.extend([
                f"## Compaction {index + 1}", "",
                f"**Continuum**: `{result.selection.continuum_id}`",
                f"**Segment**: `{rng.segment_id}`",
                f"**Range**: {format_utc_iso(rng.new_range_start)} -> {format_utc_iso(rng.covered_end)}",
                f"**Artifact start**: {format_utc_iso(rng.artifact_covered_start)}",
                f"**Messages compacted**: {len(rng.messages)}",
                f"**Elapsed**: {result.elapsed_ms}ms",
                f"**Sections present**: {result.validation.all_sections_present}",
                f"**Bullets filled**: {result.validation.all_bullets_filled}",
                f"**TOOLS USED valid**: {result.validation.tools_json_valid}", "",
                "### Raw Brief", "", result.raw_brief, "",
            ])
            if result.validation.warnings:
                md_lines.extend(["### Warnings", ""]
                                + [f"- {warning}" for warning in result.validation.warnings]
                                + [""])

        save_output(
            harness_name="live_context_compaction",
            json_data=json_data,
            markdown_text="\n".join(md_lines),
            model_slug=call.model.split("/")[-1],
            out_dir=args.out,
        )

    print("Done.")


if __name__ == "__main__":
    main()
