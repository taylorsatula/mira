#!/usr/bin/env python3
"""
User Model Synthesis Tuning Test: step 2 of the user-model pipeline, measured.

Reads one user's unsynthesized assessment signals from `feedback_signals`, the
model carried over from the previous run in `feedback_synthesis_tracking`, and
any pending check-in response, then runs the pipeline production runs: one
synthesis call, then the critic loop over its candidate — the deterministic
section-anchor gate first, the LLM critic second, up to `CRITIC_MAX_ATTEMPTS`
candidates with each rejection fed into the next synthesis call. Read-only: no
signal is marked synthesized, no model is stored, no check-in response is
consumed.

Calls the shipped code wherever it is reachable without app wiring:

- `config.system_prompt` through `get_assessable_section_ids`,
  `get_assessable_sections`, and `format_section_list` — the section
  vocabulary, and the anchor list both user prompts receive.
- `UserModelSynthesizer._load_prompts()` — all four templates, including the
  synthesis system prompt's `{example_section_a}`/`{example_section_b}`
  substitutions, which it fills from the same vocabulary.
- `UserModelSynthesizer._format_signals_by_section()`,
  `_validate_section_anchors()`, and `_parse_user_model_xml()` — the signal
  block, each anchor verdict, and the parsed observations and check-in topics
  (returned as production's `UserObservation`/`CheckinTopic`).
- `CRITIC_MAX_ATTEMPTS` — the loop's candidate budget.

Replicates, because each needs an `LLMProvider` whose route is hardcoded to
`batch` and would therefore ignore `--route`/`--model`:

- `_run_synthesis()` and `_rerun_synthesis_with_feedback()`: the user-prompt
  format calls, the `## User Check-in Feedback` append, the `## Quality Critic
  Feedback` append, and the message list.
- `_validate_with_critic()`: the critic prompt format and the verdict/issue
  parse, including the fail-closed reading of an unparseable verdict.
- `FeedbackRepository.get_unsynthesized_signals()` and
  `FeedbackTracker.get_checkin_response()`: the two SELECTs, issued on the
  substrate's RLS connection rather than the app's session manager.

Modes:
    (default)       Synthesis -> critic loop over the unsynthesized signals
    --fresh         Ignore the stored model, simulate a first-ever synthesis
    --skip-critic   Synthesis only (no anchor gate, no critic)
    --critic-only   Run the gates once against the stored model

Usage:
    python scripts/tuning_harnesses/user_model_synthesis_tuning_test.py
    python scripts/tuning_harnesses/user_model_synthesis_tuning_test.py --fresh
    python scripts/tuning_harnesses/user_model_synthesis_tuning_test.py --all --limit 30
    python scripts/tuning_harnesses/user_model_synthesis_tuning_test.py --critic-only

Output (with --save):
    - data/tuning_test_results/user_model_synthesis/YYYY-MM-DD/json/*.json

A run's result is untrustworthy when any of these does not hold:

- `--route` names the `model_configs` row production uses. Production issues
  both calls with `model_config="batch"` and no temperature, so `--route`,
  `--model`, `--critic-route`, and `--temperature` measure a configuration this
  install does not run. That is the comparison the harness exists for; it is
  not a statement about the shipped pipeline.
- `--all`, `--limit`, and `--since` are unset. They widen the corpus past
  `synthesized = FALSE`, which is all a live synthesis ever reads.
- Each call returned content. `print_stats` warns when the answer arrived as
  reasoning only (`finish_reason="length"`); a synthesis whose text is empty
  parses to zero observations and measures a prompt nothing ran.
"""

import argparse
import re
import sys
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

from psycopg.rows import dict_row

sys.path.insert(0, '.')

from cns.services.system_prompt_parser import (
    format_section_list,
    get_assessable_sections,
)
from cns.services.user_model_synthesizer import (
    CRITIC_MAX_ATTEMPTS,
    CheckinTopic,
    CriticResult,
    UserModelSynthesizer,
    UserObservation,
)
from config import config
from harness_substrate import (
    LLMCall,
    add_llm_args,
    add_output_args,
    call_llm,
    get_rls_connection,
    print_stats,
    resolve_call,
    save_output,
)

# Verbatim from UserModelSynthesizer._validate_with_critic(): the feedback a
# rejected-because-unreadable verdict sends into the next synthesis attempt.
UNPARSEABLE_CRITIC_FEEDBACK = (
    "The quality critic returned an unparseable response (no "
    "verdict could be extracted). Regenerate the user model, "
    "ensuring observations are section-anchored, evidence-grounded, "
    "free of personality labels, and internally consistent."
)


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class CriticAttempt:
    """One candidate's trip through the two gates."""
    attempt: int
    candidate_xml: str
    gate: str  # "anchor" (code gate) or "critic" (LLM gate)
    passed: bool
    feedback: str
    raw_critic: str = ""
    elapsed_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class SynthesisRunResult:
    signals_count: int
    signals_by_section: Dict[str, int]
    signals_by_type: Dict[str, int]
    had_previous_model: bool
    section_list: str
    synthesis_user_prompt: str
    observations: List[UserObservation]
    checkin_topics: List[CheckinTopic]
    raw_synthesis: str
    synthesis_elapsed_ms: int
    synthesis_prompt_tokens: int
    synthesis_completion_tokens: int
    synthesis_model: str
    critic_model: str
    attempts: List[CriticAttempt] = field(default_factory=list)
    critic_passed: Optional[bool] = None
    error: Optional[str] = None


# ============================================================================
# DATABASE
# ============================================================================

def query(conn, sql: str, params: tuple = ()) -> List[Dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def query_single(conn, sql: str, params: tuple = ()) -> Optional[Dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        row = cur.fetchone()
        return dict(row) if row else None


def load_signals(
    conn, user_id: str,
    include_synthesized: bool = False,
    limit: Optional[int] = None,
    since: Optional[str] = None,
) -> List[Dict]:
    """`FeedbackRepository.get_unsynthesized_signals()`'s SELECT, plus widenings.

    The widenings are harness knobs: a live synthesis reads only rows with
    `synthesized = FALSE`, ordered oldest first, with no date floor and no cap.
    """
    conditions = ["user_id = %s"]
    params: list = [user_id]

    if not include_synthesized:
        conditions.append("synthesized = FALSE")
    if since:
        conditions.append("extracted_at >= %s")
        params.append(since)

    where_clause = " AND ".join(conditions)
    limit_clause = f"LIMIT {limit}" if limit else ""

    return query(conn, f"""
        SELECT id, signal_type, section_id, strength, evidence, extracted_at, synthesized
        FROM feedback_signals
        WHERE {where_clause}
        ORDER BY extracted_at ASC
        {limit_clause}
    """, tuple(params))


def load_stored_model(conn, user_id: str) -> Optional[str]:
    """The model carried over from the previous run, with its cycle diagnostics."""
    row = query_single(conn, """
        SELECT fst.last_synthesis_output, fst.last_synthesis_at,
               fst.activity_days_at_last_synthesis,
               u.cumulative_activity_days
        FROM feedback_synthesis_tracking fst
        JOIN users u ON u.id = fst.user_id
        WHERE fst.user_id = %s
    """, (user_id,))

    if not row:
        print("  No synthesis tracking record found")
        return None

    activity_days = row.get('cumulative_activity_days', 0) or 0
    last_snapshot = row.get('activity_days_at_last_synthesis', 0)
    print(f"  Use-days since last synthesis: {activity_days - last_snapshot}")
    if row.get('last_synthesis_at'):
        print(f"  Last synthesis: {row['last_synthesis_at']}")

    xml = row.get('last_synthesis_output')
    print(f"  Current model: {len(xml)} chars" if xml else "  No current user model (first synthesis)")
    return xml


def load_checkin_feedback(conn, user_id: str) -> Optional[str]:
    """`FeedbackTracker.get_checkin_response()`: a peek, never a consume."""
    row = query_single(conn, """
        SELECT checkin_response
        FROM feedback_synthesis_tracking
        WHERE user_id = %s
    """, (user_id,))
    return row.get('checkin_response') if row else None


# ============================================================================
# PRODUCTION SEAMS
# ============================================================================

def prompt_wired_synthesizer() -> UserModelSynthesizer:
    """A `UserModelSynthesizer` carrying production's prompts and section list.

    `__init__` additionally builds a `FeedbackRepository` and an `LLMProvider`,
    which is app construction this harness does not need and must not trigger:
    the seams it does read are the prompt loader and the section list.
    """
    synthesizer = object.__new__(UserModelSynthesizer)
    synthesizer._load_prompts()
    synthesizer._section_list = format_section_list(get_assessable_sections(config.system_prompt))
    return synthesizer


def build_synthesis_user_prompt(
    synthesizer: UserModelSynthesizer,
    section_list: str,
    current_model_text: str,
    signals_text: str,
    checkin_feedback: Optional[str],
    critic_feedback: Optional[str],
) -> str:
    """`_run_synthesis` and `_rerun_synthesis_with_feedback` prompt assembly.

    The two production methods differ only by the trailing critic-feedback
    block, so one builder covers both and cannot drift from either.
    """
    user_prompt = synthesizer._synthesis_user_template.format(
        section_id_list=section_list,
        current_user_model=current_model_text,
        assessment_signals=signals_text,
    )
    if checkin_feedback:
        user_prompt += f"\n\n## User Check-in Feedback\n{checkin_feedback}"
    if critic_feedback:
        user_prompt += (
            "\n\n## Quality Critic Feedback\nThe quality critic flagged these "
            "issues in the previous attempt. Revise the user model to address "
            f"them:\n\n{critic_feedback}"
        )
    return user_prompt


def build_critic_user_prompt(
    synthesizer: UserModelSynthesizer, section_list: str, candidate_xml: str
) -> str:
    """`_validate_with_critic()`'s user-prompt format."""
    return synthesizer._critic_user_template.format(
        section_id_list=section_list,
        candidate_user_model=candidate_xml,
    )


def critic_result_from_response(raw_output: str) -> CriticResult:
    """`_validate_with_critic()`'s verdict parse, fail-closed on no verdict."""
    status_match = re.search(r'<mira:critic_review\s+status="(\w+)"', raw_output)
    if not status_match:
        return CriticResult(passed=False, feedback=UNPARSEABLE_CRITIC_FEEDBACK)

    if status_match.group(1) == "pass":
        return CriticResult(passed=True, feedback="")

    issues = []
    issue_pattern = r'<mira:issue\s+type="([^"]+)"\s+section="([^"]+)">(.*?)</mira:issue>'
    for match in re.finditer(issue_pattern, raw_output, re.DOTALL):
        issues.append(f"[{match.group(1)} in {match.group(2)}] {match.group(3).strip()}")

    return CriticResult(passed=False, feedback="\n".join(issues))


# ============================================================================
# LLM CALLS
# ============================================================================

def resolve_critic_call(args, synthesis_call: LLMCall) -> LLMCall:
    """The critic call's parameters: the synthesis call's unless overridden.

    Production issues both calls on the same route with that route's own
    `max_tokens`, so the default here is the synthesis specification unchanged;
    `--critic-route` and `--critic-model` name a different critic endpoint or
    model for a comparison run.
    """
    if args.critic_route is None and args.critic_model is None:
        return synthesis_call

    critic_args = argparse.Namespace(**vars(args))
    critic_args.route = args.critic_route or args.route
    critic_args.model = args.critic_model
    return resolve_call(critic_args, default_temperature=None)


def call_synthesis(
    *,
    synthesizer: UserModelSynthesizer,
    section_list: str,
    signals_text: str,
    current_model_text: str,
    checkin_feedback: Optional[str],
    critic_feedback: Optional[str],
    call_spec: LLMCall,
) -> tuple:
    """One synthesis call. Returns `(user_prompt, LLMResult)`."""
    user_prompt = build_synthesis_user_prompt(
        synthesizer, section_list, current_model_text, signals_text,
        checkin_feedback, critic_feedback,
    )
    result = call_llm(
        messages=[
            {"role": "system", "content": synthesizer._synthesis_system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model=call_spec.model,
        endpoint=call_spec.endpoint,
        api_key=call_spec.api_key,
        max_tokens=call_spec.max_tokens,
        temperature=call_spec.temperature,
        effort=call_spec.effort,
        timeout=call_spec.timeout,
    )
    print_stats(result, model=call_spec.model)
    return user_prompt, result


def run_critic_attempt(
    *,
    synthesizer: UserModelSynthesizer,
    section_list: str,
    candidate_xml: str,
    call_spec: LLMCall,
    attempt: int,
) -> CriticAttempt:
    """The two gates production runs over one candidate, in production's order.

    The deterministic anchor check is code, so an anchor the system prompt does
    not define is rejected here and never reaches the LLM critic.
    """
    anchor = synthesizer._validate_section_anchors(candidate_xml)
    if not anchor.passed:
        print(f"  Anchor gate rejected: {anchor.feedback[:200]}")
        return CriticAttempt(
            attempt=attempt, candidate_xml=candidate_xml, gate="anchor",
            passed=False, feedback=anchor.feedback,
        )

    result = call_llm(
        messages=[
            {"role": "system", "content": synthesizer._critic_system_prompt},
            {"role": "user", "content": build_critic_user_prompt(
                synthesizer, section_list, candidate_xml)},
        ],
        model=call_spec.model,
        endpoint=call_spec.endpoint,
        api_key=call_spec.api_key,
        max_tokens=call_spec.max_tokens,
        temperature=call_spec.temperature,
        effort=call_spec.effort,
        timeout=call_spec.timeout,
    )
    print_stats(result, model=call_spec.model)

    verdict = critic_result_from_response(result.text)
    return CriticAttempt(
        attempt=attempt, candidate_xml=candidate_xml, gate="critic",
        passed=verdict.passed, feedback=verdict.feedback,
        raw_critic=result.text, elapsed_ms=result.elapsed_ms,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
    )


# ============================================================================
# MAIN
# ============================================================================

def run(args) -> SynthesisRunResult:
    conn, user_id = get_rls_connection(args.user_id)
    synthesizer = prompt_wired_synthesizer()
    section_list = synthesizer._section_list

    synthesis_call = resolve_call(args, default_temperature=None)
    critic_call = resolve_critic_call(args, synthesis_call)

    section_count = len(get_assessable_sections(config.system_prompt))
    print(f"\nAssessable sections ({section_count}):")
    print(section_list)
    print(f"Synthesis: {synthesis_call.model} @ {synthesis_call.endpoint} "
          f"(max_tokens={synthesis_call.max_tokens}, temperature={synthesis_call.temperature})")
    print(f"Critic:    {critic_call.model} (max_tokens={critic_call.max_tokens})")
    print(f"Timeout:   {synthesis_call.timeout}s per call")
    print(f"Critic attempt budget: {CRITIC_MAX_ATTEMPTS}")

    empty = SynthesisRunResult(
        signals_count=0, signals_by_section={}, signals_by_type={},
        had_previous_model=False, section_list=section_list,
        synthesis_user_prompt="", observations=[], checkin_topics=[],
        raw_synthesis="", synthesis_elapsed_ms=0,
        synthesis_prompt_tokens=0, synthesis_completion_tokens=0,
        synthesis_model=synthesis_call.model, critic_model=critic_call.model,
    )

    # --- CRITIC-ONLY: gate the stored model, no synthesis to rerun ---
    if args.critic_only:
        print("\nLoading stored user model...")
        stored_model = load_stored_model(conn, user_id)
        if not stored_model:
            empty.error = "No stored user model to critique; run synthesis first"
            return empty

        stored = synthesizer._parse_user_model_xml(stored_model)
        print(f"\n--- CRITIC VALIDATION (stored model, {len(stored.observations)} observations) ---")
        attempt = run_critic_attempt(
            synthesizer=synthesizer, section_list=section_list,
            candidate_xml=stored_model, call_spec=critic_call, attempt=1,
        )
        return replace(
            empty, had_previous_model=True, observations=stored.observations,
            checkin_topics=stored.checkin_topics, raw_synthesis=stored_model,
            attempts=[attempt], critic_passed=attempt.passed,
        )

    # --- SIGNALS ---
    print("\nLoading assessment signals...")
    signals = load_signals(conn, user_id, args.all, args.limit, args.since)
    if not signals:
        empty.error = "No assessment signals found"
        print("  No assessment signals found. Run some conversations first.")
        return empty

    by_section: Dict[str, int] = {}
    by_type: Dict[str, int] = {}
    for s in signals:
        by_section[s['section_id']] = by_section.get(s['section_id'], 0) + 1
        by_type[s['signal_type']] = by_type.get(s['signal_type'], 0) + 1

    print(f"  Signals: {len(signals)}")
    print(f"  By section: {', '.join(f'{k}={v}' for k, v in sorted(by_section.items()))}")
    print(f"  By type: {', '.join(f'{k}={v}' for k, v in sorted(by_type.items()))}")

    print("\nLoading carried-over user model...")
    stored_model = None if args.fresh else load_stored_model(conn, user_id)
    current_model_text = stored_model or "No existing user model (first synthesis)."
    checkin_feedback = load_checkin_feedback(conn, user_id)
    if checkin_feedback:
        print(f"  Pending check-in feedback: {len(checkin_feedback)} chars")

    signals_text = synthesizer._format_signals_by_section(signals)

    # --- SYNTHESIS ---
    print("\n--- SYNTHESIS ---")
    print(f"Prompt sizes: system={len(synthesizer._synthesis_system_prompt):,}, "
          f"signals={len(signals_text):,}")
    user_prompt, synthesis = call_synthesis(
        synthesizer=synthesizer, section_list=section_list,
        signals_text=signals_text, current_model_text=current_model_text,
        checkin_feedback=checkin_feedback, critic_feedback=None,
        call_spec=synthesis_call,
    )

    candidate_xml = synthesis.text
    parsed = synthesizer._parse_user_model_xml(candidate_xml)
    print(f"Parsed: {len(parsed.observations)} observations, "
          f"{len(parsed.checkin_topics)} check-in topics")

    result = SynthesisRunResult(
        signals_count=len(signals), signals_by_section=by_section,
        signals_by_type=by_type, had_previous_model=stored_model is not None,
        section_list=section_list, synthesis_user_prompt=user_prompt,
        observations=parsed.observations, checkin_topics=parsed.checkin_topics,
        raw_synthesis=candidate_xml,
        synthesis_elapsed_ms=synthesis.elapsed_ms,
        synthesis_prompt_tokens=synthesis.prompt_tokens,
        synthesis_completion_tokens=synthesis.completion_tokens,
        synthesis_model=synthesis_call.model, critic_model=critic_call.model,
    )

    if args.skip_critic:
        return result

    # --- CRITIC LOOP ---
    print("\n--- CRITIC LOOP ---")
    for attempt_no in range(CRITIC_MAX_ATTEMPTS):
        attempt = run_critic_attempt(
            synthesizer=synthesizer, section_list=section_list,
            candidate_xml=candidate_xml, call_spec=critic_call,
            attempt=attempt_no + 1,
        )
        result.attempts.append(attempt)

        if attempt.passed:
            result.critic_passed = True
            print(f"  Candidate {attempt_no + 1} accepted by the {attempt.gate} gate")
            break

        print(f"  Candidate {attempt_no + 1} rejected by the {attempt.gate} gate: "
              f"{attempt.feedback[:300]}")
        if attempt_no < CRITIC_MAX_ATTEMPTS - 1:
            print("\n  Re-running synthesis with the critic feedback...")
            user_prompt, synthesis = call_synthesis(
                synthesizer=synthesizer, section_list=section_list,
                signals_text=signals_text, current_model_text=current_model_text,
                checkin_feedback=checkin_feedback,
                critic_feedback=attempt.feedback, call_spec=synthesis_call,
            )
            candidate_xml = synthesis.text
            parsed = synthesizer._parse_user_model_xml(candidate_xml)
            result.raw_synthesis = candidate_xml
            result.synthesis_user_prompt = user_prompt
            result.synthesis_elapsed_ms += synthesis.elapsed_ms
            result.synthesis_prompt_tokens += synthesis.prompt_tokens
            result.synthesis_completion_tokens += synthesis.completion_tokens
            result.observations, result.checkin_topics = (
                parsed.observations, parsed.checkin_topics
            )
            print(f"  Parsed: {len(result.observations)} observations, "
                  f"{len(result.checkin_topics)} check-in topics")
    else:
        result.critic_passed = False
        print(f"\n  Exhausted {CRITIC_MAX_ATTEMPTS} attempts with no candidate accepted "
              "(production raises CriticExhaustedError here and publishes nothing)")

    return result


def print_result(result: SynthesisRunResult) -> None:
    print(f"\n{'='*70}")
    print(f"SYNTHESIS RESULT  (synthesis: {result.synthesis_elapsed_ms}ms total)")
    print(f"{'='*70}")

    if result.error:
        print(f"\nERROR: {result.error}")
        return

    print(f"\nInput: {result.signals_count} signals, "
          f"previous model: {'yes' if result.had_previous_model else 'no'}")
    print(f"Output: {len(result.observations)} observations, "
          f"{len(result.checkin_topics)} check-in topics")
    print(f"Tokens: synthesis prompt={result.synthesis_prompt_tokens}, "
          f"completion={result.synthesis_completion_tokens}")

    for obs in result.observations:
        print(f"\n  [{obs.section_id}] ({obs.confidence})")
        for line in obs.observation.split('\n'):
            print(f"    {line.strip()}")
        if obs.changelog:
            print(f"    changelog: {obs.changelog}")

    if result.checkin_topics:
        print("\n  CHECK-IN TOPICS:")
        for topic in result.checkin_topics:
            print(f"    [{topic.section_id}] {topic.reason}")

    if result.critic_passed is not None:
        print(f"\n  CRITIC: {'PASS' if result.critic_passed else 'FAIL'}")
    for attempt in result.attempts:
        verdict = "pass" if attempt.passed else "fail"
        print(f"    attempt {attempt.attempt} via {attempt.gate} gate: {verdict} "
              f"({attempt.elapsed_ms}ms, {attempt.completion_tokens} out tok)")
        for line in attempt.feedback.splitlines():
            if line.strip():
                print(f"      {line.strip()}")

    print(f"\n{'─'*70}")
    print("RAW SYNTHESIS (final candidate):")
    print(f"{'─'*70}")
    print(result.raw_synthesis)

    for attempt in result.attempts:
        if attempt.raw_critic:
            print(f"\n{'─'*70}")
            print(f"RAW CRITIC (attempt {attempt.attempt}):")
            print(f"{'─'*70}")
            print(attempt.raw_critic)


def build_save_data(result: SynthesisRunResult) -> dict:
    return {
        "synthesis_model": result.synthesis_model,
        "critic_model": result.critic_model,
        "section_list": result.section_list,
        "signals_count": result.signals_count,
        "signals_by_section": result.signals_by_section,
        "signals_by_type": result.signals_by_type,
        "had_previous_model": result.had_previous_model,
        "synthesis_user_prompt": result.synthesis_user_prompt,
        "synthesis_elapsed_ms": result.synthesis_elapsed_ms,
        "synthesis_prompt_tokens": result.synthesis_prompt_tokens,
        "synthesis_completion_tokens": result.synthesis_completion_tokens,
        "raw_synthesis": result.raw_synthesis,
        "observations": [
            {"section": o.section_id, "confidence": o.confidence,
             "observation": o.observation, "changelog": o.changelog}
            for o in result.observations
        ],
        "checkin_topics": [
            {"section": t.section_id, "reason": t.reason}
            for t in result.checkin_topics
        ],
        "critic_passed": result.critic_passed,
        "attempts": [
            {"attempt": a.attempt, "gate": a.gate, "passed": a.passed,
             "feedback": a.feedback, "raw_critic": a.raw_critic,
             "elapsed_ms": a.elapsed_ms, "prompt_tokens": a.prompt_tokens,
             "completion_tokens": a.completion_tokens,
             "candidate_xml": a.candidate_xml}
            for a in result.attempts
        ],
        "error": result.error,
    }


def main():
    parser = argparse.ArgumentParser(description="User model synthesis + critic tuning harness")

    parser.add_argument("--user-id", type=str, help="User to read as (required when the install has several)")

    # Signal selection
    parser.add_argument("--all", action="store_true", help="Include already-synthesized signals")
    parser.add_argument("--limit", type=int, help="Cap signal count (oldest first)")
    parser.add_argument("--since", type=str, help="Only signals extracted at or after YYYY-MM-DD")

    # Context
    parser.add_argument("--fresh", action="store_true", help="Ignore the stored model (first-run simulation)")

    # Critic
    parser.add_argument("--skip-critic", action="store_true", help="Skip the anchor gate and the critic")
    parser.add_argument("--critic-only", action="store_true", help="Gate the stored model, no synthesis")
    parser.add_argument("--critic-route", type=str, default=None,
                        help="model_configs route for the critic (default: --route)")
    parser.add_argument("--critic-model", type=str, default=None,
                        help="Model ID for the critic (default: the critic route's model)")

    # Production runs both calls with the `batch` route and no temperature.
    add_llm_args(parser, default_route="batch", default_temperature=None, default_max_tokens=None)
    add_output_args(parser)

    args = parser.parse_args()

    result = run(args)
    print_result(result)

    if args.save:
        save_output(
            harness_name="user_model_synthesis",
            json_data=build_save_data(result),
            out_dir=args.out,
            model_slug=result.synthesis_model,
        )


if __name__ == "__main__":
    main()
