"""
Portrait synthesis tuning harness: measure the portrait prompt on real segment summaries.

Reads collapsed segment summaries out of Postgres as the portrait service reads
them, assembles the synthesis prompt the service assembles, sends it to one
`model_configs` route's endpoint, and prints what came back with its token
accounting. Read-only: SELECTs plus one chat-completion POST, never a write.

## What it measures

The prompt text and the model's portrait, not the pipeline. A run prints the
route, model, effort, summarization count, the portrait, and the completion's
stats. `--system-prompt` and `--user-template` point at candidate templates, so
a revised prompt is judged against the same summaries the shipped one saw.

## Production facts the harness follows

- `cns/services/portrait_service.py::_call_llm` calls
  `generate_response(..., model_config="batch")`, so the default route here is
  `batch`; `--route` overrides it to measure a candidate route or model.
- `_call_llm` numbers summaries `[{i + 1}]`, joins them with a blank line, and
  substitutes with `str.replace("{segment_summaries}", numbered)` — not
  `str.format`. Both the numbering and the replacement are repeated below.
- `_call_llm` sends the templates as `system_prompt=` plus one user message,
  and returns `extract_text_content(response).strip()` (which is
  `response.text`).
- `_fetch_summaries` selects `messages.content` for rows whose metadata says
  `is_segment_boundary='true'` and `status='collapsed'`, bounded below by the
  activity date `ACTIVITY_DAY_WINDOW - 1` days back. That `content` column is
  where `segment_helpers.collapse_segment_sentinel` stores `summary`; the
  metadata `precis` key holds a two-sentence display compression, not the
  summary, and no metadata key named `summary` exists.
- `ACTIVITY_DAY_WINDOW` and `MIN_SUMMARIES` are imported from the service
  rather than copied, so a changed window moves the harness corpus with it.

## The seam it does not call, and why

`portrait_service._call_llm(summaries) -> str` is a usable seam: it needs no
orchestrator, no event bus, and no database write, and `get_llm_provider()`
constructs headlessly. It hardcodes `model_config="batch"`, which is exactly
the dial a tuning harness exists to turn, and it takes no prompt override. This
file therefore repeats its assembly and its call shape instead, and the route
default keeps the shipped configuration. CROSS-FILE-COUPLING: a change to
`_call_llm`'s numbering, substitution, or `.strip()` must be mirrored here.

## What makes a result untrustworthy

- The POST goes through `harness_substrate.call_llm`, not `LLMProvider`, so the
  retry/backoff, stall detection, and failover target of the live path are
  absent. The wire body is model, messages, max_tokens, temperature, and
  reasoning_effort, nothing else. A response here is evidence about the prompt
  and the model, never about the transport.
- The harness sets temperature explicitly (`--temperature`, default 1.0, the
  same value `config.api.temperature` defaults to). Production passes no
  temperature to `generate_response`, leaving the provider default in place.
- `--limit` truncates the corpus to the newest N summaries. Production takes
  every summary in the activity-day window with no cap, so a portrait produced
  here is tuned on less material than the live one.
- A run under `MIN_SUMMARIES` is refused rather than measured: production
  returns False without calling the model at that point, so a portrait from
  fewer summaries describes a path no turn takes.
- An empty completion exits non-zero instead of printing nothing: production
  raises `ValueError("Portrait synthesis produced no output ...")`, and treating
  an empty answer as a result would read as a bad prompt rather than a starved
  or broken model. Check `--timeout` and the reasoning warning before blaming
  the prompt.

## Usage

    # Shipped prompt, shipped route
    python scripts/tuning_harnesses/portrait_synthesis_test.py

    # A candidate route or model, and a revised template
    python scripts/tuning_harnesses/portrait_synthesis_test.py \\
      --route primary --limit 20 --system-prompt /tmp/portrait_system_v2.txt

Output (with --save):
    - data/tuning_test_results/portrait_synthesis/YYYY-MM-DD/md/portrait_synthesis_HHMMSS[_model].md
    - data/tuning_test_results/portrait_synthesis/YYYY-MM-DD/json/portrait_synthesis_HHMMSS[_model].json
"""
import argparse
import re
import sys

from psycopg.rows import dict_row

from harness_substrate import (
    add_llm_args,
    add_output_args,
    call_llm,
    get_rls_connection,
    load_prompt,
    print_stats,
    resolve_call,
    save_output,
)


# ============================================================================
# CONSTANTS
# ============================================================================

SYSTEM_PROMPT_PATH = "config/prompts/portrait_synthesis_system.txt"
USER_TEMPLATE_PATH = "config/prompts/portrait_synthesis_user.txt"

PRODUCTION_ROUTE = "batch"

SUMMARY_PLACEHOLDER = "{segment_summaries}"

USER_TEMPLATE = load_prompt(USER_TEMPLATE_PATH, label="user template")

_PLACEHOLDER_PATTERN = re.compile(r"\{[a-z_]+\}")


# ============================================================================
# PROMPT ASSEMBLY
# ============================================================================

def build_user_message(summaries: list[str], template: str = USER_TEMPLATE) -> str:
    """Number the summaries and substitute them into the user template.

    The numbering and the join are `portrait_service._call_llm`'s. A template
    carrying a second placeholder raises here: production substitutes with
    `str.replace` and would send that placeholder to the model as literal
    braces, so measuring it quietly would report on text the model never saw
    as intended.
    """
    unexpected = sorted(set(_PLACEHOLDER_PATTERN.findall(template)) - {SUMMARY_PLACEHOLDER})
    if unexpected:
        raise ValueError(
            f"User template carries placeholders this harness does not fill: {unexpected}. "
            "portrait_service._call_llm substitutes {segment_summaries} only."
        )

    numbered = "\n\n".join(f"[{i + 1}] {s}" for i, s in enumerate(summaries))
    return template.replace(SUMMARY_PLACEHOLDER, numbered)


# ============================================================================
# DATABASE
# ============================================================================

def fetch_summaries(limit: int | None = None, user_id: str | None = None) -> list[str]:
    """Fetch collapsed segment summaries, newest first, as the portrait service reads them.

    Repeats `portrait_service._fetch_summaries`: the sentinel's `content`
    column, filtered by the segment-boundary metadata pair and bounded by the
    activity date `ACTIVITY_DAY_WINDOW - 1` positions back. `limit` is a
    harness-only cap for prompt size; the service has none.
    """
    from cns.services import portrait_service

    conn, _ = get_rls_connection(user_id)
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT content FROM messages
                WHERE metadata->>'is_segment_boundary' = 'true'
                  AND metadata->>'status' = 'collapsed'
                  AND created_at >= COALESCE(
                      (SELECT activity_date FROM user_activity_days
                       ORDER BY activity_date DESC
                       LIMIT 1 OFFSET %s),
                      '1970-01-01'::date
                  )
                ORDER BY created_at DESC
                """,
                (portrait_service.ACTIVITY_DAY_WINDOW - 1,),
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    summaries = [row["content"] for row in rows if row["content"]]
    return summaries[:limit] if limit else summaries


# ============================================================================
# SYNTHESIS RUNNER
# ============================================================================

def run_synthesis(args, summaries: list[str]) -> dict:
    """Send the summaries through the portrait prompt and report the result."""
    call = resolve_call(args)
    system_prompt = load_prompt(
        args.system_prompt or SYSTEM_PROMPT_PATH,
        label="system prompt",
    )
    template = (
        load_prompt(args.user_template, label="user template")
        if args.user_template
        else USER_TEMPLATE
    )
    user_message = build_user_message(summaries, template)

    print(f"Route: {args.route}")
    print(f"Model: {call.model}")
    print(f"Endpoint: {call.endpoint}")
    print(f"Effort: {call.effort or '(route default)'}")
    print(f"Temperature: {call.temperature}")
    print(f"Max tokens: {call.max_tokens}")
    print(f"Summaries: {len(summaries)}")
    print(f"System prompt words (approx): ~{len(system_prompt.split())}")
    print(f"User message words (approx): ~{len(user_message.split())}")
    print("-" * 60)

    result = call_llm(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        model=call.model,
        endpoint=call.endpoint,
        api_key=call.api_key,
        max_tokens=call.max_tokens,
        temperature=call.temperature,
        effort=call.effort,
        timeout=call.timeout,
    )
    portrait = result.text.strip()

    if not args.quiet:
        print("\n=== PORTRAIT OUTPUT ===\n")
        print(portrait)
        print_stats(result, model=call.model)

    run_record = {
        "config": {
            "route": args.route,
            "model": call.model,
            "endpoint": call.endpoint,
            "effort": call.effort,
            "temperature": call.temperature,
            "max_tokens": call.max_tokens,
            "summaries_count": len(summaries),
            "system_prompt_path": args.system_prompt or SYSTEM_PROMPT_PATH,
            "user_template_path": args.user_template or USER_TEMPLATE_PATH,
        },
        "stats": {
            "finish_reason": result.finish_reason,
            "elapsed_ms": result.elapsed_ms,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
        },
        "reasoning_chars": len(result.reasoning),
        "portrait": portrait,
    }

    if args.save or args.out:
        save_output(
            harness_name="portrait_synthesis",
            json_data=run_record,
            markdown_text="\n".join([
                "# Portrait Synthesis",
                "",
                f"**Route**: {args.route}",
                f"**Model**: {call.model}",
                f"**Effort**: {call.effort or '(route default)'}",
                f"**Summaries**: {len(summaries)}",
                f"**Elapsed**: {result.elapsed_ms}ms",
                f"**Tokens**: {result.prompt_tokens} in / {result.completion_tokens} out",
                f"**Stop reason**: {result.finish_reason}",
                "",
                "## Portrait",
                "",
                portrait,
            ]),
            model_slug=call.model.split("/")[-1],
            out_dir=args.out,
        )

    if not portrait:
        print(
            "Error: the model returned no content. Production raises "
            "'Portrait synthesis produced no output' at this point; check "
            "--timeout, finish_reason, and the reasoning warning above.",
            file=sys.stderr,
        )
        sys.exit(1)

    return run_record


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Portrait synthesis tuning harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/tuning_harnesses/portrait_synthesis_test.py
  python scripts/tuning_harnesses/portrait_synthesis_test.py --route primary --limit 40
  python scripts/tuning_harnesses/portrait_synthesis_test.py --system-prompt /tmp/portrait_system_v2.txt
        """,
    )
    add_llm_args(parser, default_route=PRODUCTION_ROUTE, default_temperature=1.0)
    add_output_args(parser)
    parser.add_argument("--system-prompt", type=str, default=None,
                        help=f"System template path (default: {SYSTEM_PROMPT_PATH})")
    parser.add_argument("--user-template", type=str, default=None,
                        help=f"User template path (default: {USER_TEMPLATE_PATH})")
    parser.add_argument("--limit", type=int, default=20,
                        help="Newest N summaries to include; 0 uses the whole window (default: 20)")
    parser.add_argument("--user-id", type=str, default=None,
                        help="User to read as (default: the install's only user)")
    parser.add_argument("--quiet", action="store_true",
                        help="Print the stats but not the portrait text")
    args = parser.parse_args()

    from cns.services import portrait_service

    summaries = fetch_summaries(args.limit or None, args.user_id)
    if not summaries:
        print(
            "No collapsed segment summaries in the activity-day window; nothing to measure.",
            file=sys.stderr,
        )
        sys.exit(1)
    if len(summaries) < portrait_service.MIN_SUMMARIES:
        print(
            f"{len(summaries)} summaries available, below portrait_service.MIN_SUMMARIES "
            f"({portrait_service.MIN_SUMMARIES}); production skips synthesis at this count.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Fetched {len(summaries)} summaries from the database.\n")
    run_synthesis(args, summaries)


if __name__ == "__main__":
    main()
