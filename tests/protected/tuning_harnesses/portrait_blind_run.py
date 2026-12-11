"""
Portrait blind comparison: run one portrait prompt across several models, numbered.

Fetches the same corpus `portrait_synthesis.py` fetches, builds the same
user message, and sends it once per model in `--models` to the endpoint,
credential, and effort of the `model_configs` route named by `--route`. Writes
one text file whose blocks are labeled PORTRAIT 1..N with no model identity in
them, so a grader can rank the blocks without knowing which model produced
which. The grading key — block number to model — goes to the terminal and to a
separate JSON artifact, so grading the text file cannot reveal an identity; the
artifact's write order is `save_output`'s, which emits JSON before markdown, so
the key exists on disk before the blocks do. Read-only: the SELECTs of the
shared fetch plus one POST per model.

## What it measures

How a set of models answers the shipped portrait prompt on one user's real
summaries, as a ranking signal for the prompt and the model, not the pipeline.

## Production seams it calls

- `portrait_synthesis_test.fetch_summaries` and
  `portrait_synthesis_test.build_user_message` — the service-shaped corpus read
  and the `[_number_]` substitution, shared with the single-run harness so the
  blind run cannot drift from it.
- `portrait_synthesis_test.USER_TEMPLATE` — the shipped user template, read
  from `config/prompts/portrait_synthesis_user.txt` at import.
- Default route `batch`: `portrait_service._call_llm` calls
  `generate_response(..., model_config="batch")`, so block identity differs
  only in the model, never in the surrounding configuration.

## What makes a result untrustworthy

- Every model is reached through the one route's endpoint and credential. A
  model id that route's gateway does not serve fails here and would fail no
  production call: `--route` exists to point the run at a gateway that serves
  your candidate list.
- The POST goes through `harness_substrate.call_llm`, not `LLMProvider`, so
  retry/backoff, stall detection, and the failover target are absent. A model
  that answers here may still fail the live path, and a timeout here is a
  timeout of `--timeout`, not of `config.api.timeout`.
- One route `max_tokens` and one `--temperature` apply to every model, so
  rank differences caused by a model preferring a different budget are folded
  into the comparison.
- `--limit` caps the corpus below what production sends. Rank order from a
  truncated corpus says nothing about order at full size.
- A failed model contributes an `(error: ...)` block, and the key records it;
  ranking an error block against real portraits measures nothing.
- Blocks are written in `--models` order. The file hides identity only insofar
  as the key is not read first; anything that prints the key before grading
  breaks the comparison.

## Usage

    python tests/protected/tuning_harnesses/portrait_blind_run.py \\
      --models inkling-2-small,muse-spark-open --limit 20 --out /tmp/harness-smoke

Without `--save` or `--out` the blocks print to the terminal and nothing is
written; `--save` writes under `data/tuning_test_results/portrait_blind_run/`.
"""
import argparse
import sys

from harness_substrate import (
    add_llm_args,
    add_output_args,
    call_llm,
    load_prompt,
    resolve_call,
    save_output,
)
from portrait_synthesis import (
    PRODUCTION_ROUTE,
    SYSTEM_PROMPT_PATH,
    USER_TEMPLATE,
    build_user_message,
    fetch_summaries,
)


def parse_models(raw: str | None, fallback: str) -> list[str]:
    """Split `--models` into model ids, falling back to the route's own model.

    A one-entry list has nothing to compare, so it warns rather than failing: a
    single-block run is how a new prompt is eyeballed before a real ranking.
    """
    if not raw:
        print(
            f"No --models given; comparing the route's own model ({fallback}) alone.\n",
            file=sys.stderr,
        )
        return [fallback]
    models = [m.strip() for m in raw.split(",") if m.strip()]
    if len(models) == 1:
        print("Only one model in the list; there is nothing to rank against.\n", file=sys.stderr)
    return models


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Portrait synthesis blind comparison across models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tests/protected/tuning_harnesses/portrait_blind_run.py --models inkling-2-small,muse-spark-open
  python tests/protected/tuning_harnesses/portrait_blind_run.py --route primary --models glm-5.3-flash,inkling-2-small --limit 40 --save
        """,
    )
    add_llm_args(parser, default_route=PRODUCTION_ROUTE)
    add_output_args(parser)
    parser.add_argument("--models", type=str, default=None,
                        help="Comma-separated model ids to compare (default: the route's model)")
    parser.add_argument("--system-prompt", type=str, default=None,
                        help=f"System template path (default: {SYSTEM_PROMPT_PATH})")
    parser.add_argument("--limit", type=int, default=20,
                        help="Newest N summaries to include; 0 uses the whole window (default: 20)")
    parser.add_argument("--user-id", type=str, default=None,
                        help="User to read as (default: the install's only user)")
    args = parser.parse_args()

    call = resolve_call(args)
    models = parse_models(args.models, call.model)

    system_prompt = load_prompt(args.system_prompt or SYSTEM_PROMPT_PATH, label="system prompt")
    summaries = fetch_summaries(args.limit or None, args.user_id)
    if not summaries:
        print(
            "No collapsed segment summaries in the activity-day window; nothing to compare.",
            file=sys.stderr,
        )
        sys.exit(1)

    user_message = build_user_message(summaries, USER_TEMPLATE)
    print(f"Route: {args.route}  Endpoint: {call.endpoint}")
    print(f"Fetched {len(summaries)} summaries; comparing {len(models)} models.\n")

    blocks: list[str] = []
    key: list[dict] = []

    for idx, model in enumerate(models, 1):
        print(f"--- Block {idx} of {len(models)} ---")
        try:
            result = call_llm(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                model=model,
                endpoint=call.endpoint,
                api_key=call.api_key,
                max_tokens=call.max_tokens,
                temperature=call.temperature,
                effort=call.effort,
                timeout=call.timeout,
            )
            text = result.text.strip() or "(no content returned)"
            print(f"    Done in {result.elapsed_ms}ms, finish_reason={result.finish_reason}\n")
            key.append({
                "block": idx,
                "model": model,
                "status": "completed",
                "finish_reason": result.finish_reason,
                "elapsed_ms": result.elapsed_ms,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
                "chars": len(text),
            })
        except Exception as error:
            text = f"(error: {error})"
            print(f"    Failed: {error}\n")
            key.append({"block": idx, "model": model, "status": "failed", "error": str(error)})

        blocks.append(
            "========================================\n"
            f"PORTRAIT {idx}\n"
            "========================================\n\n"
            f"{text}\n\n\n"
        )

    blind_text = "".join(blocks)

    if args.save or args.out:
        save_output(
            harness_name="portrait_blind_run",
            json_data={
                "config": {
                    "route": args.route,
                    "endpoint": call.endpoint,
                    "effort": call.effort,
                    "temperature": call.temperature,
                    "max_tokens": call.max_tokens,
                    "summaries_count": len(summaries),
                    "models": models,
                },
                "grading_key": key,
            },
            markdown_text=blind_text,
            out_dir=args.out,
        )
    else:
        print(blind_text)
        print("Nothing written; pass --save or --out to keep the blind file.\n")

    print("=== GRADING KEY — hand only the block text to the grader ===")
    for entry in key:
        if entry["status"] == "completed":
            print(f"  PORTRAIT {entry['block']}: {entry['model']}  ({entry['elapsed_ms']}ms)")
        else:
            print(f"  PORTRAIT {entry['block']}: {entry['model']}  FAILED: {entry['error']}")


if __name__ == "__main__":
    main()
