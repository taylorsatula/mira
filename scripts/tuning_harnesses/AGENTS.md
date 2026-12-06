# scripts/tuning_harnesses/ — read-only instruments that measure one production prompt against real data

## Files

- `harness_substrate.py` — the shared five: route resolution from `model_configs`, Vault credentials, an RLS-bound read-only connection, prompt loading, artifact saving. Open it before changing how any harness reaches a model, a user, or an output path.
- `extraction_tuning_test.py` — memory-extraction prompt. Open it to compare extraction output across models or prompt revisions.
- `assessment_extraction_tuning_test.py` — assessment extraction, the first step of the user-model pipeline. Open it to tune what the assessment step reads out of a conversation.
- `user_model_synthesis_tuning_test.py` — user-model synthesis plus its critic, as a two-call pipeline with a fresh/skip-critic/critic-only mode. Open it to tune either half without paying for the other.
- `segment_summary_tuning_test.py` — segment summary, including the `<mira:display_title>`/`<mira:precis>`/`<mira:complexity>` tags. Open it when a summary reads wrong or a tag fails to parse.
- `portrait_synthesis_test.py` — portrait synthesis over real segment summaries. Open it when a portrait reads wrong.
- `portrait_blind_run.py` — the same portrait prompt across several route models, numbered for blind grading. Open it to rank models on portraits without knowing which is which.
- `live_context_compaction_tuning_test.py` — live context compaction, including rolling mode that resumes after a prior brief. Open it to tune the brief's structure or its range selection.
- `subcortical_tuning_test.py` — the subcortical analysis turn end to end: warm cache, retrieve real memories, measure the turn. Open it when surfaced-memory selection or the analysis tool call reads wrong.
- `hub_discovery_tuning.py` — hub-discovery parameter sweeps over real entity links, no LLM. Open it before changing what makes a memory a hub.
- `linking_candidate_tuning.py` — linking-candidate sweeps over real embeddings, no LLM. Open it before changing a linking threshold or a candidate cap.

## Wiring

- Every harness takes its endpoint, model, credential, `reasoning_effort`, and token budget from `harness_substrate.resolve_call` over the `model_configs` row named by `--route`, so one place decides what a run measures; a harness that hardcodes a vendor model id instead measures a model this install does not run. `subcortical_tuning_test.py` resolves those values the same way but drives the app's `LLMProvider` rather than `harness_substrate.call_llm`, because its turn decodes a tool call and a plain chat POST can neither send nor read one.
- Every harness that reads user data → `harness_substrate.get_rls_connection` (SQL) or `setup_app_user_context` (app services). RLS fails closed, so a harness that skips both reads zero rows and reports an empty corpus as if the install had no data — and resolving *which* user to read as is itself a cross-user read, which is why `harness_substrate.resolve_user_id` opens the admin role.
- `portrait_blind_run.py` imports `fetch_summaries` and `USER_TEMPLATE` from `portrait_synthesis_test.py`, so a change to that file's fetch shape or template changes the blind run in the same commit.
- Each harness that replicates a production formatter rather than calling it names its counterpart in its own module docstring. That docstring is the coupling's only declaration: a production formatting change that skips the harness silently makes the instrument measure a prompt the application no longer sends.

## Rules

- Read-only, without exception. These run against a live install's database and memories; a harness that writes is broken, not convenient. Nothing here may call a service method that persists.
- The application never imports this directory, so nothing here is part of a turn, a boot, or a scheduled job. A behavior change tested only through a harness is unverified in production.
- Run from the repository root, as a script (`python scripts/tuning_harnesses/<name>.py`): prompt paths, the `data/tuning_test_results/` output root, and the `sys.path` entry that makes `clients.*` importable are all relative to the current directory.
- A harness measures the prompt the application sends, so when production formatting, a prompt template placeholder, tag name, or response parser changes, the harness that replicates it changes in the same commit. The failure is silent: the harness keeps running and reports the quality of a prompt nothing sends.
- Sweeping a parameter the application hardcodes means patching the module attribute for the run and reverting it in a `finally`. A leftover patch makes every later run in that process sweep a value the application does not use, and the numbers still look plausible.
- `--save` writes under `data/tuning_test_results/{harness}/YYYY-MM-DD/{json,md}/`, which is gitignored; `--out` redirects a run anywhere else. Never commit a run's artifacts.

Elsewhere: this directory owns the instrument, not the prompt it measures — each prompt's contract is the template under `config/prompts/` plus the service that fills it; the routing table for `--route` is `model_configs` itself; the service-versus-admin role split behind every connection here is `clients/AGENTS.md`. Why a harness replicates rather than calls production, per file, is its module docstring; how the corpus under `data/tuning_test_results/` was collected is `git log`. Every other destination this directory reaches is an edge — see `## Wiring`.
