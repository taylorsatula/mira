# tests/protected/tuning_harnesses/ — read-only instruments that measure one production prompt against real data

## Files

- `harness_substrate.py` — the five things every instrument here needs: a route resolved from `model_configs`, a Vault credential, a read-enforced RLS connection, prompt loading, artifact saving. Open it before changing how any harness reaches a model, a user, or an output path.
- `extraction_tuning.py` — the memory-extraction prompt, built by `ExtractionEngine.build_extraction_payload` and parsed by the `MemoryProcessor` chain. Open it to compare extraction output across models or template revisions.
- `assessment_extraction_tuning.py` — assessment extraction, the first step of the user-model pipeline. Open it to tune what that step reads out of a conversation.
- `user_model_synthesis_tuning.py` — user-model synthesis plus its critic, with fresh, skip-critic and critic-only modes. Open it to tune either half without paying for the other.
- `segment_summary_tuning.py` — the segment-summary prompt, including the `<mira:display_title>`/`<mira:precis>`/`<mira:complexity>` tags. Open it when a summary reads wrong or a tag fails to parse.
- `portrait_synthesis.py` — portrait synthesis over real segment summaries; also owns the corpus fetch and user-message builder the blind run imports. Open it when a portrait reads wrong.
- `portrait_blind_run.py` — the same portrait prompt across several models, numbered for blind grading with the key kept out of the graded file. Open it to rank models without knowing which produced which block.
- `live_context_compaction_tuning.py` — live context compaction, including a rolling mode that resumes after a prior brief. Open it to tune the brief's structure, its range selection, or the contract validator.
- `subcortical_tuning.py` — the subcortical analysis turn end to end: real conversations, real retrieval capped as a turn caps it, the real tool-call decode. Open it when surfaced-memory selection or the analysis call reads wrong.
- `hub_discovery_tuning.py` — hub-discovery parameter sweeps over real entity links, no LLM. Open it before changing what makes a memory a hub.
- `linking_candidate_tuning.py` — linking-candidate sweeps over real embeddings, no LLM. Open it before changing a linking threshold or a candidate cap.

## Wiring

- Every harness → `harness_substrate.resolve_call` → the `model_configs` row named by `--route`: one place decides endpoint, model, credential, `reasoning_effort` and token ceiling, and the default route of each harness is the route its production caller uses. A harness that hardcodes a vendor model id measures a model this install does not run. `subcortical_tuning.py` resolves the same values but drives the app's `LLMProvider`, because its turn decodes a tool call and a plain chat POST can neither send nor read one.
- Every harness that reads user data → `harness_substrate.get_rls_connection` for SQL, or `setup_app_user_context` for app services. Resolving *which* user to read as is itself a cross-user read, so `resolve_user_id` opens the admin role while every data read runs under the service role with `app.current_user_id` set.
- `portrait_blind_run.py` imports the corpus fetch and user-message builder from `portrait_synthesis.py`, so a change to either reaches the blind run in the same commit.
- A harness that replicates a production formatter instead of calling it names its counterpart in its own module docstring. That docstring is the coupling's only declaration: a production formatting change that skips the harness silently makes the instrument measure a prompt the application no longer sends.

## Rules

- The current tree is the only specification. An older checkout of this repository holds earlier copies of these files that no longer match the code, and copying any of them back restores an instrument that measures a prompt nothing sends — the failure is silent, because the harness still runs and still prints plausible results.
- `harness_substrate.get_rls_connection` sets `default_transaction_read_only` and asserts it before returning, so an UPDATE, a DELETE, or DDL through that connection raises `ReadOnlySqlTransaction`. A connection a harness opens some other way — `app_session_manager`'s pools, which app services build from Vault — carries no such enforcement, so a service method that persists would still write.
- Run from the repository root, as a script (`python tests/protected/tuning_harnesses/<name>.py`): the prompt paths, the `data/tuning_test_results/` artifact root, and the `sys.path` entry that makes `clients.*` importable are all relative to the current directory.
- A harness measures the prompt the application sends, so when a template placeholder, tag name, formatter, or response parser changes, the harness that touches it changes in the same commit.
- Sweeping a parameter the application hardcodes means patching the module attribute for the run and restoring it in a `finally`. A leftover patch makes every later run in that process sweep a value the application does not use, and the numbers still look plausible.
- `--save` writes under `data/tuning_test_results/{harness}/YYYY-MM-DD/{json,md}/`, which is gitignored; `--out` redirects a run anywhere else. A run's artifacts are never committed.

Elsewhere: this directory owns the instrument, not the prompt it measures — each prompt's contract is its template under `config/prompts/` plus the service that fills it; the routing table for `--route` is `model_configs` itself; which role bypasses RLS is `clients/AGENTS.md`; and the admission that puts a file here is `tests/protected/AGENTS.md`. Why a given harness replicates rather than calls production is its module docstring, and how the corpus under `data/tuning_test_results/` was collected is `git log`. Every other destination this directory reaches is an edge — see `## Wiring`.
