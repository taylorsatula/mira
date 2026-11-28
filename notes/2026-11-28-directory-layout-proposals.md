# Directory layout proposals

This is a conceptual proposal; nothing has moved yet. Install paths and reference churn are out of scope.

It works within MIRA's classical layout rather than replacing it: an API layer, services, a domain core, persistence, infrastructure clients, and shared utilities, with subsystems such as `lt_memory`, `working_memory`, `tools`, `agents` and `auth` sitting on top of that foundation.

## What I looked at

- **Five end-to-end traces:** one chat turn over the WebSocket; a segment collapse and everything downstream of it; boot, scheduled jobs and shutdown; the work done when no turn is running (sidebar dispatcher and agents, the background-job notice, the follow-up nudge, the pollers); and a map of which module owns every Postgres table, per-user SQLite table, Valkey key and `data/` path.
- **Git history:** 375 commits back to October 2025. I counted how often each file changes and which files change together, skipping sweeping commits that touch more than 20 files.
- **The import graph,** separating top-of-file imports from imports made inside function bodies, to see which packages depend on which.
- **Every `AGENTS.md` map's Wiring and Rules sections.**

## What the evidence says

**1. The request path is already cleanly layered.** A WebSocket turn goes from `cns/api` to `cns/services/orchestrator.py`, then to `cns/core` and `cns/infrastructure`, then to `clients/`. Prompt composition is one round trip over the event bus. Notifications go out after the commit (`TurnCompletedEvent` has five subscribers). The `api → services → infrastructure → core` contract in `cns/AGENTS.md` matches the code, apart from the exceptions in point 5.

**2. There are four information flows, and they are shaped differently.**

- **The turn:** synchronous, one per user under the `user_lock:{user_id}` lock in Valkey.
- **The segment lifecycle:** a five-minute sweep decides a segment has gone quiet, the segment collapses, and then the downstream work runs (summary, memory extraction, user model, portrait, Persona, and the curator spawn). This is mostly LLM calls on the `batch` route, off the request path.
- **Work outside any turn:** the sidebar dispatcher and its agents, the background-job notice, the follow-up nudge, and the pollers. These run on scheduler and daemon threads, set the user context by hand, and take the same turn lock as a turn.
- **Boot and shutdown:** a fixed order in `main.py:lifespan`.

**3. Most changes land in a small set of central files.**

| File | Commits touching it |
|---|---|
| `config/config.py` | 33 |
| `deploy/finalize.sh` | 26 |
| `main.py` | 24 |
| `deploy/mira_service_schema.sql` | 23 |
| `deploy/deploy.sh` | 20 |
| `cns/services/orchestrator.py` | 19 |
| `tools/implementations/bash_tool.py` | 15 |
| `clients/llm_provider.py` | 14 |
| `cns/api/websocket_chat.py` | 13 |
| `cns/integration/factory.py` | 11 |
| `cns/api/actions.py` | 11 |

These files also change in pairs:

| Pair | Changed together |
|---|---|
| `main.py` and `utils/scheduled_tasks.py` | every time either changed (5 of 5) |
| `cns/core/message.py` and `orchestrator.py` | 6 of 7 |
| `cns/integration/factory.py` and `working_memory/composer.py` | 5 of 6 |
| `cns/api/actions.py` and the schema | 8 of 11 |

A typical feature edits the settings in `config.py`, a table in the schema, an action in `actions.py`, a line of wiring in `factory.py`, and its own tool, trinket or service files. The central files are where the work happens.

**4. Maintainability rests on inventories: one file per kind of entry point.** This is the general form of the point about `actions.py`.

| Kind of entry point | Inventory | State today |
|---|---|---|
| Settings | `config/config.py` | single |
| HTTP routes | `main.py:create_app` | single |
| Mutations / reads | `cns/api/actions.py` / `data.py` | single |
| Postgres tables | `deploy/mira_service_schema.sql` | single |
| Per-user SQLite tables | `utils/userdata_manager.py` | **three exceptions:** the tables `briefs`, `background_jobs` and `sidebar_audit` keep their DDL in `heartbeat_tool.py`, `bash_tool.py` and `sidebar_tool.py` |
| Trinkets and event subscribers | `cns/integration/factory.py` | single |
| Tools | `tools/implementations/` (directory scan) | single |
| Agent types / triggers | `agents/specs.py` / `agents/triggers/registry.py` | single |
| Prompt templates | `config/prompts/` | single, but 49 files flat |
| **Scheduled jobs** | none | **13 jobs registered from 10 files in 4 directories, by two mechanisms:** named calls in `main.py`, and a duck-typed registry in `utils/scheduled_tasks.py` that builds services by name |
| Valkey key prefixes | none | about 20 prefixes built ad hoc. The only list is `BOOT_FLUSH_PRESERVE_PREFIXES`, which names only the prefixes that must survive a boot flush |

The two missing inventories are the two places where the boot trace found trouble.

**5. Almost all of `utils/` is real foundation code; eight modules are not.** `utils/` imports 12 other packages, nearly everything above it, which is what makes it read as a junk drawer. Only eight of its modules import upward:

| Module | Imports from | What it really is |
|---|---|---|
| `power_on_self_test` | `auth`, three `cns` packages, `lt_memory`, `tools` | the boot gate |
| `scheduled_tasks` | `cns.services`, `lt_memory` | job registration, plus the use-day gate |
| `lt_memory_jobs` | `lt_memory` | memory's jobs |
| `sidebar_jobs` | `agents` | the dispatcher's job |
| `domaindoc_shares` | `working_memory` | domaindoc sharing; it imports only to read `TRINKET_KEY_PREFIX` |
| `tool_config_store` | `tools` | it reads `tools/registry.py` to find secret fields |
| `userdata_manager` | `cns.integration` | holds an event subscriber class |
| `perf` | `auth` | contains HTTP routes |

Every other module in `utils/` and `clients/` imports only other foundation code. Three more `utils` modules exist only for `clients/llm`: `cost_accumulator`, `llm_tap` and `failover_jobs`.

**6. The `cns` layering has three exceptions, two of them in the wrong direction.**

- **Core and persistence import a service.** `cns/core` (`message_formatter`, `segment_cache_loader`) and `cns/infrastructure/continuum_repository` import `cns/services/segment_helpers`. That module holds the segment sentinel vocabulary and the marker builders, which are domain types.
- **A repository imports a type from a service.** `cns/infrastructure/feedback_repository` imports the `AssessmentSignal` type from `cns/services/assessment_extractor`.
- **Two services import from the API layer.** `follow_up_service` and `background_job_notice` reach into `cns/api/chat.py` for `_HTTP_TURN_LOCK_TTL_SECONDS` and into `cns/api/websocket_chat.py` for `push_proactive_message_sync`.

**7. Grep changes what a folder is for.** An agent finds `reminder` across three directories in one search, so folders don't need to gather a feature for agents' sake. What folders still decide:

- **What a person sees when scanning the tree.**
- **Which maps load.** Editing `utils/user_context.py` today loads the 95-line `utils/AGENTS.md`, SSRF and boot-gate rules included.
- **Whether names stay distinctive.** `reminder_tool.py` is a good grep target; a `tool.py` in every folder would not be.

The proposals below keep every file name distinctive.

---

## Layout A: honest layers

Same top-level directories. Move only what imports the wrong way, so each directory's name becomes true.

| Move | Why |
|---|---|
| `utils/lt_memory_jobs.py` → `lt_memory/jobs.py` | memory's cadence lives with memory |
| `utils/sidebar_jobs.py` → `agents/jobs.py` | the dispatcher's job lives with the dispatcher |
| `utils/failover_jobs.py`, `cost_accumulator.py`, `llm_tap.py` → `clients/llm/` | they exist only for the LLM boundary; this also removes the `clients ↔ utils` mutual import |
| `clients/llm_provider.py` → `clients/llm/provider.py` | the LLM boundary becomes one package |
| `tools/registry.py` → `config/tool_registry.py` | it is the tool config-class registry; removes both `config → tools` and `utils → tools` |
| `cns/services/segment_helpers.py` → `cns/core/segment_helpers.py` | the sentinel vocabulary is domain; removes the core → services and repository → services exceptions |
| `AssessmentSignal` → `cns/core/assessment_signal.py` | a type that crosses layers belongs in core |
| new `cns/infrastructure/turn_lock.py`, holding the shared `UserRequestLock` instance and its TTL | the turn lock is a conversation invariant, not an HTTP detail; services stop importing `cns/api/chat.py` |
| `push_proactive_message_sync`: the WebSocket module registers itself as a sink in a new `cns/services/proactive_push.py` | services stop importing `cns/api/websocket_chat.py` |
| `TRINKET_KEY_PREFIX` → `clients/valkey_client.py`, next to `BOOT_FLUSH_PRESERVE_PREFIXES` | a Valkey keyspace name; removes `utils → working_memory` |
| `UserDataManagerCleanupHandler` → `cns/integration/factory.py` | event subscribers are wired in the composition root |
| the perf routes in `utils/perf.py` → `cns/api/perf.py` | routes live with routes |
| the DDL for `briefs`, `background_jobs` and `sidebar_audit` → `utils/userdata_manager.py` | completes the per-user table inventory |
| `scheduled_tasks.py`'s duck-typed registry removed; `get_users_due_for_job` → `utils/user_activity.py`; every job registration becomes one named call in `main.py:lifespan` | completes the job inventory, in the file that always changes with it anyway |

Deletions:

- `clients/sqlite_client.py`
- `cns/services/background_digest.py`
- `utils/nominatim_client.py`
- `utils/mcp_client.py`
- `tools/implementations/secondarytools_notincontextrn.zip`
- `config/vault.hcl`
- `deploy/mira_blog_schema.sql`
- the two unloaded `memory_extraction_system_qwen_*.txt` prompts
- the `pytest` pins

`power_on_self_test.py` stays in `utils/` as the one named exception. A boot gate has to reach everything.

**Result:** `utils/` and `clients/` import nothing above themselves except the boot gate. `cns` has no layering exceptions left to document. The two missing inventories exist. About fifteen moves, none of them a new directory except one small file each in `cns/infrastructure` and `cns/services`.

**What A leaves alone:** the 22-file `cns/services/`, the 32 remaining modules in flat `utils/`, and the flat prompts.

---

## Layout B: Layout A, plus the large directories sorted by flow (my recommendation)

Everything in A, then the three large directories get subfolders that follow the flows in point 2. The top level is unchanged except for one small `boot/` package.

```
main.py                       entry point and lifespan (unchanged role)
boot/                         main.py's companions: the two files that change with it
  self_test.py                ← utils/power_on_self_test.py
  jobs.py                     ← utils/scheduled_tasks.py, reduced to the one inventory of
                                every register call; main.py calls it

cns/
  api/  core/  infrastructure/  integration/     unchanged roles
  services/
    turn/                     orchestrator.py, tool_loop.py, subcortical.py,
                              memory_relevance_service.py, live_context_compaction_service.py,
                              tool_call_summary_service.py, peanutgallery_service.py,
                              peanutgallery_model.py
    segments/                 segment_collapse_handler.py, segment_timeout_service.py,
                              summary_generator.py, manifest_query_service.py, pollers/
    learning/                 assessment_extractor.py, user_model_synthesizer.py, lora_service.py,
                              portrait_service.py, persona_service.py, system_prompt_parser.py
    proactive/                follow_up_service.py, background_job_notice.py, proactive_push.py
    domaindoc_summary_service.py

utils/                        foundation only
  user_context.py, timezone_utils.py, tag_parser.py, text_sanitizer.py, profile_validation.py,
  document_processing.py, image_compression.py, tool_config_store.py, skill_files.py,
  domaindoc_shares.py, device_binding.py, self_restart.py
  storage/                    database_session_manager.py, distributed_lock.py, userdata_manager.py,
                              userdata_migrations.py, user_credentials.py, artifact_store.py
  scheduling/                 scheduler_service.py, scheduled_task_monitor.py, user_activity.py
  external/                   http_client.py, url_safety.py, playwright_service.py, untrusted_content.py
  release/                    release_identity.py, update_check.py, env_reconcile.py, schema_migrations.py
  observability/              perf.py, logging_config.py, thread_monitor.py

clients/                      postgres_client.py, valkey_client.py, vault_client.py,
                              embeddings_provider.py, systemone_client.py, lattice_client.py
  llm/                        provider.py, cost_accumulator.py, llm_tap.py, failover_job.py, the rest
    dialects/                 unchanged

config/prompts/
  turn/                       subcortical_*, tool_call_summary_*, live_context_compaction_*,
                              peanutgallery_*, thinking_block_instructions, behavioral_primer
  segments/                   segment_summary_*, synthesis_summary_*, pending_memory_entities_*
  learning/                   assessment_extraction_*, user_model_*, lora_refinement_system,
                              portrait_*, persona_*, repulsion_rewriter_*
  memory/                     memory_extraction_*, entity_merge_*
  proactive/                  follow_up_system, background_job_notice_system
  agents/  injection_screen/  unchanged
  domaindoc_summary_*, untrusted_content_directive

lt_memory/  working_memory/  tools/  agents/  auth/  scripts/  ui/       unchanged
```

**Why these subfolders.**

- **The `cns/services/` groups are the flows.**
  - `turn/` is everything that runs inside a user's turn.
  - `segments/` is the sweep and the collapse.
  - `learning/` is the post-collapse pipelines that learn about the user and refine Persona. They share the anchor vocabulary, the critic loop and the preview flow, and those three Rules in today's services map already apply only to them.
  - `proactive/` is the two paths that write a message outside a turn and push it to the user. They share one shape: lock, write, push.
  - Each group's map then holds only its own flow's rules, and the "Collapse" walkthrough in today's services map becomes `segments/AGENTS.md`.
- **The prompt subfolders mirror the service subfolders,** so a template sits under the same name as the code that loads it. `load_prompt` already accepts subdirectories.
- **The `utils/` groups split the largest map.** Today one `utils/AGENTS.md` (95 lines) loads for any edit to any of 39 modules. After the split, the RLS and per-user SQLite rules load with `storage/`, the SSRF pinning rules with `external/`, and the step-runner rules with `release/`. Modules imported almost everywhere (`user_context`, 82 importing files; `timezone_utils`, 66) stay at the root, so the most common imports don't get longer.
- **`boot/` exists because history says so.** `scheduled_tasks.py` has changed only when `main.py` changed, and half of `power_on_self_test.py`'s commits also changed `main.py`. Both reach every layer by design. Next to `main.py` they stop being exceptions inside `utils/`.

**What B deliberately does not do:**

- **No feature folders.** Tools stay in `tools/implementations/`, trinkets in `working_memory/trinkets/`.
- **No split of `actions.py`.**
- **No rename of `cns`.**
- **No `infra/inference` split of `clients/`.** Once `llm_provider.py` moves into `clients/llm/`, six files remain at the `clients/` root, and with distinctive names that is fine.

**New maps:** `boot/`, the four `cns/services/` subfolders (`pollers/` keeps its own), and the five `utils/` subfolders. `cns/services/AGENTS.md` and `utils/AGENTS.md` shrink to their routing lines and the rules that span their children.

---

## Layout C: Layout B, plus a `workers/` package

C keeps B's sorting and adds one classical split, the web/worker division. Everything that runs without a request moves into one package:

```
workers/
  jobs.py                     the scheduled-job inventory (← boot/jobs.py)
  segment_timeout.py          ← cns/services/segments/segment_timeout_service.py
  proactive/                  ← cns/services/proactive/
  pollers/                    ← cns/services/segments/pollers/
  agents/                     ← agents/ (dispatcher, base, spawn, specs, implementations/, triggers/)
  maintenance/                ← lt_memory/jobs.py, the auth cleanup and account-GC job bodies
```

**What C gains:** the rules for code that runs outside a request are spread today across the root `AGENTS.md`, `utils/`, `cns/services/` and `agents/`. Under C, one map would own them all:

- set the user context per user, or use an `AdminSession`;
- copy the context into every thread you spawn;
- put a bound on every wait;
- take the turn lock before touching a user's segment;
- gate on use days;
- register jobs before the scheduler starts;
- respect the shutdown order.

You would also see every background activity in one listing.

**What C costs:**

- **The trigger and the logic separate.** A subsystem's cadence is no longer next to its logic: memory's sweeps sit in `workers/maintenance/` while memory stays in `lt_memory/`. The collapse stays in `cns/services/segments/`, but the sweep that triggers it moves out.
- **`agents/` moves down a level,** and the agent framework is a subsystem in its own right, not just a worker.

C is the right choice if bugs in background concurrency turn out to be a recurring cost. If they don't, it trades subsystem cohesion for a grouping by runtime role.

---

## Side by side

| | A: honest layers | B: plus sorted by flow | C: plus `workers/` |
|---|---|---|---|
| Dependencies point one way | yes, except the boot gate | yes | yes |
| Job and per-user DDL inventories complete | yes | yes | yes |
| `cns/services/`, `utils/` and the prompts sorted | no | yes | yes |
| Rules for out-of-request code in one map | no | no | yes |
| Subsystems keep their own jobs | yes | yes | no |
| New top-level directories | none | `boot/` | `boot/` folded into `workers/` |
| Size of the change | about fifteen moves | A plus regrouping inside three directories | B plus moving `agents/` and the background entry points |

## Recommendation

**I recommend B.** A fixes the one structural defect, dependencies that point the wrong way, but it leaves the two directories where most reading happens (`cns/services/`, `utils/`) unsorted. B sorts them along the flows the traces found, completes the two missing inventories, and changes nothing about where features or entry points live. C is a sound alternative, but it pays with subsystem cohesion for a benefit the evidence so far doesn't demand.

B can also be done in order, each step leaving a working tree:

1. Layout A's moves.
2. The `cns/services/` subfolders and the prompt subfolders, in one commit, since they mirror each other.
3. The `utils/` subfolders.
4. `boot/`.

## Found along the way

Things the traces turned up that are not layout questions:

- **`cns/services/AGENTS.md` misdescribes collapse step 8 (verified).** It says each downstream stage tolerates failure on its own. In fact `segment_collapse_handler.py` runs the pending-memory drain, extraction submission, the feedback loop and portrait synthesis in one `try`. A raise in `_trigger_downstream_processing` skips the feedback loop and the portrait for that segment; the sentinel is flagged `downstream_failed`. The drain also runs twice (before and after extraction), and the map doesn't mention the second run.
- **The device-wake job is registered only when the sidebar dispatcher is enabled (verified).** It sits after the early return in `utils/sidebar_jobs.py:register_sidebar_jobs`. That may be intended, since heartbeat needs the dispatcher. It is not required by the boot gate.
- **Shutdown (reported, not verified).** The tracer says the teardown steps in `main.py:lifespan` aren't individually guarded, so one raise skips the pool and session-manager cleanup. It also says the event bus is cleared while scheduler jobs may still be running, because the scheduler stops with `wait=False`.
- **Possibly dead tables (reported, not verified).** `user_feedback`, `domain_knowledge_blocks` and `domain_knowledge_block_content` have grants and RLS but no writer in the app. Confirm before relying on them or dropping them.
- **Duplicated domaindoc logic (verified by name, logic not compared).** `DomainKnowledgeDomainHandler` in `cns/api/actions.py` carries its own copies of `domaindoc_tool`'s section helpers (`_resolve_section_by_header`, `_section_depth`, `_record_version`). `MemoryDomainHandler` builds its own `LTMemoryDB` write path beside `memory_tool`'s.
- **Map drift.** `tools/implementations/AGENTS.md` describes a `pi_tool.py` that isn't in the tree.
