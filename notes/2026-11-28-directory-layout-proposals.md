# Directory layout plan

This is a conceptual plan; nothing has moved yet. Install paths and reference churn are out of scope.

It keeps MIRA's classical layout: an API layer, services, a domain core, persistence, infrastructure clients and shared utilities, with the subsystems (`lt_memory`, `working_memory`, `tools`, `agents`, `auth`) on that foundation. It also keeps the central inventories (`actions.py`, `data.py`, `config.py`, the schema) where they are. What it changes is where individual files sit, so that both a person browsing the tree and an agent working down from the root find things by name and read only the rules that apply to them.

## Design rules

The harness loads a directory's `AGENTS.md` together with the map of every directory above it. A file's location therefore decides two things: whether its name is found from above, and which rules are read alongside it. Four rules follow from that:

1. **Names route.** From any directory, the names one level down should tell a reader which branch holds what they want, without opening it. The root map's registry backs this up as the routing table, one row per mapped directory.
2. **Rules sit as low as they can.** A rule goes in the map of the lowest directory that contains every file it governs. Any higher and it is read during unrelated work; any lower and it has to be repeated. A rule that governs a single file belongs in that file's docstring.
3. **Going down one branch never loads a sibling's rules.** If two groups of files in one directory follow different rules, they get separate subdirectories.
4. **Depth stays shallow, and names stay put.** Every level adds a map to every read, so a level must earn its place by routing. A file keeps its name when it moves, because names are what grep finds. `llm_provider.py` stays `llm_provider.py`, even inside `clients/llm/`.

## The evidence behind the placements

- **The request path is already layered correctly.** A WebSocket turn goes from `cns/api` to `cns/services/orchestrator.py`, then to `cns/core` and `cns/infrastructure`, then to `clients/`. Prompt composition is one event-bus round trip, and notifications go out after the commit.
- **There are four flows, and the larger directories mix them.** The four are the turn; the segment lifecycle (sweep, collapse, downstream pipelines); work outside any turn (dispatcher, agents, background-job notice, follow-up, pollers); and boot and shutdown. `cns/services/` holds all of the first three. `utils/` holds pieces of all four.
- **Most changes land in a few central files, and the central files change together.** In 375 commits:
  - `config.py` changed 33 times and `main.py` 24 times, with the schema, the orchestrator, `factory.py` and `actions.py` close behind.
  - `actions.py` and the schema changed together in 8 of 11 commits.
  - `scheduled_tasks.py` changed only when `main.py` did.
- **Two inventories are missing.**
  - Scheduled jobs: 13 registered from 10 files in 4 directories, by two mechanisms.
  - Per-user SQLite tables: three of them (`briefs`, `background_jobs`, `sidebar_audit`) keep their DDL in tool files instead of `userdata_manager.py`.
- **Eight `utils` modules import upward,** and that is why `utils/` imports 12 other packages. Everything else in `utils/` and `clients/` is real foundation code.
- **Three things break the `cns` layering.**
  - `cns/core` and `cns/infrastructure` import the segment vocabulary from `cns/services/segment_helpers.py`.
  - A repository imports `AssessmentSignal` from a service.
  - `follow_up_service` and `background_job_notice` import a lock TTL from `cns/api/chat.py` and the push function from `cns/api/websocket_chat.py`.
- **`distributed_lock.py` is only ever used as the per-user turn lock.** Five files construct their own `UserRequestLock` (in `cns/api` and `cns/services`), with three different TTLs.
- **Several loose `utils` modules have exactly one natural consumer.**
  - `text_sanitizer` and `document_processing` serve only the two chat endpoints.
  - `device_binding` serves only the heartbeat trigger.
  - `profile_validation` serves only `auth` and the profile action.
  - `skill_files` reads the skills that live in `working_memory/skills/`.

---

## The plan

Root listing, one level down:

```
agents/        sidebar agents: runtime, triggers, implementations
auth/          who a request is
clients/       connections to Postgres, Valkey, Vault, models, Lattice
cns/           the conversation: turns, segments, persistence, the HTTP layer
config/        settings, global and per user, and every word the model is told
database/      the schema and how it moves forward            (new)
deploy/        installer, updater, container and VM tooling
docs/  notes/  scripts/  tests/
lt_memory/     long-term memory
server/        the process: app, lifespan, jobs, boot gate     (new)
tools/         the tool framework and every tool
ui/            the clients people and agents use to talk to MIRA
utils/         foundation helpers
working_memory/ system-prompt composition, trinkets, skills
main.py        entry point: parse arguments, serve
```

`mcp/` is gone from the root. Its one file is a client of MIRA, so it moves to `ui/pi/`, which also stops it being confused with the MCP server mount in `cns/api/mcp.py`.

### `server/`: the process

```
server/
  app.py           ← main.py:create_app — middleware, routers, page mounts; the route inventory
  lifespan.py      ← main.py:lifespan — boot order and shutdown order
  jobs.py          ← utils/scheduled_tasks.py — one function that registers every scheduled
                     job by name; the duck-typed registry goes, and the use-day gate moves to
                     utils/scheduling/user_activity.py
  self_test.py     ← utils/power_on_self_test.py
main.py            stays at the root, reduced to argument parsing and serving
```

The root map's `## Wiring` bullets cover boot order, job registration before the scheduler starts, mounted surfaces and the MCP session manager. They move into `server/AGENTS.md`. Today they are read with every file in the repo; afterwards only when someone works on the process itself.

### `database/`: the schema and how it moves forward

```
database/
  mira_service_schema.sql      ← deploy/
  bootstrap_adopt.sql          ← deploy/
  schema_migrations.py         ← utils/ — the step runner, backup and restore
  migrations/                  ← deploy/migrations/ (unchanged inside, keeps its map)
  prepopulate_new_user.sql     ← deploy/
  deploy_database.sh           ← deploy/ — hand-provisioning tool
```

The schema changes with application code (`actions.py`) more often than with any installer phase. Editing it today loads the installer's 79-line map. Here it loads the database rules: the RLS table list paired with `clients/postgres_client.py:_RLS_COVERED_TABLES`, and the step contract. The runner sits beside the steps it runs.

### `cns/`: layering kept, exceptions removed, services sorted by flow

```
cns/
  api/                         unchanged; actions.py and data.py stay central
  core/
    segment_helpers.py         ← cns/services/ — the sentinel vocabulary is domain
    assessment_signal.py       new: AssessmentSignal, out of assessment_extractor.py
    (the rest unchanged)
  infrastructure/
    distributed_lock.py        ← utils/ — the turn lock, with its TTL constants; every
                                 holder imports from here instead of building its own
    (the rest unchanged)
  integration/                 event_bus.py, factory.py (factory also takes
                               UserDataManagerCleanupHandler out of userdata_manager.py)
  services/
    turn/                      orchestrator.py, tool_loop.py,
                               live_context_compaction_service.py, tool_call_summary_service.py
    surfacing/                 subcortical.py, memory_relevance_service.py
    segments/                  segment_collapse_handler.py, segment_timeout_service.py,
                               summary_generator.py, manifest_query_service.py
    pollers/                   unchanged
    learning/                  assessment_extractor.py, user_model_synthesizer.py, lora_service.py,
                               portrait_service.py, persona_service.py, system_prompt_parser.py
    proactive/                 follow_up_service.py, background_job_notice.py,
                               proactive_push.py (new: the sink websocket_chat.py registers into)
    peanutgallery/             peanutgallery_service.py, peanutgallery_model.py
    domaindocs/                domaindoc_summary_service.py, domaindoc_shares.py ← utils/
```

**Why each `cns/services/` subfolder exists.** Each takes the rules that today's 77-line services map applies only to it:

- **`turn/`:** turn entry, the compose round trip, tool results, the tool-call summaries, and the `MAX_LOCAL_TOOL_CALLS_PER_TURN` sizing.
- **`surfacing/`:** the memory-surfacing chain, the lite path, and the subcortical schema that serves as its prompt.
- **`segments/`:** the collapse walkthrough, the claim, the fan-out, the extraction seam, and the timeout job.
- **`learning/`:**
  - the anchor vocabulary, the critic loop and the three preview flows;
  - the two directive fields in the trinket hash;
  - the portrait read path and the signal type.
- **`proactive/`:** the two paths that write a message outside a turn and push it. They share one shape: take the lock, write, push.
- **`peanutgallery/`:** the observer, which has its own trigger and its own HUD injection.
- **`domaindocs/`:** section summaries and cross-user sharing. It is also the natural place to merge the section helpers that `cns/api/actions.py:DomainKnowledgeDomainHandler` and `domaindoc_tool.py` each keep their own copy of.

`cns/services/AGENTS.md` keeps only what spans every group: the factory builds all of these services, and getters raise until it has run. The sentinel vocabulary is read from `services`, `core`, `infrastructure`, `api` and `continuum_tool`, so its rule rises to `cns/AGENTS.md` with a one-line pointer from `tools/`.

**Layering after the moves:** `core` and `infrastructure` no longer import `services`, and `services` no longer imports `api`. The `cns` map's layering bullet loses all three exceptions.

### `utils/`: foundation only, grouped by what a caller is looking for

```
utils/
  user_context.py, timezone_utils.py, tag_parser.py     imported almost everywhere; stay at the root
  storage/        database_session_manager.py, userdata_manager.py, userdata_migrations.py,
                  user_credentials.py, artifact_store.py
  scheduling/     scheduler_service.py, scheduled_task_monitor.py, user_activity.py
  external/       http_client.py, url_safety.py, playwright_service.py, untrusted_content.py
  content/        text_sanitizer.py, document_processing.py, image_compression.py
  release/        release_identity.py, update_check.py, env_reconcile.py
  process/        self_restart.py, thread_monitor.py, perf.py, logging_config.py
```

`perf.py` loses `register_perf_routes` (the `/dev/perf/*` routes) to a new `cns/api/perf.py` beside `health.py`. That way the instrumentation no longer imports `auth`.

Leaving `utils/`:

| Module | New home |
|---|---|
| `lt_memory_jobs.py` | `lt_memory/` |
| `sidebar_jobs.py` | `agents/` |
| `failover_jobs.py`, `cost_accumulator.py`, `llm_tap.py` | `clients/llm/` |
| `tool_config_store.py` | `config/` |
| `skill_files.py` | `working_memory/` |
| `device_binding.py` | `agents/triggers/` |
| `profile_validation.py` | `auth/` |
| `domaindoc_shares.py` | `cns/services/domaindocs/` |
| `distributed_lock.py` | `cns/infrastructure/` |
| `schema_migrations.py` | `database/` |
| `power_on_self_test.py`, `scheduled_tasks.py` | `server/` |
| `nominatim_client.py`, `mcp_client.py` | deleted |

After this, nothing in `utils/` imports above the foundation. What each group's map takes from the 95-line `utils/AGENTS.md`:

- **`storage/`:** the per-user SQLite encryption and the cache lifetime.
- **`external/`:** URL-to-socket pinning, and the Chromium exception to it.
- **`process/`:** the restart latch's enter/exit pairing.
- **`scheduling/`:** the activity counter that every use-day job selects on.

`utils/AGENTS.md` keeps only the rules that span its groups:

- identity into RLS, from `user_context` to `storage/database_session_manager`;
- the probe user's identity and directory layout, from `user_context` to `storage/userdata_manager`.

### Smaller moves

- **`clients/`:** `llm_provider.py`, `cost_accumulator.py`, `llm_tap.py` and `failover_jobs.py` join `clients/llm/`, and `sqlite_client.py` is deleted. Six files remain at the root, each named for what it connects to, so they don't need further grouping.
- **`config/`:** gains `tool_registry.py` (← `tools/registry.py`) and `tool_config_store.py`. "Where is a tool's setting, and which of its fields are secret" then has one answer, and the `config → tools` and `utils → tools` imports go away. `vault.hcl` is deleted.
- **`config/prompts/`:** subfolders named after the code that loads them: `turn/`, `surfacing/`, `segments/`, `learning/`, `proactive/`, `peanutgallery/`, `domaindocs/`, `memory/`, plus `agents/` and `injection_screen/` as today. The two unloaded `memory_extraction_system_qwen_*.txt` files are deleted.
- **`working_memory/`:** gains `skill_files.py` beside `skills/`. `TRINKET_KEY_PREFIX` moves to `clients/valkey_client.py`, next to `BOOT_FLUSH_PRESERVE_PREFIXES`, because it is a Valkey keyspace name, and the writers outside the trinkets stop importing `trinkets/base.py` for it.
- **`tools/`:** `registry.py` leaves for `config/`. The DDL for `briefs`, `background_jobs` and `sidebar_audit` moves into `utils/storage/userdata_manager.py`, completing the per-user table inventory. `secondarytools_notincontextrn.zip` is deleted. Each tool's single-file contracts move out of `tools/implementations/AGENTS.md` into the tool's own docstring.
- **`agents/`:** gains `jobs.py`. `agents/triggers/` gains `device_binding.py`.
- **`lt_memory/`:** gains `jobs.py`.
- **`auth/`:** gains `profile_validation.py`. A new `auth/perimeter/` takes `remote_gate.py` and `security_middleware.py`: the off-box gate and the response headers wrap every request, and their rules have nothing to do with sessions or passkeys.
- **`ui/`:** gains `pi/` (← `mcp/talkto_mira.ts`). Its twin contract with the TUI endpoint store then sits under one map. `ui/tui/` gets `maintenance/` for `update.py` and `migrate.py`, the `mira update`/`status`/`migrate` commands, so their release and service-management rules leave the chat client's map. `BUILD_PLAN.md` and `FRONTEND_PLAN.md` move to `notes/`.
- **`deploy/`:** loses the SQL and `deploy_database.sh` to `database/`, and `mira_blog_schema.sql` is deleted. The remaining files share the installer rules, so `deploy/` stays flat.
- **Root `AGENTS.md`:** besides the boot wiring moving to `server/`, two codebase patterns that govern a single subtree move down. Preview-before-save goes to `cns/services/learning/`. Per-user trinket state ("trinkets are process-global singletons; never store user state on instance attributes") goes to `working_memory/trinkets/AGENTS.md`, which doesn't state it today. The doctrine, the map law, the registry and the patterns that really span the tree stay.

### What the plan does not do

- **No feature folders.** Tools stay together, as do trinkets.
- **The central inventories stay put.** `actions.py`, `data.py`, `config.py`, the schema and `factory.py` don't move or split.
- **No renames of `cns`, `lt_memory` or `working_memory`.** The root registry decodes them.
- **No grouping of `clients/` beyond `llm/`.**
- **No new level that only repeats its parent's rules.**

### Order of work

Each step leaves a working tree:

1. **Fix the dependency direction.** Move the turn lock, the segment vocabulary and `AssessmentSignal`, add the push sink, and move the tool registry and `TRINKET_KEY_PREFIX`.
2. **Complete the two inventories.** `server/jobs.py`, and the per-user DDL into `userdata_manager.py`.
3. **Create `server/` and `database/`,** and take the boot rules out of the root map.
4. **Split `cns/services/` and the prompt subfolders,** in one commit since they mirror each other.
5. **Split `utils/`** and move out the modules that have a single consumer.
6. **The small moves.**

---

## Alternatives considered

- **Only step 1 and step 2.** Dependencies point one way and the inventories are complete, but the two most-read directories stay unsorted. It is the right stopping point if the moves in steps 3–6 turn out not to pay for themselves.
- **The plan plus a `workers/` package for everything that runs without a request.** That would cover the jobs, the timeout sweep, `proactive/`, the pollers and `agents/`. One map would then hold the rules for code running outside a request: per-user context or `AdminSession`, copied context in every spawned thread, bounded waits, the turn lock, use-day gates, and the shutdown order. The cost is that each subsystem's cadence moves away from its logic, and `agents/` goes one level deeper. It is worth revisiting if background concurrency becomes the recurring source of bugs.

## Found along the way

These are not layout questions:

- **`cns/services/AGENTS.md` misdescribes collapse step 8 (verified).** It says each downstream stage tolerates failure on its own. In fact `segment_collapse_handler.py` runs the drain, extraction submission, the feedback loop and portrait synthesis in one `try`. A raise in `_trigger_downstream_processing` skips the feedback loop and the portrait for that segment. The drain also runs twice.
- **The device-wake job is registered only when the sidebar dispatcher is enabled (verified).** It sits after the early return in `utils/sidebar_jobs.py`. That is possibly intended.
- **Shutdown (reported by a tracer, not verified).** The teardown steps in `main.py:lifespan` aren't individually guarded, and the event bus is cleared while scheduler jobs may still be running (`wait=False`).
- **Possibly dead tables (reported, not verified).** `user_feedback`, `domain_knowledge_blocks` and `domain_knowledge_block_content` have no writer in the app.
- **Map drift.** `tools/implementations/AGENTS.md` describes a `pi_tool.py` that isn't in the tree.
