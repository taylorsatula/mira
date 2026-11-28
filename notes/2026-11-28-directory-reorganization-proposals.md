# Directory reorganization: three proposals

Conceptual proposal only. Nothing has moved yet. Install paths, update compatibility and reference churn are deliberately out of scope.

## What the current tree looks like, measured

The tree has 25 Python directories under 12 top-level names. Two of them are junk drawers. `utils/` holds 39 modules covering about nine unrelated concerns. `cns/services/` holds 22, spanning the turn engine, the segment lifecycle, the user model, Persona, the peanut-gallery observer, and two feature services.

The bigger problem is not drawer size. It is that **features are sliced by layer**. A feature's tool sits in `tools/implementations/`, its trinket in `working_memory/trinkets/`, its HTTP handler inside the 3,400-line `cns/api/actions.py`, its service in `cns/services/`, its repository in `cns/infrastructure/`, and its helper in `utils/`. Counted as "how many directories hold this feature's Python files", the 17 features I traced span 58 directories in total. A few examples:

| Feature | Directories today | Where |
|---|---|---|
| heartbeat briefs | 5 | `agents/implementations`, `agents/triggers`, `cns/api`, `tools/implementations`, `utils` |
| long-term memory | 8 | `lt_memory`, `lt_memory/processing`, `cns/services`, `tools/implementations`, `working_memory/trinkets`, `agents/implementations`, `agents/triggers`, `utils` |
| subagents | 6 | `agents`, `agents/triggers`, `tools/implementations`, `working_memory/trinkets`, `cns/api`, `utils` |
| user model | 4 | `cns/services`, `cns/infrastructure`, `working_memory/trinkets`, `auth` |
| domaindocs | 4 | `tools/implementations`, `working_memory/trinkets`, `cns/services`, `utils` (plus a 1,300-line slice of `cns/api/actions.py`) |

The maps show the same thing. I counted the `Counterpart:` citations in every map's `## Wiring` section. The maps with the most edges are `utils/` (62), `cns/services/` (62) and `tools/implementations/` (46). Many of those edges are twin contracts between pieces of one feature that happen to sit in different directories. Some examples:

- the reminder row projection shared by `reminder_tool` and `reminder_manager`;
- the domaindoc section model shared by the tool, the trinket and `DomainKnowledgeDomainHandler`;
- the `location:{user_id}` cache keys shared by `cns/api/location.py` and `location_trinket`;
- the read sources `lora_trinket` and `persona_trinket` render from `cns/infrastructure/`;
- `AssessmentSignal`, which `feedback_repository` imports upward from `cns/services/`.

I also counted imports that cross a directory boundary. That number is not useful: it sits between 83% and 89% in every layout, because layers import each other by nature. Neither the current tree nor any proposal below is judged on it.

## The sorting rule

When a file is read, the harness loads the `AGENTS.md` of its directory and every ancestor directory. A directory therefore decides which invariants are in context while a file is being edited. That gives one sorting rule:

> **If changing this file means another file must change in the same commit, they belong under the same directory, so that one map states the contract.**

Today that rule is inverted for most features. The contract sits in two or three maps, and it is in context only if the editing agent happens to open the other directory.

A second rule keeps this from turning into a hierarchy of empty boxes: **show tiers by listing order, not by wrapper folders.** A folder such as `engine/` or `foundation/` would hold no invariant of its own. Its map would have nothing to say, and every path would get one segment longer for nothing. The layouts below list the top-level groups from foundation upward, and that order is the only place the tiers exist.

---

## Proposal A: same rooms, fewer junk drawers

Keep every top-level package and the layer-first shape. Split only the overloaded directories.

```
clients/
  infra/          postgres_client.py, valkey_client.py, vault_client.py
  inference/      llm_provider.py, llm/, embeddings_provider.py, systemone_client.py
  lattice_client.py
utils/
  identity/       user_context.py, profile_validation.py
  storage/        database_session_manager.py, distributed_lock.py, userdata_manager.py,
                  userdata_migrations.py, user_credentials.py, tool_config_store.py,
                  artifact_store.py, skill_files.py, domaindoc_shares.py
  scheduling/     scheduler_service.py, scheduled_tasks.py, scheduled_task_monitor.py,
                  lt_memory_jobs.py, sidebar_jobs.py, failover_jobs.py, update_check.py,
                  user_activity.py
  lifecycle/      power_on_self_test.py, schema_migrations.py, self_restart.py,
                  release_identity.py, env_reconcile.py
  outbound/       url_safety.py, http_client.py, playwright_service.py, untrusted_content.py
  observability/  perf.py, logging_config.py, llm_tap.py, thread_monitor.py, cost_accumulator.py
  text/           tag_parser.py, text_sanitizer.py, document_processing.py,
                  image_compression.py, timezone_utils.py
cns/services/
  turn/           orchestrator.py, tool_loop.py, subcortical.py, memory_relevance_service.py,
                  follow_up_service.py, tool_call_summary_service.py
  segments/       segment_collapse_handler.py, segment_timeout_service.py, segment_helpers.py,
                  summary_generator.py, live_context_compaction_service.py,
                  manifest_query_service.py, pollers/
  reflection/     assessment_extractor.py, user_model_synthesizer.py, lora_service.py,
                  portrait_service.py, system_prompt_parser.py, persona_service.py,
                  peanutgallery_service.py, peanutgallery_model.py
  background_job_notice.py, domaindoc_summary_service.py
cns/api/actions/  one module per domain handler; actions.py keeps the dispatch table
config/prompts/   subfolders (same as Proposal B below)
```

`device_binding.py` moves next to `heartbeat_trigger.py`. `tools/`, `working_memory/`, `agents/` and `lt_memory/` are unchanged.

**What A fixes:** the largest Python directory drops from 39 files to 15.

**What A does not fix:** feature scatter stays at 58, because A sorts the drawers without moving any feature together. It is the right choice if the only complaint is "utils is a mess". It does not answer "where is the reminder feature?"

---

## Proposal B: engine and capabilities (my recommendation)

The server becomes one `mira/` package. Inside it, the engine is organized by concern, and each user-facing capability is one folder holding its tool, trinket, HTTP handler and services. Every model-facing text file stays in one protected `config/` tree.

```
mira/
  server/                     the process: boot, wiring, jobs, self-test, upgrade
    main.py                   ← main.py
    composition.py            ← cns/integration/factory.py
    jobs.py                   ← utils/scheduled_tasks.py (the registration half)
    self_test.py              ← utils/power_on_self_test.py
    health_api.py             ← cns/api/health.py
    upgrade/                  schema_steps.py ← utils/schema_migrations.py, update_check.py,
                              env_reconcile.py, api.py ← cns/api/update.py
    cli/                      ← scripts/ (migrate, export/import bundle, post_server_post)

  config/                     settings, and every word the model is told
    config.py, config_manager.py, announcement.py, announcement.sample.json
    tool_registry.py          ← tools/registry.py
    user_tool_config.py       ← utils/tool_config_store.py
    system_prompt.txt
    prompts/
      loader.py
      conversation/           segment_summary_*, synthesis_summary_*, live_context_compaction_*,
                              follow_up_system, tool_call_summary_*, behavioral_primer,
                              thinking_block_instructions
      memory/                 memory_extraction_*, entity_merge_*, pending_memory_entities_*,
                              subcortical_*
      reflection/             assessment_extraction_*, user_model_*, lora_refinement_system,
                              portrait_*, persona_*, peanutgallery_*, repulsion_rewriter_*
      capabilities/           domaindoc_summary_*, background_job_notice_system
      agents/                 unchanged
      boundary/               injection_screen/*, untrusted_content_directive

  infra/                      infrastructure that knows nothing about conversations
    context.py                ← utils/user_context.py
    clock.py                  ← utils/timezone_utils.py
    paths.py                  new: the one anchor for the app root and data/
    vault.py                  ← clients/vault_client.py
    restart.py                ← utils/self_restart.py
    release.py                ← utils/release_identity.py
    postgres/                 client.py ← clients/postgres_client.py,
                              sessions.py ← utils/database_session_manager.py
    valkey/                   client.py ← clients/valkey_client.py, lock.py ← utils/distributed_lock.py
    userdata/                 store.py ← userdata_manager.py, migrations.py, credentials.py
    scheduling/               scheduler.py, monitor.py, activity_days.py (gets the use-day gate)
    observability/            logs.py ← logging_config.py, perf.py, threads.py ← thread_monitor.py
    media/                    documents.py, images.py, artifacts.py

  events/                     bus.py ← cns/integration/event_bus.py, catalog.py ← cns/core/events.py

  inference/                  every call to a model
    embeddings.py             ← clients/embeddings_provider.py
    systemone.py              ← clients/systemone_client.py
    llm/                      provider.py ← clients/llm_provider.py, lifecycle.py, types.py,
                              events.py, artifacts.py, capabilities.py, thinking.py,
                              tool_messages.py, cost.py ← utils/cost_accumulator.py,
                              tap.py ← utils/llm_tap.py
      routing/                resolver.py, diverter.py, probe.py,
                              failover_job.py ← utils/failover_jobs.py
      dialects/               registry.py ← dialect_registry.py, base.py, openai_chat_base.py,
                              anthropic.py, openai.py, groq.py, openrouter.py

  boundary/                   where outside text and outbound requests come in
    untrusted.py, url_safety.py, http.py ← http_client.py, browser.py ← playwright_service.py

  conversation/               the continuum, from stored rows to a finished turn
    tags.py                   ← utils/tag_parser.py
    model/                    continuum.py, message.py, state.py, formatter.py
    store/                    repository.py, unit_of_work.py ← continuum_pool.py, cache.py,
                              cache_loader.py ← cns/core/segment_cache_loader.py
    segments/                 helpers.py, timeout.py, collapse.py, summaries.py, compaction.py,
                              manifest.py, manifest_trinket.py, poller.py,
                              search_tool.py ← continuum_tool.py, api.py (continuum actions)
    turn/                     orchestrator.py, tool_loop.py, follow_up.py, tool_call_summaries.py
    prompt/                   working_memory.py ← working_memory/core.py, composer.py, types.py,
                              trinket_base.py, time_trinket.py, HOW_TO_BUILD_A_TRINKET.md

  memory/                     lt_memory/, plus everything outside it that only memory uses
    store.py ← db_access.py, models.py, factory.py, vectors.py ← vector_ops.py,
    scoring_formula.sql, tool.py ← memory_tool.py, api.py, jobs.py ← utils/lt_memory_jobs.py
    retrieval/                subcortical.py, relevance.py ← memory_relevance_service.py,
                              proactive.py, hybrid_search.py, hub_discovery.py, linking.py,
                              trinket.py ← proactive_memory_trinket.py
    extraction/               orchestrator.py, strategy.py, engine.py, parser.py ← memory_processor.py
    curation/                 curator_agent.py, floor_trigger.py, entity_merge.py,
                              consolidation.py ← consolidation_handler.py

  reflection/                 what MIRA works out about the user and itself, after the fact
    sections.py               ← cns/services/system_prompt_parser.py
    user_model/               assessments.py, synthesizer.py, refinement.py ← lora_service.py,
                              portrait.py, signals.py ← feedback_repository.py,
                              tracker.py ← feedback_tracker.py, seed.py ← auth/seed_lora.py,
                              trinket.py ← lora_trinket.py, api.py (lora, feedback, portrait)
    persona/                  service.py, repository.py, trinket.py, api.py
    observer/                 service.py, model.py, trinket.py   ← peanutgallery_*

  tools/                      the tool framework; no concrete tools
    repository.py ← repo.py, catalog.py (new), invokeother_tool.py, HOW_TO_BUILD_A_TOOL.md

  agents/                     sidebar agents: runtime, triggers, and what the conversation sees
    base.py, dispatcher.py ← sidebar.py, spawn.py, specs.py, jobs.py ← utils/sidebar_jobs.py,
    HOW_TO_BUILD_AN_AGENT.md
    implementations/          forage_agent.py, phoneafriend_agent.py, whilethecatsaway_agent.py
    triggers/                 registry.py, rule_filter.py, rules_api.py ← cns/api/trigger_rules.py
    surface/                  subagent_tool.py, sidebar_tool.py, results_trinket.py,
                              activity_trinket.py

  capabilities/               one folder per thing MIRA does for the user; a flat file if it is one file
    contacts/                 tool.py, api.py
    domaindocs/               tool.py, trinket.py, api.py, shares.py, summaries.py
    email/                    tool.py, trinket.py, inbox_poller.py
    heartbeat/                tool.py, agent.py, trigger.py, device.py, api.py
    location/                 api.py ← cns/api/location.py, trinket.py
    pager/                    tool.py, lattice.py, federation_api.py
    reminders/                tool.py, trinket.py, api.py
    shell/                    tool.py ← bash_tool.py, job_notice.py ← background_job_notice.py
    skills/                   files.py, tool.py, catalog_trinket.py, active_trinket.py, api.py,
                              builtin/<name>/SKILL.md ← working_memory/skills/
    imagegen_tool.py
    web_tool.py

  auth/                       who a request is
    api.py, service.py, session.py, passkeys.py ← webauthn_service.py,
    magic_link_mail.py ← email_service.py, rate_limiter.py, repository.py ← database.py,
    security_logger.py, types.py, exceptions.py, config.py, mode.py
    accounts/                 provisioning.py, account_gc.py, profile_validation.py,
                              settings_api.py (the user-profile/credential actions)
    perimeter/                remote_gate.py, security_middleware.py

  api/                        the HTTP kit, and the endpoints no single feature owns
    base.py, chat.py, websocket_chat.py, mcp.py, files.py, tool_config.py, text_sanitizer.py
    actions.py, data.py       dispatch tables only; each domain's handler lives with its feature

ui/
  browser/                    unchanged
  tui/                        chat client; maintenance/ takes update.py and migrate.py
  pi/                         ← mcp/talkto_mira.ts
database/                     ← deploy/*.sql and deploy/migrations/
  schema.sql, bootstrap_adopt.sql, migrations/, seeds/prepopulate_new_user.sql,
  provision_by_hand.sh ← deploy/deploy_database.sh
deploy/
  install/                    deploy.sh, preflight.sh, config.sh, dependencies.sh, python.sh,
                              vault.sh, postgresql.sh, finalize.sh, _mira_log_levels.py
  update.sh, GITHUB_REPO
  templates/                  .env.example, deploy-config.example.yml
  lib/, docker/, vm/          unchanged
docs/
  operators/                  MANUAL_INSTALL, OFFLINE_MODELS, REMOTE_GATE, SEGMENT_SYSTEM
  maintainers/                MAINTAINER_UPGRADE_GUIDE, RELEASE ← deploy/, HOW_TO_MIGRATE_OLD_INSTALLS ← deploy/
  writing/                    REGISTER, GLOSSARY, AGENTS_MAP_RESEARCH
tests/                        unchanged
notes/                        also takes ui/tui/BUILD_PLAN.md and FRONTEND_PLAN.md
```

The root shrinks to `mira/ ui/ database/ deploy/ docs/ tests/ notes/` plus the root files. Today you cannot tell server code from tooling at a glance; under B you can.

**Why `infra/` and not `platform/`:** a top-level `platform` package shadows the standard library's `platform` module. For the same reason the modules are named `clock.py` and `logs.py`, not `time.py` and `logging.py`.

### Scores

| | Today | A | B |
|---|---|---|---|
| Directories the 17 traced features span, in total | 58 | 58 | 27 |
| Largest Python directory | 39 (`utils`) | 15 | 12 (`auth`) |
| Median Python files per directory | 6 | 5 | 4 |

Per feature under B: heartbeat 5 → 1, domaindocs 4 → 1, email 3 → 1, pager 3 → 1, segments 4 → 1, user model 4 → 2, memory 8 → 4 (its own subfolders), subagents 6 → 3 (its own subfolders).

### Contracts that become one directory's business

Each of these is a Wiring edge stated across two or more maps today. Under B the two sides share a directory, and its map states the contract once:

- reminder projection (tool ↔ trinket ↔ actions handler) → `capabilities/reminders/`
- domaindoc section model (tool ↔ trinket ↔ handler), section summaries, share visibility → `capabilities/domaindocs/`
- location cache keys (route ↔ trinket) → `capabilities/location/`
- email credential hydration and the poller-to-trinket publish → `capabilities/email/`
- brief presence, brief failure accounting, device wake, and the direct `HeartbeatTool()` construction in the route → `capabilities/heartbeat/`
- the federation write seam and the Lattice client → `capabilities/pager/`
- the background-job notice reading `bash_tool`'s rows → `capabilities/shell/`
- skill activation and `ActiveSkillsTrinket` → `capabilities/skills/`
- memory surfacing (subcortical → relevance → proactive → trinket) → `memory/retrieval/`
- the memory queue, the search arm, and consolidation as reached from `memory_tool` → `memory/`
- the curator, its floor trigger and its candidate discovery → `memory/curation/`
- `AssessmentSignal`, the lora read source, and the anchor vocabulary → `reflection/user_model/` and `reflection/`
- the Persona read source and its cache field → `reflection/persona/`
- the shared sidebar tables, subagent dispatch, and the results trinket handle → `agents/`
- turn cost recording, the LLM tap, and the failover probe → `inference/llm/`
- the segment sentinel vocabulary's writers and its readers in `continuum_tool` and the manifest trinket → `conversation/segments/`; the remaining readers in `model/` and `store/` sit under `conversation/`, so a Rule in `conversation/AGENTS.md` is loaded for every one of them
- lock release and renew against the Valkey EVAL primitives → `infra/valkey/`; `_parse_database_url` and the two pool families → `infra/postgres/`
- tool secret fields between the registry and the per-user tool config → `config/`

### Couplings that B exposes

I mapped every import in the tree onto B and looked for imports that point the wrong way (a lower group importing a higher one), not counting route files, which import `api/` and `auth/` by design. Five are left. Each one is a misplaced piece in today's code, not a flaw in the layout:

1. **The per-user turn lock and the proactive push live in the transport.** `follow_up_service`, `background_job_notice`, `ContinuumDomainHandler` and `mcp.py` reach into `cns/api/chat.py` for the private `_user_request_lock`, and into `websocket_chat.py` for `push_proactive_message_sync`. "One turn per user" is a conversation invariant, so the lock and the push belong in `conversation/turn/`, with the WebSocket registering as the push sink.
2. **`utils/scheduled_tasks.py` mixes two things.** It holds job registration (composition) and the use-day gate `get_users_due_for_job`, which `lt_memory_jobs` imports. The gate belongs in `infra/scheduling/activity_days.py`.
3. **`utils/perf.py` contains a route.** That route imports `auth`. Instrumentation stays in `infra/observability/`; the route moves to `server/`.
4. **`userdata_manager` subscribes to `SegmentCollapsedEvent`.** That ties per-user storage to a domain event. The cleanup handler belongs in `server/composition.py` or `conversation/segments/`.
5. **The trigger registry imports concrete triggers.** `agents/triggers/registry.py` and `sidebar_jobs` import `heartbeat_trigger` by name. A registry must list its members, so either accept this or move the list into `server/composition.py`, the way trinket construction already works.

### Mechanisms the layout needs

These are design changes, not reference updates:

- **Tool discovery becomes an explicit list.** `ToolRepository.discover_tools` scans the `tools.implementations` package with `pkgutil`, and `cns/api/tool_config.py` assumes the module filename equals the tool name. Once tools live with their features, `tools/catalog.py` names each tool module. That is the same pattern `agents/specs.py` uses for agents and `composition.py` uses for trinkets, and it removes the silent failure where a misplaced file is simply never registered.
- **The shell guardrail names what it protects.** `_load_guardrail_paths` protects "this file, its directory, its parent, and the `config/` next to the parent", all derived from where `bash_tool.py` sits. At `capabilities/shell/tool.py` that would protect all of `capabilities/` from self-edit. The protected set should be named outright (the guardrail module, `tools/`, `config/`). Splitting the guardrail half of `bash_tool.py` (roughly lines 840–2270) into `capabilities/shell/guardrail.py` makes that set small and obvious.
- **One anchor for `data/`.** The per-user data directory is found two ways today: relative to the file (`parent.parent` in `userdata_manager`, `provisioning`, `update.py`, `llm_tap`) and relative to the process's working directory (six sites, including `files.py`, `artifact_store`, `imagegen_tool`). Any move that changes depth breaks the first kind. `infra/paths.py` becomes the one place both kinds ask. The same applies to `skill_files` finding the global skills directory, and to `schema_migrations` finding `deploy/migrations/`.
- **Prompt names gain a subfolder.** For example `"memory/entity_merge_system.txt"`. `load_prompt` already accepts subdirectories, so this is a rename at each call site.

### Where I am least sure

- **`reflection/` as a name, and whether the observer belongs in it.** The grouping is right, since the user model, the portrait and Persona all run after a segment collapses and reason about it. The word is mine. The peanut-gallery observer runs during turns rather than after them; I put it there because it also reasons about the conversation rather than taking part in it.
- **Pulling the heartbeat agent and the memory curator out of `agents/implementations/`.** Their features gain locality. The cost is that the lazy-import and `sanitize_untrusted_input` rules in `agents/implementations/AGENTS.md` must then be cited by two more maps. I chose feature locality, because every agent inherits `agents/base.py` wherever it sits.
- **Handlers leaving `api/`.** When an agent edits `capabilities/reminders/api.py`, `api/AGENTS.md` is not in its ancestor chain. The envelope and error rules have to reach it through `api/base.py`'s docstring and a one-line citation in each feature map. That is the price of finding "how the browser edits a reminder" in the reminders folder.

---

## Proposal C: everything is a feature

This takes B's capability folders all the way. The engine's own parts become features too, and every feature carries its own prompts and its own slice of the schema.

```
mira/
  server/
  kernel/
    infra/, events/, inference/, boundary/
    frameworks/        tool base + catalog, trinket base + composer, agent base + dispatcher,
                       the HTTP kit
  features/
    conversation/  segments/  memory/  user_model/  persona/  observer/  subagents/  accounts/
    contacts/  domaindocs/  email/  heartbeat/  imagegen/  location/  pager/  reminders/
    shell/  skills/  web/
      each one: AGENTS.md, tool.py, trinket.py, api.py, services, prompts/*.txt, schema.sql
database/                     schema.sql generated from features/*/schema.sql
```

**What C gains over B:** every model-facing template sits beside the parser that reads its output. The prompts map already says "a template's output shape and its parser are one contract", and C puts them in the same folder. Each feature's tables also sit beside its code, and the RLS canary list in `postgres_client.py` could be generated from the fragments instead of being kept in step by hand.

**What C costs:**

- The self-edit guard and `load_prompt`'s containment check both rely on prompts living under one root. Under C, both must work by pattern across `features/*/prompts/`.
- "Every prompt", "every tool" and "every table" become a glob or a generated index instead of one directory listing.
- `kernel/` is where everything that belongs to no feature lands. It is the likeliest place for the next `utils/` to grow.

**Scores:** C measures 21 against B's 27. Most of that gap is an artifact of how I scored C: I flattened `memory/` and `subagents/` to one folder each. Given the same subfolders as B, C scores about the same. The real difference between B and C is where prompts, schema and engine features live, not how well features cluster.

---

## Side by side

| | A: fewer junk drawers | B: engine and capabilities | C: everything is a feature |
|---|---|---|---|
| Fixes the drawers | yes | yes | yes |
| Puts a feature in one place | no | yes, for capabilities; the engine stays by concern | yes, for everything |
| One listing of every tool / prompt / table | yes / yes / yes | no / yes / yes | no / no / no |
| Root holds only the server package and tooling | no | yes | yes |
| New mechanisms needed | none | tool catalog, named guardrail set, path anchor | B's three, plus pattern-based prompt loading and guarding, plus schema assembly |
| Wiring edges removed from today's maps | few | the list above | the list above, plus template ↔ parser |

## Moves every proposal shares

These delete things that nothing uses:

- `clients/sqlite_client.py`: dead per its own map; only the package `__init__` imports it.
- `cns/services/background_digest.py`: nothing imports it.
- `utils/nominatim_client.py` and `utils/mcp_client.py`: no in-tree consumer.
- `tools/implementations/secondarytools_notincontextrn.zip`.
- `config/vault.hcl`: nothing invokes it.
- `deploy/mira_blog_schema.sql`: no MIRA code reads it.
- `config/prompts/memory_extraction_system_qwen_experimental.txt` and `memory_extraction_system_qwen_v2.txt`: no `load_prompt` call names either.
- The `pytest` pins in `requirements.txt`.

Two things turned up along the way. `tools/implementations/AGENTS.md` describes a `pi_tool.py` that is not in the tree, which is a map defect. And `cns/api/actions.py:MemoryDomainHandler` builds its own `LTMemoryDB` write path in parallel with `memory_tool`'s instead of sharing one; that divergence is worth a look once both sit in `memory/`.

`actions.py` splits along its 11 domain handlers in every proposal. Only where the handlers land differs. One cleanup is not a move at all: `DomainKnowledgeDomainHandler` duplicates `domaindoc_tool`'s section helpers by name (`_resolve_section_by_header`, `_section_depth`, `_record_version` and others). Under B or C the two copies sit in the same folder, which makes merging them the obvious next step.

## The lookup test

Can you find the kind of stone you are looking for? Under B:

| Looking for | Today | B |
|---|---|---|
| how a reminder reaches the prompt | `tools/implementations/`, `working_memory/trinkets/`, `cns/api/actions.py` | `capabilities/reminders/` |
| what happens when a segment goes quiet | 6 of 22 files in `cns/services/` | `conversation/segments/` |
| how a model is called, retried, failed over, costed | `clients/llm_provider.py`, `clients/llm/`, 3 files in `utils/` | `inference/llm/` |
| what an outside web page passes through | 4 of 39 files in `utils/` | `boundary/` |
| which memories a turn surfaces | `cns/services/` ×2, `lt_memory/`, `working_memory/trinkets/` | `memory/retrieval/` |
| how the user model is built | `cns/services/` ×5, `cns/infrastructure/` ×2, a trinket, `auth/seed_lora.py` | `reflection/user_model/` |
| why a heartbeat brief woke late | 5 directories | `capabilities/heartbeat/` |
| everything boot does, in order | `main.py`, `cns/integration/`, `utils/` ×2 | `server/` |
| every prompt template | 49 files flat in `config/prompts/` | `config/prompts/<group>/` |
| the database schema and its migrations | `deploy/` mixed in with installer phases | `database/` |

## Recommendation

**I recommend B.** A sorts the drawers but leaves every feature where it is, so the twin contracts keep living in two maps. C buys the template-beside-parser locality, but it pays with the protected prompt root, with the single-listing views, and with a `kernel/` that would become the next `utils/`.

B keeps the three things that are better centralized: the prompts under one protected root, the schema in one file, and the engine's concerns in their own named groups. Everything a single feature owns goes into one folder. If C's prompt locality turns out to matter in practice, B can grow into C one feature at a time.

If you go with B, the order that keeps each step small and working:

1. Introduce `infra/paths.py`.
2. Introduce the tool catalog.
3. Name the guardrail's protected set.
4. Then move files, one group per commit.
