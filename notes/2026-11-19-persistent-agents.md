# Persistent agents — as built (2026-11-19)

Rewritten 2026-11-19 to describe the feature as it exists, superseding the
original plan text, which was untracked and existed only in this file and the
session transcript. What it describes is branch
`agents/persistent-agents` in the `/tmp/mira-fresh` clone, base `531d73e`,
open as **PR #76** against `main` (three commits: `74bca02` the heartbeat
fixed-cadence fix, `824d794` the feature, `31b992e` the `general` template
and the `dispatching-agents` skill). Nothing is merged, nothing is deployed;
the live install at `/opt/mira/app` is untouched. This file is not committed.

Taylor's verbatim rulings are kept in Part 2 — they govern wherever this
document and the original plan disagreed.

## What it is

Agents are rows in a per-user registry, spawned through the existing spawn
seam, executed by one templated runtime, woken by the existing heartbeat
scheduler, reporting into a durable results ledger. Built-in one-shot agents
and user-authored persistent agents are the same mechanism with different
specs. Nothing was ripped out.

## How it works (as built)

### Data model (per-user SQLite, beside `briefs` / `sidebar_activity`)

**`agent_definitions`** — one row per user-authored agent:
`agent_id` (`agt_` + 16 hex, PK), `name` (unique per user), `template`
(`investigator | implementer | watcher | general`), `display_name`,
`prompt_tophat` (≤ 8000 chars), `tools_json` (allowlist, validated at
create/update against the live registry), `model_route` (NULL = template
default), `max_iterations` (NULL = 12, cap 50), `workdir` (advisory only,
never enforced), `min_interval_sec` (default 3600, range 60–604800),
`state` (`active | paused | retired`), `run_count`, `consecutive_failures`,
`last_run_at`, `created_at`, `updated_at`.

**`agent_results`** — the durable ledger:
`run_id` PK, `agent` (`agent:<name>` for persistent agents, the built-in
type for one-shot agents), `status`, `subject`, `task_id` (plaintext, for
dismiss-by-task), `encrypted__summary`, `encrypted__payload`, `created_at`,
`seen_at`, `archived_at`.

**`briefs`** gains `agent_id` (nullable; the dispatch target) and
`last_outcome` (`fired | false | bailed`, written by `report`, read by
`on_completion`). Migration step 6 creates the two tables and adds the
briefs columns; additive and idempotent. Fresh files get fresh DDL.

### Runtime

`agents/implementations/templated_agent.py` — one class, `TemplatedAgent`.
Per spawn, a factory-built `SubagentSpec` constructs it bound to the row.
Prompt assembly: `base_system.txt` (inherited, `inherit_base_prompt=True`)
+ the template contract (`config/prompts/agents/template_<name>.txt`) +
the tophat under a `# Standing brief` header. Route resolves from the row
or the template default (investigator=batch, implementer=primary,
watcher=fast, general=primary) via an instance attribute — no base-class
hook was needed. Memory namespace is `agent:<name>`; `agent_memory` rows
accumulate across runs and the existing tooling works unchanged.

### Templates (four)

- **investigator** — read-only research; sources cited, verified vs
  inferred separated, verdict or inconclusive.
- **implementer** — smallest change that satisfies the brief; verify
  before claiming done; no push/deploy/external side effects without
  explicit tophat authorization; full tool access is grantable (Taylor's
  ruling: `bash_tool` included).
- **watcher** — recurring check; compares against its own memory, reports
  deltas only; one-line "unchanged" otherwise.
- **general** — the catch-all for work that fits none of the above.
  Minimal contract (do the work, verify, report plainly, `complete_task`);
  full tool access by default — omit `tools` at create and the agent is
  granted every grantable tool (registry minus `NEVER_GRANTABLE_TOOLS`).
  Explicit lists honored exactly as given. Route default primary.

Tools are never hardcoded per template; the allowlist is whatever the user
grants (validated). Template contracts are prose, not enforcement — an
investigator granted `bash_tool` will have it.

### Dispatch (deterministic, never model-chosen)

```
heartbeat poll → brief due → fast-route gate (LLM)
  bail_if met     → report bailed, stop
  condition false → report false (+decay/backoff), stop
  condition true  → report fired
      on_completion (code, not model):
        for each carried brief with last_outcome == 'fired'
        and last_wake_at != dispatch_stamp:
          load agent_definitions row
          skip if missing / state != 'active'   → note on the brief
          skip if now - last_run_at < min_interval_sec → note
          skip if in-flight (spawn registry, key agent:<agent_id>) → note
          else spawn_subagent(factory spec, WorkItem(item_id = agent_id,
                              interface_name = "agent",
                              context = {subject: mission, detail:
                              condition_check, last_result}))
```

Lives in `agents/dispatch.py` (`dispatch_fired_briefs`, called from
`HeartbeatAgent.on_completion` after the failure accounting). Skip reasons
are appended to the brief's `last_result`. `is_in_flight("agent",
agent_id)` is the serialization guard; `item_id = agent_id` gives free
dedup through the existing registry. `agent_tool run_now` uses the same
path with `bypass_min_interval=True` and `trigger="manual"` — it never
bypasses the in-flight or state guards.

### Results ledger + trinket

Every background run (one-shot and persistent) writes one `agent_results`
row in `on_completion`, before the trinket publish. The heartbeat gate is
exempt (its product is a dispatch decision); blocking runs are exempt.
`SubagentResultsTrinket` renders from the ledger: the five newest
unarchived results per agent, then a `<more agent="…" hidden="N"
archived="M">` line. In-flight pending/in-progress entries are the only
in-memory state. `dismiss` archives the ledger row by `task_id`. Session
start needs no special hydration — every render reads the ledger.

Retention (Taylor's rule): rows archive after 14 days (`created_at` clock,
seen or unseen); **nothing is ever deleted**. `agent_tool recall`
unarchives a row by `run_id`, or lists an agent's archived rows.

### Tool surface — `agent_tool` (new, essential)

`create`, `list`, `inspect` (definition + recent results, or one result by
`run_id`), `pause`, `resume`, `retire` (soft delete), `recall` (unarchive
by `run_id`, or list archived for an agent), `run_now`. `subagent_tool`
is unchanged. `agent_tool` is in `ESSENTIAL_TOOLS` (every user gets it at
boot) and in `NEVER_GRANTABLE_TOOLS` — no agent may be granted it, nor
`heartbeat_tool`.

There is **no `update` operation** — tophat, tools, route, and limits
cannot be edited after create; retire and re-create instead. (Gap vs the
original plan; see Deviations.)

### Failure handling

A run that fails/times out/hits the cap writes a failed ledger row and
counts toward auto-pause: `record_run_outcome` increments
`consecutive_failures` and auto-pauses at 3. The heartbeat gate's own
failure accounting (`apply_run_failure`, fixed-cadence bug fixed in
`74bca02`) is unchanged. A brief whose gate never reports stays armed
with a failure count and never dispatches. A fired brief whose agent is
paused/missing/in-flight records the skip reason on the brief.

## Deviations from the original plan (Part 1)

- **Tool surface**: `subagent_tool` was *not* extended; a separate
  `agent_tool` was built (Taylor's ruling). `subagent_tool` is unchanged.
- **No `update` op**: the plan's `update` (edit tophat/tools/route/
  min_interval/workdir) was not implemented.
- **Template tool sets not hardcoded**: the plan specified per-template
  tool lists (investigator: web/memory/continuum, etc.); as-built, tools
  are whatever the user grants, except `general` defaults to all
  grantable tools when omitted.
- **Blacklist enforcement**: validation at create/update only — not also
  at template resolution and inside `on_completion` as the plan claimed.
  `agent_tool` was added to the blacklist (beyond the heartbeat-only
  ruling) — judgment call, veto if wrong.
- **`model_route`**: no base-class `get_model_config()` hook; the
  templated agent sets the instance attribute.
- **Ledger schema**: `agent` column (not `agent_id`); added `subject` and
  `task_id`; summary/payload encrypted.
- **Trinket hydration**: reads all unarchived rows on every render (not
  "session start, unseen rows only"); `seen_at` set on render,
  informational only; archive clock is `created_at` for seen and unseen.
- **Dispatch module**: `agents/dispatch.py` is its own module; the gate's
  LLM prompt was rewritten to match reality (the gate never dispatches;
  the system does, after reports are in).
- **Heartbeat encryption boundary fixed** (not in the plan at all):
  briefs were unreadable end-to-end — writes encrypted, reads raw, and
  `_report`/`apply_run_failure` wrote plaintext into
  `encrypted__last_result`. Reads now decrypt (legacy plaintext
  tolerated), writes encrypt. Without this fix the gate saw ciphertext.
- **`_ensure_briefs_columns`** crashed on every fresh briefs table
  (`row[1]` on dict rows); fixed to `row["name"]`.
- **Archive sweep** compared ISO-with-T against SQLite `datetime('now')`;
  cutoff now computed in Python in the same format.
- **Skill**: the Part 2 ruling ("create the `dispatching_subagents` skill
  before any dispatch tooling relying on it") was initially missed — the
  delegation skill carried a section instead. Fixed in `31b992e`:
  `working_memory/skills/dispatching-agents/SKILL.md` now exists; the
  delegation skill keeps a summary and points at it.
- **`dispatching-agents` naming**: repo convention is hyphenated skill
  dirs; the ruling's underscore spelling was not used.

## Verification status

Scratch SQLite databases only — never the live userdata:

- Migration on a simulated pre-migration file (user_version 5→6,
  pre-existing briefs row intact) and on fresh files; `ensure_briefs_table`
  idempotent.
- Ledger round-trip (encrypt → read → archive sweep → recall); trinket
  render with the 5-per-agent cap, expander counts, dismiss-archives.
- Dispatch decisions: dispatch on first fire; `min_interval` suppression;
  paused and missing-definition refusal; in-flight suppression via a real
  spawned thread; unreported briefs never dispatch.
- Full path trigger → gate report → `on_completion` → spawn, with the
  spawn seam stubbed (no LLM in the loop).
- `general` template: full grant (13 tools, blacklist respected), explicit
  subset honored, route default primary, prompt assembly.
- `import main` clean; boot gate `_check_tools` passes with `agent_tool`
  essential; `py_compile` clean.

Not run: a live LLM turn of a templated agent; the gate's actual
fired/false judgment against a real model; anything against the live
install. The spawn path is exercised up to the thread boundary only.

## Open items

- `update` op for definitions (tophat/tools/route/min_interval/workdir).
- Whether `agent_tool` staying in `ESSENTIAL_TOOLS` and in
  `NEVER_GRANTABLE_TOOLS` stands (both judgment calls).
- `seen_at` semantics are informational only; unseen-vs-seen does not
  change the archive clock.
- Renaming an agent orphans its `agent:<name>` memory namespace and
  ledger grouping (`agent_id` agt_… is stable).
- Taylor's implementer-agent idea (Part 2, Q5) — pending his brief.
- P7: PR #76 is open; merge and release notes are Taylor's call.

---

# Part 2 — Taylor's rulings (verbatim, 2026-11-19 00:04–00:12)

> "No, agents shouldn't have a tool that can change heartbeats. Blacklist it."
> "Don't drop after 14 days. After 14 days age them out to replace where they can be checked after the fact. Also, this is a good time to mention that the sub result trinket should only display up to five results from each agent at any given time. Any more than that and they should be and elipsis that can be expanded."
> "Make it a PR"
> "Don't start just yet."

Answers to the five questions:

1. "Conversational"
2. "Yes, three failures and autopause with a loud alert in the trinket"
3. "That is correct. Archive shape confirmed." (keeps the never-delete / recall-forever reading)
4. "One PR. Do not open it immediately. I want to do some code review before shipping it out."
5. "I have an idea for an agent. Once the feature is implemented I'll tell you more. It'll be an implementer agent."

Other rulings given in the same window (governing over the original plan):

- Workdir enforcement: "I do not want a hard prefix check. I want an optional (but reccomended in the dispatching_subagents skillfile) workdir restriction." — no code-level workdir check; the recommendation lives in the skillfile.
- Scheduled watchdog creation is gated on the skillfile existing first — create the `dispatching_subagents` skill before any dispatch tooling relying on it. (Done in `31b992e` as `dispatching-agents`.)
- One-off agents stay supported alongside long-lived ones.
- Arbitrary tool allowlists are explicitly allowed for custom agents ("they should allow arbitrary tool allowlists").
- `apply_run_failure`: "apply_run_failure was fixed earlier in this session. You just missed it in your glaceback. All good." (The fix existed uncommitted in the live tree; it was ported to the clone branch as its own commit, `74bca02`.)
- Naming: the user-facing surface is `agent_tool`, not extended `subagent_tool`.
- Implementer gets full `bash_tool` access.
- Watcher results always land in the trinket (no pager/reminder escalation).

---

# Part 3 — State of play (updated 2026-11-19, ~02:40)

- Branch `agents/persistent-agents` in `/tmp/mira-fresh`, base `531d73e`.
- Commits: `74bca02` (heartbeat fixed-cadence fix), `824d794` (persistent
  agents, P1–P6), `31b992e` (general template + dispatching-agents skill).
- PR #76 open against `main`; not merged; nothing deployed.
- `/opt/mira/app` unchanged except the pre-existing uncommitted 13-line
  `heartbeat_tool.py` fix (as before this session).
- `pi_tool` is not installed on this machine; it lives on the work laptop.
  Whether it exposes model selection is UNVERIFIED — do not claim it
  either way until read there.
- The `dispatching_subagents` ruling is honored as of `31b992e`.
