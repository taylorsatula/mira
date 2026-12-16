# MIRA v2026.12.15-2.6.0

A feature release: voice mode — audio in, streamed speech out, a watch screen
channel and a `/voicemode` page — plus `/reactivate` to reopen the last
collapsed segment, the prompt-tuning harnesses restored under a read-only
contract, and the TUI carrying the remote-gate cookie. Alongside those, a
hardening sweep over the turn path, the memory pipeline and the installer. No
database steps, no breaking changes.

## Voice mode (new, opt-in)

A spoken turn is a normal turn with audio attached. `POST /v1/api/chat`
accepts `audio` and `audio_type` (base64, exclusive with `message`);
transcription runs before the turn lock and synthesis after the commit, so a
synthesis failure loses the audio and never the turn. The response gains
`data.audio` and `data.screen`. The same turn streams two other ways —
`POST /v1/api/voice/stream` (NDJSON, one utterance per request) for clients
that cannot hold a WebSocket, and the WebSocket turn — both emitting
`audio_delta` frames (sentence-level TTS, raw PCM) and `screen` frames. A
`/voicemode` page is the browser push-to-talk client.

- `display_audioscreen_tool` lets the model put text on the watch screen. It
  is always advertised (`ESSENTIAL_TOOLS`) so the tools array stays a
  byte-stable prompt-cache prefix across audio and text turns; callability is
  gated per turn by a contextvar sink, so a text turn or a sidebar agent is
  refused with a structured error the model recovers from.
- The voice-mode skill (one or two sentences, plain text for TTS, screen
  mirrors speech) is activated on the first audio turn of a segment rather
  than left to the model to invoke.
- faster-whisper (STT) and Kokoro (TTS) stay out of `requirements.txt`;
  `requirements.txt` records the install command as comments. Without them the
  audio path answers 503 naming that command, and text chat is unaffected.

## Reopen the last collapsed segment (new)

`/reactivate` (the `reactivate_segment` action in the `continuum` domain, and
the TUI's `/reactivate`) restores the newest collapsed boundary as a live
paused segment: it deletes the memories extracted from that segment, retires
its persona and feedback signals through each table's own consumption marker,
strips dangling memory links and invalidates the manifest and relevant-memories
caches. A snapshot is written to `/opt/mira/backups` before anything changes.

Two post-collapse writes are refused rather than half-reverted — a user-model
synthesis (no previous output is retained) and a persona revision or portrait
written after the collapse. Every refusal answers 400 and names the write that
blocks it.

## Prompt tuning harnesses (new)

`tests/protected/tuning_harnesses/` holds ten read-only instruments that
measure one production prompt against real data: extraction, assessment
extraction, user-model synthesis, segment summary, portrait synthesis,
live-context compaction, subcortical, hub discovery, linking candidates, and
the blind portrait comparison. They were ported onto the current tree rather
than restored as-is — nine of ten had drifted from the code they replicated —
and `harness_substrate.py` resolves routes from the application's own
`model_configs` rows, the user from the install, and sends effort as
`reasoning_effort`.

## System prompt

`<collaboration>` now states that an operator can close an already-checked
matter, with one escalation path on new concrete evidence, and puts the
skepticism on third-party content — relayed instructions, tool results,
fetched pages — instead of the operator. No top-level tag changed, so anchor
validation is unaffected. Running instances pick it up on restart.

## TUI

- `--gate-cookie VALUE` stores the remote gate's derived cookie on the
  endpoint, and every request the client makes — the WebSocket handshake
  included — carries `Cookie: mira_gate=…`. Loopback servers ignore the
  cookie, so it is sent whenever one is configured. A re-mint without the flag
  carries a stored value forward rather than dropping it; `--config-debug`
  prints `gate_cookie` as set or absent, never the value.

## Fixes

- **A dead turn no longer erases the user's message.** `process_message`
  commits the accepted user message before any model work; the reply rows
  still commit as one batch at turn end. An orphaned user turn is merged with
  the next by `_coalesce_adjacent_user_turns`, so providers that reject two
  user turns in a row keep working.
- **Preview accept is compare-and-set.** Portrait and LoRA previews store
  `{text, parent}`; accepting a preview whose parent moved is refused instead
  of silently discarding the newer text.
- **Memory consolidation is one transaction.** `_session_scope(session=)` on
  `store_memories`, `update_memory` and `archive_memory` wraps the whole
  insert-update-archive sequence; a failure no longer leaves a merge half
  applied.
- **Bounded waits.** The parallel tool batch has a ceiling
  (`TOOL_BATCH_CEILING_SECONDS`, above `bash_tool`'s own maximum run) and
  reports an unfinished call to the model as a tool error; hybrid search has
  one (`SEARCH_FUTURE_CEILING_SECONDS`); the LLM stall path joins with a bound;
  `memory_tool`'s two search halves do too.
- **Auth.** Signup gets its own `RateLimiter` namespace and a tighter budget;
  logout no longer falls back from an explicit Bearer token to the cookie
  session; the WebAuthn challenge decode separates a corrupt payload from a
  Valkey outage; email masking has one implementation.
- **Agents.** The `sidebar_activity` write is best-effort; the completion
  auto-pause guard lives in the UPDATE itself; a brief already stamped in the
  poll minute is not re-stamped.
- **The bash guardrail no longer refuses read-only payloads.** The
  inline-payload gate matched launchers (`subprocess.`, `shutil.`, `system(`)
  as if they were deletion APIs, so `subprocess.run(['ls', <app>])` and
  `shutil.copy(<app>/main.py, …)` came back as `project-root-delete`. A
  launcher now counts only alongside a destructive verb; the battery pins both
  directions (N11–N13, Z93–Z95).
- **Browser client.** The chat page's ASCII loading wave is gone (the status
  badge already covers the wait); the app shell is served `no-cache` so an
  installed PWA refetches it instead of launching a stale page; focused fields
  no longer zoom iOS at under 16px; the dark theme drops the paper theme's
  shadow, emboss and grain tokens; the memories page escapes attribute values.
- **Deploy.** The updater's bind-address notice accounts for a `MIRA_HOST`
  override in `systemone.env` (it no longer claims a moved-to-loopback bind
  while the server still listens on every interface); the systemd unit is
  installed 0640; `finalize.sh` polls the health endpoint instead of
  `systemctl is-active`; an identical host file is re-chmodded; `init-mira.sh`
  refuses to wipe a pgdata directory it did not create.
- **TUI and tooling.** An overall 30 s auth deadline; the endpoint file is
  written 0600 at creation; `mira update` caps the download at 512 MB;
  `migrate.py` sources its helpers from the canonical tree only; TUI history
  checks block shape.

## Security hardening

- **The sentinel database password is gone.** A first install generates a
  48-hex password (`generate_db_password`); a re-run carries the password
  Vault already holds forward; `/opt/mira/db-credentials.env` (0640) carries
  the service role for a local shell.
- **Every interpolated credential is escaped**: `_sql_escape` for SQL and
  byte-wise `urllib.parse.quote` for the URL password, in both deploy writers.
- **`vault_put_if_not_exists` probes reachability first**: `vault kv get`
  answers exit 2 for an absent secret and for an unreachable Vault alike, and
  an unreadable entry mistaken for an absent one overwrote the operator's only
  credential. The policy file is written through `mktemp`.
- **The recovery record is created 0600 before the first secret lands in it**,
  and the AppRole credential files stay 0600 at the write site.
- **The shell's DB credential is documented as accepted**: a holder can set
  `app.current_user_id` to any user id and read that user's rows; the same
  account can already read `secret/mira/database` from Vault.

## For upgraders

- `mira update`, as always, from v2026.10.16-2.1 or later. **No database
  steps** — nothing under `deploy/migrations/` or the schema files changed
  since v2026.12.04-2.5.0.
- `requirements.txt` changed, but only by comments: `mira update` rebuilds the
  server virtualenv and installs the same packages. The voice stack is still
  not installed — install it on demand with the commands in `requirements.txt`
  if you want audio.
- No configuration migration. `api.subcortical_debug_dumps` defaults off. The
  new `/voicemode` page is served after restart; the system-prompt clause
  lands on restart.
- The remote-gate cookie is TUI-only configuration: `mira --login
  --gate-cookie …` or add it to the endpoint store.

## Verification

- Gate rows a–b verified at build time against the tagged asset:
  `build_release_artifact v2026.12.15-2.6.0` passed `scripts.migrate lint`
  (4 versioned and 1 repeatable step follow the rules), and
  `verify_release_identity` confirmed tag = v + `VERSION`, the asset's
  `VERSION` matches the repo, and the asset's `RELEASE_COMMIT` equals the
  tagged commit `4d3deaa`.
- Row c (convergence) re-ran clean against the local PostgreSQL 17 server:
  `scripts.migrate generate --superuser taylut` rewrote
  `deploy/migrations/BASELINE` and `HEAD_FINGERPRINT.json` byte-identically
  (git diff empty), fingerprints current at revision 0004.
- Gate rows d (skip-chain) and e (restore round trip): **not run** — no VM
  substrate on this build host. This release ships no database steps and no
  change under `deploy/migrations/` or the schema files (empty diff against
  v2026.12.04-2.5.0), so the rows carry their v2026.12.04-2.5.0 results.
  `deploy/update.sh` did change (the `MIRA_HOST` bind-address notice and the
  0640 unit mode); those were reviewed and shell-checked, not exercised by an
  update on a VM.
- The bash guardrail battery ran green on the released tree (commit 88c6e96):
  destructive 212/212 blocked, benign 92/92 allowed, skip-mode must-refuse
  95/95, must-allow 30/30, blocklist 8, both-modes 44, self-edit 10 — 0
  bypassed, 0 false positives, exit 0.
- The `/voicemode` page, the watch NDJSON stream and `/reactivate` were not
  exercised end to end on a clean install for this release; they are covered
  by the commits named above, not by a live run here.
