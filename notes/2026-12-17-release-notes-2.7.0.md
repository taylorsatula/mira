# MIRA v2026.12.17-2.7.0

A feature release: the Persona pipeline is reframed as `<mira_working_style>`,
the fixed 20-day portrait dump is replaced by an agentic 30-use-day `<user>`
bio, and the redundant user-model feedback loop is gone. Ships one database
step (V0005). No breaking changes.

## Working-style persona (changed)

Persona is reframed as `<mira_working_style>`: cold-open conversational-craft
prompts, a six-outcome vocabulary
(`resonated|helped|opportunity|friction|directive_drag|neutral`), the
`<standing_instructions>` block passed to the refiner and critic,
segment-grouped recurrence, and empty guidelines allowed to pass validation.

## User bio agent (new)

The fixed 20-day summary portrait dump is replaced by `UserBioAgent`: a cold
30-use-day (plus 5-day bootstrap) read-only sweep using `continuum_tool` and
`memory_tool`, persisting atomically to `<user_bio>` on clean completion.

## User-model feedback loop (removed)

The redundant user-model feedback loop is gone: `LoraTrinket` is no longer
registered and `_process_feedback_loop` no longer runs on segment collapse.

## Database

One new step, `V0005__reframe_working_style_signals.sql`: updates the
`persona_signals` outcome CHECK constraint, clears legacy signals, and resets
polluted automatic directives. `BASELINE` and `HEAD_FINGERPRINT.json` were
regenerated with it.

## Verification

- Gate rows a–b verified at build time against the tagged asset:
  `build_release_artifact v2026.12.17-2.7.0` passed `scripts.migrate lint`
  (5 versioned and 1 repeatable steps follow the rules), and
  `verify_release_identity` confirmed tag = v + `VERSION`, the asset's
  `VERSION` matches the repo, and the asset's `RELEASE_COMMIT` equals the
  tagged commit `b3eb082`.
- Row c (convergence) re-ran clean against the local PostgreSQL 17 server:
  `scripts.migrate generate --superuser taylut` printed every origin and
  revision fingerprint and rewrote `BASELINE` and `HEAD_FINGERPRINT.json`
  byte-identically (no diff).
- Gate rows d (skip-chain) and e (restore round trip): **not run** — no VM
  substrate on this build host. This release ships V0005, so unlike
  v2026.12.15-2.6.0 the rows are not carried by a prior result; they remain
  open until exercised on a VM.

## Upgrade note

V0005 clears legacy `persona_signals` rows and resets automatic directives.
Persona history accumulated before this release does not carry forward.
