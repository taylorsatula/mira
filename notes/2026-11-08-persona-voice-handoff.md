# Persona voice — handoff 2026-11-08 evening

Operator stopped for the night. Service is shut down on purpose; do not restart it
until asked.

Read `notes/2026-11-08-persona-voice-brief.md` first, then
`notes/2026-11-08-persona-axis-inventory.md` and
`notes/2026-11-08-persona-word-matrix.md`.

## Landed on disk today (committed)

- `a41e8bb` fix(dialects) — `classify_context_overflow` reads llama-server's
  "request (N tokens) exceeds the available context size (M tokens)" and passes
  both counts through. Verified live: a real oversized POST to :3090 parsed
  through `parse_error_body` raised `ProviderContextOverflowError estimated=200052
  window=131072`. Before this it was `ProviderProtocolError`, which is the HTTP
  500 with no remediation.
- `9ed77f6` fix(deploy) — `resolve_context_window` falls through to `/props`
  `n_ctx` when the models list reports no window; `resolve_primary_route_window`
  resolves the primary route and its Vault credential through the app's clients at
  update time; `update.sh` appends the pair when absent. Verified:
  :3090 → 131072/104857, :3091 → 65536/52428, unroutable endpoint fails without
  inventing a value.

## Live host state changed outside git

`/opt/mira/systemone.env` gained `MIRA_CONTEXT_WINDOW_TOKENS=131072` and
`MIRA_COMPACTION_TRIGGER_TOKENS=104857`. Before, that install had neither key, so
it ran `ApiConfig`'s 256000/225000 defaults and compaction could not fire below a
131072 wall.

## Not done

- `update.sh`'s new phase has never run. `bash -n` passes and the resolver was
  probed live, but no `mira update` exercised the integration. This is the
  likeliest place a problem is hiding, because it runs app code under the old
  venv against the new tree.
- The classifier fix is committed but not deployed: the install still runs
  2026.10.20-2.1.1.
- `/props` covers llama-server only. Ollama and LM Studio expose the window
  differently and remain uncovered; vLLM already worked via `max_model_len`.
- No persona code written. Zero.

## Open decisions (Taylor owes these; nothing is blocked on Mira)

1. Retitle the Appetite question from "What does your Mira want?" to "What does
   your Mira go after?" Mira's read: pursuit grammar names the pursuit, want
   grammar asserts the desire, and asserting desire is the volition claim the Bom
   record makes dangerous.
2. Approval, Ascetic, Solitude, Trust — re-gloss into pursuit grammar or cut.
   Solitude is the sharp case: its natural rendering, "you want to be left
   alone", is shape-valid and still a volition claim.

## Mira state

Her segment collapsed while idle. A reorientation message hung for ~30 minutes and
never committed, so nothing is half-written and the turn lock is clear. The prior
turns are still in her continuum. When resuming, have her pull
`messages` from 2026-11-08T14:30:00 to 17:35:00 with `include_thinking` OFF — the
reasoning blocks are what pushed a prompt to 158,613 tokens against 131,072 — and
keep the accompanying instruction short.

Design content agreed with her and not yet written down anywhere else: the voice is
excluded from all five `persona_critic_system.txt` rules rather than only rule 2
(her argument: a critic asked for behavior-control rejects a wry indirect
sentence, and the evidence lane eventually drifts into contradiction with the
character, which is the same permanent `validation_failed` loop arriving from
another direction); the parked file is consumed on import so no stale park can
overwrite a re-roll; an unattended update never regenerates over an existing voice;
the block header carries the authoring model as `model_configs.model` rather than a
route name.
