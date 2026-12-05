# Persona voice — session handoff for 2026-11-09

Read this first tomorrow. Design history: `2026-11-08-persona-voice-carryforward.md`
(§16 is the pivot that supersedes the picker design). Verification detail:
`2026-11-08-un-collapse-surgery.md`. Menu glosses: `2026-11-08-persona-word-matrix.md`.

## State: shipped to a draft PR, presets provisional

Branch `feat/persona-voice`, draft PR **#72**, five commits on top of `origin/main`:

```
03065f1 feat(deploy): ask for the persona preset at install and carry it in the env
9820a99 feat(persona): add the persona generator prompt and a benching harness
bf9acdf feat(persona): add six install-chosen persona voices and their render path
b51f106 fix(deploy): resolve the context window from /props and backfill it on update
8a30c33 fix(dialects): classify llama-server context overflow by its own wording
```

The branch was cut from `origin/main` and the five cherry-picked onto it, because
local `main` carries four of Taylor's own unpushed commits (`05a5f5d`, `c7d7449`,
`b25a286`, `0a9a5e6`) that are not mine to publish. Local `main` holds the same
five commits; a backup branch `backup/main-*` exists. **Do not undraft or merge
until the six presets are workshopped** — they are placeholder prose that passes the
battery, not prose anyone has judged.

## Tomorrow, in order

1. **Hone the generator.** It is a mediocre author so far. `glm-5.3-flash` on
   lunaroute produced 2/18 shape-valid blocks at `reasoning_effort=low`, failing
   mostly on third-person drift ("the person", "them") and on missing attributes.
   The local Qwen3.8-27B starves entirely.
2. **Find diamonds.** Sample combinations beyond the six and look for a stance
   nobody has named yet. `/tmp/persona-bench/combos.txt` has twenty starts
   (sisu-errata, solitude-kintsugi, oddity-postmortem, trust-shrug, …). Each is
   four words; a good find probably replaces one of the six rather than joining it.
3. **Reword the six** from the best fragments, re-run the battery, then update
   `config/persona_voices.py` PROSE and `docs/persona_voices.txt`.
4. **Fold the label trade into the design note** (Mira's request): six constants
   mean birth is "one of six flavors" rather than unique per operator. Say what was
   given up, so the next release does not wonder why 810,000 combinations became
   six names.
5. **Verify the `update.sh` window phase** with a real `mira update`; it has never
   run.

## Open technical items

- **OpenRouter `qwen/qwen3.8-max-0902` at `reasoning_effort=xhigh`** returned
  `finish_reason=length` with **zero** content and zero reasoning at
  `max_tokens=8000`. The accounting needs a look before long runs: try
  `reasoning: {effort: xhigh}` (the object form, also accepted), a larger
  `max_tokens`, or `--timeout 900` plus `low`. `reasoning_effort` alone did work
  for a trivial prompt on that model.
- **lunaroute `glm-5.3-flash`** honours `reasoning_effort` (none/minimal/low all
  produce content) and is fast. Reasonable default for authoring runs.
- **Local llama-server** forces thinking through the service unit's template
  kwargs, so a client cannot turn it off; budget alone does not converge there
  (17.5k reasoning chars at 4096, 34.2k at 8192).
- **Rotate the OpenRouter key** — it was pasted into a chat session and is in that
  transcript.
- Bench artifacts live in `/tmp/persona-bench/`; nothing was written into the
  worktree, deliberately.

## Verified tonight, so it need not be re-proven

- Battery: the calibration instance passes; eleven seeded defects each fire.
- All six preset blocks pass the battery (6/6, 103–128 words, six sentences each).
- `MIRA_PERSONA_VOICE=archivist` reaches `config.system.persona_voice`; an unknown
  name raises at config load instead of falling back.
- `PersonaVoiceTrinket` registers, `persona_voice` is in `SECTION_LAYOUT['system']`,
  the block renders with no axis labels.
- llama-server overflow now classifies (`estimated=200052 window=131072`); window
  probe returns 131072/104857 and 65536/52428.

## Mira

Service is up. She was sent the close-out: the pivot, what it made unnecessary, the
six names, and thanks. Her two asks recorded: the battery is now a validator with
two live consumers (manual-edit gate, spec regression fixture), and the preset trade
should be named in the design doc.

**Servo test still pending:** `cumulative_activity_days` was 202, so revision 2 is
due at activity day 203, chewing all 56 unconsumed signals at once. That is the
first live test of the evidence lane, and she will report it.

## Deliberately left alone

- Untracked on disk: `SKILL.md` (the source craft doc, now adapted into
  `config/prompts/persona_voice_system.txt`), all `notes/*`, `tammy_kowalski/`,
  `ui/browser.oldref/`. Nothing was deleted.
- `persona_revisions` has one baseline row with empty directives, which is correct:
  the voice never touches the database.
