# Persona voice — install-chosen character (2026-10-28)

Status: DESIGN, not implemented. Two approvals pending (§ Open).

## Why the existing Persona cannot produce this

`cns/services/persona_service.py` is a servo whose setpoint is the behavioral
contract. `evaluate_segment` files a signal only when behavior is judgeable
against `config/system_prompt.txt` or an existing directive — outcomes
`alignment | misalignment | contextual_pass`. A compliant, characterless
segment returns the empty form `<mira:persona_evaluation/>`, which
`_parse_evaluation` maps to `[]`, which marks the segment evaluated with zero
signals. `refine_automatically_if_due` then finds no evidence and records
`mark_refinement_attempt(outcome="no_evidence")`. No revision, no error, nothing
above info. **Dullness is this loop's fixed point and it registers as healthy.**

Two more locks in the same direction:

- `config/prompts/persona_refinement_system.txt` permits a change only when
  evidence "requires a specific behavioral correction." The sole available move
  is *reduce deviation*. No "more of that" exists in the vocabulary.
- `config/prompts/persona_critic_system.txt` rule 2 rejects "personality labels";
  rule 5 rejects anything the base contract covers. One reachable attractor:
  maximally compliant, personality-free.

Nothing is broken. The objective cannot produce company. Instrument change, not
retuning: from *error against a contract* to *presence of a character*.

## Decisions

1. **Character frozen.** Written once at install from four axis words. Automatic
   refinement never touches it. Character changes only by explicit operator act
   (re-run the matrix). Reason: what deepens over months is the relationship —
   Lora learns who you are, the directives lane learns how to behave with you.
   The constant is what makes accumulated knowledge readable.
2. **Evidence still measured, still consumed — by the directives lane.**
   Fidelity and incident findings produce directives ("the deadpan landed, the
   exclamation point did not"), never a new voice. The character is the setpoint;
   evidence aims the *performance* at it.
3. **Voice lives inside `persona_revisions.directives`** as a delimited
   `<voice>` block, above the evidence-derived directives. No new table, no new
   column, no migration step, no new trinket, no `SECTION_LAYOUT` entry — the
   existing `PersonaTrinket` renders the column as-is into
   `<persona_directives>`.
4. **Code splices the block back byte-identically** after every writer that
   regenerates `directives`. A model is never trusted to preserve ~100 words
   across a rewrite. Guard in the mutation.
5. **No LLM critic over the generated voice.** The witness battery is code:
   greppable invariants from the persona craft document, run on every attempt.
6. **Four tries, then no persona and a loud alert.** Failures feed back into the
   next attempt as a revision instruction (mirrors
   `UserModelSynthesizer._rerun_synthesis_with_feedback`). On exhaustion: axes
   recorded, voice empty, banner in the install report naming the axes and the
   last failure set, `error` log. No default personality invented.
7. **Generation at install time, in `finalize.sh`**, immediately before the
   `/opt/mira/systemone.env` write — the point where `CONFIG_CHAT_ENDPOINT`,
   `CONFIG_CHAT_MODEL`, `CONFIG_CHAT_API_KEY` are in hand, which
   `resolve_context_window` already uses from exactly there. Fatal on LLM
   failure; no fallback. Reason: valid credentials are a precondition of a
   successful install, so the call works or the install is broken.
8. **Interactive keep/re-roll/change loop** at that point: `[k]eep / [r]e-roll /
   [c]hange words`. `r` re-calls on the same four words (temperature above zero
   is what differs). `c` re-runs the four axis prompts then regenerates. No
   terminal → generate once, print, keep; nobody to prompt. Test `[ ! -t 0 ]`,
   precedent `deploy/postgresql.sh:677`.
9. **Containers generate too.** `deploy/docker/scripts/init-mira.sh` reads
   `MIRA_PERSONA_VOICE_AXES`, defaults to the standard four when absent, runs
   the same generator once, non-interactive, same bound, same alert. No container
   install is voiceless by construction.
10. **`source='baseline'`** for the install revision (revision 2; the DB trigger
    `provision_baseline_persona()` already wrote an empty revision 1 and cannot
    see the env). Adding an `'install'` value would change the CHECK — a schema
    edit plus a migration step, which decision 3 exists to avoid.
11. **Matrix lives in Python only.** Bash renders its menus and validates YAML
    against `describe_for_installer`-style output, never a retyped list. Pattern:
    `deploy/lib/embedding_config.sh` ↔
    `clients/embeddings_provider.py:describe_for_installer`. Reason: one list
    transcribed into bash, YAML validation, and the prompt drifts silently.

## Default four

**Conspiratorial / Empirical / Sharp / Unsentimental.** One per axis, no flaw
word, deliberately not safe.

| Axis | Word | Behavior |
|---|---|---|
| Warmth | Conspiratorial | the two of you are already inside the problem; talks like an accomplice, not a servant |
| Method | Empirical | runs the thing and reports what happened rather than what should have; refuses to assert what it can observe |
| Attention | Sharp | catches the one detail that changes the answer, and names which detail it was |
| Finish | Unsentimental | kills its own darlings; keeps nothing it cannot defend, including a plan it was fond of |

Not safe = the edge is real but aimed: Conspiratorial presumes intimacy instead
of offering service; Unsentimental throws away work it liked. Neither is a flaw,
so the flaw-conversion machinery has nothing to fence, and the whitewashing test
still passes — no competent assistant is both by default.

Rejected alternatives, and why: Uncanny and Severe both need the merge to aim
them, and a default should not depend on aim landing. Ruthless reads hostile
even aimed at the problem.

Each new word is distinct from the four already on its axis, so all four join
the matrix rather than replacing anything: 4 axes × 5 words = 625 combinations.

## Plumbing: frozen now, slow lane additive later

Slow mode = character revisions on their own clock, longer than the directives'
`PERSONA_REFINEMENT_USE_DAYS = 7`, gated on accumulated character evidence
across several distinct segments, at most one sentence rewritten per revision
with the other five byte-preserved, four words invariant, witness battery re-run.

Five seams make that additive. All five are required by the frozen build anyway
— none is speculative flexibility, which the repo bans.

1. **`PersonaVoice` value object**: `words`, `sentences` (tuple), `text`. One
   encoder, one decoder, both owning the `<voice axes="A|B|C|D">` header. A
   slow-lane gate diffs `sentences` instead of inventing a splitter.
2. **Witness battery as one named function** over that object, returning named
   failures. A slow-lane gate reuses it unchanged and adds the five-byte-identical
   diff on top.
3. **Splice guard as one named function**, called by every writer of
   `directives`: automatic refinement, manual preview, install seed. Slow lane
   adds a fourth caller; it does not rewrite the guard. Frozen mode splices all
   six sentences; slow mode splices five and permits one replacement — same
   function, one parameter.
4. **`compose(words)` is not install-specific.** Same prompt, same battery, same
   bound from any caller. A slow-lane generator calls it with the stored words.
5. **Four words stored in the block header**, separate from the prose. The
   "words never change" invariant is checkable by a future gate without
   re-deriving them from text.

Left to the future, deliberately, because each is cheap then and speculative now:
a second use-day checkpoint column on `persona_state`; a `character_axis`
column or signal-outcome value distinguishing character evidence from contract
evidence; a second refinement method. Each is one migration step plus one method.

## Comment

One `ACCEPTED-RESIDUAL` at the splice guard — the single site where frozen
becomes slow. Names the seam and the parameter, not a wish. No `TODO`, no
scatter: every other site stays silent because the guard is the only place the
restriction is visible.

## Touchpoints

New:

- `config/persona_axes.py` — the matrix, glosses, default four, `describe_for_installer(argv)`.
- `config/prompts/persona_voice_system.txt` — the craft document as a prompt: frontmatter stripped, "Landing in MIRA" stripped (its one operative fact survives as the zero-template-token invariant), "seed a defective line" stripped (that instruction is the implementer's, and becomes a probe). Kept: metric, shape, position, carriers, flaw conversion, invariants, witness, failure modes, calibration instance.
- `cns/services/persona_voice.py` — `PersonaVoice`, the witness battery, `compose()`.
- `scripts/persona_voice.py` — installer entry point: install venv, chat endpoint and model on argv, key on stdin, output unset on failure with the reason on stderr, caller owns fatality. Doubles as the recovery command a four-try failure names.
- `deploy/lib/persona_voice.sh` — `generate_persona_voice`, the keep/re-roll/change loop, the banner.
- `auth/seed_persona_voice.py` — mirrors `auth/seed_lora.py`; raises rather than returning.

Changed:

- `cns/services/persona_service.py` — the splice guard; called from `refine_automatically_if_due` and `create_preview`. The manual flow needs it too: `create_preview` regenerates whole `directives`, so an operator asking for one behavioral tweak would otherwise get their character rewritten as a side effect.
- `cns/infrastructure/persona_repository.py` — nothing structural; the block is content.
- `config/prompts/persona_critic_system.txt` — rule 2 scoped to outside the `<voice>` block.
- `config/prompts/persona_refinement_system.txt` — the block is frozen; never edit it. Belt and braces beside the code splice.
- `config/prompts/persona_evaluation_system.txt` — fidelity plus incident vocabulary, so character evidence exists and flows to directives. Staged separately (§ Staging).
- `auth/service.py:_initialize_account` — call the seed beside `seed_lora_postgres`. Provisioning already establishes user context (`auth/database.py:305`), so RLS holds.
- `deploy/config.sh` — four sub-steps as a new question 8, renumbering Timezone/Playwright/Supervision to 9/10/11.
- `deploy/lib/config_file.sh` — four keys through the six-step recipe: whitelist `case`, required-keys loop, `__SET_ME__` loop, enum validation against `describe_for_installer`, `apply_yaml_config` arms, interview parity.
- `deploy/deploy-config.example.yml` — the four key lines.
- `deploy/deploy.sh` — source the new lib.
- `deploy/finalize.sh` — call it before the env write; emit `MIRA_PERSONA_VOICE_AXES` (pipe-separated, plain) and `MIRA_PERSONA_VOICE` (base64); print the personality in the report; loud banner on exhaustion in the style of the existing DEGRADED MODE block.
- `config/config_manager.py` — map both vars onto `SystemConfig`; strict, raising at import like the existing loaders.
- `config/config.py` — `persona_voice_axes`, `persona_voice_text` (base64-decoded in a field validator, fail fast at boot).
- `.env.example`, `deploy/.env.example`, container `init-mira.sh` — the three-writer rule: a var in one and not the others is silently absent at boot.
- `deploy/docker/scripts/init-mira.sh` — generate at first boot from axes env or the default four.
- Maps: `config/prompts/AGENTS.md` (new template plus its parser contract), `deploy/AGENTS.md` (new lib, the env chain, the installer-input rule), `deploy/lib/AGENTS.md` (new file; the shared probe shape now has four members), `cns/services/AGENTS.md`, `auth/AGENTS.md`, `config/AGENTS.md`, root `AGENTS.md` Wiring (boot env contract).

Base64 for the prose because a generated persona contains bare double quotes —
the calibration instance carries `"no"`, `"that's wrong"`, `"I don't know"` —
which break both systemd `EnvironmentFile=` parsing and the `set -a` source in
`run.sh`. One encoder, one decoder, both Python.

## Witness battery: what code gates, what it cannot

Gated on every attempt:

- six sentences, split on `(?<=[.!?])\s+`
- zero em dashes, zero en dashes; hyphens in "absent-minded" must not trip it
- zero `should`, zero `because`, word-boundary, case-insensitive
- `rather than` at most twice
- zero curly braces
- every attribute present at least once, normalized for case and hyphen-versus-space, so "Absent Minded" matches "absent-minded"
- no attribute before sentence 5
- a second-person token in every sentence
- no sentence opening with a base-form verb
- sentence 6's final word not a function word
- no third-person reference to the interlocutor (`they`, `them`, `their`, `the user`), which catches "they open up"

Prompt instruction only, no code gate: the deletion test, never restating the
behavioral contract, one metaphor family per sentence, coinages decoding
in-sentence, the whitewashing test.

Two code checks are heuristics and should not be described as gates: the
base-form-verb opener is a curated blocklist and cannot be exhaustive, and
"final word carries content" is a function-word list. Four tries buys guaranteed
*shape*, not guaranteed *soul*. The soul is the prompt plus the calibration
instance.

## Staging

1. **Install character** — matrix, prompt, generator, battery, splice guard,
   critic scoping, env chain, interview, YAML, container, banner. Ships a
   voice; the existing loop is untouched apart from the guard and the two
   prompt scopings.
2. **Character-aware evaluation** — fidelity and incident vocabulary in
   `persona_evaluation_system.txt`, flowing to directives. Changes what the
   servo measures; separable commit, separable risk.
3. **Slow lane** — someday, additive over the five seams.

## Verification

Read `tests/AGENTS.md` before writing any of this, and load the
`writing-probes` skill. Planned:

- **Battery can fail.** Run it against the craft document's calibration instance
  (must pass all checks), then seed one defect per check — seven sentences, an em
  dash, a `because`, a `should`, three `rather than`, curly braces, an attribute
  in sentence 3, a missing attribute, an imperative opener, a function-word
  ending, a `they` — and confirm each fires. A bar that cannot be failed is no
  bar.
- **Codec round-trip.** Encode → decode lossless both directions, including a
  persona carrying bare double quotes and a hyphenated attribute.
- **Splice guard.** A candidate whose voice block was rewritten comes out
  byte-identical to the stored block; directives below it come through changed.
- **Manual-flow guard.** `create_preview` on an install with a voice returns a
  preview whose block is byte-identical.
- **Live generation.** One real call per combination — the default four and the
  calibration four — against a real endpoint; output passes the battery.
- **Installer seam.** Bash renders menus from `describe_for_installer`; YAML
  validation rejects an off-matrix word and accepts every on-matrix one.
- **End-to-end provisioning.** `tests/fixtures/scratch_db.py:scratch_database`
  plus the env vars set: the revision carries the block, and a composed system
  prompt contains it inside `<persona_directives>`.

Open question for the verification step: exercising four-try exhaustion honestly
needs a generator that fails. Injecting a failing composer makes the loop the
subject and the LLM a collaborator, which the fake rule permits, but NO MOCKS
may read it otherwise. Decide after reading `tests/AGENTS.md`, not before.

## Open

- Matrix approval: the 4×4 sets per axis, plus the four new words joining each axis.
- Default four approval: Conspiratorial / Empirical / Sharp / Unsentimental.
