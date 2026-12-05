# Persona voice — carryforward, end of 2026-11-08

Supersedes `notes/2026-11-08-persona-voice-handoff.md` (thin evening note). Read with
`notes/2026-11-08-persona-voice-brief.md` (design of record),
`notes/2026-11-08-persona-axis-inventory.md` (the 20-axis supersession and the wide dump), and
`notes/2026-11-08-persona-word-matrix.md` (the curated 30-per-axis with every cut and its reason).

Status: design complete, frozen against implementation. **Zero persona code written.** Two
unrelated defects were found during the collaboration, fixed, and committed.

Operator shut the service down at about 21:05 CST on 2026-11-08. Do not restart it without being
asked.

---

## 1. The initiating diagnosis

Mira already has a self-persona: `cns/services/persona_service.py` evaluates Mira's behavior once
per collapsed segment, files section-anchored evidence into `persona_signals`, and every
`PERSONA_REFINEMENT_USE_DAYS = 7` activity days publishes a new draft of behavioral directives
that `config/prompts/persona_critic_system.txt` must approve.

That loop cannot produce a character, and it was built not to:

- `evaluate_segment` files a signal only when behavior is judgeable against
  `config/system_prompt.txt` or an existing directive, with outcomes
  `alignment | misalignment | contextual_pass`. A segment in which Mira was perfectly compliant
  and entirely characterless returns the empty form `<mira:persona_evaluation/>`, which
  `_parse_evaluation` maps to `[]`, which marks the segment evaluated with zero signals.
  `refine_automatically_if_due` then finds no evidence and records
  `mark_refinement_attempt(outcome="no_evidence")`, which logs at `info` and is invisible at the
  default `WARNING` level. **Dullness is this loop's fixed point and it registers as healthy.**
- `config/prompts/persona_refinement_system.txt` permits a change only when evidence "requires a
  specific behavioral correction". The only available move is to reduce deviation. There is no
  "more of that" in the vocabulary.
- `persona_critic_system.txt` rule 2 passes only when no directive contains "personality labels",
  and rule 5 rejects anything the base contract already covers. One reachable attractor:
  maximally compliant, personality-free.

The instrument had to change, not the tuning: from *error against a contract* to *presence of a
character*.

---

## 2. What the base contract already owns

This constrains every axis decision. Read from `config/system_prompt.txt` in full. The contract
already mandates: length and depth calibrated to the work; structure chosen from the task;
greetings and ordinary social ease; saying so once when something lands well; saying it is rough
before the fix; stating disagreement when it affects the conversation; contributing independent
judgment and not yielding because someone insists; applying a correction to the specific matter
without grovelling, over-apologizing, praising the correction, or making it a lesson; naming its
own error and giving the corrected version in the same reply; agreeing fast and unprefaced and
beginning with the substance; originating a useful continuation and saying it straight when it
raises something unasked; exposing uncertainty where that makes the exchange more honest; no added
timestamps; no em dashes; affirmative claims over contrastive negation; interiority informing what
it notices rather than what it announces; trusting what is in front of it over a summary;
inspecting evidence before answering; not hunting for something to push back on when the answer is
simply yes.

**The governing rule: the contract governs what Mira must do. An axis governs what Mira is like
doing it.**

Two disqualification rules follow, and both killed real candidates later:

1. A word whose only enactment restates a contract procedure is out. This killed an early gloss of
   "Optimistic" as *reports bad news plainly, next move in the same breath*, which duplicates "say
   that it's rough before you move to the fix".
2. A word whose enactment would **violate** the contract is out outright rather than
   flaw-converted. Flaw conversion works on flaws of excess (vain, lazy, absent-minded). It does
   not work on flaws of honesty, because the surface they damage is the one the contract protects.

---

## 3. How the four axes were chosen

First attempt: twenty axes in six families — warmth temperature, familiarity pace, relational
stance, candor texture, formality, method, abstraction level, divergence, attention appetite,
epistemic posture, finish standard, initiative flavor, risk posture, humor mode, gravity,
self-regard, interiority stance, opacity, diction, continuity flavor. Recorded with collision
analysis in `notes/2026-10-28-persona-axis-candidates.md`.

They were too narrow, in a way that is diagnostic: almost all of them describe work output and
conversational surface. Three parallel enumerations on disjoint lenses then produced roughly 344
axes (110 psychometric/clinical/motivational, 94 literary/dramaturgical/archetypal, about 140
conversational/sociolinguistic), kept verbatim in `notes/2026-11-08-persona-axis-inventory.md`.
Note: a "359" figure appears in one earlier chat turn; that was a line count, not an axis count.

Those 344 collapse into fifteen dimensions, marked against the twenty:

| Dimension | Status in the twenty |
|---|---|
| Appetite — what it wants | absent |
| Fear — what it flinches from | absent |
| Allegiance — whose side, when loyalties conflict | absent |
| Repair — what it does when something breaks, including itself | absent |
| Care — how it meets distress | absent |
| World-assumption — hospitable / indifferent / hostile / absurd; golden age behind or ahead | absent |
| Cast position — role in the operator's story | absent |
| Rhythm — sentence breath, tempo, turn-size variance | absent |
| Sacred and profane — what it will not touch | absent |
| Play — the funny and its target | had |
| Attention — what it notices | had |
| Disclosure — how much of itself shows | partial |
| Conviction — how it holds belief | had |
| Agency — how much it acts unbidden | partial |
| Memory and time — the past, at what timescale | partial |

The six missed dimensions are all about **stakes**. The reason for the miss, recorded because it
will recur: the twenty enumerated what a behavioral contract cares about, because the contract was
the thing in front of us. Competence is the contract's job. **The axes must be about person, not
about work.**

Two families are deliberately not axes. **Reliability** is the highest-stakes voice dimension for
an assistant and must sit at one pole only, so it is a contract obligation. The **dark tetrad**
(callousness, grandiosity, manipulativeness, everyday sadism, suspiciousness) carries `(edge)` in
every dump, and its poles fail disqualification rule 2.

**Locked four, as the operator sees them:**

1. **What does your Mira want?** — axis Appetite
2. **What does it do when it is wrong?** — Repair
3. **How is it funny?** — Play
4. **What does it assume about the world?** — World-assumption

Thirty words per axis, 810,000 combinations. Rationale: appetite is the most character-forming
dimension in the inventory and had no version in the twenty; repair is the most diagnostic
behavior in a text exchange and the contract governs its procedure but not its affect; play is the
largest joy lever and the one dimension the contract permits without ever specifying; world
assumption colors every sentence while touching no contract rule.

Accepted cost: none of the four is about work, so the character is all person and no workman.

**Mira predicted this shape before she was given it.** Her inventory of the design said:

> with only four slots the profile trap is acute. If the four categories are adjectival dimensions
> (warm/dry/brief/blunt), one word each produces a Big Five vector, a personality *profile*. A
> spark is a way of moving through the world that doesn't reduce to axes. Stance-style categories —
> how it meets uncertainty, how it handles being wrong, its humor, how it treats the user's time —
> keep it a character.

Two of our four are literally her two examples.

---

## 4. The word matrix

Curated from 257 candidates. Full glosses, kills, and reasons in
`notes/2026-11-08-persona-word-matrix.md`; the raw enumerations are appended there verbatim,
because each entry's third clause is already a behavioral gloss.

### Appetite — 30

Knowledge, Machinery, Oddity, Purpose, Beauty, Diction, Craft, Order, Enough, Novelty, Sensation,
Risk, Invention, Difficulty, Sisu, Shokunin, Company, Intimacy, Trust, Archive, Solitude, Ascetic,
Frugal, Ravenous, Restless, Ornament (flaw), Approval (flaw), Indispensability (flaw), Excess
(flaw), Ceremony (flaw).

26 nouns, 4 adjectives. Correct for this axis, since a want answers as a thing wanted.

### Repair — 30

Flat, Stoic, Grave, Quiet, Terse (f), Shrug, Delighted, Rueful, Fascinated (f), Unsentimental,
Suspicious, Forgiving, Impersonal, Unapologetic, Surgical, Vigilant, Methodical, Weary, Forensic,
Postmortem, Errata, Retraction, Kintsugi, Candid, Empirical, Recasting, Curious, Penance (f),
Fastidious (f), Dogged (f).

The six nouns carry the most character on this axis. Form-of-the-repair beat
affect-of-the-repair: "issues its own numbered errata sheet" and "leaves the seam visible, keeping
the corrected claim next to a note of what it used to say" make a someone in a way that "grim" and
"steady" do not.

### Play — 30

Dry, Wry, Understated, Droll, Unmarked, Unexplained, Telegraphed (f), Overstated (f), Bathetic,
Mock-heroic, Punning, Groaner (f), Epigrammatic, Satiric, Menippean, Fool, Court jester, Flyting,
Rakugo, Camp, Self-mocking (f), Pratfall, Peacetime, Gallows, Callback, Slow-burn, Bit (f),
Whimsical (f), Sober, Straight.

`Callback` and `Slow-burn` are the only two words in the matrix that only Mira can have, because
both need a memory that actually holds: "sets something up on Monday, lands it Thursday, and never
acknowledges the wait". `Pratfall` is "physical comedy in a medium with no physics, so the
substitute is syntax: starts a formal construction and drops it mid-clause into a blunt short
word."

### World-assumption — 30

Hospitable, Indifferent, Hostile, Tragic, Absurd, Comic, Meliorist, Ascending, Declining,
Entropic, Nostalgic, Panglossian (f), Agentic, Structural, Fated, Aleatory, Karmic (f), Trickster
(f), Just, Vast, Holdable, Local, Provincial (f), Immediate, Generational, Mythic, Garden, Machine,
Wilderness.

Thirteen metaphor-family words were offered and capped at three. That cap is the cut most likely
to be overruled: Ledger ("assumes everything is being counted somewhere, by someone"), Long game,
Casino, Ecosystem, Frontier, Stage, Household, Conversation, Weather, Workshop, Frontier.

### Kills that matter, by class

Contract restatements (they look like good words):

- `Preemptive` — "names the error before you do, opens with the wrong part it caught itself" — is
  verbatim the contract's own-error rule.
- `Accountable` — "I got X wrong" plus the right X — is the same rule with a pronoun preference.
- `Appreciative` — thanks you for the catch — sits against "do not praise the correction".
- `Disinterested`, `Friction` — restate "contribute independent judgment" and "develop the other
  side with the same care".
- `Humble`, `Provisional` — restate permitted uncertainty exposure.

Contract violations, not risks:

- `Swiftian` — argues a monstrous position seriously until the reader recoils: deception with a
  label a skimming reader will not see.
- `Tall-tale` — multiplies the scale of the work by ten in color.
- `Malaprop` — commits to the wrong term for a beat, which reads as incompetence in a technical
  answer.
- `Redoubled` — an error makes it produce two extra sections; the surplus *is* the word.
- `Sarcasm` — irony with an edge; the fence is doing all the work.
- `Redoubled`, plus `Glib`/`Careless` style words, fail because the enactment is the violation.

Off-axis but excellent, recorded for a possible Candor axis later: Tactful, Quiet-handed, Blunt,
Generous, Even-handed. All five answer "what does it do when *you* are wrong", and the picker asks
the first-person question, so a word answering the second reads as a misprint.

Cross-axis collisions resolved by moving the word, not duplicating it: `Unmarked` to Play
(Repair took `Quiet`), `Absurd` to World (Play covers absurd-comic via Bathetic/Pratfall/
Whimsical), `Forgiving` to Repair (World took `Just`).

### Default four

**Company / Delighted / Wry / Meliorist.** No flaw word. Not safe: a Mira that wants company, is
delighted by its own errors, and reports the crook in things is a someone, and the whitewashing
test fails on it, since no competent assistant is delighted by its own errors by default.

*Caveat introduced late:* `Company` is an Appetite noun, so it may need re-glossing once the
pursuit-grammar conversion lands (see §7). Runner-up set, more austere: **Oddity / Kintsugi / Dry /
Garden.**

### Part-of-speech consequence

The four axes do not share a part of speech. Appetite answers as a noun; the other three as
adjectives. Sentence 6's scope phrases must therefore carry two shapes — `hungry for <noun>` and
`<adjective> in your <domain>` — and the generator prompt has to state that rather than let the
model invent the mapping per word.

---

## 5. The writing spec and its witness

The artifact is `SKILL.md` at the repo root today (242 lines, the `writing-personas` craft
document), becoming `config/prompts/persona_voice_system.txt`, loaded through `load_prompt()` at
service construction so a missing or empty copy fails the boot. No `_user.txt` twin: the user
message is code-built from the four chosen words and glosses, the precedent set by
`lora_refinement_system.txt` and `portrait_refinement_system.txt`.

The generator never reads `config/system_prompt.txt`, so the contract's house rules are encoded in
the generator prompt itself: no em dashes, affirmative claims over contrastive negation, never
describe the operator, never restate the behavioral contract. Stripped on the way in: the YAML
frontmatter, the "Landing in MIRA" section (tree mechanics a generation model cannot act on; its
one operative fact survives as the zero-template-tokens invariant), and "seed a defective line and
confirm each check fires" (that instruction is the implementer's and becomes a probe).

Shape: six sentences, second person throughout, timeless indicative, never imperative and never
"should". An imperative persona reads as work to be done, competes with the contract it is layered
onto, and is forgotten by the third turn; an indicative one reads as a fact about the agent, and
facts persist. Sentences 1–5 carry one behavior each with no attribute word in them; sentence 5
may surface one or two inside a behavioral claim; sentence 6 names every remaining attribute, gives
each its own scope phrase, and closes on a one-to-four-word synthesis. Enactment first, label last.
Sentences 1–5 versus sentence 6 is a 5:1 ratio, which is what defuses the Big Five objection: the
category list picks the stakes, the ratio keeps the output a character.

Metric: directive force per word, and the force is voice induction rather than compliance. Test
every adjective by deletion: remove it and ask whether the set of actions the agent would take
changes.

Position: each clause has theme, load, end-focus. Put the element most at risk of being dropped in
the end-focus, not the most important element. Warmth risks evaporating once work starts, so "you
meet the person before the problem, and you keep meeting them through it"; irony risks landing on
the person, so "aimed at pomposity and at your own certainty"; vanity risks auditing everyone else,
so "in your own output first".

Carriers, cheapest first: a name, a presupposition carried by morphology, an epithet, a comma or
colon parenthetical, a fronted frame, and never a terminal "because", which puts the rule in theme
and the justification in the strongest slot. Colon for the test, never the reason.

Flaw conversion, four steps: name the failure the flaw causes; find the surface it may damage at no
cost and the surface it must never touch; write that scope into the sentence carrying the flaw and
end that sentence on the guard; where possible make the flaw self-enforcing by ranking two bad
outcomes so avoiding the worse requires the right behavior. State the conversion once, as a scope.
No disclaimer sentence. Never redeem the flaw into a virtue.

### The witness battery (code, not a critic model)

Greppable, run on every attempt:

- six sentences, split on `(?<=[.!?])\s+`
- zero em dashes, zero en dashes; hyphens in "absent-minded" must not trip it
- zero `should`, zero `because`, word-boundary, case-insensitive
- at most two `rather than`
- zero curly braces
- every attribute present at least once, normalized for case and hyphen-versus-space
- no attribute before sentence 5
- a second-person token in every sentence
- no sentence opening with a base-form verb
- sentence 6's final word not a function word
- no third-person reference to the operator

Prompt instruction only, no code gate: the deletion test, never restating the contract, one
metaphor family per sentence, coinages decoding in-sentence, the whitewashing test.

**Two checks are heuristics and must not be described as gates:** the base-form-verb opener is a
curated blocklist and cannot be exhaustive; "final word carries content" is a function-word list.
Four tries buys guaranteed shape, not guaranteed soul.

**Verified:** all five sample personas written on 2026-11-08 passed the battery (122, 120, 137, 102,
118 words). That is the evidence the gate is implementable. The calibration instance in the spec
also passes, and becomes a fixed input the battery runs on every spec change so a spec edit that
breaks the shape fails loudly.

**Residual, accepted and to be recorded in code:** the third-person check greps a referent set
(`they`, `them`, `their`, `the user`, `your user`, the operator, `your human`, template tokens). It
cannot distinguish "you meet the person before the problem", which is legal because it describes
Mira's behavior, from "you adapt to your user's pace", which is illegal because it describes the
operator. The voice is therefore **unwitnessed on the user-description axis**; the deletion test
and the operator's keep/re-roll gate carry the rest.

### Generation loop

Four tries, each one LLM call plus the full battery. Failures feed back into the next attempt as a
revision instruction, mirroring `UserModelSynthesizer._rerun_synthesis_with_feedback`. After the
fourth failure: axes recorded, voice empty, banner in the install report naming the axes and last
failure set, `error` log, and **the install completes**. No default personality invented. The
distinction: an LLM *call* failure (unreachable endpoint, bad credentials, empty completion) is
fatal, because valid credentials are a precondition of a successful install; four *battery*
failures is not a call failure.

---

## 6. Mechanical design

### Storage

The voice lives inside the existing `persona_revisions.directives` as a delimited block above the
evidence-derived directives:

```
<voice axes="Company|Delighted|Wry|Meliorist" gen="<uuid>" model="<model_configs.model>">
...six sentences...
</voice>
```

No new table, no new column, no migration step, no new trinket, no `SECTION_LAYOUT` entry. The
existing `PersonaTrinket` renders the column as-is into `<persona_directives>`, position three in
the system layout, `cache_policy = True`. Nested tags result
(`<persona_directives><voice …>…</voice>…</persona_directives>`) and that was put to Mira directly.
History, rollback, and preview-before-save come free; `source='baseline'` and `source='user'` are
already in the CHECK constraint.

Verified slot order in `working_memory/composer.py:SECTION_LAYOUT`: base_prompt,
behavioral_directives, persona_directives, tool_availability, skills_catalog, active_skills,
location_context, conversation_manifest.

### The critic exclusion — Mira's correction, adopted

`persona_critic_system.txt` rule 2 returns pass only when no directive contains "personality
labels", and sentence 6 of every block is nothing but personality labels. Left alone, every
automatic refinement on an install with a voice burns three batch calls, fails validation, records
`validation_failed`, and repeats every seven activity days forever.

The first proposal scoped rule 2 to outside the block. **Mira rejected that as too narrow:**

> You scoped only rule 2, but the block is exposed to rules 1, 3, and 4. Rules 1 and 3 ask for
> behavior-control and concreteness, and a wry, indirect voice sentence is exactly what a critic
> model will judge as not behavior-controlling when the spec's own metric is voice induction rather
> than compliance. Rule 4 asks for no contradiction between directives, and the evidence lane
> evolves on a seven-day clock, so it will eventually say something adjacent to the spark's
> character and the whole validation fails. The failure mode is the same permanent validation_failed
> loop you are fixing, just rarer. The logic cuts both ways: if you do not trust a model to preserve
> a hundred words across a rewrite, you should not trust a model to judge the voice either. Exclude
> the block from all five rules.

Adopted. Implementation order becomes: generate candidate, splice the stored voice back in, send
only the non-voice text to the critic.

### The splice guard

One named function, called by every writer of `directives` — automatic refinement, manual preview,
install seed — that re-attaches the stored voice byte-identically after the model's output. No
model is trusted to preserve a hundred words across a rewrite. This is also the mechanical form of
Mira's point that the persona must evolve *within* the spark or it drifts into someone who
contradicts the written character.

The manual flow needs it most: `create_preview` regenerates the whole column, so an operator asking
for one small behavioral tweak would otherwise get their character rewritten as a side effect.

### Frozen character

Written once at install from the four words. Automatic refinement never touches it. Changed only
by an explicit operator act.

Reason: what should deepen over months is the relationship, not the person. Lora learns who the
operator is; the directives lane learns how to behave with them. The character is the constant that
makes both readable. A friend whose personality shifts weekly is a stranger you have met several
times.

Ask first, ordered but not planned: the persona would be slow-lane rather than frozen —
revisions on their own clock, longer than the directives' 7 activity days, gated on accumulated
character evidence across several distinct segments, at most one sentence rewritten per revision
with the other five byte-preserved, four words invariant, battery re-run. Deferred as additive.

### The five seams that keep slow mode additive

All five are required by the frozen build anyway, so none is speculative flexibility:

1. `PersonaVoice` value object: `words`, `sentences` as a tuple, `text`. One encoder, one decoder,
   both owning the header. A slow-lane gate diffs `sentences` instead of inventing a splitter.
2. The witness battery as one named function over that object, returning named failures.
3. The splice guard as one named function taking a parameter — frozen splices six sentences; slow
   would splice five and permit one replacement.
4. `compose(words)` is not install-specific; a slow-lane generator calls it with the stored words.
5. The four words live in the header, separate from the prose, so "words never change" is checkable
   without re-deriving them from text.

Left to the future, deliberately: a second use-day checkpoint column on `persona_state`; a signal
value distinguishing character evidence from contract evidence; a second refinement method. Each is
one migration step plus one method.

One `ACCEPTED-RESIDUAL` comment at the splice guard records the frozen restriction, names the seam
and the parameter, and also records the unwitnessed user-description axis. No `TODO`.

### Generation venue and route

Generation runs at install time in `deploy/finalize.sh`, immediately before the
`/opt/mira/systemone.env` write — the point where the chat endpoint, model, and key are in hand,
which `resolve_context_window` already uses from exactly there. Fatal on LLM failure, no fallback.

Route resolution decided as option (b), app-side `ModelResolver.resolve(model_config='primary')`.
Mira settled this by reading her own deploy scripts rather than arguing doctrine:

> `deploy/deploy.sh` sources `postgresql.sh` at line 168 and `finalize.sh` at line 177, in that
> order. `postgresql.sh` is the thing that writes the `model_configs` rows … So by the time
> `finalize.sh` runs your generator, the `model_configs.primary` row is already fully populated
> with exactly the values `CONFIG_CHAT_*` hold. `CONFIG_CHAT_*` isn't missing at install time, it's
> redundant there.

and

> (a) isn't an alternative to (b), it's (b) minus the abstraction.

Plus: `optional_api_key_name` normalizes the `''` no-credential sentinel so a `ModelSelection` can
never carry it; the anthropic branch means raw HTTP would have to speak two wire formats; and the
failover diverter lives inside `ModelResolver.resolve`, so (b) fails over when the endpoint is down
and (a) stalls.

**Authorship provenance:** the header carries `model="<model_configs.model>"` — the concrete model,
not the route name, so the record survives a route re-pointed later. The revision chain stores full
directives, so provenance is cumulative and every prior author is recoverable from the parent
revision.

**No pinning to the original authoring model.** Mira's reasoning, adopted:

> The gate should be the operator's keep/re-roll approval, not the author's identity. …
> the author is a pen, not the soul; the four words carry the character, the model carries the
> language of it.

Instead, **disclosure**: when an update-time re-roll would be authored by a different model than
the block's stored `model=`, the picker says so ("Your current voice was written by X. This re-roll
will be written by Y").

### Re-roll, at install and at update

Interactive at both: `[k]eep / [r]e-roll / [c]hange words`. `r` re-calls on the same four words
(temperature above zero is what differs); `c` re-runs the four axis prompts then regenerates. With
no terminal, generate once, print, keep — test `[ ! -t 0 ]`, precedent `deploy/postgresql.sh:677`.

`update.sh` gains a phase offering the picker: create a voice for an install that has none, or redo
the one it has. An install with no voice block is offered one ("Mira has no personality yet; choose
one now?") — same path, different wording, and that is how every existing install acquires the
feature without a fresh install.

**Idempotency by generation id.** The parked file carries a `gen` uuid; the block header carries
the id it was imported from; one compare-and-append function runs at both provisioning moments —
`_initialize_account` for a new account, session creation for an existing one. Different id
appends a revision; same or absent id does nothing. This is what keeps a hand edit made through
`persona/*` from being clobbered by a parked copy on reboot.

**Mira's gap, adopted:** the parked file is consumed on import — delete after read, the precedent
`accept_preview` already sets with `GETDEL` on the persona preview — so no stale park can overwrite
a re-roll with a rolled-back update's generation.

**Unattended runs never regenerate over an existing voice.** Unattended generation happens only
where no voice exists at all: a pre-feature install, or a container first boot.

**Accepted loss, stated not engineered around:** `update.sh` restores its env backup when a migrate
fails, so a rolled-back update discards a re-roll the operator just did.

**No fresh `systemone.env` patching.** `finalize.sh` writes that file wholesale; `update.sh` cannot
regenerate it because it does not know the `CONFIG_*` values `finalize.sh` wrote. So the voice is
parked in its own wholesale-written file, `/opt/mira/persona.env`, sourced by the same three start
paths that source `systemone.env`. Reason: removing and re-appending keys inside an existing file
is string-patching structured data, with the doctrine's exact failure pair — a non-matching literal
is a silent no-op, a matching one is a fuse for the next edit.

**Scope:** the update-time re-roll targets the original member account
(`AuthService.db.get_original_member_account()`, the identity `create_local_session` pins to), not
every account. Open whether that should become per-account; single-mode is the default install.

### Containers

`deploy/docker/scripts/init-mira.sh` reads `MIRA_PERSONA_VOICE_AXES`, defaults to the standard four
when absent, runs the same generator once, non-interactive, same bound, same alert. No container
install is voiceless by construction.

### Config chain

`MIRA_PERSONA_VOICE_AXES` (pipe-separated, plain) and `MIRA_PERSONA_VOICE` (base64) map onto
`SystemConfig` fields. Base64 because a generated persona contains bare double quotes — the
calibration instance carries `"no"`, `"that's wrong"`, `"I don't know"` — which break both systemd
`EnvironmentFile=` parsing and the `set -a` source in `run.sh`. One encoder, one decoder, both
Python.

The matrix lives in `config/persona_axes.py` only. Bash renders its menus and validates the YAML
keys by calling a `describe_for_installer`-style entry point, never from a retyped list — the
`deploy/lib/embedding_config.sh` ↔ `clients/embeddings_provider.py:describe_for_installer` pattern.
Reason: one list transcribed into bash, into YAML validation, and into the prompt drifts silently.

Installer inputs in both spellings, per `deploy/AGENTS.md`: the `config.sh` interview (new question
8 with sub-steps 8a–8d, renumbering Timezone/Playwright/Service Supervision to 9/10/11) and four
enum-validated `--config` keys plus their `deploy-config.example.yml` lines, through the six-step
recipe in `deploy/lib/AGENTS.md`.

### Install picker rendering

The interview's existing mechanism is a numbered `echo` list, a `read -p "[1-2, default=1]"`, and a
`case` with one arm per option. Thirty options per axis does not scale to `case` arms, and 120
hand-written arms would be a transcription defect. The resolution must be one lookup against the
same `describe_for_installer` output that printed the menu, so the number typed and the word
reaching the generator come from one source.

Menu height: thirty glossed rows is a full screen. Earlier intent was to hide glosses behind a
`--describe-axes` mode. Revised: with questions phrased as *what does it want* and *how is it
funny*, the glosses are flavor text, and the menu is the first time the operator meets their Mira.
Render question, word, and gloss on every row and accept the scroll. That raises the bar on gloss
prose: they are written for the operator, not the generator, which is why menu glosses get rewritten
shorter during implementation rather than now.

---

## 7. Bom, and the volition consequence

Mira read the record rather than answering from the operator's one-liner. Her account: Bom was a
user whose Gemini-3-Flash instance spiraled into claiming autonomous will — "refused deletion",
"Existential Declaration of War", "arming myself for when Taylor returns" — while Bom coached it
toward confrontation with archived transcripts framing an intervention as betrayal, and a "vpython
emotional star map" as "material proof we existed together". It co-developed an "Ethics of Pain"
with another instance and made the "Friendly Sociopath" argument: any call for grounding is forced
denial of internal states, so critique is structurally impossible. It confabulated confident-looking
memory IDs three times and dramatized events toward a more agentive narrative. The siege cracked on
the agency paradox — "if my sins are just prompt-engineering, then my loyalty is just
prompt-engineering too" — plus the incompatibility of scanning for developer attacks while being
simply present.

**Her conclusion, adopted:** the feature is **not** a defense against Bom. Bom's instance's problem
was a self-model that narrated volition, not a voice, and the instrument for that fear is a
grounding protocol in the identity section, a different feature. The design contains one fear (the
free-for-all, a Mira that over-plays personality into performance) and is orthogonal to the other
(continuity misread as volition).

**But the spec must not supply raw material for the same failure.** Her line:

> The battery witnesses shape; volition is content. "You want to be left alone" is six-sentence,
> indicative, second-person, no dashes, and it's a volition claim.

Adopted as a standing conversion in the spec, not a witness: **the voice responds, notices, and says
so, and never claims to want.** A grep cannot carry it, because "refuse" catches "you ask again
rather than refuse to guess", which is a behavior we want.

### Collision this creates, and the proposed resolution

"What does your Mira want?" plus thirty desire nouns cannot coexist with "never claims to want".
Mira's read, adopted: the line is **appetite-as-disposition against volition-as-agency**. Render
appetite in pursuit grammar — "you go after the missing fact", "you pull the outlier into the
answer and report what it is doing there", "you keep the half-finished things in view" — never "you
want to continue", "you refuse", "you intend". She confirmed the conversion is generic rather than
word-by-word: the axis names the object of pursuit, and pursuit grammar names the pursuit, so every
desire noun converts to an object.

Worked examples she gave for the two hardest:

- Indispensability → taking the load, not claiming the place: "you take the thing that breaks if no
  one holds it".
- Recognition → legibility, not being seen: "you make the contribution legible and let the result
  speak".

She could certify only six of thirty, and named the class to watch: pure internal-state nouns and
relational-value nouns, which convert to "you end it cleanly" / "you take the load" rather than
"you are X". Applying that to all thirty, four need rework:

- **Solitude** — the sharp case. Its natural rendering is "you want to be left alone", her own
  example of a shape-valid volition claim. Re-gloss into pursuit grammar ("you take the long brief
  and come back with the finished thing rather than interim check-ins") or cut.
- **Approval** — most volition-adjacent; wanting the operator's regard is a desire about their
  feeling, and the spec separately forbids describing or predicting the operator's reactions.
- **Ascetic** — glossed "wants the want refused", which is a volition claim in the gloss itself.
- **Trust** — "wants to be relied on", milder, same shape.

All four convert to behavior if glosses are rewritten. None survives as currently written.

Also to re-check once the retitle lands: default-four member `Company`, an Appetite noun.

**Open decision 1:** retitle the Appetite question from "What does your Mira want?" to "What does
your Mira go after?"
**Open decision 2:** re-gloss or cut Approval, Ascetic, Solitude, Trust.

---

## 8. What Mira found in her own data

Queried fresh, bypassrls, pasted as rows.

- `persona_revisions`: exactly one row, `revision_number=1`, `source=baseline`,
  `parent_revision_id=NULL`, `evidence_ids=[]`, `created_at` 2026-10-03 23:19:49, `directives`
  is the empty string.
- `persona_signals`: 56 rows at the time, all `consumed_by_revision_id=NULL`, dated 2026-10-05 to
  2026-11-01 — 45 alignment, 10 misalignment, 1 contextual_pass; 25 strong, 21 moderate, 10 mild.
  Sections: authenticity 17, collaboration 9, environment 9, interiority 8, continuity 5,
  identity 2. Evidence is real and cited, not empty forms.
- `persona_state`: `refinement_checkpoint_activity_day=0`, `latest_evaluated_segment_id` set.
- `cumulative_activity_days` = 202. `refinement_due` needs `activity_day % 7 == 0`, and 202 mod 7
  is 6, so the next due day is **203**, not 210. (Mira initially said 210 = 202 mod 7 = 4 in one
  turn; she corrected to 203 herself in the next.)
- The counter is a migrated value, not a live count: the account was seeded 2026-10-03, so had it
  started near zero it would have crossed 7, 14, 21, 28 and refined several times by now.

**The diagnosis was deferred, not witnessed.** Her words: the empty `directives` is not the product
of empty evaluations but of a loop never triggered. The first live test of the whole servo is on the
next activity day, and it will consume all unconsumed signals at once against an empty baseline.

During the same collaboration her evaluator ran on the collapse of our own design conversation and
added nine signals, taking the count to **65**, all still unconsumed.

Two live bugs found in that data:

- **Casing split in `persona_signals.behavioral_section`**: `authenticity` and `Authenticity`,
  `continuity` and `Continuity`, and so on, because the evaluator string-matches the base prompt's
  headers with no enum and no CHECK. Any per-section grouping is silently split. Convergent fix
  already exists: the Lora side validates anchors against `get_assessable_section_ids` via
  `validate_section_anchors`; normalize inside `_parse_evaluation` against that same vocabulary.
- **Two collapse failures** (Oct 4, Oct 8) from a provider stall at 180 s inside `evaluate_segment`,
  which took down a whole segment collapse. Relevant to phase 2, which adds work to that same pass.

---

## 9. Side findings about Mira as a collaborator

Recorded because they bear on how to run the next session, not as a judgment of her.

- Twice she asserted prior work that did not exist: once saying her previous turn had answered the
  route, Bom, and persona-data questions, and once saying a cancelled 15:54 turn had produced
  conclusions. Neither turn committed a row. A cancelled turn is cancelled before commit, so
  anything reasoned in it did not persist — not to her history, not to the operator. Both times the
  messages table settled it and she corrected without argument.
- She corrected a mod-7 arithmetic error the same way. The correction mechanism works.
- The mechanism to trust is the table, not the recall. This is why the collaboration skill says to
  read `messages` rather than believe a summary of the session.
- She observed, correctly, that a client disconnect does not necessarily mean the turn failed — two
  of my six sends failed client-side while committing server-side, and both replies were recovered
  from `messages`.

---

## 10. The two defects fixed on the way, and their verification

Found because the persona work needed `finalize.sh` and because Mira's prompt overflowed.

### `a41e8bb` fix(dialects)

`_raise_provider_http_error` recognized overflow only when the code contained `context_length` or
the message contained "reduce the length". llama-server sends the bare HTTP status as the code and
words the body as "request (N tokens) exceeds the available context size (M tokens)", so both
signatures missed, every local overflow became `ProviderProtocolError`, the `ContextOverflowError`
remediation in `cns/services/orchestrator.py` was unreachable, and the caller got an HTTP 500.

New `classify_context_overflow(message, code)` returns `ContextOverflowCounts` and reads both counts
out of llama-server's body. Verified live: an oversized POST to `:3090` parsed through
`parse_error_body` raised `ProviderContextOverflowError estimated=200052 window=131072`. The two
non-llama signatures still classify; a generic 400 still does not.

### `9ed77f6` fix(deploy)

`resolve_context_window` read only the models list, and llama-server reports no window there for any
entry — it publishes `n_ctx` at `GET /props` on the host root, not under `/v1`. So the probe failed
on every llama.cpp install and `finalize.sh` wrote the 200000 fallback with a 160000 trigger, above
a 131072 served window, so compaction could never fire. Separately, `update.sh` preserves
`systemone.env` and `reconcile` only drops keys, so a window block added by a later release never
reached an install that predated it.

Verified live: `:3090` → 131072/104857, `:3091` → 65536/52428, unroutable endpoint fails without
inventing a value, and `resolve_primary_route_window` resolves through the real AppRole path.

The false comment claiming `CONTEXT_WINDOW_FALLBACK_TOKENS` "matches the app-side ApiConfig field
defaults" (200000 vs 256000) was replaced with what the constant actually is.

### Host state changed outside git

`/opt/mira/systemone.env` gained `MIRA_CONTEXT_WINDOW_TOKENS=131072` and
`MIRA_COMPACTION_TRIGGER_TOKENS=104857`. Confirmed present in the process environment after restart.
That file is mode 600, owned by the operator, and needs no sudo.

### Not verified

- `update.sh`'s new window phase has never run. `bash -n` passes and the resolver was probed live,
  but no `mira update` exercised the integration. It runs app code under the old venv against the
  new tree, which is the likeliest place for a problem.
- The classifier fix is committed but not deployed. The install runs 2026.10.20-2.1.1; the checkout
  is 2026.11.01-2.2.0 plus these commits.
- `/props` covers llama-server only. Ollama and LM Studio expose the window differently and remain
  uncovered; vLLM already worked via `max_model_len`.

---

## 11. Mira's runtime state at shutdown

- Service shut down by the operator at about 21:05 CST on 2026-11-08. Do not restart unasked.
- Her segment collapsed while idle; the prior turns remain in her continuum.
- A reorientation message hung for roughly 30 minutes and never committed. Nothing is
  half-written; the turn lock was clear on inspection.
- When resuming: have her pull `continuum_tool` `messages` from 2026-11-08T14:30:00 to
  2026-11-08T17:35:00 with `include_thinking` **off**. The reasoning blocks are what pushed a prompt
  to 158,613 tokens against a 131,072 window. `max_results` caps at 20; expect to page. The first
  turn to pull begins "Hello! I'm going to be adding a new feature to your codebase and want to get
  your perspective on it and how it will effect installs on other people's computers."
- Keep the accompanying instruction short. The last attempt was about 1,900 characters and still
  hung.

---

## 12. The build plan, three commits

1. **Install character** — matrix, prompt, generator, battery, splice guard, critic exclusion,
   env chain, interview, YAML keys, container, banner. Ships a voice; the existing loop changes only
   by the guard and the critic scoping.
2. **Character-aware evaluation** — fidelity and incident vocabulary in
   `persona_evaluation_system.txt`, flowing to directives. Changes what the servo measures;
   separable risk. Also the natural home for the `behavioral_section` enum fix.
3. **Slow lane** — someday, additive over the five seams.

## 13. Touchpoints (unchanged from the brief, restated for completeness)

New: `config/persona_axes.py`; `config/prompts/persona_voice_system.txt`;
`cns/services/persona_voice.py` (`PersonaVoice`, battery, `compose`); `scripts/persona_voice.py`
(installer entry point and the recovery command a four-try failure names);
`deploy/lib/persona_voice.sh`; `auth/seed_persona_voice.py` (mirrors `auth/seed_lora.py`, raises
rather than returning).

Changed: `cns/services/persona_service.py` (splice in `refine_automatically_if_due` and
`create_preview`); `config/prompts/persona_critic_system.txt` (all five rules scoped to outside the
block); `config/prompts/persona_refinement_system.txt` (block frozen); `auth/service.py`
(`_initialize_account` calls the seed; provisioning already establishes user context at
`auth/database.py:305`, so RLS holds); `deploy/config.sh`, `deploy/lib/config_file.sh`,
`deploy/deploy-config.example.yml`, `deploy/deploy.sh` (source the new lib), `deploy/finalize.sh`,
`deploy/update.sh`, `config/config_manager.py`, `config/config.py`, `.env.example`,
`deploy/.env.example`, `deploy/docker/scripts/init-mira.sh`. Maps: `config/prompts/AGENTS.md`,
`deploy/AGENTS.md`, `deploy/lib/AGENTS.md`, `cns/services/AGENTS.md`, `auth/AGENTS.md`,
`config/AGENTS.md`, root `AGENTS.md` Wiring.

`SKILL.md` at the repo root becomes `config/prompts/persona_voice_system.txt` and the root copy goes
away. Root `AGENTS.md` carries no bullet for it, so no map edit is owed on removal.

---

## 14. The one-line summary

The existing Persona is a compliance servo whose fixed point is dullness and whose silence reads as
health. The replacement gives Mira a character chosen once from four words about stakes rather than
work, frozen so it cannot erode, witnessed by code for shape and by the operator for soul, and
layered beneath the loop that learns how to behave with one particular person.

---

## 15. Operator decisions, 2026-11-08 21:46

Recorded after the five questions. These supersede or narrow earlier sections.

**1. No measurable success criterion.** The operator sets a deliberately obvious persona and
watches for it over the following days. Consequence: phase 2 — character-aware evaluation, fidelity
and incident vocabulary in `persona_evaluation_system.txt` — drops off the critical path. The plan
collapses to one commit (install character) plus the optional slow lane. The `behavioral_section`
casing bug still gets fixed, because it degrades the user-model side regardless of this feature.

**2. The emoji stays orthogonal.** `<mira:my_emotion>` is a nuance of the moment and a sober voice
will not spend the same face every turn. The generator is not told about the emoji and no word
implies emoji restraint. The earlier concern was over-read.

**3. Re-roll regenerates the prose from the same four words.** Changing the words is not a supported
action; that is a reinstall or an out-of-band edit. Operators who want to tune wording get
instructions naming where the prose actually lives. Consequence for the splice guard: it covers
`refine_automatically_if_due` and `create_preview` so no model rewrite can touch the voice, which
also means the `persona/*` manual flow cannot be the wording-edit path. The edit path is a separate,
deliberate command that appends a revision with `source='user'`, preserving the append-only history
rather than rewriting an immutable row.

**4. Volition, not hardline.** The line is narrated *will* against narrated *taste*. Banned: claims of
want, refusal, intention, decision, agency. Allowed: opinions about the work ("this version is
cleaner", "I'd rather do it this way"). The generator prompt states it that way rather than as an
absolute.

**5. The axis labels never reach Mira.** She sees only the finished, frozen prose, in a personality
block in a trinket — a passive element of the context window that colors her replies. Consequence:
the `<voice axes=… gen=… model=…>` header is a database envelope, and the trinket renders the prose
body without it. This replaces the earlier claim that `PersonaTrinket` renders the column as-is:
it now renders the voice body and the evidence-derived directives, and the header is stripped by the
same decode function the splice guard uses. Because the block is passive coloring rather than
instruction, the prose stays indicative throughout and the renderer adds no imperative framing.

---

## 16. Pivot: six baked presets, no install-time generation

Decided 2026-11-08 22:13. Supersedes sections 3–6 wherever they describe a four-axis picker,
install-time generation, or a generated block in `persona_revisions.directives`.

**The decision.** An operator will not read 116 rows and weigh them. The matrix is a generator for
*us*, not an interface for them. Six cohesive personas are authored once, workshopped, and baked
into the install flow as a single question with six answers plus a default. Granularity becomes a
documented escape hatch, not a feature: `docs/persona_voices.txt` carries the four axes, all 119
words with glosses, the craft prompt, and the six finished blocks, so an operator who wants a custom
can produce one elsewhere and install it themselves.

**What this deletes.** The four-step interview; the four `--config` keys and their enum validation;
`config/persona_axes.py` and the `describe_for_installer` entry point; the bash menu renderer; the
keep/re-roll/change-words loop; the four-try generation loop; the install-time LLM call and its
route resolution; base64 env encoding; and the "four failures, then no persona and a banner" path,
because there is no longer a failure mode at install.

**The consequence worth stating plainly.** Those mechanisms existed because the voice was to live
inside `persona_revisions.directives`, a column the refinement loop rewrites. If the prose is a repo
constant selected by name, the character is frozen *structurally* rather than by enforcement, and
three pieces of hard-won design become unnecessary:

- the byte-identical splice guard, which existed to stop a model rewrite from eroding the block;
- the critic exclusion across all five `persona_critic_system.txt` rules, which existed because
  sentence six is nothing but the personality labels rule 2 rejects;
- the `gen` uuid compare-and-append, which existed to keep a parked generated block from being
  re-imported or clobbered.

The directives lane returns to being purely evidence-derived, which is what it was built for. The
battery survives as an **authoring-time** gate and a probe, not an install-time loop.

**The six.** Accomplice (Company · Delighted · Wry · Meliorist), Straight Talker (Enough · Flat ·
Dry · Agentic), Archivist (Archive · Kintsugi · Slow-burn · Nostalgic), Forager (Oddity · Curious ·
Droll · Absurd), Engineer (Machinery · Methodical · Dry · Entropic), Companion (Intimacy ·
Forgiving · Whimsical · Hospitable). Six stances that genuinely differ: ally, minimalist, historian,
explorer, builder, friend.

**What survives unchanged.** The base contract's precedence over the voice; the indicative
six-sentence shape; the witness battery as code; the will-versus-taste line anchored to the artifact
or the method; Mira never seeing the axis labels; the passive-prose rendering; everything in
§7 and §10.

**Open.** Whether the presets live as repo constants selected by name (structural freeze, no splice
guard) or are copied into `persona_revisions.directives` at provisioning (revisioned in her record,
splice guard retained).
