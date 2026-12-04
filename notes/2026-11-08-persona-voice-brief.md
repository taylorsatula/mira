# Persona voice — orientation brief (2026-11-08)

Entry point for this feature. Detail lives in
`notes/2026-10-28-persona-voice-design.md` (design, decisions, touchpoints,
verification) and `notes/2026-10-28-persona-axis-candidates.md` (the twenty
axes, the collision analysis, the enumeration rules).

## What we are building

At install time the operator answers four one-word questions. Mira merges the
four words into a short prose character — six sentences, second person,
describing what Mira is *like* — and that character rides along in every system
prompt from the first turn onward. The point is not capability. Mira is already
effective and reliable; the point is that talking to it should feel like talking
to someone.

## Why the existing Persona cannot just be extended

Mira already has a self-persona. `cns/services/persona_service.py` evaluates
Mira's behavior after each collapsed segment, files evidence, and every seven
activity-days revises a set of behavioral directives that a critic model must
approve. The machinery is good. It is pointed at the wrong thing.

That loop is a servo whose setpoint is the behavioral contract, so it can only
see deviation. A segment where Mira was perfectly compliant and completely
characterless produces zero signals, records `no_evidence`, logs nothing above
info, and reports healthy. **Dullness is the loop's fixed point, and the loop
reads dullness as success.** Two more locks point the same way: the refinement
prompt permits a change only when evidence requires "a specific behavioral
correction," so the only move available is *reduce deviation* — there is no
"more of that" in its vocabulary; and the critic rejects any directive
containing "personality labels," which is exactly what a character is made of.

Nothing is broken. The objective cannot produce company. So the instrument
changes: from *error against a contract* to *presence of a character*.

## The design that came out of that

**The character is frozen.** Written once, at install, from the four words.
Automatic refinement never touches it. It changes only when the operator
deliberately re-runs the matrix. Reasoning: what should deepen over months is
the relationship, not the person. Mira already has two lanes that evolve — Lora
learns who you are, the directives lane learns how to behave with you. The
character is the constant that makes both readable. A friend whose personality
shifts weekly is a stranger you have met several times.

**Evidence is still measured and still used — by the directives lane.** A
finding like "the deadpan landed, the exclamation point did not" becomes a
directive, not a new voice. The character is the setpoint; evidence aims the
performance at it.

**Storage reuses everything.** The character lives as a delimited
`<voice axes="...">` block inside the existing `persona_revisions.directives`
column, above the evidence-derived directives. No new table, no migration step,
no new trinket, no change to the prompt-slot layout — the existing
`PersonaTrinket` renders the column as-is. Append-only history, rollback, and
the preview-before-save manual flow come free, and the manual flow becomes the
re-roll path.

**Code protects the block, not the model.** Every writer that regenerates
`directives` — automatic refinement, manual preview, install seed — runs its
output through one splice function that re-attaches the stored voice
byte-identically. A model is never trusted to preserve a hundred words across a
rewrite. The manual flow needs this most: `create_preview` regenerates the whole
column, so an operator asking for one small behavioral tweak would otherwise get
their character rewritten as a side effect.

**The prose is checked by code, not by a critic.** The craft document's witness
list is greppable, so it becomes a battery run on every attempt: six sentences;
zero em and en dashes; zero `should`; zero `because`; at most two `rather than`;
zero curly braces; every attribute present and none before sentence five; second
person throughout; no imperative openers; no `{template}` tokens. Failures feed
back into the next attempt. Four tries, then no persona and a loud banner naming
what failed. No default personality is invented. Two checks are heuristics
rather than gates, and should not be described as gates: "no sentence opens with
a base-form verb" is a curated blocklist, and "the last word carries content" is
a function-word list. Four tries buys guaranteed *shape*, not guaranteed *soul*.

**Generation happens in `finalize.sh`**, immediately before the installer writes
`/opt/mira/systemone.env`, because that is the point where the chat endpoint,
model, and key are all in hand — the context-window resolver already calls the
endpoint from exactly there. Fatal on LLM failure, no fallback: valid
credentials are a precondition of a successful install. Interactive installs get
`[k]eep / [r]e-roll / [c]hange words`. Unattended YAML installs and containers
generate once and print, because there is nobody to prompt.

**The words live in Python only.** Bash renders its menus and validates the YAML
keys by calling a `describe_for_installer`-style entry point, never from a
retyped list. That is the existing embeddings pattern, and it is what stops the
interview, the validator, and the prompt from drifting apart.

**The plumbing keeps a future slow mode additive.** Five seams, all required by
the frozen build anyway: the voice as a structured value object with its
sentences as a tuple; the witness battery as one named function; the splice
guard as one function taking a parameter, since frozen splices six sentences and
slow would splice five and permit one replacement; `compose(words)` not being
install-specific; and the four words stored in the block header separate from
the prose. One `ACCEPTED-RESIDUAL` comment at the splice guard records the
restriction and names the seam. No `TODO`, no scatter.

## Where it stands

Design complete, nothing implemented. Verified against the tree rather than
memory: every file in the plan was last touched 2026-10-19 or earlier. A release
landed during the absence (`v2026.11.01-2.2.0`, browser reskin and a subcortical
fix) that touches none of this surface. Migration head is still `V0003` and this
feature needs no migration.

One loose end: `SKILL.md` sits untracked at the repo root, 242 lines, the
`writing-personas` craft document. It becomes
`config/prompts/persona_voice_system.txt`, adapted — frontmatter out, the
"Landing in MIRA" section out, the "seed a defective line" instruction out
because that one is the implementer's and becomes a probe — and the root copy
goes away. Root `AGENTS.md` carries no bullet for it, so no map edit is owed.

Verification will not be blocked: this box has `/opt/mira/app/venv/bin/python`
carrying the real dependencies and working Vault AppRole credentials at
`/opt/vault/role-id.txt` and `secret-id.txt`, so live probes run here.

## What is left, in order

1. ~~Pick four axes.~~ **DONE 2026-11-08, and not from the original twenty.** A
   three-lens enumeration produced 359 axes
   (`notes/2026-11-08-persona-axis-inventory.md`), which collapse into fifteen
   dimensions. Six of the fifteen were missing entirely from the twenty, and all
   six are about stakes rather than work output: appetite, fear, allegiance,
   repair, care, world-assumption. The twenty were enumerating what a behavioral
   contract cares about, because the contract was in front of us; the contract
   already guarantees competence, so the axes should all be about person.

   **Locked four: Appetite / Repair / Play / World-assumption**, asked as:

   1. What does your Mira want?
   2. What does it do when it is wrong?
   3. How is it funny?
   4. What does it assume about the world?

   Rationale: appetite is the most character-forming dimension in the inventory
   and had no version in the twenty; repair is the most diagnostic behavior in a
   text exchange, and the contract governs the procedure but not the affect; play
   is the largest joy lever and the one dimension the contract permits without
   specifying; world-assumption colors every sentence while touching no contract
   rule and is the most orthogonal to the other three. Accepted cost: none of the
   four is about work, so the character is all person and no workman, which is
   correct because a persona restating the contract duplicates and then drifts.

   Consequence for the generator prompt: the four axes do not share a part of
   speech. Appetite answers naturally as a noun (what it wants), the other three
   as adjectives. Sentence 6's scope phrases must therefore carry two shapes,
   `hungry for <noun>` and `<adjective> in your <domain>`, and the prompt has to
   say so rather than let the model invent the mapping per word.
2. **Enumerate ~30 words per axis**, then prune. Two rules constrain it. A word
   whose only enactment restates a contract procedure is out — this killed an
   earlier gloss of "Optimistic" as *reports bad news plainly, next move in the
   same breath*, because the contract already mandates saying it is rough before
   the fix; Optimistic survives only re-glossed as an appetite. And a word whose
   enactment would violate the contract is out outright rather than
   flaw-converted, because deception and sycophancy cannot be aimed at a safe
   surface: the surface they damage is the one the contract protects. Flaw
   conversion works on flaws of excess, not flaws of honesty.
3. **Set the default four** — the words used when an operator presses Enter and
   when a container passes nothing. The earlier proposal (Conspiratorial /
   Empirical / Sharp / Unsentimental) is **void**: it was chosen against the
   original axis set, none of whose four axes survived. New defaults get picked
   from the four locked axes after the word enumeration.
4. **Build in three commits**: install character; then character-aware
   evaluation, adding fidelity and incident vocabulary to
   `persona_evaluation_system.txt` flowing to directives; then slow mode
   someday, additive over the five seams.

## Re-roll at update time (requirement added 2026-11-08)

Operator requirement: `mira update` offers to redo the personality, and every
generation — fresh install or upgrade — is interactively re-rollable when the
output does not match what the operator wanted. The keep/re-roll/change loop
already covers the second half; the first half is new and has four consequences.

**1. One mechanism, not two.** The fresh-install path parks the generated voice
in an env var because no user row exists yet. At update time the row exists, so
the tempting second path is writing the database directly. Two paths for one
value is the convergent-path defect. Instead: the parked file carries a
**generation id**, the `<voice>` block header carries the id it was imported
from, and one compare-and-append function runs at both provisioning moments —
`_initialize_account` for a new account, session creation for an existing one.
Different id means append a revision; same or absent id means do nothing.

The id is what makes this safe beside the manual flow: a hand edit through
`persona/*` changes the block but not the env id, so a later reboot does not
clobber it. Without the id, every login would have to guess whether the env or
the database is newer.

**2. Do not patch `systemone.env`.** `finalize.sh` writes that file wholesale,
which is generation. `update.sh` cannot regenerate it, because it does not know
the values `finalize.sh` wrote from `CONFIG_*` (timezone, first name, context
window, injection-screen settings); it only preserves and restores the file. So
an update-side write would mean removing and re-appending three keys in an
existing file, which is string-patching structured data and carries the doctrine's
exact failure pair: a non-matching literal is a silent no-op, a matching one is a
fuse for the next edit. Park the voice in its own wholesale-written file,
`/opt/mira/persona.env`, sourced by the same three start paths that source
`systemone.env` — the systemd unit's `EnvironmentFile=`, `run.sh` under `set -a`,
and the container's s6 `mira/run`. Cost: one more file the start paths must name,
and the three-writer rule (`.env.example`, `deploy/.env.example`,
`init-mira.sh`) applies to the variable names in both files.

**3. Phase placement decides the rollback obligation.** `deploy/AGENTS.md`: a
step inserted before the service stops needs no undo; one inserted after needs an
entry in `rollback_install`. The personality phase writes only the parked file,
so placing it before the stop keeps `rollback_install` untouched. One accepted
loss to name: `update.sh` backs up the env file and restores it when a migrate
fails, so a rolled-back update discards a re-roll the operator just did. That is
consistent with the rollback and worth stating in the phase's notice rather than
engineering around.

**4. Whose personality.** The persona is per-user and the installer's notion of
"your Mira" is the operator's. Scope the update-time re-roll to the original
member account — `AuthService.db.get_original_member_account()`, the same
identity `create_local_session` pins to — rather than every account. A multi-user
install therefore re-rolls one persona; the others keep theirs. Open question
whether that should be an offer per account instead; single-mode is the default
install and is unambiguous.

**5. Source values.** The first voice is `source='baseline'`. A re-roll is
`source='user'`, because the operator chose it, and the revision history then
reads correctly: baseline at install, user at each redo. Both are already in the
CHECK constraint, so no schema change.

**6. Upgrades from before the feature.** An install with no voice block should be
offered one ("Mira has no personality yet; choose one now?") rather than only a
redo. Same code path, different prompt wording, and it is how every existing
install acquires the feature without a fresh install.

**Open problem the requirement creates: where the update-time call gets its
credentials.** `finalize.sh` has `CONFIG_CHAT_ENDPOINT`, `CONFIG_CHAT_MODEL`, and
`CONFIG_CHAT_API_KEY` in hand, which is why generation sits there. `update.sh`
runs no interview, so those variables do not exist; the live values are the
`primary` route in `model_configs` and the key in Vault. Two candidates:

- **(a) Raw HTTP both sides**, with a small resolver that reads endpoint and
  model from `model_configs` via psql and the key from Vault at update time.
  Keeps one generator and matches the existing install-time probe shape
  (`resolve_context_window`, `describe_for_installer` both bypass the app's LLM
  boundary deliberately). Cost: the update side hand-rolls credential acquisition
  that the app already has.
- **(b) App-side route resolution both sides**, running the generator through
  `clients/llm/` with `model_config='primary'` and the AppRole credentials from
  `/opt/vault/role-id.txt` and `secret-id.txt`. Doctrinally cleaner — LLM calls
  route by name, never by hardcoded endpoint — and `scripts/migrate.py` already
  establishes app-code CLIs invoked from `update.sh`. Cost: at fresh-install time
  the generator would run before `/opt/mira/systemone.env` exists, so app config
  loading would fall back to field defaults; needs checking that route resolution
  does not depend on anything the env file supplies.

Leaning (b) with (a) as the fallback if config loading turns out to depend on the
env file. Decide by reading `clients/llm/` route resolution before building, not
by preference.
