# Memory lifecycle redesign — scratchpad

Running log of the design session. **Append-only.** Later entries may contradict or
overrule earlier ones — that is the point. Overruled entries are marked
`[OVERRULED by <date/entry>]`, never deleted or edited to match new understanding.

Companion to `notes/2026-12-04-memory-lifecycle-checkpoint.md` (what it looks like
today). This file is what we're doing about it.

---

## 2026-12-04 — backfilled from the opening session

### How this started

Taylor asked about "the three word memory links." They are the **extraction bonds**:
a three-word descriptor the extraction model attaches to `related_memory_ids` when a
new memory extends/updates an existing memory referenced via
`<meta><references_memory id="...">` (`config/prompts/memory_extraction_system.txt`,
same in the two qwen variants). Example from the prompt: `"annoyance became comfort"`.

### The bond's path through the code

Extraction emits `related_memory_ids: [{id, bond}]` →
`memory_processor._validate_extracted_memory` keeps well-formed entries, drops the
rest with a warning → `execution_strategy._build_candidate_hints` merges them as
`discovery_signal: "extraction"` hints alongside the deterministic axes →
`memory_curator_agent._build_integration_message` renders the bond on the hint line
(`bond: "..."`) → `memory_curator_integration.txt` tells the curator to pass it as the
`bond` argument to `link_memories` → `memory_tool._link_memories` stores it as
`extraction_bond` on the `MemoryLink` → `db_access.create_links` writes it into both
the outbound and inbound JSONB entries → `LinkingService.traverse_related` returns it
→ `memory_tool` search carries it in `link_metadata` → the proactive trinket renders
`Also: <text> (<type>, <id> — <bond>)`.

**The gap:** `proactive.py` builds `link_metadata` with `link_type`, `reasoning`,
`depth`, `linked_from_id` — and **no `bond`**. The trinket's bond rendering is dead
code on the normal surfacing path. Only `memory_tool` search carries the bond
through.

### Typed traversal — what exists

`VALID_RELATIONSHIP_TYPES` (`lt_memory/models.py:29`): corroborates, conflicts,
supersedes, refines, precedes, contextualizes, exemplifies, plus `null`.
`traverse_related` is type-agnostic — it walks all outbound links to depth 3 and
reports the type; types are used for scoring and display, never for filtering what to
walk. The curator picks one type per link; the integration prompt says LINK only when
"the relationship has a precise type," and "if none fits cleanly… leave the new memory
standing alone" — the closed vocabulary is a sparsity forcing-function.

### What types contribute to scoring

Two places, both narrow:

1. **Primary ranking** — only `supersedes` matters: inbound supersedes link →
   `effective_score × 0.3` (`proactive.py:326`, `SUPERSEDES_PENALTY_MULTIPLIER`).
   Everything else is invisible to primary ranking.
2. **Linked-passenger selection** — `_rerank_with_links`:
   `final = type_weight × inherited_importance`, where
   `inherited = 0.7 × linked + 0.3 × primary`. Weights: conflicts 1.0,
   corroborates 0.9, supersedes 0.9, refines 0.8, exemplifies 0.75, precedes 0.7,
   contextualizes 0.7, shares_entity 0.4, default 0.5. Picks ≤2 passengers per
   primary (`MAX_LINKED_PER_PRIMARY = 2`). Linked memories never become primaries.

Bonds contribute **zero** to scoring.

### Live-store evidence (local `mira_service`, superuser `taylut`, 2026-12-04)

Note: the 192.168.1.9 instance's SSH is denied (publickey) as of tonight; the local
`mira_service` on this machine is the populated store (2,605 memories). Query with
`/opt/homebrew/opt/postgresql@17/bin/psql -d mira_service`.

- 2,605 memories total; 171 archived; 2,434 active.
- 1,558 outbound links. Type distribution: contextualizes 553, refines 249,
  exemplifies 223, precedes 124, corroborates 123, supports 87 (legacy),
  supersedes 85, extraction_ref 70 (legacy), conflicts 44.
- 405 links (26%) carry a bond; 352 of those are exactly three words (36 are two,
  16 are four, 1 is five). Bonds are mostly unique; top repeats are 2–3×.
- Bonds by month: Feb 27/27, Mar 447/290, Apr 225/64, May 344/12, Jun 278/0,
  Jul 50/7, Oct 87/3, Nov 98/2, Dec 2/0. Since the curator took over (July 2026),
  exactly 5 bonds total. The bond is a fossil of the extraction-time era.
- `extraction_ref` (70, all with bonds, `reasoning` = bond verbatim) is the ablated
  extraction-time link path (`cfb7774`, 2026-07-07). `supports` (87, 67 with bonds,
  last used 2026-03) predates the current type set. Neither is in
  `VALID_RELATIONSHIP_TYPES` today.
- Bonds concentrate on the soft types: refines 81/249 (33%), contextualizes
  123/553 (22%); conflicts 1/44, supersedes 3/85.
- 63 active memories carry an inbound supersedes link; **zero are archived**.
  Importance: two high (0.811 voice-block, 0.761 recovery-skill), one 0.370
  (Patterson tax-extension, 47 accesses), one 0.276, the rest ≤ 0.25 clustered
  0.12–0.18. For ~59 of 63 the penalty is redundant; for a handful it is decisive.
- Supersedes feed rate: 6 in the last five months (Jul 1, Oct 4, Nov 1); 79 of 85
  came Mar–Jun 2026.
- 21 memories ever carried `expires_at`; all 21 expired. October 2026 saw 125 of the
  171 total archives (the floor-trigger/curator wave); Nov 22, Dec 2.
- **Zero** active memories are below 0.1 (the surfacing floor), below 0.05, or at the
  0.001 auto-archive threshold. 1,973 of 2,434 (81%) sit below 0.25; 461 ≥ 0.25;
  213 ≥ 0.5. The sigmoid floor (~0.119) makes the auto-archive unreachable; only
  `value_score` decays — mention/entity/hub terms accumulate forever.
- `scoring_formula.sql` history: `0e55e6c` (2025-10-31) two terms (value + hub),
  recency half-life 33 days → `e2b47c2` (2025-11-25) 5-day expiration trailoff →
  `2619940` (2025-11-26) entity_hub_score → `273d415` (2025-12-18) mention_score
  ("strongest signal") + newness_boost (+2.0, 60 days) + recency half-life doubled
  to 67 days → `63f6d74` (2025-12-19) newness window 60 → 15 days → `beb482d`
  (2026-12-04) entity links JSONB → junction table, no formula change. Sigmoid
  center never moved off 2.0; the "new memories start at ~0.5" header comment has
  been false since 2025-12-18.

### Taylor's stated positions (2026-12-04)

- The three-word bonds are meaningful — a messy but nuanced graph expression.
- **The sprawl is part of the design.** Bonds between two memories are themselves
  small pieces of knowledge. Don't normalize, cluster, or registry the vocabulary.
- "Importance has really taken a backseat over time" — visible in the formula's git
  history (above).
- **Decay is the north star.** Systems that do not prune their memory graph devolve
  into noise. MIRA's memory is modeled on humans; forgetting is crucial.
- **Clockwork = unattended and self-sustaining, not deterministic-only.** The test
  for keeping a non-deterministic part is whether it **compounds**. The exemplar:
  the floor trigger surfaces silt at the bottom of the graph and the curator folds
  it into existing memories — a self-feeding improvement crude link-traversal RAG
  cannot do. Silt-folding densifies the store; ranking never does.
- Forgetting should be describable as a **graph property**.
- "This clock has been adrift without a breeze & rudder for a long time."
- Neurobiology aside (2026-12-04): forgetting is active (Rac1 pathway), happens
  offline in a global downscale (synaptic homeostasis hypothesis, sleep), is driven
  by cue competition (retrieval-induced forgetting; vlPFC top-down inhibition),
  reopens memories to rewrite on every retrieval (reconsolidation), is accelerated
  by neurogenesis, and is selective for weak/unreinforced/uncued traces. MIRA has
  consolidation (segment collapse) and reinforcement (access/mention), gestures at
  interference (supersedes), and fakes decay (sigmoid floor). No active machinery,
  no cue competition, no reconsolidation, no global downscale.

### Scope decision (questionnaire, 2026-12-04)

**Full memory lifecycle** — birth (extraction → curator integration), life
(surfacing, reinforcement, decay), death (decay to zero → archive, floor trigger,
consolidation), and the link model (bonds, fixed list, supersedes) — worked through
as one holistic design, not piecemeal.

### Parked

- **Supersedes as a one-time demotion kick against a pointer memory.** Parked
  2026-12-04 because `importance_score` is recomputed from `scoring_formula.sql` on
  every access and in both sweeps — a one-time write into the score gets stomped.
  Two shapes identified, neither chosen:
  - **A.** A `superseded` marker inside the formula (e.g. `superseded_by` column +
    one more factor in `scoring_formula.sql`). Survives recomputes; permanent, not
    one-time; removes the per-turn Python inbound-link inspection.
  - **B.** Overload `expires_at` — superseding sets `expires_at = now` on the
    target; the formula's existing 5-day trailoff → hard zero → bulk-sweep archive
    does the rest. Genuinely one-time, zero new mechanism, but aggressive and
    automatic (archived within days), and conflates "expired" with "superseded".
  - Open sub-question: what Taylor means by "pointer memory" (the superseded memory
    as a pointer to its replacement, or the superseding memory as the pointer).
    Unanswered.
  - Irony noted: the supersedes link itself feeds the target's hub score
    (+0.04/inbound link), slightly boosting the memory it buries.

### Open questions carried into the redesign

1. Where to enter the design — the decay transform, the link model, or the overall
   shape first. (Raised 2026-12-04; unanswered.)
2. Keep a single supersedes flag while jettisoning the other six types, or lose the
   0.3× demotion entirely? (Raised 2026-12-04; unanswered.)
3. "Displaying how memories interconnect" — one hop (the current `Also:` line,
   bond-first) or the traversal tree (A —bond→ B —bond→ C)? (Unanswered.)
4. Backfill bonds onto the 1,153 bond-less legacy links (one-time LLM pass over
   `reasoning`), or let them render bare? (Unanswered; leaning bare.)
5. If decay works, should death route dying memories to the curator for folding
   *before* archive — forgetting as digestion, not just pruning? (Proposed by the
   assistant 2026-12-04; Taylor has not reacted yet.)
6. Where should decay live — formula (can't, as built), curator judgment (does,
   expensively), or the graph itself (prune what never traverses — no such mechanism
   exists)? (Unanswered.)

### Known gaps to carry into the redesign

- `proactive.py` drops `bond` from `link_metadata` → trinket's bond rendering is
  dead on the surfacing path.
- Bonds nearly extinct (5 in 5 months); the fixed type list is near-dead weight
  (only supersedes has teeth).
- Sigmoid floor makes auto-archive unreachable; only `value_score` decays.
- Two newness mechanisms (formula `newness_boost` + `_merge_memory_pools` debut
  boost).
- `pinned_short_ids` unwired end-to-end; `apply_pin_boost` dead.
- A memory born below the archive floor is invisible to both sweeps — never
  recalculates, never archives, floor-eligible from birth.
- `extraction_ref` and `supports` legacy types persist in the store; current code
  would reject both.

### Decisions made 2026-12-04

- Scope = full memory lifecycle (questionnaire answer 3).
- Checkpoint written in-chat, saved as
  `notes/2026-12-04-memory-lifecycle-checkpoint.md`.
- This scratchpad created; backfilled same night.
- Durable memory updated with the north star, the clockwork/compounding principle,
  the bond-as-knowledge lens, and the measured evidence.
- Inventory sub-filtered to design-relevant parts only (vector_ops, hybrid_search,
  hub_discovery, orchestrator, entity_merge, global_store explicitly out of scope).

---

## 2026-12-05

(tomorrow's entries go here)
