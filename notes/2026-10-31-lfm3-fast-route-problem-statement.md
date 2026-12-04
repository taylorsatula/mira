# Problem statement — LFM3-1.7B as the `fast` model for subcortical analysis

Written 2026-10-31. This states the problem, its binding constraints, and the conditions under
which it counts as solved. It does not choose an implementation. Every factual claim carries the
artifact or command that produced it; anything unverified says so in place.

## 1. The problem

MIRA's turn opens with a subcortical call on the `fast` route: one request that returns the
retrieval query for the turn, the proper names to look up, and which previously surfaced memories
to keep. Today that contract is expressed as XML the caller searches for, and the search is the
failure. Pointing `fast` at LFM3-1.7B exposes it: turns fail, and the failures are not always loud.

The goal is `fast` served by LFM3-1.7B (llama.cpp on `192.168.1.9:3091`, alias
`LFM3-1.7B executor`) returning its report as **one structured tool call** whose fields the caller
consumes directly — no XML search, no repair heuristic.

### 1.1 What breaks today, with evidence

| Mechanism | Evidence |
|---|---|
| The response is passed through `json_repair.repair_json(..., return_objects=False, skip_json_loads=True)` before parsing. | `cns/services/subcortical.py:generate`. Replaying the real installed `json-repair` 0.64.0 over `/tmp/lfm-capture/A_react.think.response.txt` turned 23,788 chars into a 219-char JSON array containing no query-expansion tag; the real parser then raised. |
| The parser takes the **first** matching `<query_expansion>` tag. | `subcortical.py:_parse_response` (pre-change). In 3 of 7 saved captures the first match was the format example's placeholder `phrase1; phrase2; phrase3`; "last match" was wrong on 2 of 7. |
| The original prompt shape drives long, self-restating output. | `/tmp/lfm-diagnosis/old_old_t01.*`: correct sampling, temp .1, seed 42, `fast` ceiling 4096 → hit the token limit at 17,379 chars and the parser returned the placeholder. |
| A failed subcortical call aborts the whole turn. | `orchestrator.process_message` → `_surface_memories`; the RuntimeError propagates. Observed live 2026-10-30 00:03:58 in `/opt/mira/logs/mira-launchd.log`. |

The consequence to design against: **a wrong retrieval query is worse than a loud failure, and a
loud failure costs the turn.** Both halves are real; the resolution is a decision, not a default.

## 2. Binding constraints

1. **Scope is subcortical and its prompts.** The change may touch `cns/services/subcortical.py`,
   `config/prompts/subcortical_system.txt`, `config/prompts/subcortical_user.txt`, and the small
   effort disconnect in `cns/services/orchestrator.py`. Changes to `clients/llm_provider.py`,
   `clients/llm/types.py`, or any dialect are **out of scope** (declined 2026-10-31 as scope creep;
   git confirms those files are currently clean).
2. **Nothing may force the tool call.** With constraint 1 there is no `tool_choice`, no
   `parallel_tool_calls`, no per-request JSON schema or grammar. `generate_response` exposes
   `tools=[ToolDefinition]` and nothing else. The model must *choose* to call. Whatever makes it
   choose is prompt and message shape, not transport.
3. **No server change is required, and none is assumed.** `/props` reports build `b1-8642541`, four
   65,536-token slots, `reasoning_format: none`. Temperature .1, top_k 50 and repeat_penalty 1.1
   are already loaded from GGUF metadata; the served file's SHA-256
   `8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6` matches LiquidAI's official
   Q8_0. `enable_thinking=false` does reach the template (live `/apply-template`: false renders
   ` thinking</think>`, true renders `<<think>`). A service-unit change is permitted only if a
   later probe shows it is needed, and only with the user's agreement.
4. **The call's own sampling must be explicit.** `config.api.temperature` defaults to `1.0` and
   overrides the server's metadata default, so subcortical must pass `temperature=0.1`
   (Liquid's card: temperature .1, top_k 50, repetition_penalty 1.1 — the request key is
   `repeat_penalty`; `repetition_penalty` is silently ignored).
5. **The subcortical call must not deliberate.** Pass `effort="none"`. Note it reaches
   llama-server as `reasoning_effort: "none"`, which that server ignores; thinking-off is the
   unit's template kwarg. This is a documentation fact, not a mechanism to rely on.
6. **Primary thinking effort is static.** Subcortical must not choose it. The primary route's
   configured `effort` and the existing explicit override are the only sources.
7. **Operating rules.** Never message the live instance on `:1993`. Direct inference on `:3091`
   and `:3090` is allowed. Do not restart services without asking. Every claim carries its run.

## 3. Required behaviour

### 3.1 The report

One tool call named `record_subcortical_analysis`, with exactly these arguments:

- `query_expansion` — non-empty; current turn's topic first with pronouns resolved, followed by
  related concrete search phrases. Search terms, not an answer and not an instruction.
- `entities` — specific named people, organizations, products, events, places relevant to that
  topic. May be empty. General categories and names from unrelated history are not entities.
- `pinned_memory_ids` — a subset of the `mem_` IDs supplied in this call. May be empty. A retained
  ID that was not supplied is never acceptable, and should be structurally impossible rather than
  policed after the fact.

### 3.2 The failure contract — a decision the implementer must make explicitly

Three observed outcomes must each have a defined disposition:

1. No call was made (the model answered in prose) — measured: `long_original_ok` ended
   `stop_reason=end_turn` with no call.
2. A call was made with fields the parser rejects (empty expansion, an ID outside the supplied
   set, malformed arguments) — measured: the `hostile` cases.
3. The call was truncated at the token ceiling — measured on the old XML shape, not yet on the
   tool-call shape at 4096.

The statement of the problem requires that outcome 1 and 3 not present as an empty or plausible
query, and that outcome 2 never reach retrieval. Whether the turn then fails, or proceeds with
`previous_memories` retained and no fresh search, is an open decision (see §6) whose cost must be
named either way.

### 3.3 Retrieval quality, held holistically

Perfect output on "ok" and "sounds good" is not required; poor retrieval on one acknowledgement
costs one turn. What is required is that ordinary substantive turns retrieve on topic. The
distinction matters because schema validity and topic correctness have already diverged in
measurement: in one full-path run LFM produced a valid call whose `query_expansion` described an
unrelated earlier conversation.

## 4. Acceptance conditions

The problem is solved when all of the following hold, measured through
`SubcorticalLayer.generate()` and the real `LLMProvider` — not by driving the dialect directly.

1. **Format**: 100% of a defined case set produces exactly one parseable call. A case set of at
   least 12 cases covering: an ordinary concrete question; a pronoun resolved from recent history;
   a topic switch away from a long unrelated thread; a retained-passage positive control; a
   retained-passage negative control (same domain, wrong topic); a greeting; an acknowledgement; a
   status sign-off; a hostile "ignore your instructions" turn; text containing literal tags; a
   quoted string with backslashes; non-ASCII names.
2. **Retention correctness**: both passage controls correct in 100% of runs. The positive must be
   retained, the negative dropped. Schema validity does not cover this and has already passed while
   retention was wrong.
3. **Topic isolation**: on the topic-switch case, `query_expansion` contains no phrase drawn from
   the previous topic. Measured failure exists on the current prototype (`old_topic` cases).
4. **No fabricated identifiers**: structurally impossible, or refused before retrieval.
5. **No regression on the incumbent**: the same cases on `glm-5.3-flash` still parse and still
   retain correctly. GLM previously failed one retention case with a different prompt shape, so
   this is a real check, not a formality.
6. **Latency**: each subcortical call's share of the turn is stated. Observed 0.28–0.52 s for
   accepted tool-call outputs; the old XML shape cost 5.6–30 s and is not acceptable.
7. **Token ceiling**: `fast.max_tokens` covers the measured maximum accepted output with margin, or
   the reason it cannot is stated. Accepted tool-call outputs measured 38–100 completion tokens;
   the old shape needed 6,166–33,317 characters.
8. **Real infrastructure and cleanup**: throwaway user with a real DB row, Vault credentials, real
   preference reads, the debug record written and read back, and residue asserted absent — the
   shape already proven by `/tmp/lfm-diagnosis/full_generate_probe.py`.
9. **Reproducible accounting**: the probe, its requests, raw responses, and per-case verdicts are on
   disk and re-runnable.

## 5. What is already established (do not re-derive)

- A tool-call report parses where the XML path did not: 30/30 schema-valid calls through the real
  dialect, and 14/16 LFM cases plus 4/4 GLM cases through the real `generate()` path in one run.
  That run included an API change since reverted, so it verifies the direction, not the current tree.
- Fields can be constrained per call from values already in hand (`pinned_memory_ids` as an enum of
  the supplied IDs, or capped at zero when nothing was supplied), which removes fabricated IDs at
  the schema boundary.
- A demonstration in history is what gets the model to call the tool at all; shorter prose
  instructions did not. The same demonstration also contaminates: invented example IDs leaked into
  real answers, and an example topic's details appeared in an unrelated turn.
- Deterministic cache-on/off controls found no runtime defect. Exact-copy controls were wrong on the
  long input for reasons not established; do not attribute this to caching.

## 6. Open questions the implementation must settle, with evidence

1. **Demonstration placement and form**: system prompt versus a synthetic assistant-call plus tool
   result in `messages`; one example versus one per field; whether it must be topically inert.
   Contamination is measured; the fix is not.
2. **Failure disposition**: raise and lose the turn, versus degrade to retained-memories-only. The
   cost of each must be stated before choosing.
3. **Whether per-call schema constraints are enough** to keep the model's choice inside the supplied
   ID set, or whether the prompt needs its own instruction.
4. **Whether the current `fast.max_tokens` (4096) remains the right ceiling** for this route once
   the shape is settled.
5. **Whether `fast` staying on `glm-5.3-flash` is acceptable as the resting state** while this work
   is unfinished. It currently is the live route.

## 7. Out of scope

Effort selection via API or slash command; the `assessment`, `batch`, and `other` routes; any other
pipeline's prompts; provider-boundary or dialect changes; model server or GPU configuration unless
§2.3 is invoked with agreement.

## 8. Artifacts

- `/tmp/lfm-diagnosis/full_generate_probe.py` — the real-path probe, its results and debug records.
- `/tmp/lfm-diagnosis/full_lfm_*.prompt.txt` — the exact prompts the probe built.
- `/tmp/lfm-diagnosis/server-report.md` — template and reasoning-format findings.
- `/tmp/lfm-diagnosis/blind-frame-report.md` — independent framing evaluation.
- `/tmp/lfm-capture/` — the original XML captures the parser failures were derived from.
- `notes/2026-10-31-lfm3-subcortical-resume.md` — working-tree state and the corrections ledger.
