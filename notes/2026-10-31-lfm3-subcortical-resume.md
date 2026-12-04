# LFM3 subcortical investigation — paused 2026-10-31

## Current status

**Not solved; no deployment-ready fix.** The local code is an experiment. No changes were
committed, deployed into `/opt/mira/app`, or applied to the model services or live route rows.
No MIRA requests were sent to `:1993` in this investigation.

Read this file instead of inheriting the conclusions in
`notes/2026-10-30-lfm3-fast-route-handoff.md`. That older handoff contains incorrect conclusions
about its minimal-prompt outputs, thinking flags, and sampling experiments.

## User decisions and scope

- Finish the LFM issue before working on effort API/slash commands.
- Keep the work local to subcortical processing and its prompts. The user rejected changes to
  `llm_provider` and `types` as scope creep; all such changes, including both dialect changes,
  have been reverted.
- The user explicitly likes the structured tool-call direction (2026-10-31, 00:55). Keep that
  direction using the existing tool-call machinery; this does not authorize provider-boundary
  changes or imply that the current prototype is reliable.
- These are small quick-response models. Give them a mechanical transformation, not a long
  judgment rubric. Load `compression-discipline` and `subagent-orchestration` when resuming.
- Aim for useful retrieval overall, not perfect output on every acknowledgement. Poor retrieval
  for “ok” is acceptable. A parser exception that aborts the turn is a different consequence.
- Never message the live MIRA service on `:1993`. Direct model inference on
  `192.168.1.9:3091` is allowed. Do not restart services without asking.

## What was established

### The MIRA response path has concrete defects

The original `SubcorticalLayer.generate()` ran XML through
`json_repair.repair_json(..., return_objects=False, skip_json_loads=True)` before parsing it.
A replay using the real installed library transformed
`/tmp/lfm-capture/A_react.think.response.txt` from 23,788 characters into a 219-character JSON
array without a query-expansion tag. The real parser then raised. Other replies were rewritten
arbitrarily. JSON repair is not an XML repair mechanism.

The original parser also selected the first matching XML tags. In the saved replies, that match
could be a copied format example or a fragment inside reasoning. It did not identify an actual
final analysis. Selecting the last match was not reliably correct either.

A fresh original-prompt control, correct `repeat_penalty=1.1`, temperature .1, seed 42, hit the
4,096-token limit and returned the placeholder `phrase1; phrase2; phrase3` through the original
parser. Saved as `/tmp/lfm-diagnosis/old_old_t01.*`.

### The server and checkpoint are not what the old handoff claimed

- The served model file's SHA-256 is
  `8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6`.
  It exactly matches LiquidAI's official `LFM3-1.7B-GGUF/LFM3-1.7B-Q8_0.gguf` LFS hash.
  Do not infer a separate “IF” variant or a mistaken base-model download from the metadata's
  `general.base_model` ancestry field.
- `/props` reports build `b1-8642541`, Q8_0, four 65,536-token slots, and reasoning format `none`.
- Temperature .1, top_k 50, and repeat_penalty 1.1 are already loaded from GGUF metadata even
  though the unit does not specify them. MIRA's default request temperature is 1.0 and overrides
  the server default; the experimental local subcortical call explicitly uses .1.
- The request parameter is `repeat_penalty`. Earlier probes used `repetition_penalty`, which is
  ignored. Their differences do not prove a repetition-penalty effect.
- `enable_thinking=false` does reach the chat template. Live `/apply-template` controls render
  `<think></think>` for false and `<think>` for true. `auto`/`deepseek` reasoning parsing removes
  exposed think markup but does not fix the original prompt's looping.
- Deterministic cache-on/off controls did not establish a runtime cache defect. All exact-copy
  CURRENT controls were wrong on the long input. Do not claim caching caused the problem.

Server research: `/tmp/lfm-diagnosis/server-report.md` and its source/rendering artifacts.
LiquidAI's model card explicitly warns that thinking-off behavior can be inconsistent.

### Structured output is promising, but not yet finished

Existing MIRA native tool-call support can return the three retrieval fields without any new
provider API. Early prototypes produced 30/30 schema-valid calls through real OpenAIDialect and
LLMLifecycle, but semantic quality was uneven. Shorter wording alone did not fix it.

An independently researched single example improved one long-input result. The local patch
then added a schema-generated example through MIRA's real tool-message helper. Wider execution
showed example contamination: invented example IDs, borrowed fundraiser details, and old-topic
carryover. Do not present one good few-shot result as a reliable fix.

The final full-path experiment before reverting scope creep ran 16 LFM cases and four GLM
regression cases through the real `SubcorticalLayer.generate()` and LLMProvider. Fourteen LFM
cases and all four GLM cases parsed. LFM failed on hostile instructions (empty query) and an “ok”
turn (no completed call). Some other outputs retained unrelated passages or followed the old
topic. That experiment included the now-reverted forced-call API, so it does **not** verify the
remaining working-tree revision.

Successful LFM full-path calls in that run took approximately .3–.5 seconds. The native-output
approach can be fast; throughput is not the current blocker.

Full-path evidence: `/tmp/lfm-diagnosis/full_generate_probe.py`, `full_generate.results.json`,
`full_generate.debug_records.json`, and `full_lfm_*.prompt.txt`.
The probe used real Vault credentials, Postgres, Valkey, a throwaway DB user, real user-preference
reads, real prompt building, and debug-log write/read. The DB row, Valkey preference key, and
user data directory were removed and their absence asserted. It changed the route cache only
inside its own subprocess, never live route rows.

## Remaining working-tree changes

- `cns/services/subcortical.py`: experimental Pydantic analysis schema, native metadata-call
  parsing instead of XML/JSON repair, per-call allowed-memory-ID schema, one generated
  demonstration, explicit .1 temperature and no-thinking request, and matching warmup shaping.
  The parser rejects incomplete, missing, multiple, invalid, or unknown-ID calls.
- `config/prompts/subcortical_system.txt`: short mechanical CURRENT/RECENT/PASSAGES instructions.
- `config/prompts/subcortical_user.txt`: three input blocks without decorative separators or
  `/nothink`.
- `cns/services/orchestrator.py`: eight lines removed to disconnect automatic subcortical effort
  selection. Existing static primary route effort and explicit manual override remain. No effort
  API or slash-command implementation was added.

`git diff --exit-code` confirmed that `clients/llm_provider.py`, `clients/llm/types.py`,
`clients/llm/dialects/openai_chat_base.py`, and `clients/llm/dialects/anthropic.py` have no remaining
changes. Their `require_tool_call` experiment is gone, including its subcortical call-site kwargs.

The remaining Python files compile and pass pyflakes after that revert. The remaining exact
revision has not been live-probed. Maps/config descriptions still mention complexity assessment;
update those only with the final accepted implementation. No permanent probe was registered.
Unrelated browser work and pre-existing untracked files were not touched.

## Instrument corrections

- Synthetic RECENT data must contain a completed user/assistant pair. The real formatter omits an
  unpaired user message; expecting it to resolve a pronoun is an invalid probe expectation.
- MIRA's ToolCall fields are `tool_name` and `input`, not `name` and `arguments`.
- OpenAIDialect's response parser is `_parse_response`, not `_parse_result`.
- Some stored probe summaries reflect these instrument failures, not model failures. Use raw
  request/response artifacts and the corrected full-path run.
- The old minimal-prompt “success” repeated the user question, misclassified complexity, and
  added an answer; its short-turn counterpart had no query-expansion tag.

## Resume plan

1. Review the four remaining source/prompt diffs before continuing. Decide which experimental
   pieces to keep; do not broaden the LLM boundary or assume the current prototype is accepted.
2. Keep the structured tool-call direction with one compact mechanical transformation. Evaluate it against a
   bounded set of ordinary concrete requests, topic switches, pronouns, and relevant/irrelevant
   passages. Assess retrieval usefulness separately from parsing. Do not optimize every “ok.”
3. Re-run the real generate path with corrected inputs against LFM3 and a small GLM regression
   sample. A fix must stop malformed model output from masquerading as an analysis, and must not
   claim reliability from schema validity alone.
4. Once the LFM repair works, complete its map/probe obligations and report the exact execution
   evidence. Only then resume the manually set effort API/slash-command task.

## Flush block

- Queue: LFM investigation/repair incomplete; effort interface work deferred.
- In-flight agents: none. Both research agents finished and their results were harvested.
- Agent reports: `/tmp/lfm-diagnosis/server-report.md` and `blind-frame-report.md`.
- No commit, deployment, live route mutation, or service restart pending approval.
- Next action: read this handoff and inspect the four remaining diffs.
