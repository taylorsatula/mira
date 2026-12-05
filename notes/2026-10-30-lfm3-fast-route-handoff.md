# Handoff — LFM3-1.7B on the `fast` route

Written 2026-10-30 before a context compaction. This document reports what is wrong and what has
been measured. It deliberately contains no proposed fixes.

## Standing rules for the next context

- **Do not send chats/turns to the live Mira instance** (`127.0.0.1:1993` chat or WS). Probing the
  model servers on `192.168.1.9:3090` / `:3091` directly is fine and has been the method throughout.
- Do not restart live services on either machine without asking.
- Every claim carries the run that produced it, or is labeled unverified. Two earlier verdicts in
  that session were wrong for exactly this reason (see "Corrections" below).
- Host access: `sshpass -p 4231 ssh admin@192.168.1.9`; sudo password on both machines is `4231`.

## Where things live

| Thing | Location |
|---|---|
| Mac Mira instance (live) | `/opt/mira/app` — its own git repo, `v2026.10.20-2.1.1`; launchd `com.mira.app`; log `/opt/mira/logs/mira-launchd.log`; restart `launchctl kickstart -k gui/$(id -u)/com.mira.app` |
| Mac DB | `mira_service` on `localhost:5432`, role `taylut`; psql at `/opt/homebrew/opt/libpq/bin/psql` (no `postgres` role exists here) |
| Dev checkout | `/Users/taylut/Programming/GitHub/mira` — `v2026.10.21-2.1.2`, dirty (`ui/browser` → `ui/browser.oldref` renames staged, unrelated to this work) |
| Host model servers | `llama-orcarouter.service` (3090), `llama-lfm3-exec.service` (3091). Those are the only two llama units left after a cleanup |
| Host unit archive | `/home/admin/backups/systemd-llama-cleanup-20261029-0003/units.tar.gz` |
| Probe artifacts | `/tmp/lfm-capture/` — prompts, raw model responses, probe scripts, `results.json`, `probe2.json` |

Current route state on the Mac instance (verified by `select`): `primary` = `orcarouter Qwen3.8 27B
Uncensored Q5_K_M` at `http://192.168.1.9:3090/v1/chat/completions`, effort `high`, 16000 tokens,
`api_key_name` `''`; `fast` = `glm-5.3-flash` at Lunaroute, `subcortical_key`, effort `none`, 4096
tokens. The 192.168.1.9 instance was reverted to its original Lunaroute rows and restarted; its boot
gate confirms them.

## What is wrong

`fast` cannot be pointed at LFM3-1.7B without every chat turn failing. The subcortical query-expansion
call is what breaks.

1. **The parser takes the wrong match.** `cns/services/subcortical.py:469` uses
   `re.search(r'<query_expansion>(.*?)</query_expansion>')`, i.e. first match. The system prompt
   `config/prompts/subcortical_system.txt` contains the literal placeholder
   `<query_expansion>phrase1; phrase2; phrase3</query_expansion>` inside its `<output_format><![CDATA[...]]>`
   example — the only occurrence of the string `phrase1` in the entire deployed tree. LFM3 restates
   its instructions while working, so that placeholder is often the first match, and
   `_parse_response` either returns `"phrase1; phrase2; phrase3"` as the retrieval query or raises
   `RuntimeError: Failed to extract query expansion from response - no <query_expansion> tag found`.
   Observed live: the 2026-10-30 00:03:58 WS turn failure in
   `/opt/mira/logs/mira-launchd.log` was exactly this `RuntimeError`.
2. **`fast` max_tokens=4096 is below what this model emits** in the production prompt shape.
   Measured replies at 8192 cap: 6,166 – 33,317 characters.
3. **The model is not terse on this prompt.** It writes 7 – 57 `<analysis>` blocks and 1 – 19
   `<query_expansion>` blocks per call, then lands a usable answer at or near the end. Per-call wall
   time measured: 5.6 s – 30.0 s. A mechanical extraction of this size should not cost that.
4. **`llama-lfm3-exec.service` pins no sampling parameters** (`systemctl cat`), while Liquid's model
   card specifies `temperature=0.1, top_k=50, repetition_penalty=1.1`. Every measurement below that
   did not pass those explicitly was therefore running llama.cpp defaults, which were never read off
   the server — see Corrections.
5. **Reasoning-flag state is unresolved.** The unit passes `--chat-template-kwargs
   '{"enable_thinking":false}'` and `--reasoning-format none`. Liquid's docs say
   `enable_thinking=False` is the documented non-reasoning switch and that it prefills an empty
   thinking trace. Both the on and off captures begin with ``, and in the on case the model emits
   `**then** reasons in plain content anyway:
   - `p6_thinking_off.out.txt` first 60 chars: `<analysis>\nEntities: MIRA…`
   - `p6_thinking_on.out.txt` first 60 chars: `We need to execute the four-step IR process…`
   `reasoning_content` came back empty in both, which is consistent with `--reasoning-format none`
   putting everything in `content`. Whether the flag is reaching the template is not established.

## What has been measured

Inputs were reconstructed from real rows, not invented: continuum
`6dc35717-a1f5-4d11-8cc0-d7d2b52cafaa`, last 3 message pairs, and the 6 highest-importance memories,
formatted by mirroring `_format_recent_turns` / `_format_previous_memories` exactly
(`<turn speaker=… time=…>`, `mem_XXXXXXXX [●●●○○] - text`, 15-word passage truncation, newline
collapse). Resulting production prompt: 6,306 characters.

| Probe | Settings | Output | Verdict |
|---|---|---|---|
| C_technical, mt 4096 | default sampling, thinking off | 8,497 ch, 6 blocks, `stop` | first match = placeholder |
| C_technical, mt 8192 | temp .1, top_k 20, rep 1.0 | 20,907 ch, 22 blocks | first match = placeholder; last match is a real expansion |
| A_react ("ok"), mt 8192 | same | 33,074 ch, 25 blocks, `length` | last match is garbage prose; never converged |
| A/B/C, mt 8192 | `enable_thinking=true` | 13,357 / 15,453 / 23,788 ch | A's expansion content is fabricated ("My network is spotty and I'm ending the session") |
| 5 fresh messages | temp .1, top_k 20, rep 1.0, mt 8192 | 6,166 – 27,160 ch; 5.6 – 24.4 s | **all five extractions correct** |
| C_technical | docs params (temp .1, top_k 50, rep 1.1) | 11,768 ch, 15 blocks, 11.2 s | shorter than 20,907; still verbose |
| C_technical | docs params + top_p .95 | 12,513 ch, 13 blocks, 10.7 s | same order |
| C_technical | temp .1, rep 1.1 only (top_k 20) | 30,785 ch, 35 blocks, 27.8 s | worst of these |
| B_followup | newlines restored vs collapsed | 27,094 vs 20,555 ch | **multiline is worse** |
| B_followup, minimal system prompt | same 6,306-ch user prompt, 1,068-ch system prompt | **1,068 ch, `stop`, correct block in one pass** | long output is prompt-induced, not model-induced |
| same, minimal prompt + short turn | — | 337 ch | same |

Extraction-rule check across all 7 captures with a tag: `first` returned the placeholder on 3 of 7;
`last` returned a fragment or prose on 2 of 7; "content after the final ``, then last match" was
correct on all 7 (A_react's content remained fabricated — a content problem, not a parse problem).

## Untested

- Anything at all on the 3090 unit's model as a comparison point for the `fast` role.
- The third probe7 case (`real system prompt` + short turn) never ran; the command was aborted
  after the first two cases wrote their files.
- What the model does when given the real prompt *and* an explicit instruction not to restate
  instructions — never tested against the production prompt.
- Whether the flag reaches the template (see item 5).
- The `assessment` / `batch` / `other` routes were never touched or probed.

## Corrections — claims made earlier that the evidence refuted

A fresh context must not inherit these:

- "It can't follow the contract at any budget" — **false**. Five of five fresh samples produced
  correct expansions; the failing probes had thinking disabled and a 2048–4096 budget.
- "Multiple `<analysis>` blocks" was first asserted with no check; it later turned out true (9–57
  per reply), but the original claim was a guess.
- "The last match is the answer" — **false** on 2 of 7 captures.
- "llama.cpp defaults are temp 0.8, top_k 40, min_p 0.05" — **never verified**, stated as fact.
- "Multiline prompts would reduce looping" — **false**, they increased it.
- "orcarouter will almost certainly honor the format" — speculation, never tested.

## FLUSH BLOCK

- Queue position: investigation only; no fix accepted, no code edited, no service changed for this
  issue beyond the earlier LLM-route work described above.
- In-flight agents: none.
- Pending harvest: none.
- Working tree: unchanged by this investigation (`/opt/mira/app` edited nowhere).
- Open questions for the human: which surface a fix is allowed to touch (parser / prompt / route
  row / service unit); whether the 3090 model may serve `fast`; whether `fast` staying on
  `glm-5.3-flash` is the accepted resting state meanwhile.
- Next actions: re-read this file, then re-read `cns/services/subcortical.py` `_parse_response` and
  `config/prompts/subcortical_system.txt` before touching anything.
