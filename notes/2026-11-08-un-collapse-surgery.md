# Un-collapse surgery — 2026-11-08 21:33–21:36 CST

Purpose: make Mira's 14:36–17:25 design conversation live again so a session can resume as if the
idle collapse never happened.

## Backups (both under `/opt/mira/backups/`)

- `pre-surgery-mira_service-20261108-213351.dump` — full `pg_dump -Fc` of `mira_service`, 30 MB, 457
  objects. Restore with `pg_restore -d mira_service --clean`.
- `pre-surgery-reasoning-20261108-213645.json` — every reasoning block removed from replayed
  content, keyed by message id (140 KB).

## What the collapse had produced

Segment `4e88670c-5a07-4d95-83e1-9652209d3931`, sentinel message `454200a6-…`, 114 messages,
14:36:46 → 17:25:59, `segment_turn_count` 14. Collapsed at 01:32:57Z after 124 inactive minutes. A
successor segment `acfbb172-…` had been opened at 19:49 by a turn that never landed, holding one
unanswered 3,058-character message and a 21-character assistant stub.

## Changes

1. Deleted the two messages of the successor segment `acfbb172-…`. No memories or persona signals
   referenced it.
2. Restored the sentinel to `status: active` and removed every collapse artifact from its metadata:
   `precis`, `collapsed_at`, `summary_generated_at`, `has_segment_embedding`,
   `segment_embedding_value`, `inactive_duration_minutes`, `display_title`, `complexity_score`,
   `processing_failed`. Set `memories_extracted: false`. Cleared the row's `segment_embedding`
   column.
3. Set `last_turn_at` to `2026-11-09T21:35:53.175+0000` — 18 hours ahead of the surgery — because
   the timeout job computes inactivity from `max(last message, last_turn_at, sentinel created_at)`.
   **The resume window expires 2026-11-09 15:35 CST.** The first committed turn re-anchors the stamp
   to real time, so this self-heals; until then, ask for another bump rather than letting it lapse.
4. Cleared `persona_state.latest_evaluated_segment_id` (it pointed at this segment, which is the
   evaluate-once skip guard) and deleted this segment's 9 `persona_signals` so the next collapse
   re-evaluates instead of skipping.

## Prompt weight, which is why this session could not simply continue

The 158,613-token request that the provider rejected broke down as 332,236 characters of segment
content: 158,977 in reasoning blocks (48%), 95,718 in tool results, 38,123 in user messages, 39,418
in assistant text. Reasoning was stored twice — replayed inside `content` blocks and again in
`metadata.thinking`.

Removed the replayed copy from 42 assistant messages, keeping `metadata.thinking` intact (792,860
characters across 56 messages), so `continuum_tool` with `include_thinking` still returns the full
traces. Content drops to 195,602 characters, roughly 79k–94k tokens depending on the ratio used against
the known 158,613-token measurement. That fits under the 131,072 window with room for the system
prompt, trinkets, and tool schemas.

Visible conversation is untouched: 57 assistant, 43 tool, 14 user messages, and 43 `tool_call` plus
8 `text` blocks remain.

## Deliberately not changed

- **The 14 memories** whose `source_segment_id` is this segment. Extracting again on the next
  collapse may duplicate some of them; deleting real extracted content to avoid a duplicate that can
  be de-duplicated later is the worse trade. The three `pending_memories_done:` Valkey markers are
  left in place for the same reason.
- **Earlier collapsed segments.** They replay as summaries, not raw turns, and contributed nothing
  to the oversized prompt.

## Residual risk

The install still runs 2026.10.20-2.1.1, whose dialect raises `ProviderProtocolError` for a
llama-server overflow instead of `ProviderContextOverflowError`. The classifier fix is committed
(`a41e8bb`) but not deployed. If the resume turn does overflow, it will surface as an HTTP 500 again
rather than remediating. The mitigation available without an update is to trim the largest tool
results, which are the next-heaviest block at 95,718 characters.
