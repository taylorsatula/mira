# Browser UI port plan — paper-grain reskin of `ui/browser/`

Status: DESIGN — not yet implemented. This document is the build contract.
Companion ledger (blind-audit results): appended at the end as they land.

**For a fresh implementing context (post-compaction):** read this file
end-to-end before touching anything. Sources of truth you will need:

| What | Where |
|---|---|
| This plan (the build contract) | `/Users/taylut/Programming/GitHub/mira/notes/2026-10-28-browser-ui-port-plan.md` |
| The frozen JS contract (never rewritten, 5 named exceptions §7) | `ui/browser/assets/javascript/*.js` (identical copies live in `ui/browser.oldref/`) |
| The pre-port neon pages (markup to rebuild from; ids/aria to copy) | `ui/browser.oldref/{chat,settings,memories,domaindocs}/index.html` |
| The design source (every §4 value) | `/Users/taylut/Programming/GitHub/crm_mira/web/assets/style.css` (+ `web/workspace/index.html`) |
| Serving contract | `main.py:78-96,549-596` |
| Probe doctrine (read before ANY probe) | `tests/AGENTS.md` + the `writing-probes` skill |

Current git state (verified before writing this): `git mv ui/browser
ui/browser.oldref` is **staged** (53 renames); the fresh `ui/browser/` skeleton
(verbatim JS, 3 kept fonts, all images, favicon/apple-touch/manifest) exists
**untracked**; no HTML or CSS exists in the new tree. The build order with
per-step gates is §12; verbatim snippets for the five JS edits and the head
blocks are Appendix A; the builder's checklist is §13.

## 1. Objective and locked decisions

Replace the neon-cyberpunk browser client with crm_mira's paper-grain design
language while keeping every behavior, backend call, and DOM hook of mira's
existing client intact.

Decisions (locked with operator, 2026-10-28):

| # | Decision |
|---|---|
| D1 | **Reskin strategy.** crm_mira's shell + design system; mira's JS modules and DOM ids stay. `assets/javascript/*.js` is copied verbatim (three named exceptions in §7). No ES modules, no importmap, no `{{CACHE_BUST}}` templating — mira's literal `?v=` tags stay. |
| D2 | **All four pages** reskinned in one pass (chat, settings, memories, domaindocs). |
| D3 | **Composer spans the full mat width; the message thread is capped at a reading measure** (centered `max-width ≈ 72ch`) inside the thread card. |
| D4 | **Hybrid fonts.** crm_mira's system stacks lead; mira's self-hosted faces become the named fallbacks. `Minni.woff2` is dropped from shipped assets; `IBM_Plex_Mono`, `Roboto`, `Noto_Emoji` stay self-hosted with matched preloads. Accepted residual (audit C2): frozen `core.js:199` embeds `font-family:'Minni'` in the collapse easter-egg HTML — it resolves to the paper serif fallback (Georgia), which suits the design; documented, not edited (keeps D1 frozen-JS intact). |
| D5 | The large artifacts area of crm_mira's dashboard is **hidden, not deleted**: the `artifact-pane` section ships in the chat page markup with `hidden`, and its full CSS (pane, lane, generic card shell) ships dormant, restorable by removing one attribute (§5.4). |
| D6 | **The nav rail stays.** The operator was offered crm's header-nav alternative (Docs/Memories/Settings as header links, no left rail) and did not take it up; `#app-sidebar` remains the paper rail at its hard-coded 250px with the three action pills. Do not re-ask; a future request may reopen this. |
| D7 | **The crm_mira two-panel workspace split is gone by design**: no visible artifact column, no 440px chat column — one continuous thread across the mat (`#response_box` is the single scroll container: inline-history rows auto-paged above the live reply, tool calls inline as `tool-card` blocks under their `turn_id`, segment summaries inline as pills), composer spanning the full mat width (D3). Confirmed with the operator 2026-10-28. |

Already done (staged, before this plan): `git mv ui/browser ui/browser.oldref`;
new `ui/browser/` skeleton carries verbatim `assets/javascript/`, all images,
the three kept fonts, and the root meta files. No HTML/CSS exists yet in the
new tree.

## 2. Why reskin and not JS rewrite (the constraint that decided it)

crm_mira's client JS is not portable to mira's backend:

- Its transport (`crm_mira/web/assets/chat-transport.js`) speaks `/v0/ws/chat`
  with a frame set that lacks mira's `thinking`, `context_reset`,
  `proactive_message`, and `model_error` frames.
- mira's browser modules carry **twin contracts** with `ui/tui`
  (`ui/AGENTS.md`): `ReplyFilter` ↔ `ReplyStream`, the retry/reconnect
  constants, `renderHistoryRows` ↔ `replay_blocks`, `isSegmentSentinel`'s
  two-spelling rule. A rewrite silently drifts all of them.
- mira's modules encode: retry queue (`mira-queue`), repulsion feedback,
  inactivity warning, domain knowledge, location consent, collapse animation,
  tool icons, announcement banner, ghost text. None exist in crm_mira.

Therefore: **the JS tree is the frozen contract.** The port is `style.css`
plus four `index.html` files, plus three surgical JS edits (§7).

## 3. Binding contracts (what the new markup/CSS must provide)

### 3.1 Serving contract — `main.py` (unchanged by this port)

- `main.py:78` `UI_BROWSER_DIR = <repo>/ui/browser`; `main.py:82-90`
  `UI_BROWSER_FILES` boot check requires exactly: `chat/index.html`,
  `memories/index.html`, `domaindocs/index.html`, `settings/index.html`,
  `favicon.ico`, `apple-touch-icon.png`, `manifest.json`. Missing file ⇒
  `RuntimeError` at app construction. All seven must exist before boot probe.
- Routes: `/`, `/chat`, `/memories`, `/domaindocs`, `/settings` (each page
  gated by `get_current_user_for_pages`), three root meta files, and the
  `/assets` static mount (ungated). No server change needed.
- No external references to `ui/browser` file *names* beyond these (to be
  re-enumerated by auditor C: `rg -l "ui/browser|browser/oldref"` over
  `*.py *.sh` and deploy tree).

### 3.2 Theme contract — one planned invariant change

Current: `:root` holds dark defaults; `html[data-theme="light"]` overrides.
New: **`:root` holds the paper (light) defaults; `html[data-theme="dark"]`
holds the dusk overrides** (§6). Rationale: paper is the design's native
mode; every page's pre-paint boot script still always sets
`data-theme` to `light` or `dark`, so runtime behavior is unchanged — only
the no-JS fallback flips from dark to paper. This is a deliberate change to
one stated invariant of `ui/browser/AGENTS.md` (theme wiring bullet) and is
updated in the same commit (§8). `theme.js`, the `mira-theme` storage key,
`window.miraGetTheme/miraSetTheme`, and `#appearance-theme` in settings are
untouched.

### 3.3 Cache-bust contract

`ui.js:27 const ASSET_VERSION = 'ui-20261012'` ↔ the literal `?v=` tag on
every asset URL in all four pages. The port **bumps both together** to
`'ui-20261104'` (ui.js edit §7, every page tag). Font URLs stay untagged
(the one sanctioned exception; `@font-face` srcs and preloads match exactly).

### 3.4 CSP posture

Rule (ui/browser/AGENTS.md): no *new* inline `<script>` or inline `onclick=`.

- **Chat page**: the oldref chat markup carries two inline `onclick=` handlers
  that must not be re-created; both become named JS listeners (§7):
  announcement dismiss → listener in `core.js`; "Manage Domains" `window.open`
  → listener in `domain-knowledge.js`.
- **Supporting pages**: the domaindocs page carries 30 inline `onclick=`
  handlers (both in static markup and inside its inline controller's own
  emitted template strings — audit C1). Because §5.4 preserves those pages'
  controllers and content markup verbatim, those handlers are **preserved as
  an existing surface, not removed** — CSP strict mode stays blocked by the
  inline controllers, the pre-paint scripts, and these handlers, exactly as it
  is blocked today. The port neither widens nor narrows that blocker set on
  supporting pages; it narrows it on the chat page only.

The pre-paint theme boot `<script>` block stays inline in each page (existing
FOUC guard, the documented reason `MIRA_CSP` is off — parity, not new surface).
Inline `<style>` blocks on the supporting pages stay (styles, not scripts).

### 3.5 Script load order (chat page — load-bearing, unchanged)

`marked.min.js`, `purify.min.js`, `api-client.js`, `core.js`, `ui.js`,
`sidebar.js`, `messaging.js`, `history.js`, `events.js`,
`domain-knowledge.js`, `collapse-animation.js`, `inactivity-warning.js`,
`location.js`, `repulsion-feedback.js` — same order, same tags (plus
`theme.js` first in `<head>`). Top-level bindings share one lexical scope;
`history.js` binds `elements.toastScrollBtn` at eval time.

### 3.6 DOM hook inventory (ground truth for the new HTML/CSS)

Every hook below is queried, created, or toggled by the frozen JS. The new
`chat/index.html` provides every id; `style.css` styles every class. This
table is exhaustive as of the greps run 2026-10-28 (auditor A re-derives it
independently as ground truth; plan tables are corrected to match, not the
reverse).

**Chat page ids (must exist in markup):**

| Hook | Consumer |
|---|---|
| `#loading-screen`, `#ascii-container` | `core.js:elements` (captured at eval) |
| `#response_box`, `#response_content` | `core.js:elements`; thread + skip target |
| `#compose_bar`, `#compose_bar form`, `#chat_field`, `#send-button`, `#file-input` | `events.js` submit/keyboard/paste; `messaging.js` payload build |
| `#ghost-text` | **inert markup** — no JS consumer (audit A7); carried + restyled, safe to keep for future use |
| `#welcome-message`, `#session-header` | created by `messaging.js` (`showWelcomeMessage`, `loadLastSessionResponse`) — must be styled (audit A5) |
| `#toolbar`, `#toolbar .rightside` | `ui.js` indicator lookup (selector is `#toolbar .rightside` — the div must keep class `rightside`) |
| `#inline-history-container`, `#inline-history-sentinel`, `#new-message-toast`, `#toast-scroll-btn` | `history.js` |
| `#notifications-center`, `#announcement-banner`, `#announcement-text` | `core.js` announcement fetch + new dismiss listener |
| `#app-sidebar`, `#sidebar-toggle`, `#sidebar-backdrop`, `#sidebar-collapse-toggle`, `#sidebar-expand-toggle`, `.sidebar-nav-item` | `sidebar.js` |
| `#sidebar-history-btn`, `#sidebar-pause-btn`, `#sidebar-pause-label`, `#sidebar-collapse-btn` | `sidebar.js` pills |
| `#thinking-indicator` | `messaging.js` thinking UI |
| `#attachment-popover`, `#attachment-list`, `#attachment-add-btn`, `#preserve-resolution` | `events.js` attachments |
| `#domain-popover`, `#domain-list` (+ new `#domain-manage-btn` listener target) | `domain-knowledge.js` |
| `#queue-indicator`, `#queue-popover`, `#queue-messages` | retry queue UI |
| `#repulsion-popover-overlay`, `#repulsion-close`, `#repulsion-snippets`, `#repulsion-reason`, `#repulsion-error`, `#repulsion-send` | `repulsion-feedback.js` |
| `#location-consent-modal`, `#location-consent-allow`, `#location-consent-close`, `#location-consent-deny` | `location.js` |

**`data-indicator` values on toolbar buttons** (found via
`ui.js`/`events.js` `querySelector('[data-indicator=…]')`):
`attachment_btn`, `repulsion_btn`, `toolcall_btn`, `domain_btn`; the thinking
button is found by id `#thinking-indicator`.

**Classes toggled or emitted by JS (style.css must cover each):**

- Toggle set: `active standby hidden open dismissing exiting expanded firing
  idle paused stop-mode has-attachment has-status-bar no-scroll visible
  blur-initial blur-fresh blur-recent blur-older blur-stale
  collapsed converted falling copied editing enabled error
  label-expanding label-visible deactivating` plus the
  session-status-bar state classes `warning` and `urgent` (audits A5, C-clean)
- Emitted markup: `response-block`, `response-status-indicator`,
  `inline-history-message/-pair/-user/-assistant/-loading/-segment-content/-segment-summary/-segment-title`,
  `thinking-drawer/-body/-toggle/-arrow`, `thinking-stream-content`,
  `tool-card/-header/-status`, `tool-indicator`, `tool-indicator-label`,
  `code-block-wrapper`, `code-copy-btn`, `emotion-emoji`, `message-projectile`,
  `system-alert-content`, `system-alert-dismiss`, `attachment-item/-name/-remove/-file-icon`,
  `domain-item`, `queue-message/-text/-time/-actions`, `queue-cancel/edit/remove/save/send-btn`,
  `queue-edit-textarea`, `repulsion-snippet-name/-row/-text`,
  `repulsion-frame-mark` (+ `--tl --tr --bl --br`), `session-status-bar/-content/-icon/-text/-countdown/-actions`,
  `session-action-btn`, `empty-state`, `ascii-char`, `modal-overlay/-dialog/-header/-body/-actions/-close`,
  `btn btn-primary btn-danger btn-ghost btn-sm btn-cancel btn-reset btn-save btn-test-connection`,
  `tools-grid`, `tool-config-form`, `folder-*` family, `form-group`,
  `field-description`, `configure-btn`, `discovered-folders`, `token-*` family
  (settings page), `setting-value/-label`, `page-tab`, `page-section`,
  `input-row`, `settings-table`, `rule-prompt-preview`, `api-keys-box`,
  `memory-list/-text`, `muted`, `meta-toggle` (memories page), popover chrome
  `popover-close`, `popover-header`.

- Structural notes (audit A2/A11 — **hiding mechanisms are load-bearing**):
  elements the JS re-shows via `style.display = ''` must be hidden with
  inline `style="display:none"`, never the `[hidden]` attribute (the
  attribute's UA `display:none` survives the style clear): that is the
  **announcement banner** (`messaging.js:showAnnouncement`) and the
  **repulsion indicator button** (`repulsion-feedback.js:showButton`).
  Elements the JS toggles by class keep the `.hidden` class mechanism:
  `#queue-indicator`, `#new-message-toast`, `#inline-history-container`.
- `#chat_field` stays a `<textarea>` (crm_mira uses a
`contenteditable` div — its `.chat-input` recipe is adapted to the textarea,
not the reverse). `#response_box` keeps `tabindex="-1"` (skip target).

### 3.7 Twin constants (do-not-touch list)

Unchanged, verified by grep at review time:
`api-client.js` `TURN_BUSY_RETRY_DELAYS_MS [500,1000,2000]`,
`TURN_BUSY_POLL_MS 3000`, `TURN_BUSY_MAX_WAIT_MS 600000`,
`RECONNECT_DELAYS_MS [2000,4000,8000]`, `RECONNECT_POLL_MS 15000`,
`MAX_CONTENT_LENGTH 100000`, `IMAGE_MIME_TYPES`, `CSRF_RETRY_CODES`;
`messaging.js` `ReplyFilter` + `isSegmentSentinel` (both spellings of
`is_segment_boundary`); `history.js:renderHistoryRows` grouping.

## 4. Design language (source of truth: `crm_mira/web/assets/style.css`)

Values below are quoted from the source file (line numbers given); the new
`style.css` copies them verbatim unless a row says "adapted".

### 4.1 Tokens (`:root`, crm style.css:7-166)

- Paper/ink: `--paper: rgba(255,254,250,1)`, `--paper-2: rgba(255,253,247,1)`,
  `--paper-3: rgba(255,250,240,1)`, `--parchment: rgba(241,234,220,1)`,
  `--ink: rgba(42,34,24,.86)`, `--muted-ink: rgba(42,34,24,.64)`,
  `--faint-ink: rgba(42,34,24,.48)`.
- Semantic hues (style.css:71-100), each with derived `--X-surface` via
  `color-mix(in srgb, var(--X) N%, var(--paper))` and `--X-ink` via
  `oklch(from var(--X) L C h / a)`: blue `63/115/184`, green `79/155/106`,
  yellow `215/200/74`, orange `185/121/69`, red `199/91/79`, purple
  `139/109/199`, pink `184/111/142`. Surface mix bands 11-16% (yellow 35%).
  Keep the in-file warning: surface mixes must be `in srgb`, inks via
  relative `oklch(from …)`.
- Accent: `--accent: rgba(4,137,211,1)`, `--accent-rgb: 4 137 211`,
  `--accent-transition: 0.9s cubic-bezier(0.4,0,0.2,1)`.
- Lines: `--line-soft: rgba(70,55,30,.10)`, `--line: rgba(70,55,30,.16)`,
  `--line-strong: rgba(70,55,30,.22)`.
- Focus: `--focus-ring: 2px solid rgba(79,131,201,.48)`.
- Radii: `--radius-control: 8px`, `--radius-card: 12px`,
  `--radius-shell: 18px`, `--radius-pill: 999px`.
- Spacing: `--space-1..6 = 4/8/12/16/24/32px`.
- Type: `--text-xxs..3xl = 9/10/12/14/16/18/20/24px`;
  weights `400/600/700/800`; leading `1.2/1.4/1.55`;
  `--tracking-label: 0.06em`.
- Shadows (warm brown, never black):
  `--shadow-control`, `--shadow-card`,
  `--shadow-shell: 2px 24px 42px rgba(42,32,18,.12)`,
  `--shadow-control-hover`, `--shadow-card-hover`,
  `--highlight-inset: inset 0 1px 0 rgba(255,255,255,.65)`.
- Motion: `--motion-fast: 120ms`, `--motion-normal: 160ms`,
  `--motion-enter: 200ms`.
- Grain data-URIs: `--grain` (48px tile, alpha ramp 0.06) and `--grain-strong`
  (64px tile, `feTurbulence fractalNoise baseFrequency 3.35`, desaturated,
  alpha-ramped) — copy the data-URI strings verbatim.

### 4.2 The paper feel — five mechanisms, ported verbatim

1. `body::before` (crm style.css:204-215): fixed, `inset: 0`,
   `mix-blend-mode: multiply`, `opacity: 0.72`,
   `background: var(--grain-strong)` at 64px. THE dominant grain.
2. Ambient trio (crm style.css:2865-2904): `.ambient-grain` (z:1, overlay
   blend, 0.06, 200px tile, `ambient-grain-drift 8s steps(6) infinite`),
   `.ambient-grid` (z:2, 0.5, 32px radial dot grid), `.ambient-vignette`
   (z:3, radial accent tint, `transition: background var(--accent-transition)`).
   All fixed/inset:0/pointer-events:none, as three first children of `body`.
3. Per-surface grain: `--grain` reused at 48px as `background-image` on the
   mat, cards, buttons, inputs, bubbles, pills (the component recipes below).
4. The mat `.app` (crm style.css:274-293): `width: min(100%, 1240px)`,
   `margin-inline: auto`, `border: 1px solid var(--line)`,
   `border-bottom: 2px solid var(--line-strong)`,
   `border-radius: var(--radius-shell)`, `background-color: var(--paper-2)`
   + grain, triple shadow (`--highlight-inset`,
   `inset 0 -12px 24px rgba(70,55,30,.026)`, `--shadow-shell`),
   `overflow: hidden`, flex column. `body` gets
   `padding: 18px; background: var(--paper)`.
5. Warm hairline system + `.eyebrow` (crm style.css:520-528: blue, 10px,
   bold, `0.06em`, uppercase) + bare `hr` recipe (crm style.css:262-269:
   1px `var(--line)` + `--highlight-inset`).

### 4.3 Component recipes (selector → source → port mapping)

| New selector (mira hook) | Recipe source (crm) | Notes |
|---|---|---|
| `.app` (mat) | `.app` :274-293 | verbatim |
| `body.app-shell`, ambient trio | :199-202, :2865-2909 | verbatim |
| `.page-header` (brand + eyebrow) on all pages | `.header` :298-336, `.brand h1/p`, `.eyebrow` :520-528 | adapted: h1 "MIRA" + `p` subtitle, no business nav links |
| `hr.shell-rule`, `hr` generic | :262-269 | verbatim |
| `.skip-link` | :245-259 | adapted to `#response_box` target ("Skip to conversation") |
| `.sidebar-*` (rail, drawer, pills) | paper adaptation of `.online-status`/button recipes | authored with a hard constraint (audit A9): `#app-sidebar` must be `position:fixed; width:250px` — `sidebar.js` hard-codes `SIDEBAR_WIDTH = 250` and shifts `document.body` via `style.marginLeft = 250px` on expand (0 on collapse); the mat rides that shift, and the CSS must neither counter-act the margin nor overlap the rail. `#sidebar-backdrop` z-index above the mat; drawer behavior on mobile is the JS's own |
| `.chat-shell` (thread card) | :557-571 | adapted (audit A10): **`#response_box` stays the scroll container** — `.chat-shell` carries the card chrome only; `#response_box` gets `flex:1; min-height:0; overflow-y:auto` because `history.js`'s IntersectionObserver roots on it and `messaging.js` writes `responseBox.scrollTop/scrollHeight` directly. Porting crm's `overflow:hidden` onto `.chat-shell` is fine only if `#response_box` keeps the scroll role |
| `.chat-header` (eyebrow "Conversation", h2) | :581-596 | adapted copy |
| `#response_content` thread measure | authored | `max-width: min(72ch, 100%); margin-inline: auto;` (D3) |
| `.inline-history-user` / `.inline-history-assistant` / `.response-block` bubbles | `.bubble` :653-672, `.bubble.user`, `.bubble.assistant` :683-689 | adapted: JS-emitted classes get bubble construction (grain, drop-shadow, dual inset, squared corner per side, 3px side border accent). Emboss `text-shadow` + white insets route through `--emboss-*` tokens (§6, audit B3) |
| `.slot-frame` = `#compose_bar` | :2067-2072 | adapted: full-mat-width strip inside `.workspace` (D3) |
| `.input-wrapper` + `#chat_field` | `.input-bar` :2129-2135 + `.chat-input` :953-965 field recipe :898-930 | adapted to `<textarea>`, single row scrolling internally — **no autosize exists anywhere in the JS** (audit A7); do not invent one. min-height 42px, max-height 160px, paper-3 + grain, sunken 2px bottom border, focus tint blue |
| `#send-button` | `.button-send` :2142-2149 + tactile button :700-740 | **42px rounded square (`var(--radius-control)`), blue primary** (audit B6 — not circular; crm's chain never applies `--radius-pill`); keep the `send.png` img (white glyph on blue fill needs no icon filter) |
| `.indicator` toolbar chips | tactile button + `.online-status` pill recipes | authored: paper chips with hue-tinted surfaces (cyan→blue, magenta→pink, lime→green, yellow→yellow, pink→red), `standby/active` states, no glow shadows |
| `.popover` (attachment/domain/queue) | popover/card recipe (`--radius-card`, grain, `--shadow-card`) | authored on crm primitives |
| `.inline-history-segment-summary/-title/-content` | crm `.segment-sentinel` pill :2235-2268, :2297-2301 | adapted (audit B8): parchment pill, grain, `--highlight-inset`, hover lift — crm's exact treatment for the thread's recurring segment furniture, applied to mira's `history.js`-emitted classes |
| `.thinking-drawer*` | authored in paper | mono stream in faint ink, drawer toggle arrow, `--radius-control` |
| `.converted` / collapse glyph swap | authored in paper | `collapse-animation.js` header demands a `.converted { font-family: … }` rule (audit A8): mono stack + tight letter-spacing; the success footer's inline `'Minni'` falls back to serif (D4 residual) |
| `#welcome-message`, `#session-header`, `blur-*` age classes | authored in paper | session-restore header + welcome text in muted ink; the four blur-age classes drive the restore blur gradient (`messaging.js:blurClassForAge`) |
| `.tool-card` | card shell + mono output | authored |
| `.session-status-bar` | `.workspace-toast` + status pill recipes | authored (JS-created, `has-status-bar` on compose) |
| `.workspace-toast`-style `#new-message-toast`, `.system-alert` | :2306-2392 | adapted with named deltas (audit B risk 1): crm hides via the `[hidden]` *attribute* and pins `top:84px; right:14px` — ours toggles the `.hidden` **class** (§3.6 mechanism rule) and floats as a pill anchored to the thread's bottom, above the composer; background routes through `--surface-toast` (§6) |
| `.modal-overlay/-dialog` (location, repulsion, domaindocs/settings modals) | :modal rules | authored on crm card + focus ring |
| `.repulsion-frame-mark--*` corners | authored | ink hairline corners (pencil-frame feel), not neon |
| `.artifact-pane`, `.artifact-pane-rule`, `.artifact-lane`, `.viewcard` (dormant) | :466-516 + card shells | verbatim, dormant (D5) |
| `.ambient-overlay` idle prompt ("Where shall we begin?") | :2745-2786 | new micro-feature, §5.2 — **deviation required** (audit B2): crm's rule carries `z-index:-1`, which empirically paints the overlay *behind* `.chat-shell`'s opaque background — crm's own overlay is invisible in crm (verified headless-Chromium). Ours uses `z-index:0` and an explicit anchor (§5.2) |
| `#loading-screen` ASCII splash | authored in paper | faint-ink mono; same hide behavior |
| Markdown blocks in `.response-block` (pre/code/table/blockquote/lists) | crm chat CSS + oldref coverage | authored: mono = `ui-monospace, SFMono-Regular, Menlo, 'IBM Plex Mono', Consolas, monospace` |
| Scrollbars | crm thin Firefox recipe + added `::-webkit-scrollbar` equivalents | adapted: `rgba(70,55,30,.20)` |
| `:focus-visible` | `--focus-ring`, offset 2px | verbatim |

### 4.4 Responsive + motion

- `@media (max-width: 960px)` (crm :4423-4680, adapted): mat goes
  edge-to-edge (no border/radius/shadow); `.workspace` single column;
  sidebar is the existing drawer behavior (sidebar.js + backdrop — unchanged
  mechanics, restyled); toolbar indicators wrap; composer keeps safe-area
  padding. crm's desktop/mobile dual-thread (`#chatThread`/`#mobileThread`)
  is NOT ported — mira has one `#response_box`.
- `@media (max-width: 600px)`: collapse header subtitle.
- `@media (prefers-reduced-motion: reduce)` (crm :4302-4326): port verbatim;
  verify `collapse-animation.js` still settles (its timing is JS-driven —
  the `.converted/.falling` styles degrade to static, outcome renders on
  `onFallComplete` timeout).
- `@media (min-width: 961px)`: dormant artifact-lane enlargement only.

### 4.5 Fonts (D4)

- `@font-face`: `IBM_Plex_Mono.woff2`, `Roboto.woff2`, `Noto_Emoji.woff2`
  from `/assets/fonts/…` (untagged URLs, preloads match exactly — the
  sanctioned exception). `Minni.woff2` dropped everywhere.
- Stacks: body `Inter, system-ui, -apple-system, "Segoe UI", Roboto,
  "Noto Emoji", sans-serif`; serif accent (idle prompt only)
  `Georgia, "Times New Roman", serif`; mono per §4.3.

### 4.6 Icons on paper (risk item, resolved by probe before styling)

The oldref PNG icons were authored against a black background. Probe (R2,
§9) computes each icon's mean opaque-pixel luminance with a stdlib PNG
decoder. Expected outcome: light glyphs ⇒ apply
`filter: brightness(0)` (alpha-preserving ink glyph) in light mode and a
dusk override `filter: invert(1) brightness(.85)` under
`html[data-theme="dark"]`, via a `--icon-*` custom-property pair so all
`img` icons inherit one declaration. If a probe shows any icon already
dark-inked, it opts out of the filter individually. `logo.png` follows the
same probe.

## 5. Page blueprints

### 5.1 `chat/index.html` (structure tree)

```
html
 head: charset, viewport (width=device-width, initial-scale=1,
       viewport-fit=cover — drop maximum-scale=1/user-scalable=no),
       title "MIRA — Chat", pre-paint theme boot script (verbatim),
       theme.js, style.css, favicon/apple/manifest links (?v=ui-20261104),
       meta theme-color ×2 (light #FFFEFA / dark #201D18, media-attr —
       dark matches the dusk `--paper` token, audit B9),
       preloads: IBM_Plex_Mono, Roboto, Noto_Emoji (untagged),
       <style> blink keyframes (announcement) — kept, styles not scripts
 body.app-shell[data-page=chat]
   .ambient-grain / .ambient-grid / .ambient-vignette  (aria-hidden)
   a.skip-link → #response_box
   button#sidebar-toggle + #sidebar-backdrop + nav#app-sidebar
     (paper rail: brand logo, 4 .sidebar-nav-item with .nav-label,
      .sidebar-divider, 3 .sidebar-action-pill buttons)  [ids per §3.6]
   .app  (mat)
     header.page-header
       .brand: h1 "MIRA" + p "Personal workspace"
       span.eyebrow "Conversation"
     hr.shell-rule
     main.workspace
       section.artifact-pane[hidden][aria-labelledby=artifactHeading]   (D5)
         .pane-header (eyebrow "Live workspace", h2 "Artifacts",
                       p "Cards created by the conversation appear here.")
         hr.artifact-pane-rule
         .artifact-lane#artifactLane[data-empty=true]
       section.chat-shell                       (thread card)
         .chat-header: eyebrow "Assistant" + h2 "Talk with MIRA"
         hr
         #notifications-center
           .system-alert.alert#announcement-banner[style="display:none"]
             .system-alert-content > p#announcement-text
             button.system-alert-dismiss  (listener in core.js — no onclick)
         #response_box[tabindex=-1]
           #inline-history-container.inline-history-container.hidden
             #inline-history-sentinel
           #new-message-toast.new-message-toast.hidden
             span + button#toast-scroll-btn
           #response_content  (thread measure capped, §4.3)
       section.slot-frame#compose_bar[aria-label=Compose]    (full mat width, D3)
         .ambient-overlay (idle prompt, §5.2 — lives here so its anchor
           geometry matches crm: hovering just above the composer)
         form
           .input-wrapper: textarea#chat_field + input#file-input.hidden
                          + button#send-button
           #ghost-text
         #toolbar
           .leftside: attachment (btn[data-indicator=attachment_btn]
                        + #attachment-popover + #attachment-list
                        + #preserve-resolution + #attachment-add-btn),
                      thinking (#thinking-indicator.indicator.standby),
                      repulsion (btn[data-indicator=repulsion_btn], hidden)
           .rightside: toolcall (btn[data-indicator=toolcall_btn]),
                      queue (#queue-indicator + #queue-popover + #queue-messages),
                      domain (btn[data-indicator=domain_btn] + #domain-popover
                        + #domain-list + button#domain-manage-btn)
   #repulsion-popover-overlay … (full repulsion card, §3.6 ids)
   #location-consent-modal …    (full consent modal, §3.6 ids)
   scripts: §3.5 order, all with ?v=ui-20261104
```

Copy notes: `#thinking-indicator` keeps classes `indicator standby` and an
`.indicator-label` span; `#queue-indicator` keeps `retry-indicator hidden`
with a `.retry-count` span ("Retry Send: 0") **and its `cloud-error.png`
img** (audit A12); the **repulsion indicator button is hidden with inline
`style="display:none"`, not the `hidden` attribute** — `repulsion-feedback.js`
re-shows it via `style.display = ''` (audit A11); the announcement banner
likewise hides with inline `style="display:none"` (audit A2); toolbar
containers keep the oldref container class names (`attachment-container`,
`thinking-container`, `repulsion-container`, `toolcall-container`,
`queue-container`, `domain-container`) — all restyled. `data-priority`
attributes are dropped (documented as read-by-nothing; oldref carries an
ACCEPTED-RESIDUAL comment — do not carry the residual into the new markup).

### 5.2 Idle prompt (new micro-feature, crm port)

- Markup: `.ambient-overlay` inside `#compose_bar` (the slot-frame), so its
  anchor geometry matches crm's intent — hovering just above the composer
  (audit B risk 2): `.ambient-copy` (`.ambient-kicker` "A quiet moment" +
  serif italic "Where shall we begin?") + `ul.ambient-suggestions` with three
  `button.ambient-suggestion[data-prompt="…"]` — MIRA-appropriate copy:
  "What can you help me with?", "Show me my recent memories", "I'm not sure
  where to start…" (crm's third suggestion, de-business-ified).
- Anchor (explicit, deviating from crm's composer-inside-card layout):
  `position:absolute; bottom:calc(100% + var(--space-4)); left:50%;
  transform:translateX(-50%); z-index:0;` relative to `#compose_bar`
  (`position:relative`). **`z-index:0`, not crm's `z-index:-1`** (audit B2:
  crm's overlay never renders in crm's own app — the negative z-index
  paints it behind `.chat-shell`'s opaque background; verified empirically
  in headless Chromium against the real crm page).
- Visibility: pure CSS, keyed on the welcome message, not `:empty` (audit
  A3 — `:empty` never matches: `messaging.js:showWelcomeMessage` always
  writes `#welcome-message` into `#response_content` on an empty restore,
  and the first reply render overwrites the container):
  `.workspace:has(#welcome-message) .ambient-overlay` is shown; default
  `display:none` otherwise. `display:none` removes the overlay from the
  accessibility tree and tab order, so no `aria-hidden` toggling is needed.
  Verified lifecycle: `#welcome-message` exists exactly between an empty
  restore and the first reply (`messaging.js:1309` renders it; `:1183`/`:1003`
  overwrite the container on reply/archive), so the signal tracks emptiness
  without any JS edit. (Deviation from crm, which toggles a `.visible` class
  and `aria-hidden` from JS — audit B5 confirmed no `content-visibility`
  pattern exists in crm to port; ours is pure CSS by design.)
- Behavior: one delegated listener in `events.js` (~8 lines): a click on
  `.ambient-suggestion` sets `#chat_field.value` to `data-prompt` and
  submits the form (the same path as typing + Enter). This mirrors crm's
  `tap-navigation` `data-prompt` contract, at a scope the frozen modules
  already own (`events.js` owns chat-page wiring per its map).
- Reduced-motion: fade-only (crm's 120ms opacity fade, §4.4).

### 5.3 Composer geometry (D3, exact rules)

```
.workspace { flex:1; min-height:0; display:grid;
             grid-template-columns: minmax(0,1fr);   /* single column now */
             grid-template-rows: minmax(0,1fr) auto;
             grid-template-areas: "chat" "compose";
             gap: var(--space-5); padding: var(--space-5); overflow:hidden; }
/* dormant D5 restoration — audit B4: explicit areas, because grid
   auto-placement would drop the composer into r2c1 under the artifact
   lane; crm's composer lives inside the chat column, and so must ours */
.workspace:has(.artifact-pane:not([hidden])) {
  grid-template-columns: minmax(0,1fr) 440px;
  grid-template-rows: minmax(0,1fr) auto;
  grid-template-areas: "pane chat" "pane compose"; }
.artifact-pane { grid-area: pane }
.chat-shell    { grid-area: chat }
.slot-frame    { grid-area: compose }   /* = #compose_bar */
#response_content, .inline-history-container { max-width: min(72ch,100%);
             margin-inline: auto; }
```

The composer occupies the `compose` area, spanning the mat's full content
width — satisfying "input bar takes up the whole width of the mat".
Un-hiding the artifact pane restores crm's two-column geometry (composer
stays in the chat column beneath the thread, pane takes the 1fr column)
with zero further edits; the `:has()` fallback degrades to single-column on
old browsers.

### 5.4 Supporting pages (settings, memories, domaindocs)

Shared shell (identical skeleton, per-page `data-page` + eyebrow/h1/copy):

```
body.app-shell[data-page=<name>] → ambient trio → skip-link (href="#main-content")
  → sidebar rail (all four nav items, current page marked) → .app mat
  → header.page-header (eyebrow + h1 + one-line description) → hr.shell-rule
  → main.page-main[id=main-content]  ← ALL existing content markup preserved verbatim
  → scripts: exact per-page rosters below (audit A1) + the inline controller

Per-page script rosters (verified against oldref; order as listed there):
- settings: `theme.js`, `api-client.js`, `tool-config.js`, `sidebar.js`,
  then the inline controller
- memories: `theme.js`, `api-client.js`, `sidebar.js`, then the inline
  controller
- domaindocs: `theme.js`, `api-client.js`, `sidebar.js`,
  `domain-knowledge.js`, then the inline controller

Omitting `tool-config.js` (settings) or `domain-knowledge.js` (domaindocs)
is a `ReferenceError` that kills the page's whole controller on load
```

- **Every existing id and class inside `.page-main` stays** — the inline
  controllers query them (settings tab roster, token list, trigger rules,
  tools grid, memories list/filters, domaindocs sections/modals). This
  includes domaindocs' 30 pre-existing inline `onclick=` handlers (§3.4).
- **Head spec for all four pages** (audit C3 — do NOT copy the oldref head
  block): the chat head of §5.1 minus the page title: new viewport
  (`width=device-width, initial-scale=1, viewport-fit=cover` — drop
  `maximum-scale=1`, `user-scalable=no`), pre-paint theme boot script,
  `theme.js`, `style.css` + favicon/apple/manifest links
  (`?v=ui-20261104`), the dual `meta theme-color` pair
  (`light #FFFEFA / dark #201D18`, media-attribute form),
  `apple-mobile-web-app-status-bar-style` → `default` (was `black`), the
  three font preloads, per-page `<title>`.
- The supporting pages carry **no inline `<style>` blocks at all** (audit A6:
  `grep -c "<style" → 0 0 0`) — every rule styling their markup lives in
  the shared `style.css` this port rewrites. Therefore the new sheet must
  **cover the supporting-page selector families in the paper vocabulary**
  (their old neon rules simply vanish with the rewrite). Coverage list,
  derived from the three pages' markup + controllers:
  - settings: `page-tabs`, `page-tab`, `page-section`, `setting-label/-value`,
    `settings-table`, `input-row`, `api-keys-box`, `token-item/-info/-name/-meta`,
    `tools-grid`, `tool-config-form` + `folder-*` family, `rule-prompt-editor/-preview/-textarea`,
    `cancel/save/clear/delete/toggle-rule-btn`, `btn` variants, `empty-state`.
  - memories: `memory-list/-text/-details/-meta/-meta-item/-meta-label/-links-group/-links-label/-links-list/-actions`,
    `mem-select`, `add-memory-box/-actions`, `filter-groups`, `controls-advanced/-row`,
    `display-options`, `search-input`, `delete-memory`, `muted`, `meta-toggle`,
    `spacer`, `hidden`.
  - domaindocs: `section-card/-header/-content/-title/-badges/-actions`,
    `section-badge`, `collapsed-badge`, `conflict-version/-versions`,
    `page-status-indicator`, `page-subheader/-actions/-left`,
    `save-status`, `status-dot`, `live-dot`, `poll-status`, `drag-handle`,
    `attribution-mira/-you`, `badge`, `large`, `danger`, `empty-state`,
    modal family (all `modal-dialog--*` size variants), `action-btn`,
    `add-section-footer`, `collapse-icon`, reorganize-mode row styles.
  - shared: `page-content`, `page-header`, `page-title`, the `btn` family,
    `muted`, `hidden`, `active`.
  R3 asserts every class in this list has at least one rule in the new
  style.css (coverage gate for the supporting pages).
- `.page-main` remains the scope for supporting-page primitives
  (`ui/browser/AGENTS.md` convention is preserved).
- **Copy mechanics** (the concrete procedure per supporting page): start from
  `ui/browser.oldref/<page>/index.html` → replace the `<head>` block with
  the §5.4 head spec (title per page) → replace the chrome *around*
  `.page-main` (sidebar rail markup, skip-link, ambient trio, page header,
  `hr.shell-rule`) with the new shell → inside `main.page-main` and the
  inline controller `<script>` blocks, keep everything **byte-identical
  except** the `?v=` cache-bust tag strings and any `aria-label`s the shell
  change requires → verify the page's controller still finds every id it
  queries (grep the controller for `getElementById` and diff against the
  kept markup).
- The sidebar rail markup is identical across all four new pages and lands
  in all four in one commit (nav `<li>` roster unchanged — no new nav
  destinations; D6).

### 5.5 Root meta files

- `manifest.json`: `background_color`/`theme_color` → `#FFFEFA`
  (paper). Everything else unchanged (start_url `/chat`, icon path).
  Accepted residual (audit C risk 1): the manifest is single-valued, so an
  installed PWA opened in dusk shows a paper splash/title bar — recorded,
  not worked around (manifests carry no media queries).
- `favicon.ico`, `apple-touch-icon.png`: unchanged binaries.

## 6. Dusk variant (`html[data-theme="dark"]`) — authored, new

crm_mira has no dark mode; this port designs one in the paper language
(§3.2 records the invariant flip). **The ported recipes are not
automatically theme-safe** (audit B3 refuted the original "token overrides
only" claim): crm's components carry light-only literals —
`.slot-frame`/`.input-bar` `rgba(243,239,229,.88)`, `.bubble.assistant`
`rgba(239,235,227,1)`, the bubble emboss `text-shadow`/white insets,
the tactile button's `rgba(255,255,255,*)` border/inset pair, and the
`workspace-toast` surface `rgba(230,238,241,1)`. Those literals are
**tokenized, not copied** — new tokens with light values equal to crm's
literals and dusk overrides below — so every component rule reads only
tokens:

```
--paper: rgba(32,29,24,1)  --paper-2: rgba(38,34,28,1)  --paper-3: rgba(46,41,33,1)
--parchment: rgba(58,51,41,1)
--ink: rgba(240,233,220,.92)  --muted-ink: rgba(240,233,220,.64)
--faint-ink: rgba(240,233,220,.48)
--line-soft: rgba(210,196,168,.12)  --line: rgba(210,196,168,.18)
--line-strong: rgba(210,196,168,.26)
--highlight-inset: inset 0 1px 0 rgba(255,255,255,.06)
shadow tokens: same recipes at rgba(0,0,0,*) depths (warm-black)
grain: body::before switches to soft-light blend, opacity .5
  (multiply on near-black paper darkens to nothing)
icons: §4.6 dusk filter pair
--surface-compose:  light rgba(243,239,229,.88) | dusk rgba(52,46,38,.92)
--surface-bubble-assistant: light rgba(239,235,227,1) | dusk rgba(49,44,37,1)
--emboss-text:  light 0 1px 0 rgba(255,255,255,.30) | dusk 0 1px 0 rgba(255,255,255,.05)
--emboss-inset:  light inset 0 1px 0 rgba(255,255,255,.54) | dusk inset 0 1px 0 rgba(255,255,255,.07)
--button-border-highlight: light rgba(255,255,255,.22) | dusk rgba(255,255,255,.10)
--button-inset-highlight:  light rgba(255,255,255,.26) | dusk rgba(255,255,255,.08)
--surface-toast: light rgba(230,238,241,1) | dusk rgba(44,41,34,1)
```

Rule with teeth: the new style.css contains **no literal color value in any
component rule** — every color routes through `:root`/dusk tokens; R3 greps
the sheet for `rgba(255, 255, 255` / `rgba(2[0-9][0-9],` outside the two
-token blocks and expects zero hits.

Hue surfaces adapt automatically (they `color-mix` against `--paper`);
`--accent` unchanged (4,137,211 passes contrast on both papers) — **and the
new tokens above close the literal gap B3 enumerated**, so the amended
claim holds: dusk is two token blocks plus grain/icon settings, no
per-component dark rules. The settings Appearance tab needs no markup
change; only its description copy is checked for light-default phrasing
during implementation.

## 7. Frozen-JS exceptions (the only JS edits)

| File | Edit | Size |
|---|---|---|
| `assets/javascript/ui.js:27` | `ASSET_VERSION = 'ui-20261104'` | 1 line |
| `assets/javascript/core.js` | announcement-dismiss listener replacing the oldref inline `onclick` (find `#announcement-banner .system-alert-dismiss`; add `dismissing` class + hide on animationend) | ~6 lines, guarded by element presence |
| `assets/javascript/domain-knowledge.js` | `#domain-manage-btn` listener (`window.open('/domaindocs','_blank')`) replacing inline `onclick` | ~4 lines, guarded |
| `assets/javascript/events.js` | delegated `.ambient-suggestion[data-prompt]` → set `#chat_field` + submit (§5.2) | ~8 lines |
| `assets/javascript/theme.js:14-15` | docstring correction only (audit C5): the light-mode trigger is now `:root`-default with `[data-theme="dark"]` as the override — no behavior change; the file's contract statement must not contradict the flipped CSS | 2 lines |

No other module is touched. All five edits are additive listeners, constant
bumps, or comment corrections; load order and eval-time bindings unchanged.

## 8. Map and doc updates (same commit as the code)

| Map | Update |
|---|---|
| `ui/browser/AGENTS.md` | rewrite for the new shell (mat structure, ambient trio, artifact pane dormant+`:has()` restoration, thread-measure rule, sidebar-as-paper-rail); theme bullet: `:root`=paper, `[data-theme="dark"]`=dusk (the flipped invariant, with the no-JS-fallback note); cache-bust exception now covers three fonts; CSP note: chat page's two inline `onclick`s removed (strict-mode progress); pre-paint scripts, the supporting pages' inline controllers + their pre-existing inline handlers, and page inline `<style>` remain the blocker set (unchanged on supporting pages); `data-priority` residual removed |
| `ui/browser/assets/javascript/AGENTS.md` | ASSET_VERSION bump; the two new listeners (core.js, domain-knowledge.js, events.js ambient suggestions); note that all other modules are verbatim-copied from the pre-port tree |
| `ui/AGENTS.md` | Files section: `browser/` line now describes the paper design; add `browser.oldref/` line (parked reference copy of the neon client, kept for archaeology, served nowhere — one line); twin-code bullets unchanged (reskin did not touch twins) |
| Root `AGENTS.md` | Map registry row for `ui/browser/` description unchanged in substance; `ui/browser.oldref/` is covered by `ui/AGENTS.md` (no own map — parked copy) |
| `notes/` | this plan + verification ledger remain as the design record |

## 9. Verification plan (NO MOCKS — read `tests/AGENTS.md` + `writing-probes` before executing)

Executable on this checkout (no infra needed):

- **R1 boot check**: construct `main.py`'s file-check loop directly — all 7
  `UI_BROWSER_FILES` present in new tree; `/assets` directory exists with
  every referenced asset (enumerate `url()`, `src=`, `href=` across the four
  pages + style.css and diff against the tree).
- **R2 icon probe** (§4.6): stdlib PNG decode → mean opaque luminance per
  icon; decides the `--icon-*` filter pair. Recorded in the ledger.
- **R3 contract sweep** (publishes its enumeration): for every id in §3.6,
  assert exactly one element in the new chat HTML; for every class JS
  toggles/emits, assert a style.css rule exists; for every `?v=` tag in the
  four pages, assert it equals `ASSET_VERSION`; assert each of the four pages
  ships the pre-paint theme script and its `data-theme` handling matches
  `theme.js` expectations; assert **the chat page contains no inline
  `onclick=`** (supporting pages keep their pre-existing handlers per §3.4);
  assert the four heads match §5.4's head spec; assert script order §3.5.
- **R4 page-fetch probe** (audit C4: all four pages, not just chat):
  `TestClient` without lifespan → GET `/chat`, `/settings`, `/memories`,
  `/domaindocs` (each: 302 to `/v1/auth/local/session` under single mode),
  GET `/assets/style.css`, `/favicon.ico`, `/manifest.json`,
  `/apple-touch-icon.png` → 200s; `/` → 307 `/chat`. If infra is up
  (`tests/fixtures/live_infra.py:require`), run the full boot instead and
  fetch all four pages with the session-cookie round-trip (proves each
  page serves *and* its controller script tags resolve).
- **R5 WS turn probe** (only if `live_infra.require` passes; else reported
  UNVERIFIED, not skipped silently): mint token, open `/v1/ws/chat`, send a
  turn, observe `turn_started`/`assistant_delta`/`turn_complete` — proves
  the reskin served the same client without breaking the protocol path.

Human checks (delivered to operator after implementation): open all four
pages in light + dusk; send a message; open the three popovers; trigger
inactivity bar; verify grain, mat, composer width, thread measure.

## 10. Risk register / drift traps

1. **`#chat_field` must remain a textarea** — crm's contenteditable recipe is
   adapted to it. **No autosize exists in the JS** (audit A7) — the textarea
   is single-row and scrolls internally; do not invent an autosize, it would
   be new behavior the frozen modules never had.
2. **`#toolbar .rightside` selector** — the right toolbar container must keep
   class `rightside` or `ui.js` loses the toolcall/domain/queue indicators.
3. **Icons on paper** — light-on-transparent PNGs become invisible on cream;
   resolved by R2 probe + `--icon-*` filter pair before styling (§4.6).
4. **`:root` default flip** — a page whose pre-paint script never runs now
   renders paper (was: dark). Documented in maps (§8); runtime always sets
   the attribute, so only no-JS view changes.
5. **crm's dual desktop/mobile threads are not ported** — mira has one
   `#response_box`; crm's `#mobileThread`/`#chatThread` pattern is out.
6. **`prefers-reduced-motion` vs collapse animation** — the fall degrades to
   static but `onFallComplete` is JS-timed, so the outcome still renders;
   verified in R3/R5.
7. **`color-mix`/`oklch(from …)` browser floors** — same floors crm_mira
   already ships in production; no new requirement introduced.
8. **`hidden` vs `display:none`** — the dormant artifact pane uses the
   `hidden` attribute *and* an explicit `.artifact-pane[hidden]{display:none}`
   rule (some resets ignore `hidden` under display-bearing rules).
9. **Supporting-page style lives entirely in the shared sheet** (audit A6):
   there are no inline `<style>` blocks to re-token — the new `style.css`
   must re-author every supporting-page selector family (§5.4 coverage
   list) in the paper vocabulary, and R3 gates that coverage.
10. **`git mv` already staged** — oldref stays served nowhere; auditor C's
    repo-wide enumeration found no reference to browser file names, the
    cache-bust tag, or `Minni` outside `ui/` and `notes/` — nothing points
    at the moved tree.
11. **No-JS fallback is now paper, not dark** (audit C risk 2): intended —
    `:root` is the design's native mode. R3 asserts the pre-paint script
    textually on all four pages; a script-less render shows paper, which is
    the designed fallback, so no separate no-JS render probe is owed.
12. **Hiding mechanisms are element-specific and load-bearing** (audits
    A2/A11): inline `style="display:none"` for the announcement banner and
    the repulsion button (JS clears inline style); `.hidden` class for
    `#queue-indicator`, `#new-message-toast`, `#inline-history-container`
    (JS toggles the class). Swapping the mechanism for an element kills
    the feature silently.
13. **Frozen-JS visual quirks on paper, accepted** (audit A design risks):
    the send-dissolve fades text toward `rgba(255,255,255,α)` (authored for
    black) — on cream it reads as a quick vanish; the text projectile flies
    −150px inside the mat (`overflow:hidden` clips only at the mat edge,
    which it does not reach) — both verified in human visual checks, not
    edited (frozen JS).
14. **`#response_box` owns the scroll** (audit A10): `history.js` roots its
    IntersectionObserver on it and `messaging.js` writes its `scrollTop`
    directly — the thread card must not take `overflow` from it.

## 11. Verification ledger (blind audit results)

_Blind audit results and dispositions. Amendments are already folded into the
sections above; this ledger records what was found and how each was resolved._

### Auditor C — system contracts (complete; 5 findings, 2 risks)

| # | Sev | Finding | Disposition |
|---|---|---|---|
| C1 | DRIFT | "two inline onclicks" — domaindocs alone carries 30; R3 assertion contradicted §5.4 verbatim-preserve | §3.4 rewritten (chat-only removal, supporting pages preserved surface); R3 rescoped; §8 map text corrected |
| C2 | GAP | frozen `core.js:199` embeds `font-family:'Minni'` — "dropped everywhere" unachievable under frozen-JS rule | accepted residual, recorded in D4/§4.5: easter egg renders in Georgia serif fallback (fits the paper language); core.js untouched |
| C3 | GAP | supporting-page heads unspecified → oldref dark metas would be copied | §5.4 now carries the full four-page head spec |
| C4 | GAP | R4 never fetched settings/memories/domaindocs | R4 rewritten: all four pages + all meta files |
| C5 | NIT | theme.js:14-15 docstring goes false after the `:root` flip | fifth named JS exception: docstring-only correction (§7) |
| C-r1 | risk | manifest `theme_color` single-valued — dusk PWA splash stays paper | accepted residual, recorded in §5.5 |
| C-r2 | risk | no-JS fallback claim unprobed | paper is the intended fallback; R3 asserts script presence; recorded in §10.11 |

Clean verifications worth keeping: repo-wide enumeration shows **no**
reference to browser file names / `ui-20261012` / `Minni` outside `ui/` and
`notes/` (deploy, scripts, tests, self-test, install.sh, README all clean);
cache-bust bump to `ui-20261104` is provably complete (all JS-injected URLs
build from `ASSET_VERSION`; no second constant exists); the `:root` flip
needs no settings-page change (`#appearance-theme` binds only
`miraGetTheme/miraSetTheme`, mode-agnostic); `skip-nav` → `.skip-link` rename
is JS-safe.

### Auditor A — DOM/JS contract (complete; 12 findings, 2 risks; all modules + 4 oldref pages read end-to-end)

| # | Sev | Finding | Disposition |
|---|---|---|---|
| A1 | BLOCKER | §5.4 script roster omitted `tool-config.js` (settings) and `domain-knowledge.js` (domaindocs) → controller-killing `ReferenceError` | §5.4 now carries exact per-page rosters |
| A2 | BLOCKER | `[hidden]` on announcement banner survives `banner.style.display=''` → banner dead | banner hides with inline `style="display:none"` (§5.1, §3.6) |
| A3 | BLOCKER | `:has(#response_content:empty)` never true (welcome message + HTML comments defeat `:empty`) → idle overlay dead | visibility re-keyed to `:has(#welcome-message)` with verified lifecycle (§5.2) |
| A4 | BLOCKER | inline-onclick contradiction on domaindocs | converges with C1 — resolved in the C round (§3.4/R3 rescoped) |
| A5 | GAP | missing classes: `blur-fresh/-recent/-older/-stale`, session-bar `warning`/`urgent`, `#welcome-message`, `#session-header` | added to §3.6 toggle/emitted sets + §4.3 rows |
| A6 | GAP | supporting pages have **no** inline `<style>` — "re-token" mechanism impossible; sheet rewrite owns their styling | §5.4 rewritten: coverage list + R3 coverage gate |
| A7 | DRIFT | `#ghost-text` attributed to events.js wrongly; **no autosize exists** anywhere | §3.6/§4.3/§10.1 corrected — ghost-text marked inert, autosize claim removed |
| A8 | GAP | `.converted` collapse-glyph font unspecified; Minni in success HTML | `.converted` authored in paper (§4.3); Minni residual already in D4 (C2) |
| A9 | GAP | `sidebar.js` hard-codes `SIDEBAR_WIDTH=250` + body margin shift — unstated layout constraint | §4.3 sidebar row now pins `position:fixed; width:250px` and the body-shift mechanism |
| A10 | GAP | `#response_box` must remain the scroll container (IntersectionObserver root + direct scrollTop writes) | §4.3 chat-shell row + §10.14 |
| A11 | GAP | repulsion button `[hidden]` ambiguity → feature dead | inline `style="display:none"` (§5.1) + general hiding-mechanism rule (§3.6) |
| A12 | NIT | queue-indicator cloud-error img dropped; `.page-main` skip-link a dead fragment | img restored to copy notes; skip-link targets `#main-content` carried on `.page-main` (§5.4) |
| A-r1 | risk | projectile clip under mat `overflow:hidden` | unreachable — flight stays inside the mat; noted §10.13 |
| A-r2 | risk | white-alpha text dissolve reads as instant vanish on paper | accepted residual, human visual check; §10.13 |

Clean verifications worth keeping: the §3.6 **id table is complete** (all 42
ids re-derived and matched); §3.5 script order matches oldref tag-for-tag;
`data-indicator` values confirmed; §3.7 twins re-verified in source; all §7
JS edits mechanically feasible (announcement listener coexists with
messaging.js's own `{once:true}` listener; oldref domain button had no id, so
`#domain-manage-btn` is a clean markup addition); session-status-bar inserts
as `#compose_bar` first child and works under the new tree; memories/settings
controllers fully inside "preserved verbatim" scope; theme flip JS-safe.

Hue surfaces adapt automatically (they `color-mix` against `--paper`);
`--accent` unchanged (4,137,211 passes contrast on both papers) — **and the
new tokens above close the literal gap B3 enumerated**, so the amended
claim holds: dusk is two token blocks plus grain/icon settings, no
per-component dark rules. The settings Appearance tab needs no markup
change; only its description copy is checked for light-default phrasing
during implementation.

### Auditor B — design fidelity (complete; 9 findings, 2 risks; crm stylesheet verified value-by-value, overlay claim verified empirically in headless Chromium)

| # | Sev | Finding | Disposition |
|---|---|---|---|
| B1 | BLOCKER | `:empty` never true (welcome message populates `#response_content` at init) | converges with A3 — resolved by the `:has(#welcome-message)` re-key (§5.2); `#welcome-message`/`#session-header` also added to §3.6 |
| B2 | BLOCKER | crm's `.ambient-overlay{z-index:-1}` paints it behind `.chat-shell`'s opaque background — **crm's own overlay never renders in crm** (verified empirically) | deliberate deviation: ours uses `z-index:0` + explicit anchor (§4.3, §5.2) |
| B3 | BLOCKER | dusk "tokens-only" claim false — slot-frame/input-bar/bubble-emboss/button-highlight/toast literals are light-only | §6 amended: six new `--surface-*/--emboss-*/--button-*` tokens carry crm's light literals + dusk values; "no literal color in component rules" rule with an R3 grep gate |
| B4 | DRIFT | `:has()` restoration dropped the composer into grid r2c1 (auto-placement), not crm's chat column | §5.3 rewritten with explicit `grid-template-areas` in both states |
| B5 | DRIFT | "content-visibility pattern from crm" does not exist — crm toggles class + aria from JS | §5.2 already re-keyed by A3; deviation from crm's JS-toggled contract recorded (pure-CSS display toggle) |
| B6 | DRIFT | send button is a 42px rounded square (`--radius-control`), never circular | §4.3 row corrected |
| B7 | DRIFT | eight §4 line references pointed at neighboring rule sets (values themselves correct) | all refs corrected (header :298-336, chat-header :581-596, eyebrow :520-528, hr :262-269, skip-link :245-259, body.app-shell :199-202, overlay :2745-2786, bubble :653-672/:683-689) |
| B8 | GAP | segment-summary thread furniture had no recipe | §4.3 row added: crm `.segment-sentinel` pill :2235-2268 applied to mira's `inline-history-segment-*` classes |
| B9 | NIT | dusk meta theme-color `#1D1A15` ≠ dusk `--paper` `#201D18` | meta pair unified on `#201D18` (§5.1, §5.4) |
| B-r1 | risk | toast recipe deltas unstated (crm uses `[hidden]` attribute + absolute card-anchor; mira uses `.hidden` class) | §4.3 toast row now names the deltas |
| B-r2 | risk | overlay anchor geometry wrong under re-parenting | overlay moved into `#compose_bar` with explicit anchor spec (§5.2) |

Clean verifications worth keeping: every §4.1 token value verified exact
against style.css:7-166 (incl. both grain data-URIs and all seven hue
mix/oklch derivations); the §4.2 grain/mat/trio mechanisms confirmed at
their cited lines; reduced-motion block content confirmed; the 720px crm
block is billing-only (correctly excluded); crm's card-document/viewcard
palettes, `.dragging-attachment`, `.assistant-loading`, `.jump-to-recent`,
`.still-yielding`, `.draft-queue` all judged out-of-scope with cause; the
oldref body/page-main overflow reset matches crm's shell reset (supporting
pages will not strand content).

### Convergence record

- `:empty` overlay defect: A3 + B1, two blind passes, same mechanism, same
  trace (`messaging.js:showWelcomeMessage`).
- Inline-onclick contradiction: C1 + A4, two blind passes, same page
  (domaindocs), same resolution.
- All three passes are complete; the plan sections above carry every
disposition; implementation may begin on this plan.

## 12. Build order and per-step gates

Step 0 — orientation (no file changes):
- Read `tests/AGENTS.md` end-to-end (mandatory before ANY probe) and load the
  `writing-probes` skill. Load `comment-discipline` before writing the JS
  edits' comments; `maintaining-agentsmd-maps` before the §8 map edits.
- Re-read §3.6 (hook inventory), §5.1 (chat tree), Appendix A (snippets).

Step 1 — icon probe (§9 R2, before any styling):
- Run the §4.6/Appendix A icon luminance probe over every PNG in
  `ui/browser/assets/images/`. Record the table in the session log; it
  decides the `--icon-*` filter pair values (light glyphs →
  `filter: brightness(0)` light / dusk invert; any dark-inked icon opts out
  individually).

Step 2 — `ui/browser/assets/style.css` (the one new stylesheet):
- Build in this order, all values from §4.1-§4.6 + crm source lines:
  @font-face ×3 → `:root` paper tokens → `[data-theme="dark"]` dusk tokens
  (incl. the six `--surface-*/--emboss-*/--button-*` pairs from §6) →
  base reset + `body`/`body.app-shell` + `body::before` grain → ambient trio
  → `.skip-link` → `.app` mat + `.page-header` + `hr` + `.eyebrow` → sidebar
  rail/backdrop/pills (250px fixed, §4.3) → `.workspace` grid incl.
  `:has()` restoration (§5.3) → dormant `.artifact-pane`/`.artifact-lane`/
  `.viewcard` → `.chat-shell` + `.chat-header` → thread stack
  (`#response_box` scroll container, measure cap, welcome/session-header/blur
  ages, bubbles, markdown blocks, segment pills, thinking drawer, tool-card,
  loading screen) → composer strip (`#compose_bar` slot-frame,
  `.input-wrapper`, `#chat_field`, `#send-button`, `#ghost-text`,
  `.ambient-overlay` with `z-index:0` + anchor, toolbar indicators,
  popovers) → `.session-status-bar` → toasts → modals (generic + location +
  repulsion) → supporting-page families under `.page-main` (§5.4 coverage
  list, family by family) → `.btn` family → scrollbars/focus-visible/icon
  filters → media queries (960/600/961) + reduced-motion block.
- Gate: every selector in §3.6's toggle/emitted sets and §5.4's coverage list
  has ≥1 rule; no literal color outside the two token blocks (the §6 R3
  grep).

Step 3 — `ui/browser/chat/index.html` (rebuilt, not copied):
- Build exactly the §5.1 tree. Copy aria-labels and the sidebar rail block
  from the oldref page; pre-paint script verbatim from Appendix A; head per
  §5.1; script tags per §3.5 with `?v=ui-20261104`.
- Gate: §9 R3 id sweep — every id in §3.6 exists exactly once;
  `#toolbar .rightside` present; hiding mechanisms per §3.6 (inline style vs
  `.hidden` class); no `data-priority`; no inline `onclick=` anywhere in the
  page; script order matches §3.5.

Step 4 — supporting pages (§5.4 copy mechanics, one page at a time,
  settings → memories → domaindocs):
- Gate per page: controller id-grep diff (every `getElementById`/
  `querySelector` in the inline controller resolves in the kept markup);
  script roster per §5.4; head per §5.4 spec; `?v=ui-20261104` on every tag.

Step 5 — the five JS edits (§7, snippets Appendix A):
- `ui.js` ASSET_VERSION bump; `core.js` announcement listener;
  `domain-knowledge.js` manage-listener; `events.js` ambient-suggestion
  listener; `theme.js` docstring correction. Nothing else in the JS tree.
- Gate: `rg -n "ui-20261012" ui/browser/` → zero hits;
  `rg -c "onclick=" ui/browser/chat/index.html` → 0.

Step 6 — root meta: `manifest.json` theme/background → `#FFFEFA` (§5.5).

Step 7 — static probes (§9 R1 + R3 in full, publish the enumerations;
  report per the writing-probes EXECUTED/UNVERIFIED discipline):
- R1: all 7 `UI_BROWSER_FILES` present; every `url()`/`src`/`href` across
  the four pages + style.css resolves inside `ui/browser/`.
- R3: the full contract sweep (§9 as amended by C4/A5).

Step 8 — serving probes (R4; R5 only under `live_infra.require`):
- R4 first tries `TestClient(create_app())` WITHOUT lifespan: `/chat`,
  `/settings`, `/memories`, `/domaindocs` (302 single-mode gate),
  `/assets/style.css`, `/favicon.ico`, `/manifest.json`,
  `/apple-touch-icon.png` (200s), `/` (307 → `/chat`). If `import main`
  itself requires unavailable infra (Vault/DB), report R4 UNVERIFIED-BLOCKED
  with the failing import named — do NOT substitute a simulated probe.
- R5 (WS turn) only if infra passes the gate; else report UNVERIFIED.

Step 9 — maps (§8 table) + this plan's ledger updated with probe outcomes.

Step 10 — hand the operator the human visual checklist (§9) and report.

Do not commit unless the operator asks; when asked: semantic prefix,
explicit paths only, ROOT CAUSE/SOLUTION RATIONALE body, and the post-commit
summary per the root map's Git Workflow.

## 13. Builder's checklist (the do-not-forget compression)

- [ ] `ASSET_VERSION = 'ui-20261104'` in ui.js AND every `?v=` tag in all
      four pages AND every preload — one generation, no stragglers.
- [ ] Preloads: THREE fonts (`IBM_Plex_Mono`, `Roboto`, `Noto_Emoji`),
      untagged, matching `@font-face` srcs exactly. `Minni` gone from
      `@font-face`/preloads (the `core.js:199` `'Minni'` string is an
      accepted serif fallback, not a file to restore).
- [ ] Viewport: `width=device-width, initial-scale=1, viewport-fit=cover` —
      NO `maximum-scale=1`, NO `user-scalable=no` (all four pages).
- [ ] Dual `meta theme-color` (light `#FFFEFA` / dark `#201D18`),
      `apple-mobile-web-app-status-bar-style` → `default` (all four).
- [ ] Hiding mechanisms (§3.6 rule): announcement banner + repulsion
      button = inline `style="display:none"`; queue-indicator/new-message-
      toast/inline-history-container = `.hidden` class. Never `[hidden]`
      where JS clears inline style.
- [ ] `#chat_field` is a `<textarea>` — no autosize, single row, scrolls
      internally; `#ghost-text` carried as inert markup.
- [ ] `#toolbar` keeps id + `.rightside` child; containers keep oldref
      class names; `data-priority` dropped.
- [ ] `#compose_bar form` wraps the input row; `#send-button`
      `type="submit"`; queue-indicator keeps the `cloud-error.png` img.
- [ ] Sidebar: `position:fixed; width:250px`; never fight the JS's
      `body.style.marginLeft` shift; rail markup identical across 4 pages.
- [ ] `#response_box` keeps `overflow-y:auto` + bounded height (the scroll
      container); `.chat-shell` takes chrome only.
- [ ] Thread measure `min(72ch,100%)` on `#response_content` +
      `.inline-history-container`; composer spans full mat width.
- [ ] Idle overlay: inside `#compose_bar`, `z-index:0`, anchor
      `bottom:calc(100% + var(--space-4)); left:50%; translateX(-50%)`,
      visibility `.workspace:has(#welcome-message) .ambient-overlay` (NOT
      `:empty`).
- [ ] Artifact pane ships `hidden` + `.artifact-pane[hidden]{display:none}`;
      grid uses `grid-template-areas` both states (§5.3).
- [ ] No literal colors outside the two token blocks; dusk tokens cover the
      six surface/emboss pairs; `--icon-*` filters per the R2 probe.
- [ ] Chat script order §3.5 exactly; supporting rosters §5.4; sidebar.js's
      late-bound `window.*` reads untouched.
- [ ] `.page-main` also carries `id="main-content"`; skip-links target it
      on the three supporting pages, `#response_box` on chat.
- [ ] Announcement-banner blink keyframes stay (page `<style>`, not script);
      announcement button has NO inline `onclick` (core.js listener).
- [ ] `#domain-manage-btn` id added to the manage button; no inline
      `onclick` (domain-knowledge.js listener).
- [ ] domaindocs/settings/memories: inside `.page-main` + controller scripts
      byte-identical except `?v=` tags (the 30 pre-existing inline handlers
      in domaindocs stay — §3.4).
- [ ] `ui/browser/AGENTS.md` is WRITTEN FRESH (it moved with oldref); §8
      table drives all map updates, same commit as the code.

## Appendix A — verbatim snippets

**A.1 Pre-paint theme boot script** (inline in every `<head>`, copied
verbatim from oldref `chat/index.html:7-11`; theme.js takes over after):

```html
<script>
/* Theme bootstrap: resolve Appearance preference before paint to avoid FOUC.
   theme.js (loaded below) takes over for matchMedia subscription + setter. */
(function(){try{var m=localStorage.getItem('mira-theme');var t=(m==='light'||m==='dark')?m:(window.matchMedia&&window.matchMedia('(prefers-color-scheme: light)').matches?'light':'dark');document.documentElement.setAttribute('data-theme',t);}catch(e){}})();
</script>
```

**A.2 `ui.js` — the one-line bump** (line 27):

```js
const ASSET_VERSION = 'ui-20261104';
```

**A.3 `core.js` — announcement dismiss listener** (replaces the oldref
inline `onclick`; place where core.js attaches its other DOM listeners,
after `elements` capture; coexists with messaging.js's own `{once:true}`
listener on the same button):

```js
const announcementDismiss = document.querySelector('#announcement-banner .system-alert-dismiss');
if (announcementDismiss) {
    announcementDismiss.addEventListener('click', () => {
        const banner = announcementDismiss.parentElement;
        banner.classList.add('dismissing');
        banner.addEventListener('animationend', () => {
            banner.style.display = 'none';
        }, { once: true });
    });
}
```

**A.4 `domain-knowledge.js` — manage button** (the new markup gives the old
inline-onclick button `id="domain-manage-btn"`):

```js
const manageBtn = document.getElementById('domain-manage-btn');
if (manageBtn) {
    manageBtn.addEventListener('click', () => window.open('/domaindocs', '_blank'));
}
```

**A.5 `events.js` — ambient suggestions** (delegated; the overlay lives in
`#compose_bar`; `elements.messageInput` is the cached `#chat_field`):

```js
document.addEventListener('click', (event) => {
    const suggestion = event.target.closest('.ambient-suggestion[data-prompt]');
    if (!suggestion) return;
    elements.messageInput.value = suggestion.getAttribute('data-prompt');
    const form = document.querySelector('#compose_bar form');
    if (form) form.requestSubmit();
});
```

Verify during implementation that events.js binds submit on the form (so
`requestSubmit()` rides the same path as typing + Enter) — read its submit
wiring before finalizing the listener.

**A.6 `theme.js` — docstring correction** (lines 14-15; behavior untouched):
the light-mode trigger is the `:root` paper default; `[data-theme="dark"]`
is the override. Reword the two lines to state exactly that.

**A.7 Icon luminance probe** (R2, stdlib only; if `python3 -c "import PIL"`
succeeds locally, a PIL mean-luma one-liner replaces this): decode each
PNG (`struct` chunk walk → `zlib.decompress` on concatenated IDAT →
un-filter scanlines, filters 0-4), average the luminance of pixels with
alpha > 0. Decision rule: mean > 0.5 → light glyph → needs the `--icon-*`
filter pair (`brightness(0)` light / dusk `invert(1) brightness(.85)`);
mean ≤ 0.5 → dark ink → no filter. `logo.png` follows the same rule.
Report per-icon results; they set the token values in Step 2.
