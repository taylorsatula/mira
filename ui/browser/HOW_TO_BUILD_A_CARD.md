# How to Build a Card

A card is one successful `viewcard_tool` call: an immutable block the model puts beside the conversation. On a wide screen it goes in the artifact pane, and on a narrow one under the tool call that produced it. The terminal client does not render cards; it shows the call as an ordinary tool row.

Before adding a card type, check whether a `content` card already covers it. A content card takes the model's own text, markdown, or HTML (inside a fixed allowlist, rendered in a shadow root), so most one-off layouts need no new type. Build a type when one data shape should look the same every time it appears and the model should fill in fields rather than write markup.

## How a card travels

```
model calls viewcard_tool(card_type, title, data, actions, ...)
  └─ tools/implementations/viewcard_tool.py validates the request against the
     card_type's Pydantic model and returns {"success": true, "card": {...}}
        └─ that dict is the tool result, serialized once by cns/services/tool_loop.py
           ├─ live:    the `tool` frame's tool_completed `result`
           └─ reload:  the history row whose metadata.tool_name is viewcard_tool
              └─ messaging.js:renderToolCall → ViewCards.slotMarkup(part)
                 parses the result, registers the card, emits an empty <card-slot>
                 └─ cards.js:syncViewcards builds the card and places it
```

Nothing else on the server knows a card exists: there is no card table, no card frame, and no card endpoint. The thread is the record. A card is present exactly while the tool call that produced it is in the rendered thread, so paging, `context_reset`, reply rewrites, and segment collapse need no card-specific handling.

## The three edits for a new type

All three land in one commit, followed by the cache-bust bump.

### 1. Server data model (`tools/implementations/viewcard_tool.py`)

- Add a `CardDataModel` subclass. It inherits `extra="forbid"`, so a misspelled field is refused rather than dropped. Put the model-facing guidance in each `Field(description=...)`, because that text is what the model reads.
- Add the model to the `StructuredCardData` union, add the type name to `ViewcardRequest.card_type`'s `Literal` and its description, and register it in `_DATA_MODEL_BY_CARD_TYPE`. The union picks a member by shape, and `validate_card_payload` re-validates against the card_type's own model. That re-validation only works if the mapping has the entry.
- Refuse in a `model_validator` anything the renderer could not draw, the way `CalendarCardData` refuses a dot outside the visible range. A refusal comes back to the model as a tool error it can correct, while a renderer failure only shows the user a broken card.

### 2. Browser renderer (`ui/browser/assets/javascript/cards.js`)

- Add the type to `VIEWCARD_TYPES` and a `case` to `renderViewcardBody`.
- Write `renderXCard(data)`. It returns one element and throws `TypeError` on data it cannot draw. `buildViewcard` catches the throw and shows the card's title with a one-line failure note, so one bad card never takes the lane down.
- Build with `document.createElement` and `textContent` (`cardDocElement` is the shorthand). Never put model text into `innerHTML`: the only place model markup is allowed is the content card's shadow root, behind the server allowlist and DOMPurify.
- No inline `style` values. Layout lives in `style.css`.

### 3. Hue (`ui/browser/assets/style.css`)

A typed card reads one hue family through three variables:

```css
.viewcard[data-card-type="yourtype"] {
  --card-hue: var(--purple);
  --card-surface: var(--purple-surface);
  --card-ink: var(--purple-ink);
}
```

Then add the type to the selector list that derives `--card-label-ink`, `--card-border`, `--card-border-strong`, and `--card-wash` and sets the card's background, and to the list that tightens `.viewcard-body` padding. Use only the token families (`--blue`, `--green`, `--yellow`, `--orange`, `--red`, `--purple`, `--pink`). Their surfaces and inks are restated for dusk, so a card built on them follows the theme with no rule of its own. A literal colour does not follow it.

### Then

Bump `ui.js:ASSET_VERSION` and every `?v=` tag on all four pages (`ui/browser/AGENTS.md`, Cache-bust). Add the type to the `simple_description` and the tool `description` if the model should know when to reach for it.

## Primitives already in the sheet

These are the classes `.card-doc` and its children provide. Each one reads the `--card-*` variables and falls back to neutral ink for the content card, which sets none.

| class | use |
|---|---|
| `.card-doc` | the inner paper every typed body sits on: grid, gap, border, grain |
| `.card-doc-row` | seal-and-copy row (confirmation, notification) |
| `.card-doc-header` | label + title on the left, meta on the right, ruled underneath |
| `.card-doc-identity` | the shrinking left column of a header |
| `.card-doc-meta` | right-aligned stack of small labels |
| `.card-doc-label` | uppercase micro-label in the card's label ink |
| `.card-doc-title` | the large identity line |
| `.card-doc-message` / `-strong` | one sentence of body copy (two classes deep so the thread's paragraph margins do not reach an inline card) |
| `.card-doc-seal` | 44px round glyph on the card surface |
| `.calendar-grid` and `.calendar-*` | the seven-column day grid with dots and today's ring |

crm_mira's sheet has more (monogram, wash, tag pills, two-column details, totals). They were left out because no mira card uses them. Port one together with the first card that needs it.

## Limits every card carries

- Size: `run()` refuses a card whose serialized result exceeds `orchestrator.TOOL_RESULT_MAX_CHARS`. The orchestrator truncates a longer persisted result mid-JSON, so the card would render live and then disappear on reload.
- Actions: each action is a label and a prompt, and pressing it sends the prompt as the user's next message (`messaging.js:sendCardAction`). Buttons are disabled while a turn runs and on a superseded card.
- Supersession: `supersedes_card_id` marks an older card superseded while the newer one is in the thread. The model gets card ids from earlier results in its context. An id it never saw matches nothing and does nothing.
- Content cards: the client allowlist and URL rules in `rich-content.js` are the twin of the server's in `viewcard_content.py`. Widen both in one commit, or the browser silently strips what the server accepted. The server validates its own canonical output a second time, so a serializer quirk cannot hand the browser markup that was never checked.

## Checking a new type

There is no test suite. Drive `ViewcardTool.run()` from a scratch script for the accept and refuse cases, then put those real results through `ViewCards.slotMarkup` on a static page that loads `style.css`, `purify.min.js`, `rich-content.js`, and `cards.js` (with `elements.responseBox` defined). Look at it wide and narrow, on paper and dusk, and with the card both expanded and collapsed.
