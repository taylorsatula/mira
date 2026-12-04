/**
 * CARDS.JS - model-authored cards: the artifact lane, or inline on a narrow screen
 *
 * PURPOSE:
 * Builds the cards `viewcard_tool` returns and keeps them where the reader can
 * see them: in the artifact pane on a wide screen, and under the tool call
 * that produced each one on a narrow screen, where style.css hides the pane. A
 * card is a successful viewcard_tool result, `{"success": true, "card":
 * {...}}`, read from the same string the tool-call pill shows. No server code
 * knows about any of this.
 *
 * THE THREAD IS THE SOURCE OF TRUTH:
 * messaging.js:renderToolCall asks `ViewCards.slotMarkup(part)` for every tool
 * call it renders, live or from history. For a successful viewcard_tool result
 * that registers the card's data and returns an empty `<card-slot>` naming the
 * card_id, placed inside the tool-call element. The slot is a custom element
 * because messaging.js's markdown sanitizer does not allow one: reply text
 * cannot forge a slot that would steal a card's place or outlive its call. `sync` walks the slots in
 * document order and makes the cards match: one card per card_id, in thread
 * order, built the first time its slot appears, removed when its slot leaves.
 * Every path that rewrites the thread therefore moves the cards with it: a
 * history page adds older ones, a live result adds the newest, context_reset
 * removes the voided attempt's, showResponse keeps the ones its rewrite keeps,
 * and a segment collapse takes the collapsed reply's. The lane holds exactly
 * what the loaded thread holds.
 *
 * WHEN SYNC RUNS:
 * A MutationObserver on #response_box runs it after any rewrite. The two
 * writers that measure the thread right after writing it, history paging (scroll
 * anchoring) and a live tool result (follow-newest), call `ViewCards.sync()`
 * themselves first: the observer runs a microtask later, and on a narrow screen
 * an inline card changes the height they measure. In steady state sync makes no
 * DOM change, so its own moves end in one no-op pass, not a loop.
 *
 * STATE THE THREAD DOES NOT HOLD:
 * Pin and expansion live on the card element. A rewrite that keeps the slot
 * keeps the element and its state; a slot that leaves and comes back gets a
 * fresh element. The newest card opens expanded and every other card is built
 * collapsed; when a newer card arrives, or the reader expands one, the newest
 * other expanded card that is not pinned collapses (one open card at a time
 * unless pinned). A newly built newest card is scrolled into view in the lane.
 * The entrance animation runs once per element: a card moved between the lane
 * and a slot, or re-homed by a rewrite, does not fade in again.
 *
 * ACTIONS AND SUPERSESSION:
 * An action button sends its prompt as the user's next message through
 * messaging.js:sendCardAction. Buttons are disabled while a turn is in flight
 * (`setBusy`, from messaging.js:setGenerating) and on a superseded card. A card
 * is superseded when a newer card in the thread names it in
 * `supersedes_card_id`; this is recomputed on every sync, so a superseding card
 * voided by context_reset releases the older one.
 *
 * DEPENDENCIES:
 * - core.js: elements (responseBox)
 * - rich-content.js: renderRichContent
 * - messaging.js: window.sendCardAction (read at click time)
 *
 * DEPENDENTS:
 * - messaging.js (slotMarkup, sync, setBusy)
 * - history.js (sync)
 *
 * LOAD ORDER:
 * After core.js and rich-content.js, before messaging.js.
 */

// CROSS-FILE-COUPLING: tools/implementations/viewcard_tool.py names the tool
// and builds card_id as "vcd_" + uuid4().hex. slotMarkup interpolates the id
// into markup unescaped on the strength of this pattern.
const VIEWCARD_TOOL_NAME = 'viewcard_tool';
const VIEWCARD_ID_PATTERN = /^vcd_[0-9a-f]{32}$/;
const VIEWCARD_TYPES = new Set(['content', 'confirmation', 'notification', 'calendar']);
const VIEWCARD_NOTIFICATION_ICONS = { info: 'i', success: '✓', warning: '!', error: '✕' };
// CROSS-FILE-COUPLING: style.css hides .artifact-pane at this same width. A
// card placed in the lane past it is invisible, so the two must move together.
const VIEWCARD_NARROW_QUERY = window.matchMedia('(max-width: 960px)');
const VIEWCARD_SVG_NS = 'http://www.w3.org/2000/svg';

const ViewCardState = {
	dataById: new Map(),   // card_id -> validated card, for every result rendered this page load
	nodesById: new Map(),  // card_id -> <article>, while a slot in the thread names it
	order: [],             // card_ids in thread order at the last sync
	busy: false            // a turn is in flight
};

const viewcardPane = document.querySelector('.artifact-pane');
const viewcardLane = document.getElementById('artifactLane');

// ========================================
// RESULT → CARD
// ========================================

// What is wrong with a parsed card's envelope, or null. Each type's data is
// checked by its renderer, which throws.
function viewcardProblem(card) {
	if (!card || typeof card !== 'object') return 'no card object';
	if (typeof card.card_id !== 'string' || !VIEWCARD_ID_PATTERN.test(card.card_id)) return 'malformed card_id';
	if (!VIEWCARD_TYPES.has(card.card_type)) return `unknown card_type ${String(card.card_type)}`;
	if (typeof card.title !== 'string' || card.title === '') return 'no title';
	if (!card.data || typeof card.data !== 'object' || Array.isArray(card.data)) return 'data is not an object';
	if (card.supersedes_card_id != null && typeof card.supersedes_card_id !== 'string') return 'supersedes_card_id is not a string';
	if (!Array.isArray(card.actions)) return 'actions is not an array';
	for (const action of card.actions) {
		if (!action || typeof action.label !== 'string' || !action.label
			|| typeof action.prompt !== 'string' || !action.prompt) {
			return 'an action lacks label or prompt';
		}
	}
	return null;
}

// The card in one viewcard_tool result string, or null when there is none.
function viewcardFromResult(output) {
	let result;
	try {
		result = JSON.parse(output);
	} catch (error) {
		console.error('viewcard_tool result is not JSON; no card shown:', error);
		return null;
	}
	const card = result ? result.card : null;
	const problem = viewcardProblem(card);
	if (problem) {
		console.error(`viewcard_tool result holds no usable card (${problem}); no card shown`);
		return null;
	}
	return card;
}

/**
 * The slot markup for one rendered tool call: an empty string unless the part
 * is a successful viewcard_tool result. A running call (output still '')
 * yields nothing; its re-render on completion yields the slot.
 */
function viewcardSlotMarkup(part) {
	if (part.name !== VIEWCARD_TOOL_NAME || !part.ok) return '';
	if (typeof part.output !== 'string' || part.output === '') return '';
	const card = viewcardFromResult(part.output);
	if (!card) return '';
	ViewCardState.dataById.set(card.card_id, card);
	return `<card-slot data-card-id="${card.card_id}"></card-slot>`;
}

// ========================================
// SYNC
// ========================================

function syncViewcards() {
	// The first slot naming a card_id places it; a repeat (one exchange shown
	// twice) is left empty.
	const slots = new Map();
	for (const slot of elements.responseBox.querySelectorAll('card-slot[data-card-id]')) {
		const id = slot.dataset.cardId;
		if (!slots.has(id) && ViewCardState.dataById.has(id)) slots.set(id, slot);
	}

	for (const [id, node] of ViewCardState.nodesById) {
		if (slots.has(id)) continue;
		node.remove();
		ViewCardState.nodesById.delete(id);
	}

	const order = [...slots.keys()];
	const newest = order[order.length - 1];
	let newestCreated = false;
	for (const id of order) {
		if (ViewCardState.nodesById.has(id)) continue;
		const node = buildViewcard(ViewCardState.dataById.get(id));
		ViewCardState.nodesById.set(id, node);
		if (id === newest) {
			newestCreated = true;
		} else {
			setViewcardCollapsed(node, true);
		}
	}
	ViewCardState.order = order;
	if (newestCreated) collapsePreviousViewcard(newest);

	applyViewcardSupersession(order);
	placeViewcards(order, slots);
	if (newestCreated && !VIEWCARD_NARROW_QUERY.matches) {
		revealInLane(ViewCardState.nodesById.get(newest));
	}
}

// Scroll the lane the least distance that shows `node`: its top when it is
// taller than the lane or sits above the view, its bottom when it sits below.
function revealInLane(node) {
	const lane = viewcardLane.getBoundingClientRect();
	const card = node.getBoundingClientRect();
	if (card.top < lane.top || card.height > lane.height) {
		viewcardLane.scrollTop += card.top - lane.top;
	} else if (card.bottom > lane.bottom) {
		viewcardLane.scrollTop += card.bottom - lane.bottom;
	}
}

function placeViewcards(order, slots) {
	if (VIEWCARD_NARROW_QUERY.matches) {
		for (const id of order) {
			const slot = slots.get(id);
			const node = ViewCardState.nodesById.get(id);
			if (node.parentNode !== slot) slot.append(node);
		}
	} else {
		// Walk the lane once, moving only the cards that are out of place, so a
		// card already in position is never re-inserted.
		let cursor = viewcardLane.firstElementChild;
		for (const id of order) {
			const node = ViewCardState.nodesById.get(id);
			if (node === cursor) {
				cursor = cursor.nextElementSibling;
				continue;
			}
			viewcardLane.insertBefore(node, cursor);
		}
	}

	// The pane takes its grid column only while it shows a card; on a narrow
	// screen the cards are in the thread, so the lane is empty and so is the pane.
	const empty = viewcardLane.childElementCount === 0;
	const emptyFlag = String(empty);
	if (viewcardLane.dataset.empty !== emptyFlag) viewcardLane.dataset.empty = emptyFlag;
	if (viewcardPane.hidden !== empty) viewcardPane.hidden = empty;
}

// Collapse the newest expanded card, other than `exceptId`, that is not pinned.
function collapsePreviousViewcard(exceptId) {
	for (let index = ViewCardState.order.length - 1; index >= 0; index -= 1) {
		const id = ViewCardState.order[index];
		const node = ViewCardState.nodesById.get(id);
		if (id === exceptId || !node || node.classList.contains('collapsed') || node.classList.contains('pinned')) {
			continue;
		}
		setViewcardCollapsed(node, true);
		return;
	}
}

function applyViewcardSupersession(order) {
	const position = new Map(order.map((id, index) => [id, index]));
	const newerById = new Map();
	order.forEach((id, index) => {
		const olderId = ViewCardState.dataById.get(id).supersedes_card_id;
		// Only a newer card supersedes; a later superseder overwrites an earlier one.
		if (olderId && position.has(olderId) && position.get(olderId) < index) newerById.set(olderId, id);
	});
	for (const id of order) setViewcardSuperseded(ViewCardState.nodesById.get(id), newerById.get(id) || null);
}

function setViewcardsBusy(busy) {
	ViewCardState.busy = busy;
	for (const node of ViewCardState.nodesById.values()) refreshViewcardActions(node);
}

// ========================================
// CARD CHROME
// ========================================

function buildViewcard(card) {
	const article = document.createElement('article');
	article.className = 'viewcard viewcard-entering';
	article.addEventListener('animationend', (event) => {
		if (event.target === article) article.classList.remove('viewcard-entering');
	});
	article.dataset.cardId = card.card_id;
	article.dataset.cardType = card.card_type;
	if (card.card_type === 'notification' && typeof card.data.level === 'string') {
		article.dataset.level = card.data.level;
	}

	const header = document.createElement('header');
	header.className = 'viewcard-header';
	const heading = document.createElement('h3');
	heading.textContent = card.title;
	const badge = document.createElement('span');
	badge.className = 'card-type-badge';
	badge.textContent = card.card_type;

	const pin = document.createElement('button');
	pin.type = 'button';
	pin.className = 'button-pin';
	pin.setAttribute('aria-pressed', 'false');
	pin.append(viewcardIcon('pin-icon', '0 0 24 24',
		'M12 17v5M9 3h6M10 3v4.5a3 3 0 0 1-1.1 2.3l-3.3 2.6c-.8.6-.3 1.9.7 1.9h11.4c1 0 1.5-1.3.7-1.9l-3.3-2.6A3 3 0 0 1 14 7.5V3'));
	setPinLabel(pin, card.title, false);

	const expand = document.createElement('button');
	expand.type = 'button';
	expand.className = 'card-expand';
	expand.append(viewcardIcon('card-expand-icon', '0 0 16 16', 'm4 6 4 4 4-4'));
	header.append(heading, badge, pin, expand);

	const body = document.createElement('div');
	body.className = 'viewcard-body';
	try {
		body.append(renderViewcardBody(card));
	} catch (error) {
		console.error(`Card ${card.card_id} could not be rendered:`, error);
		const failure = document.createElement('p');
		failure.className = 'card-doc-failure';
		failure.textContent = `This card could not be displayed: ${error.message}`;
		body.append(failure);
	}
	article.append(header, body);

	const actions = renderViewcardActions(card);
	if (actions) article.append(actions);

	expand.addEventListener('click', () => {
		const collapse = !article.classList.contains('collapsed');
		if (!collapse) collapsePreviousViewcard(card.card_id);
		setViewcardCollapsed(article, collapse);
	});
	pin.addEventListener('click', () => {
		const pinned = article.classList.toggle('pinned');
		setPinLabel(pin, card.title, pinned);
	});

	setViewcardCollapsed(article, false);
	refreshViewcardActions(article);
	return article;
}

function viewcardIcon(className, viewBox, pathData) {
	const icon = document.createElementNS(VIEWCARD_SVG_NS, 'svg');
	icon.classList.add(className);
	icon.setAttribute('viewBox', viewBox);
	icon.setAttribute('aria-hidden', 'true');
	const path = document.createElementNS(VIEWCARD_SVG_NS, 'path');
	path.setAttribute('d', pathData);
	icon.append(path);
	return icon;
}

function setPinLabel(pin, title, pinned) {
	const label = pinned ? `Unpin ${title}` : `Pin ${title} open`;
	pin.setAttribute('aria-pressed', String(pinned));
	pin.setAttribute('aria-label', label);
	pin.title = label;
}

function setViewcardCollapsed(card, collapsed) {
	const body = card.querySelector(':scope > .viewcard-body');
	const actions = card.querySelector(':scope > .viewcard-actions');
	const pin = card.querySelector('.button-pin');
	const expand = card.querySelector('.card-expand');
	card.classList.toggle('collapsed', collapsed);
	body.hidden = collapsed;
	if (actions) actions.hidden = collapsed;
	pin.hidden = collapsed;
	expand.setAttribute('aria-expanded', String(!collapsed));
	const title = card.querySelector('h3').textContent;
	expand.setAttribute('aria-label', `${collapsed ? 'Expand' : 'Collapse'} ${title}`);
}

function renderViewcardActions(card) {
	if (card.actions.length === 0) return null;
	const group = document.createElement('div');
	group.className = 'viewcard-actions';
	for (const action of card.actions) {
		const button = document.createElement('button');
		button.type = 'button';
		button.className = 'btn btn-secondary btn-sm card-action';
		button.textContent = action.label;
		button.addEventListener('click', () => window.sendCardAction(action.prompt));
		group.append(button);
	}
	return group;
}

function refreshViewcardActions(card) {
	const disabled = ViewCardState.busy || card.classList.contains('superseded');
	for (const button of card.querySelectorAll('.card-action')) {
		if (button.disabled !== disabled) button.disabled = disabled;
	}
}

// Mark `card` superseded by `newerId`, or clear the mark when `newerId` is null.
function setViewcardSuperseded(card, newerId) {
	const current = card.dataset.supersededBy || null;
	if (current === newerId) return;
	if (newerId === null) {
		card.classList.remove('superseded');
		delete card.dataset.supersededBy;
		card.querySelector(':scope > .card-superseded-note')?.remove();
		refreshViewcardActions(card);
		return;
	}
	card.classList.add('superseded');
	card.dataset.supersededBy = newerId;
	if (!card.querySelector(':scope > .card-superseded-note')) {
		const note = document.createElement('div');
		note.className = 'card-superseded-note';
		const badge = document.createElement('span');
		badge.className = 'card-type-badge';
		badge.textContent = 'Superseded';
		const copy = document.createElement('span');
		copy.textContent = 'A newer card replaces this one.';
		const jump = document.createElement('button');
		jump.type = 'button';
		jump.className = 'btn btn-secondary btn-sm';
		jump.textContent = 'Go to newer card';
		jump.addEventListener('click', () => {
			const newer = ViewCardState.nodesById.get(card.dataset.supersededBy);
			if (newer) newer.scrollIntoView({ behavior: 'smooth', block: 'center' });
		});
		note.append(badge, copy, jump);
		card.append(note);
	}
	refreshViewcardActions(card);
}

// ========================================
// BODIES
// ========================================

function renderViewcardBody(card) {
	switch (card.card_type) {
		case 'content': return renderContentCard(card.data);
		case 'confirmation': return renderConfirmationCard(card.data);
		case 'notification': return renderNotificationCard(card.data);
		case 'calendar': return renderCalendarCard(card.data);
	}
	throw new TypeError(`No renderer for card type ${card.card_type}`);
}

function renderContentCard(data) {
	if (typeof data.content !== 'string' || (data.content_mode !== 'text' && data.content_mode !== 'html')) {
		throw new TypeError('content card data requires content and a text or html content_mode');
	}
	return renderRichContent({ content: data.content, content_mode: data.content_mode });
}

function cardDocElement(tag, className, text) {
	const el = document.createElement(tag);
	if (className) el.className = className;
	if (text !== undefined) el.textContent = text;
	return el;
}

function renderConfirmationCard(data) {
	if (typeof data.message !== 'string' || !data.message) {
		throw new TypeError('confirmation card data requires a message');
	}
	const doc = cardDocElement('div', 'card-doc card-doc-row');
	const seal = cardDocElement('span', 'card-doc-seal', data.icon || '✓');
	seal.setAttribute('aria-hidden', 'true');
	const copy = document.createElement('div');
	copy.append(
		cardDocElement('span', 'card-doc-label', 'Confirmed'),
		cardDocElement('p', 'card-doc-message card-doc-message-strong', data.message)
	);
	doc.append(seal, copy);
	return doc;
}

function renderNotificationCard(data) {
	if (typeof data.message !== 'string' || !data.message
		|| !Object.prototype.hasOwnProperty.call(VIEWCARD_NOTIFICATION_ICONS, data.level)) {
		throw new TypeError('notification card data requires a message and an info, success, warning or error level');
	}
	const doc = cardDocElement('div', 'card-doc card-doc-row');
	// No live-region role: history pages insert old notices, and an alert role
	// would read every one of them aloud on load.
	const seal = cardDocElement('span', 'card-doc-seal', VIEWCARD_NOTIFICATION_ICONS[data.level]);
	seal.setAttribute('aria-hidden', 'true');
	const copy = document.createElement('div');
	copy.append(
		cardDocElement('span', 'card-doc-label', data.level),
		cardDocElement('p', 'card-doc-message', data.message)
	);
	doc.append(seal, copy);
	return doc;
}

function renderCalendarCard(data) {
	if ((data.view !== 'seven_days' && data.view !== 'month') || !Array.isArray(data.activities)) {
		throw new TypeError('calendar card data requires a seven_days or month view and an activities list');
	}
	const anchorDate = calendarDateFromIso(data.anchor_date);
	if (!anchorDate) throw new TypeError('calendar card data requires an ISO anchor_date');
	const dotsByDate = calendarDotsByDate(data.activities);
	const days = calendarDays(anchorDate, data.view);
	const todayKey = calendarLocalTodayKey();

	const doc = cardDocElement('div', 'card-doc');
	doc.dataset.view = data.view;
	doc.setAttribute('aria-label', `${data.view === 'seven_days' ? 'Seven-day' : 'Monthly'} calendar`);

	const header = cardDocElement('header', 'card-doc-header');
	const identity = cardDocElement('div', 'card-doc-identity');
	identity.append(
		cardDocElement('span', 'card-doc-label', 'Calendar'),
		cardDocElement('strong', 'card-doc-title', calendarPeriod(days, data.view))
	);
	const meta = cardDocElement('div', 'card-doc-meta');
	meta.append(cardDocElement('span', 'card-doc-label', data.view === 'seven_days' ? '7 days' : 'Full month'));
	header.append(identity, meta);
	doc.append(header);

	const grid = cardDocElement('div', 'calendar-grid');
	grid.setAttribute('role', 'grid');
	for (const weekday of ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']) {
		const heading = cardDocElement('span', 'calendar-weekday', weekday);
		heading.setAttribute('role', 'columnheader');
		grid.append(heading);
	}
	for (let index = 0; index < days[0].getUTCDay(); index += 1) {
		const blank = cardDocElement('span', 'calendar-day calendar-day-empty');
		blank.setAttribute('aria-hidden', 'true');
		grid.append(blank);
	}
	for (const day of days) {
		const key = calendarDateKey(day);
		grid.append(renderCalendarDay(day, dotsByDate.get(key) || 0, key === todayKey));
	}
	doc.append(grid);
	return doc;
}

// A UTC midnight Date for a strict YYYY-MM-DD string that names a real day, or null.
function calendarDateFromIso(value) {
	if (typeof value !== 'string') return null;
	const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value);
	if (!match) return null;
	const year = Number(match[1]);
	const month = Number(match[2]) - 1;
	const day = Number(match[3]);
	const date = new Date(Date.UTC(year, month, day));
	return date.getUTCFullYear() === year && date.getUTCMonth() === month && date.getUTCDate() === day ? date : null;
}

// Dots per day, summed across duplicate dates and capped at three.
function calendarDotsByDate(activities) {
	const result = new Map();
	for (const activity of activities) {
		const date = calendarDateFromIso(activity ? activity.date : null);
		const dots = activity ? activity.dots : null;
		if (!date || !Number.isInteger(dots) || dots < 1 || dots > 3) {
			throw new TypeError('calendar activities require an ISO date and one to three dots');
		}
		const key = calendarDateKey(date);
		result.set(key, Math.min((result.get(key) || 0) + dots, 3));
	}
	return result;
}

// The visible days: anchor_date and the six after it, or anchor_date's whole month.
function calendarDays(anchorDate, view) {
	const start = view === 'month'
		? new Date(Date.UTC(anchorDate.getUTCFullYear(), anchorDate.getUTCMonth(), 1))
		: anchorDate;
	const end = view === 'month'
		? new Date(Date.UTC(anchorDate.getUTCFullYear(), anchorDate.getUTCMonth() + 1, 0))
		: new Date(start.getTime() + (6 * 86400000));
	const days = [];
	for (let day = new Date(start); day <= end; day = new Date(day.getTime() + 86400000)) {
		days.push(day);
	}
	return days;
}

function calendarPeriod(days, view) {
	const format = (date, options) => new Intl.DateTimeFormat(undefined, { ...options, timeZone: 'UTC' }).format(date);
	if (view === 'month') return format(days[0], { month: 'long', year: 'numeric' });
	const first = days[0];
	const last = days[days.length - 1];
	if (first.getUTCFullYear() === last.getUTCFullYear() && first.getUTCMonth() === last.getUTCMonth()) {
		return `${format(first, { month: 'short' })} ${first.getUTCDate()}–${last.getUTCDate()}, ${first.getUTCFullYear()}`;
	}
	return `${format(first, { month: 'short', day: 'numeric' })} – ${format(last, { month: 'short', day: 'numeric', year: 'numeric' })}`;
}

function calendarDateKey(date) {
	return `${date.getUTCFullYear()}-${String(date.getUTCMonth() + 1).padStart(2, '0')}-${String(date.getUTCDate()).padStart(2, '0')}`;
}

// The reader's own calendar day, which is what "today" means on their screen.
function calendarLocalTodayKey() {
	const now = new Date();
	return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')}`;
}

function renderCalendarDay(date, dots, isToday) {
	const cell = cardDocElement('div', isToday ? 'calendar-day calendar-day-today' : 'calendar-day');
	cell.setAttribute('role', 'gridcell');
	if (isToday) cell.setAttribute('aria-current', 'date');
	const fullDate = new Intl.DateTimeFormat(undefined, {
		weekday: 'long', month: 'long', day: 'numeric', year: 'numeric', timeZone: 'UTC'
	}).format(date);
	cell.setAttribute('aria-label', dots ? `${fullDate}, ${dots} activity ${dots === 1 ? 'dot' : 'dots'}` : fullDate);
	cell.append(cardDocElement('span', 'calendar-day-number', String(date.getUTCDate())));
	if (dots) {
		const indicators = cardDocElement('span', 'calendar-dots');
		indicators.setAttribute('aria-hidden', 'true');
		for (let index = 0; index < dots; index += 1) {
			indicators.append(cardDocElement('i', 'calendar-dot'));
		}
		cell.append(indicators);
	}
	return cell;
}

// ========================================
// WIRING
// ========================================

new MutationObserver(syncViewcards).observe(elements.responseBox, { childList: true, subtree: true });
VIEWCARD_NARROW_QUERY.addEventListener('change', syncViewcards);

window.ViewCards = {
	slotMarkup: viewcardSlotMarkup,
	sync: syncViewcards,
	setBusy: setViewcardsBusy
};
