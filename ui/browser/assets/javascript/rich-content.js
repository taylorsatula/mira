/**
 * RICH-CONTENT.JS - a content card's body, isolated in a shadow root
 *
 * PURPOSE:
 * Renders the canonical body of a `content` card: plain text, or HTML the
 * server already validated and re-serialized
 * (tools/implementations/viewcard_content.py). The body lives in an open
 * shadow root so the model's <style> cannot reach the page and the page's
 * rules cannot reach the body. DOMPurify runs here as a second gate over the
 * same allowlist and URL rules, not as the only one: the server's
 * canonical string is what this parses, and a parse that disagrees with the
 * server's would otherwise pass straight through.
 *
 * THEME:
 * The base sheet reads the page's tokens (--ink, --line, --blue-ink, ...).
 * Custom properties inherit through the shadow boundary, so the body follows
 * dusk without a sheet of its own. A model's own <style> with literal colors
 * does not follow it.
 *
 * DEPENDENCIES:
 * - purify.min.js: window.DOMPurify (a private instance; the hook below never
 *   reaches the shared one messaging.js:renderMarkdown uses)
 *
 * DEPENDENTS:
 * - cards.js (renderRichContent)
 *
 * LOAD ORDER:
 * After purify.min.js, before cards.js.
 */

// CROSS-FILE-COUPLING: these two lists, ALLOW_DATA_ATTR, and the URL rules in
// the uponSanitizeAttribute hook are the client twin of
// tools/implementations/viewcard_content.py's HTML_TAGS | SVG_TAGS,
// GLOBAL_ATTRIBUTES | HTML_ATTRIBUTES | SVG_ATTRIBUTES plus its aria-/data-
// prefixes, and its _validate_http_url / _validate_data_image /
// _validate_local_fragment. The server refuses anything outside its rules; a
// name the server accepts and this list lacks is stripped here without a word,
// so a widened server allowlist must land here in the same commit. The server
// writes xlink:href out as plain href, so only href reaches this list.
const RICH_CONTENT_TAGS = [
	'a', 'blockquote', 'br', 'code', 'dd', 'details', 'div', 'dl', 'dt', 'em',
	'figcaption', 'figure', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'hr', 'img',
	'li', 'ol', 'p', 'pre', 'span', 'strong', 'summary', 'table', 'tbody', 'td',
	'tfoot', 'th', 'thead', 'tr', 'ul', 'style', 'svg', 'g', 'path', 'rect',
	'circle', 'ellipse', 'line', 'polyline', 'polygon', 'text', 'tspan', 'defs',
	'linearGradient', 'radialGradient', 'stop', 'mask', 'clipPath'
];
const RICH_CONTENT_ATTRIBUTES = [
	'aria-label', 'aria-hidden', 'class', 'id', 'role', 'style', 'title', 'href',
	'src', 'alt', 'height', 'width', 'colspan', 'rowspan', 'scope', 'start',
	'clip-path', 'cx', 'cy', 'd', 'fill', 'fill-opacity', 'filter', 'fx', 'fy',
	'gradientTransform', 'gradientUnits', 'mask', 'offset', 'opacity', 'points',
	'preserveAspectRatio', 'r', 'rx', 'ry', 'spreadMethod', 'stop-color',
	'stop-opacity', 'stroke', 'stroke-dasharray', 'stroke-linecap', 'stroke-linejoin',
	'stroke-opacity', 'stroke-width', 'text-anchor', 'transform', 'viewBox', 'x', 'x1',
	'x2', 'y', 'y1', 'y2'
];

const RICH_CONTENT_BASE_STYLES = `
	:host {
		display: block;
		contain: paint;
		isolation: isolate;
		overflow: auto;
		max-width: 100%;
		max-height: min(68vh, 720px);
		color: var(--ink);
		font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Emoji", sans-serif;
		font-size: var(--text-md);
		line-height: var(--leading-relaxed);
		overflow-wrap: anywhere;
	}
	*, *::before, *::after { box-sizing: border-box; max-width: 100%; }
	.rich-content-text { white-space: pre-wrap; }
	img, svg { display: block; height: auto; max-width: 100%; }
	table { width: 100%; border-collapse: collapse; }
	th, td { padding: var(--space-2) var(--space-2); border: 1px solid var(--line); text-align: left; }
	th { color: var(--ink-strong); }
	pre { overflow: auto; padding: var(--space-3); border-radius: var(--radius-control); background: var(--paper-2); }
	code { font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.92em; }
	h1, h2, h3, h4, h5, h6 { margin: 0.9em 0 0.35em; color: var(--ink-strong); line-height: var(--leading-tight); }
	h1 { font-size: 1.45em; }
	h2 { font-size: 1.25em; }
	h3 { font-size: 1.1em; }
	h4, h5, h6 { font-size: 1em; }
	:is(h1, h2, h3, h4, h5, h6):first-child { margin-top: 0; }
	p, ul, ol, blockquote, table, pre, figure { margin: 0 0 0.75em; }
	ul, ol { padding-left: 1.4em; }
	a { color: var(--blue-ink); }
	hr { border: 0; border-top: 1px solid var(--line); }
	@media (prefers-reduced-motion: reduce) {
		*, *::before, *::after {
			animation-duration: 0.001ms !important;
			animation-iteration-count: 1 !important;
			scroll-behavior: auto !important;
			transition-duration: 0.001ms !important;
		}
	}
`;

// The server's URL rules, restated: an image is a base64 data image, a link
// (HTML or SVG <a>) is absolute http(s), and any other SVG href points inside
// the card. DOMPurify's own URI check would pass an https image, which loads
// from outside the page.
const RICH_CONTENT_DATA_IMAGE = /^data:image\/(?:png|jpeg|gif|webp);base64,/i;
const RICH_CONTENT_HTTP_URL = /^https?:\/\/[^/\s]/i;

const richContentPurifier = DOMPurify(window);
richContentPurifier.addHook('uponSanitizeAttribute', (node, data) => {
	if (data.attrName === 'src') {
		data.keepAttr = RICH_CONTENT_DATA_IMAGE.test(data.attrValue);
	} else if (data.attrName === 'href') {
		data.keepAttr = node.localName === 'a'
			? RICH_CONTENT_HTTP_URL.test(data.attrValue)
			: data.attrValue.startsWith('#');
	}
});
// Links leave the page in a new tab. An SVG <a> is not an HTMLAnchorElement,
// so it is matched by its own class and given the same two attributes.
richContentPurifier.addHook('afterSanitizeAttributes', (node) => {
	if ((node instanceof HTMLAnchorElement || node instanceof SVGAElement) && node.hasAttribute('href')) {
		node.setAttribute('target', '_blank');
		node.setAttribute('rel', 'noopener noreferrer');
	}
});

/**
 * Render one server-normalized content body inside an isolated shadow root.
 *
 * @param {{content: string, content_mode: "text" | "html"}} data
 * @returns {HTMLElement}
 */
function renderRichContent(data) {
	const host = document.createElement('div');
	host.className = 'rich-content-host';
	const shadow = host.attachShadow({ mode: 'open' });
	const baseStyle = document.createElement('style');
	baseStyle.textContent = RICH_CONTENT_BASE_STYLES;
	shadow.append(baseStyle);

	if (data.content_mode === 'text') {
		const text = document.createElement('div');
		text.className = 'rich-content-text';
		text.textContent = data.content;
		shadow.append(text);
		return host;
	}

	const sanitized = richContentPurifier.sanitize(data.content, {
		ALLOWED_TAGS: RICH_CONTENT_TAGS,
		ALLOWED_ATTR: RICH_CONTENT_ATTRIBUTES,
		ALLOW_ARIA_ATTR: true,
		ALLOW_DATA_ATTR: true,
		// Without it a body that opens with <style> parses that sheet into
		// <head>, and DOMPurify returns the body alone: the sheet is dropped.
		FORCE_BODY: true,
		RETURN_DOM_FRAGMENT: true
	});
	shadow.append(sanitized);
	return host;
}
