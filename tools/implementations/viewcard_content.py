"""Canonical validation for model-authored viewcard content.

The browser renders a content card inside a Shadow DOM after its own DOMPurify
pass (`ui/browser/assets/javascript/rich-content.js`), and DOMPurify does not
read CSS. This module is therefore the only place where model-authored
markup and CSS are refused for loading anything from outside the page: links
must be absolute http(s), images must be inline data URIs, and every CSS or
SVG URL reference must be a local `#fragment`.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Iterable
from urllib.parse import urlparse

import html5lib
import markdown
import tinycss2
from tinycss2.ast import (
    AtRule,
    CurlyBracketsBlock,
    Declaration,
    FunctionBlock,
    ParenthesesBlock,
    ParseError,
    QualifiedRule,
    SquareBracketsBlock,
    URLToken,
)


HTML_TAGS = frozenset({
    "a", "blockquote", "br", "code", "dd", "details", "div", "dl", "dt",
    "em", "figcaption", "figure", "h1", "h2", "h3", "h4", "h5", "h6",
    "hr", "img", "li", "ol", "p", "pre", "span", "strong", "summary",
    "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul", "style",
})
SVG_TAGS = frozenset({
    "circle", "clippath", "defs", "ellipse", "g", "lineargradient", "line",
    "mask", "path", "polygon", "polyline", "radialgradient", "rect", "stop",
    "svg", "text", "tspan",
})
ALLOWED_TAGS = HTML_TAGS | SVG_TAGS
BLOCKED_TAGS = frozenset({
    "audio", "base", "button", "embed", "form", "foreignobject", "iframe",
    "input", "link", "meta", "object", "script", "select", "textarea", "video",
    "animate", "animatemotion", "animatetransform", "set",
})
GLOBAL_ATTRIBUTES = frozenset({
    "aria-label", "aria-hidden", "class", "id", "role", "style", "title",
})
HTML_ATTRIBUTES = {
    "a": frozenset({"href"}),
    "img": frozenset({"alt", "height", "src", "width"}),
    "td": frozenset({"colspan", "rowspan"}),
    "th": frozenset({"colspan", "rowspan", "scope"}),
    "ol": frozenset({"start"}),
}
SVG_ATTRIBUTES = frozenset({
    "clip-path", "cx", "cy", "d", "fill", "fill-opacity", "filter", "fx", "fy",
    "gradienttransform", "gradientunits", "height", "href", "mask", "offset",
    "opacity", "points", "preserveaspectratio", "r", "rx", "ry", "spreadmethod",
    "stop-color", "stop-opacity", "stroke", "stroke-dasharray", "stroke-linecap",
    "stroke-linejoin", "stroke-opacity", "stroke-width", "text-anchor", "transform",
    "viewbox", "width", "x", "x1", "x2", "y", "y1", "y2",
})
ALLOWED_AT_RULES = frozenset({"media", "supports", "keyframes", "-webkit-keyframes"})
BLOCKED_AT_RULES = frozenset({"import", "font-face", "namespace", "page"})
BLOCKED_SELECTOR_COMPONENTS = (":host", "::part", "::slotted")
# These take a bare string as an image source and fetch it, so the url() check
# never sees the URL; a model steered by fetched text could carry data out in it.
BLOCKED_CSS_FUNCTIONS = frozenset({"image-set", "-webkit-image-set", "src"})
ALLOWED_DATA_IMAGE_MIME_TYPES = frozenset({
    "image/png", "image/jpeg", "image/gif", "image/webp",
})


def normalize_content(content: str, content_mode: str) -> tuple[str, str]:
    """Return a canonical payload and browser mode for one content card."""
    if content_mode == "text":
        return content, "text"
    if content_mode == "markdown":
        content = markdown.markdown(
            content,
            extensions=["fenced_code", "tables", "sane_lists"],
        )
    elif content_mode != "html":
        raise ValueError("content_mode must be text, markdown, or html")

    canonical = _canonicalize(content)
    # The browser parses this string, not the tree validated above, and the two
    # can disagree: html5lib's serializer writes a <style> element's text raw in
    # any namespace, so `&lt;/style&gt;&lt;img src=...&gt;` that parsed as text
    # inside an SVG <style> serializes to a real end tag and a real <img> the
    # validator never saw. The canonical string is therefore parsed and
    # validated again, and that second tree is the one the browser builds.
    # DECLINED-ALTERNATIVE: requiring the re-serialization to match byte for
    # byte. The serializer writes xlink:href as plain href and orders it by
    # namespace first, so a valid SVG reference moves position on the second
    # pass and would be refused for no change in meaning.
    try:
        _canonicalize(canonical)
    except ValueError as error:
        raise ValueError(
            f"Generated content changes meaning once serialized ({error}). The usual cause is "
            "escaped markup such as &lt;/style&gt; inside a <style> element; retry without it"
        ) from error
    return canonical, "html"


def _canonicalize(content: str) -> str:
    """Parse, validate, and re-serialize one HTML fragment."""
    fragment = html5lib.parseFragment(content, treebuilder="etree", namespaceHTMLElements=False)
    _remove_comments(fragment)
    _validate_fragment(fragment)
    return html5lib.serialize(
        fragment,
        tree="etree",
        quote_attr_values="always",
        omit_optional_tags=False,
        alphabetical_attributes=True,
    )


def _remove_comments(fragment: object) -> None:
    """Drop comment nodes, keeping the text that followed each one.

    html5lib's etree builder gives a comment a callable tag instead of a name,
    and a comment renders nothing, so the canonical output omits it.
    """
    for parent in list(fragment.iter()):
        previous = None
        for child in list(parent):
            if isinstance(child.tag, str):
                previous = child
                continue
            if child.tail:
                if previous is None:
                    parent.text = (parent.text or "") + child.tail
                else:
                    previous.tail = (previous.tail or "") + child.tail
            parent.remove(child)


def _validate_fragment(fragment: object) -> None:
    for element in fragment.iter():
        tag = _local_name(element.tag)
        if tag == "document_fragment":
            continue
        if tag in BLOCKED_TAGS:
            raise ValueError(f"Generated content rejected tag <{tag}>; retry without it")
        if tag not in ALLOWED_TAGS:
            raise ValueError(f"Generated content rejected unknown tag <{tag}>; retry without it")

        for raw_name, value in element.attrib.items():
            attribute = _local_name(raw_name)
            if attribute.startswith("on"):
                raise ValueError(
                    f"Generated content rejected event attribute {attribute} on <{tag}>; retry without it"
                )
            if attribute == "contenteditable":
                raise ValueError(
                    f"Generated content rejected editable attribute contenteditable on <{tag}>; retry without it"
                )
            allowed = (
                attribute in GLOBAL_ATTRIBUTES
                or attribute.startswith("aria-")
                or attribute.startswith("data-")
                or attribute in HTML_ATTRIBUTES.get(tag, frozenset())
                or (tag in SVG_TAGS and attribute in SVG_ATTRIBUTES)
            )
            if not allowed:
                raise ValueError(
                    f"Generated content rejected attribute {attribute} on <{tag}>; retry without it"
                )
            if attribute == "style":
                _validate_declarations(value, f"style attribute on <{tag}>")
            elif tag == "a" and attribute == "href":
                _validate_http_url(value, "anchor href")
            elif tag == "img" and attribute == "src":
                _validate_data_image(value)
            elif tag in SVG_TAGS and attribute == "href":
                _validate_local_fragment(value, f"SVG {tag} href")
            elif tag in SVG_TAGS:
                _validate_svg_presentation_value(value, tag, attribute)

        if tag == "style":
            _validate_stylesheet(element.text or "")


def _validate_http_url(value: str, context: str) -> None:
    parsed = urlparse(value)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"Generated content rejected {context} URL {value!r}; use an absolute HTTP or HTTPS URL"
        )


def _validate_data_image(value: str) -> None:
    if not value.startswith("data:") or "," not in value:
        raise ValueError(
            f"Generated content rejected image URL {value!r}; use a PNG, JPEG, GIF, or WebP data image"
        )
    header = value[5:value.index(",")]
    mime_type, *parameters = header.split(";")
    if mime_type.lower() not in ALLOWED_DATA_IMAGE_MIME_TYPES or "base64" not in {
        parameter.lower() for parameter in parameters
    }:
        raise ValueError(
            f"Generated content rejected data-image MIME type {mime_type!r}; use base64 PNG, JPEG, GIF, or WebP"
        )
    encoded = value[value.index(",") + 1:]
    try:
        base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(
            "Generated content rejected malformed base64 image data; retry with a valid data image"
        ) from error


def _validate_svg_presentation_value(value: str, tag: str, attribute: str) -> None:
    tokens = tinycss2.parse_component_value_list(value, skip_comments=True)
    for token in tokens:
        if isinstance(token, ParseError):
            raise ValueError(
                f"Generated content rejected malformed SVG {attribute} on <{tag}>: {token.message}"
            )
    _validate_css_urls(tokens, f"SVG {attribute}", f"<{tag}>")


def _validate_stylesheet(css: str) -> None:
    rules = tinycss2.parse_stylesheet(css, skip_comments=True, skip_whitespace=True)
    _validate_rules(rules, "stylesheet")


def _validate_rules(rules: Iterable[object], context: str) -> None:
    for rule in rules:
        if isinstance(rule, ParseError):
            raise ValueError(
                f"Generated content rejected malformed CSS in {context}: {rule.message}; retry with valid CSS"
            )
        if isinstance(rule, QualifiedRule):
            selector = tinycss2.serialize(rule.prelude).strip()
            selector_lower = selector.lower()
            blocked = next(
                (component for component in BLOCKED_SELECTOR_COMPONENTS if component in selector_lower),
                None,
            )
            if blocked is not None:
                raise ValueError(
                    f"Generated content rejected selector {selector!r} because {blocked} can escape the card surface"
                )
            _validate_declaration_tokens(rule.content, f"selector {selector!r}")
            continue
        if isinstance(rule, AtRule):
            name = rule.lower_at_keyword
            if name in BLOCKED_AT_RULES:
                raise ValueError(f"Generated content rejected @{name}; retry without that at-rule")
            if name not in ALLOWED_AT_RULES:
                raise ValueError(f"Generated content rejected unknown at-rule @{name}; retry without it")
            _validate_css_urls(rule.prelude, f"@{name} prelude", context)
            if rule.content is None:
                raise ValueError(f"Generated content rejected empty @{name}; retry with a rule body")
            nested = tinycss2.parse_rule_list(rule.content, skip_comments=True, skip_whitespace=True)
            _validate_rules(nested, f"@{name}")
            continue
        raise ValueError(f"Generated content rejected CSS construct {type(rule).__name__}; retry without it")


def _validate_declarations(css: str, context: str) -> None:
    items = tinycss2.parse_declaration_list(css, skip_comments=True, skip_whitespace=True)
    _validate_declaration_items(items, context)


def _validate_declaration_tokens(tokens: list[object], context: str) -> None:
    items = tinycss2.parse_declaration_list(tokens, skip_comments=True, skip_whitespace=True)
    _validate_declaration_items(items, context)


def _validate_declaration_items(items: Iterable[object], context: str) -> None:
    for item in items:
        if isinstance(item, ParseError):
            raise ValueError(f"Generated content rejected malformed CSS declaration in {context}: {item.message}")
        if not isinstance(item, Declaration):
            raise ValueError(f"Generated content rejected nested CSS construct in {context}")
        value = tinycss2.serialize(item.value).strip()
        if item.lower_name == "position" and value.lower() == "fixed":
            raise ValueError(
                f"Generated content rejected declaration position: fixed in {context}; fixed positioning can escape the card surface"
            )
        _validate_css_urls(item.value, item.lower_name, context)


def _validate_css_urls(tokens: Iterable[object], declaration: str, context: str) -> None:
    for token in tokens:
        if isinstance(token, URLToken):
            _validate_local_fragment(token.value, f"CSS {declaration} in {context}")
        elif isinstance(token, FunctionBlock):
            if token.lower_name in BLOCKED_CSS_FUNCTIONS:
                raise ValueError(
                    f"Generated content rejected CSS {token.lower_name}() in {declaration} in {context}; "
                    "use an inline data image in an <img> element instead"
                )
            if token.lower_name == "url":
                value = tinycss2.serialize(token.arguments).strip().strip("\"'")
                _validate_local_fragment(value, f"CSS {declaration} in {context}")
            else:
                _validate_css_urls(token.arguments, declaration, context)
        elif isinstance(token, (ParenthesesBlock, SquareBracketsBlock, CurlyBracketsBlock)):
            _validate_css_urls(token.content, declaration, context)


def _validate_local_fragment(value: str, context: str) -> None:
    parsed = urlparse(value)
    if (
        parsed.scheme
        or parsed.netloc
        or parsed.path
        or parsed.params
        or parsed.query
        or not parsed.fragment
        or any(character.isspace() for character in parsed.fragment)
    ):
        raise ValueError(
            f"Generated content rejected external URL {value!r} in {context}; only local url(#fragment) references are allowed"
        )


def _local_name(name: object) -> str:
    value = str(name)
    if "}" in value:
        value = value.rsplit("}", 1)[1]
    return value.lower()
