"""
IMAP/SMTP access to the user's own mailbox, plus an audit trail of every
state-changing action.

Two independent guards protect the IMAP command line, and both are required.
Mailbox names are quoted as RFC 3501 quoted-strings (`_quote_mailbox`) because
imaplib joins arguments with spaces and quotes nothing. Separately, any string
that reaches a command — caller folders, email_ids, sender, subject, dates, and
configured folder names — is rejected outright on CR or LF (`_reject_crlf`): an
embedded newline ends the command line and executes the remainder as a fresh
tagged command inside the authenticated session, which quoting alone does not
prevent. Search criteria escape quoted-string specials for the same reason.

Read operations select folders read-only (`EXAMINE`) and fetch through
`BODY.PEEK` so reads never silently set \\Seen; marking read is its own audited
operation. List/search fetches run in batched UID commands and inspect
`BODYSTRUCTURE` on messages above `_FULL_FETCH_SIZE_LIMIT` so attachments are
never downloaded just to read body text. Capabilities are refreshed after
`LOGIN` because `imaplib` caches pre-auth capabilities and Dovecot/RFC 3501
servers advertise `MOVE`/`UIDPLUS` only post-auth.

Email IDs carry the mailbox's `UIDVALIDITY` (`folder:v<uidvalidity>:<uid>`) and
legacy `folder:<uid>` IDs remain parseable; any `UIDVALIDITY` mismatch fails
loudly instead of mutating the wrong message. `delete_email` moves messages to
`trash_folder` by default (required on Gmail, where `\\Deleted` + `EXPUNGE` in
INBOX only archives, and safer on Dovecot) and expunges only when already in
`trash_folder` or `permanent=True`.

Each operation in `_MUTATING_OPERATIONS` requires a `reasoning` string and
records an encrypted row in `email_action_audit`. Every network-using `run()`
call disconnects in `finally:` so single-shot `ToolRepository` instances never
leak IMAP sockets. Post-send archival to `sent_folder` is best-effort (skipped
on Gmail SMTP, which auto-saves Sent mail) and surfaces `partial` status on
failure because the message has already left.
"""
import base64
from datetime import datetime
import email
import email.header
import email.message
import email.parser
import email.utils
import imaplib
import json
import quopri
import re
import smtplib
import ssl
import time
from html.parser import HTMLParser
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from pydantic import BaseModel, Field
from tools.repo import Tool
from tools.registry import registry
from utils.untrusted_content import wrap_untrusted

# ACCEPTED-RESIDUAL: screening is structural-only (wrap_untrusted);
# email content never reaches the semantic screen (utils.untrusted_content.screen_untrusted).

# Bounds protect LLM context windows and IMAP bandwidth quotas.
_FULL_FETCH_SIZE_LIMIT = 256 * 1024
_PART_PEEK_MAX_BYTES = 128 * 1024
_LIST_BODY_MAX_CHARS = 4_000
_CONTENT_BODY_MAX_CHARS = 32_000
_FETCH_BATCH_SIZE = 50
_GMAIL_SMTP_HOSTS = frozenset({"smtp.gmail.com", "smtp-relay.gmail.com", "smtp.googlemail.com"})

_IMAP_MONTHS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
_IMAP_MONTH_SET = frozenset(m.lower() for m in _IMAP_MONTHS)
_EMAIL_ID_VALIDITY_RE = re.compile(r"^(?P<folder>.+?):v(?P<uidvalidity>\d+):(?P<uid>\d+)$")
_UID_RE = re.compile(r"\bUID\s+(\d+)", re.IGNORECASE)
_SIZE_RE = re.compile(r"\bRFC822\.SIZE\s+(\d+)", re.IGNORECASE)
_FLAGS_RE = re.compile(r"\bFLAGS\s*\(([^)]*)\)", re.IGNORECASE)
_LIST_LINE_RE = re.compile(
    r'^\((?P<flags>[^)]*)\)\s+(?:"(?P<delim>(?:\\.|[^"\\])*)"|NIL)\s*(?P<rest>.*)$',
    re.IGNORECASE,
)


class EmailToolConfig(BaseModel):
    """Configuration for the email_tool."""
    enabled: bool = Field(default=True, description="Whether this tool is enabled")
    email_address: str = Field(
        default="",
        description="Email address for IMAP/SMTP authentication"
    )
    password: str = Field(
        default="",
        description="Email account password or app-specific password",
        json_schema_extra={"secret": True}
    )
    imap_server: str = Field(
        default="",
        description="IMAP server hostname (e.g., imap.gmail.com)"
    )
    imap_port: int = Field(
        default=993,
        description="IMAP server port (typically 993 for SSL/TLS)"
    )
    smtp_server: str = Field(
        default="",
        description="SMTP server hostname (e.g., smtp.gmail.com)"
    )
    smtp_port: int = Field(
        default=465,
        description="SMTP server port (typically 465 for SSL/TLS)"
    )
    use_ssl: bool = Field(
        default=True,
        description="Use SSL/TLS for the IMAP connection"
    )
    smtp_starttls: bool = Field(
        default=False,
        description="Use STARTTLS (typically port 587) for the SMTP submission connection instead of implicit TLS (typically port 465)"
    )
    inbox_folder: str = Field(default="INBOX", description="Inbox folder name")
    sent_folder: str = Field(default="Sent", description="Sent mail folder name")
    drafts_folder: str = Field(default="Drafts", description="Drafts folder name")
    trash_folder: str = Field(default="Trash", description="Trash folder name")


registry.register("email_tool", EmailToolConfig)


def _quote_mailbox(name: str) -> str:
    """Quote a mailbox name as an RFC 3501 quoted-string."""
    escaped = name.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _reject_crlf(value: Any, name: str) -> None:
    """Reject CR/LF in strings that reach IMAP command construction."""
    if isinstance(value, str) and ("\r" in value or "\n" in value):
        raise ValueError(
            f"Invalid {name}: carriage returns and line feeds are not allowed"
        )


def _unfold_header(value: Optional[str]) -> str:
    """Unfold an RFC 5322 header value into a single line."""
    if not value:
        return ""
    unfolded = re.sub(r"[\r\n][ \t]*", " ", value)
    return unfolded.replace("\r", "").replace("\n", "").strip()


def _decode_header_value(header: Optional[str]) -> str:
    """Decode an RFC 2047 header value without inserting spurious spaces."""
    if not header:
        return ""
    try:
        return str(email.header.make_header(email.header.decode_header(header)))
    except (LookupError, UnicodeDecodeError, ValueError):
        decoded_parts: List[str] = []
        for chunk, charset in email.header.decode_header(header):
            if isinstance(chunk, bytes):
                decoded_parts.append(_decode_part_bytes(chunk, charset))
            else:
                decoded_parts.append(str(chunk))
        return "".join(decoded_parts)


def _decode_part_bytes(payload: bytes, charset: Optional[str]) -> str:
    """Decode MIME payload bytes tolerating unknown or broken charsets."""
    if charset:
        try:
            return payload.decode(charset)
        except (LookupError, UnicodeDecodeError):
            pass
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError:
        return payload.decode("latin1", errors="replace")


def _decode_transfer_encoding(raw: bytes, encoding: Optional[str]) -> bytes:
    """Decode Content-Transfer-Encoding for a raw IMAP MIME part fetch."""
    enc = (encoding or "").strip().lower()
    if enc == "base64":
        try:
            return base64.b64decode(raw, validate=False)
        except Exception:
            return raw
    if enc == "quoted-printable":
        try:
            return quopri.decodestring(raw)
        except Exception:
            return raw
    return raw


def _format_email_id(folder: str, uid: int, uidvalidity: Optional[int] = None) -> str:
    """Build a self-contained email ID carrying UIDVALIDITY when available."""
    if uidvalidity is not None:
        return f"{folder}:v{uidvalidity}:{uid}"
    return f"{folder}:{uid}"


def _parse_email_id(email_id: str) -> Tuple[str, Optional[int], int]:
    """Parse `folder:v<uidvalidity>:<uid>` or legacy `folder:<uid>`."""
    if not isinstance(email_id, str) or ":" not in email_id:
        raise ValueError(f"Invalid email ID format: {email_id}")

    match = _EMAIL_ID_VALIDITY_RE.match(email_id)
    if match:
        return match.group("folder"), int(match.group("uidvalidity")), int(match.group("uid"))

    last_colon = email_id.rfind(":")
    folder = email_id[:last_colon]
    uid_str = email_id[last_colon + 1:]
    if not folder:
        raise ValueError(f"Invalid email ID format: {email_id}")
    try:
        uid = int(uid_str)
    except ValueError as e:
        raise ValueError(f"Invalid UID in email ID: {email_id}") from e
    if uid <= 0:
        raise ValueError(f"Invalid UID in email ID: {email_id}")
    return folder, None, uid


def _extract_uidvalidity(conn: imaplib.IMAP4) -> Optional[int]:
    """Read the selected mailbox's UIDVALIDITY from imaplib's response cache."""
    _, vals = conn.response("UIDVALIDITY")
    if vals and vals[0]:
        raw = vals[0].decode("ascii", errors="replace") if isinstance(vals[0], bytes) else str(vals[0])
        digits = raw.strip()
        if digits.isdigit():
            return int(digits)
    return None


def _refresh_capabilities(conn: imaplib.IMAP4) -> FrozenSet[str]:
    """Refresh IMAP capabilities post-login.

    imaplib populates `conn.capabilities` before `LOGIN`; RFC 3501 servers like
    Dovecot omit `MOVE` and `UIDPLUS` until authenticated.
    """
    caps = {
        c.decode("ascii", errors="replace").upper() if isinstance(c, bytes) else str(c).upper()
        for c in (getattr(conn, "capabilities", None) or ())
    }
    try:
        typ, data = conn.capability()
        if typ == "OK" and data:
            for entry in data:
                if not entry:
                    continue
                text = entry.decode("ascii", errors="replace") if isinstance(entry, bytes) else str(entry)
                caps.update(tok.upper() for tok in text.split())
    except Exception:
        pass
    return frozenset(caps)


def _unescape_quoted_imap_string(value: str) -> str:
    """Unquote an RFC 3501 quoted-string mailbox name."""
    s = value.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
        s = re.sub(r'\\(["\\])', r"\1", s)
    return s


def _parse_list_response(folder_data: List[Any]) -> List[Dict[str, Any]]:
    """Parse RFC 3501 LIST entries including IMAP literals and NIL delimiters."""
    folders: List[Dict[str, Any]] = []
    for item in folder_data:
        if not item:
            continue
        if isinstance(item, tuple) and len(item) >= 2:
            prefix = item[0].decode("utf-8", errors="replace") if isinstance(item[0], bytes) else str(item[0])
            literal_name = item[1].decode("utf-8", errors="replace") if isinstance(item[1], bytes) else str(item[1])
            match = _LIST_LINE_RE.match(prefix)
            if not match:
                continue
            flags = match.group("flags")
            folder_name = literal_name
        elif isinstance(item, bytes):
            decoded = item.decode("utf-8", errors="replace")
            if decoded.strip() == ")":
                continue
            match = _LIST_LINE_RE.match(decoded)
            if not match:
                continue
            flags = match.group("flags")
            folder_name = _unescape_quoted_imap_string(match.group("rest"))
        else:
            continue

        if not folder_name:
            continue
        folders.append({
            "name": folder_name,
            "flags": flags,
            "selectable": "\\noselect" not in flags.lower(),
        })
    return folders


def _normalize_imap_date(date_str: str, field_name: str) -> str:
    """Normalize `YYYY-MM-DD` or `DD-Mon-YYYY` into RFC 3501 `DD-Mon-YYYY`."""
    cleaned = str(date_str).strip()
    iso_match = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", cleaned)
    if iso_match:
        dt = datetime(int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3)))
        return f"{dt.day:02d}-{_IMAP_MONTHS[dt.month - 1]}-{dt.year:04d}"

    imap_match = re.match(r"^(\d{1,2})-([A-Za-z]{3})-(\d{4})$", cleaned)
    if imap_match and imap_match.group(2).lower() in _IMAP_MONTH_SET:
        month_idx = [m.lower() for m in _IMAP_MONTHS].index(imap_match.group(2).lower())
        dt = datetime(int(imap_match.group(3)), month_idx + 1, int(imap_match.group(1)))
        return f"{dt.day:02d}-{_IMAP_MONTHS[dt.month - 1]}-{dt.year:04d}"

    raise ValueError(
        f"Invalid {field_name} '{date_str}': use YYYY-MM-DD or DD-Mon-YYYY (e.g. 2026-12-23 or 23-Dec-2026)"
    )


def _parse_flags_from_meta(meta_text: str) -> List[str]:
    """Extract normalized flags from an IMAP FETCH response line."""
    match = _FLAGS_RE.search(meta_text)
    if not match:
        return []
    flags_blob = match.group(1)
    flags: List[str] = ["read" if "\\Seen" in flags_blob else "unread"]
    if "\\Flagged" in flags_blob:
        flags.append("flagged")
    if "\\Answered" in flags_blob:
        flags.append("answered")
    if "\\Draft" in flags_blob:
        flags.append("draft")
    return flags


def _parse_fetch_responses(data: List[Any]) -> List[Dict[str, Any]]:
    """Parse imaplib FETCH responses, merging trailing FLAGS after literals.

    RFC 3501 permits servers to place `FLAGS (...)` either before or after a
    BODY literal (the latter arrives as the next `bytes` element in `data`).
    """
    records: List[Dict[str, Any]] = []
    i = 0
    n = len(data or [])
    while i < n:
        item = data[i]
        if not item:
            i += 1
            continue
        if isinstance(item, tuple) and len(item) >= 2:
            head_meta = item[0].decode("utf-8", errors="replace") if isinstance(item[0], bytes) else str(item[0])
            literal = item[1] if isinstance(item[1], bytes) else bytes(item[1])
            trail_parts: List[str] = []
            # Consume trailing fragment(s) closing this tuple (e.g. b' FLAGS (\\Seen))' or b')').
            while i + 1 < n and isinstance(data[i + 1], bytes):
                nxt = data[i + 1].decode("utf-8", errors="replace")
                # A new metadata-only FETCH line begins with `<seqnum> (`.
                if re.match(r"^\d+\s+\(", nxt.strip()):
                    break
                trail_parts.append(nxt)
                i += 1
                if ")" in nxt:
                    break
            full_meta = head_meta + " " + " ".join(trail_parts)
            uid_m = _UID_RE.search(full_meta)
            size_m = _SIZE_RE.search(full_meta)
            records.append({
                "uid": int(uid_m.group(1)) if uid_m else None,
                "size": int(size_m.group(1)) if size_m else None,
                "flags": _parse_flags_from_meta(full_meta),
                "meta": full_meta,
                "literal": literal,
            })
        elif isinstance(item, bytes):
            meta_text = item.decode("utf-8", errors="replace")
            uid_m = _UID_RE.search(meta_text)
            if uid_m:
                size_m = _SIZE_RE.search(meta_text)
                records.append({
                    "uid": int(uid_m.group(1)),
                    "size": int(size_m.group(1)) if size_m else None,
                    "flags": _parse_flags_from_meta(meta_text),
                    "meta": meta_text,
                    "literal": b"",
                })
        i += 1
    return records


def _parse_bodystructure_fetch(data: List[Any]) -> Dict[int, str]:
    """Assemble UID -> full BODYSTRUCTURE response text, re-quoting embedded IMAP literals."""
    assembled: List[str] = []
    buf: List[str] = []

    def _flush() -> None:
        if buf:
            assembled.append("".join(buf))
            buf.clear()

    for item in data or ():
        if not item:
            continue
        if isinstance(item, tuple) and len(item) >= 2:
            head = item[0].decode("utf-8", errors="replace") if isinstance(item[0], bytes) else str(item[0])
            lit = item[1].decode("utf-8", errors="replace") if isinstance(item[1], bytes) else str(item[1])
            if re.match(r"^\d+\s+\(", head.strip()):
                _flush()
            head_no_len = re.sub(r"\{\d+\}\s*$", "", head)
            buf.append(head_no_len)
            buf.append(_quote_mailbox(lit))
        elif isinstance(item, bytes):
            text = item.decode("utf-8", errors="replace")
            if re.match(r"^\d+\s+\(", text.strip()):
                _flush()
            buf.append(text)
    _flush()

    by_uid: Dict[int, str] = {}
    for entry in assembled:
        uid_m = _UID_RE.search(entry)
        if uid_m:
            by_uid[int(uid_m.group(1))] = entry
    return by_uid


def _parse_imap_sexpr(text: str, pos: int) -> Tuple[Any, int]:
    """Parse one RFC 3501 parenthesized S-expression starting at `pos`."""
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if pos >= n:
        return None, pos
    ch = text[pos]
    if ch == "(":
        items: List[Any] = []
        pos += 1
        while pos < n:
            while pos < n and text[pos].isspace():
                pos += 1
            if pos >= n:
                break
            if text[pos] == ")":
                return items, pos + 1
            val, pos = _parse_imap_sexpr(text, pos)
            items.append(val)
        return items, pos
    if ch == '"':
        pos += 1
        buf: List[str] = []
        while pos < n:
            c = text[pos]
            if c == "\\" and pos + 1 < n:
                buf.append(text[pos + 1])
                pos += 2
            elif c == '"':
                return "".join(buf), pos + 1
            else:
                buf.append(c)
                pos += 1
        return "".join(buf), pos
    start = pos
    while pos < n and not text[pos].isspace() and text[pos] not in "()":
        pos += 1
    atom = text[start:pos]
    if atom.upper() == "NIL":
        return None, pos
    if atom.isdigit():
        return int(atom), pos
    return atom, pos


def _kv_list_to_dict(raw: Any) -> Dict[str, str]:
    """Convert an IMAP BODYSTRUCTURE parameter list `['k', 'v', ...]` to dict."""
    if not isinstance(raw, list):
        return {}
    out: Dict[str, str] = {}
    for idx in range(0, len(raw) - 1, 2):
        k = raw[idx]
        v = raw[idx + 1]
        if isinstance(k, str) and isinstance(v, str):
            out[k.lower()] = v
    return out


def _inspect_bodystructure(meta_text: str) -> Dict[str, Any]:
    """Extract text/html part coordinates and attachment metadata from BODYSTRUCTURE."""
    info: Dict[str, Any] = {
        "text_plain": None,
        "text_html": None,
        "attachments": [],
    }
    m = re.search(r"\bBODYSTRUCTURE\s*", meta_text, re.IGNORECASE)
    if not m:
        return info
    try:
        tree, _ = _parse_imap_sexpr(meta_text, m.end())
    except Exception:
        return info
    if not isinstance(tree, list):
        return info

    def _walk(node: Any, part_path: str) -> None:
        if not isinstance(node, list) or not node:
            return
        # Multipart node begins with one or more nested part lists.
        if isinstance(node[0], list):
            child_idx = 0
            for elem in node:
                if isinstance(elem, list):
                    child_idx += 1
                    child_path = f"{part_path}.{child_idx}" if part_path else str(child_idx)
                    _walk(elem, child_path)
                else:
                    break
            return

        # Single-part node: (type subtype params id desc encoding octets ...)
        if len(node) < 7 or not isinstance(node[0], str) or not isinstance(node[1], str):
            return
        maintype = node[0].lower()
        subtype = node[1].lower()
        ctype = f"{maintype}/{subtype}"
        params = _kv_list_to_dict(node[2])
        encoding = node[5].lower() if isinstance(node[5], str) else ""
        octets = node[6] if isinstance(node[6], int) else 0

        # RFC 3501 extension positions: text/* has lines at [7], message/rfc822 has envelope+body+lines at [7..9].
        ext_offset = 7
        if maintype == "text":
            ext_offset = 8
        elif ctype == "message/rfc822":
            ext_offset = 10

        disposition_type = ""
        disposition_params: Dict[str, str] = {}
        # Extension tuple layout: md5 (ext_offset), disposition (ext_offset + 1).
        if len(node) > ext_offset + 1 and isinstance(node[ext_offset + 1], list):
            disp = node[ext_offset + 1]
            if disp and isinstance(disp[0], str):
                disposition_type = disp[0].lower()
            if len(disp) > 1:
                disposition_params = _kv_list_to_dict(disp[1])

        filename = disposition_params.get("filename") or params.get("name") or ""
        is_attachment = (
            disposition_type == "attachment"
            or (disposition_type == "inline" and bool(filename))
            or (maintype not in ("text", "multipart") and bool(filename))
        )

        if is_attachment:
            decoded_name = _decode_header_value(filename) if filename else f"unnamed.{subtype}"
            estimated_size = (octets * 3) // 4 if encoding == "base64" else octets
            info["attachments"].append({
                "filename": wrap_untrusted(decoded_name, "email_header"),
                "content_type": wrap_untrusted(ctype, "email_header"),
                "size": estimated_size,
            })
            return

        effective_part = part_path or "1"
        part_spec = {
            "part_id": effective_part,
            "charset": params.get("charset"),
            "encoding": encoding,
        }
        if ctype == "text/plain" and info["text_plain"] is None:
            info["text_plain"] = part_spec
        elif ctype == "text/html" and info["text_html"] is None:
            info["text_html"] = part_spec

    _walk(tree, "")
    return info


class _HTMLTextExtractor(HTMLParser):
    """Extract visible text from HTML while dropping style/script/head blocks."""

    _SKIP_TAGS = frozenset({"style", "script", "head", "title", "noscript"})
    _BLOCK_TAGS = frozenset({"p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"})

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)


def _html_to_text(html_content: str) -> str:
    """Convert HTML body content to plain text without CSS/JS noise."""
    try:
        extractor = _HTMLTextExtractor()
        extractor.feed(html_content)
        return extractor.get_text().strip()
    except Exception:
        cleaned = re.sub(r"<(style|script|head)[^>]*>.*?</\1>", "", html_content, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()


def _truncate_body(text: str, max_chars: int) -> Tuple[str, bool, int]:
    """Bound body text length so large threads cannot overwhelm model context."""
    full_len = len(text)
    if full_len <= max_chars:
        return text, False, full_len
    return text[:max_chars].rstrip() + f"\n[... truncated; {full_len - max_chars} chars omitted]", True, full_len


_MUTATING_OPERATIONS = frozenset({
    "send_email", "reply_to_email", "create_draft",
    "delete_email", "move_email", "mark_as_read", "mark_as_unread",
})

# ACCEPTED-RESIDUAL: template schema kept for future mailroom sidebar autonomy; unused at runtime.
SIDEBAR_EMAIL_SCHEMA = {
    "name": "email_tool",
    "description": (
        "Reply to the email that triggered this agent. You can only reply "
        "-- not send new emails, search, or read other emails."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["reply_to_email"],
            },
            "email_id": {
                "type": "string",
                "description": (
                    "ID of the email to reply to (provided in your context)."
                ),
            },
            "body": {
                "type": "string",
                "description": "Reply body text.",
            },
            "reasoning": {
                "type": "string",
                "description": "One-sentence explanation of why you are sending this reply. Logged for audit.",
            },
        },
        "required": ["operation", "email_id", "body", "reasoning"],
    },
}


class EmailTool(Tool):
    """Tool for accessing and managing email through IMAP/SMTP protocols."""

    name = "email_tool"
    simple_description = """
    Email management tool that provides access to email accounts via IMAP/SMTP protocols.
    Use this tool to read, search, send, and manage emails.
    """
    implementation_details = """
    OPERATIONS:
    - get_emails: Retrieve emails from a folder (newest first, supports pagination)
      Parameters:
        folder (optional, default="INBOX"): Email folder to access
        unread_only (optional, default=False): Only return unread emails
        load_content (optional, default=True): Load truncated body text (attachments are not downloaded)
        sender (optional): Filter by sender email or name
        subject (optional): Filter by subject substring
        start_date (optional): Start date (YYYY-MM-DD or DD-Mon-YYYY)
        end_date (optional): End date (YYYY-MM-DD or DD-Mon-YYYY)
        max_emails (optional, default=20): Maximum number of emails to return
        offset (optional, default=0): Number of newest matching emails to skip for pagination

    - get_email_content: Get full content (up to 32k chars) of a specific email
      Parameters:
        email_id (required): Email ID returned by get_emails/search_emails

    - mark_as_read / mark_as_unread: Set or clear \\Seen on one or more emails
      Parameters:
        email_id (optional): Single email ID
        email_ids (optional): List of email IDs to update in one batch
        reasoning (required): Why you are performing this action

    - delete_email: Move email(s) to the configured trash folder (or permanently expunge)
      Parameters:
        email_id (optional): Single email ID
        email_ids (optional): List of email IDs to delete in one batch
        permanent (optional, default=False): Set True to permanently expunge instead of moving to Trash
        reasoning (required): Why you are performing this action

    - move_email: Move one or more emails to another folder
      Parameters:
        email_id (optional): Single email ID
        email_ids (optional): List of email IDs to move in one batch
        destination_folder (required): Destination folder name
        reasoning (required): Why you are performing this action

    - send_email: Send a new email
      Parameters:
        to (required): Recipient email address(es)
        subject (required): Email subject
        body (required): Email body content
        cc (optional): CC recipient(s)
        bcc (optional): BCC recipient(s)
        reasoning (required): Why you are sending this email

    - reply_to_email: Reply to an existing email
      Parameters:
        email_id (required): Email ID to reply to
        body (required): Reply content
        to (optional): Override reply recipient(s)
        cc (optional): CC recipient(s)
        bcc (optional): BCC recipient(s)
        reasoning (required): Why you are sending this reply

    - create_draft: Save a draft email without sending
      Parameters:
        to (required): Recipient email address(es)
        subject (required): Email subject
        body (required): Email body content
        cc (optional): CC recipient(s)
        bcc (optional): BCC recipient(s)
        reasoning (required): Why you are creating this draft

    - search_emails: Search emails with at least one filter criterion (newest first, paginated)
      Parameters:
        folder (optional, default="INBOX"): Folder to search
        sender, subject, start_date, end_date, unread_only: Search criteria (at least one required)
        load_content (optional, default=True): Load truncated body text
        max_emails (optional, default=20): Maximum number of emails to return
        offset (optional, default=0): Pagination offset from newest match

    - list_folders: List available email folders with selectability and flags
      Parameters: None

    - mark_for_later_reply: Save an email ID locally to follow up later
      Parameters:
        email_id (required): Email ID to remember

    - get_emails_for_later_reply: Fetch headers for all emails marked for later reply
      Parameters: None
    """

    description = simple_description + implementation_details

    tool_schema = {
        "name": "email_tool",
        "description": "Email management tool that provides access to email accounts via IMAP/SMTP protocols. Use this tool to read, search, send, and manage emails.",
        "input_schema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": [
                        "get_emails", "get_email_content", "mark_as_read", "mark_as_unread",
                        "delete_email", "move_email", "send_email", "reply_to_email",
                        "create_draft", "search_emails", "list_folders",
                        "mark_for_later_reply", "get_emails_for_later_reply",
                    ],
                    "description": "The email operation to perform",
                },
                "folder": {
                    "type": "string",
                    "description": "Email folder to access for get_emails/search_emails (default: INBOX)",
                },
                "email_id": {
                    "type": "string",
                    "description": "Single email ID (folder:v<uidvalidity>:<uid> or folder:<uid>)",
                },
                "email_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Batch of email IDs for mark_as_read, mark_as_unread, move_email, or delete_email",
                },
                "unread_only": {
                    "type": "boolean",
                    "description": "Whether to only return unread emails (default: false)",
                },
                "load_content": {
                    "type": "boolean",
                    "description": "Whether to load body text (default: true; set false for fast header-only listing)",
                },
                "sender": {
                    "type": "string",
                    "description": "Sender email address or name substring to search for",
                },
                "subject": {
                    "type": "string",
                    "description": "Subject substring to search for",
                },
                "start_date": {
                    "type": "string",
                    "description": "Start date for range search (YYYY-MM-DD or DD-Mon-YYYY)",
                },
                "end_date": {
                    "type": "string",
                    "description": "End date for range search (YYYY-MM-DD or DD-Mon-YYYY)",
                },
                "max_emails": {
                    "type": "integer",
                    "description": "Maximum number of emails to return (default: 20)",
                },
                "offset": {
                    "type": "integer",
                    "description": "Number of newest matching emails to skip for pagination (default: 0)",
                },
                "permanent": {
                    "type": "boolean",
                    "description": "For delete_email only: true permanently expunges instead of moving to Trash (default: false)",
                },
                "to": {
                    "type": "string",
                    "description": "Recipient email address(es) for sending or drafting emails",
                },
                "body": {
                    "type": "string",
                    "description": "Email body content for sending, replying, or drafting",
                },
                "cc": {
                    "type": "string",
                    "description": "CC recipient(s)",
                },
                "bcc": {
                    "type": "string",
                    "description": "BCC recipient(s)",
                },
                "destination_folder": {
                    "type": "string",
                    "description": "Destination folder for move_email",
                },
                "reasoning": {
                    "type": "string",
                    "description": "One-sentence explanation of WHY you are performing this action. Required for send_email, reply_to_email, create_draft, delete_email, move_email, mark_as_read, mark_as_unread. Logged for audit.",
                },
            },
            "required": ["operation"],
        },
    }

    @classmethod
    def validate_config(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        """Validate IMAP/SMTP credentials and discover special-use folders."""
        imap_server = config.get("imap_server")
        imap_port = config.get("imap_port", 993)
        email_address = config.get("email_address")
        password = config.get("password")
        use_ssl = config.get("use_ssl", True)
        smtp_server = config.get("smtp_server")
        smtp_port = config.get("smtp_port", 465)
        smtp_starttls = config.get("smtp_starttls", False)

        if not all([imap_server, smtp_server, email_address, password]):
            raise ValueError("Missing required fields: imap_server, smtp_server, email_address, password")

        connection = None
        try:
            tls_context = ssl.create_default_context()
            if use_ssl:
                connection = imaplib.IMAP4_SSL(imap_server, imap_port, ssl_context=tls_context, timeout=30)
            else:
                connection = imaplib.IMAP4(imap_server, imap_port, timeout=30)

            connection.login(email_address, password)

            typ, folder_data = connection.list()
            if typ != "OK":
                raise ValueError("Failed to retrieve folder list from server")

            folders = _parse_list_response(folder_data)
            folder_mapping: Dict[str, Optional[str]] = {
                "inbox": "INBOX", "sent": None, "drafts": None, "trash": None,
            }

            for entry in folders:
                folder_name = entry["name"]
                flags_lower = entry["flags"].lower()
                name_lower = folder_name.lower()

                if name_lower == "inbox" or "\\inbox" in flags_lower:
                    folder_mapping["inbox"] = folder_name

                if "\\sent" in flags_lower:
                    folder_mapping["sent"] = folder_name
                elif folder_mapping["sent"] is None:
                    if name_lower in ("sent", "sent mail", "sent items", "[gmail]/sent mail"):
                        folder_mapping["sent"] = folder_name
                    elif "sent" in name_lower and "inbox" not in name_lower.replace("inbox.", ""):
                        folder_mapping["sent"] = folder_name

                if "\\drafts" in flags_lower:
                    folder_mapping["drafts"] = folder_name
                elif folder_mapping["drafts"] is None:
                    if name_lower in ("drafts", "[gmail]/drafts"):
                        folder_mapping["drafts"] = folder_name
                    elif "draft" in name_lower:
                        folder_mapping["drafts"] = folder_name

                if "\\trash" in flags_lower:
                    folder_mapping["trash"] = folder_name
                elif folder_mapping["trash"] is None:
                    if name_lower in ("trash", "bin", "deleted", "deleted items", "[gmail]/trash", "[gmail]/bin"):
                        folder_mapping["trash"] = folder_name
                    elif "trash" in name_lower or "deleted" in name_lower:
                        folder_mapping["trash"] = folder_name

            if smtp_starttls:
                with smtplib.SMTP(smtp_server, smtp_port, timeout=30) as smtp_connection:
                    smtp_connection.starttls(context=tls_context)
                    smtp_connection.login(email_address, password)
            else:
                with smtplib.SMTP_SSL(smtp_server, smtp_port, context=tls_context, timeout=30) as smtp_connection:
                    smtp_connection.login(email_address, password)

            return {
                "folders": folders,
                "discovered_folders": {
                    "inbox_folder": folder_mapping.get("inbox") or "INBOX",
                    "sent_folder": folder_mapping.get("sent"),
                    "drafts_folder": folder_mapping.get("drafts"),
                    "trash_folder": folder_mapping.get("trash"),
                },
                "connection_test": "success",
            }

        except imaplib.IMAP4.error as e:
            raise ValueError(f"IMAP authentication failed: {e}")
        except smtplib.SMTPAuthenticationError as e:
            raise ValueError(f"SMTP authentication failed: {e}")
        except smtplib.SMTPException as e:
            raise ValueError(f"SMTP connection test failed: {e}")
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Connection test failed: {e}")
        finally:
            if connection:
                try:
                    connection.logout()
                except Exception:
                    pass

    def __init__(self):
        super().__init__()

        self.imap_server: Optional[str] = None
        self.imap_port: int = 993
        self.smtp_server: Optional[str] = None
        self.smtp_port: int = 465
        self.email_address: Optional[str] = None
        self.use_ssl: bool = True
        self.smtp_starttls: bool = False
        self._password: Optional[str] = None
        self._config_loaded = False

        self.inbox_folder: str = "INBOX"
        self.sent_folder: Optional[str] = "Sent"
        self.drafts_folder: Optional[str] = "Drafts"
        self.trash_folder: Optional[str] = "Trash"

        self.connection: Optional[imaplib.IMAP4] = None
        self.capabilities: FrozenSet[str] = frozenset()
        self.selected_folder: Optional[str] = None
        self.selected_readonly: Optional[bool] = None
        self.selected_uidvalidity: Optional[int] = None
        self.default_max_emails = 20

    def _load_config(self) -> None:
        if self._config_loaded:
            return

        from utils.tool_config_store import load_user_tool_config

        config = load_user_tool_config("email_tool", hydrate_secrets=True)
        if not config:
            self.logger.error("No email configuration found. Configure email in Settings > Tools.")
            raise ValueError("No email configuration found. Configure email in Settings > Tools.")

        self.imap_server = config.get("imap_server")
        self.smtp_server = config.get("smtp_server")
        self.email_address = config.get("email_address")
        self._password = config.get("password")

        if not all([self.imap_server, self.smtp_server, self.email_address, self._password]):
            missing = [f for f in ["imap_server", "smtp_server", "email_address", "password"] if not config.get(f)]
            raise ValueError(f"Missing required email config fields: {missing}")

        self.imap_port = config.get("imap_port", 993)
        self.smtp_port = config.get("smtp_port", 465)
        self.use_ssl = config.get("use_ssl", True)
        self.smtp_starttls = config.get("smtp_starttls", False)

        self.inbox_folder = config.get("inbox_folder") or "INBOX"
        self.sent_folder = config.get("sent_folder")
        self.drafts_folder = config.get("drafts_folder")
        self.trash_folder = config.get("trash_folder")

        for folder_field, folder_value in (
            ("inbox_folder", self.inbox_folder),
            ("sent_folder", self.sent_folder),
            ("drafts_folder", self.drafts_folder),
            ("trash_folder", self.trash_folder),
        ):
            _reject_crlf(folder_value, folder_field)

        self._config_loaded = True

    @property
    def password(self) -> Optional[str]:
        if not self._config_loaded:
            self._load_config()
        return self._password

    def _connect(self) -> bool:
        self.connection = None
        self.capabilities = frozenset()
        self.selected_folder = None
        self.selected_readonly = None
        self.selected_uidvalidity = None

        try:
            if self.use_ssl:
                tls_context = ssl.create_default_context()
                self.connection = imaplib.IMAP4_SSL(
                    self.imap_server, self.imap_port, ssl_context=tls_context, timeout=30
                )
            else:
                self.connection = imaplib.IMAP4(self.imap_server, self.imap_port, timeout=30)

            self.connection.login(self.email_address, self.password)
            self.capabilities = _refresh_capabilities(self.connection)
            self.logger.info(f"Connected to IMAP server {self.imap_server}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to connect to IMAP server: {e}")
            self.connection = None
            self.capabilities = frozenset()
            return False

    def _disconnect(self) -> None:
        if getattr(self, "connection", None):
            try:
                self.connection.logout()
                self.logger.info("Disconnected from IMAP server")
            except Exception as e:
                self.logger.debug(f"Error disconnecting from IMAP server: {e}")
            finally:
                self.connection = None
                self.capabilities = frozenset()
                self.selected_folder = None
                self.selected_readonly = None
                self.selected_uidvalidity = None

    def _ensure_connected(self) -> bool:
        if not self._config_loaded:
            self._load_config()
        if self.connection is not None:
            return True
        return self._connect()

    def _select_folder(
        self,
        folder_name: str,
        readonly: bool = False,
        expected_uidvalidity: Optional[int] = None,
    ) -> bool:
        """Select a folder (EXAMINE when readonly=True) and enforce UIDVALIDITY."""
        if not self._ensure_connected():
            return False

        # Reuse selection only if the mode is compatible (read-write satisfies read-only, not vice versa).
        if (
            folder_name == self.selected_folder
            and (readonly or self.selected_readonly is False)
        ):
            if (
                expected_uidvalidity is not None
                and self.selected_uidvalidity is not None
                and expected_uidvalidity != self.selected_uidvalidity
            ):
                raise ValueError(
                    f"Mailbox '{folder_name}' UIDVALIDITY changed "
                    f"(expected {expected_uidvalidity}, live {self.selected_uidvalidity}); "
                    "re-fetch email IDs before acting"
                )
            return True

        try:
            status, response = self.connection.select(_quote_mailbox(folder_name), readonly=readonly)
            if status != "OK":
                self.logger.warning(f"Failed to select folder '{folder_name}': {response}")
                return False

            self.selected_folder = folder_name
            self.selected_readonly = readonly
            self.selected_uidvalidity = _extract_uidvalidity(self.connection)
        except Exception as e:
            self.logger.error(f"Failed to select mailbox '{folder_name}': {e}")
            if self._connect():
                try:
                    status, response = self.connection.select(_quote_mailbox(folder_name), readonly=readonly)
                    if status == "OK":
                        self.selected_folder = folder_name
                        self.selected_readonly = readonly
                        self.selected_uidvalidity = _extract_uidvalidity(self.connection)
                    else:
                        return False
                except Exception:
                    return False
            else:
                return False

        if (
            expected_uidvalidity is not None
            and self.selected_uidvalidity is not None
            and expected_uidvalidity != self.selected_uidvalidity
        ):
            raise ValueError(
                f"Mailbox '{folder_name}' UIDVALIDITY changed "
                f"(expected {expected_uidvalidity}, live {self.selected_uidvalidity}); "
                "re-fetch email IDs before acting"
            )
        return True

    def _create_email_id(self, folder: str, uid: int) -> str:
        return _format_email_id(folder, uid, self.selected_uidvalidity)

    def _later_reply_file(self):
        return self.user_data_path / "later_replies.json"

    def _load_later_reply_ids(self) -> set[str]:
        path = self._later_reply_file()
        if not path.exists():
            return set()
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if not isinstance(data, list):
                return set()
            return {item for item in data if isinstance(item, str)}
        except Exception as e:
            self.logger.warning(f"Failed to load later-reply email IDs: {e}")
            return set()

    def _save_later_reply_ids(self, email_ids: set[str]) -> None:
        path = self._later_reply_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(sorted(email_ids), handle, indent=2)

    def _add_later_reply_id(self, email_id: str) -> None:
        email_ids = self._load_later_reply_ids()
        email_ids.add(email_id)
        self._save_later_reply_ids(email_ids)

    def _remove_later_reply_ids(self, removed: List[str]) -> None:
        if not removed:
            return
        email_ids = self._load_later_reply_ids()
        changed = False
        for eid in removed:
            if eid in email_ids:
                email_ids.remove(eid)
                changed = True
        if changed:
            self._save_later_reply_ids(email_ids)

    def _collect_target_ids(self, email_id: Optional[str], email_ids: Optional[List[str]]) -> List[str]:
        """Merge single `email_id` and batch `email_ids` into a deduplicated list."""
        targets: List[str] = []
        seen: set[str] = set()
        if email_id:
            targets.append(email_id)
            seen.add(email_id)
        if email_ids:
            for eid in email_ids:
                if eid and eid not in seen:
                    targets.append(eid)
                    seen.add(eid)
        return targets

    def _group_ids_by_folder(
        self, targets: List[str]
    ) -> Dict[str, List[Tuple[str, Optional[int], int]]]:
        """Parse target IDs and group by source folder for batched IMAP commands."""
        grouped: Dict[str, List[Tuple[str, Optional[int], int]]] = {}
        for eid in targets:
            folder, uidvalidity, uid = _parse_email_id(eid)
            grouped.setdefault(folder, []).append((eid, uidvalidity, uid))
        return grouped

    def _get_email_body(self, msg: email.message.Message) -> Dict[str, Any]:
        """Extract visible body text and attachment descriptors from a parsed RFC 5322 message."""
        result: Dict[str, Any] = {
            "text": "",
            "has_attachments": False,
            "attachments": [],
        }
        html_fallback_content: Optional[str] = None

        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                content_disposition = str(part.get("Content-Disposition", "")).lower()
                raw_filename = part.get_filename()
                maintype = part.get_content_maintype()

                is_attachment = (
                    "attachment" in content_disposition
                    or ("inline" in content_disposition and bool(raw_filename))
                    or (maintype not in ("text", "multipart") and bool(raw_filename))
                )
                if is_attachment:
                    result["has_attachments"] = True
                    payload = part.get_payload(decode=True)
                    decoded_name = _decode_header_value(raw_filename) if raw_filename else f"unnamed.{part.get_content_subtype()}"
                    result["attachments"].append({
                        "filename": wrap_untrusted(decoded_name, "email_header"),
                        "content_type": wrap_untrusted(content_type, "email_header"),
                        "size": len(payload) if payload else 0,
                    })
                    continue

                if content_type == "text/plain":
                    payload = part.get_payload(decode=True)
                    if payload:
                        result["text"] += _decode_part_bytes(payload, part.get_content_charset())
                elif content_type == "text/html" and html_fallback_content is None:
                    payload = part.get_payload(decode=True)
                    if payload:
                        html_fallback_content = _decode_part_bytes(payload, part.get_content_charset())
        else:
            content_type = msg.get_content_type()
            payload = msg.get_payload(decode=True)
            if payload:
                if content_type == "text/plain":
                    result["text"] = _decode_part_bytes(payload, msg.get_content_charset())
                elif content_type == "text/html":
                    html_fallback_content = _decode_part_bytes(payload, msg.get_content_charset())

        if not result["text"] and html_fallback_content:
            result["text"] = _html_to_text(html_fallback_content)

        return result

    def _build_search_terms(
        self,
        unread_only: bool = False,
        sender: Optional[str] = None,
        subject: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Tuple[List[str], List[Tuple[str, str]]]:
        """Split search criteria into ASCII tokens and non-ASCII `(KEY, value)` pairs."""
        ascii_parts: List[str] = []
        utf8_pairs: List[Tuple[str, str]] = []

        if unread_only:
            ascii_parts.append("UNSEEN")

        for key, val in (("FROM", sender), ("SUBJECT", subject)):
            if not val:
                continue
            if val.isascii():
                escaped = val.replace("\\", "\\\\").replace('"', '\\"')
                ascii_parts.append(f'{key} "{escaped}"')
            else:
                utf8_pairs.append((key, val))

        if start_date:
            norm_start = _normalize_imap_date(start_date, "start_date")
            ascii_parts.append(f"SINCE {norm_start}")

        if end_date:
            norm_end = _normalize_imap_date(end_date, "end_date")
            ascii_parts.append(f"BEFORE {norm_end}")

        return ascii_parts, utf8_pairs

    def _search_messages(
        self,
        ascii_parts: List[str],
        utf8_pairs: List[Tuple[str, str]],
    ) -> Tuple[List[int], str]:
        """Run UID SEARCH supporting both ASCII criteria and UTF-8 literals."""
        if not self._ensure_connected():
            return [], ""

        display_parts = list(ascii_parts) + [f'{k} "{v}"' for k, v in utf8_pairs]
        criteria_summary = " ".join(display_parts) if display_parts else "ALL"

        try:
            if not utf8_pairs:
                criteria = " ".join(ascii_parts) if ascii_parts else "ALL"
                typ, data = self.connection.uid("SEARCH", None, criteria)
                if typ != "OK":
                    raise ValueError(f"IMAP search was rejected by the server (status {typ}) for criteria '{criteria}'")
                if not data or not data[0]:
                    return [], criteria_summary
                return [int(u) for u in data[0].decode("ascii").split()], criteria_summary

            # imaplib supports one literal per command; intersect per-term UID sets for multi-UTF-8 queries.
            matched_set: Optional[set[int]] = None
            base_ascii = " ".join(ascii_parts)
            for idx, (key, val) in enumerate(utf8_pairs):
                self.connection.literal = val.encode("utf-8")
                args: List[Any] = ["CHARSET", "UTF-8"]
                if idx == 0 and base_ascii:
                    args.append(base_ascii)
                args.append(key)
                typ, data = self.connection.uid("SEARCH", *args)
                if typ != "OK":
                    raise ValueError(f"IMAP UTF-8 search was rejected by the server (status {typ}) for '{key}'")
                term_uids = {int(u) for u in data[0].decode("ascii").split()} if (data and data[0]) else set()
                matched_set = term_uids if matched_set is None else (matched_set & term_uids)
                if not matched_set:
                    return [], criteria_summary
            return sorted(matched_set or ()), criteria_summary
        except ValueError:
            raise
        except Exception as e:
            self.logger.error(f"Error searching messages with criteria '{criteria_summary}': {e}")
            raise ValueError(f"IMAP search failed for criteria '{criteria_summary}': {e}")

    def _fetch_large_body_from_bodystructure(self, uid: int, bs_info: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
        """Fetch only the preferred text/plain or text/html MIME part for an oversized email."""
        part_spec = bs_info["text_plain"] or bs_info["text_html"]
        is_html = bs_info["text_plain"] is None and bs_info["text_html"] is not None
        text = ""
        if part_spec:
            part_id = part_spec["part_id"]
            typ, data = self.connection.uid(
                "FETCH", str(uid), f"(UID BODY.PEEK[{part_id}]<0.{_PART_PEEK_MAX_BYTES}>)"
            )
            if typ == "OK" and data:
                records = _parse_fetch_responses(data)
                if records and records[0]["literal"]:
                    decoded_bytes = _decode_transfer_encoding(records[0]["literal"], part_spec.get("encoding"))
                    decoded_text = _decode_part_bytes(decoded_bytes, part_spec.get("charset"))
                    text = _html_to_text(decoded_text) if is_html else decoded_text
        return text, bs_info["attachments"]

    def _fetch_messages(
        self,
        uids: List[int],
        load_content: bool = True,
        max_body_chars: int = _LIST_BODY_MAX_CHARS,
    ) -> List[Dict[str, Any]]:
        """Batch-fetch headers and (when requested) attachment-free body text in UID order."""
        if not uids or not self._ensure_connected():
            return []

        folder = self.selected_folder
        header_by_uid: Dict[int, Dict[str, Any]] = {}
        parser = email.parser.BytesParser()

        for start in range(0, len(uids), _FETCH_BATCH_SIZE):
            batch = uids[start : start + _FETCH_BATCH_SIZE]
            uid_set = ",".join(str(u) for u in batch)
            typ, data = self.connection.uid(
                "FETCH",
                uid_set,
                "(UID FLAGS RFC822.SIZE BODY.PEEK[HEADER.FIELDS (FROM TO CC SUBJECT DATE MESSAGE-ID)])",
            )
            if typ != "OK" or not data:
                continue
            for rec in _parse_fetch_responses(data):
                uid = rec["uid"]
                if uid is None:
                    continue
                headers = parser.parsebytes(rec["literal"], headersonly=True) if rec["literal"] else email.message.Message()
                header_by_uid[uid] = {
                    "id": self._create_email_id(folder, uid),
                    "from": wrap_untrusted(_decode_header_value(headers.get("From", "")), "email_header"),
                    "to": wrap_untrusted(_decode_header_value(headers.get("To", "")), "email_header"),
                    "cc": wrap_untrusted(_decode_header_value(headers.get("Cc", "")), "email_header"),
                    "subject": wrap_untrusted(_decode_header_value(headers.get("Subject", "")), "email_header"),
                    "date": wrap_untrusted(_decode_header_value(headers.get("Date", "")), "email_header"),
                    "size": rec["size"],
                    "flags": rec["flags"],
                }

        if not load_content:
            return [header_by_uid[u] for u in uids if u in header_by_uid]

        # Split by size: small emails batch-fetch BODY.PEEK[]; oversized ones pull BODYSTRUCTURE + text part only.
        small_uids = [
            u for u in uids
            if u in header_by_uid and (header_by_uid[u]["size"] is None or header_by_uid[u]["size"] <= _FULL_FETCH_SIZE_LIMIT)
        ]
        large_uids = [
            u for u in uids
            if u in header_by_uid and header_by_uid[u]["size"] is not None and header_by_uid[u]["size"] > _FULL_FETCH_SIZE_LIMIT
        ]

        for start in range(0, len(small_uids), _FETCH_BATCH_SIZE):
            batch = small_uids[start : start + _FETCH_BATCH_SIZE]
            uid_set = ",".join(str(u) for u in batch)
            typ, data = self.connection.uid("FETCH", uid_set, "(UID FLAGS BODY.PEEK[])")
            if typ != "OK" or not data:
                continue
            for rec in _parse_fetch_responses(data):
                uid = rec["uid"]
                if uid not in header_by_uid or not rec["literal"]:
                    continue
                try:
                    msg = email.message_from_bytes(rec["literal"])
                    body = self._get_email_body(msg)
                    truncated_text, was_truncated, full_chars = _truncate_body(body["text"], max_body_chars)
                    item = header_by_uid[uid]
                    if rec["flags"]:
                        item["flags"] = rec["flags"]
                    item["body_text"] = wrap_untrusted(truncated_text, "email_body")
                    item["has_attachments"] = body["has_attachments"]
                    if body["has_attachments"]:
                        item["attachments"] = body["attachments"]
                    if was_truncated:
                        item["body_truncated"] = True
                        item["full_body_chars"] = full_chars
                except Exception as e:
                    self.logger.error(f"Error parsing full body for UID {uid}: {e}")

        if large_uids:
            for start in range(0, len(large_uids), _FETCH_BATCH_SIZE):
                batch = large_uids[start : start + _FETCH_BATCH_SIZE]
                uid_set = ",".join(str(u) for u in batch)
                typ, data = self.connection.uid("FETCH", uid_set, "(UID BODYSTRUCTURE)")
                if typ != "OK" or not data:
                    continue
                for uid, meta_text in _parse_bodystructure_fetch(data).items():
                    if uid not in header_by_uid:
                        continue
                    try:
                        bs_info = _inspect_bodystructure(meta_text)
                        body_text, attachments = self._fetch_large_body_from_bodystructure(uid, bs_info)
                        truncated_text, was_truncated, full_chars = _truncate_body(body_text, max_body_chars)
                        item = header_by_uid[uid]
                        item["body_text"] = wrap_untrusted(truncated_text, "email_body")
                        item["has_attachments"] = bool(attachments)
                        if attachments:
                            item["attachments"] = attachments
                        if was_truncated:
                            item["body_truncated"] = True
                            item["full_body_chars"] = full_chars
                    except Exception as e:
                        self.logger.error(f"Error fetching BODYSTRUCTURE body for UID {uid}: {e}")

        return [header_by_uid[u] for u in uids if u in header_by_uid]

    def _set_flags_batch(self, targets: List[str], flag: str, value: bool) -> None:
        """Set or unset a flag across one or more email IDs, batched per folder."""
        grouped = self._group_ids_by_folder(targets)
        command = "+FLAGS" if value else "-FLAGS"
        for folder, entries in grouped.items():
            expected_uv = next((uv for _, uv, _ in entries if uv is not None), None)
            if not self._select_folder(folder, readonly=False, expected_uidvalidity=expected_uv):
                raise ValueError(f"Failed to select folder '{folder}'")
            for _, uv, _ in entries:
                if uv is not None and self.selected_uidvalidity is not None and uv != self.selected_uidvalidity:
                    raise ValueError(
                        f"Mailbox '{folder}' UIDVALIDITY changed (expected {uv}, live {self.selected_uidvalidity})"
                    )
            uid_set = ",".join(str(uid) for _, _, uid in entries)
            typ, _ = self.connection.uid("STORE", uid_set, command, flag)
            if typ != "OK":
                raise ValueError(f"Server rejected flag change {flag} in '{folder}' (status {typ})")

    def _expunge_uids(self, uids: List[int]) -> None:
        """Mark UIDs \\Deleted and expunge via UIDPLUS when advertised."""
        uid_set = ",".join(str(u) for u in uids)
        typ, _ = self.connection.uid("STORE", uid_set, "+FLAGS", "\\Deleted")
        if typ != "OK":
            raise ValueError(f"Server rejected delete flag for UIDs {uid_set} (status {typ})")

        if "UIDPLUS" in self.capabilities:
            typ, _ = self.connection.uid("EXPUNGE", uid_set)
        else:
            typ, _ = self.connection.expunge()
        if typ != "OK":
            raise ValueError(f"Server rejected expunge (status {typ})")

    def _move_uids_in_selected_folder(self, uids: List[int], destination_folder: str) -> None:
        """Move UIDs out of the currently selected read-write folder."""
        uid_set = ",".join(str(u) for u in uids)
        quoted_dst = _quote_mailbox(destination_folder)
        if "MOVE" in self.capabilities:
            typ, _ = self.connection.uid("MOVE", uid_set, quoted_dst)
            if typ != "OK":
                raise ValueError(f"Server rejected move to '{destination_folder}' (status {typ})")
        else:
            typ, _ = self.connection.uid("COPY", uid_set, quoted_dst)
            if typ != "OK":
                raise ValueError(
                    f"Server rejected copy to '{destination_folder}' (status {typ}); source messages left intact"
                )
            self._expunge_uids(uids)

    def _parse_email_addresses(self, email_param: Optional[str]) -> Optional[str]:
        if not email_param:
            return None

        if email_param.startswith("[") and email_param.endswith("]"):
            try:
                emails = json.loads(email_param)
                if isinstance(emails, list):
                    valid_emails = [e.strip() for e in emails if e and isinstance(e, str) and e.strip()]
                    return ", ".join(valid_emails) if valid_emails else None
            except json.JSONDecodeError:
                pass

        valid_emails = [addr.strip() for addr in email_param.split(",") if addr and addr.strip()]
        return ", ".join(valid_emails) if valid_emails else None

    def _message_id_domain(self) -> str:
        if self.email_address and "@" in self.email_address:
            return self.email_address.split("@", 1)[1].strip()
        if self.smtp_server:
            return self.smtp_server.split(".", 1)[1] if "." in self.smtp_server else self.smtp_server
        return "localhost"

    def _is_gmail_smtp(self) -> bool:
        return (self.smtp_server or "").strip().lower() in _GMAIL_SMTP_HOSTS

    def _send_smtp_and_archive(self, msg: email.message.EmailMessage) -> Tuple[bool, Optional[str]]:
        """Submit via SMTP and archive to Sent with \\Seen unless Gmail SMTP auto-saves it."""
        context = ssl.create_default_context()
        if self.smtp_starttls:
            with smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=30) as server:
                server.starttls(context=context)
                server.login(self.email_address, self.password)
                server.send_message(msg)
        else:
            with smtplib.SMTP_SSL(self.smtp_server, self.smtp_port, context=context, timeout=30) as server:
                server.login(self.email_address, self.password)
                server.send_message(msg)

        # Gmail SMTP automatically stores submitted messages in [Gmail]/Sent Mail.
        if self._is_gmail_smtp():
            return True, None

        if not self.sent_folder:
            return False, "sent_folder is not configured; no Sent copy was saved"

        try:
            if not self._ensure_connected():
                return False, f"IMAP unavailable to append Sent copy to '{self.sent_folder}'"
            typ, _ = self.connection.append(
                _quote_mailbox(self.sent_folder),
                r"(\Seen)",
                imaplib.Time2Internaldate(time.time()),
                msg.as_bytes(),
            )
            if typ != "OK":
                self.logger.warning(f"Failed to save to sent folder (status {typ})")
                return False, f"no copy was saved to the Sent folder '{self.sent_folder}'"
            return True, None
        except Exception as e:
            self.logger.warning(f"Failed to save to sent folder: {e}")
            return False, f"no copy was saved to the Sent folder '{self.sent_folder}'"

    def run(
        self,
        operation: str,
        folder: str = "INBOX",
        email_id: Optional[str] = None,
        email_ids: Optional[List[str]] = None,
        unread_only: bool = False,
        load_content: bool = True,
        sender: Optional[str] = None,
        subject: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        max_emails: Optional[int] = None,
        offset: int = 0,
        permanent: bool = False,
        to: Optional[str] = None,
        body: Optional[str] = None,
        cc: Optional[str] = None,
        bcc: Optional[str] = None,
        destination_folder: Optional[str] = None,
        reasoning: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute an email operation with strict input validation and deterministic disconnect."""
        try:
            for arg_name, arg_value in (
                ("folder", folder),
                ("destination_folder", destination_folder),
                ("email_id", email_id),
                ("sender", sender),
                ("subject", subject),
                ("start_date", start_date),
                ("end_date", end_date),
            ):
                _reject_crlf(arg_value, arg_name)

            if email_ids is not None:
                for eid in email_ids:
                    _reject_crlf(eid, "email_ids")

            if operation in _MUTATING_OPERATIONS and not (reasoning and reasoning.strip()):
                raise ValueError(
                    f"reasoning is required for '{operation}'. "
                    "Explain why you are performing this action."
                )

            if max_emails is None:
                max_emails = self.default_max_emails
            elif isinstance(max_emails, str):
                max_emails = int(max_emails)
            if max_emails <= 0:
                raise ValueError("max_emails must be a positive integer")

            if isinstance(offset, str):
                offset = int(offset)
            if offset < 0:
                raise ValueError("offset must be >= 0")

            # Purely local operation — never open an IMAP socket.
            if operation == "mark_for_later_reply":
                if not email_id:
                    raise ValueError("email_id is required for mark_for_later_reply operation")
                _parse_email_id(email_id)
                self._add_later_reply_id(email_id)
                return {
                    "success": True,
                    "email_id": email_id,
                    "operation": "mark_for_later_reply",
                }

            if not self._ensure_connected():
                self.logger.error("Failed to connect to email server for email_tool")
                raise ValueError("Failed to connect to email server")

            if folder == "INBOX" and self.inbox_folder:
                folder = self.inbox_folder

            if operation in ("get_emails", "search_emails"):
                if not self._select_folder(folder, readonly=True):
                    self.logger.error(f"Failed to select folder '{folder}' in email_tool")
                    raise ValueError(f"Failed to select folder '{folder}'")

                ascii_parts, utf8_pairs = self._build_search_terms(
                    unread_only=unread_only,
                    sender=sender,
                    subject=subject,
                    start_date=start_date,
                    end_date=end_date,
                )
                if operation == "search_emails" and not ascii_parts and not utf8_pairs:
                    self.logger.error("No search criteria provided for search_emails operation in email_tool")
                    raise ValueError("At least one search criterion is required")

                matched_uids, criteria_summary = self._search_messages(ascii_parts, utf8_pairs)
                # Return newest-first so offset=0 always surfaces the latest messages.
                newest_first = list(reversed(sorted(matched_uids)))
                page_uids = newest_first[offset : offset + max_emails]
                emails = self._fetch_messages(page_uids, load_content=load_content, max_body_chars=_LIST_BODY_MAX_CHARS)

                result: Dict[str, Any] = {
                    "emails": emails,
                    "total": len(matched_uids),
                    "showing": len(emails),
                    "offset": offset,
                    "has_more": (offset + len(emails)) < len(matched_uids),
                    "content_loaded": load_content,
                }
                if operation == "search_emails":
                    result["criteria"] = criteria_summary
                return result

            elif operation == "get_email_content":
                if not email_id:
                    raise ValueError("email_id is required for get_email_content operation")

                email_folder, expected_uv, uid = _parse_email_id(email_id)
                if not self._select_folder(email_folder, readonly=True, expected_uidvalidity=expected_uv):
                    raise ValueError(f"Failed to select folder '{email_folder}'")

                items = self._fetch_messages([uid], load_content=True, max_body_chars=_CONTENT_BODY_MAX_CHARS)
                if not items:
                    self.logger.error(f"Failed to fetch email content for ID {email_id} in email_tool")
                    raise ValueError(f"Failed to fetch email content for ID {email_id}")
                item = items[0]
                if not item.get("flags"):
                    item["flags_error"] = "flags fetch failed; read state unknown"
                return item

            elif operation in ("mark_as_read", "mark_as_unread"):
                targets = self._collect_target_ids(email_id, email_ids)
                if not targets:
                    raise ValueError(f"email_id or email_ids is required for {operation} operation")
                target_summary = f"{operation} {targets[0]}" if len(targets) == 1 else f"{operation} {len(targets)} emails"
                try:
                    self._set_flags_batch(targets, "\\Seen", operation == "mark_as_read")
                except Exception as e:
                    self.logger.error(f"Failed {target_summary} in email_tool: {e}")
                    self._log_audit(operation, target_summary, reasoning, "failed", str(e))
                    raise ValueError(f"Failed {target_summary}: {e}")

                self._log_audit(operation, target_summary, reasoning, "success")
                out: Dict[str, Any] = {
                    "success": True,
                    "operation": operation,
                    "count": len(targets),
                }
                if len(targets) == 1:
                    out["email_id"] = targets[0]
                else:
                    out["email_ids"] = targets
                return out

            elif operation == "delete_email":
                targets = self._collect_target_ids(email_id, email_ids)
                if not targets:
                    raise ValueError("email_id or email_ids is required for delete_email operation")

                target_summary = f"delete {targets[0]}" if len(targets) == 1 else f"delete {len(targets)} emails"
                try:
                    grouped = self._group_ids_by_folder(targets)
                    trashed_count = 0
                    expunged_count = 0

                    for src_folder, entries in grouped.items():
                        expected_uv = next((uv for _, uv, _ in entries if uv is not None), None)
                        if not self._select_folder(src_folder, readonly=False, expected_uidvalidity=expected_uv):
                            raise ValueError(f"Failed to select folder '{src_folder}'")
                        for _, uv, _ in entries:
                            if uv is not None and self.selected_uidvalidity is not None and uv != self.selected_uidvalidity:
                                raise ValueError(
                                    f"Mailbox '{src_folder}' UIDVALIDITY changed (expected {uv}, live {self.selected_uidvalidity})"
                                )

                        uids = [uid for _, _, uid in entries]
                        should_trash = (
                            not permanent
                            and bool(self.trash_folder)
                            and src_folder != self.trash_folder
                        )
                        if should_trash:
                            self._move_uids_in_selected_folder(uids, self.trash_folder)
                            trashed_count += len(uids)
                        else:
                            self._expunge_uids(uids)
                            expunged_count += len(uids)

                    self._remove_later_reply_ids(targets)
                    self._log_audit("delete_email", target_summary, reasoning, "success")

                    out = {
                        "success": True,
                        "operation": "delete_email",
                        "count": len(targets),
                        "trashed": trashed_count,
                        "permanently_deleted": expunged_count,
                    }
                    if trashed_count and self.trash_folder:
                        out["trash_folder"] = self.trash_folder
                    if len(targets) == 1:
                        out["email_id"] = targets[0]
                    else:
                        out["email_ids"] = targets
                    return out
                except Exception as e:
                    self.logger.error(f"Failed {target_summary} in email_tool: {e}")
                    self._log_audit("delete_email", target_summary, reasoning, "failed", str(e))
                    raise ValueError(f"Failed {target_summary}: {e}")

            elif operation == "move_email":
                targets = self._collect_target_ids(email_id, email_ids)
                if not targets:
                    raise ValueError("email_id or email_ids is required for move_email operation")
                if not destination_folder:
                    raise ValueError("destination_folder is required for move_email operation")

                target_summary = (
                    f"move {targets[0]} to {destination_folder}"
                    if len(targets) == 1
                    else f"move {len(targets)} emails to {destination_folder}"
                )
                try:
                    grouped = self._group_ids_by_folder(targets)
                    for src_folder, entries in grouped.items():
                        expected_uv = next((uv for _, uv, _ in entries if uv is not None), None)
                        if not self._select_folder(src_folder, readonly=False, expected_uidvalidity=expected_uv):
                            raise ValueError(f"Failed to select folder '{src_folder}'")
                        for _, uv, _ in entries:
                            if uv is not None and self.selected_uidvalidity is not None and uv != self.selected_uidvalidity:
                                raise ValueError(
                                    f"Mailbox '{src_folder}' UIDVALIDITY changed (expected {uv}, live {self.selected_uidvalidity})"
                                )
                        uids = [uid for _, _, uid in entries]
                        self._move_uids_in_selected_folder(uids, destination_folder)

                    self._remove_later_reply_ids(targets)
                    self._log_audit("move_email", target_summary, reasoning, "success")

                    out = {
                        "success": True,
                        "destination": destination_folder,
                        "operation": "move_email",
                        "count": len(targets),
                    }
                    if len(targets) == 1:
                        out["email_id"] = targets[0]
                    else:
                        out["email_ids"] = targets
                    return out
                except Exception as e:
                    self.logger.error(f"Failed {target_summary} in email_tool: {e}")
                    self._log_audit("move_email", target_summary, reasoning, "failed", str(e))
                    raise ValueError(f"Failed {target_summary}: {e}")

            elif operation == "send_email":
                if not to:
                    raise ValueError("to is required for send_email operation")
                if not subject:
                    raise ValueError("subject is required for send_email operation")
                if not body:
                    raise ValueError("body is required for send_email operation")

                try:
                    parsed_to = self._parse_email_addresses(to)
                    if not parsed_to:
                        raise ValueError("No valid email addresses in 'to' field")

                    parsed_cc = self._parse_email_addresses(cc) if cc else None
                    parsed_bcc = self._parse_email_addresses(bcc) if bcc else None

                    msg = email.message.EmailMessage()
                    msg["Subject"] = subject
                    msg["From"] = self.email_address
                    msg["To"] = parsed_to
                    if parsed_cc:
                        msg["Cc"] = parsed_cc
                    if parsed_bcc:
                        msg["Bcc"] = parsed_bcc
                    msg["Date"] = email.utils.formatdate(localtime=True)
                    msg["Message-ID"] = email.utils.make_msgid(domain=self._message_id_domain())
                    msg.set_content(body)

                    saved_to_sent, sent_warn = self._send_smtp_and_archive(msg)

                    result: Dict[str, Any] = {
                        "success": True,
                        "to": to,
                        "subject": subject,
                        "operation": "send_email",
                    }
                    if saved_to_sent:
                        self._log_audit("send_email", f"to={to}, subject={subject}", reasoning, "success")
                    else:
                        result["saved_to_sent"] = False
                        result["warning"] = f"Email sent, but {sent_warn}"
                        self._log_audit("send_email", f"to={to}, subject={subject}", reasoning, "partial", sent_warn)
                    return result
                except Exception as e:
                    self.logger.error(f"Failed to send email in email_tool: {e}")
                    self._log_audit("send_email", f"to={to}, subject={subject}", reasoning, "failed", str(e))
                    raise ValueError(f"Failed to send email: {e}")

            elif operation == "reply_to_email":
                if not email_id:
                    raise ValueError("email_id is required for reply_to_email operation")
                if not body:
                    raise ValueError("body is required for reply_to_email operation")

                email_folder, expected_uv, uid = _parse_email_id(email_id)
                if not self._select_folder(email_folder, readonly=False, expected_uidvalidity=expected_uv):
                    raise ValueError(f"Failed to select folder '{email_folder}'")

                try:
                    typ, data = self.connection.uid(
                        "FETCH",
                        str(uid),
                        "(UID BODY.PEEK[HEADER.FIELDS (FROM REPLY-TO SUBJECT MESSAGE-ID REFERENCES)])",
                    )
                    records = _parse_fetch_responses(data) if typ == "OK" and data else []
                    if not records or not records[0]["literal"]:
                        raise ValueError("Failed to fetch original email headers for reply")

                    original_msg = email.parser.BytesParser().parsebytes(records[0]["literal"], headersonly=True)

                    msg = email.message.EmailMessage()
                    original_subject = _unfold_header(_decode_header_value(original_msg.get("Subject", "")))
                    if original_subject.lower().startswith("re:"):
                        msg["Subject"] = original_subject
                    else:
                        msg["Subject"] = f"Re: {original_subject}"

                    msg["From"] = self.email_address
                    if to:
                        parsed_to = self._parse_email_addresses(to)
                        msg["To"] = parsed_to if parsed_to else _unfold_header(_decode_header_value(original_msg.get("From", "")))
                    else:
                        reply_to = original_msg.get("Reply-To")
                        msg["To"] = _unfold_header(_decode_header_value(reply_to or original_msg.get("From", "")))

                    if cc:
                        parsed_cc = self._parse_email_addresses(cc)
                        if parsed_cc:
                            msg["Cc"] = parsed_cc
                    if bcc:
                        parsed_bcc = self._parse_email_addresses(bcc)
                        if parsed_bcc:
                            msg["Bcc"] = parsed_bcc

                    msg["Date"] = email.utils.formatdate(localtime=True)
                    msg["Message-ID"] = email.utils.make_msgid(domain=self._message_id_domain())

                    orig_msgid = _unfold_header(original_msg.get("Message-ID"))
                    if orig_msgid:
                        msg["In-Reply-To"] = orig_msgid
                        references = _unfold_header(original_msg.get("References", ""))
                        msg["References"] = f"{references} {orig_msgid}".strip()

                    msg.set_content(body)

                    saved_to_sent, sent_warn = self._send_smtp_and_archive(msg)

                    marked_answered = True
                    try:
                        self._set_flags_batch([email_id], "\\Answered", True)
                    except Exception as flag_err:
                        self.logger.warning(f"Failed to mark email {email_id} as answered: {flag_err}")
                        marked_answered = False

                    self._remove_later_reply_ids([email_id])

                    result = {
                        "success": True,
                        "replied_to": email_id,
                        "subject": wrap_untrusted(_decode_header_value(str(msg["Subject"])), "email_header"),
                        "operation": "reply_to_email",
                    }
                    reply_warnings: List[str] = []
                    if not saved_to_sent and sent_warn:
                        result["saved_to_sent"] = False
                        reply_warnings.append(sent_warn)
                    if not marked_answered:
                        result["marked_answered"] = False
                        reply_warnings.append(f"source email {email_id} was not marked as answered")
                    if reply_warnings:
                        result["warning"] = "Reply sent, but " + "; ".join(reply_warnings)
                        self._log_audit(
                            "reply_to_email", f"reply to {email_id}", reasoning, "partial", "; ".join(reply_warnings)
                        )
                    else:
                        self._log_audit("reply_to_email", f"reply to {email_id}", reasoning, "success")
                    return result
                except Exception as e:
                    self.logger.error(f"Failed to reply to email in email_tool: {e}")
                    self._log_audit("reply_to_email", f"reply to {email_id}", reasoning, "failed", str(e))
                    raise ValueError(f"Failed to reply to email: {e}")

            elif operation == "create_draft":
                if not to:
                    raise ValueError("to is required for create_draft operation")
                if not subject:
                    raise ValueError("subject is required for create_draft operation")
                if not body:
                    raise ValueError("body is required for create_draft operation")

                try:
                    parsed_to = self._parse_email_addresses(to)
                    if not parsed_to:
                        raise ValueError("No valid email addresses in 'to' field")

                    msg = email.message.EmailMessage()
                    msg["Subject"] = subject
                    msg["From"] = self.email_address
                    msg["To"] = parsed_to
                    if cc:
                        parsed_cc = self._parse_email_addresses(cc)
                        if parsed_cc:
                            msg["Cc"] = parsed_cc
                    if bcc:
                        parsed_bcc = self._parse_email_addresses(bcc)
                        if parsed_bcc:
                            msg["Bcc"] = parsed_bcc
                    msg["Date"] = email.utils.formatdate(localtime=True)
                    msg["Message-ID"] = email.utils.make_msgid(domain=self._message_id_domain())
                    msg.set_content(body)

                    # imaplib.append defaults falsy mailbox to INBOX; fail loudly instead.
                    if not self.drafts_folder:
                        raise ValueError(
                            "Drafts folder is not configured; cannot create draft "
                            "(configure drafts_folder in Settings > Tools)"
                        )
                    typ, _ = self.connection.append(
                        _quote_mailbox(self.drafts_folder),
                        r"(\Draft \Seen)",
                        imaplib.Time2Internaldate(time.time()),
                        msg.as_bytes(),
                    )
                    if typ != "OK":
                        raise ValueError(
                            f"Server rejected draft append (status {typ}) to drafts folder '{self.drafts_folder}'"
                        )

                    self._log_audit("create_draft", f"draft to={to}, subject={subject}", reasoning, "success")
                    return {
                        "success": True,
                        "to": to,
                        "subject": subject,
                        "operation": "create_draft",
                    }
                except Exception as e:
                    self.logger.error(f"Failed to create draft in email_tool: {e}")
                    self._log_audit("create_draft", f"draft to={to}, subject={subject}", reasoning, "failed", str(e))
                    raise ValueError(f"Failed to create draft: {e}")

            elif operation == "list_folders":
                try:
                    typ, folder_data = self.connection.list()
                    if typ != "OK":
                        raise ValueError("Failed to retrieve folder list")
                    return {
                        "folders": _parse_list_response(folder_data),
                        "current_folder": self.selected_folder,
                    }
                except Exception as e:
                    self.logger.error(f"Error listing folders in email_tool: {e}")
                    raise ValueError(f"Error listing folders: {e}")

            elif operation == "get_emails_for_later_reply":
                saved_ids = sorted(self._load_later_reply_ids())
                emails: List[Dict[str, Any]] = []
                stale_ids: List[str] = []

                grouped: Dict[str, List[Tuple[str, Optional[int], int]]] = {}
                for eid in saved_ids:
                    try:
                        folder_name, uv, uid = _parse_email_id(eid)
                        grouped.setdefault(folder_name, []).append((eid, uv, uid))
                    except ValueError as e:
                        self.logger.warning(f"Skipping invalid later-reply email ID '{eid}': {e}")

                for folder_name, entries in grouped.items():
                    try:
                        if not self._select_folder(folder_name, readonly=True):
                            self.logger.warning(f"Failed to select folder '{folder_name}' for later replies")
                            continue
                        valid_uids: List[int] = []
                        for eid, uv, uid in entries:
                            if uv is not None and self.selected_uidvalidity is not None and uv != self.selected_uidvalidity:
                                stale_ids.append(eid)
                                continue
                            valid_uids.append(uid)
                        if valid_uids:
                            emails.extend(self._fetch_messages(valid_uids, load_content=False))
                    except Exception as e:
                        self.logger.error(f"Error fetching later-reply headers from '{folder_name}': {e}")

                out = {
                    "emails": emails,
                    "count": len(emails),
                }
                if stale_ids:
                    out["stale_email_ids"] = stale_ids
                return out

            else:
                self.logger.error(f"Unknown operation '{operation}' in email_tool")
                raise ValueError(f"Unknown operation: {operation}")
        except Exception as e:
            self.logger.error(f"Error executing email_tool operation '{operation}': {e}")
            raise
        finally:
            # ToolRepository.invoke_tool instantiates a fresh EmailTool per call;
            # close the IMAP socket deterministically rather than waiting for __del__.
            self._disconnect()

    def _ensure_audit_table(self) -> None:
        self.db.create_table(
            "email_action_audit",
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "timestamp TEXT NOT NULL DEFAULT (datetime('now')), "
            "operation TEXT NOT NULL, "
            "encrypted__target_summary TEXT, "
            "encrypted__reasoning TEXT NOT NULL, "
            "status TEXT NOT NULL, "
            "encrypted__error_message TEXT",
        )

    def _log_audit(
        self,
        operation: str,
        target_summary: str,
        reasoning: str,
        status: str,
        error_message: Optional[str] = None,
    ) -> None:
        try:
            self._ensure_audit_table()
            self.db.insert("email_action_audit", {
                "operation": operation,
                "encrypted__target_summary": target_summary,
                "encrypted__reasoning": reasoning,
                "status": status,
                "encrypted__error_message": error_message,
            })
        except Exception as e:
            self.logger.error(f"Failed to log email audit: {e}")

    def __del__(self):
        try:
            self._disconnect()
        except Exception:
            pass


# ACCEPTED-RESIDUAL: dead — `rg 'create_email_tool'` matches this definition only; every path constructs EmailTool through ToolRepository.get_tool.
def create_email_tool():
    return EmailTool()
