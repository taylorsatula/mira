"""
InboxPollerService — polls an IMAP inbox for unread email headers while a
conversation segment is active.

The only SegmentPoller subclass. Each cycle logs in, searches UNSEEN, and
fetches From/Subject/Date for the newest MAX_UNREAD_EMAILS messages, publishing
them as the EmailTrinket snapshot so the model can mention mail the user never
shows it. No bodies are fetched.

Two properties a cycle must preserve. The mailbox is opened with
`select(_quote_mailbox(folder), readonly=True)` (after `_reject_crlf`) and
headers are read through `BODY.PEEK`, so polling never sets \\Seen — a plain
FETCH would mark the user's mail read as a side effect of a chat turn,
destructive and invisible to them. And each UID is namespaced with folder and
`UIDVALIDITY` (`folder:v<uidvalidity>:<uid>` when available, else `folder:uid`),
so IDs handed into `email_tool` fail loudly if mailbox UIDVALIDITY shifts.

Failure classification follows the base contract: an empty UNSEEN result
returns `[]` and renders as "no unread mail", while a failed login, select, or
fetch returns None so the trinket keeps serving its last snapshot through the
outage. Every exception in the cycle becomes None for the same reason rather
than escaping into the poll thread. The IMAP socket timeout is 15s against the
base's 5s stop join, so a cycle in progress outlives a segment collapse.

Credentials come from the user's `email_tool` config, hydrated through the tool
config store; a config missing `imap_server`, `email_address`, or `password`
logs the missing field names and returns None — no poller start, no exception.
"""
from __future__ import annotations

import email.parser
import imaplib
import logging
import ssl

from cns.services.pollers.segment_poller import SegmentPoller
from tools.implementations.email_tool import (
    _decode_header_value,
    _extract_uidvalidity,
    _format_email_id,
    _parse_fetch_responses,
    _quote_mailbox,
    _reject_crlf,
)

logger = logging.getLogger(__name__)

MAX_UNREAD_EMAILS = 20


class InboxPollerService(SegmentPoller):
    """IMAP inbox poller — polls unread email headers every 3 minutes."""

    poll_interval_seconds = 180
    target_trinket = 'EmailTrinket'
    poller_name = 'inbox'

    def _try_load_config(self) -> dict | None:
        """Load IMAP credentials from the user's email_tool config.

        Infrastructure failures (Vault down, DB unreachable) propagate —
        the event bus catches and logs them. Only returns None when the
        user genuinely has no email credentials configured.
        """
        from utils.tool_config_store import load_user_tool_config

        config = load_user_tool_config("email_tool", hydrate_secrets=True)
        if not config:
            return None

        required = ('imap_server', 'email_address', 'password')
        missing = [f for f in required if not config.get(f)]
        if missing:
            logger.warning(
                f"inbox poller: email_tool config missing {missing}, "
                "skipping poller start"
            )
            return None

        return {
            'imap_server': config['imap_server'],
            'imap_port': config.get('imap_port', 993),
            'email_address': config['email_address'],
            'password': config['password'],
            'use_ssl': config.get('use_ssl', True),
            'inbox_folder': config.get('inbox_folder') or 'INBOX',
        }

    def _poll_once(self, config: dict) -> list[dict] | None:
        """Fetch unread email headers via IMAP.

        Returns list of email header dicts on success, empty list if no
        unread emails, None on IMAP failure (transient — next cycle retries).
        """
        conn = None
        try:
            folder = config['inbox_folder']
            _reject_crlf(folder, 'inbox_folder')

            if config['use_ssl']:
                conn = imaplib.IMAP4_SSL(
                    config['imap_server'],
                    config['imap_port'],
                    ssl_context=ssl.create_default_context(),
                    timeout=15,
                )
            else:
                conn = imaplib.IMAP4(
                    config['imap_server'],
                    config['imap_port'],
                    timeout=15,
                )
            conn.login(config['email_address'], config['password'])

            typ, _ = conn.select(_quote_mailbox(folder), readonly=True)
            if typ != 'OK':
                logger.warning(f"inbox poller: could not select {folder}")
                return None

            uidvalidity = _extract_uidvalidity(conn)

            typ, data = conn.uid('SEARCH', None, 'UNSEEN')
            if typ != 'OK' or not data or not data[0]:
                return []

            uid_list = data[0].decode('ascii').split()
            uid_list = uid_list[-MAX_UNREAD_EMAILS:]

            uid_set = ','.join(uid_list)
            typ, fetch_data = conn.uid(
                'FETCH', uid_set,
                '(UID BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])',
            )
            if typ != 'OK':
                logger.warning("inbox poller: FETCH failed")
                return None

            emails = []
            parser = email.parser.BytesParser()

            for rec in _parse_fetch_responses(fetch_data):
                uid = rec['uid']
                if uid is None or not rec['literal']:
                    continue

                msg = parser.parsebytes(rec['literal'], headersonly=True)
                emails.append({
                    'uid': _format_email_id(folder, uid, uidvalidity),
                    'from_addr': _decode_header_value(msg.get('From', '')),
                    'subject': _decode_header_value(msg.get('Subject', '')),
                    'date': msg.get('Date', ''),
                })

            return emails

        except Exception as e:
            logger.warning(f"inbox poller: poll failed: {e}")
            return None

        finally:
            if conn is not None:
                try:
                    conn.logout()
                except Exception:
                    pass
