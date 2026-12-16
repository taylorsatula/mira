"""Structured security-event logging that never records a usable credential or address.

`SecurityLogger.log_event` is the single place that decides what identifying data
leaves the process for an auth event: the email is partially masked by
`sanitize_email` (enough of the local part to spot a pattern, never the whole
address), the user agent is truncated, and fields the caller left unset are
dropped instead of being logged as `None`. Success logs at info, failure at
warning.

The `auth.*` event names passed as `event_type` are the review surface for
authentication traffic — grep `log_event(` to enumerate them. `details` is
forwarded unmodified, so a caller that puts a raw address or a token in it
bypasses the masking entirely; that dict is the one field this module cannot
sanitize for you.
"""

import logging
from typing import Dict, Any, Optional
from utils.timezone_utils import utc_now

logger = logging.getLogger(__name__)


def sanitize_email(email: str) -> str:
    """Mask an address to enough of the local part to spot a pattern, never the whole value."""
    if not email or '@' not in email:
        return "***"

    local, domain = email.split('@', 1)

    if len(local) <= 5:
        if len(local) <= 2:
            sanitized_local = "*" * len(local)
        else:
            sanitized_local = local[0] + "*" * (len(local) - 2) + local[-1]
    else:
        sanitized_local = local[:2] + "*" * (len(local) - 5) + local[-3:]

    return f"{sanitized_local}@{domain}"


class SecurityLogger:
    """Log security events without exposing sensitive data."""

    def __init__(self):
        self.logger = logger

    def _sanitize_email(self, email: str) -> str:
        """Sanitize email showing partial info for pattern detection."""
        return sanitize_email(email)

    def log_event(
        self,
        event_type: str,
        success: bool = True,
        user_id: str = None,
        email: str = None,
        ip_address: str = None,
        user_agent: str = None,
        details: Optional[Dict[str, Any]] = None
    ):
        """
        Log a security event with user tracing capability.

        Args:
            event_type: Type of security event (e.g., 'auth.magic_link_request')
            success: Whether the event was successful
            user_id: User UUID for tracing malicious actors
            email: Email address (will be sanitized)
            ip_address: Client IP address
            user_agent: Client user agent string
            details: Additional event details
        """
        log_data = {
            "timestamp": utc_now().isoformat(),
            "event": event_type,
            "success": success,
            "user_id": user_id,
            "email_sanitized": self._sanitize_email(email) if email else None,
            "ip": ip_address,
            "user_agent": user_agent[:100] if user_agent else None,
            "details": details or {}
        }

        log_data = {k: v for k, v in log_data.items() if v is not None}

        if success:
            self.logger.info(f"Security event: {event_type}", extra=log_data)
        else:
            self.logger.warning(f"Security event failed: {event_type}", extra=log_data)

        return log_data


security_logger = SecurityLogger()
