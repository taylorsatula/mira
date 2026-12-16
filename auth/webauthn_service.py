"""Passkey ceremonies: options generation, verification, and the classification of their failures.

Each ceremony is a pair of calls. The options generator stores a challenge in
Valkey under `webauthn_challenge:` with a short TTL; the verifier retrieves it
with `getdel_json`, so the challenge is consumed one-shot and a replayed response
finds none and fails as `invalid_challenge`. Any path that stores a challenge
with a plain `json_set_with_expiry` reopens replay.

Challenges are keyed differently per ceremony because the user is known at
different moments. Registration and the email-keyed login key by user id. A
discoverable login has no user yet, so it keys by an opaque `challenge_id` the
client echoes back on completion, and the user is then identified from the
credential's userHandle.

`_is_server_config_validation_error` is the load-bearing split in the error
taxonomy. An origin or RP-ID mismatch compares the client's data against server
configuration and means `APP_URL` is wrong, so it raises `internal_error`; every
other `WebAuthnException` means the client-supplied credential could not be
validated and raises `invalid_credential`. Collapsing the two reports a broken
deployment as every user's client error. The check matches the library's message
text; wording drift in a future `webauthn` release silently reclassifies a server
fault as `invalid_credential` rather than crashing.

`rp_id` and the expected origin both derive from `config.APP_URL` (the parsed
hostname), so both move together with that one Vault value.
"""

import json
import logging
import secrets
from typing import Optional, Dict, Any, List

from webauthn import (
    generate_registration_options,
    verify_registration_response,
    generate_authentication_options,
    verify_authentication_response,
    options_to_json
)
from webauthn.helpers import base64url_to_bytes, bytes_to_base64url
from webauthn.helpers.exceptions import WebAuthnException
from webauthn.helpers.structs import (
    AuthenticatorSelectionCriteria,
    UserVerificationRequirement,
    PublicKeyCredentialDescriptor,
    AuthenticatorTransport,
    AuthenticatorAttachment,
    ResidentKeyRequirement
)

from utils.timezone_utils import utc_now
from utils.user_context import get_current_user_id
from clients.valkey_client import get_valkey
from .config import config
from .database import AuthDatabase
from .exceptions import AuthError

logger = logging.getLogger(__name__)


# Origin/RP-ID mismatches compare CLIENT data to SERVER config (self.origin =
# config.APP_URL, self.rp_id derived from it): under a misconfigured APP_URL
# every ceremony fails this way, so a 400 invalid_credential masks a server
# fault as client error. Matched on the library's message text (stable across
# webauthn 2.x); wording drift falls back to invalid_credential, never a crash.
def _is_server_config_validation_error(e: WebAuthnException) -> bool:
    """True when the failure is a server origin/RP-ID misconfiguration."""
    msg = str(e)
    return "Unexpected client data origin" in msg or "Unexpected RP ID hash" in msg


class WebAuthnService:
    """Service for WebAuthn biometric authentication."""

    def __init__(self):
        self.db = AuthDatabase()
        self.rp_id = self._get_rp_id()
        self.rp_name = "MIRA"
        self.origin = config.APP_URL
        self.challenge_prefix = "webauthn_challenge:"
        self.challenge_ttl = 300

    def _get_rp_id(self) -> str:
        """Extract RP ID from app URL."""
        from urllib.parse import urlparse
        parsed = urlparse(config.APP_URL)
        if not parsed.hostname:
            raise ValueError(f"Cannot extract hostname from APP_URL: {config.APP_URL}")
        return parsed.hostname

    def _challenge_key(self, user_id: str, operation: str) -> str:
        """Build the Valkey challenge key for a user and operation."""
        return f"{self.challenge_prefix}{user_id}:{operation}"

    def _discoverable_challenge_key(self, challenge_id: str) -> str:
        """Build the Valkey challenge key for a discoverable (emailless) login ceremony."""
        return f"{self.challenge_prefix}discoverable:{challenge_id}"

    def _store_challenge(
        self,
        challenge: bytes,
        operation: str,
        user_id: Optional[str] = None
    ) -> None:
        """Store challenge in Valkey with expiration."""
        try:
            challenge_user_id = user_id or get_current_user_id()
            valkey = get_valkey()
            data = {
                "challenge": challenge.hex(),
                "created_at": utc_now().isoformat()
            }
            valkey.json_set_with_expiry(
                self._challenge_key(challenge_user_id, operation),
                "$",
                data,
                self.challenge_ttl
            )
        except Exception as e:
            logger.error(f"Failed to store challenge: {e}", exc_info=True)
            raise AuthError("internal_error", "Failed to store challenge")

    def _get_challenge(self, operation: str, user_id: Optional[str] = None) -> Optional[bytes]:
        """
        Retrieve challenge from Valkey.

        Returns None if challenge doesn't exist or is corrupted (legitimate cases).
        Raises exception if infrastructure fails.
        """
        challenge_user_id = user_id or get_current_user_id()
        valkey = get_valkey()
        key = self._challenge_key(challenge_user_id, operation)
        try:
            data = valkey.getdel_json(key)
        except json.JSONDecodeError:
            # Only a corrupt payload is an "expired challenge"; Valkey outages
            # must propagate so callers see infrastructure failure, not 4xx.
            logger.warning("Corrupt WebAuthn challenge payload in Valkey; treating as expired", exc_info=True)
            return None

        if not isinstance(data, list) or not data:
            return None
        entry = data[0]
        if not isinstance(entry, dict):
            logger.warning("WebAuthn challenge payload was not an object; treating as expired")
            return None
        challenge_hex = entry.get("challenge")
        if not isinstance(challenge_hex, str) or not challenge_hex:
            return None

        try:
            return bytes.fromhex(challenge_hex)
        except (TypeError, ValueError):
            logger.warning("Corrupt WebAuthn challenge hex in Valkey; treating as expired")
            return None

    def generate_registration_options(self, email: str) -> Dict[str, Any]:
        """Generate WebAuthn registration options."""
        try:
            user_id = get_current_user_id()
            user = self.db.get_user_by_id(user_id)
            if not user:
                raise AuthError("user_not_found", "User not found")

            # Credentials are keyed by their base64url credential ID — the exact
            # encoding browsers send back in ceremonies.
            existing_creds = []
            if user.webauthn_credentials:
                for cred_id, cred_data in user.webauthn_credentials.items():
                    existing_creds.append(
                        PublicKeyCredentialDescriptor(
                            id=base64url_to_bytes(cred_id),
                            transports=[AuthenticatorTransport.INTERNAL]
                        )
                    )

            options = generate_registration_options(
                rp_id=self.rp_id,
                rp_name=self.rp_name,
                user_id=user_id.encode('utf-8'),
                user_name=email,
                user_display_name=email,
                authenticator_selection=AuthenticatorSelectionCriteria(
                    authenticator_attachment=AuthenticatorAttachment.PLATFORM,
                    resident_key=ResidentKeyRequirement.REQUIRED,
                    user_verification=UserVerificationRequirement.REQUIRED
                ),
                exclude_credentials=existing_creds
            )

            self._store_challenge(options.challenge, "register")

            return json.loads(options_to_json(options))

        except AuthError:
            raise
        except Exception as e:
            logger.error(f"Failed to generate registration options: {e}", exc_info=True)
            raise AuthError("internal_error", "Failed to generate registration options")

    def verify_registration(
        self,
        credential_json: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Verify registration response and store credential."""
        try:
            user_id = get_current_user_id()
            expected_challenge = self._get_challenge("register")
            if not expected_challenge:
                raise AuthError("invalid_challenge", "Challenge expired or not found")

            verification = verify_registration_response(
                credential=credential_json,
                expected_challenge=expected_challenge,
                expected_origin=self.origin,
                expected_rp_id=self.rp_id
            )

            # Prepare credential data for storage, keyed by the base64url
            # credential ID the browser returns in every ceremony.
            credential_id = bytes_to_base64url(verification.credential_id)
            credential_data = {
                "public_key": verification.credential_public_key.hex(),
                "credential_id": credential_id,
                "sign_count": verification.sign_count,
                "aaguid": verification.aaguid,
                "created_at": utc_now().isoformat(),
                "credential_device_type": verification.credential_device_type.value,
                "credential_backed_up": verification.credential_backed_up,
                "name": f"Biometric Device {credential_id[:8]}"
            }

            # Zero rows means the user vanished or this credential ID is
            # already registered — must not report success.
            if not self.db.add_webauthn_credential(
                user_id, credential_data["credential_id"], credential_data
            ):
                raise AuthError(
                    "credential_registration_failed",
                    "Credential registration did not complete; no change was stored"
                )

            return {
                "verified": True,
                "credential_id": credential_data["credential_id"]
            }

        except AuthError:
            raise
        except WebAuthnException as e:
            # The library raises WebAuthnException for every failure to
            # validate the CLIENT-SUPPLIED credential (malformed structure,
            # wrong challenge, bad signature). That is client input, not an
            # internal fault: classify it as a 4xx `invalid_credential` and log
            # the specifics server-side — the client envelope must not leak
            # validation internals. The one exception is an origin/RP-ID
            # mismatch, which indicts SERVER configuration and surfaces as
            # `internal_error` (see _is_server_config_validation_error).
            if _is_server_config_validation_error(e):
                logger.error(
                    "WebAuthn origin/RP-ID mismatch — check APP_URL configuration: %s", e)
                raise AuthError(
                    "internal_error", "WebAuthn server configuration mismatch (origin/RP ID)")
            logger.warning("WebAuthn registration credential validation failed: %s", e)
            raise AuthError("invalid_credential", "The supplied credential could not be validated")
        except Exception as e:
            logger.error(f"Failed to verify registration: {e}", exc_info=True)
            raise AuthError("internal_error", "Failed to verify registration")

    def generate_authentication_options(self, email: str) -> Dict[str, Any]:
        """Generate WebAuthn authentication options."""
        try:
            user = self.db.get_user_by_email(email)
            if not user:
                raise AuthError("user_not_found", "User not found")

            user_creds = user.webauthn_credentials or {}
            if not user_creds:
                raise AuthError("no_credentials", "No biometric credentials registered")

            allow_credentials = []
            for cred_id, cred_data in user_creds.items():
                allow_credentials.append(
                    PublicKeyCredentialDescriptor(
                        id=base64url_to_bytes(cred_id),
                        transports=[AuthenticatorTransport.INTERNAL]
                    )
                )

            options = generate_authentication_options(
                rp_id=self.rp_id,
                allow_credentials=allow_credentials,
                user_verification=UserVerificationRequirement.REQUIRED
            )

            # Store challenge under the authenticating user because login occurs
            # before request context exists.
            self._store_challenge(options.challenge, "authenticate", str(user.id))

            return json.loads(options_to_json(options))

        except AuthError:
            raise
        except Exception as e:
            logger.error(f"Failed to generate authentication options: {e}", exc_info=True)
            raise AuthError("internal_error", "Failed to generate authentication options")

    def generate_discoverable_authentication_options(self) -> Dict[str, Any]:
        """
        Generate WebAuthn authentication options for a discoverable login.

        No email is supplied: the browser offers every passkey registered for
        this RP on the device, and the response's userHandle identifies the
        user. The options dict carries an extra ``challenge_id`` the client
        must echo back on completion, because no user is known yet to key the
        challenge by.
        """
        try:
            options = generate_authentication_options(
                rp_id=self.rp_id,
                user_verification=UserVerificationRequirement.REQUIRED
            )

            challenge_id = secrets.token_hex(16)
            self._store_discoverable_challenge(options.challenge, challenge_id)

            result = json.loads(options_to_json(options))
            result["challenge_id"] = challenge_id
            return result

        except AuthError:
            raise
        except Exception as e:
            logger.error(f"Failed to generate discoverable authentication options: {e}", exc_info=True)
            raise AuthError("internal_error", "Failed to generate authentication options")

    def _store_discoverable_challenge(self, challenge: bytes, challenge_id: str) -> None:
        """Store a discoverable-login challenge in Valkey keyed by its opaque ID."""
        try:
            valkey = get_valkey()
            data = {
                "challenge": challenge.hex(),
                "created_at": utc_now().isoformat()
            }
            valkey.json_set_with_expiry(
                self._discoverable_challenge_key(challenge_id),
                "$",
                data,
                self.challenge_ttl
            )
        except Exception as e:
            logger.error(f"Failed to store discoverable challenge: {e}", exc_info=True)
            raise AuthError("internal_error", "Failed to store challenge")

    def _get_discoverable_challenge(self, challenge_id: str) -> Optional[bytes]:
        """
        Retrieve a discoverable-login challenge by its opaque ID.

        Returns None when the challenge expired or never existed (legitimate
        cases). Raises on infrastructure failure.
        """
        try:
            bytes.fromhex(challenge_id)
        except ValueError:
            return None

        valkey = get_valkey()
        key = self._discoverable_challenge_key(challenge_id)
        try:
            data = valkey.getdel_json(key)
        except json.JSONDecodeError:
            # Only a corrupt payload is an "expired challenge"; Valkey outages
            # must propagate so callers see infrastructure failure, not 4xx.
            logger.warning("Corrupt discoverable WebAuthn challenge payload in Valkey; treating as expired", exc_info=True)
            return None

        if not isinstance(data, list) or not data:
            return None
        entry = data[0]
        if not isinstance(entry, dict):
            logger.warning("Discoverable WebAuthn challenge payload was not an object; treating as expired")
            return None
        challenge_hex = entry.get("challenge")
        if not isinstance(challenge_hex, str) or not challenge_hex:
            return None

        try:
            return bytes.fromhex(challenge_hex)
        except (TypeError, ValueError):
            logger.warning("Corrupt discoverable WebAuthn challenge hex in Valkey; treating as expired")
            return None

    def _verify_credential_response(
        self,
        user,
        credential_json: Dict[str, Any],
        expected_challenge: bytes
    ) -> None:
        """
        Verify one authentication response against the user's stored
        credentials and record the new sign count. Shared by the email-keyed
        and discoverable login paths.
        """
        credential_id = credential_json.get("id", "")

        user_creds = user.webauthn_credentials or {}
        stored_cred = user_creds.get(credential_id)

        if not stored_cred:
            raise AuthError("unknown_credential", "Unknown credential")

        verification = verify_authentication_response(
            credential=credential_json,
            expected_challenge=expected_challenge,
            expected_origin=self.origin,
            expected_rp_id=self.rp_id,
            credential_public_key=bytes.fromhex(stored_cred["public_key"]),
            credential_current_sign_count=stored_cred["sign_count"]
        )

        self.db.update_credential_sign_count(
            str(user.id),
            credential_id,
            verification.new_sign_count,
            utc_now().isoformat()
        )

    def verify_authentication(
        self,
        email: str,
        credential_json: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Verify authentication response."""
        try:
            user = self.db.get_user_by_email(email)
            if not user:
                raise AuthError("user_not_found", "User not found")

            user_id = str(user.id)

            expected_challenge = self._get_challenge("authenticate", user_id)
            if not expected_challenge:
                raise AuthError("invalid_challenge", "Challenge expired or not found")

            self._verify_credential_response(user, credential_json, expected_challenge)

            self.db.update_user_login(user_id)

            return {
                "verified": True,
                "user_id": user_id,
                "email": email
            }

        except AuthError:
            raise
        except WebAuthnException as e:
            # Client-supplied credential failed validation — see the matching
            # branch in verify_registration for the classification rationale
            # (origin/RP-ID mismatch = server config, internal_error).
            if _is_server_config_validation_error(e):
                logger.error(
                    "WebAuthn origin/RP-ID mismatch — check APP_URL configuration: %s", e)
                raise AuthError(
                    "internal_error", "WebAuthn server configuration mismatch (origin/RP ID)")
            logger.warning("WebAuthn authentication credential validation failed: %s", e)
            raise AuthError("invalid_credential", "The supplied credential could not be validated")
        except Exception as e:
            logger.error(f"Failed to verify authentication: {e}", exc_info=True)
            raise AuthError("internal_error", "Failed to verify authentication")

    def verify_discoverable_authentication(
        self,
        challenge_id: str,
        credential_json: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Verify a discoverable authentication response. The user is identified
        by the credential's userHandle rather than a supplied email.
        """
        try:
            expected_challenge = self._get_discoverable_challenge(challenge_id)
            if not expected_challenge:
                raise AuthError("invalid_challenge", "Challenge expired or not found")

            response = credential_json.get("response")
            user_handle = response.get("userHandle") if isinstance(response, dict) else None
            if not user_handle:
                raise AuthError("unknown_credential", "Credential did not disclose a user handle")

            try:
                user_id = base64url_to_bytes(user_handle).decode("utf-8")
            except ValueError:
                # A malformed client-supplied userHandle (bad base64url or
                # non-UTF-8 — UnicodeDecodeError is a ValueError) is client
                # input, not an internal fault.
                raise AuthError("invalid_credential", "The supplied credential could not be validated")

            user = self.db.get_user_by_id(user_id)
            if not user:
                raise AuthError("user_not_found", "User not found")

            self._verify_credential_response(user, credential_json, expected_challenge)

            self.db.update_user_login(user_id)

            return {
                "verified": True,
                "user_id": user_id,
                "email": user.email
            }

        except AuthError:
            raise
        except WebAuthnException as e:
            # Client-supplied credential failed validation — see the matching
            # branch in verify_registration for the classification rationale
            # (origin/RP-ID mismatch = server config, internal_error).
            if _is_server_config_validation_error(e):
                logger.error(
                    "WebAuthn origin/RP-ID mismatch — check APP_URL configuration: %s", e)
                raise AuthError(
                    "internal_error", "WebAuthn server configuration mismatch (origin/RP ID)")
            logger.warning("WebAuthn discoverable authentication credential validation failed: %s", e)
            raise AuthError("invalid_credential", "The supplied credential could not be validated")
        except Exception as e:
            logger.error(f"Failed to verify discoverable authentication: {e}", exc_info=True)
            raise AuthError("internal_error", "Failed to verify authentication")

    def remove_credential(self, credential_id: str) -> bool:
        """Remove a WebAuthn credential."""
        try:
            user_id = get_current_user_id()
            user = self.db.get_user_by_id(user_id)
            if not user:
                raise AuthError("user_not_found", "User not found")

            # Zero rows means the user vanished or this credential ID is no
            # longer registered — must not report success.
            if not self.db.remove_webauthn_credential(user_id, credential_id):
                raise AuthError("credential_not_found", "Credential not found")

            return True

        except AuthError:
            raise
        except Exception as e:
            logger.error(f"Failed to remove credential: {e}", exc_info=True)
            raise AuthError("internal_error", "Failed to remove credential")

    def list_credentials(self) -> List[Dict[str, Any]]:
        """List user's WebAuthn credentials."""
        user_id = get_current_user_id()
        user = self.db.get_user_by_id(user_id)
        if not user:
            raise AuthError("user_not_found", f"Authenticated user {user_id} not found in database")

        user_creds = user.webauthn_credentials or {}

        credentials = []
        for cred_id, cred_data in user_creds.items():
            credentials.append({
                "id": cred_id,
                "name": cred_data.get("name", "Biometric Device"),
                "created_at": cred_data.get("created_at"),
                "last_used_at": cred_data.get("last_used_at"),
                "device_type": cred_data.get("credential_device_type", "platform"),
                "backed_up": cred_data.get("credential_backed_up", False)
            })

        return credentials
