"""
Database operations for the lean auth system.

Session discipline is the security contract of this module:
pre-authentication reads — user lookup, magic-link CRUD, API-token hash
validation — run on the BYPASSRLS admin session because they happen before
any user context exists, and post-authentication per-user token operations
run on `get_session(user_id)` so RLS on `api_tokens` enforces ownership.
With RLS enabled on `users`, `magic_links` and `api_tokens`, using the wrong
side of this split does not error — the fail-closed `NULLIF` policy predicate
yields silent zero-row results.

Account bootstrap is the second mechanism here. `initialize_mira_account`
creates the continuum and then `_prepopulate_welcome_content` appends five
orientation messages, each in its own `UnitOfWork` with a pause between: the
rows are timestamped sequentially and one batch collides on the key. A failure
anywhere propagates to the caller, whose teardown removes the account.

Passkey writes are single guarded statements, never a read-modify-write of the
whole `webauthn_credentials` JSONB column: `add_webauthn_credential`,
`remove_webauthn_credential` and `update_credential_sign_count` each touch one
key under a `jsonb_exists` precondition and report zero rows as `False`, so a
concurrent registration, removal or verification cannot be silently lost and a
credential removed mid-flight cannot be resurrected as a phantom entry.
"""

import logging
from typing import Optional
from datetime import datetime
from utils.timezone_utils import utc_now
from utils.database_session_manager import get_shared_session_manager
from .types import MagicLinkRecord, SubjectKind, UserRecord

logger = logging.getLogger(__name__)


class AuthDatabase:
    """Minimal database operations for auth."""

    def __init__(self):
        self.session_manager = get_shared_session_manager()

    def create_user(
        self,
        email: str,
        first_name: str,
        last_name: Optional[str],
        timezone: str,
        current_focus: str,
        subject_kind: SubjectKind = "member",
        demo_start_at: Optional[datetime] = None,
        demo_expires_at: Optional[datetime] = None,
    ) -> str:
        """
        Create a new user.

        Caller-owned contracts: the public signup seam validates email format
        and profile names; this repository method performs no input-policy
        checks beyond existence — the single-mode local bootstrap depends on
        being able to provision `user@localhost`, which is not routable.

        Args:
            email: User's email address
            first_name: User's first name
            last_name: User's last name (nullable)
            timezone: User's timezone (e.g., America/New_York)
            current_focus: User's current focus or goal

        Returns:
            User ID (UUID as string)

        Raises:
            AuthError: If user already exists
        """
        existing = self.get_user_by_email(email)
        if existing:
            from .exceptions import AuthError
            raise AuthError("user_already_exists", "User with this email already exists")

        # One transaction: atomic rollback if memory creation fails.
        with self.session_manager.get_admin_session() as session:
            import psycopg
            from .exceptions import AuthError
            try:
                result = session.execute_single("""
                    INSERT INTO users (
                        email, first_name, last_name, timezone, is_active, created_at,
                        subject_kind, demo_start_at, demo_expires_at
                    )
                    VALUES (
                        %(email)s, %(first_name)s, %(last_name)s, %(timezone)s, TRUE,
                        %(created_at)s, %(subject_kind)s, %(demo_start_at)s,
                        %(demo_expires_at)s
                    )
                    RETURNING id
                """, {
                    'email': email,
                    'first_name': first_name,
                    'last_name': last_name,
                    'timezone': timezone,
                    'created_at': utc_now(),
                    'subject_kind': subject_kind,
                    'demo_start_at': demo_start_at,
                    'demo_expires_at': demo_expires_at,
                })
            except psycopg.errors.UniqueViolation:
                raise AuthError("user_already_exists", "User with this email already exists")
            user_id = str(result['id'])

            memories = [
                {'text': f"The user's name is {first_name}.", 'importance': 0.9},
                {'text': f"The user is in {timezone} timezone.", 'importance': 0.8},
                {'text': f"The user's current focus is: {current_focus}", 'importance': 0.8},
                {'text': f"The user's email address is {email}.", 'importance': 0.7}
            ]
            for memory in memories:
                session.execute_update("""
                    INSERT INTO memories (user_id, text, importance_score)
                    VALUES (%(user_id)s, %(text)s, %(importance)s)
                """, {
                    'user_id': user_id,
                    'text': memory['text'],
                    'importance': memory['importance']
                })
            logger.info(f"Created user with {len(memories)} initial memories")

        return user_id

    def initialize_mira_account(
        self,
        user_id: str,
        first_name: str,
        current_focus: str,
    ) -> None:
        """Create the required Continuum and orientation content for a user."""
        from cns.infrastructure.continuum_repository import get_continuum_repository
        continuum_repo = get_continuum_repository()
        continuum = continuum_repo.get_continuum(user_id)
        if not continuum:
            continuum = continuum_repo.create_continuum(user_id)
            logger.debug(f"Continuum {continuum.id} created")

        self._prepopulate_welcome_content(user_id, first_name, current_focus)

    # Columns matching UserRecord fields (id cast to text for Pydantic str type)
    _USER_RECORD_COLUMNS = """
        id::text, email, first_name, last_name, is_active, created_at, last_login_at,
        webauthn_credentials, memory_manipulation_enabled,
        daily_manipulation_last_run, timezone, subject_kind, demo_expires_at
    """

    def get_user_by_id(self, user_id: str) -> Optional[UserRecord]:
        """Get user by ID."""
        with self.session_manager.get_admin_session() as session:
            row = session.execute_single(
                f"SELECT {self._USER_RECORD_COLUMNS} FROM users WHERE id = %(user_id)s",
                {'user_id': user_id}
            )
            if row is None:
                return None
            return UserRecord(**row)

    def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        """Get user by email."""
        with self.session_manager.get_admin_session() as session:
            row = session.execute_single(
                f"SELECT {self._USER_RECORD_COLUMNS} FROM users WHERE email = %(email)s",
                {'email': email}
            )
            if row is None:
                return None
            return UserRecord(**row)

    def get_original_member_account(self) -> Optional[UserRecord]:
        """The install's oldest member account — the operator's original identity — or None.

        `subject_kind='member'` excludes demo accounts; `created_at` order makes the
        ORIGINAL account win (the installer-created operator on current installs, the
        seeded `user@localhost` on upgraded pre-multi-user ones), never a younger
        fixture row provisioned beside it.
        """
        with self.session_manager.get_admin_session() as session:
            row = session.execute_single(
                f"SELECT {self._USER_RECORD_COLUMNS} FROM users "
                "WHERE subject_kind = 'member' ORDER BY created_at LIMIT 1",
                {}
            )
            if row is None:
                return None
            return UserRecord(**row)

    def update_user_login(self, user_id: str) -> bool:
        """Update user's last login timestamp."""
        with self.session_manager.get_admin_session() as session:
            rows_updated = session.execute_update("""
                UPDATE users
                SET last_login_at = %(login_time)s
                WHERE id = %(user_id)s
            """, {
                'user_id': user_id,
                'login_time': utc_now()
            })
            return rows_updated > 0

    def create_magic_link(
        self,
        user_id: str,
        email: str,
        token_hash: str,
        expires_at: datetime
    ) -> str:
        """Create a magic link."""
        with self.session_manager.get_admin_session() as session:
            result = session.execute_single("""
                INSERT INTO magic_links (user_id, email, token_hash, expires_at, created_at)
                VALUES (%(user_id)s, %(email)s, %(token_hash)s, %(expires_at)s, %(created_at)s)
                RETURNING id
            """, {
                'user_id': user_id,
                'email': email,
                'token_hash': token_hash,
                'expires_at': expires_at,
                'created_at': utc_now()
            })
            return str(result['id'])

    def get_magic_link_by_token(self, token_hash: str) -> Optional[MagicLinkRecord]:
        """Get magic link by token hash."""
        with self.session_manager.get_admin_session() as session:
            row = session.execute_single(
                """SELECT id::text, user_id::text, email, token_hash,
                          expires_at, used_at, created_at
                   FROM magic_links WHERE token_hash = %(token_hash)s""",
                {'token_hash': token_hash}
            )
            if row is None:
                return None
            return MagicLinkRecord(**row)

    def consume_magic_link(self, token_hash: str) -> Optional[MagicLinkRecord]:
        """Atomically consume a valid, unused magic link."""
        now = utc_now()
        with self.session_manager.get_admin_session() as session:
            row = session.execute_single("""
                UPDATE magic_links
                SET used_at = %(used_at)s
                WHERE token_hash = %(token_hash)s
                  AND used_at IS NULL
                  AND expires_at > %(used_at)s
                RETURNING id::text, user_id::text, email, token_hash,
                          expires_at, used_at, created_at
            """, {
                'token_hash': token_hash,
                'used_at': now
            })
            if row is None:
                return None
            return MagicLinkRecord(**row)

    def cleanup_expired_magic_links(self) -> int:
        """Delete expired magic links."""
        with self.session_manager.get_admin_session() as session:
            rows_deleted = session.execute_update("""
                DELETE FROM magic_links
                WHERE expires_at < %(now)s
            """, {
                'now': utc_now()
            })
            logger.info(f"Cleanup: Removed {rows_deleted} expired magic links")
            return rows_deleted

    def _prepopulate_welcome_content(
        self,
        user_id: str,
        first_name: str,
        current_focus: str
    ) -> None:
        """
        Prepopulate welcome messages and domaindoc for new user.

        Called after user + memories are created atomically in create_user().
        Raises on failure: an exception propagates unswallowed through
        initialize_mira_account/_initialize_account into AuthService.create_user,
        whose cleanup tears the just-created account back down.

        Args:
            user_id: UUID of the user
            first_name: User's first name
            current_focus: User's current focus
        """
        from cns.infrastructure.continuum_repository import get_continuum_repository
        from cns.infrastructure.continuum_pool import get_continuum_pool

        continuum_repo = get_continuum_repository()
        continuum = continuum_repo.get_continuum(user_id)

        if not continuum:
            raise RuntimeError(f"Continuum not found for user {user_id}. Must create continuum before prepopulation.")

        pool = get_continuum_pool()

        from utils.user_context import set_current_user_id, clear_user_context

        # User context is required: save_messages_batch increments the activity day.
        set_current_user_id(user_id)
        try:
            self._prepopulate_welcome_messages(continuum, pool, first_name, current_focus)
        finally:
            clear_user_context()

    def _prepopulate_welcome_messages(self, continuum, pool, first_name: str, current_focus: str) -> None:
        from cns.core.message import Message
        from uuid import uuid4
        import time

        msg1 = Message(
            content=".. this is the beginning of the conversation. there are no messages older than this one ..",
            role="user",
            metadata={'system_generated': True, 'system_notification': True}
        )
        continuum._message_cache.append(msg1)
        # New UnitOfWork per message, deliberate: a single batch hits duplicate key errors.
        uow = pool.begin_work(continuum)
        uow.add_messages(msg1)
        uow.commit()
        time.sleep(0.1)  # sequential timestamps

        segment_metadata = {
            'is_segment_boundary': True,
            'status': 'active',
            'segment_id': str(uuid4()),
            'segment_start_time': utc_now().isoformat(),
            'segment_end_time': utc_now().isoformat(),
            'segment_turn_count': 1,
            'tools_used': [],
            'memories_extracted': False,
            'domain_blocks_updated': False
        }
        msg2 = Message(
            content="[Segment in progress]",
            role="assistant",
            metadata=segment_metadata
        )
        continuum._message_cache.append(msg2)
        uow = pool.begin_work(continuum)
        uow.add_messages(msg2)
        uow.commit()
        time.sleep(0.1)  # sequential timestamps

        # Message 3: System context message
        system_context = (
            f"MIRA THIS IS A SYSTEM MESSAGE TO HELP YOU ORIENT YOURSELF AND LEARN MORE ABOUT THE USER: "
            f"The user is named {first_name} and they said during the initial intake form that their current focus is: {current_focus}. "
            f"During this initial period, focus on being helpful and naturally learning about the user through "
            f"conversation. Ask clarifying questions only when necessary to provide good assistance, "
            f"not to gather information proactively."
        )
        msg3 = Message(
            content=system_context,
            role="user",
            metadata={'system_generated': True, 'system_notification': True}
        )
        continuum._message_cache.append(msg3)
        uow = pool.begin_work(continuum)
        uow.add_messages(msg3)
        uow.commit()
        time.sleep(0.1)  # sequential timestamps

        msg4 = Message(
            content=f"Hi, my name is {first_name}.",
            role="user",
            metadata={'system_generated': True}
        )
        continuum._message_cache.append(msg4)
        uow = pool.begin_work(continuum)
        uow.add_messages(msg4)
        uow.commit()
        time.sleep(0.1)  # sequential timestamps

        mira_intro = f"""Hi {first_name}, nice to meet you. My name is MIRA and I'm a stateful AI assistant. That means that unlike AIs like ChatGPT or Claude, you and I will have one continuous conversation thread for as long as you have an account. Just log back into your MIRA instance and I'll be here ready to help. I extract and save facts & context automatically just like a person would. If you need to reference information from past sessions you can simply ask me about it and I'll be able to search our conversation history to bring myself up to speed. I look forward to working with you and I hope that you find value in our chats.

So, now that that's out of the way: What do you want to chat about first? I can help you with a work project, we can brainstorm an idea, or just chitchat for a bit."""

        msg5 = Message(
            content=mira_intro,
            role="assistant",
            metadata={'system_generated': True}
        )
        continuum._message_cache.append(msg5)
        uow = pool.begin_work(continuum)
        uow.add_messages(msg5)
        uow.commit()

        logger.debug("Prepopulated welcome content: 5 messages")

    def add_webauthn_credential(
        self,
        user_id: str,
        credential_id: str,
        credential_data: dict
    ) -> bool:
        """Atomically add one WebAuthn credential to the user's JSONB map.

        Single-statement UPDATE guarded on the expected current state (the
        credential ID is not yet present), so concurrent registrations or a
        registration racing a removal cannot be silently lost via a
        read-modify-write of the whole column. A duplicate credential ID
        yields zero rows and returns False.

        Args:
            user_id: User ID to update
            credential_id: Base64url credential ID (the JSONB object key)
            credential_data: Credential record to store under that key

        Returns:
            True if the credential was added, False if the user was not
            found or the credential ID already exists
        """
        import json
        with self.session_manager.get_admin_session() as session:
            rows_updated = session.execute_update("""
                UPDATE users
                SET webauthn_credentials = jsonb_set(
                        COALESCE(webauthn_credentials, '{}'::jsonb),
                        %(credential_path)s,
                        %(credential_data)s::jsonb
                    )
                WHERE id = %(user_id)s
                  AND NOT jsonb_exists(
                        COALESCE(webauthn_credentials, '{}'::jsonb),
                        %(credential_id)s
                    )
            """, {
                'user_id': user_id,
                'credential_path': [credential_id],
                'credential_id': credential_id,
                'credential_data': json.dumps(credential_data)
            })
            return rows_updated > 0

    def remove_webauthn_credential(self, user_id: str, credential_id: str) -> bool:
        """Atomically remove one WebAuthn credential from the user's JSONB map.

        Single-statement UPDATE guarded on the expected current state (the
        credential ID is present), so a removal racing a registration cannot
        be silently lost via a read-modify-write of the whole column.

        Args:
            user_id: User ID to update
            credential_id: Base64url credential ID (the JSONB object key)

        Returns:
            True if the credential was removed, False if the user was not
            found or the credential ID is not registered
        """
        with self.session_manager.get_admin_session() as session:
            rows_updated = session.execute_update("""
                UPDATE users
                SET webauthn_credentials = webauthn_credentials - %(credential_id)s::text
                WHERE id = %(user_id)s
                  AND jsonb_exists(webauthn_credentials, %(credential_id)s)
            """, {
                'user_id': user_id,
                'credential_id': credential_id
            })
            return rows_updated > 0

    def update_credential_sign_count(
        self,
        user_id: str,
        credential_id: str,
        new_sign_count: int,
        last_used_at: str
    ) -> bool:
        """Atomically update one credential's sign_count and last_used_at.

        Single-statement UPDATE so concurrent verifications cannot lose an
        increment via read-modify-write on the whole JSONB column. Guarded on
        the credential ID being present, so a credential removed mid-flight
        cannot be resurrected as a public_key-less phantom entry.
        """
        with self.session_manager.get_admin_session() as session:
            rows_updated = session.execute_update("""
                UPDATE users
                SET webauthn_credentials = jsonb_set(
                        jsonb_set(
                            webauthn_credentials,
                            %(sign_count_path)s,
                            to_jsonb(%(sign_count)s::bigint)
                        ),
                        %(last_used_at_path)s,
                        to_jsonb(%(last_used_at)s::text)
                    )
                WHERE id = %(user_id)s
                  AND jsonb_exists(webauthn_credentials, %(credential_id)s)
            """, {
                'user_id': user_id,
                'credential_id': credential_id,
                'sign_count_path': [credential_id, 'sign_count'],
                'sign_count': new_sign_count,
                'last_used_at_path': [credential_id, 'last_used_at'],
                'last_used_at': last_used_at
            })
            return rows_updated > 0

    def create_api_token(
        self,
        user_id: str,
        token_hash: str,
        name: str,
        expires_at: Optional[datetime] = None
    ) -> str:
        """
        Create a new API token record.

        Args:
            user_id: User who owns the token
            token_hash: SHA256 hash of the raw token (raw token never stored)
            name: Friendly name for the token
            expires_at: Optional expiration datetime (None = never expires)

        Returns:
            Token ID (UUID as string)

        Raises:
            AuthError: If token name already exists for this user
        """
        import psycopg
        from .exceptions import AuthError

        with self.session_manager.get_session(user_id) as session:
            try:
                result = session.execute_single("""
                    INSERT INTO api_tokens (user_id, token_hash, name, expires_at, created_at)
                    VALUES (%(user_id)s, %(token_hash)s, %(name)s, %(expires_at)s, %(created_at)s)
                    RETURNING id
                """, {
                    'user_id': user_id,
                    'token_hash': token_hash,
                    'name': name[:100] if name else 'API Token',
                    'expires_at': expires_at,
                    'created_at': utc_now()
                })
                return str(result['id'])
            except psycopg.errors.UniqueViolation:
                raise AuthError("duplicate_token_name", f"A token named '{name}' already exists")

    def get_api_token_by_hash(self, token_hash: str) -> Optional[dict]:
        """
        Get API token by its hash (for validation during API requests).

        Returns None if token not found, expired, or revoked.
        Uses admin session since this is called before user context is established.
        """
        with self.session_manager.get_admin_session() as session:
            return session.execute_single("""
                SELECT
                    api_tokens.id::text,
                    api_tokens.user_id::text,
                    api_tokens.name,
                    api_tokens.created_at,
                    api_tokens.expires_at,
                    users.subject_kind,
                    users.demo_expires_at
                FROM api_tokens
                JOIN users ON users.id = api_tokens.user_id
                WHERE api_tokens.token_hash = %(token_hash)s
                  AND api_tokens.revoked_at IS NULL
                  AND (api_tokens.expires_at IS NULL OR api_tokens.expires_at > %(now)s)
                  AND users.is_active = TRUE
                  AND (
                      users.subject_kind = 'member'
                      OR users.demo_expires_at > %(now)s
                  )
            """, {
                'token_hash': token_hash,
                'now': utc_now()
            })

    def list_api_tokens(self, user_id: str) -> list[dict]:
        """
        List all active API tokens for a user (metadata only, no hashes).

        Returns list of token records with id, name, created_at, expires_at.
        """
        with self.session_manager.get_session(user_id) as session:
            return session.execute_query("""
                SELECT id::text, name, created_at, expires_at
                FROM api_tokens
                WHERE revoked_at IS NULL
                  AND (expires_at IS NULL OR expires_at > %(now)s)
                ORDER BY created_at DESC
            """, {'now': utc_now()})

    def revoke_api_token(self, user_id: str, token_id: str) -> bool:
        """
        Revoke an API token (soft delete for audit trail).

        Returns True if token was revoked, False if not found.
        """
        with self.session_manager.get_session(user_id) as session:
            rows_updated = session.execute_update("""
                UPDATE api_tokens
                SET revoked_at = %(revoked_at)s
                WHERE id = %(token_id)s
                  AND revoked_at IS NULL
            """, {
                'token_id': token_id,
                'revoked_at': utc_now()
            })
            return rows_updated > 0

    def count_user_api_tokens(self, user_id: str) -> int:
        """Count active API tokens for a user (for rate limiting token creation)."""
        with self.session_manager.get_session(user_id) as session:
            result = session.execute_single("""
                SELECT COUNT(*) as count
                FROM api_tokens
                WHERE revoked_at IS NULL
                  AND (expires_at IS NULL OR expires_at > %(now)s)
            """, {'now': utc_now()})
            return result['count'] if result else 0
