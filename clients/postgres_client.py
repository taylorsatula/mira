"""
PostgreSQL client with explicit connection management and dict-style results.

Raw SQL over a per-database psycopg connection pool, with user isolation
enforced by row-level security rather than by query filters. Every checkout of
a non-admin connection sets `app.current_user_id` from the constructor's
`user_id` and clears it when none was given, so a pooled connection never hands
the previous borrower's scope to the next one. An admin client (`admin=True`)
draws from its own pool under the BYPASSRLS role and never sets user context.

RLS fails closed: a query without user context returns zero rows instead of
raising, which is indistinguishable from empty data. `_rls_canary` logs the
first such query per (pool, table) to make the omission visible, and
`_RLS_COVERED_TABLES` is the table list it recognizes — it must match the
schema's `ENABLE ROW LEVEL SECURITY` statements, or a table goes unwatched.

These connections carry no `statement_timeout`; a wedged statement holds its
pooled connection until the server times it out or the caller gives up.
"""

from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout
from pgvector.psycopg import register_vector
import logging
import re
import threading
from contextlib import contextmanager
from typing import Dict, List, Any, Optional, Set, Tuple, TypedDict, Union
from urllib.parse import parse_qsl, urlparse

from config import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Row-level-security canary
# ---------------------------------------------------------------------------
# RLS policies resolve a missing user context through
# NULLIF(current_setting('app.current_user_id', true), '')::uuid, which yields
# NULL. The query then succeeds and returns zero rows instead of raising
# `invalid input syntax for type uuid: ""`. That is the correct fail-closed
# security posture and a poor debugging posture: a forgotten user_id is
# indistinguishable from genuinely empty data, which would mask regressions in
# the user-context plumbing.
#
# The canary logs the first omission per (pool, table) so it is visible without
# costing anything on the healthy path: an admin or user-scoped client returns
# after a single boolean test, before any string work. There is no extra
# round-trip; the GUC is already being set or cleared on this connection.
#
# Keep in sync with the ALTER TABLE ... ENABLE ROW LEVEL SECURITY statements in
# deploy/mira_service_schema.sql.
_RLS_COVERED_TABLES = (
    "api_tokens",
    "continuums",
    "domain_knowledge_block_content",
    "domain_knowledge_blocks",
    "domaindoc_shares",
    "entities",
    "feedback_signals",
    "feedback_synthesis_tracking",
    "magic_links",
    "memories",
    "messages",
    "persona_revisions",
    "persona_signals",
    "persona_state",
    "user_activity_days",
    "user_feedback",
    "users",
)

_RLS_TABLE_RE = re.compile(
    r"\b(" + "|".join(sorted(_RLS_COVERED_TABLES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

_rls_canary_lock = threading.Lock()
_rls_canary_warned: Set[Tuple[str, str]] = set()


class PoolStats(TypedDict):
    """Stats for a single connection pool."""
    min_size: int
    max_size: int
    closed: bool


class PostgresPoolError(RuntimeError):
    """Raised when a pool hands back no connection (distinct from PoolTimeout exhaustion)."""


class PostgresClient:
    """Raw SQL client with connection pooling, user isolation via RLS, and automatic JSON serialization."""

    _connection_pools: Dict[str, ConnectionPool] = {}
    _pools_lock = threading.RLock()

    @classmethod
    def reset_all_pools(cls):
        """
        Reset all connection pools. Used primarily for testing.

        Properly closes all connections before clearing pools to avoid
        leaving dangling database connections.
        """
        with cls._pools_lock:
            for pool in cls._connection_pools.values():
                try:
                    pool.close(timeout=0)  # Workers are daemon threads — no need to wait
                except Exception as e:
                    logger.warning(f"Error closing sync pool: {e}", exc_info=True)
            cls._connection_pools.clear()

            with _rls_canary_lock:
                _rls_canary_warned.clear()

            logger.debug("All PostgresClient connection pools reset")

    def __init__(self, database_name: str, user_id: Optional[str] = None, admin: bool = False):
        self.database_name = database_name
        self.user_id = user_id
        self._admin = admin
        # Admin connections use a separate pool with BYPASSRLS role
        self._pool_key = f"{database_name}_admin" if admin else database_name
        from clients.vault_client import get_database_url
        self._conninfo = self._parse_database_url(get_database_url(database_name, admin=admin))
        self._ensure_connection_pool()

    @staticmethod
    def _parse_database_url(url: str) -> str:
        """Parse a database URL into a psycopg3 conninfo string.

        The URL is handed to psycopg verbatim: libpq's own URI parser is the
        single decoder of percent-encoded userinfo (urlparse does NOT
        percent-decode, so decomposing here and re-escaping via
        make_conninfo() would send the literal %XX sequence as the password).
        Writers (deploy/postgresql.sh, deploy/docker/scripts/init-mira.sh)
        percent-encode reserved characters when embedding the password in the
        URL; this reader must decode through the same rule, which libpq does.

        Query parameters in the URL are NOT forwarded — libpq would apply
        them where this client's pool configuration does not expect them.
        Rather than silently dropping them, reject: if a deployment ever
        needs Postgres across the internet, that is where TLS (sslmode)
        should be implemented — this rejection is the flag that surfaces
        that need.
        """
        parsed = urlparse(url)
        if parsed.query:
            dropped = ", ".join(f"{key}={value}" for key, value in parse_qsl(parsed.query, keep_blank_values=True))
            raise ValueError(
                f"Database URL has query parameters that this parser discards (they are not "
                f"forwarded to Postgres): {dropped}. Remove them from the URL, or extend "
                f"_parse_database_url to forward them explicitly."
            )
        # Hostless URLs keep the previous TCP-localhost default instead of
        # libpq's unix-socket fallback; everything else (credentials above
        # all) stays encoded exactly as written and is decoded by libpq.
        if not parsed.hostname:
            return make_conninfo(url, host='localhost')
        return make_conninfo(url)

    def _needs_vector(self) -> bool:
        """mira_service stores embeddings/vectors (memories, entities, messages)."""
        return self.database_name == 'mira_service'

    def _ensure_connection_pool(self):
        """Ensure connection pool exists for this database."""
        with self._pools_lock:
            if self._pool_key not in self._connection_pools:
                try:
                    pool = ConnectionPool(
                        conninfo=self._conninfo,
                        min_size=config.database.pool_min,
                        max_size=config.database.pool_max,
                        timeout=30,
                        max_lifetime=3600,
                        max_idle=300,
                        # A connection a Postgres restart or network reset killed
                        # is replaced at checkout instead of failing the caller's query.
                        check=ConnectionPool.check_connection,
                        # Register pgvector types once per physical connection
                        # (pool calls this at connection creation, not per checkout)
                        configure=register_vector if self._needs_vector() else None,
                    )

                    self._connection_pools[self._pool_key] = pool
                    logger.toast(f"Connection pool created: {self._pool_key} (min={pool.min_size}, max={pool.max_size})")

                    if self._needs_vector():
                        logger.toast(f"pgvector registered for {self._pool_key}")

                except Exception as e:
                    logger.error(f"Connection pool creation failed for {self._pool_key}: {e}", exc_info=True)
                    raise

    @contextmanager
    def get_connection(self, query: Optional[str] = None):
        """Gets pooled connection and sets app.current_user_id for Row Level Security.

        Admin connections (admin=True) bypass RLS entirely via the mira_admin role
        and never set user context. Used for cross-user billing/admin operations.

        `query` is optional and only feeds the RLS canary: pass the statement the
        caller is about to run to get a table-specific warning, omit it to get the
        generic one. Callers that take the contextless path are the ones being
        diagnosed, so the extra scan costs nothing on healthy connections.
        """
        # Resolve under _pools_lock: a concurrent close_all_pools/reset_all_pools
        # clear must not land between the membership check and the lookup
        # (KeyError). RLock, so _ensure_connection_pool may re-enter. Release
        # before pool.getconn() — it can block the pool's 30s timeout.
        with self._pools_lock:
            if self._pool_key not in self._connection_pools:
                self._ensure_connection_pool()
            pool = self._connection_pools[self._pool_key]
        conn = None
        try:
            conn = pool.getconn()
            if conn is None:
                raise PostgresPoolError(f"Could not get connection from pool for {self._pool_key}")

            conn.autocommit = True

            if not self._admin:
                # ALWAYS set or clear the user context to prevent inheriting from pooled connections
                with conn.cursor() as cur:
                    if self.user_id:
                        cur.execute("SELECT set_config('app.current_user_id', %s, false)", (str(self.user_id),))
                    else:
                        # Clear any previous user context to prevent data leaks
                        cur.execute("SELECT set_config('app.current_user_id', '', false)")
                        self._rls_canary(query)
            yield conn
        except PoolTimeout as e:
            logger.error(f"Connection pool exhausted for {self._pool_key}: {e}", exc_info=True)
            raise PoolTimeout(f"Database connection pool exhausted for {self._pool_key}") from e
        finally:
            if conn:
                pool.putconn(conn)




    def _rls_canary(self, query: Optional[str]) -> None:
        """Log the first RLS-covered query this client runs without user context.

        Called only from the branch that clears app.current_user_id, so by
        construction there is no context. Never raises: a diagnostic must not
        break a query.
        """
        try:
            if self._admin or self.user_id:
                return
            if query:
                tables = {m.group(1).lower() for m in _RLS_TABLE_RE.finditer(query)}
            else:
                tables = {"<unknown>"}
            for table in sorted(tables):
                key = (self._pool_key, table)
                with _rls_canary_lock:
                    if key in _rls_canary_warned:
                        continue
                    _rls_canary_warned.add(key)
                logger.warning(
                    "RLS canary: %s is querying %s with app.current_user_id "
                    "unset. Row-level security fails closed, so this returns zero "
                    "rows rather than raising. Pass user_id=... for user-scoped "
                    "access or admin=True for privileged access.",
                    self._pool_key,
                    table,
                )
                logger.debug(
                    "RLS canary query text: %s", query[:500] if query else None
                )
        except Exception:  # pragma: no cover - diagnostics must never break queries
            logger.debug("RLS canary failed", exc_info=True)

    def execute_query(self, query: str, params: Optional[Union[Dict, Tuple]] = None) -> List[Dict]:
        """Execute a SELECT query and return rows as list of dictionaries."""
        with self.get_connection(query) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(query, params)
                if cur.description:
                    return cur.fetchall()
                return []

    def execute_returning(self, query: str, params: Optional[Union[Dict, Tuple]] = None) -> List[Dict]:
        with self.get_connection(query) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(query, params)
                return cur.fetchall()

    def execute_single(self, query: str, params: Optional[Union[Dict, Tuple]] = None) -> Optional[Dict]:
        """Execute a query and return the first row as a dictionary or None."""
        results = self.execute_query(query, params)
        return results[0] if results else None

    def execute_scalar(self, query: str, params: Optional[Union[Dict, Tuple]] = None) -> Any:
        """Execute a query and return the first value of the first row."""
        with self.get_connection(query) as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                result = cur.fetchone()
                return result[0] if result else None

    def execute_insert(self, query: str, params: Optional[Union[Dict, Tuple]] = None) -> None:
        """Execute a single INSERT query."""
        with self.get_connection(query) as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)

    def execute_update(self, query: str, params: Optional[Union[Dict, Tuple]] = None) -> int:
        """Execute an UPDATE query and return the number of affected rows."""
        with self.get_connection(query) as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                return cur.rowcount

    def execute_transaction(self, operations: List[Tuple[str, Optional[Union[Dict, Tuple]]]]) -> List[Any]:
        """Executes multiple operations atomically - all succeed or all rollback."""
        with self.get_connection(" ".join(op[0] for op in operations)) as conn:
            with conn.transaction():
                with conn.cursor(row_factory=dict_row) as cur:
                    results = []
                    for query, params in operations:
                        cur.execute(query, params)
                        if cur.description:
                            results.append(cur.fetchall())
                        else:
                            results.append(cur.rowcount)
                    return results

    @classmethod
    def get_pool_stats(cls) -> Dict[str, PoolStats]:
        """Get connection pool configuration stats for diagnostics."""
        stats: Dict[str, PoolStats] = {}
        with cls._pools_lock:
            for pool_key, pool in cls._connection_pools.items():
                stats[pool_key] = PoolStats(
                    min_size=pool.min_size,
                    max_size=pool.max_size,
                    closed=pool.closed,
                )
        return stats

    @classmethod
    def close_all_pools(cls):
        with cls._pools_lock:
            pools = list(cls._connection_pools.items())
            cls._connection_pools.clear()
        for db_name, pool in pools:
            pool.close(timeout=0)  # Workers are daemon threads — no need to wait
            logger.toast(f"Connection pool closed: {db_name}")
