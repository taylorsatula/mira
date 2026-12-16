"""Protected battery: every write of a memory merge shares one transaction.

The question: when a write inside a consolidation fails, do that merge's earlier
writes disappear, or does the rollup survive beside unarchived sources — a state
the next pass cannot recognise as one?

Subject: `lt_memory/db_access.py`'s `_session_scope` and the `session` parameter
the consolidation handler threads through `store_memories`, `copy_entity_links`,
`update_memory` and `archive_memory` (`lt_memory/processing/consolidation_handler.py`).
The battery drives that exact call sequence — insert, update, archive — inside
`db.transaction(user_id)`, and fails the arm by raising before the commit, which
is what a mid-loop exception does.

RECORDED EXCEPTION (tests/protected/AGENTS.md requires it stated here): this
battery reaches real infrastructure — Postgres on 127.0.0.1:5432, plus Valkey on
6379 and Vault on 8200 for the credential path its client construction needs.
The barrier permits exactly those three loopback ports and refuses process
spawn, every filesystem mutation, and any socket to anything else.

Fixture: the configured `mira_service` database and the first user row, because
`memories.user_id` is a foreign key and a scratch database would have to
re-provision the whole ownership bootstrap to hold one. Every row this battery
writes is deleted before it exits, and the cleanup is asserted.

Admission to tests/protected/ requires the user to say the exact phrase
'AUTHORIZE PROTECTED TEST SAVE'; see tests/protected/AGENTS.md.

Run on a host with the service's own environment, from the repo root:

    VAULT_ADDR=http://127.0.0.1:8200 VAULT_ROLE_ID=... VAULT_SECRET_ID=... \
      /opt/mira/app/venv/bin/python tests/protected/consolidation_transaction_probe.py

Exit status is 0 only when the control arm commits every write, the failure arm
rolls every write back, and the battery leaves no row behind.
"""
import os
import sys
import uuid

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "tests", "fixtures"))

sys.dont_write_bytecode = True

from audit_barrier import install  # noqa: E402

install(loopback_ports=(5432, 6379, 8200))

from harness import check, finish  # noqa: E402
from live_infra import require  # noqa: E402

for _service in ("vault", "postgres"):
    require(_service)

import psycopg  # noqa: E402

try:
    from lt_memory.db_access import LTMemoryDB
    from lt_memory.models import ExtractedMemory
    from utils.database_session_manager import LTMemorySessionManager
    from utils.user_context import set_current_user_id
except ValueError as error:  # the client chain builds its pool from Vault env
    print(f"PROJECT-IMPORT-BLOCKED: {error}")
    sys.exit(3)

TAG = uuid.uuid4().hex[:10]
_IDS: list[str] = []


def _user_id() -> str:
    manager = LTMemorySessionManager()
    with manager.get_admin_session() as admin:
        row = admin.execute_single("SELECT id::text AS user_id FROM users LIMIT 1")
    if not row:
        print("FIXTURE-BLOCKED: no user row in this database")
        sys.exit(3)
    return row["user_id"]


def _count(db, user_id) -> int:
    with db.session_manager.get_session(user_id) as session:
        row = session.execute_single("SELECT COUNT(*) AS n FROM memories", {})
    return int(row["n"])


def _write_merge(db, user_id, text):
    """The handler's write sequence: rollup, counters, archive — one transaction."""
    with db.transaction(user_id) as session:
        ids = db.store_memories(
            [ExtractedMemory(text=text, importance_score=0.5)],
            None,
            user_id=user_id,
            session=session,
        )
        _IDS.append(str(ids[0]))
        db.update_memory(ids[0], {"importance_score": 0.9}, user_id=user_id, session=session)
        db.archive_memory(ids[0], user_id=user_id, session=session)
    return ids[0]


def main() -> int:
    user_id = _user_id()
    set_current_user_id(user_id)
    db = LTMemoryDB(LTMemorySessionManager())
    before = _count(db, user_id)
    state = {}

    def control_arm_commits_every_write():
        rollup = _write_merge(db, user_id, f"probe control {TAG}")
        state["after_control"] = _count(db, user_id)
        if state["after_control"] != before + 1:
            raise AssertionError(f"control inserted {state['after_control'] - before} rows, expected 1")
        row = db.get_memory(rollup, user_id=user_id)
        if row is None or not row.is_archived:
            raise AssertionError("the control arm's update/archive did not commit")
        return {"rows_before": before, "rows_after": state["after_control"]}

    check("the control arm commits insert, update and archive", control_arm_commits_every_write)

    def failure_arm_rolls_every_write_back():
        failed = {}

        def forced_failure():
            with db.transaction(user_id) as session:
                ids = db.store_memories(
                    [ExtractedMemory(text=f"probe failure {TAG}", importance_score=0.5)],
                    None,
                    user_id=user_id,
                    session=session,
                )
                failed["id"] = ids[0]
                _IDS.append(str(ids[0]))
                db.update_memory(ids[0], {"importance_score": 0.9}, user_id=user_id, session=session)
                db.archive_memory(ids[0], user_id=user_id, session=session)
                raise RuntimeError("forced mid-merge failure")

        try:
            forced_failure()
        except RuntimeError:
            pass
        else:
            raise AssertionError("the failure arm did not fail")
        row = db.get_memory(failed["id"], user_id=user_id)
        after = _count(db, user_id)
        if after != state["after_control"]:
            raise AssertionError(f"the failed merge left {after - state['after_control']} rows behind")
        if row is not None:
            raise AssertionError("the failed merge's rollup survived the rollback")
        return {"rows_after_failure": after}

    check("a failed merge leaves nothing behind", failure_arm_rolls_every_write_back)

    def cleanup_leaves_no_residue():
        # Done before finish() so the residue check is a check like any other.
        with db.session_manager.get_session(user_id) as session:
            session.execute_update(
                "DELETE FROM memories WHERE id = ANY(%(ids)s::uuid[])", {"ids": _IDS}
            )
        remaining = _count(db, user_id)
        if remaining != before:
            raise AssertionError(f"battery left {remaining - before} rows behind: {_IDS}")
        return {"rows": remaining, "deleted": len(_IDS)}

    check("the battery removes every row it wrote", cleanup_leaves_no_residue)

    return finish()


if __name__ == "__main__":
    sys.exit(main())
