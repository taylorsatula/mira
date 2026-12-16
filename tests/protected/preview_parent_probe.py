"""Protected battery: accepting a stale portrait or user-model preview is refused.

The question: if the stored portrait or user model changes after a preview is
created — an automatic synthesis landing while the user reads it — does accept
raise, or does it silently overwrite the newer text?

Subject: `cns/services/portrait_service.py:accept_portrait` and
`cns/services/lora_service.py:accept_lora`, including the `_parent_marker` /
`_pop_preview` contract `refine_portrait` and `refine_lora` write. No model call
is made: the preview payload is written in the shipped shape, which is what the
refine functions produce.

RECORDED EXCEPTION (tests/protected/AGENTS.md requires it stated here): this
battery reaches real infrastructure — Postgres on 127.0.0.1:5432 (the `users`
row and `feedback_tracker`), Valkey on 6379 (the preview key), and Vault on 8200
for the credential path client construction needs. The barrier permits exactly
those three loopback ports and refuses process spawn, every filesystem mutation,
and any socket to anything else.

Two collaborators are replaced, and the bound is stated rather than hidden: the
orchestrator's cache invalidators need a running application, so they are stubbed
to no-ops (the save path is the subject, not the cache). The battery snapshots
both stored values first and restores them before it exits, and the restoration
is asserted.

Admission to tests/protected/ requires the user to say the exact phrase
'AUTHORIZE PROTECTED TEST SAVE'; see tests/protected/AGENTS.md.

Run on a host with the service's own environment, from the repo root:

    VAULT_ADDR=http://127.0.0.1:8200 VAULT_ROLE_ID=... VAULT_SECRET_ID=... \
      /opt/mira/app/venv/bin/python tests/protected/preview_parent_probe.py

Exit status is 0 only when a stale preview is refused with the newer text intact,
a matching preview applies, and both stored values are restored.
"""
import json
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

for _service in ("vault", "postgres", "valkey"):
    require(_service)

try:
    from clients.valkey_client import get_valkey_client
    from cns.services import lora_service, portrait_service
    from utils.database_session_manager import LTMemorySessionManager
    from utils.user_context import set_current_user_id
except ValueError as error:
    print(f"PROJECT-IMPORT-BLOCKED: {error}")
    sys.exit(3)

TAG = uuid.uuid4().hex[:8]


def _user_id() -> str:
    manager = LTMemorySessionManager()
    with manager.get_admin_session() as admin:
        row = admin.execute_single("SELECT id::text AS user_id FROM users LIMIT 1")
    if not row:
        print("FIXTURE-BLOCKED: no user row in this database")
        sys.exit(3)
    return row["user_id"]


def _write_preview(prefix, user_id, text, parent) -> str:
    preview_id = str(uuid.uuid4())
    get_valkey_client().setex(
        f"{prefix}:{user_id}:{preview_id}", 600, json.dumps({"text": text, "parent": parent})
    )
    return preview_id


def main() -> int:
    user_id = _user_id()
    set_current_user_id(user_id)

    # Collaborators, not subjects: both invalidators need a running app.
    portrait_service._invalidate_portrait_cache = lambda _user_id: None
    lora_service._invalidate_lora_cache = lambda _user_id: None

    original_portrait = portrait_service.read_portrait(user_id)
    original_lora = lora_service.read_lora(user_id)

    def portrait_refuses_a_stale_preview():
        base = f"PORTRAIT-BASE-{TAG}"
        portrait_service._save_portrait(user_id, base)
        stale = _write_preview(
            portrait_service._PORTRAIT_PREVIEW_PREFIX,
            user_id,
            f"PORTRAIT-STALE-{TAG}",
            portrait_service._parent_marker(base),
        )
        newer = f"PORTRAIT-NEWER-{TAG}"
        portrait_service._save_portrait(user_id, newer)
        try:
            portrait_service.accept_portrait(user_id, stale)
        except ValueError as error:
            after = portrait_service.read_portrait(user_id)
            if after != newer:
                raise AssertionError(f"the newer portrait was overwritten: {after!r}") from error
            return {"refused": str(error)[:70]}
        raise AssertionError("a stale portrait preview was accepted")

    check("a portrait preview whose parent moved is refused", portrait_refuses_a_stale_preview)

    def portrait_applies_a_matching_preview():
        applied = f"PORTRAIT-APPLIED-{TAG}"
        preview = _write_preview(
            portrait_service._PORTRAIT_PREVIEW_PREFIX,
            user_id,
            applied,
            portrait_service._parent_marker(portrait_service.read_portrait(user_id)),
        )
        portrait_service.accept_portrait(user_id, preview)
        after = portrait_service.read_portrait(user_id)
        if after != applied:
            raise AssertionError(f"a matching preview did not apply: {after!r}")
        return {"applied": after}

    check("a portrait preview whose parent matches applies", portrait_applies_a_matching_preview)

    def lora_refuses_a_stale_preview():
        from cns.infrastructure.feedback_tracker import FeedbackTracker

        base = lora_service.read_lora(user_id)
        stale = _write_preview(
            lora_service._LORA_PREVIEW_PREFIX,
            user_id,
            f"<lora><stale>{TAG}</stale></lora>",
            lora_service._parent_marker(base),
        )
        newer = f"<lora><newer>{TAG}</newer></lora>"
        FeedbackTracker().set_synthesis_output(user_id, newer)
        try:
            lora_service.accept_lora(user_id, stale)
        except ValueError as error:
            after = lora_service.read_lora(user_id)
            if newer not in after:
                raise AssertionError(f"the newer user model was overwritten: {after!r}") from error
            return {"refused": str(error)[:70]}
        raise AssertionError("a stale user-model preview was accepted")

    check("a user-model preview whose parent moved is refused", lora_refuses_a_stale_preview)

    def restore_and_verify():
        from cns.infrastructure.feedback_tracker import FeedbackTracker

        portrait_service._save_portrait(user_id, original_portrait)
        FeedbackTracker().set_synthesis_output(user_id, original_lora)
        if portrait_service.read_portrait(user_id) != original_portrait:
            raise AssertionError("the portrait was not restored")
        if lora_service.read_lora(user_id) != original_lora:
            raise AssertionError("the user model was not restored")
        return {"portrait_restored": True, "lora_restored": True}

    check("both stored values are restored", restore_and_verify)

    return finish()


if __name__ == "__main__":
    sys.exit(main())
