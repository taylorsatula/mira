"""Protected battery: a hybrid memory search cannot hang its caller forever.

The question: when both halves of a search wedge, does `HybridSearcher.hybrid_search`
raise a named stall error at its ceiling, or block the caller indefinitely?

Subject: `lt_memory/hybrid_search.py:HybridSearcher.hybrid_search` and the
module's `SEARCH_FUTURE_CEILING_SECONDS`. The collaborators are stand-ins — a DB
accessor whose two search methods never return — because the subject is the
ceiling, not the search. Offline: the barrier refuses process spawn, filesystem
mutation and every socket.

The ceiling is exercised at a lowered value so a run finishes in seconds; the
shipped value is asserted separately. Both arms are below.

Why the error must say "not an empty result set": a stall and a search that found
nothing are different answers, and a caller that receives `[]` for a dead
database will treat an outage as an empty memory store.

Admission to tests/protected/ requires the user to say the exact phrase
'AUTHORIZE PROTECTED TEST SAVE'; see tests/protected/AGENTS.md.

Run from the repo root with:

    python3 tests/protected/search_ceiling_probe.py

Exit status is 0 only when the stall raises a named error at the ceiling and a
working search still returns results.
"""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "tests", "fixtures"))

sys.dont_write_bytecode = True

from audit_barrier import install  # noqa: E402

install()

import time  # noqa: E402

from harness import check, finish  # noqa: E402

from lt_memory import hybrid_search as hs  # noqa: E402

WEDGE_SECONDS = 20
LOWERED_CEILING = 3
EMBEDDING = [0.0] * 1024


def _searcher(bm25, vector):
    """A HybridSearcher whose two halves are the given callables."""
    searcher = hs.HybridSearcher.__new__(hs.HybridSearcher)  # skip the DB-bound __init__
    searcher._bm25_search = bm25
    searcher._vector_search = vector
    return searcher


def main() -> int:
    shipped = hs.SEARCH_FUTURE_CEILING_SECONDS

    def shipped_ceiling_is_a_stall_bound():
        # A memory search is interactive: a healthy one answers in well under a
        # second, so the bound only has to be far above that and far below
        # "never". A ceiling at or under a second would cut legitimate queries.
        if not (1 < shipped <= 600):
            raise AssertionError(f"SEARCH_FUTURE_CEILING_SECONDS={shipped} is not a stall bound")
        return {"ceiling_s": shipped}

    check("the shipped ceiling is a plausible stall bound", shipped_ceiling_is_a_stall_bound)

    hs.SEARCH_FUTURE_CEILING_SECONDS = LOWERED_CEILING
    try:
        def wedged():
            time.sleep(WEDGE_SECONDS)
            return []

        searcher = _searcher(lambda *a, **k: wedged(), lambda *a, **k: wedged())
        started = time.monotonic()
        raised = None
        try:
            searcher.hybrid_search("probe", EMBEDDING, search_intent="general", limit=5)
        except RuntimeError as error:
            raised = error
        elapsed = time.monotonic() - started

        def stall_raises_a_named_error():
            if raised is None:
                raise AssertionError("hybrid_search returned instead of raising on a stall")
            text = str(raised)
            for expected in ("BM25", "vector", "not an empty result set"):
                if expected not in text:
                    raise AssertionError(f"the error does not say {expected!r}: {text}")
            return {"error": text[:120]}

        check("a stalled search raises naming both halves and the distinction", stall_raises_a_named_error)

        def stall_ends_at_the_ceiling():
            if elapsed > LOWERED_CEILING + 5:
                raise AssertionError(f"the search ended after {elapsed:.1f}s, past the ceiling")
            return {"elapsed_s": round(elapsed, 2)}

        check("the stall ends at the ceiling", stall_ends_at_the_ceiling)
    finally:
        hs.SEARCH_FUTURE_CEILING_SECONDS = shipped

    def one_wedged_half_still_raises():
        # The bound must fire when EITHER half stalls, not only when both do:
        # a dead vector provider with a healthy BM25 index is the common outage.
        searcher = _searcher(
            lambda *a, **k: (time.sleep(WEDGE_SECONDS), [])[1],
            lambda *a, **k: [],
        )
        hs.SEARCH_FUTURE_CEILING_SECONDS = LOWERED_CEILING
        started = time.monotonic()
        try:
            searcher.hybrid_search("probe", EMBEDDING, search_intent="general", limit=5)
            raise AssertionError("a half-stalled search returned instead of raising")
        except RuntimeError as error:
            text = str(error)
            if "BM25" not in text:
                raise AssertionError(f"the error does not name the stalled half: {text}")
            return {"elapsed_s": round(time.monotonic() - started, 2), "error": text[:90]}
        finally:
            hs.SEARCH_FUTURE_CEILING_SECONDS = shipped

    check("a single stalled half raises and names it", one_wedged_half_still_raises)

    def a_working_search_is_unaffected():
        searcher = _searcher(lambda *a, **k: [], lambda *a, **k: [])
        result = searcher.hybrid_search("probe", EMBEDDING, search_intent="general", limit=5)
        if result != []:
            raise AssertionError(f"an empty-but-healthy search returned {result!r}")
        return {"result": result}

    check("a working search with no matches returns empty, no raise", a_working_search_is_unaffected)

    return finish()


if __name__ == "__main__":
    sys.exit(main())
