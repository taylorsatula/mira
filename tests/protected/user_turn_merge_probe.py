"""Protected battery: adjacent user turns are merged in the request, never sent as two.

The question: when a crash mid-turn leaves an unanswered user message in the
segment, does the composer hand the provider one user turn or two? Two is a 400
on Anthropic routes, which would turn one crash into a broken conversation until
the segment collapses.

Subject: `cns/services/live_context_compaction_service._coalesce_adjacent_user_turns`,
the function `format_messages_for_api` calls on every provider request. Offline:
the barrier below refuses process spawn, filesystem mutation and every socket.

Admission to tests/protected/ requires the user to say the exact phrase
'AUTHORIZE PROTECTED TEST SAVE'; see tests/protected/AGENTS.md.

Run from the repo root with:

    python3 tests/protected/user_turn_merge_probe.py

Exit status is 0 only when every case matches its expected request shape.
"""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "tests", "fixtures"))

sys.dont_write_bytecode = True  # the import cache writes via os.rename, which the barrier refuses

from audit_barrier import install  # noqa: E402  (fixtures only; no project import)

install()

from harness import check, finish  # noqa: E402

from cns.services.live_context_compaction_service import (  # noqa: E402
    _coalesce_adjacent_user_turns,
)

USER = "user"
ASSISTANT = "assistant"
TOOL = "tool"


def _turn(role, content):
    return {"role": role, "content": content}


# Each case is (label, input messages, expected output). The expected values are
# exact request shapes, not predicates: a merge that produced "a b" instead of
# "a\n\nb" would still be "merged" but is a different request.
CASES = [
    (
        "orphan plus the next turn collapses to one user turn",
        [_turn(USER, "first question"), _turn(USER, "second question")],
        [_turn(USER, "first question\n\nsecond question")],
    ),
    (
        "three user turns collapse to one",
        [_turn(USER, "1"), _turn(USER, "2"), _turn(USER, "3")],
        [_turn(USER, "1\n\n2\n\n3")],
    ),
    (
        "alternating history is untouched",
        [_turn(USER, "hi"), _turn(ASSISTANT, [{"type": "text", "text": "hello"}]), _turn(USER, "again")],
        [_turn(USER, "hi"), _turn(ASSISTANT, [{"type": "text", "text": "hello"}]), _turn(USER, "again")],
    ),
    (
        "tool rows between turns survive in place",
        [
            _turn(USER, "hi"),
            _turn(ASSISTANT, [{"type": "text", "text": "calling"}]),
            _turn(TOOL, "result"),
            _turn(USER, "next"),
        ],
        [
            _turn(USER, "hi"),
            _turn(ASSISTANT, [{"type": "text", "text": "calling"}]),
            _turn(TOOL, "result"),
            _turn(USER, "next"),
        ],
    ),
    (
        "block content merges into a block list, structure preserved",
        [_turn(USER, [{"type": "text", "text": "a"}]), _turn(USER, "b")],
        [_turn(USER, [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])],
    ),
    (
        "string then block content merges the string into a block",
        [_turn(USER, "a"), _turn(USER, [{"type": "image", "source": "x"}])],
        [_turn(USER, [{"type": "text", "text": "a"}, {"type": "image", "source": "x"}])],
    ),
    (
        "empty input stays empty",
        [],
        [],
    ),
    (
        "a single turn passes through unchanged",
        [_turn(USER, "only")],
        [_turn(USER, "only")],
    ),
]


def main() -> int:
    for label, messages, expected in CASES:
        def case(messages=messages, expected=expected, label=label):
            actual = _coalesce_adjacent_user_turns(list(messages))
            if actual != expected:
                raise AssertionError(f"{label}: got {actual!r}, expected {expected!r}")
            return {"cases_checked": len(expected)}

        check(label, case)

    # The invariant the cases exist to protect, asserted on the raw output: no
    # request the composer produces ever carries two adjacent user turns.
    def no_adjacent_user_turns():
        worst = [
            _turn(USER, "a"),
            _turn(USER, "b"),
            _turn(ASSISTANT, [{"type": "text", "text": "c"}]),
            _turn(USER, "d"),
            _turn(USER, "e"),
            _turn(USER, "f"),
        ]
        merged = _coalesce_adjacent_user_turns(worst)
        roles = [message["role"] for message in merged]
        adjacent = [i for i in range(1, len(roles)) if roles[i] == roles[i - 1] == USER]
        if adjacent:
            raise AssertionError(f"adjacent user turns remain at indices {adjacent}: {roles}")
        return {"roles": roles}

    check("no adjacent user turns survive", no_adjacent_user_turns)

    return finish()


if __name__ == "__main__":
    sys.exit(main())
