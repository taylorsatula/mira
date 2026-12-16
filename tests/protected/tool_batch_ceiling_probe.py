"""Protected battery: a parallel tool batch cannot hold a turn forever.

The question: when two parallel-safe tools both wedge, does `execute_tools` end
the batch at its ceiling and hand the model an error result for each call, or
does the turn wait on them indefinitely?

Subject: `cns/services/tool_loop.py:ToolLoopExecutor.execute_tools` and the
module's `TOOL_BATCH_CEILING_SECONDS`. The collaborators are stand-ins — a tool
repo whose two tools never return — because the subject is the ceiling, not the
tools. Offline: the barrier refuses process spawn, filesystem mutation and every
socket; the wedged tools sleep in worker threads and touch nothing.

The ceiling is exercised at a lowered value so a battery run finishes in seconds,
and the shipped value is asserted separately against bash_tool's own maximum —
running the real ceiling would make this battery take an hour. Both arms are
below.

Admission to tests/protected/ requires the user to say the exact phrase
'AUTHORIZE PROTECTED TEST SAVE'; see tests/protected/AGENTS.md.

Run from the repo root with:

    python3 tests/protected/tool_batch_ceiling_probe.py

Exit status is 0 only when every wedged call is reported as an error, the batch
ends at the ceiling, and the shipped ceiling still clears the longest legitimate
tool call.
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

from clients.llm.types import ToolCall  # noqa: E402
from cns.services import tool_loop as tl  # noqa: E402
from tools.implementations import bash_tool as mbt  # noqa: E402

# Long enough to outlive the lowered ceiling by a wide margin, short enough that
# the interpreter's exit-time join of the pool's non-daemon threads does not
# dominate: the turn has ended by then, only the process waits.
WEDGE_SECONDS = 20
LOWERED_CEILING = 3


class _WedgedTool:
    """A parallel-safe tool whose run never returns inside the window."""

    parallel_safe = True

    @classmethod
    def is_call_parallel_safe(cls, tool_input):
        return True


class _WedgedRepo:
    tool_classes = {"wedged_a": _WedgedTool, "wedged_b": _WedgedTool}

    def invoke_tool(self, name, tool_input):
        time.sleep(WEDGE_SECONDS)
        return "unreachable"

    def get_tool_definition(self, name):
        raise KeyError(name)


def _drive(calls):
    """Run execute_tools to exhaustion; return (results, events, elapsed)."""
    executor = tl.ToolLoopExecutor(_WedgedRepo())
    events = []
    started = time.monotonic()
    generator = executor.execute_tools(calls, tl.CircuitBreaker())
    while True:
        try:
            events.append(next(generator))
        except StopIteration as stop:
            elapsed = time.monotonic() - started
            return stop.value, events, elapsed


def main() -> int:
    shipped = tl.TOOL_BATCH_CEILING_SECONDS

    def shipped_ceiling_clears_the_longest_tool():
        # bash_tool's own maximum run; the ceiling must sit above it or a
        # legitimate long command becomes a false failure.
        bash_max = mbt.BashToolConfig().max_timeout_seconds
        if shipped <= bash_max:
            raise AssertionError(
                f"TOOL_BATCH_CEILING_SECONDS={shipped} does not clear bash_tool's "
                f"max_timeout_seconds={bash_max}"
            )
        return {"ceiling": shipped, "bash_max": bash_max}

    check("the shipped ceiling clears bash_tool's maximum run", shipped_ceiling_clears_the_longest_tool)

    tl.TOOL_BATCH_CEILING_SECONDS = LOWERED_CEILING
    try:
        calls = [
            ToolCall(id="call-a", tool_name="wedged_a", input={}),
            ToolCall(id="call-b", tool_name="wedged_b", input={}),
        ]
        results, events, elapsed = _drive(calls)

        def both_reported_as_errors():
            if len(results) != 2:
                raise AssertionError(f"expected one result per call, got {len(results)}")
            for result in results:
                if not result.is_error:
                    raise AssertionError(f"{result.tool_call_id} was not an error result")
                if str(LOWERED_CEILING) not in str(result.content):
                    raise AssertionError(
                        f"{result.tool_call_id} does not name the ceiling: {result.content!r}"
                    )
            return [r.tool_call_id for r in results]

        check("both wedged calls come back as errors naming the ceiling", both_reported_as_errors)

        def batch_ended_at_the_ceiling():
            if elapsed > LOWERED_CEILING + 5:
                raise AssertionError(f"batch ended after {elapsed:.1f}s, past the ceiling")
            return {"elapsed_s": round(elapsed, 2)}

        check("the batch ends at the ceiling instead of waiting", batch_ended_at_the_ceiling)

        def client_sees_an_error_frame_per_call():
            errors = [event for event in events if type(event).__name__ == "ToolErrorEvent"]
            if len(errors) != 2:
                raise AssertionError(
                    f"expected 2 ToolErrorEvent frames, got {len(errors)}: "
                    f"{[type(e).__name__ for e in events]}"
                )
            return [e.tool_id for e in errors]

        check("the client sees one error frame per abandoned call", client_sees_an_error_frame_per_call)
    finally:
        tl.TOOL_BATCH_CEILING_SECONDS = shipped

    def a_fast_tool_still_completes():
        class _FastRepo(_WedgedRepo):
            def invoke_tool(self, name, tool_input):
                return {"ok": True}

        executor = tl.ToolLoopExecutor(_FastRepo())
        generator = executor.execute_tools(
            [ToolCall(id="call-fast", tool_name="wedged_a", input={})], tl.CircuitBreaker()
        )
        while True:
            try:
                next(generator)
            except StopIteration as stop:
                results = stop.value
                break
        if len(results) != 1 or results[0].is_error:
            raise AssertionError(f"a completing tool was reported as failing: {results}")
        return {"content": str(results[0].content)[:40]}

    check("a tool that completes is untouched by the ceiling", a_fast_tool_still_completes)

    return finish()


if __name__ == "__main__":
    sys.exit(main())
