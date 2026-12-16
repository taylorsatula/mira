"""The audit hook a protected battery installs before any project import.

Every battery in `tests/protected/` must be structurally unable to reach what it
is not testing (spec: `tests/protected/AGENTS.md`). This module is that mechanism
in one place for the batteries added with it — `bash_guardrail_probe.py` and
`injection_defense_probe.py` predate it and keep their own lists, which the
Audit-event twin rule in that map holds in step. Copying the list instead of
calling `install()` is what leaves a copy nobody re-checks: a name corrected in
one copy and not another fails open.

Usage, and the order matters — install before the first project import:

    sys.path.insert(0, os.path.join(_REPO_ROOT, "tests", "fixtures"))
    from audit_barrier import install
    install()                                  # or install(loopback_ports=(5432,))

The module imports nothing from the project, so importing it first costs nothing.

WHAT THE BLOCKED NAMES ARE
--------------------------
Verified genuine for the interpreter this ran on by literal search of the python
binary, the dynload socket extension, and the pure-Python stdlib — a misspelled
audit-event name matches nothing and the barrier would fail open silently, which
is the failure this list exists to prevent. Deliberately not listed, and why:
`os.execv`/`execve`/`execvp` are not events (the family fires `os.exec`);
`os.posix_spawnp` fires `os.posix_spawn`; `os.popen` is subprocess-based;
`os.unlink` is an alias of `os.remove`; `socket.socket`/`socket.listen` are not
events (creation fires `socket.__new__`); and `os.stat`, `os.getcwd`,
`os.listdir`, `os.open` are genuine but read-only, needed by the import machinery.

IT IS NOT A SANDBOX
-------------------
The hook covers CPython-level events only. A C extension calling `execve`
directly, or ctypes into libc, bypasses it. No such path exists in these import
chains, but the mechanism is a barrier against accidents, not an adversary.
"""
from __future__ import annotations

import sys

PROCESS_EVENTS = frozenset({
    "subprocess.Popen",
    "os.exec",
    "os.posix_spawn",
    "os.system",
    "os.fork",
    "os.forkpty",
    "pty.spawn",
})

FILESYSTEM_EVENTS = frozenset({
    "os.remove",
    "os.rmdir",
    "os.rename",
    "os.mkdir",
    "os.chmod",
    "os.truncate",
    "os.kill",
    "os.symlink",
    "shutil.rmtree",
    "shutil.move",
    "shutil.copyfile",
    "shutil.copytree",
})

# `socket.__new__` is here rather than in a permissive bucket because a battery
# that may not open sockets at all should not create one. A battery granted a
# loopback allowance lets creation through — creating a socket reaches nothing —
# and refuses the calls that would actually leave the machine.
NETWORK_EVENTS = frozenset({
    "socket.__new__",
    "socket.connect",
    "socket.bind",
    "socket.sendto",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "webbrowser.open",
})

BLOCKED_EVENTS = PROCESS_EVENTS | FILESYSTEM_EVENTS | NETWORK_EVENTS

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", ""})


def install(loopback_ports: tuple[int, ...] = ()) -> None:
    """Install the barrier.

    Args:
        loopback_ports: TCP ports on a loopback host this battery may reach.
            Empty (the default) refuses every network event, which is what an
            offline battery wants. A battery that needs a real database, cache or
            secret store names the ports it needs and nothing more — the
            allowance is the recorded exception `tests/protected/AGENTS.md`
            requires it to state in its own docstring.
    """
    allowed = frozenset(loopback_ports)

    def _address_permitted(args: tuple) -> bool:
        if not allowed:
            return False
        for value in args:
            if isinstance(value, tuple) and len(value) >= 2:
                host, port = value[0], value[1]
                if isinstance(port, int) and port in allowed and str(host) in _LOOPBACK_HOSTS:
                    return True
        return False

    def _hook(event: str, args: tuple) -> None:
        if event.startswith("shutil.") or event.startswith("os.exec"):
            raise RuntimeError(
                f"PROBE SAFETY VIOLATION: audit event {event!r} attempted; this "
                f"battery must not execute a process or mutate the filesystem."
            )
        if event in PROCESS_EVENTS or event in FILESYSTEM_EVENTS:
            raise RuntimeError(
                f"PROBE SAFETY VIOLATION: audit event {event!r} attempted; this "
                f"battery must not execute a process or mutate the filesystem."
            )
        if event.startswith("socket."):
            if event == "socket.__new__" and allowed:
                return
            if event == "socket.getaddrinfo" and allowed:
                # Resolution of a loopback name reaches no network. The connect
                # that follows is what the address check below governs.
                host = args[0] if args else ""
                if str(host) in _LOOPBACK_HOSTS:
                    return
            if event in ("socket.connect", "socket.bind", "socket.sendto") and _address_permitted(args):
                return
            raise RuntimeError(
                f"PROBE SAFETY VIOLATION: audit event {event!r} attempted with "
                f"{args[:2]!r}; this battery may reach only {sorted(allowed) or 'no ports'} "
                f"on a loopback host."
            )
        if event in NETWORK_EVENTS:
            raise RuntimeError(
                f"PROBE SAFETY VIOLATION: audit event {event!r} attempted; this "
                f"battery must not reach the network."
            )

    sys.addaudithook(_hook)
