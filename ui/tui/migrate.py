"""
``mira status``, ``mira migrate``, ``mira restore`` — the install's history
and its database, from the terminal.

Runs on the TUI venv with the stdlib only (the TUI venv carries none of the
server's database or Vault dependencies). ``migrate``/``restore`` and the
database half of ``status`` run ``scripts/migrate.py`` on the install's
SERVER venv as a subprocess: arguments forwarded verbatim, exit code returned
unchanged. The child gets the AppRole the service uses (an operator's shell
carries none) and the PostgreSQL client tools of the server's major on PATH.

Environment: ``MIRA_APP_DIR`` — the install root (default ``/opt/mira/app``),
the same override ``ui/tui/update.py`` and ``deploy/update.sh`` honor; backups
and the settings file are its parent's ``backups/`` and ``systemone.env``.
The override scopes files, never the database (the AppRole and the connection
come from the host's Vault, not from the root): ``migrate``/``restore`` refuse
with exit 3 and ``status`` skips its database half under a root that is not
the install root — the Vault-free ``lint``/``reconcile``/``generate`` commands
of the runner are not refused.

Exit codes: ``status`` 0 report printed, 1 not a MIRA install repository;
``migrate``/``restore`` — ``scripts/migrate.py``'s (0 ok, 1 step or restore
failed, 2 refused, 3 blocked).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

GIT_TIMEOUT_SECONDS = 30
STATUS_TIMEOUT_SECONDS = 120
VAULT_DIR = Path("/opt/vault")
DEFAULT_VAULT_ADDR = "http://127.0.0.1:8200"
VAULT_UNREADABLE = (
    "MIRA could not read its Vault login ({path}). Nothing was changed. Run this as the account "
    "MIRA was installed under, or check the file: sudo ls -l {path}"
)

# The one root whose database these commands may touch: the connection target
# is the host's Vault AppRole, which no MIRA_* override scopes — a root other
# than this one has no database of its own, and the one it would reach is the
# host install's. Twin of deploy/update.sh's CANONICAL gate.
CANONICAL_APP_DIR = Path("/opt/mira/app")
VAULT_FREE_COMMANDS = ("lint", "reconcile", "generate")
NON_CANONICAL_DATABASE_REFUSAL = (
    "MIRA_APP_DIR is set to {app_dir}, not the install root {canonical}. A throwaway root has no "
    "database of its own — these database steps would read and change the host install's database "
    "(MIRA_APP_DIR scopes files, never the database). Nothing was changed."
)

# Python twin of deploy/lib/custom_export.sh:MIRA_OFFICIAL_SUBJECT_ERE — the
# subjects deploy/lib/provenance.sh:official_commit_message writes, plus the
# pre-provenance `install <tag>[ (local tree)]` form. Change both together.
OFFICIAL_SUBJECT_RE = re.compile(
    r"^(install|update) (v[0-9]+(\.[0-9]+)*(-[0-9]+(\.[0-9]+)*)?|nightly-[0-9a-f]{12})"
    r"( @ [0-9a-f]{40}( local-dirty)?)?( \(local tree\))?$"
)


def _app_dir() -> Path:
    return Path(os.environ.get("MIRA_APP_DIR", "/opt/mira/app"))


def _git(app_dir: Path, *args: str) -> str:
    """
    Run git in ``app_dir`` and return stdout.

    Raises:
        subprocess.CalledProcessError: git exited nonzero.
        subprocess.TimeoutExpired: git exceeded ``GIT_TIMEOUT_SECONDS``.
    """
    result = subprocess.run(
        ["git", "-C", str(app_dir), *args],
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
        check=True,
    )
    return result.stdout


def official_baseline(app_dir: Path) -> tuple[str, str] | None:
    """The newest official install/update commit as ``(sha, subject)``; None when the history has none."""
    for line in _git(app_dir, "log", "--format=%H %s").splitlines():
        sha, _, subject = line.partition(" ")
        if OFFICIAL_SUBJECT_RE.match(subject):
            return sha, subject
    return None


def _indented(text: str, empty: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return f"  {empty}"
    return "\n".join(f"  {line}" for line in lines)


def runner_command(app_dir: Path, args: list[str]) -> tuple[list[str], dict[str, str]]:
    """
    argv and env for ``scripts/migrate.py`` on the install's server venv.

    Raises:
        OSError: The AppRole files are unreadable (message names the file).
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(app_dir)
    if not (env.get("VAULT_ROLE_ID") and env.get("VAULT_SECRET_ID")):
        for name, filename in (("VAULT_ROLE_ID", "role-id.txt"), ("VAULT_SECRET_ID", "secret-id.txt")):
            path = VAULT_DIR / filename
            try:
                env[name] = path.read_text().strip()
            except OSError as error:
                raise OSError(VAULT_UNREADABLE.format(path=path)) from error
    env.setdefault("VAULT_ADDR", DEFAULT_VAULT_ADDR)
    bindir = subprocess.run(
        ["bash", "-c", 'source deploy/lib/output.sh && source deploy/lib/services.sh && pg_bindir'],
        cwd=app_dir, capture_output=True, text=True, timeout=GIT_TIMEOUT_SECONDS,
    ).stdout.strip()
    if bindir:
        env["PATH"] = f"{bindir}{os.pathsep}{env.get('PATH', '')}"
    return [str(app_dir / "venv" / "bin" / "python3"), "-P", "-m", "scripts.migrate", *args], env


def _install_paths(app_dir: Path, command: str, args: list[str]) -> list[str]:
    """The backups directory and settings file beside ``app_dir`` — where ``deploy/update.sh`` puts them — unless given."""
    given = {arg.split("=", 1)[0] for arg in args}
    added: list[str] = []
    if command in ("migrate", "restore") and "--backups-dir" not in given:
        added += ["--backups-dir", str(app_dir.parent / "backups")]
    if command == "migrate" and "--env-file" not in given:
        added += ["--env-file", str(app_dir.parent / "systemone.env")]
    return added


def run_runner(command: str, args: list[str]) -> int:
    """``mira migrate …`` / ``mira restore …`` → ``scripts.migrate <command> …``, exit code unchanged.

    Under a ``MIRA_APP_DIR`` that is not the install root the database commands
    refuse (exit 3, nothing changed) before any child is started — the root
    they were pointed at has no database of its own. The runner's Vault-free
    commands (``lint``/``reconcile``/``generate``) are not refused.
    """
    app_dir = _app_dir()
    subcommand = next((arg for arg in args if not arg.startswith("-")), "")
    if (
        command in ("migrate", "restore")
        and app_dir != CANONICAL_APP_DIR
        and subcommand not in VAULT_FREE_COMMANDS
    ):
        print(
            NON_CANONICAL_DATABASE_REFUSAL.format(app_dir=app_dir, canonical=CANONICAL_APP_DIR),
            file=sys.stderr,
        )
        return 3
    try:
        argv, env = runner_command(app_dir, [command, *args, *_install_paths(app_dir, command, args)])
    except OSError as error:
        print(str(error), file=sys.stderr)
        return 3
    return subprocess.run(argv, env=env, cwd=app_dir).returncode


def _database_status(app_dir: Path) -> str:
    """One plain-English paragraph on where the database stands (the runner's ``status --json``)."""
    try:
        argv, env = runner_command(app_dir, ["status", "--json"])
        result = subprocess.run(argv, env=env, cwd=app_dir, capture_output=True, text=True,
                                timeout=STATUS_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"Database: could not check ({error})."
    lines = result.stdout.strip().splitlines()
    try:
        report = json.loads(lines[-1])
    except (IndexError, ValueError):
        return "Database: could not check — " + " ".join(lines[-2:] or ["no answer"])
    text = [f"Database: {report['ledger_head']:04d} of {report['tree_head']:04d} upgrade steps applied."]
    if report["pending"] or report["repeatable_due"]:
        text.append("  Waiting to run (run: mira update): " + ", ".join(report["pending"] + report["repeatable_due"]))
    if report["fingerprint_drift"]:
        text.append("  Your database has changes MIRA did not make; MIRA keeps them (run: mira migrate to list them).")
    if report["adopted_with_drift_override"]:
        text.append("  It was upgraded with its own changes kept (mira update --adopt-drifted).")
    for refusal in report["refusals"]:
        text.append(f"  {refusal['message']}")
    return "\n".join(text)


def run_status() -> int:
    """Print the install's code history report; the exit code is 0 or 1 per the module docstring."""
    app_dir = _app_dir()
    try:
        _git(app_dir, "rev-parse", "--git-dir")
    except (subprocess.CalledProcessError, OSError):
        print(f"mira status: {app_dir} is not a MIRA install (no install history).", file=sys.stderr)
        return 1
    try:
        version = (app_dir / "VERSION").read_text().strip()
    except OSError as error:
        version = f"unreadable VERSION ({error})"

    baseline = official_baseline(app_dir)
    print(f"MIRA install: {app_dir} (version {version})")
    if baseline is None:
        print("Last official install or update: none recorded — this tree cannot be updated in place.")
        return 0
    sha, subject = baseline
    print(f"Last official install or update: {subject}")
    print(f"  commit {sha}")
    print("Changes to MIRA's files since then (committed and uncommitted):")
    print(_indented(_git(app_dir, "diff", "--stat", sha), "(none)"))
    print("Files added that git does not track:")
    print(_indented(_git(app_dir, "ls-files", "--others", "--exclude-standard"), "(none)"))
    print("Your own commits since then:")
    print(_indented(_git(app_dir, "log", "--oneline", f"{sha}..HEAD"), "(none)"))
    print("Stashed changes:")
    print(_indented(_git(app_dir, "stash", "list"), "(none)"))
    if app_dir == CANONICAL_APP_DIR:
        print(_database_status(app_dir))
    else:
        # The git half above is this tree's; the database half would read the
        # host install's database — MIRA_APP_DIR scopes files, never the
        # database — so under a non-install root it is skipped, not reported.
        print(
            f"Database: not checked — {app_dir} is not the install root, and MIRA_APP_DIR scopes "
            "files, never the database (the host install's database is not this tree's)."
        )
    return 0
