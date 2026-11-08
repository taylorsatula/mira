"""Install the repo's talkto_mira pi extension through pi's own installer.

`mcp/` is a pi package (see its package.json), so registering it is `pi install
<tree>/mcp`. This script exists because the three hand-made arrangements that
preceded it each failed silently: a symlink from ~/.pi/agent/extensions/ into
the deployed tree works only until that tree is replaced, is invisible to
`pi list`, and duplicates the tool once the package is also installed.

Removing the stale symlink it replaces is part of the job. pi loads every `.ts`
in `~/.pi/agent/extensions/` and then every package under `pi list`, so an
extension reached both ways registers `talkto_mira` twice.

Run after `mira update` on a host whose pi should carry the tool, then restart
pi: extensions load at process start and are not re-read live.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = REPO_ROOT / "mcp"
PACKAGE_MANIFEST = PACKAGE_DIR / "package.json"
EXTENSION_ENTRY = PACKAGE_DIR / "talkto_mira.ts"
EXTENSIONS_DIR = Path.home() / ".pi" / "agent" / "extensions"
STALE_LINK_NAME = "talkto_mira.ts"


class InstallError(RuntimeError):
    """Installation stopped; the message names the remedy."""


def _require_tree(artifact: Path, remedy: str) -> None:
    if not artifact.is_file():
        raise InstallError(f"missing {artifact}: {remedy}")


def verify_package() -> str:
    """Return the package name declared by mcp/package.json, validating the tree."""
    _require_tree(
        PACKAGE_MANIFEST,
        "this tree predates the pi package; update MIRA or install from a newer tree",
    )
    _require_tree(
        EXTENSION_ENTRY,
        "the extension source is absent; the tree is incomplete",
    )
    # http_turn.ts is imported by the entry, and pi resolves it at load time:
    # its absence fails the tool registration rather than the install.
    _require_tree(
        PACKAGE_DIR / "http_turn.ts",
        "the transport module the entry imports is absent; the tree is incomplete",
    )

    manifest = json.loads(PACKAGE_MANIFEST.read_text(encoding="utf-8"))
    extensions = manifest.get("pi", {}).get("extensions", [])
    if "./talkto_mira.ts" not in extensions:
        raise InstallError(
            f"{PACKAGE_MANIFEST} does not declare ./talkto_mira.ts under pi.extensions "
            f"(declares {extensions}); pi would install a package with no tool in it"
        )
    name = manifest.get("name")
    if not name:
        raise InstallError(f"{PACKAGE_MANIFEST} declares no package name")
    return str(name)


def remove_stale_link() -> str | None:
    """Remove a symlink at the extensions path that points at a MIRA tree's copy.

    Recognised by layout, not by identity: the link is a duplicate whenever its
    target sits at `<tree>/mcp/talkto_mira.ts`, which is true of the deployed
    tree as well as this one. Comparing resolved paths against this tree alone
    (the first version of this function) missed the deployed case, which is the
    one that actually occurs, and left both registered.

    Returns the removed link's target, or None when there was nothing to
    remove. A regular file is left alone: it may be the operator's own copy.
    """
    candidate = EXTENSIONS_DIR / STALE_LINK_NAME
    if not candidate.is_symlink():
        return None
    target = candidate.resolve()
    if target.name != STALE_LINK_NAME or target.parent.name != "mcp":
        return None
    candidate.unlink()
    return str(target)


def pi_binary() -> str:
    found = shutil.which("pi")
    if not found:
        raise InstallError(
            "the `pi` command is not on PATH; install pi first, then re-run this script"
        )
    return found


def install() -> str:
    """Run pi's installer against the package and return its combined output."""
    pi = pi_binary()
    result = subprocess.run(
        [pi, "install", str(PACKAGE_DIR)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    output = (result.stdout + result.stderr).strip()
    if result.returncode != 0:
        raise InstallError(
            f"`pi install {PACKAGE_DIR}` exited {result.returncode}: {output or '(no output)'}"
        )
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Register the repo's talkto_mira pi extension with pi. Restart pi "
            "afterwards; extensions load at process start."
        )
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate the package and report the stale-link state without installing",
    )
    args = parser.parse_args(argv)

    try:
        package_name = verify_package()
        removed = remove_stale_link() if not args.check_only else None
        if args.check_only:
            stale = EXTENSIONS_DIR / STALE_LINK_NAME
            state = f"symlink to {stale.resolve()}" if stale.is_symlink() else "absent"
            print(f"package {package_name} is valid")
            print(f"{EXTENSIONS_DIR / STALE_LINK_NAME}: {state}")
            return 0
        output = install()
    except InstallError as error:
        print(f"install_pi_extension: {error}", file=sys.stderr)
        return 1
    except subprocess.TimeoutExpired:
        print("install_pi_extension: `pi install` did not finish within 180 s", file=sys.stderr)
        return 1

    if removed:
        print(f"removed stale symlink {EXTENSIONS_DIR / STALE_LINK_NAME} -> {removed}")
    print(f"installed {package_name} from {PACKAGE_DIR}")
    if output:
        print(output)
    print("restart pi to load it: extensions are read at process start and are not re-read live")
    return 0


if __name__ == "__main__":
    sys.exit(main())
