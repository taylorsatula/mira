# MIRA v2026.12.18-2.7.1

A bug-fix release for the updater. No database steps, no schema changes, no
runtime behavior changes.

## Updater: systemd unit detection (fixed)

`mira update` decided between systemd and the supervisor-less fallback with
`systemctl cat mira`, which reads the unit file as the invoking user. On an
install whose unit is root-only — it carries the Vault AppRole credentials —
the probe failed, the update concluded there was no systemd unit, and it
fell back to `nohup /opt/mira/app/run.sh`, which does not exist in the tree.
The health poll waited the full 600 s for a server that was never started,
and the update rolled back a release that was never booted. The rollback's
start path ran the same probe and failed the same way, leaving MIRA stopped.

The probe now asks PID 1 whether the unit is loaded
(`systemctl show mira --property=LoadState --value` == `loaded`), which
answers for any unit file regardless of its mode and needs no sudo at probe
time.

## Restore instructions (changed)

`RESTORE_MY_CUSTOM_BUILD.txt` (written by the updater when it saves an
install's local changes) now instructs the restoring agent to read the
upstream commit messages between the user's last install and the release,
and to skip changes upstream absorbed — including earlier drafts of upstream
rewrites that classify as both-changed. The catalog also prints the repo URL
and a `This release: <tag> @ <sha>` line so the range is explicit.

## Verification

- Gate rows a–b verified at build time against the tagged asset:
  `build_release_artifact v2026.12.18-2.7.1` passed `scripts.migrate lint`
  (5 versioned and 1 repeatable steps follow the rules), and
  `verify_release_identity` confirmed tag = v + `VERSION`, the asset's
  `VERSION` matches the repo, and the asset's `RELEASE_COMMIT` equals the
  tagged commit `44e1ba0`.
- Row c (convergence) re-ran clean on a throwaway local PostgreSQL 17
  cluster: `scripts.migrate generate` printed every origin and revision
  fingerprint and rewrote `BASELINE` and `HEAD_FINGERPRINT.json`
  byte-identically (no diff).
- Gate rows d (skip-chain) and e (restore round trip): **not run** — no VM
  substrate on this build host. This release ships no database steps, so
  neither row is exercised by it.
- Shipped steps untouched since v2026.12.17-2.7.0
  (`git diff v2026.12.17-2.7.0 -- deploy/migrations/V*` is empty).
