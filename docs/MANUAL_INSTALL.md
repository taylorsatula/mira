# Manual Installation

The preferred installation path is still `deploy/deploy.sh`. Use this document when the installer rejects the platform or when you need to reproduce its steps manually.

## Supported Automation

The installer supports:

- macOS with Homebrew (supervised by per-user launchd agents)
- Debian/Ubuntu-family Linux with `apt`
- Fedora/RHEL/CentOS/Rocky/Alma-family Linux with `dnf` (x86_64 only — PGDG
  publishes no aarch64 Fedora repos)
- Arch-family Linux with `pacman`

Other platforms need equivalent services and packages installed manually.

## Required Services

Install and start:

- PostgreSQL 17 or newer with the `pgvector` extension (the installer pins 17
  where PGDG/Homebrew provide it; Arch uses the distro's current major —
  backups need `pg_dump` of the same major, so 17 is the floor)
- Valkey
- HashiCorp Vault
- Python 3.12 or newer (the installer prefers the newest available of
  3.12–3.14)

On Arch, the `postgresql` package creates the `postgres` user but does not
initialize the cluster; before first start run
`sudo -u postgres initdb -D /var/lib/postgres/data --locale C.UTF-8 --encoding UTF8`
then `systemctl enable --now postgresql valkey` (the automated installer does
this for you).

The default local ports are:

- MIRA HTTP: `1993`
- Vault: `8200`
- Valkey: `6379`
- PostgreSQL: `5432`

## Python Environment

From the repository root:

```bash
python3 -m venv venv   # any Python ≥ 3.12; use the versioned binary if needed
venv/bin/pip install --upgrade pip
venv/bin/pip install -r requirements.txt
```

For the local embedding model (used under `offline_mode: yes`; hosted
installs default to the lunaroute remote endpoint), install PyTorch's CPU
wheel and sentence-transformers. Skip this for a remote embedding endpoint:

```bash
venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install sentence-transformers
```

For web rendering support, install the Playwright package and browser. Neither
is in `requirements.txt` — both are optional, and `web_tool` reports
`playwright_unavailable` / `chromium_unavailable` without them:

```bash
venv/bin/pip install playwright
venv/bin/playwright install chromium
```

DOCX/XLSX uploads extract through stdlib `zipfile` + `ElementTree` by default.
Install these only if you want the library extractors instead:

```bash
venv/bin/pip install python-docx openpyxl
```

## Database

Create the `mira_service` database and load the current schema. The schema
sizes its vector columns from the embedding model, so resolve that first with
`deploy/lib/embedding_config.sh` (local model shown; for a remote
OpenAI-compatible endpoint pass `remote <endpoint_url> <model> <token>` and
store the token in Vault as `secret/mira/api_keys` `embeddings_key`):

```bash
source deploy/lib/embedding_config.sh
resolve_embedding_schema_args venv/bin/python "$PWD" local "" "" ""
MIRA_DB_PASSWORD="$(openssl rand -hex 24)"   # keep this value: it goes in Vault
psql -d postgres -v ON_ERROR_STOP=1 -c "DO \$roles\$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mira_admin') THEN CREATE ROLE mira_admin LOGIN PASSWORD '${MIRA_DB_PASSWORD}' BYPASSRLS; END IF; IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mira_dbuser') THEN CREATE ROLE mira_dbuser LOGIN PASSWORD '${MIRA_DB_PASSWORD}'; END IF; END \$roles\$;"
createdb -O mira_admin mira_service
psql -U postgres -h localhost -d mira_service -v ON_ERROR_STOP=1 "${EMBEDDING_SCHEMA_ARGS[@]}" -f deploy/mira_service_schema.sql
psql -U postgres -h localhost -d mira_service -v ON_ERROR_STOP=1 -f deploy/bootstrap_adopt.sql
```

The `DO` block provisions the `mira_admin` and `mira_dbuser` roles the schema
grants to (mirroring Step 13 of `deploy/postgresql.sh`): it is idempotent, gives
both roles a LOGIN password (TCP connections use scram-sha-256, so a role with
no password can never authenticate), and `mira_admin` gets `BYPASSRLS`.
`ON_ERROR_STOP` makes `psql` exit nonzero on the first failing statement —
without it, a failed `GRANT` or `CREATE POLICY` is reported as success.
`bootstrap_adopt.sql` hands every MIRA object to `mira_admin`, so later
upgrades run as `mira_admin` and never need the superuser.

Vault stores service credentials and provider keys. The deploy scripts in `deploy/vault.sh` and `deploy/postgresql.sh` are the source of truth for the exact key names used by the automated path.

## Injection Screen (optional)

MIRA screens external content (fetched pages, email, uploaded files) through a
System One decision model before it enters any model context. On a manual
install the screen is enabled by app-config default, so either give it a
reachable model or turn it off — otherwise the first screened content fails
closed.

Enable it with a reachable System One endpoint (hosted gateway or self-hosted
Kev):

```bash
export MIRA_INJECTION_SCREEN_ENABLED=1
export MIRA_SYSTEMONE_PROVIDER=remote        # or local for a self-hosted, unkeyed endpoint
export MIRA_SYSTEMONE_ENDPOINT=https://gw.lunaroute.com/v1/systemone
export MIRA_SYSTEMONE_MODEL=djev
# remote only: store the bearer token in Vault (no env var for secrets)
vault kv put secret/mira/api_keys systemone_key="your-token"
```

Or disable it (external content is still wrapped, never passed raw):

```bash
export MIRA_INJECTION_SCREEN_ENABLED=0
```

The bare-metal installer collects these through its interview /
`deploy-config.example.yml` (`injection_screen`, `systemone_provider`,
`systemone_endpoint`, `systemone_model`, `systemone_api_key`) and writes them
to `/opt/mira/systemone.env`; the Docker image ships with the screen off
because the container cannot provision the Vault key — pass the env vars and
seed Vault manually to opt in.

## Running

Once services, credentials, schema, and Python dependencies are in place,
record the database's upgrade steps once (with the AppRole env exported, as
for the server), then start MIRA:

```bash
PYTHONPATH=. venv/bin/python -P -m scripts.migrate migrate --backups-dir ./backups --env-file ./systemone.env
venv/bin/python main.py
```

MIRA refuses to start on a database that is not at its last upgrade step; if
it does, run the `venv/bin/python -P -m scripts.migrate migrate` command above
again and then start MIRA.

Deployed installs update themselves in place with `mira update`: it shows what it will do and asks once before changing the database, takes a backup first, and puts the install back if anything fails; `mira restore <STAMP>` restores a backup. `mira status` shows the install's last official update, your own changes since, and where the database stands.
