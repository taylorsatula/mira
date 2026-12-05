# Global Memory Store

The global memory store is a small standalone service that holds memories shared across every MIRA instance that points at it. Each instance keeps a local copy of the store's contents in its own `global_memories` table, refreshes that copy at boot, and reads it during normal memory retrieval. Turn-time retrieval never contacts the store; the network is touched at boot and at the moment a new global memory is written.

A memory becomes global when the extraction model marks it as one: a stable, plainly factual attribute of a named person, place, or shared thing (a birthday, an anniversary, a person's role). Everything about how a speaker thinks, feels, or works stays personal to that speaker's instance.

## What you need

- A host for the store. A Mac Mini or a Raspberry Pi is enough. The store is a single Python process with its own Postgres database; it does not need MIRA, Vault, or Valkey.
- PostgreSQL 14 or newer with the `vector` extension (pgvector) available.
- Python 3.11 or newer.
- An embeddings provider. Two options:
  - **Remote** (recommended for small hosts): any OpenAI-compatible `/v1/embeddings` endpoint. The store makes one HTTP call per write and per boot probe; it installs no model runtime.
  - **Local**: `sentence-transformers` with `MongoDB/mdbr-leaf-ir-asym`, the same model the instance uses for its local provider. The store loads the model in-process; expect roughly a gigabyte of RAM for the model plus PyTorch. Use this only when the store must not call out to a remote endpoint.

The store's embedding configuration must match the instance's. The instance checks this at every boot and refuses to use a mismatched store (see "What the instance reports at boot" below). If the instance uses the remote `emb-qwen3` endpoint, configure the store with the same endpoint, model, and dimensions. If the instance uses the local provider, configure the store with `provider = "local"` and the same model.

## Install

```sh
git clone <this repo> mira && cd mira/global_memory_store
python3 -m venv venv
./venv/bin/pip install .
# or, for the local embedding provider:
./venv/bin/pip install '.[local-embeddings]'
```

Create a database and role for the store, and enable the extension as a superuser:

```sh
sudo -u postgres psql <<'SQL'
CREATE ROLE global_memory_store LOGIN PASSWORD 'pick-a-password';
CREATE DATABASE global_memory_store OWNER global_memory_store;
\c global_memory_store
CREATE EXTENSION vector;
SQL
```

## Configuration

One TOML file. Every field is required; the store refuses to start and names the missing field rather than guess.

```toml
bind_host = "0.0.0.0"
bind_port = 8471
database_url_file = "/etc/global-memory-store/database_url"
token_file = "/etc/global-memory-store/token"

[embedding]
provider = "remote"                      # or "local"
model = "emb-qwen3"                      # the model your instances use
endpoint_url = "https://gw.example.com/v1/embeddings"   # remote only; "" for local
api_key_file = "/etc/global-memory-store/embeddings_key" # remote only; "" for local
dimensions = 1024                        # must match the instance's embedding_config
```

`database_url_file` holds the Postgres connection string (`postgresql://global_memory_store:password@host/global_memory_store`). `token_file` holds the bearer token instances present. Both files should be mode 0600. The store reads no environment variables and no other files.

Generate a token with `openssl rand -hex 32`. The same token goes in the instance's Vault as `global_memory_store` (see below).

## Initialize and run

```sh
./venv/bin/python -m global_memory_store init --config /etc/global-memory-store/store.toml
./venv/bin/python -m global_memory_store serve --config /etc/global-memory-store/store.toml
```

`init` creates the two tables and records which embedding model and dimension count the database was built for. It is idempotent. `serve` verifies the tables exist and the recorded identity matches the config, then serves; it runs no DDL and refuses to start on a mismatch.

A sample systemd unit:

```ini
[Unit]
Description=Global memory store
After=postgresql.service
Requires=postgresql.service

[Service]
ExecStart=/opt/global-memory-store/venv/bin/python -m global_memory_store serve --config /etc/global-memory-store/store.toml
Restart=on-failure
User=global-memory-store

[Install]
WantedBy=multi-user.target
```

## Pointing an instance at the store

Two things on the instance side:

1. The store's base URL in `/opt/mira/systemone.env`: `MIRA_GLOBAL_MEMORY_STORE_URL=http://your-store-host:8471` (written by the installer when `MIRA_GLOBAL_MEMORY_STORE_URL` is set; otherwise add the line by hand and restart).
2. The bearer token in Vault at `secret/mira/api_keys`, field `global_memory_store`. The installer writes it when `MIRA_GLOBAL_MEMORY_STORE_TOKEN` is set; otherwise: `vault kv patch secret/mira/api_keys global_memory_store=<token>`.

Restart the instance. At boot it checks the store, pulls the full memory set into its local `global_memories` copy, and logs one of:

- `Global memory store active: N memories loaded into the local copy`: everything works.
- `Global memory store unavailable: ...`: the store is unreachable, the token is missing, or the embeddings do not match. The instance serves normally; shared memories are served from the last successful pull, and nothing new is shared until the next restart.
- Nothing at all: the store is not configured (`MIRA_GLOBAL_MEMORY_STORE_URL` unset). The instance behaves exactly as it did before the store existed.

The pre-server startup check reports the same thing as `global_memory_store` in the startup report. It is advisory: a failure there never blocks boot.

## Re-running the installer

The installer writes the store's token into Vault only when `MIRA_GLOBAL_MEMORY_STORE_TOKEN` is set in its environment, and it rewrites the whole `secret/mira/api_keys` secret each run. A re-run without the variable drops the `global_memory_store` field, and the instance boots with the store disabled (one advisory line in the startup report). Set the variable on every run, or restore the field afterwards with `vault kv patch secret/mira/api_keys global_memory_store=<token>`. The same is true of the other optional fields the installer writes (`systemone_key`, `kagi_api_key`, the embedding key).

## Deleting a memory

The store has no admin UI. Delete by id over HTTP:

```sh
curl -X DELETE -H "Authorization: Bearer $TOKEN" http://your-store-host:8471/v1/memories/<memory-id>
```

Instances pick up the deletion at their next restart. To find an id, list memories: `curl -H "Authorization: Bearer $TOKEN" http://your-store-host:8471/v1/memories`.

## Limits

- The store's API is unencrypted HTTP, and providing transport security is the operator's job. `serve` binds a plain Hypercorn listener — the store has no TLS configuration and no certificate fields — so the bearer token in every request header and the text of every memory in every request body cross the network in cleartext, and the sample config's `bind_host = "0.0.0.0"` listens on every interface of its host. Keep the store on a network you trust, or reach it through a tunnel (an SSH port forward, WireGuard, Tailscale), or put a TLS-terminating reverse proxy in front of it and set `MIRA_GLOBAL_MEMORY_STORE_URL` to that `https://` address; the instance's client is a plain httpx client, so it verifies certificates by default and `global_memory_store_url` accepts an http(s) URL. Bind to the one interface that needs it either way.
- Another instance's new memories are visible only after this instance restarts.
- The boot pull replaces the local `global_memories` table wholesale with the store's copy, so the first boot after configuring a store deletes any row an operator curated in that table directly. The instance logs how many rows it replaced. Curate through the store's HTTP API instead; a local row that is not in the store does not survive the next restart.
- Two statements of one fact with different values (two different dates for one person's birthday) are close enough in vector space to count as duplicates. The first one written stays. Correction is by DELETE. An instance that submits a near-duplicate of a fact already in the store logs a warning naming both texts and stores nothing.
- Personal memories that existed before the store was configured are not copied into it.
- There is no per-user opt-out. Any user whose segments are extracted contributes.
- `contributor_user_id` is asserted by the instance under a shared token. Both memory routes return it per row, so an operator can attribute a memory to the instance that contributed it before deleting it, and it proves nothing.
- Two people with the same name are not told apart.
- A user's MIRA cannot edit, link, merge, or archive a global memory. Its `memory_tool` operations resolve an id against that user's own memories only, so a mutation aimed at a global id answers "not found" rather than explaining that the row is shared and read-only.
- During the rollout window the same fact can surface twice in one prompt. A candidate the extraction model marks global is exempted from dedup against the speaker's own memories, so a fact that instance already stored personally can also be written to the store; both rows then match at retrieval, one as personal and one as global, until the personal row is archived or merged.
- The boot pull holds the whole set in memory, and the store's duplicate check is a sequential scan. Revisit either when a measured boot time or write latency says so.
- The store's encoder is a second implementation of the instance's document-side encoder. Agreement is checked at each instance boot and nowhere else. A change to the instance's embedding model or normalization has to be made in the store as well.
- A global memory's text is wrapped as untrusted external content wherever it enters another user's model context: the surfaced-memories prompt section, the subcortical retention block, and `memory_tool` search results. Screening on write — judging submitted text for manipulation attempts before it is stored — is deferred and not implemented, so a global memory is stored exactly as the extraction model wrote it and the wrap at the reading user's boundary is the only defense against it.
