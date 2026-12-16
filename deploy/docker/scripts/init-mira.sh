#!/bin/bash
# MIRA container PID-1 entrypoint: first-boot provisioning, then handoff to
# s6-overlay.
#
# First boot is gated on /opt/vault/init-keys.txt, written only by Vault
# initialization. Absent means nothing is configured: the wizard runs when
# stdin and stdout are both TTYs and the env-var path otherwise (only
# MIRA_PROVIDER_KEY is required), then this script starts a temporary
# PostgreSQL and a temporary Vault, provisions roles, the database, the
# schema, the model routes and every Vault entry, and stops both again.
#
# Present means the install is configured. Provisioning is first-boot-only, so
# this branch verifies /var/lib/postgresql/17/main/postgresql.conf still
# exists and aborts if it does not: initdb on an empty pgdata would silently
# create a new database and abandon the one the surviving Vault describes.
#
# Both branches end by fixing ownership on the volume mountpoints, which come
# up root-owned, and `exec /init`, replacing this process with s6-overlay —
# the only supervisor of the longruns.

set -e

# Source helper libraries for consistent formatting and utility functions
source /opt/mira/app/deploy/lib/output.sh
source /opt/mira/app/deploy/lib/services.sh
source /opt/mira/app/deploy/lib/embedding_config.sh
source /opt/mira/app/deploy/lib/context_window_config.sh
LOUD_MODE=false

# First-Boot Detection

is_first_boot() {
    # Vault initialization creates init-keys.txt - its presence means we're configured
    [ ! -f /opt/vault/init-keys.txt ]
}

has_tty() {
    # Check if both stdin and stdout are TTYs (docker run -it)
    [ -t 0 ] && [ -t 1 ]
}

# Environment Variable Configuration (non-interactive mode)

check_env_vars() {
    local missing=""

    if [ -z "$MIRA_PROVIDER_KEY" ]; then
        missing="$missing MIRA_PROVIDER_KEY"
    fi

    if [ -n "$missing" ]; then
        print_error "Missing required environment variables:$missing"
        print_info ""
        print_info "Required environment variables for non-interactive setup:"
        print_info "  MIRA_PROVIDER_KEY     - OpenAI-compatible provider API key (e.g., Lunaroute)"
        print_info ""
        print_info "Optional environment variables:"
        print_info "  MIRA_PROVIDER_NAME        - Provider name (default: Lunaroute)"
        print_info "  MIRA_PROVIDER_ENDPOINT    - Custom endpoint URL"
        print_info "  MIRA_PROVIDER_MODEL       - Model name (defaults are verified live per provider)"
        print_info "  MIRA_KAGI_KEY             - Kagi search API key"
        print_info "  MIRA_SYSTEMONE_API_KEY    - Injection-screen System One gateway token (enables the screen)"
        print_info "  MIRA_GLOBAL_MEMORY_STORE_URL   - Shared global memory store base URL (enables the store)"
        print_info "  MIRA_GLOBAL_MEMORY_STORE_TOKEN - Bearer token for the store (stored in Vault as global_memory_store)"
        print_info "  MIRA_DB_PASSWORD          - Database password"
        print_info ""
        print_info "Or run with -it flag for interactive setup:"
        print_info "  docker run -it -v mira-data:/opt/vault -v mira-userdata:/opt/mira/app/data -v mira-pgdata:/var/lib/postgresql/17/main -v mira-valkey:/var/lib/valkey -p 127.0.0.1:1993:1993 mira:latest"
        exit 1
    fi
}

setup_from_env_vars() {
    print_header "Configuring MIRA from Environment Variables"

    # Set defaults
    export CONFIG_PROVIDER_KEY="$MIRA_PROVIDER_KEY"
    export CONFIG_SYSTEMONE_API_KEY="${MIRA_SYSTEMONE_API_KEY:-}"
    export CONFIG_GLOBAL_MEMORY_STORE_URL="${MIRA_GLOBAL_MEMORY_STORE_URL:-}"
    export CONFIG_GLOBAL_MEMORY_STORE_TOKEN="${MIRA_GLOBAL_MEMORY_STORE_TOKEN:-}"
    export CONFIG_PROVIDER_NAME="${MIRA_PROVIDER_NAME:-Lunaroute}"
    export CONFIG_KAGI_KEY="${MIRA_KAGI_KEY:-}"
    export CONFIG_DB_PASSWORD="${MIRA_DB_PASSWORD:-}"
    export CONFIG_OFFLINE_MODE="no"

    # Set provider endpoint based on name if not explicitly provided
    if [ -z "$MIRA_PROVIDER_ENDPOINT" ]; then
        case "$CONFIG_PROVIDER_NAME" in
            Lunaroute)
                export CONFIG_PROVIDER_ENDPOINT="https://gw.lunaroute.com/v1/chat/completions"
                ;;
            Groq)
                export CONFIG_PROVIDER_ENDPOINT="https://api.groq.com/openai/v1/chat/completions"
                ;;
            OpenRouter)
                export CONFIG_PROVIDER_ENDPOINT="https://openrouter.ai/api/v1/chat/completions"
                ;;
            "Together AI")
                export CONFIG_PROVIDER_ENDPOINT="https://api.together.xyz/v1/chat/completions"
                ;;
            "Fireworks AI")
                export CONFIG_PROVIDER_ENDPOINT="https://api.fireworks.ai/inference/v1/chat/completions"
                ;;
            Cerebras)
                export CONFIG_PROVIDER_ENDPOINT="https://api.cerebras.ai/v1/chat/completions"
                ;;
            SambaNova)
                export CONFIG_PROVIDER_ENDPOINT="https://api.sambanova.ai/v1/chat/completions"
                ;;
            *)
                export CONFIG_PROVIDER_ENDPOINT="${MIRA_PROVIDER_ENDPOINT:-https://gw.lunaroute.com/v1/chat/completions}"
                ;;
        esac
    else
        export CONFIG_PROVIDER_ENDPOINT="$MIRA_PROVIDER_ENDPOINT"
    fi

    export CONFIG_PROVIDER_MODEL="${MIRA_PROVIDER_MODEL:-}"

    # Model defaulting: never assume a model — confirm it live against the
    # provider's models list, prefill only what the provider serves, and
    # otherwise leave it unset so the empty-model guard in init_postgresql
    # aborts with guidance instead of installing dead routes.
    case "$CONFIG_PROVIDER_NAME" in
        Lunaroute)
            prefill_provider_model "glm-5.3-flash"
            ;;
        Groq)
            prefill_provider_model "qwen/qwen3.6-27b"
            ;;
        OpenRouter)
            prefill_provider_model "meta-llama/llama-3.3-70b-instruct:free"
            ;;
    esac

    print_success "Configuration loaded from environment"
    print_info "  Provider: $CONFIG_PROVIDER_NAME"
    print_info "  Provider Key: ****${CONFIG_PROVIDER_KEY: -4}"
}

# Escape a value for interpolation into a single-quoted SQL literal ('' doubling).
_sql_escape() {
    printf '%s' "$1" | sed "s/'/''/g"
}

# Service Initialization

init_postgresql() {
    print_header "Initializing PostgreSQL"

    # Ensure data directory has correct ownership
    chown -R postgres:postgres /var/lib/postgresql
    chmod 700 /var/lib/postgresql/17/main

    # Initialize PostgreSQL data directory for the s6 runner, which starts
    # `postgres -D <pgdata>` and therefore needs the config INSIDE the data
    # directory. The image ships one from the distro package that
    # `apt-get install postgresql-17` created: its postgresql.conf lives in
    # /etc/postgresql/17/main (Debian layout) and its cluster is a build
    # artifact, not user data.
    if [ ! -f /var/lib/postgresql/17/main/postgresql.conf ]; then
        print_step "Initializing PostgreSQL data directory..."

        # A cluster this script did not create is data. Vault's init-keys file
        # is the first-boot gate (see the caller): when it exists this is not a
        # first boot, so a data directory without our postgresql.conf is
        # damage, and destroying it would take the operator's database with it.
        # A PG_VERSION alone is not evidence either way — the image ships one,
        # and initdb writes it before anything else — so the gate decides.
        if [ -f /opt/vault/init-keys.txt ]; then
            print_error "/var/lib/postgresql/17/main has no postgresql.conf but Vault is already initialized, so this is not a first boot; refusing to destroy a cluster this script did not create. Inspect it, or start from an empty pgdata volume."
            exit 1
        fi
        # Not a first boot's data: empty it so the package cluster's layout
        # cannot leave entries behind and make initdb refuse a non-empty
        # target. The contents, not the directory — this path is the pgdata
        # volume's mount point, and removing it fails with "Device or resource
        # busy". find -mindepth 1 also takes the dot entries `rm *` misses.
        find /var/lib/postgresql/17/main -mindepth 1 -delete \
            || find /var/lib/postgresql/17/main -mindepth 1 -exec rm -rf {} +
        chown postgres:postgres /var/lib/postgresql/17/main
        chmod 700 /var/lib/postgresql/17/main

        if ! sudo -u postgres /usr/lib/postgresql/17/bin/initdb -D /var/lib/postgresql/17/main; then
            print_error "initdb failed"
            exit 1
        fi

        # Configure pg_hba.conf for local connections
        cat > /var/lib/postgresql/17/main/pg_hba.conf <<'EOF'
# TYPE  DATABASE        USER            ADDRESS                 METHOD
local   all             postgres                                peer
local   all             all                                     scram-sha-256
host    all             all             127.0.0.1/32            scram-sha-256
host    all             all             ::1/128                 scram-sha-256
EOF
        chown postgres:postgres /var/lib/postgresql/17/main/pg_hba.conf
    fi

    # Start PostgreSQL temporarily for schema setup (use -w to wait for startup)
    print_step "Starting PostgreSQL for schema setup..."
    if ! sudo -u postgres /usr/lib/postgresql/17/bin/pg_ctl -D /var/lib/postgresql/17/main -l /tmp/pg_setup.log -w start; then
        print_error "PostgreSQL failed to start. Log output:"
        cat /tmp/pg_setup.log 2>/dev/null || echo "No log file found"
        exit 1
    fi

    # Double-check PostgreSQL is ready
    local attempts=0
    while ! sudo -u postgres pg_isready -q; do
        attempts=$((attempts + 1))
        if [ $attempts -gt 30 ]; then
            print_error "PostgreSQL not responding"
            cat /tmp/pg_setup.log 2>/dev/null || true
            exit 1
        fi
        sleep 1
    done

    # Provision roles and database. The schema is a pure DDL contract that
    # assumes both already exist and targets an empty database. The roles are
    # created with the resolved password because pg_hba below uses
    # scram-sha-256 for TCP: a passwordless role could never authenticate the
    # postgresql:// URLs that init_vault stores in Vault. An install that never
    # set MIRA_DB_PASSWORD gets a generated one here — this function runs only
    # on the first boot, so the value is generated exactly once.
    if [ -z "$CONFIG_DB_PASSWORD" ]; then
        CONFIG_DB_PASSWORD=$(generate_db_password) || exit 1
        print_info "Generated a random database password"
    fi
    print_step "Provisioning database roles and database..."
    sudo -u postgres psql -d postgres -v ON_ERROR_STOP=1 -c "DO \$roles\$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mira_admin') THEN CREATE ROLE mira_admin LOGIN PASSWORD '$(_sql_escape "$CONFIG_DB_PASSWORD")' BYPASSRLS; END IF; IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mira_dbuser') THEN CREATE ROLE mira_dbuser LOGIN PASSWORD '$(_sql_escape "$CONFIG_DB_PASSWORD")'; END IF; END \$roles\$;"
    # Guard so a first boot that crashed before the schema ran resumes instead
    # of dying on "database already exists" (matches deploy/postgresql.sh). A
    # crash mid-schema still fails fast on the schema's emptiness guard.
    if ! sudo -u postgres psql -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname = 'mira_service'" | grep -q 1; then
        sudo -u postgres createdb -O mira_admin mira_service
    fi

    # Apply schema. The image ships the local embedding model, so the
    # container install is always local; the app reports its model and
    # vector length (deploy/lib/embedding_config.sh).
    print_step "Applying database schema..."
    resolve_embedding_schema_args /opt/mira/venv/bin/python /opt/mira/app local "" "" ""
    sudo -u postgres psql -d mira_service -v ON_ERROR_STOP=1 "${EMBEDDING_SCHEMA_ARGS[@]}" -f /opt/mira/app/deploy/mira_service_schema.sql
    sudo -u postgres psql -d mira_service -v ON_ERROR_STOP=1 -f /opt/mira/app/deploy/bootstrap_adopt.sql

    # Repoint all five seeded routes at the provider the wizard collected.
    # Postgres is running here, so the rewrite happens at once — there is no
    # deferred s6 step. A container install collects ONE generic provider key
    # and model, so every route shares it (mirrors the offline-install
    # rewrite in deploy/postgresql.sh). Every route needs the credential,
    # so all five are bound to subcortical_key — the schema seeds primary
    # against 'provider_key' (the bare-metal chat-tier credential), which
    # init_vault below never stores in a container.
    if [ -z "$CONFIG_PROVIDER_MODEL" ]; then
        print_error "Provider '$CONFIG_PROVIDER_NAME' needs a model name (MIRA_PROVIDER_MODEL, or answer the wizard prompt); refusing to install routes that cannot resolve. Visit your provider's website to pick a model it currently serves."
        exit 1
    fi
    print_step "Routing all five model_configs at $CONFIG_PROVIDER_NAME..."
    sudo -u postgres psql -d mira_service -v ON_ERROR_STOP=1 -c "UPDATE model_configs SET dialect_name = 'openai', endpoint_url = '$(_sql_escape "$CONFIG_PROVIDER_ENDPOINT")', model = '$(_sql_escape "$CONFIG_PROVIDER_MODEL")', api_key_name = 'subcortical_key' WHERE name IN ('primary', 'fast', 'batch', 'assessment', 'other');"

    # One provider model serves all five routes here, so one read of its limits
    # states both the window the app is told about (written to systemone.env by
    # init_vault below) and the output ceiling every row carries. The app refuses
    # a compaction trigger above `context_window_tokens - primary max_tokens`
    # (config/config.py:validate_compaction_budget), and the seeded ceilings
    # describe the lunaroute default models rather than the provider collected
    # here. A provider whose models list reports no ceiling keeps the seeded
    # value: no install derives a number the endpoint did not state.
    if resolve_context_window /opt/mira/venv/bin/python \
            "$CONFIG_PROVIDER_ENDPOINT" "$CONFIG_PROVIDER_MODEL" "$CONFIG_PROVIDER_KEY"; then
        if [ "$CONTEXT_OUTPUT_RESERVE_TOKENS" -gt 0 ]; then
            print_step "Recording the provider's output ceiling (${CONTEXT_OUTPUT_RESERVE_TOKENS} tokens)..."
            if sudo -u postgres psql -d mira_service -v ON_ERROR_STOP=1 \
                    -c "UPDATE model_configs SET max_tokens = $CONTEXT_OUTPUT_RESERVE_TOKENS;" > /dev/null 2>&1; then
                print_success "Route ceilings updated"
            else
                print_error "Failed to record the provider's output ceiling on the five routes"
                exit 1
            fi
        else
            print_warning "Provider reports no output ceiling; the seeded route ceilings stand"
        fi
    else
        print_warning "Provider limits unreadable (reason above); the app falls back to its own window defaults and the seeded route ceilings stand"
    fi

    # ALTER is unconditional and idempotent: the roles may predate this boot
    # (a resumed first boot), and an existing role is skipped by the guard above.
    print_step "Setting the database password on both roles..."
    sudo -u postgres psql -c "ALTER ROLE mira_admin WITH PASSWORD '$(_sql_escape "$CONFIG_DB_PASSWORD")';"
    sudo -u postgres psql -c "ALTER ROLE mira_dbuser WITH PASSWORD '$(_sql_escape "$CONFIG_DB_PASSWORD")';"

    # Stop PostgreSQL (s6 will manage it from here)
    print_step "Stopping temporary PostgreSQL instance..."
    sudo -u postgres /usr/lib/postgresql/17/bin/pg_ctl -D /var/lib/postgresql/17/main stop

    print_success "PostgreSQL initialized"
}

init_vault() {
    print_header "Initializing HashiCorp Vault"

    # Source vault helper library
    source /opt/mira/app/deploy/lib/vault.sh

    # Ensure vault data directory exists
    mkdir -p /opt/vault/data
    chown -R mira:mira /opt/vault

    # Start Vault temporarily for initialization
    print_step "Starting Vault for initialization..."
    vault server -config=/opt/vault/config/vault.hcl &
    VAULT_PID=$!

    # Wait for Vault to be ready
    local attempts=0
    while ! curl -s http://127.0.0.1:8200/v1/sys/health > /dev/null 2>&1; do
        attempts=$((attempts + 1))
        if [ $attempts -gt 30 ]; then
            print_error "Vault failed to start"
            exit 1
        fi
        sleep 1
    done

    # Initialize Vault (uses lib/vault.sh functions)
    vault_initialize

    # Store secrets in Vault
    print_step "Storing API credentials in Vault..."
    # The schema seeds primary against 'provider_key' and the auxiliary routes
    # against 'subcortical_key', but the container UPDATE above binds all five
    # routes to subcortical_key, so no row can name provider_key. Only
    # subcortical_key is written here. provider_key exists for the bare-metal
    # installer (deploy/postgresql.sh), which keeps primary on the chat-tier
    # credential — not this script. (hn32) anthropic_key is not written: no
    # container route names it, so it would be loaded into memory and never
    # consumed — a mandatory-looking credential with no reader.
    # (40dz) systemone_key is written whenever a token was collected (wizard
    # step or MIRA_SYSTEMONE_API_KEY): the app's injection screen defaults to
    # provider=remote, whose client reads this Vault field, so a screened
    # install without it dies with a KeyError at first sidebar dispatch. No
    # token -> no field: the screen stays off (s6-rc.d/mira/run defaults
    # MIRA_INJECTION_SCREEN_ENABLED=0) and external content stays
    # structurally wrapped — the gate remains fail-closed either way.
    API_KEYS_ARGS=(subcortical_key="$CONFIG_PROVIDER_KEY" kagi_api_key="$CONFIG_KAGI_KEY")
    if [ -n "${CONFIG_SYSTEMONE_API_KEY:-}" ]; then
        API_KEYS_ARGS+=(systemone_key="${CONFIG_SYSTEMONE_API_KEY}")
    fi
    # Global memory store: the bearer token the instance presents to the store.
    # Written only when the operator set it; absent means the store stays disabled.
    if [ -n "${CONFIG_GLOBAL_MEMORY_STORE_TOKEN:-}" ]; then
        API_KEYS_ARGS+=(global_memory_store="${CONFIG_GLOBAL_MEMORY_STORE_TOKEN}")
    fi
    vault kv put secret/mira/api_keys "${API_KEYS_ARGS[@]}"

    # (40dz) /opt/mira/systemone.env is one variable set for every start path:
    # the s6 launcher sources this file and the bare-metal systemd path writes
    # the same names (deploy/finalize.sh). The window pair is written whenever
    # init_postgresql resolved it, whether or not a System One token was
    # collected, because without it the app compacts against ApiConfig's own
    # defaults rather than the provider's real input budget. The screen lines
    # appear only for a collected token: provider=remote matches the Vault field
    # written above, and endpoint/model keep the app defaults.
    {
        if [ -n "${CONTEXT_WINDOW_TOKENS:-}" ]; then
            echo "MIRA_CONTEXT_WINDOW_TOKENS=${CONTEXT_WINDOW_TOKENS}"
            echo "MIRA_COMPACTION_TRIGGER_TOKENS=${COMPACTION_TRIGGER_TOKENS}"
        fi
        if [ -n "${CONFIG_SYSTEMONE_API_KEY:-}" ]; then
            echo "MIRA_INJECTION_SCREEN_ENABLED=1"
            echo "MIRA_SYSTEMONE_PROVIDER=remote"
        fi
        if [ -n "${CONFIG_GLOBAL_MEMORY_STORE_URL:-}" ]; then
            echo "MIRA_GLOBAL_MEMORY_STORE_URL=${CONFIG_GLOBAL_MEMORY_STORE_URL}"
        fi
    } > /opt/mira/systemone.env
    chmod 600 /opt/mira/systemone.env

    # Percent-encode reserved characters so the embedded password forms
    # a valid URL credential (standard URL parsers percent-decode userinfo).
    # Byte-wise percent-encoding of the UTF-8 bytes (python3 is guaranteed
    # in the image); a non-ASCII password must not encode code points.
    DB_PASSWORD_URL_ENC=$(python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._~-"))' "$CONFIG_DB_PASSWORD") || { print_error "Failed to percent-encode the database password (python3 unavailable or failed); aborting before Vault is written"; exit 1; }
    vault kv put secret/mira/database \
        admin_url="postgresql://mira_admin:${DB_PASSWORD_URL_ENC}@localhost:5432/mira_service" \
        service_url="postgresql://mira_dbuser:${DB_PASSWORD_URL_ENC}@localhost:5432/mira_service" \
        username="mira_dbuser" \
        password="$CONFIG_DB_PASSWORD"

    CONFIG_USERDATA_ENCRYPTION_KEY=$(openssl rand -base64 32)
    CONFIG_DIAGNOSTICS_TOKEN=$(openssl rand -base64 32)

    # Optional SMTP relay for multi-user mode: MIRA_SMTP_* set on the
    # container at first boot is persisted to Vault, which is the mail
    # sender's only runtime source — MIRA_SMTP_* is never read at runtime
    # (auth/email_service.py), and init_vault runs only on the first boot,
    # so afterwards the live post-install remedy is a direct `vault kv
    # patch secret/mira/services smtp_host=... smtp_from=...`.
    # Unset everywhere is fine outside MIRA_AUTH_MODE=multi.
    # (tsvt) The SMTP values are assembled as a bash array and passed
    # directly: an eval second parse would retain the built-in quotes and
    # word-split a value on spaces, seeding a mangled relay credential.
    SMTP_ARGS=()
    if [ -n "${MIRA_SMTP_HOST:-}" ]; then
        SMTP_ARGS+=(smtp_host="${MIRA_SMTP_HOST}")
        [ -n "${MIRA_SMTP_PORT:-}" ] && SMTP_ARGS+=(smtp_port="${MIRA_SMTP_PORT}")
        [ -n "${MIRA_SMTP_FROM:-}" ] && SMTP_ARGS+=(smtp_from="${MIRA_SMTP_FROM}")
        [ -n "${MIRA_SMTP_USER:-}" ] && SMTP_ARGS+=(smtp_user="${MIRA_SMTP_USER}")
        [ -n "${MIRA_SMTP_PASSWORD:-}" ] && SMTP_ARGS+=(smtp_password="${MIRA_SMTP_PASSWORD}")
        [ -n "${MIRA_SMTP_STARTTLS:-}" ] && SMTP_ARGS+=(smtp_starttls="${MIRA_SMTP_STARTTLS}")
    fi

    vault kv put secret/mira/services \
        app_url="http://localhost:1993" \
        valkey_url="valkey://localhost:6379" \
        userdata_encryption_key="${CONFIG_USERDATA_ENCRYPTION_KEY}" \
        diagnostics_token="${CONFIG_DIAGNOSTICS_TOKEN}" \
        "${SMTP_ARGS[@]}"

    # Stop Vault (s6 will manage it from here)
    print_step "Stopping temporary Vault instance..."
    kill $VAULT_PID 2>/dev/null || true
    wait $VAULT_PID 2>/dev/null || true

    print_success "Vault initialized and secrets stored"
}

# Main Entrypoint Logic

main() {
    echo ""
    echo -e "${BOLD}${CYAN}"
    echo "╔════════════════════════════════════════╗"
    echo "║   MIRA Docker Container                ║"
    echo "╚════════════════════════════════════════╝"
    echo -e "${RESET}"

    if is_first_boot; then
        print_header "First Boot Detected - Running Setup"

        if has_tty; then
            # Interactive mode - run the full setup wizard
            print_info "Interactive mode detected. Running setup wizard..."
            echo ""
            source /opt/mira/container-setup.sh
        else
            # Non-interactive mode - use environment variables
            print_info "Non-interactive mode. Checking environment variables..."
            check_env_vars
            setup_from_env_vars
        fi

        # Initialize services
        init_postgresql
        init_vault

        print_success "First-boot setup complete!"
        echo ""
    else
        # Reconcile the Vault-keyed first-boot gate with the PostgreSQL
        # provisioning precondition (init_postgresql, which owns initdb, is
        # first-boot-only). Vault surviving while pgdata is empty means the
        # postgres volume was lost or never mounted — provisioning a fresh
        # cluster here would silently discard the previous database, so abort
        # loudly instead of handing an empty dir to the s6 longrun.
        if [ ! -f /var/lib/postgresql/17/main/postgresql.conf ]; then
            print_error "pgdata empty but Vault initialized: /opt/vault/init-keys.txt exists but /var/lib/postgresql/17/main has no cluster."
            print_info "The PostgreSQL data volume is missing or was recreated empty. Re-create the container with the same named volume (-v mira-pgdata:/var/lib/postgresql/17/main) to restore the database; refusing to start with an empty data directory."
            exit 1
        fi
        print_info "Existing configuration found. Starting services..."
    fi

    # User data (userdata.db, artifacts, imagegen outputs) lives under
    # /opt/mira/app/data — the anchor is utils/userdata_manager.py:base_dir
    # (project-root-relative) plus the Path("data/users") call sites in
    # utils/artifact_store.py and cns/services/subcortical.py. Volume
    # mountpoints — named or anonymous — come up root-owned, and the app
    # runs as mira, so fix ownership on every start. This mirrors the
    # /opt/vault ownership handling in init_vault above.
    mkdir -p /opt/mira/app/data /opt/mira/backups
    chown mira:mira /opt/mira/app/data /opt/mira/backups

    # PostgreSQL data may sit on a named volume that comes up root-owned,
    # and postgres runs as the postgres user — fix ownership on every start,
    # not just first boot (mirrors the chown in init_postgresql and the
    # /opt/vault ownership handling in init_vault above).
    chown -R postgres:postgres /var/lib/postgresql

    # Hand off to s6-overlay
    print_header "Starting Services via s6-overlay"
    exec /init
}

main "$@"
