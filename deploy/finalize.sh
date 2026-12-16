# deploy/finalize.sh
# Systemd service, cleanup, and success message
# Source this file - do not execute directly
#
# Requires: lib/output.sh and lib/services.sh sourced first
# Requires: OS, DISTRO, MIRA_USER, MIRA_GROUP, CONFIG_*, STATUS_*, LOUD_MODE variables set

# Validate required variables
: "${OS:?Error: OS must be set}"
: "${MIRA_USER:?Error: MIRA_USER must be set}"

# The context window and live-compaction trigger are facts about the chosen chat
# endpoint, not literals: resolve the window from the endpoint's models list and
# set compaction to 80% of the input budget that window leaves once the model's
# own output reserve is subtracted (deploy/lib/context_window_config.sh). An
# endpoint that does not report the model's window — an air-gapped llama-server,
# an Anthropic-dialect endpoint, any gateway whose list omits the field — falls
# back to the app-side defaults with a warning: the install completes, and
# MIRA's context-overflow remediation handles a window smaller than the value
# assumed.
echo -ne "${DIM}${ARROW}${RESET} Resolving context window... "
if resolve_context_window /opt/mira/app/venv/bin/python3 \
        "${CONFIG_CHAT_ENDPOINT:-}" "${CONFIG_CHAT_MODEL:-}" "${CONFIG_CHAT_API_KEY:-}"; then
    echo -e "${CHECKMARK} ${DIM}${CONTEXT_WINDOW_TOKENS} tokens (${CONTEXT_OUTPUT_RESERVE_TOKENS} reserved for output), ${COMPACTION_TRIGGER_TOKENS} compaction trigger${RESET}"
else
    echo -e "${WARNING}"
    print_warning "No context window reported (reason above); using ${CONTEXT_WINDOW_FALLBACK_TOKENS} tokens with an 80% compaction trigger."
    CONTEXT_WINDOW_TOKENS="$CONTEXT_WINDOW_FALLBACK_TOKENS"
    COMPACTION_TRIGGER_TOKENS=$(( CONTEXT_WINDOW_TOKENS * 8 / 10 ))
fi

# One mechanism for the install-time environment on every start path: the
# systemd unit reads this file via EnvironmentFile, the no-systemd launcher
# (Step 15b) and the container's s6 mira/run source it when present. Non-secret
# values only — the bearer token lives in Vault, never in this file.
echo -ne "${DIM}${ARROW}${RESET} Writing /opt/mira/systemone.env... "
SYSTEMONE_ENV_FILE="/opt/mira/systemone.env"
{
    # The install's timezone choice, explicit on every start path: the app maps
    # MIRA_TIMEZONE → SystemConfig.timezone (config/config_manager.py). It was
    # collected by config.sh and dropped on the floor here — without this line
    # the app silently falls back to host detection and the interview/YAML
    # answer never reaches the installed instance.
    if [ -n "${CONFIG_TIMEZONE:-}" ]; then
        echo "MIRA_TIMEZONE=${CONFIG_TIMEZONE}"
    fi
    # The install's user-name choice, same mechanism: the app maps
    # MIRA_LOCAL_SESSION_FIRST_NAME → SystemConfig.local_session_first_name,
    # which create_local_session uses for the local account's first_name and
    # orientation content. config.sh resolves "" to "Friend" so this always
    # carries a concrete name; an upgraded install that predates the key keeps
    # the app-side "Friend" default (the env var is simply absent).
    if [ -n "${CONFIG_USER_NAME:-}" ]; then
        echo "MIRA_LOCAL_SESSION_FIRST_NAME=${CONFIG_USER_NAME}"
    fi
    # The resolved context window and the compaction trigger derived from its
    # input budget, same mechanism: the app maps
    # MIRA_CONTEXT_WINDOW_TOKENS/MIRA_COMPACTION_TRIGGER_TOKENS
    # onto ApiConfig.context_window_tokens/compaction_trigger_tokens
    # (config/config_manager.py). Always written, fallback included, so the
    # install's window is explicit rather than inherited from field defaults.
    if [ -n "${CONTEXT_WINDOW_TOKENS:-}" ]; then
        echo "MIRA_CONTEXT_WINDOW_TOKENS=${CONTEXT_WINDOW_TOKENS}"
        echo "MIRA_COMPACTION_TRIGGER_TOKENS=${COMPACTION_TRIGGER_TOKENS}"
    fi
    if [ "${CONFIG_INJECTION_SCREEN}" = "yes" ]; then
        echo "MIRA_INJECTION_SCREEN_ENABLED=1"
        echo "MIRA_SYSTEMONE_PROVIDER=${CONFIG_SYSTEMONE_PROVIDER}"
        echo "MIRA_SYSTEMONE_ENDPOINT=${CONFIG_SYSTEMONE_ENDPOINT}"
        echo "MIRA_SYSTEMONE_MODEL=${CONFIG_SYSTEMONE_MODEL}"
    else
        echo "MIRA_INJECTION_SCREEN_ENABLED=0"
    fi
    # The shared memory store's base URL, when the operator runs one. The app
    # maps MIRA_GLOBAL_MEMORY_STORE_URL → SystemConfig.global_memory_store_url;
    # absent means the store is disabled and the local copy is left untouched.
    if [ -n "${MIRA_GLOBAL_MEMORY_STORE_URL:-}" ]; then
        echo "MIRA_GLOBAL_MEMORY_STORE_URL=${MIRA_GLOBAL_MEMORY_STORE_URL}"
    fi
} > "$SYSTEMONE_ENV_FILE"
chmod 600 "$SYSTEMONE_ENV_FILE"
chown "$MIRA_USER:$MIRA_GROUP" "$SYSTEMONE_ENV_FILE" 2>/dev/null || chown "$MIRA_USER" "$SYSTEMONE_ENV_FILE"
echo -e "${CHECKMARK}"

run_with_status "Turning on Valkey's append-only file" enable_valkey_aof

# Seed the config.py reconciliation baseline: the pristine release config.py the
# operator's future edits are measured against. mira update carries operator
# values forward against this baseline (deploy/lib/config_reconcile.py); without
# it the first update falls back to a two-way carry.
if [ -f /opt/mira/app/config/config.py ]; then
    mkdir -p /opt/mira/app/data
    cp /opt/mira/app/config/config.py /opt/mira/app/data/config_release_baseline.py
    chown "$MIRA_USER:$MIRA_GROUP" /opt/mira/app/data/config_release_baseline.py 2>/dev/null \
        || chown "$MIRA_USER" /opt/mira/app/data/config_release_baseline.py 2>/dev/null || true
fi

# Systemd service installation (Linux only, if user opted in)
if [ "${CONFIG_INSTALL_SYSTEMD}" = "yes" ] && [ "$OS" = "linux" ]; then
    print_header "Step 15: Systemd Service Configuration"

    # Extract Vault credentials from files
    echo -ne "${DIM}${ARROW}${RESET} Reading Vault credentials... "
    VAULT_ROLE_ID=$(cat /opt/vault/role-id.txt)
    VAULT_SECRET_ID=$(cat /opt/vault/secret-id.txt)

    if [ -z "$VAULT_ROLE_ID" ] || [ -z "$VAULT_SECRET_ID" ]; then
        echo -e "${ERROR}"
        print_error "Failed to read Vault credentials from /opt/vault/"
        print_info "Skipping systemd service creation"
        CONFIG_INSTALL_SYSTEMD="failed"
        STATUS_MIRA_SERVICE="${ERROR} Configuration failed"
    else
        echo -e "${CHECKMARK}"

        # Create systemd service file
        echo -ne "${DIM}${ARROW}${RESET} Creating systemd service file... "

        # Resolve both dependency unit names by what this host actually ships
        # (lib/services.sh resolvers — one sanctioned mechanism, shared with
        # config.sh's port-stop path). A wrong name in After= misorders the
        # boot, and a wrong name in a Requires= would make systemd refuse to
        # start mira.service outright.
        PG_SERVICE=$(resolve_pg_unit || echo "postgresql.service")
        VALKEY_SERVICE=$(resolve_valkey_unit || echo "valkey.service")

        MIRA_UNIT_TMP="$(mktemp)"
        render_mira_unit "$MIRA_USER" "$MIRA_GROUP" "$VAULT_ROLE_ID" "$VAULT_SECRET_ID" \
            "$PG_SERVICE" "$VALKEY_SERVICE" > "$MIRA_UNIT_TMP"
        install_host_file "$MIRA_UNIT_TMP" "$MIRA_UNIT_PATH" 640
        rm -f "$MIRA_UNIT_TMP"
        echo -e "${CHECKMARK}"

        # Reload systemd and enable service
        run_quiet sudo systemctl daemon-reload

        run_with_status "Enabling MIRA service for auto-start on boot" \
            sudo systemctl enable mira.service

        print_success "Systemd service configured"
        print_info "Service will auto-start on system boot"

        # Start service if user chose to during configuration
        if [ "${CONFIG_START_MIRA_NOW}" = "yes" ]; then
            echo ""
            start_service mira.service systemctl

            # `systemctl is-active` is true for a process the boot gate parked:
            # the power-on self-test parks on a failing dependency (an
            # unreachable embedding endpoint, a database whose migration ledger
            # is stale) while the unit stays "active", so this arm reported
            # "Running" for a server that never bound — observed twice during
            # the 2026-12-08 matrix run. The macOS arm below already polls the
            # health route; this arm does the same, with the same bound.
            echo -ne "${DIM}${ARROW}${RESET} Waiting for MIRA to become healthy... "
            MIRA_HEALTHY=0
            for i in $(seq 1 120); do
                if curl -sf http://127.0.0.1:1993/v1/api/health 2>/dev/null | grep -q '"status":"healthy"'; then
                    MIRA_HEALTHY=1
                    break
                fi
                if [ $((i % 12)) -eq 6 ]; then
                    echo -ne "${DIM}still waiting (waiting $(((120 - i) * 5)) more seconds)${RESET} "
                fi
                sleep 5
            done
            if [ "$MIRA_HEALTHY" = 1 ]; then
                echo -e "${CHECKMARK} ${DIM}(healthy after ~$((i * 5))s)${RESET}"
                print_info "View logs: journalctl -u mira -f"
                STATUS_MIRA_SERVICE="${CHECKMARK} Running"
            else
                echo -e "${ERROR}"
                if sudo systemctl is-active --quiet mira.service; then
                    print_warning "MIRA is running but has not bound its port: the boot self-test parked it. Nothing was started in a broken state, and nothing is lost."
                else
                    print_warning "MIRA did not start"
                fi
                print_info "Check status: systemctl status mira"
                print_info "View logs: sudo journalctl -u mira -n 80"
                STATUS_MIRA_SERVICE="${ERROR} Start failed"
            fi
        else
            print_info "To start later: sudo systemctl start mira"
            print_info "To view logs: journalctl -u mira -f"
            STATUS_MIRA_SERVICE="${DIM}Not started${RESET}"
        fi
    fi
elif [ "$OS" = "macos" ]; then
    # systemd does not exist on macOS, so CONFIG_INSTALL_SYSTEMD is "no" by
    # construction here — reporting that as "user opted out" was false: the
    # operator opted in to launchd, which IS the macOS supervisor (Step 15b2).
    print_header "Step 15: Service Supervision"
    print_info "Supervision is the LaunchAgent installed in the next step"
elif [ "${CONFIG_INSTALL_SYSTEMD}" = "no" ]; then
    print_header "Step 15: Systemd Service Configuration"
    print_info "Skipping systemd service installation (user opted out)"
fi

# Write a launcher that exports Vault env vars before starting MIRA.
# On Linux with systemd these vars are baked into the unit; macOS has no
# equivalent, and a Linux user who declined (or failed) systemd gets no unit
# at all — so both need the launcher. The server itself reads Vault at
# startup (POST gate, preload_secrets) and fails fast without these env vars.
if [ "$OS" = "macos" ] || { [ "$OS" = "linux" ] && [ "${CONFIG_INSTALL_SYSTEMD}" != "yes" ]; }; then
    print_header "Step 15b: MIRA Launcher Script"

    RUN_SH="/opt/mira/app/run.sh"
    echo -ne "${DIM}${ARROW}${RESET} Writing $RUN_SH... "
    # The PATH prefix covers launchd's minimal environment (brew tools, and
    # anything bash_tool shells out to); the bounded seal-status wait covers
    # launchd's lack of agent ordering — the POST gate treats a sealed or
    # unreachable Vault as infrastructure failure, so the launcher waits for
    # Vault to be up AND unsealed before starting the server.
    cat > "$RUN_SH" <<'LAUNCHER'
#!/bin/bash
# MIRA launcher — exports Vault env vars and starts the server.
set -e
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
cd "$(dirname "$0")"
export VAULT_ADDR=http://127.0.0.1:8200
for i in $(seq 1 120); do
    S=$(curl -sf http://127.0.0.1:8200/v1/sys/seal-status 2>/dev/null || true)
    case "$S" in *'"sealed":false'*) break;; esac
    sleep 1
done
export VAULT_ROLE_ID=$(cat /opt/vault/role-id.txt)
export VAULT_SECRET_ID=$(cat /opt/vault/secret-id.txt)
export MIRA_LOG_DIR=/opt/mira/logs
# set -a: sourced assignments must be EXPORTED to reach the server process —
# a plain `.` sets shell variables only, so python never saw
# MIRA_INJECTION_SCREEN_ENABLED=0 and the boot gate parked (observed live on
# macOS; systemd's EnvironmentFile= exports natively, run.sh must too).
if [ -f /opt/mira/systemone.env ]; then
    set -a
    . /opt/mira/systemone.env
    set +a
fi
exec venv/bin/python3 main.py "$@"
LAUNCHER
    chmod +x "$RUN_SH"
    echo -e "${CHECKMARK}"
    print_info "Start MIRA with: $RUN_SH"
fi

# macOS supervision: a per-user LaunchAgent runs run.sh at login and restarts
# it after a failed exit — the platform equivalent of mira.service
# (Restart=on-failure). Written even when start_mira_now is no: agents in
# ~/Library/LaunchAgents load at the next login.
if [ "$OS" = "macos" ]; then
    print_header "Step 15b2: MIRA LaunchAgent"
    echo -ne "${DIM}${ARROW}${RESET} Writing com.mira.app.plist... "
    mkdir -p "$HOME/Library/LaunchAgents" /opt/mira/logs
    cat > "$HOME/Library/LaunchAgents/com.mira.app.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.mira.app</string>
    <key>ProgramArguments</key>
    <array>
        <string>/opt/mira/app/run.sh</string>
    </array>
    <key>WorkingDirectory</key>
    <string>/opt/mira/app</string>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>StandardOutPath</key>
    <string>/opt/mira/logs/mira-launchd.log</string>
    <key>StandardErrorPath</key>
    <string>/opt/mira/logs/mira-launchd.log</string>
</dict>
</plist>
EOF
    echo -e "${CHECKMARK}"
    launchctl bootout "gui/$(id -u)/com.mira.app" 2>/dev/null || true
    if [ "${CONFIG_START_MIRA_NOW}" = "yes" ]; then
        echo -ne "${DIM}${ARROW}${RESET} Starting MIRA (launchd)... "
        # One sanctioned launchd reload path (lib/services.sh) — bootstrap
        # during the bootout teardown above fails with "Bootstrap failed: 5".
        if launchd_reload_agent "$HOME/Library/LaunchAgents/com.mira.app.plist"; then
            echo -e "${CHECKMARK}"
            # The POST gate runs real infrastructure probes before the server
            # binds; on a first boot with a local embedding model this can
            # take minutes — poll generously before calling it failed.
            echo -ne "${DIM}${ARROW}${RESET} Waiting for MIRA to become healthy... "
            MIRA_HEALTHY=0
            for i in $(seq 1 120); do
                if curl -sf http://127.0.0.1:1993/v1/api/health 2>/dev/null | grep -q '"status":"healthy"'; then
                    MIRA_HEALTHY=1
                    break
                fi
                # 30 s silent, then a countdown notice every 60 s until the deadline.
                if [ $((i % 12)) -eq 6 ]; then
                    echo -ne "${DIM}still waiting (waiting $(((120 - i) * 5)) more seconds)${RESET} "
                fi
                sleep 5
            done
            if [ "$MIRA_HEALTHY" = 1 ]; then
                echo -e "${CHECKMARK} ${DIM}(healthy after ~$((i * 5))s)${RESET}"
                STATUS_MIRA_SERVICE="${CHECKMARK} Running"
                print_info "View logs: tail -f /opt/mira/logs/mira-launchd.log"
            else
                echo -e "${ERROR}"
                print_warning "MIRA did not report healthy within 600 s"
                print_info "Check status: launchctl print gui/$(id -u)/com.mira.app"
                print_info "View logs: tail -100 /opt/mira/logs/mira-launchd.log"
                STATUS_MIRA_SERVICE="${ERROR} Start failed"
            fi
        else
            echo -e "${ERROR}"
            print_error "Failed to load the com.mira.app launchd agent"
            STATUS_MIRA_SERVICE="${ERROR} Start failed"
        fi
    else
        print_info "Agent written but not started (start_mira_now: no) — it loads at the next login."
        print_info "Start now: launchctl bootstrap gui/$(id -u) $HOME/Library/LaunchAgents/com.mira.app.plist"
        STATUS_MIRA_SERVICE="${DIM}Not started${RESET}"
    fi
fi

# The `mira` command: the deployed TUI chat client on its own venv
# (python.sh Step 5b), runnable from any directory. The wrapper's content is
# deploy/lib/host_artifacts.sh:render_mira_cli — deploy/update.sh rewrites it
# from the same generator on every update.
print_header "Step 15d: Terminal Chat Command (${MIRA_CLI_PATH})"
echo -ne "${DIM}${ARROW}${RESET} Writing ${MIRA_CLI_PATH}... "
MIRA_CLI_TMP="$(mktemp)"
render_mira_cli > "$MIRA_CLI_TMP"
if install_host_file "$MIRA_CLI_TMP" "$MIRA_CLI_PATH"; then
    echo -e "${CHECKMARK}"
else
    echo -e "${ERROR}"
    print_error "Could not write ${MIRA_CLI_PATH} — the 'mira' command was not installed."
    print_info "Check permissions on $(dirname "$MIRA_CLI_PATH") (it may need sudo mkdir -p) and re-run the installer."
    MIRA_CLI_INSTALLED="no"
fi
rm -f "$MIRA_CLI_TMP"

# Remote access gate: one shared secret required from any non-loopback peer
# (browser, PWA, API client) before MIRA answers. The app reads it from
# Vault (secret/mira/gate) at request time; loopback is never gated. An
# existing secret is kept, never rotated, so re-installs don't strand phones
# that already passed the gate. The token is copied into the recovery record
# below, never printed to stdout.
print_header "Step 15e: Remote Access Gate"
GATE_TOKEN=""
GATE_ENABLED="no"
if [ "${CONFIG_REMOTE_GATE:-no}" = "yes" ]; then
    VAULT_GET_ERR="$(vault kv get secret/mira/gate 2>&1 >/dev/null)"
    if [ $? -eq 0 ]; then
        GATE_TOKEN="$(vault kv get -field=token secret/mira/gate 2>/dev/null || true)"
        GATE_ENABLED="yes"
        print_info "Remote gate already configured (secret/mira/gate) — keeping the existing secret"
        STATUS_REMOTE_GATE="${CHECKMARK} Enabled (existing secret kept)"
    elif printf '%s' "$VAULT_GET_ERR" | grep -qi "No value found"; then
        # Human-typable secret: 4 EFF large-wordlist words (~52 bits),
        # hyphen-separated, so it can be typed on a phone keyboard. A hex
        # token is stronger per character but nobody transcribes it reliably.
        if ! command -v diceware >/dev/null 2>&1; then
            echo -ne "${ARROW} Installing diceware (passphrase generator)... "
            if [ "$OS" = "linux" ]; then
                if command -v apt-get >/dev/null 2>&1; then
                    sudo apt-get install -y diceware >/dev/null 2>&1 || true
                elif command -v dnf >/dev/null 2>&1; then
                    sudo dnf install -y diceware >/dev/null 2>&1 || true
                elif command -v pacman >/dev/null 2>&1; then
                    sudo pacman -S --noconfirm diceware >/dev/null 2>&1 || true
                fi
            elif [ "$OS" = "macos" ] && command -v brew >/dev/null 2>&1; then
                brew install diceware >/dev/null 2>&1 || true
            fi
            if command -v diceware >/dev/null 2>&1; then
                echo -e "${CHECKMARK}"
            else
                echo -e "${CROSS}"
            fi
        fi
        GATE_TOKEN="$(diceware -n 4 --no-caps -d '-' 2>/dev/null || true)"
        if [ -z "$GATE_TOKEN" ]; then
            print_warning "Could not generate a diceware passphrase (install the 'diceware' package) — remote gate NOT enabled"
            print_info "Enable later: vault kv put secret/mira/gate token=\"\$(diceware -n 4 --no-caps -d '-')\", then restart MIRA"
            GATE_TOKEN=""
            STATUS_REMOTE_GATE="${YELLOW}Failed — see above${RESET}"
        elif vault kv put secret/mira/gate token="$GATE_TOKEN" >/dev/null 2>&1; then
            GATE_ENABLED="yes"
            print_success "Remote gate enabled — secret written to Vault (secret/mira/gate)"
            STATUS_REMOTE_GATE="${CHECKMARK} Enabled (secret in the recovery record)"
        else
            print_warning "Could not write secret/mira/gate to Vault — remote gate NOT enabled"
            print_info "Enable later: vault kv put secret/mira/gate token=\"\$(diceware -n 4 --no-caps -d '-')\", then restart MIRA"
            GATE_TOKEN=""
            STATUS_REMOTE_GATE="${YELLOW}Failed — see above${RESET}"
        fi
    else
        print_warning "Could not read secret/mira/gate from Vault (${VAULT_GET_ERR})"
        print_warning "Refusing to overwrite an existing secret — remote gate NOT enabled"
        print_info "Check Vault, then enable: vault kv put secret/mira/gate token=\"\$(diceware -n 4 --no-caps -d '-')\", then restart MIRA"
        STATUS_REMOTE_GATE="${YELLOW}Failed — see above${RESET}"
    fi
else
    print_info "Remote gate skipped. If you ever open MIRA from your phone or another device,"
    print_info "turn it on then — one command and a restart:"
    print_info "  vault kv put secret/mira/gate token=\"\$(diceware -n 4 --no-caps -d '-')\"  &&  sudo systemctl restart mira"
    STATUS_REMOTE_GATE="${DIM}Skipped (off by default)${RESET}"
fi

# Recovery record: the values on this host that nothing can regenerate.
# Deliberately NOT in $HOME: that directory is the one users sync and back up,
# so a plaintext bundle there can leave the machine without anyone deciding it
# should, and it dies with the disk either way. This file is root-owned and the
# installer prints its path, not its contents.
print_header "Step 15c: Recovery Record"

# postgresql.sh resolved this before writing it to Vault; re-read only if this
# shell lost it, so the record never carries a blank where a key should be.
if [ -z "${CONFIG_USERDATA_ENCRYPTION_KEY:-}" ]; then
    CONFIG_USERDATA_ENCRYPTION_KEY="$(vault kv get -field=userdata_encryption_key secret/mira/services 2>/dev/null || true)"
fi
if [ -z "${CONFIG_USERDATA_ENCRYPTION_KEY:-}" ]; then
    print_error "userdata_encryption_key is not readable from Vault; the recovery record cannot be complete"
    CONFIG_USERDATA_ENCRYPTION_KEY="(UNREADABLE — read it from Vault: vault kv get -field=userdata_encryption_key secret/mira/services)"
fi

CRED_FILE=/opt/mira/recovery.txt

_cred_write_failed=false

# install -m 600 first: a redirect into a pre-existing world-readable file keeps
# that mode until the chmod at the end, and the umask on this host is not ours
# to assume. A failure here is not fatal by itself; the redirect below reports it.
install -m 600 /dev/null "$CRED_FILE" 2>/dev/null || true

if ! cat > "$CRED_FILE" <<CREDS
================================================================================
  MIRA recovery record — written once, at install
================================================================================

Copy this file somewhere OFF this host (a password manager entry, or a printed
page). It does not survive this disk, and nothing here can be recovered from the
host once the host is gone.

================================================================================

userdata_encryption_key:
  ${CONFIG_USERDATA_ENCRYPTION_KEY}

  THE ONE VALUE WITH NO RECOVERY PATH. It seals every encrypted__ column in the
  per-user SQLite stores (utils/userdata_manager.py). Rotating it, or losing it
  while the stores survive, makes that data permanently unreadable.

Database password (mira_admin / mira_dbuser):
  ${CONFIG_DB_PASSWORD}

  Regenerable only by re-running the installer, which re-ALTERs both roles.
  Local access for tools and agents: /opt/mira/db-credentials.env (mode 0640,
  readable by the MIRA account, carries the service role only).

Vault unseal key and initial root token:
  /opt/vault/init-keys.txt (root only, 0600)

  Kept there because the unseal service reads it on every boot. Copy it
  off-host too: without the unseal key /opt/vault cannot be reopened, and
  without the root token its contents cannot be read.

================================================================================

API keys, stored in Vault at secret/mira/api_keys:

  anthropic_key:        ${CONFIG_ANTHROPIC_KEY}
CREDS
then
    _cred_write_failed=true
fi

if [ "$_cred_write_failed" = false ]; then
    if [ "$CONFIG_OFFLINE_MODE" != "yes" ]; then
        cat >> "$CRED_FILE" <<CREDS
  provider_key:         ${CONFIG_CHAT_API_KEY:-N/A}
  subcortical_key:      ${CONFIG_SUBCORTICAL_API_KEY}
  kagi_api_key:         ${CONFIG_KAGI_KEY:-N/A}
CREDS
        if [ "$CONFIG_INJECTION_SCREEN" = "yes" ] && [ "$CONFIG_SYSTEMONE_PROVIDER" = "remote" ]; then
            cat >> "$CRED_FILE" <<CREDS
  systemone_key:        ${CONFIG_SYSTEMONE_API_KEY}
CREDS
        fi
    else
        cat >> "$CRED_FILE" <<CREDS
  (Offline/local mode — no external API keys configured)
CREDS
    fi

    if [ -n "$GATE_TOKEN" ]; then
        cat >> "$CRED_FILE" <<CREDS

Remote Access Gate secret: ${GATE_TOKEN}
  Required from any browser or API client connecting from OUTSIDE this
  machine (e.g. your phone over Tailscale). Local access is unaffected.
  Rotate:  vault kv put secret/mira/gate token="\$(diceware -n 4 --no-caps -d '-')"  (then restart MIRA)
  Disable: vault kv delete secret/mira/gate  (then restart MIRA)
CREDS
    fi

    cat >> "$CRED_FILE" <<'CREDS'

================================================================================
  The API keys above are recoverable from your provider consoles.
  The encryption key and the Vault material are not recoverable from anywhere.
================================================================================
CREDS

    chmod 600 "$CRED_FILE"
    # Root-owned, because the file exists for recovery and only the operator
    # (who has sudo) needs it. The installer runs as the operator, so the chown
    # goes through sudo; without it the file stays 0600 and the operator still
    # owns it, which is the honest degradation rather than a silent 0644.
    sudo -n chown root:root "$CRED_FILE" 2>/dev/null || \
        print_warning "Could not transfer $CRED_FILE to root; it stays 0600 and owned by $(id -un)"

    print_success "Recovery record written to: $CRED_FILE (root only)"
    echo ""
    print_warning "Copy it OFF this host — a password manager entry or a printed page."
    print_info "  Read it:  sudo cat $CRED_FILE"
    print_info "  It does not survive this disk, and nothing in it can be rebuilt later:"
    print_info "  the encryption key seals data that stays unreadable without it."
else
    print_error "Failed to write the recovery record to $CRED_FILE"
    print_info "Retrieve the values now with your root token:"
    print_info "  vault kv get secret/mira/api_keys"
    print_info "  vault kv get -field=userdata_encryption_key secret/mira/services"
fi
echo ""

# Phone access over Tailscale (optional): install Tailscale, sign this
# machine into the user's tailnet, and serve MIRA at
# https://<host>.<tailnet>.ts.net with the gate in front. The login step is
# interactive — `tailscale up` prints a link the user opens on any device.
# Any failure prints manual steps and never fails the install.
TS_URL=""
if [ "${CONFIG_TAILSCALE:-no}" = "yes" ]; then
    print_header "Step 15f: Phone Access (Tailscale)"

    if [ "${GATE_ENABLED:-no}" != "yes" ]; then
        print_warning "Remote gate is not enabled — refusing to expose MIRA to the tailnet."
        print_info "Fix the gate problem above (or enable it: vault kv put secret/mira/gate token=\"$(diceware -n 4 --no-caps -d '-')\", then restart MIRA),"
        print_info "then finish phone access with: sudo tailscale up && sudo tailscale serve --bg 1993"
    else
        if ! command -v tailscale >/dev/null 2>&1; then
            echo -ne "${ARROW} Installing Tailscale... "
            TS_INSTALL_OK="no"
            if [ "$OS" = "linux" ]; then
                if curl -fsSL https://tailscale.com/install.sh -o /tmp/tailscale-install.sh && sh /tmp/tailscale-install.sh >/dev/null 2>&1; then
                    TS_INSTALL_OK="yes"
                fi
            elif [ "$OS" = "macos" ]; then
                if command -v brew >/dev/null 2>&1 && brew install --cask tailscale >/dev/null 2>&1; then
                    TS_INSTALL_OK="yes"
                fi
            fi
            if [ "$TS_INSTALL_OK" = "yes" ] && command -v tailscale >/dev/null 2>&1; then
                echo -e "${CHECKMARK}"
            else
                echo -e "${CROSS}"
                if [ "$OS" = "macos" ]; then
                    print_warning "Install the Tailscale app from https://tailscale.com/download, open it once, then run: /Applications/Tailscale.app/Contents/MacOS/Tailscale up && /Applications/Tailscale.app/Contents/MacOS/Tailscale serve --bg 1993"
                else
                    print_warning "Tailscale install failed — see https://tailscale.com/download, then run: sudo tailscale up && sudo tailscale serve --bg 1993"
                fi
            fi
        else
            print_info "Tailscale already installed ($(tailscale version 2>/dev/null | head -1))"
        fi

        if command -v tailscale >/dev/null 2>&1; then
            TS_SUDO=""
            [ "$OS" = "linux" ] && TS_SUDO="sudo"
            if [ "$OS" = "linux" ]; then
                sudo systemctl enable --now tailscaled >/dev/null 2>&1 || true
            fi
            if tailscale status --json 2>/dev/null | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("BackendState") == "Running" else 1)' 2>/dev/null; then
                print_info "Tailscale is already signed in."
            else
                echo ""
                echo -e "${BOLD}Open the link below in any browser and log in to your Tailscale account.${RESET}"
                echo -e "${DIM}The install waits here until you finish (5 minute limit).${RESET}"
                if ! $TS_SUDO tailscale up --timeout=5m; then
                    print_warning "Tailscale login did not complete — finish later with: ${TS_SUDO:+$TS_SUDO }tailscale up"
                fi
            fi
            SERVE_STATUS="$($TS_SUDO tailscale serve status 2>/dev/null || true)"
            if [ -n "$SERVE_STATUS" ] && ! printf '%s' "$SERVE_STATUS" | grep -q '1993'; then
                print_warning "tailscale serve already has a config that does not point at MIRA (1993) — leaving it alone."
                print_info "To serve MIRA instead, run: ${TS_SUDO:+$TS_SUDO }tailscale serve --bg 1993"
            elif $TS_SUDO tailscale serve --bg 1993; then
                TS_URL="$(tailscale status --json 2>/dev/null | python3 -c 'import json,sys; print("https://" + json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))' 2>/dev/null || true)"
                if [ -n "$TS_URL" ]; then
                    CODE="$(curl -s -o /dev/null -w '%{http_code}' -m 10 -H 'Accept: text/html' "$TS_URL/" || true)"
                    case "$CODE" in
                        401|303|302)
                            print_success "MIRA is served at ${TS_URL} (tailnet only), gate verified (HTTP ${CODE} without a cookie)"
                            ;;
                        000)
                            print_warning "MIRA is served at ${TS_URL} but could not be reached to verify the gate — check that MIRA is running."
                            ;;
                        *)
                            print_warning "GATE NOT ENGAGED at ${TS_URL} (HTTP ${CODE} without a cookie) — disabling tailscale serve to avoid exposing MIRA"
                            $TS_SUDO tailscale serve --https=443 off >/dev/null 2>&1 || true
                            print_info "Restart MIRA (sudo systemctl restart mira), then re-run: ${TS_SUDO:+$TS_SUDO }tailscale serve --bg 1993"
                            TS_URL=""
                            ;;
                    esac
                else
                    print_success "tailscale serve configured for port 1993"
                fi
            else
                print_warning "Could not configure 'tailscale serve' — run: ${TS_SUDO:+$TS_SUDO }tailscale serve --bg 1993"
                print_info "If the URL does not load, open the enable-HTTPS link tailscale prints, then re-run that command."
            fi
        fi
    fi
fi

print_header "Step 16: Cleanup"

if [ "$LOUD_MODE" = true ]; then
    print_step "Flushing pip cache..."
    /opt/mira/app/venv/bin/pip3 cache purge 2>/dev/null || print_info "pip cache purge skipped (cache may be empty)"
else
    run_with_status "Flushing pip cache" \
        /opt/mira/app/venv/bin/pip3 cache purge 2>/dev/null || true
fi

if [ "$OS" = "linux" ]; then
    run_quiet rm -f /tmp/vault_1.18.3_linux_*.zip
    run_quiet rm -f /tmp/vault
fi

print_success "Cleanup complete"

echo ""
echo ""
echo -e "${BOLD}${CYAN}"
echo "╔════════════════════════════════════════╗"
echo "║       Deployment Complete! 🎉          ║"
echo "╚════════════════════════════════════════╝"
echo -e "${RESET}"
echo ""

print_success "MIRA installed to: /opt/mira/app"
print_success "All temporary files cleaned up"

echo ""
echo -e "${BOLD}${BLUE}Important Files${RESET} ${DIM}(/opt/vault/)${RESET}"
print_info "init-keys.txt (Vault unseal key and root token)"
print_info "role-id.txt (AppRole role ID)"
print_info "secret-id.txt (AppRole secret ID)"
echo ""
if [ "$CONFIG_OFFLINE_MODE" = "yes" ]; then
    echo -e "${BOLD}${BLUE}LLM Provider${RESET}"
    echo -e "  Provider:     ${CYAN}Local llama-server${RESET}"
    if [ "$CONFIG_LOCAL_MODEL_CHOICE" = "auto" ]; then
        echo -e "  Main Model:   ${CYAN}${CONFIG_LLAMA_MAIN_MODEL:-configure per docs/OFFLINE_MODELS.md}${RESET} ${DIM}(port 3090)${RESET}"
        echo -e "  Small Model:  ${CYAN}${CONFIG_LLAMA_SMALL_MODEL:-configure per docs/OFFLINE_MODELS.md}${RESET} ${DIM}(port 3092)${RESET}"
        echo -e "  VRAM Target:  ${DIM}~48GB across two cards${RESET}"
        echo ""
        print_info "Before first MIRA startup, download models & start servers:"
        print_info "  docs/OFFLINE_MODELS.md"
        print_info ""
        print_info "Models stored at: /opt/mira/models/"
        print_info "Server logs at:   /opt/mira/logs/llama-{main,small}.log"
        print_info "Health check:     curl http://localhost:3090/health"
    else
        echo -e "  Mode:         ${CYAN}Custom (bring your own GGUF)${RESET}"
        echo -e "  Main Model:   ${CYAN}${CONFIG_LLAMA_MAIN_MODEL:-configure per docs/OFFLINE_MODELS.md}${RESET} ${DIM}(port 3090)${RESET}"
        echo -e "  Small Model:  ${CYAN}${CONFIG_LLAMA_SMALL_MODEL:-configure per docs/OFFLINE_MODELS.md}${RESET} ${DIM}(port 3092)${RESET}"
        echo ""
        print_info "Place your GGUF files in /opt/mira/models/ and configure llama-server manually."
    fi
    echo -e "  Inj. Screen:  ${STATUS_SYSTEMONE}"
else
    echo -e "${BOLD}${BLUE}Provider Configuration${RESET}"
    echo -e "  Chat Provider:   ${STATUS_CHAT_PROVIDER}"
    echo -e "  Chat Model:      ${CYAN}${CONFIG_CHAT_MODEL}${RESET}"
    echo -e "  Chat Key:        ${STATUS_CHAT_KEY}"
    echo -e "  Subcortical:     ${STATUS_SUBCORTICAL}"
    echo -e "  Subcortical Mdl: ${CYAN}${CONFIG_SUBCORTICAL_MODEL}${RESET}"
    echo -e "  Subcortical Key: ${STATUS_SUBCORTICAL_KEY}"
    echo -e "  Kagi:            ${STATUS_KAGI}"
    echo -e "  Embeddings:      ${STATUS_EMBEDDINGS}"
    echo -e "  Injection Scr:   ${STATUS_SYSTEMONE}"

    if [ "${CONFIG_CHAT_API_KEY}" = "PLACEHOLDER_SET_THIS_LATER" ] || [ "${CONFIG_CHAT_API_KEY}" = "PLACEHOLDER_NOT_CONFIGURED" ] || [ "${CONFIG_SUBCORTICAL_API_KEY}" = "PLACEHOLDER_SET_THIS_LATER" ]; then
        echo ""
        print_warning "Required API keys not configured!"
        print_info "MIRA will not work until you set the missing API keys."
        print_info "To configure later, use Vault CLI:"
        echo -e "${DIM}    export VAULT_ADDR='http://127.0.0.1:8200'${RESET}"
        echo -e "${DIM}    vault login <root-token-from-init-keys.txt>${RESET}"
        echo -e "${DIM}    vault kv put secret/mira/api_keys \\${RESET}"
        echo -e "${DIM}      anthropic_key=\"sk-ant-your-key\" \\${RESET}"
        echo -e "${DIM}      subcortical_key=\"your-lunaroute-key\" \\${RESET}"
        echo -e "${DIM}      provider_key=\"your-chat-provider-key\" \\${RESET}"
        echo -e "${DIM}      kagi_api_key=\"your-kagi-key\"${RESET}"
    fi
fi

echo ""
echo -e "${BOLD}${BLUE}Services Running${RESET}"
if [ "$OS" = "linux" ]; then
    print_info "Valkey: localhost:6379"
    print_info "Vault: http://localhost:8200 (systemd service)"
    print_info "PostgreSQL: localhost:5432 (systemd service)"
    if [ "${CONFIG_INSTALL_SYSTEMD}" = "yes" ]; then
        print_info "MIRA: http://localhost:1993 (systemd service - ${STATUS_MIRA_SERVICE})"
    fi
elif [ "$OS" = "macos" ]; then
    print_info "Valkey: localhost:6379 (brew services)"
    print_info "Vault: http://localhost:8200 (launchd agent com.mira.vault)"
    print_info "PostgreSQL: localhost:5432 (brew services)"
    print_info "MIRA: http://localhost:1993 (launchd agent com.mira.app - ${STATUS_MIRA_SERVICE})"
fi

echo ""
echo -e "${BOLD}${GREEN}Next Steps${RESET}"
if [ "${MIRA_CLI_INSTALLED:-yes}" = "yes" ]; then
    echo -e "  ${CYAN}→${RESET} Chat from any terminal: ${BOLD}mira${RESET} (first run auto-configures the local install)"
else
    echo -e "  ${CYAN}→${RESET} The ${BOLD}mira${RESET} command was not installed (see Step 15d above); the web UI works regardless."
fi
if [ "${CONFIG_INSTALL_SYSTEMD}" = "yes" ] && [ "$OS" = "linux" ]; then
    if [[ "${STATUS_MIRA_SERVICE}" == *"Running"* ]]; then
        echo -e "  ${CYAN}→${RESET} MIRA is running at: ${BOLD}http://localhost:1993${RESET}"
        echo -e "  ${CYAN}→${RESET} Open the web UI: ${BOLD}http://localhost:1993/${RESET}"
        echo -e "  ${CYAN}→${RESET} Check status: ${BOLD}systemctl status mira${RESET}"
        echo -e "  ${CYAN}→${RESET} View logs: ${BOLD}journalctl -u mira -f${RESET}"
        echo -e "  ${CYAN}→${RESET} Stop MIRA: ${BOLD}sudo systemctl stop mira${RESET}"
    elif [[ "${STATUS_MIRA_SERVICE}" == *"failed"* ]]; then
        echo -e "  ${CYAN}→${RESET} Check logs: ${BOLD}journalctl -u mira -n 50${RESET}"
        echo -e "  ${CYAN}→${RESET} Check status: ${BOLD}systemctl status mira${RESET}"
        echo -e "  ${CYAN}→${RESET} Try starting: ${BOLD}sudo systemctl start mira${RESET}"
    else
        echo -e "  ${CYAN}→${RESET} Start MIRA: ${BOLD}sudo systemctl start mira${RESET}"
        echo -e "  ${CYAN}→${RESET} Open the web UI: ${BOLD}http://localhost:1993/${RESET}"
        echo -e "  ${CYAN}→${RESET} View logs: ${BOLD}journalctl -u mira -f${RESET}"
    fi
    echo ""
    print_info "MIRA will auto-start on system boot (systemd enabled)"
else
    if [ "$OS" = "linux" ]; then
        # No systemd unit exists (user opted out or install failed), so the
        # Step 15b launcher written above is the start path.
        echo -e "  ${CYAN}→${RESET} Start MIRA: ${BOLD}/opt/mira/app/run.sh${RESET}"
        echo -e "  ${CYAN}→${RESET} Open the web UI: ${BOLD}http://localhost:1993/${RESET}"
        echo -e "  ${CYAN}→${RESET} After a reboot, unseal Vault first: ${BOLD}sudo /usr/local/sbin/mira-unseal.sh${RESET}"
    else
        echo -e "  ${CYAN}→${RESET} MIRA runs as a LaunchAgent: ${BOLD}com.mira.app${RESET} (starts at login)"
        echo -e "  ${CYAN}→${RESET} Open the web UI: ${BOLD}http://localhost:1993/${RESET}"
        echo -e "  ${CYAN}→${RESET} Status: ${BOLD}launchctl print gui/$(id -u)/com.mira.app${RESET}"
        echo -e "  ${CYAN}→${RESET} Logs: ${BOLD}tail -f /opt/mira/logs/mira-launchd.log${RESET}"
        echo -e "  ${CYAN}→${RESET} Stop: ${BOLD}launchctl bootout gui/$(id -u)/com.mira.app${RESET}"
    fi
fi

if [ "${CONFIG_REMOTE_GATE:-no}" = "yes" ]; then
    echo ""
    echo -e "${BOLD}${BLUE}Remote Access${RESET}"
    if [ "${GATE_ENABLED:-no}" = "yes" ]; then
        print_info "The remote gate is ON: anything outside this machine needs the gate secret."
        if [ "${_cred_write_failed:-false}" = "true" ]; then
            print_info "The secret is in Vault (secret/mira/gate) — the recovery record could not be written."
        else
            print_info "The secret is in ${CRED_FILE} and in Vault (secret/mira/gate)."
        fi
    else
        print_warning "The remote gate is NOT enabled — see the errors above."
        print_info "Fix it with: vault kv put secret/mira/gate token=\"\$(diceware -n 4 --no-caps -d '-')\", then restart MIRA"
    fi
    if [ "${CONFIG_TAILSCALE:-no}" = "yes" ]; then
        if [ -n "${TS_URL:-}" ]; then
            print_info "Phone access is set up. On your phone:"
            print_info "  1. Install the Tailscale app and sign in with the same account"
            print_info "  2. Open ${TS_URL}"
            print_info "  3. Enter the gate secret once when asked"
        else
            print_info "Phone access was not finished — see the messages above."
            print_info "To finish later: sudo tailscale up && sudo tailscale serve --bg 1993"
        fi
    else
        print_info "Reach MIRA from another device (e.g. a phone) over Tailscale:"
        print_info "  1. Install Tailscale on this machine and the other device, same account"
        print_info "  2. sudo tailscale up && sudo tailscale serve --bg 1993"
        print_info "  3. Open https://<machine>.<tailnet>.ts.net and enter the gate secret once"
    fi
    print_info "Disable: vault kv delete secret/mira/gate, then restart MIRA"
fi

# Harden /opt/vault/ permissions — restrict to MIRA_USER only
if [ "$OS" = "linux" ]; then
    sudo chmod 700 /opt/vault
    sudo find /opt/vault -type f -exec chmod 600 {} \;
    sudo find /opt/vault -type d -exec chmod 700 {} \;
elif [ "$OS" = "macos" ]; then
    chmod 700 /opt/vault
    find /opt/vault -type f -exec chmod 600 {} \;
    find /opt/vault -type d -exec chmod 700 {} \;
    chmod 700 /opt/vault/unseal.sh 2>/dev/null || true
fi

if [ "$OS" = "macos" ]; then
    echo ""
    echo -e "${BOLD}${YELLOW}macOS Notes${RESET}"
    print_info "Supervision is via per-user LaunchAgents (start at login, restart on failure):"
    print_info "  com.mira.vault        — Vault server"
    print_info "  com.mira.vault.unseal — auto-unseal at login (bounded wait)"
    print_info "  com.mira.app          — MIRA via /opt/mira/app/run.sh"
    print_info "Inspect one: launchctl print gui/$(id -u)/<label>"
    print_info "Stop one:    launchctl bootout gui/$(id -u)/<label>"
    print_info "PostgreSQL and Valkey are managed by brew services"
fi

# Degraded-mode banner: subcortical runs on every user turn for entity
# extraction / passage filtering / query expansion. Without a key, those calls
# silently no-op, which looks like working MIRA until a user wonders why
# recall is poor. Announce the state loudly at the end so it can't be missed.
if [ "${CONFIG_SUBCORTICAL_API_KEY}" = "PLACEHOLDER_SET_THIS_LATER" ]; then
    echo ""
    echo -e "${BOLD}${YELLOW}╔════════════════════════════════════════════════════════╗${RESET}"
    echo -e "${BOLD}${YELLOW}║  MIRA installed, but running in DEGRADED MODE          ║${RESET}"
    echo -e "${BOLD}${YELLOW}╚════════════════════════════════════════════════════════╝${RESET}"
    print_warning "No subcortical API key was configured."
    print_info "Entity extraction, passage filtering, and query expansion"
    print_info "will silently no-op on every conversation turn — memory"
    print_info "retrieval will be noticeably less accurate."
    echo ""
    print_info "To enable, store your subcortical provider key in Vault (default: lunaroute):"
    echo -e "${DIM}    export VAULT_ADDR='http://127.0.0.1:8200'${RESET}"
    echo -e "${DIM}    vault login \$(grep 'Initial Root Token' /opt/vault/init-keys.txt | awk '{print \$NF}')${RESET}"
    echo -e "${DIM}    vault kv patch secret/mira/api_keys subcortical_key=\"your-lunaroute-key\"${RESET}"
    echo ""
    print_info "Then restart MIRA to pick up the new key."
fi

# A renamed-aside database: this install runs against a fresh, empty
# mira_service, so say where the old data went and how to bring it forward.
if [ "${MIRA_DATA_CARRIED:-}" = "yes" ]; then
    echo ""
    echo -e "${BOLD}${GREEN}Your data was carried forward${RESET}"
    print_info "This install runs on your existing database, upgraded in place —"
    print_info "your messages, memories, and settings are here, and a backup taken before"
    print_info "the upgrade is in /opt/mira/backups."
elif [ -n "${MIRA_PREVIOUS_DB:-}" ]; then
    echo ""
    echo -e "${BOLD}${YELLOW}Your previous database was kept as ${MIRA_PREVIOUS_DB}${RESET}"
    print_info "This install runs against a new, empty mira_service — nothing was deleted."
    print_info "To bring your data forward, follow:"
    echo -e "${DIM}    /opt/mira/app/deploy/HOW_TO_MIGRATE_OLD_INSTALLS.txt${RESET}"
fi

# Vault entries copied aside: the app reads only the primary secret/mira/*
# paths, so name the backups — the operator's previous credentials are
# recoverable there verbatim.
if [ "${#MIRA_VAULT_BACKUPS[@]}" -gt 0 ]; then
    echo ""
    echo -e "${BOLD}${YELLOW}Your previous Vault credentials were kept, not overwritten${RESET}"
    for backup in "${MIRA_VAULT_BACKUPS[@]}"; do
        print_info "  vault kv get ${backup}"
    done
    print_info "The running MIRA instance reads the primary secret/mira/* paths."
fi

echo ""
