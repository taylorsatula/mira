# deploy/lib/services.sh
# Host mechanics whose implementation differs per platform and per service
# manager: port probing, bounded command runs, file hashing, sudo elevation,
# launchd reloads, PostgreSQL server/unit and Valkey unit resolution, service
# start/stop, pip installs, and the models-list prefill.
# Source this file - do not execute directly
#
# Requires: lib/output.sh sourced first
# Requires: OS variable set for db/db_user checks
#
# Each platform-varying operation has exactly one entry point here rather than
# a per-caller reimplementation, because the obvious cheap spelling gets the
# wrong answer on some supported host: lsof alone misses stock Debian/Fedora
# images (only ss is guaranteed), a bare `timeout` does not exist on macOS, a
# bare `pg_dump` is missing or older than the server (the macOS keg is not on
# PATH; a Debian host can carry several majors), and a distro-named systemd
# unit misorders the boot on any host that spells it differently. A caller
# that hand-rolls its own probe reintroduces exactly those failures.
#
# acquire_sudo, ensure_sudo, and require_pg_floor exit 1 instead of returning
# nonzero: an install that cannot elevate, or cannot find a PostgreSQL server
# above the floor, has no remaining useful step, and a nonzero return would
# let the phase continue under `set -e` without failing it.

# Port occupancy probe — the single sanctioned mechanism for every caller.
# Tool ladder: lsof → ss → netstat. lsof is guaranteed on macOS; ss (iproute2)
# is guaranteed on every supported Linux target; netstat is the legacy rung.
# A clean minimal system may have only ss — probing with lsof alone made the
# pre-package-install port check fail on stock Debian/Fedora images.
# Returns: 0 = occupied, 1 = free, 2 = indeterminate (no probe tool at all;
# callers must fail loud, never treat 2 as free).
# Usage: port_probe_status PORT
port_probe_status() {
    local port="$1"
    if command -v lsof &> /dev/null; then
        lsof -Pi ":$port" -sTCP:LISTEN -t &> /dev/null && return 0 || return 1
    elif command -v ss &> /dev/null; then
        ss -ltn "sport = :$port" | tail -n +2 | grep -q . && return 0 || return 1
    elif command -v netstat &> /dev/null; then
        # Portable form: GNU renders :PORT, BSD/macOS renders .PORT; -ltn is
        # GNU-only, so parse the generic listing and require a LISTEN row.
        netstat -an | grep -i listen | grep -qE "[:.]$port( |\$)" && return 0 || return 1
    fi
    return 2
}

# Runs a command with a wall-clock bound: coreutils `timeout` where it exists
# (Linux), a background watcher otherwise (stock macOS ships no `timeout`).
# Returns the command's status; a bound that fires returns nonzero.
# Usage: run_bounded SECONDS CMD [ARGS...]
run_bounded() {
    local secs="$1"
    shift
    if command -v timeout > /dev/null 2>&1; then
        timeout -k 5 "$secs" "$@"
        return $?
    fi
    "$@" &
    local pid=$!
    # The watcher's stdio goes to /dev/null so a caller capturing output with
    # $(...) does not wait on the watcher's sleep. TERM first, KILL after a
    # grace period: a child that ignores TERM must not outlive the bound.
    ( sleep "$secs"; kill -TERM "$pid" 2>/dev/null; sleep 5; kill -KILL "$pid" 2>/dev/null ) > /dev/null 2>&1 &
    local watcher=$!
    local rc=0
    wait "$pid" || rc=$?
    kill "$watcher" 2>/dev/null || true
    wait "$watcher" 2>/dev/null || true
    return "$rc"
}

# Prints the lowercase hex SHA-256 of a file: sha256sum on Linux, shasum on
# macOS (each ships only one of them). Read from stdin so a path holding a
# backslash or newline cannot change the output format.
# Usage: file_sha256 FILE
file_sha256() {
    if command -v sha256sum > /dev/null 2>&1; then
        sha256sum < "$1" | awk '{print $1}'
    else
        shasum -a 256 < "$1" | awk '{print $1}'
    fi
}

# Capture sudo elevation ONCE, at install start, and make every later sudo call
# silent. Homebrew clears the sudo credential timestamp on every touchpoint
# (observed live on brew 7.0.7: `sudo -n true` fails immediately after any brew
# command), so a deploy that interleaves brew and sudo — every macOS install —
# re-prompts at its next sudo unless the password is held for re-priming.
#
# Mechanism: the password is read once and handed to sudo through a private
# SUDO_ASKPASS helper (a 0700 temp dir, 0600 file, removed on exit — never an
# env var, never re-read from the tty), and the `sudo()` shell function wraps
# every later call with -A so a cleared ticket is re-primed with no prompt.
# `sudo -k` first drops any cached ticket so the probe answers "is this account
# NOPASSWD?" rather than "is a ticket still valid?". Idempotent: MIRA_SUDO_READY
# short-circuits a second call.
# Usage: acquire_sudo ["<why-line>" "<password-line>"] — the prompt pair is
# caller-supplied so non-installer callers (the updater) name what their
# elevation actually unlocks; it defaults to the installer's own pair, so the
# installer's call sites pass no arguments and keep their wording.
acquire_sudo() {
    [ "${MIRA_SUDO_READY:-}" = "yes" ] && return 0

    local why="This installer needs sudo for system packages."
    local note="Enter your password once — the rest of the install runs unattended."
    [ "$#" -ge 2 ] && { why="$1"; note="$2"; }

    sudo -k 2>/dev/null || true
    if sudo -n true 2>/dev/null; then
        MIRA_SUDO_READY="yes"
        return 0
    fi

    if [ ! -t 0 ]; then
        print_error "sudo requires a password but this session has no terminal."
        print_info "Run the installer from a terminal, or configure passwordless sudo"
        print_info "for this account for unattended/CI installs."
        exit 1
    fi

    echo ""
    print_info "$why"
    print_info "$note"
    echo ""

    local pass="" attempts=0 primed="no"
    while [ "$attempts" -lt 3 ]; do
        pass=""
        read -r -s -p "$(echo -e ${CYAN}Password${RESET}) (sudo): " pass || { echo ""; break; }
        echo ""
        if printf '%s\n' "$pass" | sudo -S -v > /dev/null 2>&1; then
            primed="yes"
            break
        fi
        attempts=$((attempts + 1))
        [ "$attempts" -lt 3 ] && print_warning "Incorrect password, try again."
    done
    if [ "$primed" != "yes" ]; then
        print_error "sudo authentication failed."
        exit 1
    fi

    MIRA_SUDO_DIR="$(mktemp -d "${TMPDIR:-/tmp}/mira-sudo.XXXXXX")"
    chmod 700 "$MIRA_SUDO_DIR"
    printf '%s\n' "$pass" > "$MIRA_SUDO_DIR/pass"
    chmod 600 "$MIRA_SUDO_DIR/pass"
    printf '#!/bin/sh\ncat %s\n' "$MIRA_SUDO_DIR/pass" > "$MIRA_SUDO_DIR/askpass"
    chmod 700 "$MIRA_SUDO_DIR/askpass"
    export SUDO_ASKPASS="$MIRA_SUDO_DIR/askpass"
    pass=""

    # -A routes a cleared ticket through askpass; -n calls keep their "never
    # prompt" meaning (sudo does not consult askpass under -n).
    sudo() { command sudo -A "$@"; }
    export -f sudo

    trap 'rm -rf "${MIRA_SUDO_DIR:-}"' EXIT
    MIRA_SUDO_READY="yes"
}

# Re-establish the sudo credential timestamp after a Homebrew touchpoint
# cleared it. Silent when acquire_sudo captured the password (the -A wrapper
# re-primes through askpass); falls back to a terminal prompt when it did not.
ensure_sudo() {
    if sudo -n true 2>/dev/null; then
        return 0
    fi
    if sudo -v > /dev/null 2>&1; then
        return 0
    fi
    if [ -t 0 ]; then
        print_warning "Re-authenticating sudo (Homebrew clears the credential timestamp)..."
        if sudo -v; then
            return 0
        fi
    fi
    print_error "sudo credentials were lost (Homebrew clears the ticket) and could not be re-established."
    print_info "Re-run from a terminal, or configure passwordless sudo for unattended installs."
    exit 1
}

# Generate a random database password for an install that did not set one.
# Hex only, so the value needs no URL-encoding and carries no shell or SQL
# metacharacter. Fails loudly: an install that silently kept a known default
# password would hand localhost TCP a publicly documented credential.
# Usage: generate_db_password  (echoes 48 hex characters)
generate_db_password() {
    if command -v openssl > /dev/null 2>&1; then
        openssl rand -hex 24
    elif command -v python3 > /dev/null 2>&1; then
        python3 -c 'import secrets; print(secrets.token_hex(24))'
    else
        print_error "Cannot generate a database password: neither openssl nor python3 is available"
        return 1
    fi
}

# (Re)load a per-user LaunchAgent idempotently — the one sanctioned launchd
# path for every MIRA agent. bootout is asynchronous: a bootstrap issued
# while the old instance is still tearing down fails with "Bootstrap failed:
# 5: Input/output error" (observed live on macOS 15). Wait for the removal
# to settle, then bootstrap + enable. Returns non-zero when the load fails.
# Usage: launchd_reload_agent /path/to/<label>.plist
launchd_reload_agent() {
    local plist="$1"
    local label
    label=$(basename "$plist" .plist)
    launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
    local i
    for i in $(seq 1 20); do
        launchctl print "gui/$(id -u)/$label" > /dev/null 2>&1 || break
        sleep 0.5
    done
    launchctl bootstrap "gui/$(id -u)" "$plist" && launchctl enable "gui/$(id -u)/$label"
}

# CPU count for parallel builds: nproc on GNU/Linux, sysctl on macOS/BSD
# (stock macOS has no nproc). No silent fallback — if neither exists the
# build fails loudly, which is the honest signal.
cpu_count() {
    nproc 2>/dev/null || sysctl -n hw.ncpu
}

# Resolve the PostgreSQL systemd unit this host actually ships.
# PGDG installs (Fedora) provide postgresql-17.service; Debian/Ubuntu and
# Arch ship postgresql.service (postgresql-common wrapper / native unit).
# Existence-based (systemctl cat), not distro-name-based: a wrong name in a
# Requires= dependency makes systemd refuse to start mira.service.
# Echoes the unit name; returns 1 when neither unit exists.
# Prints "<major> <bindir>" of the PostgreSQL server MIRA uses, resolved per
# platform family by what is installed (OS/DISTRO need not be set, so the
# updater can call it): macOS the postgresql@17 keg; Debian the pg_lsclusters
# row on port 5432, else the newest cluster; Fedora/RHEL /usr/pgsql-17, else
# the newest /usr/pgsql-* (numeric major sort, like the Debian arm); Arch the
# postgres on PATH. Returns 1 when none resolves.
_pg_server_major_and_bindir() {
    local prefix bindir major line
    if [ "$(uname)" = "Darwin" ]; then
        prefix="$(brew --prefix postgresql@17 2>/dev/null || true)"
        [ -n "$prefix" ] && [ -x "${prefix}/bin/postgres" ] || return 1
        bindir="${prefix}/bin"
    elif command -v pg_lsclusters > /dev/null 2>&1; then
        line="$(pg_lsclusters -h 2>/dev/null | awk '$3 == 5432 {print $1; exit}')"
        [ -n "$line" ] || line="$(pg_lsclusters -h 2>/dev/null | awk '{print $1}' | sort -n | tail -1)"
        [ -n "$line" ] || return 1
        bindir="/usr/lib/postgresql/${line}/bin"
    elif [ -x /usr/pgsql-17/bin/postgres ]; then
        bindir="/usr/pgsql-17/bin"
    elif ls -d /usr/pgsql-*/bin/postgres > /dev/null 2>&1; then
        # Newest major wins, by numeric sort on the extracted major — the
        # Debian arm's `sort -n | tail -1` semantics. Plain `ls` order is
        # lexicographic, which picks e.g. pgsql-16 over an installed
        # pgsql-18.
        major="$(ls -d /usr/pgsql-*/bin/postgres | sed -e 's|^.*/pgsql-||' -e 's|/bin/postgres$||' | sort -n | tail -1)"
        bindir="/usr/pgsql-${major}/bin"
    elif command -v postgres > /dev/null 2>&1; then
        bindir="$(dirname "$(command -v postgres)")"
    else
        return 1
    fi
    major="$("${bindir}/postgres" --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+' | head -1 | cut -d. -f1 || true)"
    case "$major" in ''|*[!0-9]*) return 1 ;; esac
    printf '%s %s\n' "$major" "$bindir"
}

# Prints the installed PostgreSQL server major and nothing else.
# Usage: pg_major_installed
pg_major_installed() {
    local resolved
    resolved="$(_pg_server_major_and_bindir)" || return 1
    printf '%s\n' "${resolved%% *}"
}

# Prints the bin directory of the installed PostgreSQL server (psql, pg_dump,
# pg_restore, createdb, dropdb of the matching major). Keg-only on macOS, so
# callers prepend it to PATH rather than relying on PATH.
# Usage: pg_bindir
pg_bindir() {
    local resolved
    resolved="$(_pg_server_major_and_bindir)" || return 1
    printf '%s\n' "${resolved#* }"
}

# Exits 1 with the plain-English remedy unless the installed server is at
# least <floor>. 17 is the floor because it is the one major the container
# image and the macOS keg ship — and pg_dump/pg_restore must match it.
# Usage: require_pg_floor <floor>
require_pg_floor() {
    local floor="$1" major cluster
    if ! major="$(pg_major_installed)"; then
        print_error "No PostgreSQL server was found on this machine. Install PostgreSQL ${floor}, then re-run the installer."
        exit 1
    fi
    if [ "$major" -ge "$floor" ]; then
        return 0
    fi
    print_error "MIRA needs PostgreSQL ${floor} or newer; this machine has ${major}."
    if [ "$(uname)" = "Darwin" ]; then
        print_info "Install it: brew install postgresql@${floor}"
    elif command -v pg_lsclusters > /dev/null 2>&1; then
        cluster="$(pg_lsclusters -h 2>/dev/null | awk '$3 == 5432 {print $1 "/" $2; exit}')"
        [ -n "$cluster" ] && print_info "The cluster on port 5432 is ${cluster}."
        print_info "Install it: sudo apt-get install postgresql-${floor} postgresql-${floor}-pgvector"
        [ -n "$cluster" ] && print_info "Move that cluster's data onto ${floor} (keeps your data): sudo pg_upgradecluster ${cluster%/*} ${cluster#*/}"
    elif ls -d /usr/pgsql-* > /dev/null 2>&1; then
        print_info "Install it: sudo dnf install postgresql${floor}-server postgresql${floor}-contrib pgvector_${floor}"
    else
        print_info "Install it: sudo pacman -Syu postgresql pgvector"
    fi
    print_info "Then re-run the installer."
    exit 1
}

# Prints how this host can act as the PostgreSQL superuser, without prompting
# or touching the sudo ticket: none (macOS, where the runner acts as the
# current user with no elevation prefix — including when the bare default-port
# psql probe cannot connect and superuser status cannot be checked; a
# container's root), passwordless (Linux `sudo -n -u postgres` works),
# interactive (Linux, a password is needed and stdin is a terminal),
# unavailable (no way). The step runner's seam mirrors these arms
# (utils/schema_migrations.py:superuser_prefix). Requires pg_bindir on PATH
# on macOS.
# Usage: seam_mode
seam_mode() {
    local answer
    if [ "$(uname)" = "Darwin" ]; then
        # Branch on the psql exit status, not stdout alone: empty stdout is
        # either a genuine non-superuser answer or a failed connection (e.g.
        # a non-default port/socket), and conflating them misclassifies a
        # superuser host as unavailable and blocks consent-needing updates
        # with a remedy a terminal cannot fix. Only a successful query
        # returning non-"t" is the superuser-negative answer; macOS needs no
        # elevation prompt, so a failed probe is none, not unavailable.
        if answer="$(psql -X -d postgres -tAc "SELECT rolsuper FROM pg_roles WHERE rolname = current_user" 2>/dev/null)" \
            && [ "$answer" != "t" ]; then
            echo unavailable
        else
            echo none
        fi
        return 0
    fi
    if [ "$(id -u)" = "0" ]; then
        echo none
    elif sudo -n -u postgres psql --version > /dev/null 2>&1; then
        echo passwordless
    elif [ -t 0 ]; then
        echo interactive
    else
        echo unavailable
    fi
}

# Resolve the PostgreSQL systemd unit this host actually ships: the PGDG
# (Fedora/RHEL) versioned unit for the installed server major
# (postgresql-17.service, postgresql-18.service, ...) before the unversioned
# postgresql.service that Debian/Arch ship — a major upgrade that removes the
# old packages must not leave the resolver baking a unit that no longer
# exists. Existence is probed with `systemctl cat`, never a distro-named
# guess. Echoes the unit name; returns 1 when nothing resolves.
resolve_pg_unit() {
    local major
    if major="$(pg_major_installed)"; then
        if systemctl cat "postgresql-${major}.service" > /dev/null 2>&1; then
            echo "postgresql-${major}.service"
            return 0
        fi
    fi
    if systemctl cat postgresql.service > /dev/null 2>&1; then
        echo "postgresql.service"
    else
        return 1
    fi
}

# Resolve the Valkey systemd unit this host actually ships.
# Ubuntu/Debian's valkey-server package installs valkey-server.service
# (redis-style naming); Fedora's and Arch's valkey package installs
# valkey.service. Echoes the unit name; returns 1 when neither exists.
resolve_valkey_unit() {
    if systemctl cat valkey-server.service > /dev/null 2>&1; then
        echo "valkey-server.service"
    elif systemctl cat valkey.service > /dev/null 2>&1; then
        echo "valkey.service"
    else
        return 1
    fi
}

# Turn on Valkey's append-only file, persistently. A memory the user asks MIRA
# to save lives only in Valkey until its segment collapses
# (clients/valkey_client.py BOOT_FLUSH_PRESERVE_PREFIXES); with RDB snapshots
# alone a crash loses every write since the last snapshot, with appendfsync
# everysec about one second. Valkey must START with appendonly on, or a crash
# restart loads the stale RDB and ignores the AOF, so the setting goes where
# Valkey reads it at start:
# - systemd hosts: a drop-in adding --appendonly/--appendfsync to the unit's
#   own ExecStart. CONFIG REWRITE cannot serve here: Arch's unit runs with
#   ProtectSystem=full (/etc read-only to Valkey). Valkey restarts to load it;
#   callers run this while MIRA is stopped. A package that later changes its
#   ExecStart keeps this drop-in's copy until the drop-in is removed.
# - macOS (Homebrew, runs as the user): CONFIG SET, then CONFIG REWRITE into
#   Valkey's own config file.
# Idempotent. Returns 1 with a message on failure.
enable_valkey_aof() {
    if [ "$(uname)" = "Darwin" ]; then
        local cmd out
        for cmd in "CONFIG SET appendonly yes" "CONFIG SET appendfsync everysec" "CONFIG REWRITE"; do
            # shellcheck disable=SC2086  # $cmd is the valkey-cli argument list
            out="$(valkey-cli $cmd)"
            if [ "$out" != "OK" ]; then
                echo "valkey-cli ${cmd}: ${out}" >&2
                return 1
            fi
        done
        return 0
    fi
    local unit argv dropin_dir i
    unit="$(resolve_valkey_unit)" || { echo "no Valkey systemd unit found" >&2; return 1; }
    argv="$(systemctl show "$unit" -p ExecStart --value | sed -n 's/.*argv\[\]=\(.*\) ; ignore_errors=.*/\1/p')"
    if [ -z "$argv" ]; then
        echo "could not read ${unit}'s ExecStart" >&2
        return 1
    fi
    case " $argv " in
        *" --appendonly yes "*) ;;
        *)
            dropin_dir="/etc/systemd/system/${unit}.d"
            sudo mkdir -p "$dropin_dir"
            printf '[Service]\nExecStart=\nExecStart=%s --appendonly yes --appendfsync everysec\n' "$argv" \
                | sudo tee "${dropin_dir}/mira-aof.conf" > /dev/null
            sudo systemctl daemon-reload
            sudo systemctl restart "$unit"
            ;;
    esac
    for i in $(seq 1 60); do
        [ "$(valkey-cli PING 2>/dev/null)" = "PONG" ] && break
        sleep 0.5
    done
    if [ "$(valkey-cli CONFIG GET appendonly | sed -n 2p)" != "yes" ]; then
        echo "${unit} is running without appendonly after the drop-in" >&2
        return 1
    fi
}

# Check if something exists with consistent pattern
# Usage: check_exists TYPE TARGET [EXTRA]
# Types: file, dir, command, package, db, db_user, service_systemctl, service_brew
#
# ACCEPTED-RESIDUAL: the dir, command, db, and db_user arms have no caller in
# the deploy tree — only file, package, service_systemctl, and service_brew
# are reached. Left in place rather than deleted mid-stream; do not read their
# presence as evidence of a caller.
check_exists() {
    local type="$1"
    local target="$2"
    local extra="$3"

    case "$type" in
        file)
            [ -f "$target" ]
            ;;
        dir)
            [ -d "$target" ]
            ;;
        command)
            command -v "$target" &> /dev/null
            ;;
        package)
            venv/bin/pip3 show "$target" &> /dev/null
            ;;
        db)
            if [ "$OS" = "linux" ]; then
                sudo -u postgres psql -lqt | cut -d \| -f 1 | grep -qw "$target"
            else
                psql -lqt | cut -d \| -f 1 | grep -qw "$target"
            fi
            ;;
        db_user)
            if [ "$OS" = "linux" ]; then
                sudo -u postgres psql -tAc "SELECT 1 FROM pg_roles WHERE rolname='$target'" | grep -q 1
            else
                psql postgres -tAc "SELECT 1 FROM pg_roles WHERE rolname='$target'" 2>/dev/null | grep -q 1
            fi
            ;;
        service_systemctl)
            systemctl is-active --quiet "$target" 2>/dev/null
            ;;
        service_brew)
            brew services list 2>/dev/null | grep -q "${target}.*started"
            ;;
    esac
}

# Start service with idempotency check
# Usage: start_service SERVICE_NAME SERVICE_TYPE
# Types: systemctl, brew, background (for custom processes)
start_service() {
    local service_name="$1"
    local service_type="$2"

    case "$service_type" in
        systemctl)
            if check_exists service_systemctl "$service_name"; then
                print_info "$service_name already running"
                return 0
            fi
            run_with_status "Starting $service_name" \
                sudo systemctl start "$service_name"
            ;;
        brew)
            if check_exists service_brew "$service_name"; then
                print_info "$service_name already running"
                return 0
            fi
            run_with_status "Starting $service_name" \
                brew services start "$service_name"
            ;;
        background)
            print_error "Background service type requires custom implementation"
            return 1
            ;;
    esac
}

# Stop service with consistent pattern
# Usage: stop_service SERVICE_NAME SERVICE_TYPE [EXTRA]
# Types: systemctl, brew, pid_file (EXTRA=pid_file_path), port (EXTRA=port_number)
stop_service() {
    local service_name="$1"
    local service_type="$2"
    local extra="$3"

    case "$service_type" in
        systemctl)
            if ! check_exists service_systemctl "$service_name"; then
                return 0  # Already stopped
            fi
            # Quiet: the only caller (config.sh's occupied-port block) prints its
            # own "Stopping <label>... ✓" line, so a status line here would land
            # that checkmark on the next line. run_quiet still shows output under
            # --loud.
            run_quiet sudo systemctl stop "$service_name"
            ;;
        brew)
            if ! check_exists service_brew "$service_name"; then
                return 0  # Already stopped
            fi
            run_quiet brew services stop "$service_name"
            ;;
        pid_file)
            local pid_file="$extra"
            if [ ! -f "$pid_file" ]; then
                return 0  # PID file doesn't exist
            fi
            local pid=$(cat "$pid_file")
            if ! kill -0 "$pid" 2>/dev/null; then
                rm -f "$pid_file"  # Clean up stale PID file
                return 0
            fi
            kill "$pid" 2>/dev/null && rm -f "$pid_file"
            ;;
        port)
            local port="$extra"
            local pids=""
            # `|| true`: an empty result makes lsof/grep exit non-zero, which
            # must read as "nothing on port", never as a failed command.
            if command -v lsof &> /dev/null; then
                pids=$(lsof -ti ":$port" 2>/dev/null || true)
            elif command -v ss &> /dev/null; then
                # Non-root sees only own-user pids here — same visibility as lsof
                pids=$(ss -ltnp "sport = :$port" 2>/dev/null | tail -n +2 \
                    | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
            fi
            if [ -z "$pids" ]; then
                return 0  # Nothing on port
            fi
            kill $pids 2>/dev/null || true
            ;;
    esac
}

# Write file only if content has changed
# Usage: write_file_if_changed FILEPATH CONTENT
#
# ACCEPTED-RESIDUAL: no caller anywhere in the deploy tree. install_host_file
# (host_artifacts.sh) is the write-only-when-bytes-differ path callers use.
write_file_if_changed() {
    local target_file="$1"
    local content="$2"

    if [ -f "$target_file" ]; then
        local existing_content=$(cat "$target_file")
        if [ "$existing_content" = "$content" ]; then
            return 1  # File unchanged
        fi
    fi

    echo "$content" > "$target_file"
    return 0
}

# Install Python package if not already installed
# Usage: install_python_package PACKAGE_NAME
install_python_package() {
    local package="$1"

    if check_exists package "$package"; then
        local version=$(venv/bin/pip3 show "$package" | grep Version | awk '{print $2}')
        echo -e "${CHECKMARK} ${DIM}$version (already installed)${RESET}"
        return 0
    fi

    if [ "$LOUD_MODE" = true ]; then
        print_step "Installing $package..."
        venv/bin/pip3 install "$package"
    else
        (venv/bin/pip3 install -q "$package") &
        show_progress $! "Installing $package"
    fi
}

# Live models-list check for the OpenAI-compatible provider being configured:
# prefill CONFIG_PROVIDER_MODEL with the suggested model only when the
# provider's models endpoint actually lists it. On a missing model or a failed
# request the variable is left unset — the caller's empty-model guard is the
# fail-fast, never a silent fallback to an unverified default.
# Requires: output.sh sourced; CONFIG_PROVIDER_ENDPOINT/KEY/NAME set.
prefill_provider_model() {
    local suggested_model="$1"

    if [ -n "$CONFIG_PROVIDER_MODEL" ]; then
        return 0
    fi

    local models_url="${CONFIG_PROVIDER_ENDPOINT%/chat/completions}/models"
    local auth_header=()
    if [ -n "$CONFIG_PROVIDER_KEY" ]; then
        auth_header=(-H "Authorization: Bearer $CONFIG_PROVIDER_KEY")
    fi

    local response
    if response=$(curl -fsS --max-time 15 "${auth_header[@]}" "$models_url" 2>/dev/null) \
        && printf '%s' "$response" | grep -q "\"$suggested_model\""; then
        export CONFIG_PROVIDER_MODEL="$suggested_model"
        print_success "Prefilled model '$suggested_model' (verified against ${CONFIG_PROVIDER_NAME}'s model list)"
    else
        print_warning "Could not confirm '$suggested_model' on ${CONFIG_PROVIDER_NAME}'s model list."
        print_info "Visit your provider's website, pick a model it serves, and enter it when prompted (or set MIRA_PROVIDER_MODEL)."
    fi
}
