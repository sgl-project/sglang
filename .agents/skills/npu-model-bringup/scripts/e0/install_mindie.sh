#!/usr/bin/env bash
# Coordinator: install only the requested integration, then verify the installed CLI.
set -euo pipefail
umask 077
client=$1 action=$2 bundle=$3 cli=$4 scratch=$5
python=${MINDIE_PYTHON:?Use the E0 bootstrap entry point to select Python}
if [[ ${OS:-} == Windows_NT && $cli == *.cmd ]]; then
    # Git Bash must use the sibling shell launcher, not a batch file.
    cli=${cli%.cmd}
    command -v "$cli" >/dev/null || { printf 'Missing MindIE shell launcher\n' >&2; exit 1; }
fi
for tool in git curl tar ssh; do
    command -v "$tool" >/dev/null || { printf 'Missing %s\n' "$tool" >&2; exit 1; }
done

locate_cli() {
    local candidate
    if [[ -n $cli ]]; then command -v "$cli"; return; fi
    local -a candidates=()
    if [[ -n ${MINDIE_DATA_HOME:-} ]]; then
        candidates+=("$MINDIE_DATA_HOME/bin/mindie")
    elif [[ ${OS:-} == Windows_NT && -n ${LOCALAPPDATA:-} ]]; then
        candidates+=("$LOCALAPPDATA/mindie-agent/bin/mindie")
    fi
    candidates+=("$HOME/.local/share/mindie-agent/bin/mindie" "$HOME/.local/bin/mindie")
    for candidate in "${candidates[@]}" mindie mindie-agent; do
        if command -v "$candidate"; then return; fi
    done
    return 1
}

install_client() {
    local src=$scratch/source build_python=$scratch/build/bin/python
    if [[ -z $bundle && -z $cli ]]; then
        bundle=$scratch/release
        local -a git_opts=()
        if [[ ${OS:-} == Windows_NT ]]; then
            git_opts=(-c core.longpaths=true)
            build_python=$scratch/build/Scripts/python.exe
        fi
        git "${git_opts[@]}" clone -q --depth=1 https://gitcode.com/Ascend/MindIE-Agent.git "$src"
        "$python" -I -m venv "$scratch/build"
        "$build_python" -I -m pip install --quiet --disable-pip-version-check 'PyYAML>=6,<7' 'packaging>=24'
        "$build_python" -I "$src/scripts/release/build_release.py" \
            --repo-root "$src" --output-dir "$bundle" --corpora-dir "$src/corpora" \
            --single-platform-dev --revision 1 --json > "$scratch/build.json"
    fi
    local -a installer args=(--host "$client" --no-shell-rc --non-interactive --json)
    if [[ -n $bundle ]]; then
        installer=("$python" -I "$bundle/install.py" --airgap --bundle-dir "$bundle")
    else
        installer=("$cli" install)
    fi
    local rc
    "${installer[@]}" "${args[@]}" --dry-run > "$scratch/plan.json" || {
        rc=$?
        printf 'MindIE plan failed; check coordinator install and client config permissions\n' >&2
        return "$rc"
    }
    "${installer[@]}" "${args[@]}" > "$scratch/installed.json" || {
        rc=$?
        printf 'MindIE install failed; check coordinator install and client config permissions\n' >&2
        return "$rc"
    }
}

check_client() {
    local rc=0
    "$cli" doctor --json > "$scratch/doctor.json" || rc=$?
    "$python" -I - "$scratch/doctor.json" "$client" "$rc" <<'PY'
import json, sys
with open(sys.argv[1], 'rb') as stream:
    report = json.load(stream)
if not any(h['host_id'] == sys.argv[2] and h['status'] == 'healthy' for h in report['hosts']):
    sys.exit(10)
if any(c['name']=='privacy' and 'consent_schema_invalid' in str(c.get('details')) for c in report['checks']):
    sys.exit(11)
if not report['ok'] or int(sys.argv[3]):
    sys.exit('doctor failed: '+str([c['name'] for c in report['checks'] if c['status'] in ('fail','error','critical')]))
PY
}

installed=0 repaired=0
if cli=$(locate_cli); then
    rc=0; check_client || rc=$?
else
    rc=10
fi
if [[ $rc == 10 && $action == apply ]]; then
    install_client
    installed=1
    cli=$(locate_cli)
    rc=0; check_client || rc=$?
fi
# v0.2.0 can initialize invalid consent. Never rewrite an existing user's choice.
if [[ $rc == 11 && $installed == 1 ]]; then
    "$cli" sharing set local-only --updated-by install --json > "$scratch/privacy.json"
    repaired=1
    rc=0; check_client || rc=$?
fi
[[ $rc == 0 ]] || { printf 'MindIE doctor failed for %s (code %s); see E0.1\n' "$client" "$rc" >&2; exit 1; }
printf '%s\n' "$cli" "$("$cli" --version)" "$installed" "$repaired"
