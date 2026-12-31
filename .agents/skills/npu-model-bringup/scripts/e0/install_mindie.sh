#!/usr/bin/env bash
# Coordinator: install only the requested integration, then verify the installed CLI.
set -euo pipefail
umask 077
client=$1 action=$2 bundle=$3 cli=$4 scratch=$5
python=${MINDIE_PYTHON:?Use the E0 bootstrap entry point to select Python}
if [[ ${OS:-} == Windows_NT ]]; then
    export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
fi
for tool in git curl tar ssh; do
    command -v "$tool" >/dev/null || { printf 'Missing %s\n' "$tool" >&2; exit 1; }
done

locate_cli() {
    local candidate
    local -a candidates=()
    if [[ -n $cli ]]; then
        candidates=("$cli")
    else
        if [[ -n ${MINDIE_DATA_HOME:-} ]]; then
            candidates+=("$MINDIE_DATA_HOME/bin/mindie")
        elif [[ ${OS:-} == Windows_NT && -n ${LOCALAPPDATA:-} ]]; then
            candidates+=("$LOCALAPPDATA/mindie-agent/bin/mindie")
        fi
        candidates+=("$HOME/.local/share/mindie-agent/bin/mindie" "$HOME/.local/bin/mindie" mindie mindie-agent)
    fi
    for candidate in "${candidates[@]}"; do
        if [[ ${OS:-} == Windows_NT && $candidate == *[\\/]* ]]; then
            candidate=$(cygpath -m "$candidate") || continue
            # Git Bash can run a batch launcher even when command -v misses it.
            if [[ ${candidate,,} == *.cmd && -f $candidate ]]; then
                printf '%s\n' "$candidate"
                return
            fi
            if [[ -f $candidate.cmd ]] && ! command -v "$candidate" >/dev/null; then
                printf '%s.cmd\n' "$candidate"
                return
            fi
        fi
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

doctor() {
    local rc=0
    "$cli" doctor --json > "$scratch/doctor.json" 2> "$scratch/doctor.stderr" || rc=$?
    "$python" -I -B - "$scratch/doctor.json" "$client" "$rc" <<'PY'
import json, sys
from pathlib import Path

path, client, rc = sys.argv[1:]
raw = Path(path).read_bytes()
try:
    report = json.loads(raw)
except ValueError:
    issue = 'empty stdout' if not raw.strip() else 'invalid JSON'
    message = f'MindIE doctor --json: {issue} (exit {rc}); check mindie.bin'
    Path(path).with_suffix('.issue').write_text(message, encoding='utf8')
    print(message, file=sys.stderr)
    sys.exit(12)
if not isinstance(report, dict) or not isinstance(report.get('hosts'), list):
    sys.exit('MindIE doctor: missing host inventory; check the CLI version')
if not any(isinstance(h, dict) and h.get('host_id') == client and h.get('status') == 'healthy'
           for h in report['hosts']):
    sys.exit(10)
checks = report.get('checks')
if not isinstance(checks, list) or not all(isinstance(c, dict) and 'name' in c for c in checks):
    sys.exit('MindIE doctor: invalid checks; check the CLI version')
if any(c['name']=='privacy' and 'consent_schema_invalid' in str(c.get('details')) for c in checks):
    sys.exit(11)
if report.get('ok') is not True or int(rc):
    failed = [c['name'] for c in checks if c.get('status') in ('fail','error','critical')]
    sys.exit(f'MindIE doctor failed (exit {rc}): {failed}')
PY
}

check_client() {
    local rc=0
    doctor || rc=$?
    if [[ $rc == 12 && ${OS:-} == Windows_NT && $cli == */* && -f $cli.cmd ]]; then
        # Only retry the same installation, never a different client on PATH.
        cli=$cli.cmd
        doctor
    else
        return "$rc"
    fi
}

installed=0 repaired=0
if resolved=$(locate_cli); then
    cli=$resolved
    rc=0; check_client || rc=$?
elif [[ -n $cli ]]; then
    printf 'Configured MindIE launcher not found; check mindie.bin\n' >&2
    exit 1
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
