#!/usr/bin/env bash
# Host only. Read the same device nodes that native Docker will map.
set -euo pipefail
python3 -I -B - <<'PY'
import json, platform, re, subprocess, time
from pathlib import Path


def smi(*args):
    return subprocess.check_output(['npu-smi', 'info', *args], text=True, timeout=25)


nodes = [int(p.name[7:]) for p in Path('/dev').glob('davinci[0-9]*')
         if re.fullmatch(r'davinci[0-9]+', p.name) and p.is_char_device()]
print(json.dumps(dict(python=platform.python_version(), tz=time.strftime('%z'),
                      nodes=sorted(nodes), listing=smi('-l'), info=smi())))
PY
