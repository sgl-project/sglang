#!/usr/bin/env bash
# Run in the container; never install into the serving interpreter's site-packages.
set -euo pipefail
umask 077
root=${1:?aisbench root required}
action=${2:?expected check, apply or wheels}
[[ $root == /* && $root != / && -d $root/aisbench_benchmark/ais_bench ]] || exit 2
export PYTHONDONTWRITEBYTECODE=1
if [[ $action == wheels ]]; then
    stage=$3
    [[ ${stage%/*} == "$root" && ! -e $root/lib && ! -L $root/lib ]] || exit 2
    cd "$stage"
    sha256sum -c SHA256SUMS >/dev/null
    python3 -I -m pip install --disable-pip-version-check --no-index --no-deps \
        --no-cache-dir --target "$stage/lib" ./*.whl >&2
    mv -T "$stage/lib" "$root/lib"
    exit 0
fi
[[ $action == check || $action == apply ]] || exit 2
python3 -I -B - "$root" "$action" "$3" "$4" <<'PY'
import os, re, sys
from pathlib import Path
root, action, config, install = sys.argv[1:]
root = Path(root)
source = root/'aisbench_auto_tools_prefix'
for directory in (root/'bin', root/'tools', root/'outputs', root/'datasets'):
    if directory.resolve() != directory:
        sys.exit('Unsafe benchmark directory: '+str(directory))
    if action == 'apply':
        directory.mkdir(exist_ok=True)
    if not directory.is_dir() or not os.access(directory, os.W_OK):
        sys.exit('Not a writable benchmark directory: '+str(directory))

def ensure(path, data, create=True):
    if path.is_symlink():
        sys.exit('Unexpected symlink: '+str(path))
    if action == 'apply' and create and not path.exists():
        with path.open('xb') as f:
            f.write(data)
    if not path.is_file() or path.read_bytes() != data:
        sys.exit('Missing or changed file: '+str(path))

for name in ('aisbench_test.py','cal_prefix_hit_rate.py','data_picker.py',
             'generate_dataset.py','save_file.py','GSM8K.jsonl'):
    ensure(root/'tools'/name, (source/name).read_bytes())

# The sweep validates the model config before the stream client is constructed.
template = (source/'default_api.py').read_text(encoding='utf-8')
if not re.search(r'(?m)^\s*stream\s*=', template):
    template, count = re.subn(
        r'(?m)^([ \t]*)type\s*=\s*test_type_for_replace\s*,[ \t]*$',
        r'\g<0>\n\1stream="test_type_for_replace" == "VLLMCustomAPIChatStream",',
        template,
    )
    if count != 1:
        sys.exit('Unknown AISBench model template; verify stream mode before benchmarking')
ensure(root/'tools/default_api.py', template.encode())
ensure(root/'tools/config.py', config.encode())
launcher = '''#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(dirname "$(realpath "$0")")")
export PYTHONPATH="$root/aisbench_benchmark:$root/lib${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -B -m ais_bench.benchmark.cli.main "$@"
'''
cli = root/'bin/ais_bench'
ensure(cli, launcher.encode(), install == '1')
if action == 'apply' and install == '1' and not os.access(cli, os.X_OK):
    cli.chmod(0o755)
PY
cd "$root/tools"
export PATH="$root/bin:$PATH"
python3 -I -B -c 'import pandas, requests, transformers'
# Guarded dataset exports can hide a missing dependency even when --help succeeds.
PYTHONPATH="$root/aisbench_benchmark:$root/lib${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -B - <<'PY' >&2
from ais_bench.benchmark.datasets.gsm8k import GSM8KDataset
from ais_bench.benchmark.datasets import GSM8KDataset as exported_dataset
from ais_bench.benchmark.models import VLLMCustomAPIChatStream

if exported_dataset is not GSM8KDataset:
    raise ImportError('Unexpected GSM8K dataset export')
PY
"$root/bin/ais_bench" --help >/dev/null
help=$(python3 aisbench_test.py --help)
for flag in --prefix_seed --prefix_test --repeat_rate --dp --output_len; do
    [[ $help == *"$flag"* ]] || { printf 'Missing AISBench flag %s\n' "$flag" >&2; exit 1; }
done
sha256sum "$root/bin/ais_bench" config.py
