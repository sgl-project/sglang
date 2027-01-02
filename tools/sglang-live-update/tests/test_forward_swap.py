from importlib.util import module_from_spec, spec_from_file_location
from itertools import count

import pytest
from sglang_live_update import swap

PATH = "srt/models/example.py"
SOURCE = """\
events.append('module')
def decorate(fn):
    events.append('decoration')
    return fn

class Model:
    @decorate
    def forward(self, x):
        return x + 1
"""
EDIT = SOURCE.replace("x + 1", "x + 2")


@pytest.fixture
def loaded(tmp_path):
    ids = count()

    def load(source=SOURCE):
        path = tmp_path / f"example_{next(ids)}.py"
        path.write_text(source)
        spec = spec_from_file_location(path.stem, path)
        module = module_from_spec(spec)
        module.events = []
        spec.loader.exec_module(module)
        return module

    return load


def test_existing_bound_method_and_inverse_without_module_execution(loaded):
    module = loaded()
    forward = module.Model().forward
    baseline = forward.__func__.__code__
    resolve = {PATH: module}.get
    entries = swap.apply_files([PATH], {PATH: SOURCE}, {PATH: EDIT}, resolve)
    assert forward(2) == 4
    assert module.events == ["module", "decoration"]
    swap.verify_entries(entries, resolve)
    inverse = swap.revert(entries)
    assert forward.__func__.__code__ is baseline
    assert forward(2) == 3
    swap.revert(inverse)
    assert forward(2) == 4


@pytest.mark.parametrize(
    "change",
    [
        EDIT + "events.append('candidate')\n",
        EDIT.replace("@decorate", "@events.append('candidate')"),
        EDIT.replace("self, x", "self, x=events.append('candidate')"),
        EDIT.replace("self, x", "self, x=1"),
        EDIT.replace("return x", "yield x"),
        EDIT.replace("return x", "return super().forward(x)"),
        EDIT + "import sys\n",
        EDIT + "LIMIT = 3\n",
        EDIT + "def helper(): pass\n",
        None,
    ],
)
def test_reject_non_body_edits_without_side_effects(loaded, change):
    module = loaded()
    with pytest.raises(swap.Refused):
        swap.apply_files([PATH], {PATH: SOURCE}, {PATH: change}, {PATH: module}.get)
    assert module.events == ["module", "decoration"]
    assert module.Model().forward(2) == 3


def test_stale_baseline_and_drift_never_leave_a_partial_batch(loaded):
    files = {PATH: EDIT, "z.py": EDIT}
    old = dict.fromkeys(files, SOURCE)
    modules = {PATH: loaded(), "z.py": loaded(EDIT)}
    forward = modules[PATH].Model().forward
    with pytest.raises(swap.Refused, match="fingerprint"):
        swap.apply_files(files, old, files, modules.get)
    assert forward(2) == 3

    modules["z.py"] = loaded()
    entries = swap.apply_files(files, old, files, modules.get)
    modules[PATH].Model.forward = loaded().Model.forward
    with pytest.raises(swap.Refused):
        swap.revert(entries)
    assert modules["z.py"].Model().forward(2) == 4
    assert forward(2) == 4


def test_failed_post_install_verification_restores_code(loaded):
    module = loaded()
    forward = module.Model().forward

    def resolve(path):
        return module if forward(2) == 3 else None

    with pytest.raises(swap.Refused, match="module"):
        swap.apply_files([PATH], {PATH: SOURCE}, {PATH: EDIT}, resolve)
    assert forward(2) == 3
