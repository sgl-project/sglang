"""Classify edits without evaluating candidate code or importing kernels."""

import pytest
from sglang_live_update.differ import FileDiff, ImportChange, diff_source
from sglang_live_update.source_tree import validate_rel_path


def test_python_and_triton_bodies():
    source = '''
raise RuntimeError("must not execute")
class Model:
    def forward(self, x):
        """Documentation"""
        return x + 1

@triton.jit
def add(x):
    return x + 1
'''
    docs = source.replace("Documentation", "Updated") + "# comment\n"
    assert diff_source(source, docs) == FileDiff()
    diff = diff_source(source, docs.replace("+ 1", "+ 2"))
    assert diff == FileDiff(
        changed=("Model.forward",), kernel_functions=(("add", "triton.jit"),)
    )


def test_bindings_and_optional_arguments():
    old = "LIMIT = 1\ndef f(x): return x"
    new = """from math import floor as round_down
LIMIT = 2
def f(x, scale=1, *, enabled=True):
    import os.path
    return round_down(x * scale)
"""
    diff = diff_source(old, new)
    assert not diff.issues
    assert diff.constants == {"LIMIT": (True, 1, 2)}
    assert diff.defaults == {"f": ((1,), {"enabled": True}, None)}
    assert set(diff.imports) == {
        ImportChange(
            module="math",
            bound_name="round_down",
            imported_name="floor",
            aliased=True,
            local=False,
        ),
        ImportChange(
            module="os.path",
            bound_name="os",
            imported_name=None,
            aliased=False,
            local=True,
        ),
    }


@pytest.mark.parametrize(
    "old,new,code",
    [
        ("", None, "LU_FILE_ADDED_DELETED"),
        ("", "return 1", "LU_INVALID_SOURCE"),
        ("", "register()", "LU_LAYOUT_CHANGED"),
        ("def f(): pass", "def f(): yield 1", "LU_SIGNATURE_CHANGED"),
        (
            "@triton.jit\ndef f(): pass",
            "@triton.jit\ndef f(x): pass",
            "LU_KERNEL_SIGNATURE_CHANGED",
        ),
        ("def f(self): pass", "def f(self): self.buf[0] = 1", "LU_BUFFER_TARGET"),
    ],
)
def test_unsupported_edits(old, new, code):
    assert diff_source(old, new).issues[0][0] == code


def test_indirect_lazy_state():
    source = """class Router:
    def lookup(self, key):
        if key not in self.cache:
            self.cache[key] = key
        return self.cache[key]
    def forward(self):
        return self.lookup(1)
"""
    diff = diff_source(source, source.replace("lookup(1)", "lookup(2)"))
    assert ("LU_DERIVED_STATE", "Router.cache") in diff.issues


def test_package_paths():
    path = "srt/models/model.py"
    assert validate_rel_path(path) == path
    for bad in (
        "",
        "/x",
        "a//b",
        "./x",
        "a/../b",
        "x\\y",
        "x:y",
        "x\0",
        ".git/x",
        "x.pyc",
    ):
        with pytest.raises(ValueError):
            validate_rel_path(bad)
