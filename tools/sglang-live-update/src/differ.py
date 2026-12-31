"""Compare Python definitions without importing or executing the candidate."""

from __future__ import annotations

import ast
import io
import tokenize

import msgspec


class ImportChange(msgspec.Struct, frozen=True, kw_only=True):
    """For 'from m import x as y', module=m, imported_name=x and bound_name=y."""

    module: str
    bound_name: str
    imported_name: str | None  # None for a plain import
    aliased: bool
    local: bool


class FileDiff(msgspec.Struct, frozen=True, kw_only=True):
    """Names are qualified within the file, as in a code object's co_qualname."""

    changed: tuple[str, ...] = ()
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    imports: tuple[ImportChange, ...] = ()
    constants: dict[str, object] = {}  # name -> (existed, old value, new value)
    defaults: dict[str, object] = {}  # qualname -> (positional, keyword, decorator)
    kernel_functions: tuple[tuple[str, str], ...] = ()  # (qualname, kernel family)
    issues: tuple[tuple[str, str], ...] = ()  # (diagnostic code, name or detail)

    @property
    def symbols(self) -> tuple[str, ...]:
        """Include kernel names. Inspect imports, constants and issues separately."""
        return (*self.changed, *self.added, *self.removed, *dict(self.kernel_functions))

    @property
    def refused(self) -> tuple[str, ...]:
        """Format issues for display. Use the structured codes for planning."""
        return tuple(f"{code}: {detail}" for code, detail in self.issues)


_DOCSTRING_NODES = (
    ast.Module,
    ast.ClassDef,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
)


def parse_source(source: str | bytes) -> ast.Module:
    """Check UTF-8 Python syntax and omit docstrings from definition comparisons."""
    raw = source.encode() if isinstance(source, str) else source
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    if encoding not in ("utf-8", "utf-8-sig"):
        raise ValueError(f"Unsupported source encoding {encoding}")
    tree = ast.parse(raw)
    # ast.parse alone accepts invalid scopes such as a top-level return.
    compile(tree, "<live_update>", "exec", dont_inherit=True)
    for node in ast.walk(tree):
        if (
            isinstance(node, _DOCSTRING_NODES)
            and ast.get_docstring(node, clean=False) is not None
        ):
            del node.body[0]
    return tree


def diff_source(old_src: str | None, new_src: str | None) -> FileDiff:
    """Compare definitions and bindings without executing either revision.

    None denotes an absent file, distinct from an empty module. Separate kernel
    edits from Python body changes. Report invalid source and unsupported edits
    in issues even when other changes can be classified.
    """
    raise NotImplementedError
