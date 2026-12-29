"""sglang build hooks.

Rust extensions are auto-discovered from the Cargo workspace in ../rust and
the extension manifests declared by its workspace metadata. Every crate whose
Cargo.toml declares

    [package.metadata.sglang]
    python-module = "sglang.srt.<pkg>._core"   # import path inside the wheel
    debug = false                              # optional RustExtension knob
    features = ["python"]                      # optional cargo features to enable

is built as a PyO3 extension module at that import path. Adding a new extension
crate therefore needs no pyproject changes — declare the metadata in the crate.

The SGLANG_BUILD_RUST_EXTS env var can narrow the discovered set at build time:
unset or "all" builds everything, "none" builds nothing, and a comma-separated
list matches substrings, e.g. "server" matches
"sglang.srt.rust_extensions._server". It is read directly from os.environ
instead of sglang.srt.environ, which is not importable until the package is
built.
"""

import json
import os
import runpy
import shutil
import subprocess
from pathlib import Path

from setuptools import setup
from setuptools.command.sdist import sdist

try:
    from setuptools_rust import Binding, RustExtension, build_rust
except ModuleNotFoundError as exc:
    if exc.name != "setuptools_rust":
        raise
    # Alternate platform pyprojects that build no Rust extensions do not
    # install setuptools-rust.
    build_rust = None

_BUILD_RUST_EXTS_ENV = "SGLANG_BUILD_RUST_EXTS"
_PYTHON_DIR = Path(__file__).resolve().parent
_RUST_WORKSPACE_DIR = _PYTHON_DIR.parent / "rust"
_RUST_BUILD_HELPERS = runpy.run_path(
    os.fspath(_PYTHON_DIR / "sglang" / "srt" / "rust_extensions" / "torch_build.py")
)
_torch_build_configuration = _RUST_BUILD_HELPERS["torch_build_configuration"]


def _cargo_metadata(manifest_path):
    """One Cargo workspace/package manifest as Cargo's own JSON metadata."""
    if not manifest_path.is_file():
        raise RuntimeError(
            f"no Cargo manifest at {manifest_path} (building outside a repo "
            f"checkout?); set {_BUILD_RUST_EXTS_ENV}=none to build without "
            "Rust extensions"
        )
    try:
        out = subprocess.run(
            [
                "cargo",
                "metadata",
                "--format-version",
                "1",
                "--no-deps",
                "--manifest-path",
                str(manifest_path),
            ],
            capture_output=True,
            check=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "cargo is required to discover the Rust extension modules in "
            f"{_RUST_WORKSPACE_DIR} (and to build them); install a Rust "
            f"toolchain, or set {_BUILD_RUST_EXTS_ENV}=none to build without "
            "Rust extensions"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"cargo metadata failed:\n{exc.stderr}") from exc
    return json.loads(out.stdout)


def _cargo_workspace_metadata():
    """Root workspace metadata plus explicitly declared extension workspaces."""
    root_manifest = _RUST_WORKSPACE_DIR / "Cargo.toml"
    document = _cargo_metadata(root_manifest)
    external_manifests = (
        (document.get("metadata") or {})
        .get("sglang", {})
        .get("extension-manifests", [])
    )
    packages = list(document["packages"])
    for relative_manifest in external_manifests:
        external = (_RUST_WORKSPACE_DIR / relative_manifest).resolve()
        if _RUST_WORKSPACE_DIR not in external.parents:
            raise RuntimeError(
                f"external Rust extension manifest escapes rust/: {relative_manifest}"
            )
        packages.extend(_cargo_metadata(external)["packages"])
    document["packages"] = packages
    return document


def _match_by_substring(declared, tokens):
    """Match tokens as case-insensitive substrings of extension names."""
    matched = set()
    unmatched = []
    for token in tokens:
        hits = {ext.name for ext in declared if token in ext.name.lower()}
        if hits:
            matched |= hits
        else:
            unmatched.append(token)
    if unmatched:
        declared_names = sorted(ext.name for ext in declared)
        raise ValueError(
            f"{_BUILD_RUST_EXTS_ENV} matched no discovered Rust extension for: {unmatched}; "
            f"discovered extensions are {declared_names}"
        )
    return [ext for ext in declared if ext.name in matched]


def _discovered_rust_extensions():
    """One RustExtension per workspace crate declaring a python-module."""
    extensions = []
    for package in sorted(
        _cargo_workspace_metadata()["packages"], key=lambda p: p["name"]
    ):
        sglang_meta = (package["metadata"] or {}).get("sglang", {})
        if "python-module" not in sglang_meta:
            continue
        extension = RustExtension(
            target=sglang_meta["python-module"],
            path=package["manifest_path"],
            binding=Binding.PyO3,
            debug=sglang_meta.get("debug"),
            # Crates that gate their PyO3 bindings behind a non-default
            # feature (so the pure-Rust core stays pyo3-free) declare it here.
            features=sglang_meta.get("features"),
            cargo_manifest_args=["--locked"],
        )
        # Preserve Cargo metadata until the selected extension is actually built.
        extension._sglang_metadata = sglang_meta
        extension._sglang_manifest_path = package["manifest_path"]
        extensions.append(extension)
    if not extensions:
        raise RuntimeError(
            f"no crate under {_RUST_WORKSPACE_DIR} declares "
            "[package.metadata.sglang] python-module; set "
            f"{_BUILD_RUST_EXTS_ENV}=none to build without Rust extensions"
        )
    return extensions


def _selected_rust_extensions(declared):
    """Apply the SGLANG_BUILD_RUST_EXTS build-time filter."""
    declared = list(declared)
    raw = os.environ.get(_BUILD_RUST_EXTS_ENV)
    if raw is None:
        return declared

    spec = raw.strip().lower()
    # An empty or whitespace-only value is treated as unset (build everything).
    if not spec or spec == "all":
        return declared
    if spec == "none":
        return []

    tokens = [token.strip() for token in spec.split(",")]
    if not all(tokens):
        raise ValueError(
            f"{_BUILD_RUST_EXTS_ENV}={raw!r} has an empty item; unset it or use "
            "'all', 'none', or a comma-separated list of extension names"
        )
    return _match_by_substring(declared=declared, tokens=tokens)


def _declared_rust_extensions():
    # "none" short-circuits discovery so builds without a ../rust checkout
    # (e.g. from an sdist) still work.
    if (os.environ.get(_BUILD_RUST_EXTS_ENV) or "").strip().lower() == "none":
        return []
    return _discovered_rust_extensions()


class Sdist(sdist):
    """Materialize shared GGUF headers in the standalone source distribution."""

    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        relative = Path("sglang/kernels/jit/include/sgl_kernel/quantization/gguf")
        canonical = (
            _PYTHON_DIR / "sglang/kernels/aot/include/sgl_kernel/quantization/gguf"
        )
        included = {Path(name) for name in files}
        for header in sorted((_PYTHON_DIR / relative).glob("*")):
            name = header.relative_to(_PYTHON_DIR)
            if name not in included or not header.is_symlink():
                continue
            target = header.resolve(strict=True)
            if target.parent != canonical.resolve():
                raise ValueError(f"Shared GGUF header escapes its owner: {header}")
            destination = Path(base_dir) / name
            # make_release_tree may hard-link the source symlink itself.
            destination.unlink()
            shutil.copyfile(target, destination)


if build_rust is not None:

    class BuildRust(build_rust):
        """Build only the Rust extensions selected by SGLANG_BUILD_RUST_EXTS."""

        def run_for_extension(self, extension) -> None:
            metadata = extension._sglang_metadata
            compat_header = metadata.get("torch-compat-header")
            if compat_header is not None:
                manifest = Path(extension._sglang_manifest_path)
                build = _torch_build_configuration(
                    compat_header=manifest.parent / compat_header,
                    python_module=extension.name,
                    include_absolute_rpath=False,
                )
                extension.env.env = build.environment
            super().run_for_extension(extension)

        def run(self) -> None:
            rust_extensions = _selected_rust_extensions(self.extensions or [])
            self.extensions = rust_extensions
            self.distribution.rust_extensions = rust_extensions
            if not rust_extensions:
                return
            super().run()

    setup(
        cmdclass={"build_rust": BuildRust, "sdist": Sdist},
        rust_extensions=_declared_rust_extensions(),
    )
else:
    setup(cmdclass={"sdist": Sdist})
