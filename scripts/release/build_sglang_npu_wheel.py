#!/usr/bin/env python3
"""Build and verify the Route A `sglang-npu` wheel from `python/pyproject_npu.toml`."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path


def _normalize_req(req: str) -> str:
    return re.sub(r"\s+", "", req.replace("_", "-")).lower()


def render_npu_pyproject(
    pyproject_npu_text: str, runtime_deps: list[str] | None = None
) -> tuple[str, str]:
    """Render a buildable `pyproject.toml` and return `(rendered_toml, package_name)`."""
    cfg = (tomllib.loads(pyproject_npu_text).get("tool") or {}).get("sglang-npu") or {}
    pkg_name = str(cfg.get("package-name") or "sglang-npu").strip()
    if runtime_deps is None:
        runtime_deps = [str(d) for d in cfg.get("runtime-dependencies") or []]

    rendered, count = re.subn(
        r'^name\s*=\s*"sglang"',
        f'name = "{pkg_name}"',
        pyproject_npu_text,
        count=1,
        flags=re.M,
    )
    if count != 1:
        raise ValueError('could not locate `name = "sglang"` in pyproject_npu.toml')
    rendered = rendered.replace('"sglang[', f'"{pkg_name}[')

    if runtime_deps:
        match = re.search(
            r"(^dependencies\s*=\s*\[\n)(.*?)(^\])", rendered, re.M | re.S
        )
        if match is None:
            raise ValueError(
                "could not locate `dependencies = [...]` in pyproject_npu.toml"
            )
        injected = "".join(f'  "{dep}",\n' for dep in runtime_deps)
        rendered = rendered[: match.start(3)] + injected + rendered[match.start(3) :]

    tomllib.loads(rendered)
    return rendered, pkg_name


def build_wheel(
    repo_root: Path, out_dir: Path, version: str | None
) -> tuple[Path, str, list[str]]:
    """Stage `pyproject.toml`, build the wheel, and restore the source tree."""
    python_dir = repo_root / "python"
    npu_text = (python_dir / "pyproject_npu.toml").read_text(encoding="utf-8")
    cfg = (tomllib.loads(npu_text).get("tool") or {}).get("sglang-npu") or {}
    runtime_deps = [str(d) for d in cfg.get("runtime-dependencies") or []]
    rendered_toml, pkg_name = render_npu_pyproject(npu_text, runtime_deps)
    print(f"NPU runtime dependencies: {runtime_deps}")

    targets = (
        python_dir / "pyproject.toml",
        python_dir / "README.md",
        python_dir / "LICENSE",
    )
    backups = {p: p.read_bytes() if p.exists() else None for p in targets}

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="sglang-npu-build-", dir=out_dir
    ) as tmp_dir:
        try:
            shutil.copyfile(
                repo_root / str(cfg.get("readme") or "README.md"), targets[1]
            )
            shutil.copyfile(repo_root / "LICENSE", targets[2])
            targets[0].write_text(rendered_toml, encoding="utf-8")

            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["SGLANG_BUILD_RUST_EXTS"] = "none"
            if version:
                env["SETUPTOOLS_SCM_PRETEND_VERSION"] = version.lstrip("v")

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "build",
                    "--wheel",
                    "--no-isolation",
                    "--outdir",
                    tmp_dir,
                ],
                cwd=python_dir,
                env=env,
                check=True,
            )
            wheels = list(Path(tmp_dir).glob("*.whl"))
            if len(wheels) != 1:
                raise RuntimeError(f"expected one wheel in {tmp_dir}, found {wheels}")
            destination = out_dir / wheels[0].name
            destination.unlink(missing_ok=True)
            shutil.move(os.fspath(wheels[0]), os.fspath(destination))
            return destination, pkg_name, runtime_deps
        finally:
            for path, original in backups.items():
                if original is not None:
                    path.write_bytes(original)
                else:
                    path.unlink(missing_ok=True)
            shutil.rmtree(python_dir / "build", ignore_errors=True)
            for egg_info in python_dir.glob("*.egg-info"):
                shutil.rmtree(egg_info, ignore_errors=True)


def verify_wheel(
    wheel: Path, expected_name: str, expected_runtime_deps: list[str]
) -> tuple[str, str]:
    """Verify wheel tags, metadata, essential files, and isolated install."""
    with zipfile.ZipFile(wheel) as zf:
        names = set(zf.namelist())
        wheel_meta = BytesParser().parsebytes(
            zf.read(next(n for n in names if n.endswith(".dist-info/WHEEL")))
        )
        if str(wheel_meta["Root-Is-Purelib"]).strip().lower() != "true":
            raise RuntimeError(
                f"expected pure-Python wheel, got {wheel_meta['Root-Is-Purelib']!r}"
            )
        if str(wheel_meta["Tag"]).strip() != "py3-none-any":
            raise RuntimeError(f"expected py3-none-any tag, got {wheel_meta['Tag']!r}")

        meta = BytesParser().parsebytes(
            zf.read(next(n for n in names if n.endswith(".dist-info/METADATA")))
        )
        name, version = str(meta["Name"]), str(meta["Version"])
        if name.lower().replace("_", "-") != expected_name.lower().replace("_", "-"):
            raise RuntimeError(f"expected package {expected_name!r}, found {name!r}")
        if "+" in version:
            raise RuntimeError(
                f"PyPI rejects local versions containing '+': {version!r}"
            )

        requires = {_normalize_req(r) for r in (meta.get_all("Requires-Dist") or [])}
        missing = [
            d for d in expected_runtime_deps if _normalize_req(d) not in requires
        ]
        if missing:
            raise RuntimeError(
                f"wheel METADATA is missing NPU runtime dependencies: {missing}"
            )
        if "sglang/_version.py" not in names or not any(
            n.startswith("sglang/srt/hardware_backend/npu/") for n in names
        ):
            raise RuntimeError(
                "wheel is missing sglang/_version.py or NPU backend files"
            )
        if any(n.startswith("sglang/kernels/aot/") for n in names):
            raise RuntimeError("wheel contains excluded sglang/kernels/aot/ files")

    with tempfile.TemporaryDirectory(prefix="sglang-npu-smoke-") as tmp_dir:
        install_dir = Path(tmp_dir) / "installed"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-compile",
                "--no-deps",
                "--no-index",
                "--target",
                os.fspath(install_dir),
                os.fspath(wheel),
            ],
            check=True,
        )
        smoke = textwrap.dedent(
            f"""
            import importlib.metadata as metadata, sys, types
            from pathlib import Path
            site = Path({os.fspath(install_dir)!r}).resolve()
            sys.path.insert(0, str(site))
            pkg = types.ModuleType("sglang")
            pkg.__package__, pkg.__path__ = "sglang", [str(site / "sglang")]
            sys.modules["sglang"] = pkg
            import sglang.version as version_mod
            assert site in Path(version_mod.__file__).resolve().parents
            assert version_mod.__version__ == {version!r}
            assert metadata.distribution({name!r}).version == {version!r}
            """
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run(
            [sys.executable, "-I", "-c", smoke], cwd=tmp_dir, env=env, check=True
        )

    return name, version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", help="Pin the PEP 440 wheel version (leading 'v' stripped)."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("python/dist"))
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    wheel, pkg_name, runtime_deps = build_wheel(
        repo_root, args.out_dir.resolve(), args.version
    )
    name, version = verify_wheel(wheel, pkg_name, runtime_deps)
    if args.github_output is not None:
        with args.github_output.resolve().open("a", encoding="utf-8") as f:
            f.write(f"wheel_filename={wheel.name}\nwheel_version={version}\n")
    print(f"Prepared {wheel.name} ({name} {version})")


if __name__ == "__main__":
    main()
