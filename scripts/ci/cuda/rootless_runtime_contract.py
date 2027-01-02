"""Existing read-only Hub source with private generated caches for native GB300 CI.

Model ID and default revision remain native. No copying, staging, repair or
model download is permitted. Cache observations are not loaded-revision proof.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import sysconfig
from pathlib import Path

PRIVATE_PATHS = {
    "XDG_CACHE_HOME": "home/.cache",
    "TMPDIR": "tmp",
    "HF_HOME": "huggingface",
    "HF_MODULES_CACHE": "huggingface/modules",
    "HF_DATASETS_CACHE": "huggingface/datasets",
    "HF_ASSETS_CACHE": "huggingface/assets",
    "HF_XET_CACHE": "huggingface/xet",
    "PIP_CACHE_DIR": "pip",
    "UV_CACHE_DIR": "uv",
    "UV_PYTHON_BIN_DIR": "python-bin",
    "SGLANG_CACHE_DIR": "sglang",
    "SGLANG_DG_CACHE_DIR": "sglang/deep_gemm",
    "SGLANG_CUTE_AOT_CACHE_DIR": "sglang/cute_aot",
    "SGLANG_JIT_CACHE_DIR": "sglang/jit",
    "TORCH_HOME": "torch",
    "TORCHINDUCTOR_CACHE_DIR": "sglang/inductor",
    "TRITON_CACHE_DIR": "sglang/triton",
    "TVM_FFI_CACHE_DIR": "sglang/tvm-ffi",
    "CUDA_CACHE_PATH": "sglang/nv",
    "TILELANG_CACHE_DIR": "sglang/tilelang",
    "HUMMING_CACHE_DIR": "sglang/humming/cache",
    "FLASHINFER_WORKSPACE_BASE": "flashinfer",
    "SGLANG_CUDA_COREDUMP_DIR": "cuda-coredumps",
}
# Preserve the preinstalled toolchains in this job container's writable layer.
IMAGE_TOOLCHAIN_PATHS = {
    "UV_PYTHON_INSTALL_DIR": "/opt/sglang-ci/python",
    "CARGO_HOME": "/opt/sglang-ci/cargo",
    "RUSTUP_HOME": "/opt/sglang-ci/rustup",
}
# Clear image overrides in this shell and in subsequent Actions steps.
CLEARED_VARIABLES = (
    "DEFAULT_MODEL_CACHE_DIR",
    "HF_DATASETS_OFFLINE",
)
SHARED_HUB_VARIABLES = (
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "PYTORCH_TRANSFORMERS_CACHE",
    "PYTORCH_PRETRAINED_BERT_CACHE",
)
REQUIRED_FLAGS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "SGLANG_HF_CACHE_READ_ONLY": "1",
}
NATIVE_MODEL_ID = "Qwen/Qwen3-8B"
NATIVE_TMP_PATHS = {
    "dataset": Path("/tmp/test.jsonl"),
    "evaluation_html": Path("/tmp/gsm8k_Qwen_Qwen3-8B.html"),
    "evaluation_json": Path("/tmp/gsm8k_Qwen_Qwen3-8B.json"),
}


NATIVE_RUST_MODULES = (
    "sglang.srt.rust_extensions._server",
    "sglang.srt.rust_extensions._multimodal",
    "sglang.srt.rust_extensions._scheduler",
    "sglang.srt.mem_cache.rust_tree_core.mem_cache",
    "sglang.srt.mem_cache.rust_tree_core.mem_cache_inspection",
)


def fingerprint_rust_module(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Rust artifact must be a file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def snapshot_rust_artifacts(repo_root):
    """Fingerprint delivered ABI-specific artifacts before editable installation."""
    source = (Path(repo_root) / "python").resolve(strict=True)
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    result = {}
    for name in NATIVE_RUST_MODULES:
        path = source / (name.replace(".", "/") + suffix)
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(source):
            raise ValueError(f"Rust artifact must remain inside the checkout: {path}")
        result[name] = fingerprint_rust_module(path)
    return result


def verify_imported_rust_artifacts(delivered, imported_paths):
    """Require actual imported modules to retain the delivered paths and bytes."""
    if set(delivered) != set(NATIVE_RUST_MODULES) or set(imported_paths) != set(
        delivered
    ):
        raise ValueError(
            "Native Rust artifact inventory does not match the required modules"
        )
    for name, path in imported_paths.items():
        if fingerprint_rust_module(path) != delivered[name]:
            raise ValueError(
                f"Imported Rust module differs from the delivered artifact: {name}"
            )
    return delivered


def absolute_path(value):
    if not value or "\n" in value or "\r" in value or not Path(value).is_absolute():
        raise ValueError(
            "Runtime paths must be nonempty absolute paths without newlines"
        )
    return Path(value).resolve(strict=True)


def validate_work_root(value):
    root = absolute_path(value)
    if Path(value).is_symlink():
        raise ValueError("Private work root must not be a symlink")
    if root.parent != Path("/tmp").resolve() or not root.name.startswith(
        "sglang-rootless."
    ):
        raise ValueError("Expected this job's /tmp/sglang-rootless.* directory")
    if not root.is_dir() or root.stat().st_uid != 1001 or root.stat().st_mode & 0o077:
        raise ValueError("Rootless work directory must be UID1001-owned and private")
    return root


def read_only_path(value, hub=None):
    path = absolute_path(str(value))
    if hub is not None and not path.is_relative_to(hub):
        raise ValueError(f"Shared cache target escapes its Hub: {value}")
    if not os.statvfs(path).f_flag & os.ST_RDONLY:
        raise ValueError(f"Shared source must actually be mounted read-only: {path}")
    if not os.access(path, os.R_OK | (os.X_OK if path.is_dir() else 0)):
        raise ValueError(f"Shared source is not readable: {path}")
    return path


def discover_shared_hub(env):
    # Hub precedence, before private HF_HOME is installed. Legacy Transformers
    # aliases are aligned afterwards; they do not override Hub's canonical root.
    xdg = env.get("XDG_CACHE_HOME") or str(
        Path(env.get("HOME") or Path.home()) / ".cache"
    )
    hf_home = env.get("HF_HOME") or str(Path(xdg) / "huggingface")
    value = (
        env.get("HF_HUB_CACHE")
        or env.get("HUGGINGFACE_HUB_CACHE")
        or str(Path(hf_home) / "hub")
    )
    hub = read_only_path(value)
    if not hub.is_dir():
        raise ValueError("Shared Hub must be an existing directory")
    return hub


def inspect_native_model(hub):
    """Observe native refs/main and require read-only targets; never pin a revision."""
    repo = hub / "models--Qwen--Qwen3-8B"
    for directory in (repo, repo / "refs", repo / "snapshots"):
        if directory.is_symlink() or not read_only_path(directory, repo).is_dir():
            raise ValueError(
                "Native repository/ref/snapshot directories must be real directories"
            )
    ref = read_only_path(repo / "refs/main", repo)
    if not ref.is_file() or ref.stat().st_size > 128:
        raise ValueError("Invalid native model refs/main metadata")
    revision = ref.read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Native refs/main must identify an existing commit snapshot")
    selected = repo / "snapshots" / revision
    if selected.is_symlink():
        raise ValueError("Selected native snapshot must not be a symlink")
    snapshot = read_only_path(selected, repo)
    if not snapshot.is_dir():
        raise ValueError("Native model snapshot is missing")
    required = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
    ]
    index = read_only_path(snapshot / required[-1], repo)
    if not index.is_file() or index.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Invalid native model weight index")
    weight_map = json.loads(index.read_text()).get("weight_map")
    if not isinstance(weight_map, dict) or not 0 < len(weight_map) <= 100000:
        raise ValueError("Native model weight index must be nonempty and bounded")
    for name in ("vocab.json", "merges.txt"):
        if (snapshot / name).exists() or (snapshot / name).is_symlink():
            required.append(name)
    for name in weight_map.values():
        if (
            not isinstance(name, str)
            or not name
            or len(name) > 4096
            or Path(name).is_absolute()
            or ".." in Path(name).parts
        ):
            raise ValueError("Unsafe shard path in native model index")
        required.append(name)
    if len(set(weight_map.values())) > 1024:
        raise ValueError("Native model shard count exceeds inspection bound")
    for name in set(required):
        target = read_only_path(snapshot / name, repo)
        if not target.is_file() or target.stat().st_size == 0:
            raise ValueError(f"Missing/empty native model asset: {name}")
        with target.open("rb") as stream:
            if not stream.read(1):
                raise ValueError(f"Unreadable native model asset: {name}")
    return {
        "model_id": NATIVE_MODEL_ID,
        "requested_revision": None,
        "ref": "main",
        "revision_observed": revision,
        "snapshot": str(snapshot),
        "assets_checked": len(set(required)),
        "scope": "Read-only source targets and structural assets; native CI header validation remains required; not loaded-revision or full-integrity proof",
    }


def validate_environment(env):
    if os.getuid() != 1001 or env.get("USE_VENV") != "0":
        raise ValueError("Rootless runtime requires UID1001 and USE_VENV=0")
    root = validate_work_root(env.get("SGLANG_CI_ROOTLESS_WORK_ROOT"))
    hub = read_only_path(env.get("SGLANG_CI_SHARED_HUB_CACHE"))
    if (
        not hub.is_dir()
        or hub == root
        or hub.is_relative_to(root)
        or root.is_relative_to(hub)
    ):
        raise ValueError("Shared Hub and private work root must be separate")
    for name in SHARED_HUB_VARIABLES:
        if absolute_path(env.get(name)) != hub:
            raise ValueError(f"{name} must identify the discovered shared Hub")
    for name, value in REQUIRED_FLAGS.items():
        if env.get(name) != value:
            raise ValueError(f"{name} must be {value}")
    for variable, relative in PRIVATE_PATHS.items():
        actual = absolute_path(env.get(variable))
        if (
            actual != root / relative
            or not actual.is_dir()
            or not os.access(actual, os.W_OK)
        ):
            raise ValueError(f"{variable} must be the job-owned private directory")
    for name, expected in IMAGE_TOOLCHAIN_PATHS.items():
        actual = absolute_path(env.get(name))
        if (
            actual != Path(expected).resolve(strict=True)
            or not actual.is_dir()
            or actual.is_relative_to(hub)
            or actual.stat().st_uid != 1001
            or not os.access(actual, os.W_OK)
        ):
            raise ValueError(f"{name} must preserve the image's UID1001 toolchain path")
    if env.get("PIP_CONSTRAINT") != "":
        raise ValueError("Rootless runtime must clear image PIP_CONSTRAINT")
    for name in CLEARED_VARIABLES:
        if env.get(name):
            raise ValueError(f"{name} must not override the native private-cache path")
    for name in ("GITHUB_ENV", "GITHUB_PATH"):
        target = absolute_path(env.get(name))
        if (
            target.is_relative_to(hub)
            or not target.is_file()
            or not os.access(target, os.W_OK)
        ):
            raise ValueError(
                f"{name} must be an existing writable Actions command file"
            )
    marker_root = absolute_path(env.get("RUNNER_TEMP"))
    if (
        marker_root.is_relative_to(hub)
        or not marker_root.is_dir()
        or not os.access(marker_root, os.W_OK)
    ):
        raise ValueError("RUNNER_TEMP must be writable outside the shared Hub")
    return root


def prepare(work_root, env):
    if os.getuid() != 1001:
        raise ValueError("Rootless runtime requires UID1001")
    root = validate_work_root(work_root)
    hub = discover_shared_hub(env)
    if root.is_relative_to(hub) or hub.is_relative_to(root):
        raise ValueError("Shared Hub and private work root must be separate")
    source = inspect_native_model(hub)
    values = {name: str(root / relative) for name, relative in PRIVATE_PATHS.items()}
    for directory in set(values.values()):
        Path(directory).mkdir(parents=True, exist_ok=True)
    values.update(
        {
            "SGLANG_CI_ROOTLESS_WORK_ROOT": str(root),
            "SGLANG_CI_ROOTLESS": "1",
            "USE_VENV": "0",
            **IMAGE_TOOLCHAIN_PATHS,
            "PIP_CONSTRAINT": "",
            "SGLANG_CI_NATIVE_TMP_CHECKED": "",
            "SGLANG_CI_SHARED_HUB_CACHE": str(hub),
            **{name: str(hub) for name in SHARED_HUB_VARIABLES},
            **REQUIRED_FLAGS,
            **{name: "" for name in CLEARED_VARIABLES},
        }
    )
    validate_environment(dict(env, **values))
    (root / "model-source-before.json").write_text(json.dumps(source, indent=2) + "\n")
    with Path(env["GITHUB_ENV"]).open("a") as stream:
        for name, value in values.items():
            stream.write(f"{name}={value}\n")
    (root / "env.sh").write_text(
        "".join(
            (
                f"unset {name}\n"
                if name in CLEARED_VARIABLES
                else f"export {name}={shlex.quote(value)}\n"
            )
            for name, value in values.items()
            if name != "SGLANG_CI_NATIVE_TMP_CHECKED"
        )
    )
    return root


def before_suite(env):
    """Refuse native fixed-path reuse; this does not prove namespace isolation."""
    validate_environment(env)
    source = inspect_native_model(Path(env["SGLANG_CI_SHARED_HUB_CACHE"]))
    existing = [
        str(path)
        for path in NATIVE_TMP_PATHS.values()
        if path.exists() or path.is_symlink()
    ]
    if existing:
        raise ValueError(
            f"Native suite requires absent /tmp dataset/report paths; refusing reuse/overwrite: {existing}"
        )
    with Path(env["GITHUB_ENV"]).open("a") as stream:
        stream.write("SGLANG_CI_NATIVE_TMP_CHECKED=1\n")
    return {
        "native_tmp_paths_absent": True,
        "shared_source": source,
        "job_private_tmp_namespace": "Required platform contract; not established by this check",
    }


def observe_native_tmp(env):
    if env.get("SGLANG_CI_NATIVE_TMP_CHECKED") != "1":
        return {
            "observed": False,
            "reason": "before-suite absence check was not completed",
        }
    result = {
        "observed": True,
        "job_private_tmp_namespace": "Required platform contract; not proven by path absence",
    }
    for name, path in NATIVE_TMP_PATHS.items():
        entry = {
            "path": str(path),
            "exists": path.exists(),
            "symlink": path.is_symlink(),
        }
        if path.is_file() and not path.is_symlink():
            entry["size_bytes"] = path.stat().st_size
            if name == "dataset":
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                entry["sha256"] = digest.hexdigest()
        result[name] = entry
    return result


def observe_cache(env):
    """Record cache metadata after the native suite, without resolving remotely."""
    root = validate_environment(env)
    hub = Path(env["HF_HUB_CACHE"]).resolve(strict=True)
    observed = inspect_native_model(hub)
    before_file = root / "model-source-before.json"
    before = json.loads(before_file.read_text())
    return {
        "cache_strategy": "existing shared read-only Hub; private generated caches; no model downloads or staging",
        "hf_home": env["HF_HOME"],
        "hf_hub_cache": str(hub),
        "private_storage_free_bytes": shutil.disk_usage(root).free,
        "source_before": before,
        "source_observed": observed,
        "default_ref_changed": before["revision_observed"]
        != observed["revision_observed"],
        "interpretation": "Observed refs/snapshots only; not proof of exact loaded revision or completed model execution.",
        "network_requested_by_observer": False,
        "model_source_copied": False,
        "native_tmp": observe_native_tmp(env),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=(
            "prepare",
            "environment",
            "before-suite",
            "cache-provenance",
            "rust-artifacts",
        ),
    )
    parser.add_argument("--work-root")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.operation == "prepare":
        print(prepare(args.work_root, os.environ))
    elif args.operation == "rust-artifacts":
        if not args.output:
            parser.error("rust-artifacts requires --output")
        validate_environment(os.environ)
        Path(args.output).write_text(
            json.dumps(snapshot_rust_artifacts(Path.cwd()), indent=2) + "\n"
        )
    elif args.operation == "before-suite":
        print(json.dumps(before_suite(os.environ), indent=2))
    elif args.operation == "cache-provenance":
        if not args.output:
            parser.error("cache-provenance requires --output")
        report = observe_cache(os.environ)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    else:
        print(
            "Validated private rootless environment:", validate_environment(os.environ)
        )


if __name__ == "__main__":
    main()
