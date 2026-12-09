import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import tempfile
from collections import deque
from contextlib import contextmanager
from os import readlink as os_readlink
from pathlib import Path
from typing import List, Optional, Set

MMLU_SHA256 = "2182319e74add5855b87c4abf4136310b900f8d2772460054681feadb7f2c52f"
LEGACY_MODEL_PATH_ENVS = {
    "meta-llama/Llama-3.1-8B-Instruct": "PPU_CI_TARGET_MODEL_PATH",
    "meta-llama/Llama-3.2-1B-Instruct": "PPU_CI_SMALL_MODEL_PATH",
    "lmsys/sglang-EAGLE3-LLaMA3.1-Instruct-8B": "PPU_CI_EAGLE3_MODEL_PATH",
    "z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat": "PPU_CI_DFLASH_MODEL_PATH",
    "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct": "PPU_CI_MLA_MODEL_PATH",
}
PUBLIC_HF_MODELS = tuple(LEGACY_MODEL_PATH_ENVS)


class InvalidInput(ValueError):
    """A diagnostic safe to print on a public runner."""


def is_relative_to(path, other):
    """Lexical containment, including equality, without resolving symlinks."""
    try:
        Path(path).relative_to(other)
    except ValueError:
        return False
    return True


def read_link(path):
    return Path(os_readlink(str(path)))


@contextmanager
def private_paths(label):
    try:
        yield
    except InvalidInput:
        raise
    except (OSError, RuntimeError, ValueError):
        raise InvalidInput(f"Invalid or inaccessible {label}") from None


def mount_path(path, label):
    if any(c in str(path) for c in ',\r\n"'):
        raise InvalidInput(
            f"{label}: mount paths cannot contain commas, quotes or newlines"
        )
    return path


def directory_env(name):
    path = Path(os.environ.get(name, ""))
    if not path.is_absolute():
        raise InvalidInput(f"{name} must be an absolute path")
    with private_paths(name):
        mount_path(path, name)
        path = mount_path(path.resolve(strict=True), name)
        if not path.is_dir():
            raise InvalidInput(f"{name} must be a directory")
    return path


def validate_symlinks(root, label):
    def walk_error(error):
        raise error

    with private_paths(f"symlink in {label}"):
        for directory, dirs, files in os.walk(str(root), onerror=walk_error):
            for name in dirs + files:
                link = Path(directory, name)
                if link.is_symlink() and (
                    read_link(link).is_absolute()
                    or not is_relative_to(link.resolve(strict=True), root)
                ):
                    raise InvalidInput(f"Absolute or escaping symlink in {label}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_wheels(wheels):
    with private_paths("PPU_CI_WHEEL_DIR"):
        manifest = wheels / "SHA256SUMS"
        source = wheels / "source-sha.txt"
        if any(p.is_symlink() for p in (manifest, source, wheels / "runtime-deps")):
            raise InvalidInput("Unexpected symlink in wheel inventory")
        revision = os.environ.get("PPU_CI_SOURCE_SHA")
        if not revision or source.read_bytes() != (revision + "\n").encode():
            raise InvalidInput("Wheel source-sha.txt must match PPU_CI_SOURCE_SHA")
        inventory = {"source-sha.txt": source}
        for wheel in wheels.rglob("*.whl"):
            name = "./" + str(wheel.relative_to(wheels))
            if (
                not re.fullmatch(
                    r"\./(?:runtime-deps/)?[A-Za-z0-9][A-Za-z0-9_.+-]*\.whl", name
                )
                or wheel.is_symlink()
                or not wheel.is_file()
            ):
                raise InvalidInput("Unexpected wheel inventory entry")
            inventory[name] = wheel
        wheel_dirs = {p.parent for p in inventory.values() if p.suffix == ".whl"}
        if wheel_dirs != {wheels, wheels / "runtime-deps"}:
            raise InvalidInput("Wheel inventory needs main and runtime-deps wheels")
        checksums = {}
        for line in manifest.read_text().splitlines():
            match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
            if not match or match[2] in checksums:
                raise InvalidInput("Invalid or duplicate checksum inventory entry")
            checksums[match[2]] = match[1]
        if checksums.keys() != inventory.keys():
            raise InvalidInput(
                "Checksum inventory must list source-sha.txt and every wheel exactly"
            )
        if any(sha256(path) != checksums[name] for name, path in inventory.items()):
            raise InvalidInput("Wheel checksum mismatch")


def valid_model_id(model):
    return (
        isinstance(model, str)
        and re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", model)
        and not {".", ".."}.intersection(model.split("/"))
    )


def requested_models():
    models = list(PUBLIC_HF_MODELS)
    extras = os.environ.get("PPU_CI_EXTRA_HF_MODELS")
    if extras:
        if not os.environ.get("PPU_CI_HF_HUB_DIR"):
            raise InvalidInput("PPU_CI_EXTRA_HF_MODELS requires PPU_CI_HF_HUB_DIR")
        models.extend(extras.split(","))
        slugs = {m.replace("/", "--") for m in models}
        if not all(map(valid_model_id, models)) or len(slugs) != len(models):
            raise InvalidInput("Invalid or duplicate PPU_CI_EXTRA_HF_MODELS entry")
    return models


def resolve_model(model, hub):
    slug = model.replace("/", "--")
    with private_paths(model):
        if hub is None:
            env = LEGACY_MODEL_PATH_ENVS[model]
            source = snapshot = directory_env(env)
            validate_symlinks(source, env)
            target = checkpoint = "/models/" + env.split("_")[2].lower()
            ref = "main"
            mounts = [
                {
                    "source": str(mount_path(source, model)),
                    "target": str(mount_path(target, model)),
                }
            ]
        else:
            repo = (hub / ("models--" + slug)).resolve(strict=True)
            if not repo.is_dir() or not is_relative_to(repo, hub) or repo == hub:
                raise InvalidInput(f"Invalid repository for {model}")
            ref_path = repo / "refs/main"
            ref_file = ref_path.resolve(strict=True)
            if not is_relative_to(ref_file, repo) or not ref_file.is_file():
                raise InvalidInput(f"Invalid refs/main for {model}")
            ref = ref_file.read_text().strip()
            if ref in ("", ".") or ".." in ref or re.search(r"[/\\\s\x00-\x1f]", ref):
                raise InvalidInput(f"Invalid refs/main for {model}")
            entry = repo / "snapshots" / ref
            snapshot = entry.resolve(strict=True)
            target = "/models/" + slug
            if is_relative_to(snapshot, repo):
                snapshots_root = (repo / "snapshots").resolve(strict=True)
                if (
                    entry.is_symlink()
                    or not snapshot.is_dir()
                    or snapshot.parent != snapshots_root
                ):
                    raise InvalidInput(f"Invalid internal snapshot for {model}")
                blobs_candidate = repo / "blobs"
                blobs_dir = None
                if blobs_candidate.exists() or blobs_candidate.is_symlink():
                    if blobs_candidate.is_symlink() or not blobs_candidate.is_dir():
                        raise InvalidInput(f"Invalid blobs directory for {model}")
                    blobs_dir = blobs_candidate.resolve(strict=True)
                referenced_blobs = set()

                def walk_error(error):
                    raise error

                with private_paths(f"symlink in {model}"):
                    for directory, dirs, files in os.walk(
                        str(snapshot), onerror=walk_error
                    ):
                        resolved_dir = Path(directory).resolve(strict=True)
                        for name in dirs + files:
                            link = Path(directory, name)
                            if not link.is_symlink():
                                continue
                            raw_target = read_link(link)
                            if raw_target.is_absolute():
                                raise InvalidInput(
                                    f"Absolute or escaping symlink in {model}"
                                )
                            direct = Path(os.path.normpath(resolved_dir / raw_target))
                            resolved = link.resolve(strict=True)
                            if is_relative_to(direct, snapshot) and is_relative_to(
                                resolved, snapshot
                            ):
                                continue
                            if (
                                blobs_dir is not None
                                and direct.parent == blobs_dir
                                and not direct.is_symlink()
                                and resolved == direct
                                and resolved.is_file()
                            ):
                                referenced_blobs.add(resolved)
                                continue
                            raise InvalidInput(
                                f"Absolute or escaping symlink in {model}"
                            )
                checkpoint = f"{target}/snapshots/{ref}"
                mounts = [
                    {
                        "source": str(mount_path(snapshot, model)),
                        "target": str(mount_path(checkpoint, model)),
                    }
                ]
                for blob in sorted(referenced_blobs, key=lambda p: p.name):
                    mounts.append(
                        {
                            "source": str(mount_path(blob, model)),
                            "target": str(
                                mount_path(f"{target}/blobs/{blob.name}", model)
                            ),
                        }
                    )
            else:
                # Only the snapshot entry may point out of the HF repository.
                if (
                    not is_relative_to(entry.parent.resolve(strict=True), repo)
                    or not entry.is_symlink()
                    or read_link(entry).is_absolute()
                    or is_relative_to(hub, snapshot)
                ):
                    raise InvalidInput(f"Invalid external snapshot symlink for {model}")
                validate_symlinks(snapshot, model)
                checkpoint = target
                mounts = [
                    {
                        "source": str(mount_path(snapshot, model)),
                        "target": str(mount_path(target, model)),
                    }
                ]
        config = snapshot / "config.json"
        if not config.is_file():
            raise InvalidInput(f"Missing config.json for {model}")
        return mounts, checkpoint, {"ref": ref, "config_sha256": sha256(config)}


def resolve_host_mounts(repo):
    repo = mount_path(repo.resolve(strict=True), "source")
    wheels = directory_env("PPU_CI_WHEEL_DIR")
    artifacts = directory_env("PPU_CI_ARTIFACT_DIR")
    cache = directory_env("PPU_CI_EVAL_CACHE")
    if is_relative_to(wheels, repo) or is_relative_to(artifacts, repo):
        raise InvalidInput("Wheels and artifacts must be outside source")
    verify_wheels(wheels)
    validate_symlinks(cache, "PPU_CI_EVAL_CACHE")
    for name in ("test.jsonl", "test.jsonl.sha256"):
        if not (cache / "mmlu" / name).is_file():
            raise InvalidInput(f"Missing eval cache mmlu/{name}")
    hub = (
        directory_env("PPU_CI_HF_HUB_DIR")
        if os.environ.get("PPU_CI_HF_HUB_DIR")
        else None
    )
    mounts, model_map, provenance = [], {}, {}
    for model in requested_models():
        model_mounts, model_map[model], provenance[model] = resolve_model(model, hub)
        mounts.extend(model_mounts)
    roots = [wheels, cache, *(Path(m["source"]) for m in mounts)]
    if hub:
        roots.append(hub)
    if any(is_relative_to(artifacts, root) for root in roots):
        raise InvalidInput("Artifacts must not be inside read-only inputs")
    return dict(
        wheel_dir=str(wheels),
        artifact_parent=str(artifacts),
        eval_cache=str(cache),
        mounts=mounts,
        model_map=model_map,
        provenance=provenance,
    )


def load_ci_register():
    path = Path(__file__).resolve().parents[3] / "python/sglang/test/ci/ci_register.py"
    spec = importlib.util.spec_from_file_location("ci_register", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _blob_has_ppu_registration(content: bytes, registry, blob: Path) -> bool:
    blob.write_bytes(content)
    try:
        regs, _ = registry.ut_parse_one_file(str(blob))
        return any(reg.backend == registry.HWBackend.PPU for reg in regs)
    except (SyntaxError, ValueError):
        pass
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return b"register_ppu_ci" in content
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else fn.attr
                if isinstance(fn, ast.Attribute)
                else None
            )
            if name == "register_ppu_ci":
                return True
    return False


def _imported_kernel_paths(
    content: bytes, current_rel: Optional[str] = None
) -> Set[str]:
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return set()
    pkg_parts = list(Path(current_rel).parts[1:-1]) if current_rel else []
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                if node.level > len(pkg_parts):
                    continue
                module = importlib.util.resolve_name(
                    "." * node.level + module, ".".join(pkg_parts)
                )
            modules.add(module)
            modules.update(f"{module}.{a.name}" for a in node.names if a.name != "*")
    paths = set()
    for module in modules:
        if module != "sglang.kernels" and not module.startswith("sglang.kernels."):
            continue
        rel = Path("python", *module.split(".")).as_posix()
        paths.add(rel + ".py")
        paths.add(rel + "/__init__.py")
    return paths


def _read_rev_file(repo: Path, git: List[str], rev: str, rel: str) -> Optional[bytes]:
    if rev == "WORKTREE":
        path = repo / rel
        if path.is_symlink():
            return os.fsencode(read_link(path))  # Match the Git blob, not its target.
        return path.read_bytes() if path.is_file() else None
    if not subprocess.check_output(
        [*git, "ls-tree", rev, "--", rel], stderr=subprocess.DEVNULL
    ):
        return None
    return subprocess.check_output(
        [*git, "show", f"{rev}:{rel}"], stderr=subprocess.DEVNULL
    )


def _iter_ppu_candidate_test_files(repo: Path, git: List[str], rev: str):
    if rev == "WORKTREE":
        root = repo / "test/registered"
        if not root.is_dir():
            return
        for path in sorted(root.rglob("*.py")):
            if path.name in ("conftest.py", "__init__.py") or not path.is_file():
                continue
            raw = path.read_bytes()
            if b"ppu" in raw.lower():
                yield raw
        return
    proc = subprocess.run(
        [*git, "grep", "-I", "-l", "-z", "-i", "ppu", rev, "--", "test/registered/"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if proc.returncode not in (0, 1):
        raise subprocess.CalledProcessError(proc.returncode, proc.args)
    for entry in filter(None, os.fsdecode(proc.stdout).split("\0")):
        # Output format from `git grep <rev> --`: "<rev>:<path>".
        _, _, rel = entry.partition(":")
        rel = rel or entry
        path = Path(rel)
        if path.suffix != ".py" or path.name in ("conftest.py", "__init__.py"):
            continue
        content = _read_rev_file(repo, git, rev, rel)
        if content is not None:
            yield content


KERNEL_ROOT = "python/sglang/kernels"
JIT_ROOT = f"{KERNEL_ROOT}/jit"
CSRC, INCLUDE = f"{JIT_ROOT}/csrc", f"{JIT_ROOT}/include"
CPP_SUFFIXES = {".cu", ".cuh", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".inl"}
JIT_LITERAL = re.compile(
    rb"""["']([A-Za-z0-9_./-]+\.(?:cuh?|cpp|cc|cxx|hpp|h|inl))["']"""
)
JIT_INCLUDE = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"\r\n]+)[>"]', re.M)


def _kernel_dependency_changed(repo, git, rev, imports, changed_kernels, changed_cpp):
    # Resolve speculative import/include candidates against this revision, not HEAD.
    if rev == "WORKTREE":
        files = {
            p.relative_to(repo).as_posix()
            for p in (repo / KERNEL_ROOT).rglob("*")
            if p.is_symlink() or p.is_file()
        }
    else:
        names = subprocess.check_output(
            [*git, "ls-tree", "-rz", "--name-only", rev, "--", KERNEL_ROOT],
            stderr=subprocess.DEVNULL,
        )
        files = set(filter(None, os.fsdecode(names).split("\0")))

    def walk(roots, dependencies):
        visited = roots & files
        queue = deque(visited)
        while queue:
            rel = queue.popleft()
            content = _read_rev_file(repo, git, rev, rel)
            new = (dependencies(rel, content) & files) - visited
            visited.update(new)
            queue.extend(new)
        return visited

    def jit_paths(names, roots):
        paths = {
            os.path.normpath(os.path.join(root, os.fsdecode(name)))
            for name in names
            for root in roots
        }
        return {p for p in paths if p.startswith(JIT_ROOT + "/")}

    cpp_roots = set()

    def python_imports(rel, content):
        if changed_cpp:
            cpp_roots.update(
                jit_paths(JIT_LITERAL.findall(content), (CSRC, INCLUDE, JIT_ROOT))
            )
        return _imported_kernel_paths(content, rel)

    visited_py = walk(imports, python_imports)
    if changed_kernels & visited_py:
        return True
    if not changed_cpp:
        return False

    cpp_roots.update(
        p
        for p in files
        if p.startswith(CSRC + "/sail/") and Path(p).suffix in CPP_SUFFIXES
    )

    def includes(rel, content):
        return jit_paths(
            JIT_INCLUDE.findall(content), (os.path.dirname(rel), CSRC, INCLUDE)
        )

    visited_cpp = walk(cpp_roots, includes)
    return bool(changed_cpp & visited_cpp)


def detect_ppu_test_changes(repo: Path, base_sha: str, head_rev: str = "HEAD") -> bool:
    registry = load_ci_register()
    git = ["git", "-C", str(repo)]
    worktree = head_rev == "WORKTREE"
    revision = base_sha if worktree else f"{base_sha}...{head_rev}"
    scope = ["--", "test/registered/", KERNEL_ROOT + "/"]
    names = subprocess.check_output(
        [*git, "diff", "--no-renames", "--name-only", "-z", revision, *scope],
        stderr=subprocess.DEVNULL,
    )
    if worktree:
        names += subprocess.check_output(
            [*git, "ls-files", "--others", "--exclude-standard", "-z", *scope],
            stderr=subprocess.DEVNULL,
        )
    changed = sorted(set(filter(None, os.fsdecode(names).split("\0"))))
    changed_tests = [
        name
        for name in changed
        if name.startswith("test/registered/")
        and Path(name).suffix == ".py"
        and Path(name).name not in ("conftest.py", "__init__.py")
    ]
    changed_kernels = {
        name
        for name in changed
        if name.startswith(KERNEL_ROOT + "/")
        and Path(name).suffix in CPP_SUFFIXES | {".py"}
    }
    changed_cpp = {p for p in changed_kernels if Path(p).suffix in CPP_SUFFIXES}
    sail_dispatch = re.compile(
        rb"\bis_sail(?:_runtime)?\b|csrc/sail|hardware_backend[./]sail|platforms[./]sail|HWBackend\.PPU"
    )
    with tempfile.TemporaryDirectory() as tmp:
        blob = Path(tmp) / "test.py"
        for name in changed_tests:
            for rev in (base_sha, head_rev):
                content = _read_rev_file(repo, git, rev, name)
                if content is not None and _blob_has_ppu_registration(
                    content, registry, blob
                ):
                    return True
        if changed_kernels:
            for name in sorted(changed_kernels):
                if name.startswith(CSRC + "/sail/"):
                    return True
                for rev in (base_sha, head_rev):
                    content = _read_rev_file(repo, git, rev, name)
                    if content is not None and sail_dispatch.search(content):
                        return True
            for rev in (base_sha, head_rev):
                imports = set()
                for content in _iter_ppu_candidate_test_files(repo, git, rev):
                    if _blob_has_ppu_registration(content, registry, blob):
                        imports.update(_imported_kernel_paths(content))
                if _kernel_dependency_changed(
                    repo, git, rev, imports, changed_kernels, changed_cpp
                ):
                    return True
    return False


def prepare_model_cache(hub, checkpoints):
    for model, checkpoint in checkpoints.items():
        checkpoint = Path(checkpoint).resolve(strict=True)
        if not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(f"Missing config.json for {model}")
        root = hub / ("models--" + model.replace("/", "--"))
        (root / "refs").mkdir(parents=True)
        (root / "snapshots").mkdir()
        # Hub reads the ref verbatim, including any trailing newline.
        (root / "refs/main").write_text("main")
        (root / "snapshots/main").symlink_to(checkpoint, target_is_directory=True)


def prepare_mmlu_cache(source, destination):
    data = (source / "mmlu/test.jsonl").read_bytes()
    marker = (source / "mmlu/test.jsonl.sha256").read_text()
    if hashlib.sha256(data).hexdigest() != MMLU_SHA256 or marker != MMLU_SHA256 + "\n":
        raise ValueError("MMLU cache checksum mismatch")
    (destination / "mmlu").mkdir(parents=True)
    (destination / "mmlu/test.jsonl").write_bytes(data)
    (destination / "mmlu/test.jsonl.sha256").write_text(marker)


def main():
    from huggingface_hub import hf_hub_download
    from sgl_eval.evals._loader import load_via_prepare
    from sgl_eval.registry import get

    home = Path.home()
    hub = Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("PPU_CI_MODEL_MAP_JSON"):
        checkpoints = json.loads(os.environ["PPU_CI_MODEL_MAP_JSON"])
        if (
            not isinstance(checkpoints, dict)
            or not checkpoints
            or not all(
                valid_model_id(model) and isinstance(path, str) and path.strip()
                for model, path in checkpoints.items()
            )
        ):
            raise ValueError("Invalid PPU_CI_MODEL_MAP_JSON")
    else:
        checkpoints = {
            model: os.environ[key] for model, key in LEGACY_MODEL_PATH_ENVS.items()
        }
    prepare_model_cache(hub, checkpoints)
    for model in checkpoints:
        hf_hub_download(model, "config.json", cache_dir=hub, local_files_only=True)
    prepare_mmlu_cache(Path(os.environ["PPU_CI_EVAL_CACHE"]), home / ".cache/sgl_eval")
    assert get("mmlu").name == "mmlu", "MMLU evaluator must be registered"
    examples = load_via_prepare("mmlu", ("test",), sample_seed=0)(200)
    assert len(examples) == 200, "MMLU must load all 200 evaluation examples"
    print(
        "Offline model references and independent MMLU cache are ready (200 examples)."
    )


def cli():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    mounts = commands.add_parser("resolve-host-mounts")
    mounts.add_argument("--repo", type=Path, required=True)
    detect = commands.add_parser("detect-ppu-tests")
    detect.add_argument("--repo", type=Path, required=True)
    detect.add_argument("--base", required=True)
    detect.add_argument("--head", default="HEAD")
    detect.add_argument("--github-output", type=Path)
    args = parser.parse_args()
    if args.command == "resolve-host-mounts":
        try:
            print(json.dumps(resolve_host_mounts(args.repo)))
        except InvalidInput as error:
            parser.exit(2, f"PPU CI: {error}\n")
        except (OSError, RuntimeError, ValueError):
            parser.exit(2, "PPU CI: Invalid or inaccessible mount input\n")
    elif args.command == "detect-ppu-tests":
        try:
            with private_paths("PR test changes"):
                result = detect_ppu_test_changes(
                    args.repo.resolve(strict=True), args.base, args.head
                )
                line = f"ppu={str(result).lower()}"
                print(line)
                if args.github_output:
                    with args.github_output.open("a") as output:
                        print(line, file=output)
        except InvalidInput as error:
            parser.exit(2, f"PPU CI: {error}\n")
        except (
            OSError,
            RuntimeError,
            ValueError,
            SyntaxError,
            subprocess.SubprocessError,
        ):
            parser.exit(2, "PPU CI: Failed to inspect PR test changes\n")
    else:
        main()


if __name__ == "__main__":
    cli()
