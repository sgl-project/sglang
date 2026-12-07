import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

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
        for directory, dirs, files in os.walk(root, onerror=walk_error):
            for name in dirs + files:
                link = Path(directory, name)
                if link.is_symlink() and (
                    link.readlink().is_absolute()
                    or not link.resolve(strict=True).is_relative_to(root)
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
        else:
            repo = (hub / ("models--" + slug)).resolve(strict=True)
            if not repo.is_dir() or not repo.is_relative_to(hub) or repo == hub:
                raise InvalidInput(f"Invalid repository for {model}")
            ref_path = repo / "refs/main"
            ref_file = ref_path.resolve(strict=True)
            if not ref_file.is_relative_to(repo) or not ref_file.is_file():
                raise InvalidInput(f"Invalid refs/main for {model}")
            ref = ref_file.read_text().strip()
            if ref in ("", ".") or ".." in ref or re.search(r"[/\\\s\x00-\x1f]", ref):
                raise InvalidInput(f"Invalid refs/main for {model}")
            entry = repo / "snapshots" / ref
            snapshot = entry.resolve(strict=True)
            target = "/models/" + slug
            if snapshot.is_relative_to(repo):
                source = repo  # Keep the snapshot's relative links to blobs/ intact.
                checkpoint = f"{target}/snapshots/{ref}"
            else:
                # Only the snapshot entry may point out of the HF repository.
                if (
                    not entry.parent.resolve(strict=True).is_relative_to(repo)
                    or not entry.is_symlink()
                    or entry.readlink().is_absolute()
                    or hub.is_relative_to(snapshot)
                ):
                    raise InvalidInput(f"Invalid external snapshot symlink for {model}")
                source, checkpoint = snapshot, target
            validate_symlinks(source, model)
        config = snapshot / "config.json"
        if not config.is_file():
            raise InvalidInput(f"Missing config.json for {model}")
        mount = {
            "source": str(mount_path(source, model)),
            "target": str(mount_path(target, model)),
        }
        return mount, checkpoint, {"ref": ref, "config_sha256": sha256(config)}


def resolve_host_mounts(repo):
    repo = mount_path(repo.resolve(strict=True), "source")
    wheels = directory_env("PPU_CI_WHEEL_DIR")
    artifacts = directory_env("PPU_CI_ARTIFACT_DIR")
    cache = directory_env("PPU_CI_EVAL_CACHE")
    if wheels.is_relative_to(repo) or artifacts.is_relative_to(repo):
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
        mount, model_map[model], provenance[model] = resolve_model(model, hub)
        mounts.append(mount)
    roots = [wheels, cache, *(Path(m["source"]) for m in mounts)]
    if hub:
        roots.append(hub)
    if any(artifacts.is_relative_to(root) for root in roots):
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
    spec = importlib.util.spec_from_file_location("ci_register", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def detect_ppu_test_changes(repo: Path, base_sha: str, head_rev: str = "HEAD") -> bool:
    registry = load_ci_register()
    git = ["git", "-C", str(repo)]
    worktree = head_rev == "WORKTREE"
    revision = base_sha if worktree else f"{base_sha}...{head_rev}"
    scope = ["--", "test/registered/"]
    names = subprocess.check_output(
        [*git, "diff", "--no-renames", "--name-only", "-z", revision, *scope]
    )
    if worktree:
        names += subprocess.check_output(
            [*git, "ls-files", "--others", "--exclude-standard", "-z", *scope]
        )
    with tempfile.TemporaryDirectory() as tmp:
        blob = Path(tmp) / "test.py"
        for name in filter(None, os.fsdecode(names).split("\0")):
            path = Path(name)
            if path.suffix != ".py" or path.name in ("conftest.py", "__init__.py"):
                continue
            for rev in (base_sha, head_rev):
                if rev == "WORKTREE":
                    if not (repo / path).is_file():
                        continue
                    content = (repo / path).read_bytes()
                else:
                    if not subprocess.check_output([*git, "ls-tree", rev, "--", name]):
                        continue  # Added or deleted file.
                    content = subprocess.check_output([*git, "show", f"{rev}:{name}"])
                blob.write_bytes(content)
                regs, _ = registry.ut_parse_one_file(str(blob))
                if any(reg.backend == registry.HWBackend.PPU for reg in regs):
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
        result = detect_ppu_test_changes(args.repo, args.base, args.head)
        line = f"ppu={str(result).lower()}"
        print(line)
        if args.github_output:
            with args.github_output.open("a") as output:
                print(line, file=output)
    else:
        main()


if __name__ == "__main__":
    cli()
