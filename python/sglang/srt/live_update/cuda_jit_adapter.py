"""Redirect existing load_jit bindings through verified, immutable leaf artifacts."""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import msgspec

from sglang.srt.live_update import recorder
from sglang.srt.live_update.kernels import (
    KernelAdapter,
    KernelBuild,
    validate_kernel_builds,
)
from sglang.srt.live_update.source_tree import _atomic_write

CUDA_JIT_FAMILY = "cuda_jit"
CUDA_JIT_TOKEN_PREFIX = "cuda_jit:v1:"
CUDA_JIT_INVENTORY_TOKEN = "cuda_jit:inventory:complete"


class JitManifest(msgspec.Struct, frozen=True, kw_only=True):
    spec_id: str
    spec_json: str
    deps: tuple[tuple[str, str], ...]
    digest: str
    so_path: str
    binary_sha256: str
    exports: tuple[str, ...]
    refusal: str = ""

    def build(self, baseline=False):
        return KernelBuild(
            name=f"cuda_jit:{self.spec_id}",
            path=self.so_path,
            digest=self.digest,
            family=CUDA_JIT_FAMILY,
            is_baseline=baseline,
        )


class _ActiveBinding(msgspec.Struct, frozen=True, kw_only=True):
    module: object
    build: KernelBuild
    manifest: JitManifest
    manifest_path: str


class _Bindings:
    def __init__(self):
        self.lock = threading.RLock()
        self.active = {}
        self.resident = {}
        self.baseline_digests = {}
        self.proxies = {}
        self.extra_loads = 0


_RUNTIME = _Bindings()


class _LiveJitModuleProxy:
    def __init__(self, sid):
        self.sid = sid
        self.exports = {}

    def get_function(self, name, query_imports=False):
        if name not in _RUNTIME.active[self.sid].manifest.exports:
            raise AttributeError(name)
        return getattr(self, name)

    def __getattr__(self, name):
        binding = _RUNTIME.active[self.sid]
        if name not in binding.manifest.exports:
            return getattr(binding.module, name)
        if name not in self.exports:

            def invoke(*args, **kwargs):
                return getattr(_RUNTIME.active[self.sid].module, name)(*args, **kwargs)

            from sglang.srt.live_update.cuda_graph import registry

            self.exports[name] = (
                registry.recorded_op(f"cuda_jit/{self.sid}/{name}")(invoke)
                if registry.enabled()
                else invoke
            )
        return self.exports[name]


def _sha256_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_manifest(target, manifest):
    _atomic_write(target, msgspec.json.encode(manifest))
    return target


def _sidecar_path(path):
    return path.with_suffix(".lu_manifest.json")


def load_manifest(path):
    return msgspec.json.decode(path.read_bytes(), type=JitManifest)


def make_manifest_token(sid, path):
    return f"{CUDA_JIT_TOKEN_PREFIX}{sid}:{path}"


def parse_manifest_tokens(tokens):
    found = {}
    for token in tokens:
        if token.startswith(CUDA_JIT_TOKEN_PREFIX):
            sid, _, raw = token[len(CUDA_JIT_TOKEN_PREFIX) :].partition(":")
            path = Path(raw)
            if not sid or not raw or found.setdefault(sid, path) != path:
                raise RuntimeError(f"Conflicting CUDA JIT manifests: {token}")
    return CUDA_JIT_INVENTORY_TOKEN in tokens, found


def compute_spec_id(spec, live_jit_root):
    raw = msgspec.json.encode(spec).replace(os.fsencode(live_jit_root), b"<jit>")
    return hashlib.sha256(raw).hexdigest()


def _manifest(spec, sid, key, so, original=None):
    deps_file = so and so.parent / "sgl_deps.json"
    rows = (
        msgspec.json.decode(deps_file.read_bytes())
        if deps_file and deps_file.exists()
        else []
    )
    deps = tuple(
        ("kernels/jit/" + rel, sha) for anchor, rel, sha in rows if anchor == "kernels"
    )
    sha = _sha256_file(so) if so else ""
    exports = tuple(k for k, _ in spec.wrappers)
    return JitManifest(
        spec_id=sid,
        spec_json=original or msgspec.json.encode(spec).decode(),
        deps=deps,
        so_path=str(so or ""),
        binary_sha256=sha,
        exports=exports,
        digest=f"{key}:{so.parent.name}:{sha}" if so else "",
        refusal=""
        if spec.header_only and exports and deps
        else "Incomplete build provenance",
    )


def _publish(bindings):
    from sglang.kernels.jit.utils.compile import cache as jit_cache

    jit_cache.clear_digest_cache()
    for sid, binding in bindings.items():
        recorder.replace_cuda_jit_spec(
            sid, make_manifest_token(sid, binding.manifest_path)
        )
    _RUNTIME.active.update(bindings)


def _on_load_jit(spec, build_key, published_so, module):
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    folder = recorder.get_out_dir()
    if not folder:
        return module
    sid = compute_spec_id(spec, KERNEL_PATH)
    with _RUNTIME.lock:
        if sid in _RUNTIME.active:
            return _RUNTIME.proxies[sid]
        mf = _manifest(
            spec, sid, build_key, published_so and Path(published_so).resolve()
        )
        identity = hashlib.sha256(msgspec.json.encode(mf)).hexdigest()
        path = _write_manifest(Path(folder, "cuda_jit", identity + ".json"), mf)
        recorder.replace_cuda_jit_spec(sid, make_manifest_token(sid, path))
        if mf.refusal:
            return module
        binding = _ActiveBinding(
            module=module, build=mf.build(True), manifest=mf, manifest_path=str(path)
        )
        _RUNTIME.active[sid] = _RUNTIME.resident[sid, mf.digest] = binding
        _RUNTIME.baseline_digests[sid] = mf.digest
        return _RUNTIME.proxies.setdefault(sid, _LiveJitModuleProxy(sid))


def install_cuda_jit_provenance_hook():
    from sglang.kernels.jit.utils.compile.loader import set_load_hook

    set_load_hook(_on_load_jit)


def _compile(mf, live, staged, artifacts):
    """Run in the build child. The captured BuildSpec already has the target SM."""
    from sglang.kernels.jit.utils.compile import cache, ninja, paths, spec

    paths.KERNEL_PATH = cache.KERNEL_PATH = spec.KERNEL_PATH = staged
    raw = mf.spec_json.replace(str(live), str(staged))
    build = msgspec.json.decode(raw, type=spec.BuildSpec)
    if compute_spec_id(build, staged) != mf.spec_id:
        raise RuntimeError("CUDA specialization identity changed")
    rules = ninja.generate(build)
    key = cache.compute_build_key(build, build_file=rules)
    scope = artifacts / mf.spec_id / key
    scope.mkdir(parents=True, exist_ok=True)
    so = cache.find_prebuilt(scope=scope, module_name=build.module_name)
    if so is None:
        with tempfile.TemporaryDirectory(dir=scope) as tmp:
            directory = Path(tmp)
            ninja.build(spec=build, build_dir=directory, build_file=rules)
            so = cache.commit_build(
                build,
                scope=scope,
                staging=directory,
                dependencies=ninja.scan_dependencies(directory),
            )
    if not so:
        raise RuntimeError(f"CUDA JIT publication failed for {mf.spec_id}")
    candidate = _manifest(build, mf.spec_id, key, so, mf.spec_json)
    if candidate.refusal or candidate.exports != mf.exports:
        raise RuntimeError("Unverified CUDA JIT exports")
    _write_manifest(_sidecar_path(so), candidate)
    return candidate.build()


def _run_child():
    live, staged, artifacts = map(Path, sys.argv[1:])
    jobs = msgspec.json.decode(sys.stdin.buffer.read(), type=list[JitManifest])
    result = [_compile(m, live, staged, artifacts) for m in jobs]
    print(msgspec.json.encode(result).decode())


def _checked(build):
    so = Path(build.path)
    mf = load_manifest(_sidecar_path(so))
    if (
        mf.refusal
        or mf.build() != build
        or mf.binary_sha256 != _sha256_file(so)
        or build.digest.split(":")[-1] != mf.binary_sha256
    ):
        raise RuntimeError(f"CUDA JIT binary or sidecar mismatch: {so}")
    return mf


class CudaJitKernelAdapter(KernelAdapter):
    family = CUDA_JIT_FAMILY

    def __init__(
        self,
        *,
        artifact_root=None,
        live_jit_root=None,
        module_loader=None,
        max_live_reloads=64,
        compiler_timeout_s=300,
    ):
        self.root = Path(artifact_root) if artifact_root else None
        self.live = live_jit_root
        self.load = module_loader
        self.limit = max_live_reloads
        self.timeout = compiler_timeout_s

    def owns(self, path):
        return path.startswith("kernels/jit/") and path.endswith((".cu", ".cuh"))

    def prepare(
        self,
        staged_tree,
        changed_paths,
        active_kernels=(),
        *,
        deadline_s=None,
        undo_inventory=None,
    ):
        complete, tokens = parse_manifest_tokens(active_kernels)
        if undo_inventory is not None:
            # The original journal covers builds active at prepare, not later specializations.
            original_complete, covered = parse_manifest_tokens(undo_inventory)
            if not (complete and original_complete and covered.keys() <= tokens.keys()):
                raise RuntimeError("Incomplete CUDA JIT undo inventory")
            tokens = {sid: path for sid, path in tokens.items() if sid not in covered}
        changed_paths = set(changed_paths)
        jobs, touched = [], set()
        for sid, path in tokens.items():
            mf = load_manifest(path)
            if mf.spec_id != sid or not mf.deps:
                raise RuntimeError(f"Incomplete CUDA JIT provenance: {sid}")
            hits = changed_paths.intersection(dict(mf.deps))
            if hits:
                if mf.refusal:
                    raise RuntimeError(f"Invalid CUDA JIT inventory: {sid}")
                jobs.append(mf)
                touched.update(hits)
        if undo_inventory is not None:
            if not jobs:
                return []
        elif not complete or not jobs or touched != changed_paths:
            raise RuntimeError("Missing active CUDA JIT dependencies")
        live = Path(self.live or (Path(staged_tree.root) / "kernels/jit")).resolve()
        artifacts = self.root or Path(staged_tree.root).parent / "cuda_jit_artifacts"
        artifacts.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=artifacts) as tmp:
            staged = Path(tmp, "jit")
            shutil.copytree(live, staged, ignore=shutil.ignore_patterns("__pycache__"))
            for p in changed_paths:
                (staged / p.removeprefix("kernels/jit/")).write_bytes(
                    staged_tree.read_bytes(p)
                )
            builds = self._compile_batch(
                live, staged, artifacts.resolve(), jobs, deadline_s
            )
        validate_kernel_builds(builds)
        if {b.name for b in builds} != {m.build().name for m in jobs}:
            raise RuntimeError("Incomplete CUDA JIT builds")
        for b in builds:
            mf = _checked(b)
            for path, digest in mf.deps:
                if digest != hashlib.sha256(staged_tree.read_bytes(path)).hexdigest():
                    raise RuntimeError(f"CUDA JIT dependency drift: {path}")
        return builds

    def restore_late(self, builds):
        # A shape first encountered on another TP rank need not be loaded here.
        local = [
            b for b in builds if b.name.removeprefix("cuda_jit:") in _RUNTIME.active
        ]
        if local:
            self.activate(local)
            self.verify(local)

    def _compile_batch(self, live, staged, artifacts, jobs, deadline_s):
        # Only the graph flag belongs in both the baseline and candidate build environments.
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SGLANG_LIVE_UPDATE_")
            or k == "SGLANG_LIVE_UPDATE_CUDA_GRAPH"
        }
        env.update(CUDA_VISIBLE_DEVICES="", MAX_JOBS="4")
        command = [sys.executable, "-P", "-m", __name__, live, staged, artifacts]
        pipe = subprocess.PIPE
        child = subprocess.Popen(
            command,
            env=env,
            stdin=pipe,
            stdout=pipe,
            stderr=pipe,
            start_new_session=True,
        )
        try:
            out, err = child.communicate(
                msgspec.json.encode(jobs),
                timeout=min(deadline_s or self.timeout, self.timeout),
            )
        except BaseException:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise
        if child.returncode:
            raise RuntimeError(err.decode(errors="replace")[-2048:])
        return msgspec.json.decode(out.splitlines()[-1], type=list[KernelBuild])

    def _resolve(self, sid, build, previous):
        resident = _RUNTIME.resident.get((sid, build.digest))
        if resident and resident.build == build:
            if (
                build.is_baseline
                and _RUNTIME.baseline_digests.get(sid, build.digest) != build.digest
            ):
                raise RuntimeError("Stale CUDA JIT baseline")
            return resident
        if build.is_baseline or _RUNTIME.extra_loads >= self.limit:
            raise RuntimeError("Missing baseline or resident module limit exceeded")
        mf = _checked(build)
        if (
            mf.exports != previous.manifest.exports
            or mf.spec_json != previous.manifest.spec_json
        ):
            raise RuntimeError("Changed CUDA JIT ABI")
        from sglang.kernels.jit.utils.compile.loader import _load

        module = self.load(build.path) if self.load else _load(Path(build.path))
        _RUNTIME.extra_loads += 1
        if not all(callable(getattr(module, name)) for name in mf.exports):
            raise RuntimeError("Unresolved kernel export")
        binding = _ActiveBinding(
            module=module,
            build=build,
            manifest=mf,
            manifest_path=str(_sidecar_path(Path(build.path))),
        )
        _RUNTIME.resident[sid, build.digest] = binding
        return binding

    def graph_bindings(self, build):
        """Load the verified module for isolated probes without switching eager calls."""
        sid = build.name.removeprefix("cuda_jit:")
        with _RUNTIME.lock:
            previous = _RUNTIME.active[sid]
            return previous, self._resolve(sid, build, previous)

    def activate(self, builds):
        validate_kernel_builds(builds, allow_baseline=True)
        with _RUNTIME.lock:
            old, new = {}, {}
            for build in builds:
                sid = build.name.removeprefix("cuda_jit:")
                if build.family != self.family or sid not in _RUNTIME.active:
                    raise RuntimeError(f"No active specialization for {build.name}")
                old[sid] = _RUNTIME.active[sid]
                new[sid] = self._resolve(sid, build, old[sid])
            try:
                _publish(new)
            except BaseException:
                _publish(old)
                raise
            return [binding.build for binding in old.values()]

    def verify(self, builds):
        for build in builds:
            binding = _RUNTIME.active.get(build.name.removeprefix("cuda_jit:"))
            if (
                not binding
                or binding.build != build
                or binding.manifest.digest != build.digest
            ):
                raise RuntimeError(f"CUDA JIT binding drift for {build.name}")


class _GraphLibraries:
    """Only GraphStep.finalize may drop TVM's module pin on an idle rank."""

    family = CUDA_JIT_FAMILY

    def graph_kernels(self, builds):
        from sglang.srt.live_update.cuda_graph.spec import KernelRef

        refs = []
        for b in builds:
            sid = b.name.removeprefix("cuda_jit:")
            binding = _RUNTIME.resident.get((sid, b.digest))
            if not binding or binding.build != b:
                return []
            query = getattr(binding.module, "_lu_query_module_function", None)
            if not callable(query) or not (handle := query()):
                return []
            refs.append(KernelRef(name=b.name, func=int(handle)))
        return refs

    def release(self, builds):
        from sglang.kernels.jit.utils.compile.loader import unload_jit

        released = []
        for b in builds:
            sid = b.name.removeprefix("cuda_jit:")
            key = sid, b.digest
            binding = _RUNTIME.resident.get(key)
            if (
                not binding
                or binding.build != b
                or b.is_baseline
                or _RUNTIME.active.get(sid) is binding
            ):
                continue
            unload_jit(binding.module)
            del _RUNTIME.resident[key], binding
            # A non-graph Python reference can still keep the library mapped.
            try:
                with open("/proc/self/maps", encoding="utf-8", errors="ignore") as maps:
                    if any(b.path in line for line in maps):
                        continue
            except OSError:
                continue
            _RUNTIME.extra_loads -= 1
            released.append(b)
        return released


def retire_libraries(step, inverses):
    """Account for eager bindings and the one retained inverse in addition to graph receipts."""
    with _RUNTIME.lock:
        if not _RUNTIME.extra_loads:
            return
        view = step.updater.registry
        live = view.all_live_entries()
        # Do not make an unload decision from a view that excludes a spare
        # generation or a graph owned by another capture scope.
        if not live or set(live) != set(view.entries()):
            return
        bound = {item.build for item in _RUNTIME.active.values()}
        for adapter, previous, _ in inverses:
            if adapter.family == CUDA_JIT_FAMILY:
                bound.update(previous)
        step.finalize(
            adapters=[_GraphLibraries()],
            loaded={item.build: None for item in _RUNTIME.resident.values()},
            active=tuple(bound),
            keep=1,
        )


if __name__ == "__main__":
    _run_child()
