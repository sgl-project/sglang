"""The level of an edit: what applying it takes, over every process of the engine.

The differ names the changed functions, and the stage records say which stages
each one ran in, under the same ``"<file>::<qualname>"`` keys. A function takes
the heaviest level its stages ask for, and an edit the heaviest of its
functions. Functions executed or registered in the HTTP process take a full
restart, Detokenizer edits take a warm restart (Part 2.1), and WeightCacheDaemon
edits take ``Level.WEIGHT`` (Part 2.3).
"""

from __future__ import annotations

import ast
import enum
import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

import msgspec

from sglang.srt.live_update.differ import FileDiff, diff_source
from sglang.srt.live_update.kernels import KernelAdapter
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree, StaleTreeError, _PlanView
from sglang.srt.live_update.state_guard import changed_capacity_writes


class Level(str, enum.Enum):
    """What applying an edit takes, lightest first."""

    SWAP_ONLY = "swap only"
    RUNTIME = "Runtime"
    MODEL_FORWARD = "Model Forward"
    WARM_RESTART = "warm restart"
    WEIGHT = "Weight"
    FULL_RESTART = "full restart"


STAGE_LEVEL: dict[Stage, Level] = {
    Stage.BOOT: Level.WARM_RESTART,
    Stage.LOAD_OTHER: Level.WARM_RESTART,
    Stage.CONSTRUCT: Level.WARM_RESTART,
    Stage.WEIGHTS: Level.WEIGHT,
    Stage.POOLS: Level.WARM_RESTART,
    Stage.BACKENDS: Level.MODEL_FORWARD,
    Stage.GRAPHS: Level.MODEL_FORWARD,
    Stage.POST_CAPTURE: Level.WARM_RESTART,
    Stage.SCHED_INIT: Level.WARM_RESTART,
    Stage.SERVE: Level.RUNTIME,
    Stage.FWD: Level.MODEL_FORWARD,
}

_LEVEL_RANK: dict[Level, int] = {lvl: idx for idx, lvl in enumerate(Level)}


def _max_level(a: Level, b: Level) -> Level:
    return a if _LEVEL_RANK[a] >= _LEVEL_RANK[b] else b


class FileChange(msgspec.Struct, frozen=True, kw_only=True):
    path: str  # relative to the sglang package
    old: Optional[str]  # None for an added file
    new: Optional[str]  # None for a deleted file


class FunctionPlan(msgspec.Struct, frozen=True, kw_only=True):
    function: str  # "<file>::<qualname>"
    level: Level
    stages: dict[Stage, tuple[str, ...]] = {}
    swappable: bool = True


class Plan(msgspec.Struct, frozen=True, kw_only=True):
    level: Level
    rerun: tuple[Stage, ...] = ()
    functions: tuple[FunctionPlan, ...] = ()
    kernel_paths: tuple[str, ...] = ()
    kernel_families: tuple[tuple[str, str], ...] = ()
    reload_weights: bool = False
    invalidate_graph_archive: bool = False
    reenter_event_loop: bool = False
    refused: tuple[str, ...] = ()
    stale: tuple[str, ...] = ()
    graph_stash_op: str = ""
    # Internal REFRESH_BUDGET payload, populated only after all ranks verify.
    group_free_bytes: Optional[int] = None


# Subsystem ownership boundaries relative to python/sglang/
_PARENT_HTTP_PREFIXES: tuple[str, ...] = (
    "__init__.py",
    "srt/live_update/",
    "srt/entrypoints/",
    "srt/managers/tokenizer_",
    "srt/managers/io_struct.py",
    "srt/managers/req_types.py",
    "srt/managers/template_manager.py",
    "srt/managers/multimodal_processor",
    "srt/managers/mm_utils.py",
    "srt/multimodal/",
    "kernels/ops/mm/",
    "srt/hf_transformers/",
    "srt/parser/",
    "srt/function_call/",
    "srt/connector/",
    "srt/session/session_controller.py",
    "srt/ray/",
    "srt/server_args.py",
    "srt/arg_groups/",
    "srt/sampling/sampling_params.py",
    "srt/sampling/sampling_mask.py",
    "srt/sampling/stop_regex.py",
    "srt/models/unlimited_ocr_v2_support/",
    "launch_server.py",
)

_EXTERNAL_IN_PKG_PREFIXES: tuple[str, ...] = (
    "multimodal_gen/",
    "cli/",
    "rust_server/",
    "kernels/aot/",
)

_DETOK_PREFIXES: tuple[str, ...] = (
    "srt/managers/detokenizer_",
    "srt/managers/multi_tokenizer_",
)

_WEIGHT_PRODUCER_PREFIXES: tuple[str, ...] = (
    "srt/model_loader/",
    "srt/weight_cache/",
    "srt/lora/",
    "kernels/ops/quantization/",
    "srt/layers/ple_host_table.py",
    "srt/layers/offloader.py",
    "srt/layers/moe/paged_experts/",
    "srt/model_executor/weight_checker.py",
    "srt/model_executor/model_runner_components/weight_exporter.py",
)

_QUANT_PREFIX = "srt/layers/quantization/"

_PURE_QUANT_FWD_METHODS: frozenset[str] = frozenset(
    {
        "apply",
        "apply_weights",
        "apply_moe_weights",
        "forward",
        "forward_cuda",
        "forward_hip",
        "forward_native",
    }
)

_STARTUP_WARM_PATTERNS: tuple[str, ...] = (
    "kv_cache_configurator.py",
    "memory_pool.py",
    "host_backing.py",
    "state_policy.py",
    "parallel_state.py",
    "process_group.py",
    "custom_all_reduce",
    "environ.py",
)

_CERTIFIED_FORWARD_PREFIXES: tuple[str, ...] = (
    "srt/models/",
    "srt/layers/attention/",
    "srt/layers/moe/",
    "srt/layers/quantization/",
    "srt/layers/rotary_embedding/",
    "srt/layers/layernorm",
    "srt/layers/activation",
    "srt/layers/linear.py",
    "srt/layers/radix_attention.py",
    "srt/layers/logits_processor.py",
    "srt/layers/logprob_processor.py",
    "srt/layers/hyperconnection.py",
    "srt/layers/dp_attention.py",
    "srt/layers/cp/",
    "srt/model_executor/cuda_graph",
    "srt/model_executor/runner/",
    "srt/model_executor/forward_batch_info.py",
    "kernels/ops/",
)

_CERTIFIED_RUNTIME_PREFIXES: tuple[str, ...] = (
    "srt/managers/scheduler.py",
    "srt/managers/scheduler_",
    "srt/managers/schedule_policy.py",
    "srt/managers/schedule_batch.py",
    "srt/managers/prefill_delayer.py",
    "srt/managers/min_free_slots_delayer.py",
    "srt/managers/tp_worker.py",
    "srt/disaggregation/",
    "srt/mem_cache/prefill_budget.py",
    "srt/mem_cache/base_prefix_cache.py",
    "srt/mem_cache/radix_cache.py",
    "srt/mem_cache/chunk_cache.py",
    "srt/mem_cache/hicache",
    "srt/mem_cache/unified_",
    "srt/mem_cache/allocator/",
    "srt/mem_cache/kv/advance.py",
    "srt/mem_cache/kv/alloc/",
    "srt/layers/sampler.py",
    "srt/sampling/",
    "srt/constrained/",
)

_WEIGHT_FUNC_KEYWORDS: tuple[str, ...] = (
    "load_weights",
    "weight_loader",
    "process_weights_after_loading",
    "_after_loading",
    "create_weights",
    "_prepare_weights",
    "pack_weight",
    "_compute_inv_freq",
    "params_mapping",
    "shard_offset",
    "expert_id",
    "unquantized_gemm_shapes",
)


def _is_weight_fn_name(qual: str) -> bool:
    leaf = qual.rsplit(".", 1)[-1]
    if any(k in leaf for k in _WEIGHT_FUNC_KEYWORDS):
        return True
    if leaf.startswith(("_load_", "load_")) and (
        "weight" in leaf or "expert" in leaf or "ckpt" in leaf or "shard" in leaf
    ):
        return True
    return False


def _file_spawns_threads(src: Optional[str]) -> bool:
    if not src or ("Thread(" not in src and "ThreadPoolExecutor(" not in src):
        return False
    try:
        t = ast.parse(src)
    except SyntaxError:
        return True
    for n in ast.walk(t):
        if isinstance(n, ast.Call):
            fn_txt = ast.unparse(n.func)
            if fn_txt.endswith(("Thread", "ThreadPoolExecutor")):
                return True
    return False


def _extract_file_weight_and_init_callees(
    src: Optional[str],
) -> tuple[set[str], set[str]]:
    """Return (callees_of_weight_methods, callees_of_init_methods) inside one file."""
    if not src:
        return set(), set()
    try:
        t = ast.parse(src)
    except SyntaxError:
        return set(), set()

    top_aliases: dict[str, set[str]] = defaultdict(set)
    for top_stmt in t.body:
        if isinstance(top_stmt, ast.ImportFrom):
            for al in top_stmt.names:
                top_aliases[al.asname or al.name].add(al.name)

    fn_callees: dict[str, set[str]] = defaultdict(set)
    weight_roots: set[str] = set()
    init_roots: set[str] = set()

    def walk_defs(body: list[ast.stmt], prefix: str = "") -> None:
        for s in body:
            if isinstance(s, ast.ClassDef):
                walk_defs(s.body, f"{prefix}{s.name}.")
            elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = f"{prefix}{s.name}"
                if _is_weight_fn_name(q):
                    weight_roots.add(q)
                if s.name == "__init__" or s.name.startswith(("init_", "_init_")):
                    init_roots.add(q)
                fn_aliases: dict[str, set[str]] = {
                    k: set(v) for k, v in top_aliases.items()
                }
                for n in ast.walk(s):
                    if isinstance(n, ast.ImportFrom):
                        for al in n.names:
                            fn_aliases.setdefault(al.asname or al.name, set()).add(
                                al.name
                            )
                for n in ast.walk(s):
                    if isinstance(n, ast.Call):
                        if isinstance(n.func, ast.Name):
                            for orig_n in fn_aliases.get(n.func.id) or (n.func.id,):
                                fn_callees[q].add(orig_n)
                        elif isinstance(n.func, ast.Attribute):
                            fn_callees[q].add(n.func.attr)
                            if isinstance(n.func.value, ast.Name):
                                if n.func.value.id in ("self", "cls") and prefix:
                                    fn_callees[q].add(f"{prefix}{n.func.attr}")
                                else:
                                    for recv in fn_aliases.get(n.func.value.id) or (
                                        n.func.value.id,
                                    ):
                                        fn_callees[q].add(f"{recv}.{n.func.attr}")

    walk_defs(t.body)

    def close(roots: set[str]) -> set[str]:
        seen = set(roots)
        work = list(roots)
        while work:
            cur = work.pop()
            for nxt in fn_callees.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    work.append(nxt)
                # Also match ClassName.method by bare method suffix
                for cand in list(fn_callees):
                    if cand.endswith(f".{nxt}") and cand not in seen:
                        seen.add(cand)
                        work.append(cand)
        return seen

    return close(weight_roots), close(init_roots)


def _walk_runtime_ast(node: ast.AST) -> list[ast.AST]:
    """Walk AST skipping ``if TYPE_CHECKING:`` blocks."""
    out: list[ast.AST] = []
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.If):
            cond = cur.test
            if (isinstance(cond, ast.Name) and cond.id == "TYPE_CHECKING") or (
                isinstance(cond, ast.Attribute) and cond.attr == "TYPE_CHECKING"
            ):
                for orelse_stmt in cur.orelse:
                    stack.append(orelse_stmt)
                continue
        out.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _resolve_import_from(
    rel_file: str, level: int, module: Optional[str]
) -> Optional[str]:
    """Resolve absolute ``sglang.*`` or package-relative ``ImportFrom`` to a sub-package dotted path."""
    if level == 0:
        if module and module.startswith("sglang."):
            return module[len("sglang.") :]
        return None
    parts = rel_file.split("/")[:-1]  # package directory segments
    if rel_file.endswith("/__init__.py"):
        up = level - 1
    else:
        up = level - 1
    if up > len(parts):
        return None
    base = parts[: len(parts) - up] if up > 0 else parts
    if module:
        base = base + module.split(".")
    return ".".join(base) if base else None


def _changed_module_assign_names(
    old_src: Optional[str],
    new_src: Optional[str],
    seed_changed: Sequence[str] = (),
) -> set[str]:
    """Return module-level constants and class-body attribute names whose AST changed,
    plus downstream module constants derived from them."""

    def _extract_sigs_and_edges(
        src: Optional[str],
    ) -> tuple[dict[str, list[str]], dict[str, set[str]], set[str]]:
        sigs: dict[str, list[str]] = defaultdict(list)
        edges: dict[str, set[str]] = defaultdict(set)
        mod_vars: set[str] = set()
        if not src:
            return sigs, edges, mod_vars
        try:
            body = ast.parse(src).body
        except SyntaxError:
            return sigs, edges, mod_vars

        for s in body:
            if isinstance(s, ast.ClassDef):
                if (
                    not s.decorator_list
                    and not s.bases
                    and not any(
                        isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))
                        for x in s.body
                    )
                ):
                    for cs in s.body:
                        if isinstance(cs, (ast.Assign, ast.AnnAssign)):
                            cdump = ast.dump(cs)
                            tgts = (
                                cs.targets
                                if isinstance(cs, ast.Assign)
                                else [cs.target]
                            )
                            for t in tgts:
                                if isinstance(t, ast.Name):
                                    sigs[t.id].append(f"cls:{s.name}:{cdump}")
            elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            elif isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                sdump = ast.dump(s)
                val_n = getattr(s, "value", None)
                rhs = (
                    {n.id for n in ast.walk(val_n) if isinstance(n, ast.Name)}
                    if val_n is not None
                    else set()
                )
                tgts = s.targets if isinstance(s, ast.Assign) else [s.target]
                for t in tgts:
                    for sub_t in ast.walk(t):
                        if isinstance(sub_t, ast.Name):
                            mod_vars.add(sub_t.id)
                            sigs[sub_t.id].append(f"mod:{sdump}")
                            for r in rhs:
                                if r != sub_t.id:
                                    edges[r].add(sub_t.id)
            else:
                # Any other top-level executable statement (compound block, mutating call, del):
                # conservatively record its AST dump against assigned/deleted or mutated names.
                sdump = ast.dump(s)
                for sub_n in ast.walk(s):
                    if isinstance(sub_n, ast.Name) and isinstance(
                        sub_n.ctx, (ast.Store, ast.Del)
                    ):
                        sigs[sub_n.id].append(f"stmt:{sdump}")
                    elif (
                        isinstance(sub_n, ast.Call)
                        and isinstance(sub_n.func, ast.Attribute)
                        and isinstance(sub_n.func.value, ast.Name)
                    ):
                        sigs[sub_n.func.value.id].append(f"stmt:{sdump}")
        return sigs, edges, mod_vars

    o_sigs, o_edges, o_mvars = _extract_sigs_and_edges(old_src)
    n_sigs, n_edges, n_mvars = _extract_sigs_and_edges(new_src)
    changed = {k for k in set(o_sigs) | set(n_sigs) if o_sigs.get(k) != n_sigs.get(k)}
    seeds = changed | {s for s in seed_changed if "." not in s and s != "<module>"}
    if not seeds:
        return set()
    dep_graph: dict[str, set[str]] = defaultdict(set)
    for eg in (o_edges, n_edges):
        for k, vset in eg.items():
            dep_graph[k] |= vset
    seen = set(seeds)
    work = list(seeds)
    while work:
        cur = work.pop()
        for nxt in dep_graph.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                work.append(nxt)
    return changed | (seen & (o_mvars | n_mvars))


def _collect_class_qualnames(*srcs: Optional[str]) -> set[str]:
    out: set[str] = set()

    def walk(body: list[ast.stmt], prefix: str = "") -> None:
        for s in body:
            if isinstance(s, ast.ClassDef):
                q = f"{prefix}{s.name}"
                out.add(q)
                walk(s.body, f"{q}.")

    for src in srcs:
        if not src:
            continue
        try:
            walk(ast.parse(src).body)
        except SyntaxError:
            continue
    return out


def _build_intra_file_reverse_callers(
    *sources: Optional[str],
) -> dict[str, set[str]]:
    """Map ``callee_qual -> {caller_quals}`` within the same file (for wrapper propagation)."""
    rev: dict[str, set[str]] = defaultdict(set)
    for src in sources:
        if not src:
            continue
        try:
            t = ast.parse(src)
        except SyntaxError:
            continue
        defs: list[tuple[str, str, ast.AST]] = []

        def collect(body: list[ast.stmt], pfx: str = "") -> None:
            for s in body:
                if isinstance(s, ast.ClassDef):
                    collect(s.body, f"{pfx}{s.name}.")
                elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defs.append((f"{pfx}{s.name}", pfx, s))

        collect(t.body)
        all_quals = {q for q, _, _ in defs}
        for caller_q, pfx, fn_node in defs:
            for n in ast.walk(fn_node):
                if isinstance(n, ast.Call):
                    callee_expr = (
                        n.func.value if isinstance(n.func, ast.Subscript) else n.func
                    )
                    if (
                        isinstance(callee_expr, ast.Name)
                        and callee_expr.id in all_quals
                    ):
                        rev[callee_expr.id].add(caller_q)
                    elif (
                        isinstance(callee_expr, ast.Attribute)
                        and isinstance(callee_expr.value, ast.Name)
                        and callee_expr.value.id in ("self", "cls")
                        and pfx
                    ):
                        cand = f"{pfx}{callee_expr.attr}"
                        if cand in all_quals:
                            rev[cand].add(caller_q)
    return rev


def _expand_intra_file_ancestors(
    qual: str, rev_callers: dict[str, set[str]]
) -> set[str]:
    seen = {qual}
    work = [qual]
    while work:
        cur = work.pop()
        for nxt in rev_callers.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                work.append(nxt)
    return seen


_LOADER_ROOT_BASES: frozenset[str] = frozenset(
    {"BaseModelLoader", "DefaultModelLoader"}
)
_QUANT_ROOT_BASES: frozenset[str] = frozenset(
    {
        "QuantizationConfig",
        "QuantizeMethodBase",
        "LinearMethodBase",
        "FusedMoEMethodBase",
        "KVCacheMethodBase",
        "MambaMethodBase",
        "AttentionMethodBase",
    }
)
_FORWARD_ROOT_BASES: frozenset[str] = frozenset(
    {
        "Module",
        "CustomOp",
        "AttentionBackend",
        "AttentionImpl",
        "MoERunnerBackend",
        "RunnerBackend",
    }
)


class _FileFacts(msgspec.Struct):
    """Local per-file facts only; never share derived importer sets across trees."""

    called: set[str] = msgspec.field(default_factory=set)
    weight_calls: set[str] = msgspec.field(default_factory=set)
    headers: set[str] = msgspec.field(default_factory=set)
    modules: set[str] = msgspec.field(default_factory=set)
    imports: set[str] = msgspec.field(default_factory=set)
    symbols: set[tuple[str, str]] = msgspec.field(default_factory=set)
    exports: dict[tuple[str, str], tuple[str, str]] = msgspec.field(
        default_factory=dict
    )
    bases: list[tuple[str, tuple[str, ...]]] = msgspec.field(default_factory=list)
    has_kernel: bool = False


def _read_verified(rel: str, source: Path | bytes, digest: bytes | None) -> bytes:
    if isinstance(source, bytes):
        return source
    data = source.read_bytes()
    if digest is not None and hashlib.sha256(data).digest() != digest:
        raise StaleTreeError(f"source changed while planning: {rel}")
    return data


class _TreeIndex:
    """Cached cross-file runtime import, re-export, class-hierarchy, and call index."""

    def __init__(
        self, root: Path, file_cache=None, *, view: _PlanView | None = None
    ) -> None:
        self.root = root
        self._file_cache = file_cache if file_cache is not None else {}
        self._incomplete = False
        self.imported_modules: set[str] = set()
        self.module_importers: dict[str, set[str]] = defaultdict(set)
        self.any_importers: dict[str, set[str]] = defaultdict(set)
        self.explicit_symbol_importers: dict[tuple[str, str], set[str]] = defaultdict(
            set
        )
        self.reexports: dict[tuple[str, str], tuple[str, str]] = {}
        self.file_called_attrs: dict[str, set[str]] = defaultdict(set)
        self.weight_called_names: dict[str, set[str]] = defaultdict(set)
        self.file_class_bases: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
        self.file_has_kernel_dec: set[str] = set()
        self.native_header_importers: dict[str, set[str]] = defaultdict(set)
        self.native_include_edges: dict[str, set[str]] = defaultdict(set)
        self.loader_files: set[str] = set()
        self.quant_files: set[str] = set()
        self.forward_class_files: set[str] = set()
        self._build(view)

    def _index_one_file(
        self, rel: str, py_file: Path | bytes, digest: bytes | None = None
    ) -> None:
        if rel.startswith(("test/", "tests/", "srt/live_update/")):
            return
        try:
            entry = self._file_cache.get(rel)
            if digest is None or entry is None or entry[0] != digest:
                data = _read_verified(rel, py_file, digest)
                digest = digest or hashlib.sha256(data).digest()
                if entry is None or entry[0] != digest:
                    entry = (digest, self._parse_file(rel, data.decode("utf-8")))
                    self._file_cache[rel] = entry
            facts = entry[1]
        except OSError:
            self._incomplete = True
            return
        except (SyntaxError, UnicodeError):
            return

        self.file_called_attrs[rel] = facts.called
        if facts.weight_calls:
            self.weight_called_names[rel] = facts.weight_calls
        if facts.has_kernel:
            self.file_has_kernel_dec.add(rel)
        if facts.bases:
            self.file_class_bases[rel] = facts.bases
        for header in facts.headers:
            self.native_header_importers[header].add(rel)
        for name in facts.modules:
            self.module_importers[name].add(rel)
        for name in facts.imports:
            self.any_importers[name].add(rel)
        self.imported_modules.update(facts.imports)
        for symbol in facts.symbols:
            self.explicit_symbol_importers[symbol].add(rel)
        self.reexports.update(facts.exports)

    @staticmethod
    def _parse_file(rel: str, raw: str) -> _FileFacts:
        tree = ast.parse(raw)
        facts = _FileFacts()
        cur_mod = _module_dotted(rel)
        attrs = facts.called
        is_w_file = rel.startswith("srt/model_loader/") or rel.endswith(
            "_weight_loader.py"
        )
        if not is_w_file and any(k in raw for k in _WEIGHT_FUNC_KEYWORDS):
            w_syms, _ = _extract_file_weight_and_init_callees(raw)
            if w_syms:
                facts.weight_calls = w_syms
        local_imp_alias: dict[str, set[str]] = defaultdict(set)
        for sub in _walk_runtime_ast(tree):
            if isinstance(sub, ast.ImportFrom):
                for al in sub.names:
                    if al.asname:
                        local_imp_alias[al.asname].add(al.name)
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                sval = sub.value
                if sval.endswith((".cuh", ".cu", ".cc", ".cpp", ".h", ".hpp")):
                    facts.headers.add(Path(sval).name)
        cls_entries: list[tuple[str, tuple[str, ...]]] = []
        for node in _walk_runtime_ast(tree):
            if isinstance(node, ast.ClassDef):
                bnames: list[str] = []
                for b in node.bases:
                    rb = (
                        b.id
                        if isinstance(b, ast.Name)
                        else b.attr
                        if isinstance(b, ast.Attribute)
                        else ""
                    )
                    if rb:
                        bnames.append(rb)
                        bnames.extend(sorted(local_imp_alias.get(rb, ())))
                cls_entries.append((node.name, tuple(bnames)))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    dstr = ast.unparse(dec)
                    if any(
                        k in dstr
                        for k in ("triton.jit", "cute.kernel", "cute.jit", "flydsl")
                    ):
                        facts.has_kernel = True
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("sglang."):
                        submod = alias.name[len("sglang.") :]
                        facts.imports.add(submod)
                        facts.modules.add(submod)
            elif isinstance(node, ast.ImportFrom):
                submod = _resolve_import_from(rel, node.level, node.module)
                if submod:
                    facts.imports.add(submod)
                    for alias in node.names:
                        if alias.name == "*":
                            facts.modules.add(submod)
                            continue
                        bound = alias.asname or alias.name
                        full_sub = f"{submod}.{alias.name}"
                        facts.imports.add(full_sub)
                        facts.modules.add(full_sub)
                        facts.symbols.add((submod, alias.name))
                        facts.exports[(cur_mod, bound)] = (submod, alias.name)
            elif isinstance(node, ast.Attribute):
                attrs.add(node.attr)
                if is_w_file:
                    facts.weight_calls.add(node.attr)
            elif isinstance(node, ast.Name):
                attrs.add(node.id)
                if is_w_file:
                    facts.weight_calls.add(node.id)
        facts.bases = cls_entries
        return facts

    def _propagate_reexports(self) -> None:
        for (exporter_mod, bound_sym), (orig_mod, orig_sym) in list(
            self.reexports.items()
        ):
            importers = self.explicit_symbol_importers.get((exporter_mod, bound_sym))
            if importers:
                self.explicit_symbol_importers[(orig_mod, orig_sym)] |= set(importers)
            mod_imps = self.module_importers.get(exporter_mod)
            if mod_imps:
                self.module_importers[orig_mod] |= set(mod_imps)

        # Propagate AST class-hierarchy roles across the entire SourceTree!
        loader_cls = set(_LOADER_ROOT_BASES)
        quant_cls = set(_QUANT_ROOT_BASES)
        fwd_cls = set(_FORWARD_ROOT_BASES)
        changed = True
        while changed:
            changed = False
            for entries in self.file_class_bases.values():
                for cname, bnames in entries:
                    if cname not in loader_cls and any(b in loader_cls for b in bnames):
                        loader_cls.add(cname)
                        changed = True
                    if cname not in quant_cls and any(b in quant_cls for b in bnames):
                        quant_cls.add(cname)
                        changed = True
                    if cname not in fwd_cls and any(b in fwd_cls for b in bnames):
                        fwd_cls.add(cname)
                        changed = True

        self.loader_files = set()
        self.quant_files = set()
        self.forward_class_files = set(self.file_has_kernel_dec)
        for rel, entries in self.file_class_bases.items():
            for cname, bnames in entries:
                if cname not in _LOADER_ROOT_BASES and cname in loader_cls:
                    self.loader_files.add(rel)
                if cname not in _QUANT_ROOT_BASES and cname in quant_cls:
                    self.quant_files.add(rel)
                if cname not in _FORWARD_ROOT_BASES and cname in fwd_cls:
                    self.forward_class_files.add(rel)

        # Transitively propagate C++/CUDA `#include` edges to Python JIT wrappers!
        inc_changed = True
        while inc_changed:
            inc_changed = False
            for included_hdr, includers in list(self.native_include_edges.items()):
                cur_py = self.native_header_importers.get(included_hdr, set())
                merged_py = set(cur_py)
                for inc_hdr in includers:
                    merged_py |= self.native_header_importers.get(inc_hdr, set())
                if len(merged_py) > len(cur_py):
                    self.native_header_importers[included_hdr] = merged_py
                    inc_changed = True

    def _build(self, view: _PlanView | None = None) -> None:
        if not self.root.is_dir():
            self._incomplete = True
            return
        # A plan-only view already enumerated and hashed the entire package.
        # Reuse just per-file facts. Construct all reverse edges from scratch.
        if view is None:
            entries = sorted(
                (fp.relative_to(self.root).as_posix(), (None, fp))
                for fp in self.root.rglob("*")
                if fp.is_file()
            )
        else:
            entries = view.files.items()
        inc_re = re.compile(r'#\s*include\s*[<"]([^>"]+)[>"]')
        for rel, (digest, source) in entries:
            if rel.endswith(".py"):
                self._index_one_file(rel, source, digest)
            elif rel.endswith((".cuh", ".cu", ".h", ".hpp", ".cc", ".cpp")):
                if rel.startswith("kernels/aot/"):
                    continue
                entry = self._file_cache.get(rel)
                if digest is None or entry is None or entry[0] != digest:
                    try:
                        data = _read_verified(rel, source, digest)
                    except OSError:
                        self._incomplete = True
                        continue
                    includes = {
                        Path(name).name
                        for name in inc_re.findall(
                            data.decode("utf-8", errors="ignore")
                        )
                    }
                    if digest is not None:
                        self._file_cache[rel] = (digest, includes)
                else:
                    includes = entry[1]
                includer_name = Path(rel).name
                for inc_base in includes:
                    if inc_base and inc_base != includer_name:
                        self.native_include_edges[inc_base].add(includer_name)
        self._propagate_reexports()

    def refresh_files(self, rel_paths: Sequence[str]) -> None:
        target_rels = [r for r in rel_paths if r.endswith(".py")]
        if not target_rels:
            return
        rel_set = set(target_rels)
        mod_set = {_module_dotted(r) for r in target_rels}
        for r in target_rels:
            self.file_called_attrs.pop(r, None)
            self.weight_called_names.pop(r, None)
            self.file_class_bases.pop(r, None)
            self.file_has_kernel_dec.discard(r)
        for s in self.module_importers.values():
            s -= rel_set
        for s in self.any_importers.values():
            s -= rel_set
        for s in self.explicit_symbol_importers.values():
            s -= rel_set
        for s in self.native_header_importers.values():
            s -= rel_set
        for k in [k for k in self.reexports if k[0] in mod_set]:
            self.reexports.pop(k, None)
        for r in target_rels:
            fp = self.root / r
            if fp.is_file():
                self._index_one_file(r, fp)
        self._propagate_reexports()


def _get_tree_index(
    source_tree: SourceTree | _PlanView | None,
) -> _TreeIndex | None:
    if source_tree is None:
        return None
    if isinstance(source_tree, _PlanView):
        built = _TreeIndex(
            source_tree.base_root, source_tree.file_cache, view=source_tree
        )
        return None if built._incomplete else built
    root_path = Path(source_tree.root).resolve()
    if not root_path.is_dir():
        return None
    cached = getattr(source_tree, "_cached_tree_index", None)
    if (
        cached is not None
        and cached.root == root_path
        and len(cached.file_called_attrs) > 64
    ):
        return cached
    built = _TreeIndex(root_path, getattr(source_tree, "_file_index_cache", None))
    if built._incomplete:
        return None
    try:
        setattr(source_tree, "_cached_tree_index", built)
    except Exception:
        pass
    return built


def _module_dotted(rel_py: str) -> str:
    if rel_py.endswith("/__init__.py"):
        return rel_py[: -len("/__init__.py")].replace("/", ".")
    if rel_py.endswith(".py"):
        return rel_py[:-3].replace("/", ".")
    return rel_py.replace("/", ".")


def _matching_kernel_families(
    path: str, kernels: Sequence[KernelAdapter], family: str = ""
) -> list[str]:
    matched: list[str] = []
    for ka in kernels:
        if family:
            if not ka.family or ka.family != family:
                continue
        if ka.owns(path):
            matched.append(ka.family)
    return matched


def plan(
    changes: Sequence[FileChange],
    records: Sequence[StageRecord],
    source_tree: SourceTree | _PlanView | None = None,
    kernels: Sequence[KernelAdapter] = (),
    expected_processes: Sequence[
        tuple[ProcessRole, int] | tuple[ProcessRole, int, int, int]
    ] = (),
    weight_changed: bool = False,
    forward_changed: bool = False,
    backend_certified: bool = False,
    allow_live_runtime: bool = False,
) -> Plan:
    """Plan ``changes`` against the records of every process of the engine."""
    stale_reasons: list[str] = []
    refused_reasons: list[str] = []
    kernel_paths_set: set[str] = set()
    kernel_families_set: set[tuple[str, str]] = set()
    fn_plans: list[FunctionPlan] = []
    rerun_set: set[Stage] = set()

    http_recs = [r for r in records if r.role == ProcessRole.HTTP]
    detok_recs = [r for r in records if r.role == ProcessRole.DETOKENIZER]
    wd_recs = [r for r in records if r.role == ProcessRole.WEIGHT_DAEMON]
    rank_recs = [r for r in records if r.role == ProcessRole.RANK]

    reenter_loop = False
    level = Level.SWAP_ONLY
    for entry in expected_processes:
        if entry[0] == ProcessRole.HTTP:
            present = (
                (entry[0], entry[1]) in {((r.role, r.rank)) for r in records}
                if len(entry) == 2
                else entry in {(r.role, r.rank, r.pid, r.generation) for r in records}
            )
            if not present:
                level = _max_level(level, Level.FULL_RESTART)
    by_role_rank: dict[tuple[ProcessRole, int], StageRecord] = {}
    by_full_id: set[tuple[ProcessRole, int, int, int]] = set()
    for rec in records:
        by_role_rank[(rec.role, rec.rank)] = rec
        by_full_id.add((rec.role, rec.rank, rec.pid, rec.generation))
        if not rec.coverage_complete:
            stale_reasons.append(f"{rec.role.value}[{rec.rank}]: coverage_incomplete")
        if rec.missing:
            miss_str = ",".join(s.value for s in rec.missing)
            stale_reasons.append(
                f"{rec.role.value}[{rec.rank}]: missing_stages({miss_str})"
            )

    for entry in expected_processes:
        if len(entry) == 2:
            exp_role, exp_rank = entry
            present = (exp_role, exp_rank) in by_role_rank
            lbl = f"{exp_role.value}[{exp_rank}]"
        else:
            exp_role, exp_rank, exp_pid, exp_gen = entry
            present = (exp_role, exp_rank, exp_pid, exp_gen) in by_full_id
            lbl = f"{exp_role.value}[{exp_rank}:pid={exp_pid}:gen={exp_gen}]"
        if not present:
            stale_reasons.append(f"missing_process:{lbl}")
            if exp_role == ProcessRole.HTTP:
                level = _max_level(level, Level.FULL_RESTART)

    # Function-level weight provenance covers the engine ONLY when the roster has no
    # stale/missing records, at least one rank exists, and every rank is covered either
    # by its own in-process Stage.WEIGHTS execution or by a complete WeightDaemon record
    # for that rank!
    _ipc_attach_keys = (
        "srt/weight_cache/ipc_loader.py::WeightCacheModelLoader.load_model",
        "srt/weight_cache/ipc_loader.py::IpcModelLoader.load_model",
        "srt/weight_cache/daemon_loader.py::CacheDaemonLoader.load_model",
        "srt/weight_cache/snapshot_loader.py::SnapshotLoader.load_model",
    )
    complete_wd_ranks = {
        w.rank
        for w in wd_recs
        if w.coverage_complete and any(Stage.WEIGHTS in m for m in w.functions.values())
    }
    has_weight_provenance = (
        not stale_reasons
        and bool(rank_recs)
        and all(
            r.coverage_complete
            and (
                (
                    not any(k in r.functions for k in _ipc_attach_keys)
                    and any(Stage.WEIGHTS in m for m in r.functions.values())
                )
                or r.rank in complete_wd_ranks
            )
            for r in rank_recs
        )
    )

    reload_weights = bool(weight_changed) and not has_weight_provenance
    invalidate_archive = bool(forward_changed)

    if stale_reasons:
        level = _max_level(level, Level.WARM_RESTART)

    if not changes:
        if reload_weights and _LEVEL_RANK[level] < _LEVEL_RANK[Level.WEIGHT]:
            level = Level.WEIGHT
        return Plan(
            level=level,
            reload_weights=reload_weights,
            invalidate_graph_archive=invalidate_archive,
            reenter_event_loop=reenter_loop,
            stale=tuple(stale_reasons),
        )

    if changes:
        for r in records:
            if not getattr(r, "monitoring_gap", False):
                continue
            stale_reasons.append(f"monitoring_gap:{r.role.value}[{r.rank}]")
            if r.role == ProcessRole.HTTP:
                level = _max_level(level, Level.FULL_RESTART)
            elif r.role == ProcessRole.WEIGHT_DAEMON:
                reload_weights = True
                invalidate_archive = True
                level = _max_level(level, Level.WEIGHT)
            elif r.role in (ProcessRole.RANK, ProcessRole.DETOKENIZER):
                level = _max_level(level, Level.WARM_RESTART)

    loaded_http = {f for r in http_recs for f in r.loaded_files}
    loaded_detok = {f for r in detok_recs for f in r.loaded_files}
    loaded_rank = {f for r in rank_recs for f in r.loaded_files}
    http_registered = {k for r in http_recs for k in r.registered}
    code_as_data_all = {k for r in records for k in r.code_as_data}
    code_as_data_files = {c.split("::", 1)[0] for c in code_as_data_all}
    http_code_as_data_files = {
        c.split("::", 1)[0] for r in http_recs for c in r.code_as_data
    }
    wd_code_as_data_files = {
        c.split("::", 1)[0] for r in wd_recs for c in r.code_as_data
    }

    t_idx = _get_tree_index(source_tree)

    # Also collect module-scoped imports added across the candidate batch itself
    newly_added_paths: set[str] = {
        ch.path for ch in changes if ch.old is None and ch.new is not None
    }
    candidate_mod_importers: dict[str, set[str]] = defaultdict(set)
    candidate_any_importers: dict[str, set[str]] = defaultdict(set)
    candidate_sym_importers: dict[tuple[str, str], set[str]] = defaultdict(set)
    candidate_called_attrs: dict[str, set[str]] = defaultdict(set)
    for ch in changes:
        if ch.path.endswith(".py") and ch.new:
            try:
                ct = ast.parse(ch.new)
                cattrs = candidate_called_attrs[ch.path]
                for n in _walk_runtime_ast(ct):
                    if isinstance(n, ast.Import):
                        for al in n.names:
                            if al.name.startswith("sglang."):
                                sm = al.name[len("sglang.") :]
                                candidate_mod_importers[sm].add(ch.path)
                                candidate_any_importers[sm].add(ch.path)
                    elif isinstance(n, ast.ImportFrom):
                        sm = _resolve_import_from(ch.path, n.level, n.module)
                        if sm:
                            candidate_any_importers[sm].add(ch.path)
                            for al in n.names:
                                if al.name == "*":
                                    candidate_mod_importers[sm].add(ch.path)
                                    continue
                                full_sm = f"{sm}.{al.name}"
                                candidate_mod_importers[full_sm].add(ch.path)
                                candidate_any_importers[full_sm].add(ch.path)
                                candidate_sym_importers[(sm, al.name)].add(ch.path)
                    elif isinstance(n, ast.Attribute):
                        cattrs.add(n.attr)
                    elif isinstance(n, ast.Name):
                        cattrs.add(n.id)
            except SyntaxError:
                pass

    def _observed_stages(
        recs: list[StageRecord], rel_path: str, qual: str
    ) -> dict[Stage, tuple[str, ...]]:
        key = f"{rel_path}::{qual}"
        nested_pfx = f"{key}.<locals>."
        merged: dict[Stage, tuple[str, ...]] = {}
        for r in recs:
            hit = r.functions.get(key)
            if hit:
                for st, chain in hit.items():
                    merged.setdefault(st, chain)
            for fk, fstages in r.functions.items():
                if fk.startswith(nested_pfx):
                    for st, chain in fstages.items():
                        merged.setdefault(st, chain)
        return merged

    def _callers_of_symbol(sym: str, self_path: str) -> set[str]:
        mod_dot = _module_dotted(self_path)
        top_sym = sym.split(".", 1)[0]
        leaf = sym.rsplit(".", 1)[-1]
        direct_imp = set(candidate_sym_importers.get((mod_dot, top_sym), ()))
        mod_alias_imp = set(candidate_mod_importers.get(mod_dot, ()))
        if t_idx is not None:
            direct_imp |= t_idx.explicit_symbol_importers.get((mod_dot, top_sym), set())
            mod_alias_imp |= t_idx.module_importers.get(mod_dot, set())
        direct_imp.discard(self_path)
        mod_alias_imp.discard(self_path)

        def _file_calls(fpath: str, attr_name: str) -> bool:
            f_attrs = candidate_called_attrs.get(fpath)
            if f_attrs is None and t_idx is not None:
                f_attrs = t_idx.file_called_attrs.get(fpath, set())
            return bool(f_attrs and attr_name in f_attrs)

        out: set[str] = set()
        if "." not in sym:
            out |= direct_imp
            # Also catch `import sglang.pkg.mod as alias; alias.top_sym()`!
            for fpath in mod_alias_imp - direct_imp:
                if _file_calls(fpath, top_sym):
                    out.add(fpath)
            return out
        # For Class.method, require that the importing file also calls `.method(...)`!
        for fpath in direct_imp | mod_alias_imp:
            if _file_calls(fpath, leaf):
                out.add(fpath)
        return out

    for ch in changes:
        p = ch.path
        # Paths outside python/sglang/ (e.g. "../rust/...", "sgl-kernel/...") or standalone subsystems
        if p.startswith(("..", "/")) or p.startswith(_EXTERNAL_IN_PKG_PREFIXES):
            refused_reasons.append(f"{p}: external_or_standalone_component")
            level = _max_level(level, Level.FULL_RESTART)
            continue

        has_unattested_ipc_rank = not has_weight_provenance and any(
            any(k in r.functions for k in _ipc_attach_keys) for r in rank_recs
        )

        # Non-Python package files (.cuh, .cu, .json, .so, etc.)
        if not p.endswith(".py"):
            fams = _matching_kernel_families(p, kernels)
            is_cuda_jit_owned = "cuda_jit" in fams and not p.startswith("kernels/aot/")
            if p.startswith(("kernels/", "jit_kernel/", "srt/")) and not p.startswith(
                _PARENT_HTTP_PREFIXES + _DETOK_PREFIXES
            ):
                invalidate_archive = True
                native_weight_dep = has_unattested_ipc_rank
                if not native_weight_dep and not is_cuda_jit_owned:
                    hdr_name = Path(p).name
                    hdr_stem = Path(p).stem
                    # 1) Direct Stage.WEIGHTS key matching stem (e.g. wrapper function named after header)
                    for r in [*wd_recs, *rank_recs]:
                        for fk, st_map in r.functions.items():
                            if Stage.WEIGHTS in st_map and hdr_stem in fk:
                                native_weight_dep = True
                                break
                        if native_weight_dep:
                            break
                    # 2) Python JIT wrapper files referencing this header (`load_jit(..., cuda_files=[...])`)
                    if not native_weight_dep and t_idx is not None:
                        for wpy in t_idx.native_header_importers.get(hdr_name, ()):
                            if any(
                                fk.startswith(f"{wpy}::") and Stage.WEIGHTS in st_map
                                for r in [*wd_recs, *rank_recs]
                                for fk, st_map in r.functions.items()
                            ):
                                native_weight_dep = True
                                break
                            wmod = _module_dotted(wpy)
                            for cf in t_idx.any_importers.get(wmod, ()):
                                if (
                                    cf in t_idx.loader_files
                                    or cf in t_idx.quant_files
                                    or cf.startswith(_QUANT_PREFIX)
                                ):
                                    wnames = t_idx.weight_called_names.get(cf, ())
                                    if (
                                        cf.startswith(_QUANT_PREFIX)
                                        or hdr_stem in wnames
                                        or Path(wpy).stem in wnames
                                    ):
                                        native_weight_dep = True
                                        break
                            if native_weight_dep:
                                break
                if native_weight_dep:
                    reload_weights = True
                    level = _max_level(level, Level.WEIGHT)
            if is_cuda_jit_owned:
                # Provenance-driven fail-closed CUDA JIT admission across ALL process roles.
                from sglang.srt.live_update.cuda_jit_adapter import (
                    load_manifest as _load_cuda_manifest,
                    parse_manifest_tokens as _parse_cuda_tokens,
                )

                cuda_reason = ""
                affected_sids: set[str] = set()
                http_hit = False
                wd_hit = False
                detok_hit = False

                # ALWAYS inspect non-rank roles (even on file add/delete!) and fail
                # closed if any non-rank role lacks a complete CUDA JIT inventory!
                for role_name, rlist in (
                    ("http", http_recs),
                    ("wd", wd_recs),
                    ("detok", detok_recs),
                ):
                    for r in rlist:
                        inv_ok, tmap = _parse_cuda_tokens(r.loaded_kernels)
                        if not inv_ok:
                            if role_name == "http":
                                http_hit = True
                            elif role_name == "wd":
                                wd_hit = True
                            else:
                                detok_hit = True
                            continue
                        for sid, mpath in sorted(tmap.items()):
                            mf = _load_cuda_manifest(mpath)
                            if mf is None:
                                if role_name == "http":
                                    http_hit = True
                                elif role_name == "wd":
                                    wd_hit = True
                                else:
                                    detok_hit = True
                                continue
                            hits_p = any(dep_rel == p for dep_rel, _ in mf.deps)
                            untrackable_ref = bool(mf.refusal and not mf.deps)
                            if hits_p or untrackable_ref:
                                if role_name == "http":
                                    http_hit = True
                                elif role_name == "wd":
                                    wd_hit = True
                                else:
                                    detok_hit = True

                if ch.old is None or ch.new is None:
                    cuda_reason = "cuda_jit_file_added_or_deleted"
                elif any(c.path.endswith(".py") for c in changes):
                    cuda_reason = "cuda_jit_mixed_python_and_native_edit"
                elif not rank_recs or t_idx is None:
                    cuda_reason = "cuda_jit_missing_rank_or_tree"
                else:
                    rank_sid_digests: list[dict[str, str]] = []
                    for r in rank_recs:
                        inv_ok, tmap = _parse_cuda_tokens(r.loaded_kernels)
                        if not inv_ok:
                            cuda_reason = "cuda_jit_incomplete_inventory"
                            break
                        cur_digests: dict[str, str] = {}
                        for sid, mpath in sorted(tmap.items()):
                            mf = _load_cuda_manifest(mpath)
                            if mf is None:
                                cuda_reason = f"cuda_jit_corrupt_manifest:{sid}"
                                break
                            hits_p = any(dep_rel == p for dep_rel, _ in mf.deps)
                            untrackable_ref = bool(mf.refusal and not mf.deps)
                            if hits_p or untrackable_ref:
                                if mf.refusal:
                                    cuda_reason = f"cuda_jit_ineligible:{sid}:{mf.refusal}"
                                    break
                                affected_sids.add(sid)
                                cur_digests[sid] = mf.digest
                        if cuda_reason:
                            break
                        rank_sid_digests.append(cur_digests)

                    if not cuda_reason and not (http_hit or wd_hit or detok_hit):
                        if not affected_sids:
                            cuda_reason = "cuda_jit_unobserved_source"
                        elif any(d != rank_sid_digests[0] for d in rank_sid_digests[1:]):
                            cuda_reason = "cuda_jit_divergent_rank_bindings"

                # Preserve independent weight-reload obligations even alongside HTTP FULL_RESTART!
                all_rank_stages: set[Stage] = set()
                missing_rank_stage = False
                for sid in sorted(affected_sids):
                    ckey = f"cuda_jit:{sid}"
                    if any(ckey in r.functions for r in http_recs):
                        http_hit = True
                    if any(ckey in r.functions for r in wd_recs):
                        wd_hit = True
                    if any(ckey in r.functions for r in detok_recs):
                        detok_hit = True
                    for r in rank_recs:
                        st_obs = r.functions.get(ckey, {})
                        if not st_obs:
                            missing_rank_stage = True
                        all_rank_stages.update(st_obs.keys())

                if wd_hit or Stage.WEIGHTS in all_rank_stages:
                    reload_weights = True
                    invalidate_archive = True
                    refused_reasons.append(f"{p}: cuda_jit_weight_consumer")
                    level = _max_level(level, Level.WEIGHT)
                if http_hit:
                    refused_reasons.append(f"{p}: cuda_jit_http_consumer")
                    level = _max_level(level, Level.FULL_RESTART)
                elif cuda_reason:
                    refused_reasons.append(f"{p}: {cuda_reason}")
                    level = _max_level(level, Level.WARM_RESTART)
                elif wd_hit or Stage.WEIGHTS in all_rank_stages:
                    pass
                elif (
                    detok_hit
                    or missing_rank_stage
                    or (
                        all_rank_stages
                        & {
                            Stage.BOOT,
                            Stage.LOAD_OTHER,
                            Stage.CONSTRUCT,
                            Stage.POOLS,
                            Stage.POST_CAPTURE,
                            Stage.SCHED_INIT,
                        }
                    )
                ):
                    refused_reasons.append(
                        f"{p}: cuda_jit_startup_detok_or_incomplete_rank_stage"
                    )
                    level = _max_level(level, Level.WARM_RESTART)
                elif all_rank_stages & {Stage.BACKENDS, Stage.GRAPHS, Stage.FWD, Stage.SERVE}:
                    kernel_paths_set.add(p)
                    kernel_families_set.add((p, "cuda_jit"))
                    invalidate_archive = True
                    if Stage.BACKENDS in all_rank_stages:
                        rerun_set.add(Stage.BACKENDS)
                    rerun_set.add(Stage.GRAPHS)
                    if Stage.SERVE in all_rank_stages:
                        reenter_loop = True
                    level = _max_level(level, Level.MODEL_FORWARD)
                else:
                    refused_reasons.append(f"{p}: cuda_jit_no_stage_observation")
                    level = _max_level(level, Level.WARM_RESTART)
            elif (
                fams
                and not p.startswith("kernels/aot/")
                and t_idx is not None
                and bool(rank_recs)
            ):
                kernel_paths_set.add(p)
                for fm in fams:
                    kernel_families_set.add((p, fm))
                invalidate_archive = True
                rerun_set.add(Stage.GRAPHS)
                level = _max_level(level, Level.MODEL_FORWARD)
            elif p.startswith(_PARENT_HTTP_PREFIXES):
                refused_reasons.append(f"{p}: parent_asset")
                level = _max_level(level, Level.FULL_RESTART)
            elif p.startswith("kernels/aot/") or p.endswith(
                (
                    ".so",
                    ".pyd",
                    ".dylib",
                    ".cu",
                    ".cuh",
                    ".cc",
                    ".cpp",
                    ".c",
                    ".h",
                    ".hpp",
                    "CMakeLists.txt",
                )
            ):
                refused_reasons.append(f"{p}: native_or_aot_extension_asset")
                level = _max_level(level, Level.FULL_RESTART)
            else:
                refused_reasons.append(f"{p}: unowned_non_python_asset")
                level = _max_level(level, Level.WARM_RESTART)
            if p in wd_code_as_data_files and ch.old != ch.new:
                reload_weights = True
                invalidate_archive = True
                level = _max_level(level, Level.WEIGHT)
            if p in http_code_as_data_files and ch.old != ch.new:
                refused_reasons.append(f"{p}: code_as_data_changed")
                level = _max_level(level, Level.FULL_RESTART)
            continue

        # OpenAPI route docstrings in srt/entrypoints/ are live HTTP metadata!
        if p.startswith("srt/entrypoints/") and (ch.old or "") != (ch.new or ""):
            level = _max_level(level, Level.FULL_RESTART)
            continue

        fdiff: FileDiff = diff_source(ch.old, ch.new)

        # Source consumed as data can change even when the AST is identical;
        # record the floor without short-circuiting stronger HTTP/weight obligations!
        is_cad_changed = p in code_as_data_files and ch.old != ch.new
        if is_cad_changed:
            if p in wd_code_as_data_files:
                reload_weights = True
                invalidate_archive = True
                level = _max_level(level, Level.WEIGHT)
            if p in http_code_as_data_files:
                level = _max_level(level, Level.FULL_RESTART)
            else:
                level = _max_level(level, Level.WARM_RESTART)
            refused_reasons.append(f"{p}: code_as_data_changed")

        # Pure comment / docstring / formatting no-op (existing files only)!
        if (
            ch.old is not None
            and not is_cad_changed
            and not fdiff.changed
            and not fdiff.added
            and not fdiff.imports
            and not fdiff.kernel_functions
            and not fdiff.refused
        ):
            continue

        # Newly added .py file: NEVER SWAP_ONLY (`pkgutil` / dynamic registries may discover it).
        # Minimum WARM_RESTART for worker-only modules; FULL_RESTART for parent HTTP packages;
        # reload_weights=True for weight/quant/LoRA/config/EntryClass modules.
        if ch.old is None and ch.new is not None:
            if p.startswith(_PARENT_HTTP_PREFIXES):
                level = _max_level(level, Level.FULL_RESTART)
            else:
                level = _max_level(level, Level.WARM_RESTART)
            if (
                p.startswith(_WEIGHT_PRODUCER_PREFIXES)
                or p.startswith(_QUANT_PREFIX)
                or p.startswith("srt/configs/")
                or (p.startswith("srt/models/") and "EntryClass" in ch.new)
            ):
                reload_weights = True
                level = _max_level(level, Level.WEIGHT)
            refused_reasons.append(f"{p}::<file>: new_py_file")
            continue

        # Analyze intra-file weight-loader, init/constructor, and reverse helper call closures
        w_old, init_old = _extract_file_weight_and_init_callees(ch.old)
        w_new, init_new = _extract_file_weight_and_init_callees(ch.new)
        weight_callees = w_old | w_new
        init_callees = init_old | init_new
        intra_rev = _build_intra_file_reverse_callers(ch.old, ch.new)
        spawns_bg_threads = _file_spawns_threads(ch.old) or _file_spawns_threads(ch.new)

        def _transitive_ext_callers(qual_sym: str) -> set[str]:
            res: set[str] = set()
            for anc in _expand_intra_file_ancestors(qual_sym, intra_rev):
                res |= _callers_of_symbol(anc, p)
            return res

        class_quals = _collect_class_qualnames(ch.old, ch.new)
        all_def_names = (
            list(fdiff.changed)
            + [a.qualname for a in fdiff.added]
            + [kf for kf, _ in fdiff.kernel_functions]
            + list(fdiff.refused_functions)
        )

        # Pre-accumulate graph/forward and serving-loop obligations BEFORE any early exit!
        if (
            p.startswith(("srt/", "kernels/"))
            and not p.startswith(_PARENT_HTTP_PREFIXES + _DETOK_PREFIXES)
        ) or fdiff.kernel_functions:
            invalidate_archive = True
        for q in all_def_names:
            r_obs = _observed_stages(rank_recs, p, q)
            if r_obs.keys() & {Stage.BACKENDS, Stage.GRAPHS, Stage.FWD}:
                invalidate_archive = True
            if Stage.SERVE in r_obs:
                reenter_loop = True

        # Check parent HTTP / TokenizerManager / ServerArgs / BootstrapServer ownership
        is_parent_owned = p.startswith(_PARENT_HTTP_PREFIXES)
        if (
            not is_parent_owned
            and (fdiff.changed or fdiff.refused or fdiff.added)
            and any(p in r.loaded_files for r in http_recs)
        ):
            changed_mod_vars = _changed_module_assign_names(
                ch.old,
                ch.new,
                seed_changed=[q for q in all_def_names if q not in class_quals],
            )
            if changed_mod_vars:
                for mv in changed_mod_vars:
                    if any(
                        c.startswith(_PARENT_HTTP_PREFIXES)
                        for c in _callers_of_symbol(mv, p)
                    ):
                        is_parent_owned = True
                        break
        if not is_parent_owned:
            for q in all_def_names:
                fk = f"{p}::{q}"
                if "BootstrapServer" in q or fk in http_registered:
                    is_parent_owned = True
                    break
                # Any executable function/method (including `_private` and `__init__`, excluding
                # `<module>` and ClassDef bodies) observed in HTTP is parent-owned!
                http_st = _observed_stages(http_recs, p, q)
                if http_st and q != "<module>" and q not in class_quals:
                    is_parent_owned = True
                    break
                if q not in class_quals and any(
                    c.startswith(_PARENT_HTTP_PREFIXES)
                    for c in _transitive_ext_callers(q)
                ):
                    is_parent_owned = True
                    break

        # Check weight-production obligation:
        # 1) Direct WEIGHTS / WeightDaemon observations;
        # 2) If any IPC-attaching rank lacks WeightDaemon producer provenance (`not has_weight_provenance`),
        #    fail-closed on any in-package `srt/` edit that could have participated in weight production!
        touches_weight = any(
            (
                q != "<module>"
                and q not in class_quals
                and Stage.WEIGHTS in _observed_stages(wd_recs, p, q)
            )
            or Stage.WEIGHTS in _observed_stages(rank_recs, p, q)
            for q in all_def_names
        ) or (has_unattested_ipc_rank and p.startswith("srt/"))
        is_ast_loader_file = t_idx is not None and p in t_idx.loader_files
        is_ast_quant_file = t_idx is not None and p in t_idx.quant_files
        if not touches_weight:
            if (
                is_ast_loader_file
                or p.startswith(_WEIGHT_PRODUCER_PREFIXES)
                or p.endswith("_weight_loader.py")
            ):
                touches_weight = True
            elif p.startswith("srt/configs/") or p == "srt/hf_transformers/config.py":
                if (
                    p in ("srt/configs/all_configs.py", "srt/hf_transformers/config.py")
                    or ch.old is None
                ):
                    touches_weight = True
            elif p.startswith(_QUANT_PREFIX):
                if fdiff.refused or not fdiff.changed:
                    touches_weight = True
                else:
                    for q in fdiff.changed:
                        leaf = q.rsplit(".", 1)[-1]
                        if leaf not in _PURE_QUANT_FWD_METHODS:
                            touches_weight = True
                            break
            elif is_ast_quant_file:
                for q in all_def_names:
                    leaf = q.rsplit(".", 1)[-1]
                    if (
                        _is_weight_fn_name(q)
                        or any(
                            w in leaf
                            for w in ("pack", "repack", "weight", "scale", "param")
                        )
                        and not leaf.startswith(("apply", "try_apply", "forward"))
                    ):
                        touches_weight = True
                        break
            else:
                if any(
                    _is_weight_fn_name(imp.imported_name or imp.bound_name)
                    for imp in fdiff.imports
                ):
                    touches_weight = True
                for q in all_def_names:
                    leaf = q.rsplit(".", 1)[-1]
                    ext_w_caller = False
                    if t_idx is not None:
                        for anc in _expand_intra_file_ancestors(q, intra_rev):
                            anc_leaf = anc.rsplit(".", 1)[-1]
                            for cfile in _callers_of_symbol(anc, p):
                                if (
                                    cfile in t_idx.loader_files
                                    or cfile.startswith("srt/model_loader/")
                                    or cfile.endswith("_weight_loader.py")
                                ):
                                    ext_w_caller = True
                                    break
                                wnames = t_idx.weight_called_names.get(cfile, ())
                                if anc in wnames or (
                                    "." in anc
                                    and anc_leaf in wnames
                                    and anc_leaf
                                    not in (
                                        "__init__",
                                        "forward",
                                        "apply",
                                        "run",
                                        "get",
                                        "set",
                                        "update",
                                        "items",
                                        "values",
                                        "keys",
                                        "pop",
                                        "append",
                                        "extend",
                                        "copy",
                                        "clear",
                                        "reset",
                                        "close",
                                    )
                                ):
                                    ext_w_caller = True
                                    break
                            if ext_w_caller:
                                break
                    if (
                        _is_weight_fn_name(q)
                        or q in weight_callees
                        or leaf in weight_callees
                        or ext_w_caller
                    ):
                        touches_weight = True
                        break

        if touches_weight:
            reload_weights = True
            invalidate_archive = True
            level = _max_level(level, Level.WEIGHT)

        if is_parent_owned:
            level = _max_level(level, Level.FULL_RESTART)
            if fdiff.refused:
                refused_reasons.extend(f"{p}::{r}" for r in fdiff.refused)
            continue

        if p.startswith(_DETOK_PREFIXES) or any(
            _observed_stages(detok_recs, p, q) for q in all_def_names
        ):
            level = _max_level(level, Level.WARM_RESTART)
            continue

        if any(pat in p for pat in _STARTUP_WARM_PATTERNS) or spawns_bg_threads:
            level = _max_level(level, Level.WARM_RESTART)
            if fdiff.refused:
                refused_reasons.extend(f"{p}::{r}" for r in fdiff.refused)
            continue

        # Triton's JITFunction.run hook records kernels and reachable JIT helpers.
        # A same-file launcher can also prove forward use. Weight use takes priority.
        file_has_wt_obs = any(
            fk.startswith(f"{p}::")
            and fk != f"{p}::<module>"
            and fk.split("::", 1)[1] not in class_quals
            and Stage.WEIGHTS in smap
            for r in (*rank_recs, *wd_recs)
            for fk, smap in r.functions.items()
        )
        for kqual, kfam in fdiff.kernel_functions:
            fams = _matching_kernel_families(p, kernels, family=kfam)
            k_rank_obs = _observed_stages(rank_recs, p, kqual)
            k_wt_obs = (
                Stage.WEIGHTS in _observed_stages(wd_recs, p, kqual)
                or Stage.WEIGHTS in k_rank_obs
            )
            is_wt_kern = (
                k_wt_obs
                or touches_weight
                or file_has_wt_obs
                or p.startswith(_WEIGHT_PRODUCER_PREFIXES)
                or p.startswith(_QUANT_PREFIX)
                or _is_weight_fn_name(kqual)
            )
            if is_wt_kern:
                reload_weights = True
                level = _max_level(level, Level.WEIGHT)
                refused_reasons.append(f"{p}::{kqual}: weight_producing_kernel")
                continue

            fwd_stages = {Stage.FWD, Stage.GRAPHS, Stage.BACKENDS}
            k_fwd_obs = bool(k_rank_obs.keys() & fwd_stages)
            intra_ancs = _expand_intra_file_ancestors(kqual, intra_rev)
            local_launcher_has_fwd_obs = any(
                _observed_stages(rank_recs, p, anc).keys() & fwd_stages
                for anc in intra_ancs
            )
            if fams and (k_fwd_obs or local_launcher_has_fwd_obs):
                kernel_paths_set.add(p)
                for fm in fams:
                    kernel_families_set.add((p, fm))
                invalidate_archive = True
                if Stage.BACKENDS in k_rank_obs or any(
                    Stage.BACKENDS in _observed_stages(rank_recs, p, anc)
                    for anc in intra_ancs
                ):
                    rerun_set.add(Stage.BACKENDS)
                rerun_set.add(Stage.GRAPHS)
                if any(
                    c != p and c.startswith(("srt/managers/", "srt/speculative/"))
                    for c in _transitive_ext_callers(kqual)
                ):
                    reenter_loop = True
                level = _max_level(level, Level.MODEL_FORWARD)
            else:
                reason_tag = (
                    f"unobserved_kernel ({kfam})"
                    if fams
                    else f"uncertified_kernel_family ({kfam})"
                )
                refused_reasons.append(f"{p}::{kqual}: {reason_tag}")
                level = _max_level(level, Level.WARM_RESTART)

        # Handle structural/syntax refusals
        if fdiff.refused:
            refused_reasons.extend(f"{p}::{r}" for r in fdiff.refused)
            level = _max_level(
                level, Level.WEIGHT if touches_weight else Level.WARM_RESTART
            )
            for rf in fdiff.refused_functions:
                rstages = _observed_stages(rank_recs, p, rf)
                fn_plans.append(
                    FunctionPlan(
                        function=f"{p}::{rf}",
                        level=Level.WEIGHT if touches_weight else Level.WARM_RESTART,
                        stages=rstages,
                        swappable=False,
                    )
                )
            continue

        # Handle scoped imports: any import not restricted to swapped functions escalates
        for imp in fdiff.imports:
            if not imp.used_only_by:
                refused_reasons.append(f"{p}: unscoped_import ({imp.bound_name})")
                level = _max_level(level, Level.WARM_RESTART)

        capacity_writes = changed_capacity_writes(p, ch.old or "", ch.new or "")
        if capacity_writes:
            level = _max_level(level, Level.WARM_RESTART)
            refused_reasons.append(
                f"{p}: changed persistent capacity setting(s) {', '.join(capacity_writes)}; "
                "warm restart required"
            )

        # Classify each changed & added swappable function via Observed ∪ Static Consumer Union
        added_by_qual = {a.qualname: a for a in fdiff.added}
        eval_quals = list(fdiff.changed) + [a.qualname for a in fdiff.added]
        for q in eval_quals:
            fk = f"{p}::{q}"
            if fk in code_as_data_all:
                refused_reasons.append(f"{fk}: inspected_as_data_at_startup")
                level = _max_level(level, Level.WARM_RESTART)
                fn_plans.append(
                    FunctionPlan(function=fk, level=Level.WARM_RESTART, swappable=False)
                )
                continue

            obs = _observed_stages(rank_recs, p, q)
            if not obs and q in added_by_qual:
                # Backward BFS over added-helper caller edges: handles arbitrary depth,
                # diamonds, and mutual recursion (`F -> _a <-> _b <- G`) while rejecting
                # unrooted cycles (`_a <-> _b`) and propagating every root's stages.
                bfs_q = [q]
                visited_added: set[str] = {q}
                boundary_roots: set[str] = set()
                valid_dag = True
                while bfs_q and valid_dag:
                    cur = bfs_q.pop()
                    a_info = added_by_qual[cur]
                    if a_info.has_unknown_callers or not a_info.callers:
                        valid_dag = False
                        break
                    for c_q in a_info.callers:
                        if c_q in added_by_qual:
                            if c_q not in visited_added:
                                visited_added.add(c_q)
                                bfs_q.append(c_q)
                        else:
                            boundary_roots.add(c_q)
                if valid_dag and boundary_roots:
                    root_obs_list = [
                        _observed_stages(rank_recs, p, r_q)
                        for r_q in sorted(boundary_roots)
                    ]
                    if all(root_obs_list):
                        merged_obs: dict[Stage, tuple[str, ...]] = {}
                        for ro in root_obs_list:
                            merged_obs.update(ro)
                        obs = merged_obs

            leaf = q.rsplit(".", 1)[-1]
            if (
                q in init_callees
                or leaf in init_callees
                or obs.keys()
                & {
                    Stage.BOOT,
                    Stage.LOAD_OTHER,
                    Stage.CONSTRUCT,
                    Stage.POOLS,
                    Stage.POST_CAPTURE,
                    Stage.SCHED_INIT,
                }
            ):
                flvl = Level.WEIGHT if touches_weight else Level.WARM_RESTART
                level = _max_level(level, flvl)
                fn_plans.append(FunctionPlan(function=fk, level=flvl, stages=obs))
                continue

            ext_callers = _transitive_ext_callers(q)
            has_sched_consumer = Stage.SERVE in obs or any(
                c.startswith(
                    (
                        "srt/managers/",
                        "srt/disaggregation/",
                        "srt/speculative/",
                        "srt/mem_cache/",
                    )
                )
                for c in ext_callers
            )
            has_parent_consumer = any(
                c.startswith(_PARENT_HTTP_PREFIXES) for c in ext_callers
            )
            if has_parent_consumer:
                level = _max_level(level, Level.FULL_RESTART)
                fn_plans.append(
                    FunctionPlan(function=fk, level=Level.FULL_RESTART, stages=obs)
                )
                continue

            has_detok_consumer = any(
                c.startswith(_DETOK_PREFIXES) for c in ext_callers
            )
            if has_detok_consumer:
                flvl = Level.WEIGHT if touches_weight else Level.WARM_RESTART
                level = _max_level(level, flvl)
                fn_plans.append(FunctionPlan(function=fk, level=flvl, stages=obs))
                continue

            # Strict observed-only live-update gate (v2 Final Consensus):
            # Never permit RUNTIME or MODEL_FORWARD by directory prefix when obs == {}!
            # Cold/unobserved worker functions cleanly escalate to WARM_RESTART (or WEIGHT if producer).
            has_tree_and_rank = bool(rank_recs) and t_idx is not None
            has_fwd_obs = has_tree_and_rank and bool(
                obs.keys() & {Stage.BACKENDS, Stage.GRAPHS, Stage.FWD}
            )
            has_serve_obs = has_tree_and_rank and (Stage.SERVE in obs)

            if touches_weight:
                flvl = Level.WEIGHT
            elif capacity_writes:
                flvl = Level.WARM_RESTART
            elif has_fwd_obs:
                flvl = Level.MODEL_FORWARD
                invalidate_archive = True
                if Stage.BACKENDS in obs:
                    rerun_set.add(Stage.BACKENDS)
                rerun_set.add(Stage.GRAPHS)
                if has_sched_consumer:
                    reenter_loop = True
            elif has_serve_obs and not has_fwd_obs:
                flvl = Level.RUNTIME
                reenter_loop = True
            else:
                # Unobserved cold function (`obs == {}`) or missing rank evidence -> fail-closed WARM_RESTART!
                flvl = Level.WARM_RESTART

            level = _max_level(level, flvl)
            fn_plans.append(FunctionPlan(function=fk, level=flvl, stages=obs))

    # Apply roadmap phase gates and reload_weights floor while preserving all orthogonal flags!
    if reload_weights and _LEVEL_RANK[level] < _LEVEL_RANK[Level.WEIGHT]:
        level = Level.WEIGHT

    if reenter_loop and not allow_live_runtime:
        if _LEVEL_RANK[level] < _LEVEL_RANK[Level.WARM_RESTART]:
            level = Level.WARM_RESTART

    if level == Level.MODEL_FORWARD and not backend_certified:
        level = Level.WARM_RESTART

    rerun_tuple: tuple[Stage, ...] = ()
    if level == Level.MODEL_FORWARD:
        ordered_rerun: list[Stage] = []
        if Stage.BACKENDS in rerun_set:
            ordered_rerun.append(Stage.BACKENDS)
        if Stage.GRAPHS in rerun_set or not ordered_rerun:
            ordered_rerun.append(Stage.GRAPHS)
        rerun_tuple = tuple(ordered_rerun)

    return Plan(
        level=level,
        rerun=rerun_tuple,
        functions=tuple(fn_plans),
        kernel_paths=tuple(sorted(kernel_paths_set)),
        kernel_families=tuple(sorted(kernel_families_set)),
        reload_weights=reload_weights,
        invalidate_graph_archive=invalidate_archive,
        reenter_event_loop=reenter_loop,
        refused=tuple(refused_reasons),
        stale=tuple(stale_reasons),
    )
