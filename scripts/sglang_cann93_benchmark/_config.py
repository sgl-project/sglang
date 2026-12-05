"""SGLang (CANN 9.3 / Ascend 950) 环境配置与 `sglang.benchmark.offline_throughput` 参数构造。

构造纯 Prefill 测试命令，使用 SGLang 原生 Engine 与 Scheduler。
自动完成 CANN 9.3 环境探测、bisheng C++20 头文件预检、子进程源码透传与 Engram Offload 回退。
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

DEFAULT_MODEL_NAME = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

ASCEND_CANN93_ENV: dict[str, str] = {
    "HCCL_BUFFSIZE": "400",
    "DEEPEP_HCCL_BUFFSIZE": "400",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "ASCEND_USE_FIA": "1",
    "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ": "1",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "16",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "2048",
    "SGLANG_DSV4_FP4_EXPERTS": "True",
    "SGLANG_DSV4_NATIVE_ATTN": "0",
    "SGLANG_DSV4_DBG_ATTN": "1",
    "SGLANG_SHALLOW_FUSED_ROPE_FQ4": "0",
    "SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS": "0",
    # PR #123: pure-prefill uses the legacy MQSMLA operator and packed KV rows.
    "SGLANG_NPU_DSV41_MQSMLA": "1",
    "SGLANG_OPT_USE_OVERLAP_STORE_CACHE": "False",
    "SGLANG_DISABLE_OVERLAP_AFTER_PREFILL": "0",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_FP8_WO_A_GEMM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "SGLANG_OPT_USE_HC_TRITON": "0",
    "SGLANG_OPT_USE_HC_TILELANG": "0",
    "SGLANG_COMPRESSOR_PREFILL_USE_TRITON": "1",
    "SGLANG_COMPRESSOR_DECODE_USE_TRITON": "1",
    "SGLANG_NPU_DSV4_TAIL_READER_GRAPH_LAYERS": "",
    "SGLANG_NPU_TAIL_SPARSE_GRAPH": "0",
    "TASK_QUEUE_ENABLE": "1",
    "OMP_NUM_THREADS": "1",
}

_SITECUSTOMIZE_CODE = """\
import importlib.machinery
import importlib.util
import json
import os
import sys

if _sgl_py := os.environ.get("SGLANG_PYTHON_ROOT"):
    while _sgl_py in sys.path:
        sys.path.remove(_sgl_py)
    sys.path.insert(0, _sgl_py)
    sys.meta_path[:] = [
        f
        for f in sys.meta_path
        if not (
            "editable" in type(f).__name__.lower()
            and "sglang" in getattr(f, "__module__", "").lower()
        )
    ]

if _raw_env := os.environ.get("BENCH_BISHENG_ENV_JSON"):
    for _k, _v in json.loads(_raw_env).items():
        if _v:
            os.environ[_k] = _v
        else:
            os.environ.pop(_k, None)

# Multiple checkouts can leave benchmark hooks on PYTHONPATH. Track real file
# identities across the chain so hooks cannot load one another indefinitely.
_seen = sys.__dict__.setdefault("_sglang_bench_sitecustomize_seen", set())
_seen.add(os.path.normcase(os.path.realpath(__file__)))
for _path in sys.path.copy():
    if not _path:
        continue
    _spec = importlib.machinery.PathFinder.find_spec("sitecustomize", [_path])
    if _spec is None or _spec.loader is None or _spec.origin is None:
        continue
    _origin = os.path.normcase(os.path.realpath(_spec.origin))
    if _origin in _seen:
        continue
    _seen.add(_origin)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    break
"""


def resolve_model_path(model_name: str) -> str:
    if model_name == DEFAULT_MODEL_NAME:
        override = os.environ.get("MODEL_PATH") or os.environ.get("DEEPINFER_HF_MODEL_DIR")
        if override:
            model_name = override
    path = Path(model_name).expanduser()
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(model_name))
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"HF checkpoint requires config.json: {path}")
    return str(path.resolve())


def _ensure_valid_ascend_env() -> None:
    """若当前环境未设置 ASCEND_HOME_PATH 或指向不存在的路径，自动探测修复。"""
    cur = os.environ.get("ASCEND_HOME_PATH", "")
    if cur and Path(cur).is_dir():
        return
    candidates = [
        os.environ.get("CANN_RUNTIME_HOME", ""),
        os.environ.get("ASCEND_TOOLKIT_HOME", ""),
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann-9.3.0",
        "/usr/local/Ascend/cann",
        "/usr/local/Ascend/latest",
    ]
    ascend_base = Path("/usr/local/Ascend")
    if ascend_base.is_dir():
        candidates.extend(str(p) for p in sorted(ascend_base.glob("cann*"), reverse=True))
    for cand in candidates:
        if cand and Path(cand).is_dir():
            root = str(Path(cand).resolve()) if not Path(cand).is_symlink() else cand
            os.environ["ASCEND_HOME_PATH"] = root
            os.environ["ASCEND_TOOLKIT_HOME"] = root
            if (Path(root) / "opp").is_dir():
                os.environ.setdefault("ASCEND_OPP_PATH", str(Path(root) / "opp"))
            return


def _install_sitecustomize_hook(py_root_str: str) -> str:
    """生成轻量 sitecustomize.py 置顶进 PYTHONPATH，确保 Engine spawn 的所有子进程均优先加载指定 SGLang 源码并保持 bisheng 头文件环境。"""
    work_base = Path(os.environ.get("WORK_DIR") or (Path(__file__).resolve().parent / ".work-cann930"))
    hook_dir = work_base / "bench_site"
    try:
        hook_dir.mkdir(parents=True, exist_ok=True)
        sc_file = hook_dir / "sitecustomize.py"
        if not sc_file.is_file() or sc_file.read_text(encoding="utf-8") != _SITECUSTOMIZE_CODE:
            sc_file.write_text(_SITECUSTOMIZE_CODE, encoding="utf-8")
    except OSError:
        hook_dir = Path(tempfile.gettempdir()) / f"sglang-bench-site-{os.getuid() if hasattr(os, 'getuid') else 0}"
        hook_dir.mkdir(parents=True, exist_ok=True)
        (hook_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE_CODE, encoding="utf-8")
    os.environ["SGLANG_PYTHON_ROOT"] = py_root_str
    return str(hook_dir.resolve())


def configure_sglang_path(sglang_path: str | None = None) -> str | None:
    """支持通过 --sglang-path 或环境变量 SGLANG_PATH 指定 SGLang 源码目录，并透传给 Engine 所有子进程。"""
    raw = (sglang_path or os.environ.get("SGLANG_PATH", "")).strip()
    if not raw:
        repo_cand = Path(__file__).resolve().parents[2]
        if (repo_cand / "python" / "sglang" / "__init__.py").is_file():
            raw = str(repo_cand)
        else:
            return None
    cand = Path(raw).expanduser().resolve()
    if (cand / "python" / "sglang" / "__init__.py").is_file():
        py_root = cand / "python"
    elif (cand / "sglang" / "__init__.py").is_file():
        py_root = cand
    else:
        raise FileNotFoundError(
            f"SGLANG_PATH={raw!r} 下未找到 sglang/__init__.py 或 python/sglang/__init__.py"
        )
    py_root_str = str(py_root)
    hook_dir_str = _install_sitecustomize_hook(py_root_str)
    os.environ["SGLANG_PATH"] = py_root_str
    cur_pp = [
        p
        for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if p and p not in (py_root_str, hook_dir_str)
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join([hook_dir_str, py_root_str, *cur_pp])
    for entry in (py_root_str, hook_dir_str):
        if entry in sys.path:
            sys.path.remove(entry)
    sys.path.insert(0, py_root_str)
    sys.meta_path[:] = [
        finder
        for finder in sys.meta_path
        if not (
            "editable" in type(finder).__name__.lower()
            and "sglang" in getattr(finder, "__module__", "").lower()
        )
    ]
    return py_root_str


def _probe_npu_engram_offload() -> tuple[bool, str]:
    """探测当前环境是否具备 NPU Engram Host Offload 所需的 memfabric_hybrid (Offload.join/synchronize)。"""
    if importlib.util.find_spec("memfabric_hybrid") is None:
        for base in (Path("/usr/local/memfabric_hybrid"), Path("/usr/local/Ascend/memfabric_hybrid")):
            if not base.is_dir():
                continue
            for init_py in base.rglob("memfabric_hybrid/__init__.py"):
                pkg_parent = str(init_py.parent.parent.resolve())
                cur_pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != pkg_parent]
                os.environ["PYTHONPATH"] = os.pathsep.join([pkg_parent, *cur_pp])
                if pkg_parent not in sys.path:
                    sys.path.insert(0, pkg_parent)
                break
    spec = importlib.util.find_spec("memfabric_hybrid")
    if spec is None or spec.origin is None:
        return False, "No module named 'memfabric_hybrid'"

    lib_dir = Path(spec.origin).parent / "lib"
    if lib_dir.is_dir():
        ld_parts = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
        if str(lib_dir) not in ld_parts:
            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([str(lib_dir), *ld_parts])

    try:
        from memfabric_hybrid import offload  # type: ignore[import-not-found]
    except Exception as exc:
        return False, f"memfabric_hybrid.offload import failed: {exc}"

    offload_cls = getattr(offload, "Offload", None)
    if offload_cls is None or not (hasattr(offload_cls, "join") and hasattr(offload_cls, "synchronize")):
        return False, "memfabric_hybrid.offload.Offload lacks join/synchronize"
    return True, "ok"


def _auto_configure_bisheng_cxx_env() -> None:
    """预检并锁定 DeepGEMM-Ascend bisheng C++20 JIT 头文件环境，消除内置 c++/11 与 GCC 13 <utility> 冲突。"""
    ascend_home = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME") or ""
    bisheng = Path(ascend_home) / "bin" / "bisheng" if ascend_home else None
    if bisheng is None or not bisheng.is_file():
        found = shutil.which("bisheng")
        bisheng = Path(found) if found else None
    if bisheng is None or not bisheng.is_file():
        return

    def _strip_cxx(raw: str) -> str:
        return os.pathsep.join(p for p in raw.split(os.pathsep) if p and "/c++/" not in p)

    cpath_base = _strip_cxx(os.environ.get("CPATH", ""))
    cplus_base = _strip_cxx(os.environ.get("CPLUS_INCLUDE_PATH", ""))
    cinc_base = _strip_cxx(os.environ.get("C_INCLUDE_PATH", ""))

    def _join(prefix: list[str], tail: str) -> str:
        parts = [*prefix, *([tail] if tail else [])]
        return os.pathsep.join(parts)

    candidates: list[tuple[str, dict[str, str | None]]] = []
    for ver in ("13", "12"):
        cxx_dir = Path(f"/usr/include/c++/{ver}")
        if cxx_dir.is_dir():
            dirs = [str(cxx_dir)]
            arch_dir = Path(f"/usr/include/aarch64-linux-gnu/c++/{ver}")
            if arch_dir.is_dir():
                dirs.append(str(arch_dir))
            candidates.append(
                (
                    f"gcc-{ver}-cpath+cplus",
                    {
                        "CPATH": _join(dirs, cpath_base),
                        "CPLUS_INCLUDE_PATH": _join(dirs, cplus_base),
                        "C_INCLUDE_PATH": cinc_base or None,
                        "CCC_OVERRIDE_OPTIONS": None,
                    },
                )
            )
            candidates.append(
                (
                    f"gcc-{ver}-cplus",
                    {
                        "CPATH": cpath_base or None,
                        "CPLUS_INCLUDE_PATH": _join(dirs, cplus_base),
                        "C_INCLUDE_PATH": cinc_base or None,
                        "CCC_OVERRIDE_OPTIONS": None,
                    },
                )
            )
            candidates.append(
                (
                    f"gcc-{ver}-nostdinc++",
                    {
                        "CPATH": cpath_base or None,
                        "CPLUS_INCLUDE_PATH": cplus_base or None,
                        "C_INCLUDE_PATH": cinc_base or None,
                        "CCC_OVERRIDE_OPTIONS": "# +-nostdinc++ " + " ".join(f"+-isystem{d}" for d in dirs),
                    },
                )
            )
            candidates.append(
                (
                    f"gcc-{ver}-ccc-override",
                    {
                        "CPATH": _join(dirs, cpath_base),
                        "CPLUS_INCLUDE_PATH": _join(dirs, cplus_base),
                        "C_INCLUDE_PATH": cinc_base or None,
                        "CCC_OVERRIDE_OPTIONS": "# " + " ".join(f"+-I{d}" for d in dirs),
                    },
                )
            )
    candidates.append(
        (
            "clean-env",
            {
                "CPATH": cpath_base or None,
                "CPLUS_INCLUDE_PATH": cplus_base or None,
                "C_INCLUDE_PATH": cinc_base or None,
                "CCC_OVERRIDE_OPTIONS": None,
            },
        )
    )

    def _apply_env(target: Any, overrides: dict[str, str | None]) -> None:
        for k, v in overrides.items():
            if v:
                target[k] = v
            else:
                target.pop(k, None)

    dg_spec = importlib.util.find_spec("deep_gemm")
    dg_inc = Path(dg_spec.origin).parent / "include" if (dg_spec and dg_spec.origin) else None
    adv_api = None
    for cand_adv in (
        Path(ascend_home) / "aarch64-linux" / "asc" / "include" / "adv_api" if ascend_home else None,
        Path(ascend_home) / "asc" / "include" / "adv_api" if ascend_home else None,
    ):
        if cand_adv is not None and cand_adv.is_dir():
            adv_api = cand_adv
            break

    if dg_inc is None or not (dg_inc / "deep_gemm" / "common.hpp").is_file() or adv_api is None:
        _apply_env(os.environ, candidates[0][1])
        os.environ["BENCH_BISHENG_ENV_JSON"] = json.dumps(candidates[0][1])
        return

    with tempfile.TemporaryDirectory(prefix="bisheng-probe-") as tmp:
        probe_asc = Path(tmp) / "probe.asc"
        probe_obj = Path(tmp) / "probe.rel.o"
        probe_asc.write_text("#include <deep_gemm/common.hpp>\n", encoding="utf-8")
        cmd = [
            str(bisheng),
            "-O3",
            "--npu-arch=dav-3510",
            "--cce-aicore-only",
            "-mllvm",
            "-enable-hiipu-vf-loop-unroll",
            "-mllvm",
            "-cce-aicore-dcpreload-args=false",
            "--cce-disable-vf-stack-reserved-ubuf",
            "-std=c++20",
            f"-I{dg_inc}",
            f"-I{adv_api}",
            str(probe_asc),
            "-o",
            str(probe_obj),
        ]
        last_err = ""
        for label, overrides in candidates:
            env = dict(os.environ)
            _apply_env(env, overrides)
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=15)
            if proc.returncode == 0:
                _apply_env(os.environ, overrides)
                os.environ["BENCH_BISHENG_ENV_JSON"] = json.dumps(overrides)
                print(f"[bisheng preflight] OK ({label}): DeepGEMM C++20 header check passed", flush=True)
                return
            last_err = (proc.stdout + "\n" + proc.stderr).strip()

        diag = subprocess.run(
            [*cmd[:-3], "-v", "-E", str(probe_asc)],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
        )
        print(
            f"[bisheng preflight] WARNING: all header candidates failed.\n{diag.stderr}\nLast error:\n{last_err[:1200]}",
            flush=True,
        )


def setup_common_env(
    *,
    force_load_balance: bool,
    affinity: str = "default",
    sglang_path: str | None = None,
    profile_with_stack: bool = False,
    profile_record_shapes: bool = False,
    profile_lite: bool = False,
    profile_npu_only: bool = False,
    profile_activities: list[str] | None = None,
    profiler_level: str = "level1",
    profile_memory: bool = False,
) -> None:
    """设置 CANN 9.3 与 SGLang 环境变量（不介入任何调度器逻辑）。"""
    configure_sglang_path(sglang_path)
    _ensure_valid_ascend_env()
    _auto_configure_bisheng_cxx_env()
    for k, v in ASCEND_CANN93_ENV.items():
        os.environ.setdefault(k, v)
    os.environ.setdefault(
        "PYTORCH_NPU_ALLOC_CONF",
        os.environ.get("P8_ALLOC_CONF", "expandable_segments:True"),
    )
    os.environ["BENCH_AFFINITY"] = affinity
    os.environ["SGLANG_PROFILE_WITH_STACK"] = "1" if profile_with_stack else "0"
    os.environ["SGLANG_PROFILE_RECORD_SHAPES"] = "1" if profile_record_shapes else "0"
    os.environ["PROFILE_WITH_STACK"] = "1" if profile_with_stack else "0"
    os.environ["PROFILE_RECORD_SHAPES"] = "1" if profile_record_shapes else "0"
    os.environ["PROFILE_LITE"] = "1" if profile_lite else "0"
    os.environ["PROFILE_NPU_ONLY"] = "1" if profile_npu_only else "0"
    if profile_activities:
        os.environ["PROFILE_ACTIVITIES"] = ",".join(profile_activities)
    os.environ["PROFILER_LEVEL"] = profiler_level
    os.environ["PROFILE_MEMORY"] = "1" if profile_memory else "0"
    os.environ["SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS"] = "1" if force_load_balance else "0"
    os.environ["SGLANG_SIMULATE_UNIFORM_EXPERTS"] = "0"


def build_offline_throughput_argv(
    model_name: str,
    *,
    run_dir: Path,
    ep_size: int,
    cp_size: int,
    dp_size: int,
    chunksize: int,
    context_length: int,
    non_cached_tokens: int,
    min_num_requests: int = 64,
    num_requests: int | None = None,
    warmup_steps: int | None = None,
    measure_steps: int | None = None,
    stage_requests: bool = True,
    mem_fraction_static: float = 0.85,
    max_total_tokens: int | None = None,
    max_model_len: int | None = None,
    yoco_clip: int = 140,
    enable_encoder_swa_bounded_replay: bool = False,
    moe_provider: str = "auto",
    enable_deepmegamoe: bool = False,
    num_extra_experts: int = 32,
    enable_eplb: bool = True,
    engram_offload: bool = True,
    engram_config: str | None = None,
    eplb_rebalance_iters: int | None = None,
    disable_overlap_schedule: bool = False,
    profile_steps: int = 0,
    profile_dp_rank: int = 0,
    profile_ranks_str: str = "0",
    profile_activities: list[str] | None = None,
    bench_seed: int = 42,
    extra_argv: list[str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """构造传递给 `python -m sglang.benchmark.offline_throughput` 的标准命令行参数。"""
    model_path = resolve_model_path(model_name)
    hf_cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    has_engram = hf_cfg.get("model_type") == "deepseek_v41"
    if enable_encoder_swa_bounded_replay:
        if not has_engram:
            raise ValueError(
                "--enable-encoder-swa-bounded-replay requires DeepSeek-V4.1"
            )
        if cp_size != 1:
            raise ValueError("--enable-encoder-swa-bounded-replay requires --cp 1")

    if enable_deepmegamoe:
        moe_provider = "deepmegamoe"

    supports_deepmegamoe_unified = False
    if moe_provider in ("deepmegamoe", "deepgemm"):
        try:
            from sglang.srt.hardware_backend.npu.moe.config import _validate_deepgemm_prefill

            supports_deepmegamoe_unified = "decode" in inspect.signature(_validate_deepgemm_prefill).parameters
        except Exception:
            supports_deepmegamoe_unified = False

    if moe_provider == "auto":
        prefill_mode = "allgather" if chunksize <= 4096 else "alltoallv"
        decode_mode, provider, mode_label = "low_latency", "cann", prefill_mode
    elif moe_provider in ("allgather", "alltoallv"):
        prefill_mode, decode_mode, provider, mode_label = moe_provider, "low_latency", "cann", moe_provider
    elif moe_provider == "cann_megamoe":
        prefill_mode, decode_mode, provider, mode_label = "fused_op", "fused_op", "cann", "cann_megamoe"
    elif moe_provider in ("deepmegamoe", "deepgemm"):
        if not supports_deepmegamoe_unified:
            raise RuntimeError(
                "Engine / offline_throughput requires unified DeepMegaMoE support "
                "(decode='fused_op') in sglang.srt.hardware_backend.npu.moe.config"
            )
        prefill_mode, decode_mode, provider, mode_label = "fused_op", "fused_op", "deepgemm", "deepmegamoe"
    else:
        raise ValueError(f"Unsupported moe_provider: {moe_provider}")

    moe_cfg: dict[str, str] = {"prefill": prefill_mode, "decode": decode_mode}
    if provider != "cann":
        moe_cfg["fused_op_provider"] = provider

    effective_eplb = False if provider == "deepgemm" else enable_eplb
    effective_deepmegamoe = provider == "deepgemm"
    effective_overlap = not disable_overlap_schedule

    page_size = 128
    reqs_per_chunk = max(1, (chunksize + non_cached_tokens - 1) // non_cached_tokens)
    # Reserve per-rank request slots for staged requests plus chunk headroom.
    # Keep the request cap identical across encoder-replay A/B cases.
    chunk_pages = (chunksize + page_size - 1) // page_size
    # steady-prefill stages exactly --prefill-num-requests per rank when given;
    # otherwise the floor applies. Slots = in-flight requests + one chunk.
    staged_reqs = (
        num_requests if num_requests is not None else (min_num_requests or 0)
    )
    per_rank_slots = max(
        64, 2 * reqs_per_chunk + 16, staged_reqs + chunk_pages + 8
    )
    global_max_running_reqs = per_rank_slots * dp_size

    engine_ctx_len = max_model_len or max(135168, context_length + 16 + 4096)

    if max_total_tokens is None and "MAX_TOTAL_TOKENS" in os.environ:
        raw_kv = int(os.environ["MAX_TOTAL_TOKENS"])
        max_total_tokens = raw_kv if raw_kv > 0 else None

    base_port = int(os.environ.get("MASTER_PORT", "29500"))
    http_port = int(os.environ.get("SGLANG_BENCH_PORT", str(30000 + (base_port % 500) * 32)))

    common_server_argv = [
        "--model-path", model_path,
        "--device", "npu",
        "--tp-size", str(ep_size),
        "--attn-dp-size", str(dp_size),
        "--ep-size", str(ep_size),
        "--port", str(http_port),
        "--nccl-port", str(base_port),
        "--context-length", str(engine_ctx_len),
        "--mem-fraction-static", str(mem_fraction_static),
        "--max-running-requests", str(global_max_running_reqs),
        "--max-prefill-tokens", str(max(131072, context_length, chunksize)),
        "--page-size", str(page_size),
        "--random-seed", str(bench_seed),
        "--attention-backend", "dsv4",
        "--trust-remote-code",
        "--language-model-only",
        "--json-model-override-args", '{"architectures":["DeepseekV4ForCausalLM"]}',
        "--moe-a2a-backend", "ascend_ops",
        "--moe-ascend-ops-config", json.dumps(moe_cfg, separators=(",", ":")),
        "--ep-num-redundant-experts", str(num_extra_experts),
        "--init-expert-location", "trivial",
        "--swa-prefix-tails", "32",
        "--gc-threshold", "100000", "1000", "1000",
        "--enable-cache-report",
        "--disable-prefill-cuda-graph",
    ]
    if dp_size > 1:
        common_server_argv.append("--enable-dp-lm-head")
    if cp_size > 1:
        common_server_argv += ["--attn-cp-size", str(cp_size)]
    if max_total_tokens is not None:
        common_server_argv += ["--max-total-tokens", str(max_total_tokens)]
    if disable_overlap_schedule:
        common_server_argv.append("--disable-overlap-schedule")
    common_server_argv.append("--disable-decode-cuda-graph")
    # yoco_clip controls decoder replay; encoder replay is a separate opt-in.
    common_server_argv.append(
        "--enable-decoder-swa-bounded-replay" if yoco_clip > 0 else "--no-enable-decoder-swa-bounded-replay"
    )
    # The native encoder flag defaults off and has no --no- form.
    if enable_encoder_swa_bounded_replay:
        common_server_argv.append("--enable-encoder-swa-bounded-replay")
    effective_engram_offload = False
    if engram_config:
        common_server_argv += ["--engram-config", engram_config]
        effective_engram_offload = '"cpu"' in engram_config
    elif engram_offload and has_engram:
        ok_mf, reason_mf = _probe_npu_engram_offload()
        if ok_mf:
            store_port = 18500 + (base_port % 1000)
            pool_cfg = {
                "placement": "cpu",
                "pool": {"store_url": f"tcp://127.0.0.1:{store_port}"},
            }
            common_server_argv += ["--engram-config", json.dumps(pool_cfg, separators=(",", ":"))]
            effective_engram_offload = True
        else:
            print(
                f"[WARNING] NPU Engram CPU Offload 不可用 ({reason_mf})，"
                "已自动回退为 NPU HBM 分片常驻 (placement='gpu')。",
                flush=True,
            )

    if effective_eplb:
        common_server_argv += ["--enable-eplb", "--ep-dispatch-algorithm", "dynamic"]
        if eplb_rebalance_iters is not None:
            common_server_argv += ["--eplb-rebalance-num-iterations", str(eplb_rebalance_iters)]
    else:
        common_server_argv += ["--ep-dispatch-algorithm", "static"]

    for k in ("SGLANG_ENABLE_SPEC_V2", "SGLANG_RAGGED_VERIFY_MODE", "SGLANG_SIMULATE_ACC_LEN", "SGLANG_SIMULATE_ACC_METHOD"):
        os.environ.pop(k, None)

    if numa := os.environ.get("NUMA_NODES", "").strip():
        common_server_argv += ["--numa-node", *numa.split()]

    # PR #47 steady-prefill：由 --prefill-batch-size 自动乘 attn-dp-size 推导 --chunked-prefill-size
    prefill_floor = min_num_requests if min_num_requests > 0 else 64
    argv = [
        "steady-prefill",
        *common_server_argv,
        "--prefill-batch-size", str(chunksize),
        "--input-len", str(context_length),
        "--suffix-len", str(non_cached_tokens),
        "--min-num-requests", str(prefill_floor),
        "--bench-seed", str(bench_seed),
        "--run-dir", str(run_dir.resolve()),
    ]
    if num_requests is not None:
        argv += ["--prefill-num-requests", str(num_requests)]
    if warmup_steps is not None:
        argv += ["--warmup-steps", str(warmup_steps)]
    if measure_steps is not None:
        argv += ["--measure-steps", str(measure_steps)]
    if not stage_requests:
        argv.append("--no-stage-requests")
    if profile_steps > 0:
        argv += [
            "--bench-profile-steps", str(profile_steps),
            "--bench-profile-dp-rank", str(profile_dp_rank),
            "--bench-profile-ranks", profile_ranks_str,
        ]
        if profile_activities:
            argv += ["--profile-activities", *(a.upper() for a in profile_activities)]

    if extra_argv:
        argv += extra_argv

    import sglang

    meta = {
        "sglang_file": str(Path(sglang.__file__).resolve()),
        "model_path": model_path,
        "mode": "prefill",
        "moe_prefill_mode": mode_label,
        "effective_overlap": effective_overlap,
        "effective_eplb": effective_eplb,
        "effective_engram_offload": effective_engram_offload,
        "effective_deepmegamoe": effective_deepmegamoe,
        "enable_dp_attention": dp_size > 1,
        "enable_encoder_swa_bounded_replay": "--enable-encoder-swa-bounded-replay" in argv,
        "offline_argv": argv,
    }
    return argv, meta
