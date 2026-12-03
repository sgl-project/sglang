"""SGLang (CANN 9.3 / Ascend 950) 共享推理配置、环境设置与 ServerArgs 构造。

架构 1:1 对齐 DeepInfer `examples/_config.py`：
- 顶层绝不提前 import torch / torch_npu / sglang，保证环境变量在 ACL 初始化前生效；
- 默认开启 Overlap Scheduling（对标 `DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1`），消除步间同步阻塞。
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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

DEFAULT_MODEL_NAME = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

ASCEND_CANN93_ENV: dict[str, str] = {
    "HCCL_BUFFSIZE": "400",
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
    """若当前环境未设置 ASCEND_HOME_PATH 或指向不存在的路径（如裸机与容器路径差异），自动探测修复。"""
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


def configure_sglang_path(sglang_path: str | None = None) -> str | None:
    """支持通过 --sglang-path 或环境变量 SGLANG_PATH 指定 SGLang 源码目录（若脚本位于仓库内则自动识别外层仓库），并屏蔽容器内 editable 包抢占。"""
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
    os.environ["SGLANG_PATH"] = py_root_str
    cur_pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != py_root_str]
    os.environ["PYTHONPATH"] = os.pathsep.join([py_root_str, *cur_pp])
    if py_root_str in sys.path:
        sys.path.remove(py_root_str)
    sys.path.insert(0, py_root_str)
    # 屏蔽容器内 pip install -e /sgl-workspace/sglang/python 注入的 PEP-660 _EditableFinder，确保优先加载自定义路径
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
) -> None:
    """设置推理底层环境变量（对标 DeepInfer `setup_common_env`）。"""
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
    # 对标 DeepInfer DEEPINFER_FORCE_LOAD_BALANCE=1：可控开启强制专家均衡或保留真实路由
    os.environ["SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS"] = "1" if force_load_balance else "0"
    os.environ["SGLANG_SIMULATE_UNIFORM_EXPERTS"] = "0"


def create_server_args(
    model_name: str,
    *,
    ep_size: int,
    cp_size: int,
    dp_size: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    context_length: int,
    non_cached_tokens: int,
    max_tokens: int,
    max_model_len: int | None,
    mem_fraction_static: float = 0.90,
    max_total_tokens: int | None = None,
    yoco_clip: int = 140,
    moe_provider: str,
    enable_deepmegamoe: bool = False,
    num_extra_experts: int,
    enable_eplb: bool,
    engram_offload: bool = True,
    engram_config: str | None = None,
    eplb_rebalance_iters: int | None = None,
    nextn: int = 0,
    zos_enabled: bool = True,
    enable_decode_graph: bool = False,
    extra_argv: list[str] | None = None,
) -> tuple[ServerArgs, dict[str, Any]]:
    """构造 SGLang `ServerArgs`（参数语义对齐 DeepInfer `create_llm`）。"""
    model_path = resolve_model_path(model_name)
    hf_cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    has_engram = hf_cfg.get("model_type") == "deepseek_v41"

    if enable_deepmegamoe:
        moe_provider = "deepmegamoe"

    # 先在 import sglang 前落盘通信与分发缓冲环境变量，确保子进程与主进程一致
    os.environ.setdefault("DEEPEP_HCCL_BUFFSIZE", "400")
    if moe_provider in ("deepmegamoe", "cann_megamoe") and max_num_seqs > 0:
        os.environ.setdefault(
            "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK",
            str(min(2048, max(128, max_num_seqs * (nextn + 1)))),
        )

    supports_deepmegamoe_unified = False
    if moe_provider == "deepmegamoe":
        try:
            from sglang.srt.hardware_backend.npu.moe.config import _validate_deepgemm_prefill

            supports_deepmegamoe_unified = "decode" in inspect.signature(_validate_deepgemm_prefill).parameters
        except Exception:
            supports_deepmegamoe_unified = False

    if moe_provider == "auto":
        prefill_mode = "allgather" if max_num_batched_tokens <= 4096 else "alltoallv"
        decode_mode, provider, mode_label = "low_latency", "cann", prefill_mode
    elif moe_provider in ("allgather", "alltoallv"):
        prefill_mode, decode_mode, provider, mode_label = moe_provider, "low_latency", "cann", moe_provider
    elif moe_provider == "cann_megamoe":
        prefill_mode, decode_mode, provider, mode_label = "fused_op", "fused_op", "cann", "cann_megamoe"
    elif moe_provider == "deepmegamoe":
        prefill_mode, provider = "fused_op", "deepgemm"
        if supports_deepmegamoe_unified:
            decode_mode, mode_label = "fused_op", "deepmegamoe"
        else:
            decode_mode, mode_label = "low_latency", "deepmegamoe_pd"
    elif moe_provider == "deepgemm":
        prefill_mode, decode_mode, provider, mode_label = "fused_op", "low_latency", "deepgemm", "deepgemm_pd"
    else:
        raise ValueError(f"Unsupported moe_provider: {moe_provider}")

    moe_cfg: dict[str, str] = {"prefill": prefill_mode, "decode": decode_mode}
    if provider != "cann":
        moe_cfg["fused_op_provider"] = provider

    # allgather / alltoallv / deepgemm(deepmegamoe) 均复用 tp_group，仅 CANN MC2 / CANN MegaMoE 使用 moe_ep_group
    needs_ep_comm = (
        provider == "cann"
        and (decode_mode == "fused_op" or (max_num_seqs > 0 and decode_mode == "low_latency"))
    ) or (provider == "deepgemm" and max_num_seqs > 0 and nextn > 0)
    os.environ["BENCH_NEEDS_DECODE_EP"] = "1" if needs_ep_comm else "0"

    # sglang_kelon 的 deepmegamoe (decode="fused_op") 原生支持统一模式 + ZOS Overlap；仅旧版单 Prefill deepgemm 需固定 PD 模式
    needs_pd_prefill = provider == "deepgemm" and decode_mode != "fused_op"
    effective_zos = False if needs_pd_prefill else zos_enabled
    effective_eplb = False if provider == "deepgemm" else enable_eplb
    effective_deepmegamoe = provider == "deepgemm"

    page_size = 128
    cached_tokens = context_length - non_cached_tokens
    engine_ctx_len = max_model_len or max(135168, context_length + max_tokens + 4096)
    reqs_per_chunk = max(1, (max_num_batched_tokens + non_cached_tokens - 1) // non_cached_tokens)
    # SGLang 的 --max-running-requests 与 --chunked-prefill-size 均为跨 DP 全局预算，内部会除以 attn_dp_size：
    # 这里按单 DP rank 所需并发槽位乘上 dp_size，避免预填中途因单卡槽位耗尽提前切入 Decode
    per_rank_max_reqs = max(16, max_num_seqs + 2 * reqs_per_chunk + 8)
    global_max_running_reqs = per_rank_max_reqs * dp_size

    if max_total_tokens is None and "MAX_TOTAL_TOKENS" in os.environ:
        raw_kv = int(os.environ["MAX_TOTAL_TOKENS"])
        max_total_tokens = raw_kv if raw_kv > 0 else None

    argv = [
        "--model-path", model_path,
        "--device", "npu",
        "--tp-size", str(ep_size),
        "--attn-dp-size", str(dp_size),
        "--ep-size", str(ep_size),
        "--context-length", str(engine_ctx_len),
        "--mem-fraction-static", str(mem_fraction_static),
        "--max-running-requests", str(global_max_running_reqs),
        "--chunked-prefill-size", str(max_num_batched_tokens * dp_size),
        "--max-prefill-tokens", str(max(131072, context_length, max_num_batched_tokens)),
        "--page-size", str(page_size),
        "--random-seed", "42",
        "--attention-backend", "dsv4",
        "--trust-remote-code",
        "--language-model-only",
        "--json-model-override-args", '{"architectures":["DeepseekV4ForCausalLM"]}',
        "--moe-a2a-backend", "ascend_ops",
        "--moe-ascend-ops-config", json.dumps(moe_cfg, separators=(",", ":")),
        "--ep-num-redundant-experts", str(num_extra_experts),
        "--init-expert-location", "trivial",
        "--swa-prefix-tails", "32",
        "--enable-cache-report",
        "--disable-prefill-cuda-graph",
        "--skip-server-warmup",
        "--skip-tokenizer-init",
    ]
    if dp_size > 1:
        argv.append("--enable-dp-lm-head")
    if cp_size > 1:
        argv += ["--attn-cp-size", str(cp_size)]
    if max_total_tokens is not None:
        argv += ["--max-total-tokens", str(max_total_tokens)]
    if not effective_zos:
        argv.append("--disable-overlap-schedule")
    if not enable_decode_graph:
        argv.append("--disable-decode-cuda-graph")
    argv.append("--enable-decoder-swa-bounded-replay" if yoco_clip > 0 else "--no-enable-decoder-swa-bounded-replay")
    effective_engram_offload = False
    if engram_config:
        argv += ["--engram-config", engram_config]
        effective_engram_offload = '"cpu"' in engram_config
    elif engram_offload and has_engram:
        ok_mf, reason_mf = _probe_npu_engram_offload()
        if ok_mf:
            base_port = int(os.environ.get("MASTER_PORT", "29500"))
            store_port = 18500 + (base_port % 1000)
            pool_cfg = {
                "placement": "cpu",
                "pool": {"store_url": f"tcp://127.0.0.1:{store_port}"},
            }
            argv += ["--engram-config", json.dumps(pool_cfg, separators=(",", ":"))]
            effective_engram_offload = True
        else:
            print(
                f"[WARNING] NPU Engram CPU Offload 不可用 ({reason_mf})，"
                "已自动回退为 NPU HBM 分片常驻 (placement='gpu'，对标 DeepInfer Ascend 默认策略)。",
                flush=True,
            )
    if effective_eplb:
        argv += ["--enable-eplb", "--ep-dispatch-algorithm", "dynamic"]
        if eplb_rebalance_iters is not None:
            argv += ["--eplb-rebalance-num-iterations", str(eplb_rebalance_iters)]
    else:
        argv += ["--ep-dispatch-algorithm", "static"]

    if needs_pd_prefill:
        # resolve_once() 校验禁止 prefill 直接填 fake；传 ascend 通过参数校验，Worker 启动时注入内存级 FakeKVManager
        argv += ["--disaggregation-mode", "prefill", "--disaggregation-transfer-backend", os.environ.get("PD_BACKEND", "ascend")]

    if nextn > 0:
        argv += [
            "--speculative-algorithm", "DSPARK",
            "--speculative-num-steps", str(nextn),
            "--speculative-num-draft-tokens", str(nextn + 1),
        ]
        if provider == "deepgemm":
            argv += [
                "--speculative-moe-ascend-ops-config",
                '{"prefill":"alltoallv","decode":"low_latency","fused_op_provider":"cann"}',
            ]
    else:
        for k in ("SGLANG_ENABLE_SPEC_V2", "SGLANG_RAGGED_VERIFY_MODE", "SGLANG_SIMULATE_ACC_LEN", "SGLANG_SIMULATE_ACC_METHOD"):
            os.environ.pop(k, None)

    if numa := os.environ.get("NUMA_NODES", "").strip():
        argv += ["--numa-node", *numa.split()]
    if extra_argv:
        argv += extra_argv

    import sglang
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    server_args = prepare_server_args(argv)
    server_args.resolve_once()
    info = server_args.resolved_dict()
    info["sglang_file"] = str(Path(sglang.__file__).resolve())
    info["moe_prefill_mode"] = mode_label
    info["zos_enabled"] = not info["disable_overlap_schedule"]
    info["effective_eplb"] = effective_eplb
    info["effective_engram_offload"] = effective_engram_offload
    info["effective_deepmegamoe"] = effective_deepmegamoe
    info["engine_argv"] = argv
    return server_args, info
