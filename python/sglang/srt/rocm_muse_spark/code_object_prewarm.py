"""Make every GEMM code object the Muse Spark ROCm model can select resident before the KV pool is sized.

hipBLASLt loads its Tensile kernels lazily: the first GEMM whose selected solution lives in a code-object shard
loads that whole shard (a zstd bundle; on gfx950 the bf16 NT shards take 144 MiB to 1.1 GiB of VRAM each and
2-5 s to load). Which shard a GEMM needs depends on its width M: e.g. the 8192x2048 projection first needs the
1.1 GiB shard at M = 1028 and the 4096x8192 one at M = 1280, widths only eager prefill (above the breakable-graph
buckets) reaches. Loaded while serving, a shard stalls every rank for seconds and comes out of the headroom the
static pool leaves; once the caching allocator holds that headroom, hipModuleLoad fails (209) and hipBLASLt
unloads all of its modules and retries, which leaves every captured graph that holds one of its kernels (decode,
verify, breakable prefill) pointing at freed code: the next replay faults.

``prewarm_code_objects`` runs each dense GEMM the model issues, through the same dispatch the forward uses and
through the library entry points it can fall back to, over every width it can be called with (every width up to
512, every 4th to 2048, every 32nd above, the tuned widths of aiter's table, and the largest), so the shards,
Triton specializations and JIT modules those widths select are loaded here, after the weights and before the KV
pool is sized: their memory is then part of what the pool sizing measures instead of the headroom, and nothing is
left to load while serving.
"""

from __future__ import annotations

import logging
import time
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

# The vision / audio encoders run only for multimodal inputs (their widths follow the media, not the token budget);
# they keep loading lazily.
_ENCODER_PARTS = ("vision_tower", "vision_adapter", "vision_projection", "audio_tower")

# Set once the target Muse Spark model was prewarmed in this process; the DFlash draft (loaded after the target in
# the same scheduler process) is prewarmed only then.
_TARGET_PREWARMED = False


def prewarm_widths(max_rows: int) -> list[int]:
    """Every width up to 512, every 4th to 2048, every 32nd above, and ``max_rows``."""
    ms = set(range(1, min(max_rows, 512) + 1))
    ms.update(range(516, min(max_rows, 2048) + 1, 4))
    ms.update(range(2080, max_rows + 1, 32))
    ms.add(max_rows)
    return sorted(ms)


def _aiter_tuned_widths(n: int, k: int) -> set[int]:
    """Widths aiter's bf16 table tunes for ``[n, k]`` (exact rows the strided widths may skip)."""
    try:
        import csv

        from aiter.jit.core import AITER_CONFIGS

        path = AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE
        with open(path) as f:
            return {
                int(r["M"])
                for r in csv.DictReader(f)
                if int(r["N"]) == n and int(r["K"]) == k
            }
    except Exception:
        return set()


def _tgemm():
    try:
        from aiter.tuned_gemm import tgemm

        return tgemm
    except Exception:
        return None


def _sites(model: nn.Module, max_rows: int, lm_rows: int):
    """(label, K, widths, fn(x_rows)) for every distinct GEMM call site of ``model``."""
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

    sites = []
    seen = set()
    shapes = set()
    tgemm = _tgemm()

    def add(label, key, k, widths, fn):
        if key in seen:
            return
        seen.add(key)
        sites.append((label, k, widths, fn))

    widths = prewarm_widths(max_rows)
    try:
        from sglang.srt.rocm_muse_spark import model as muse
    except Exception:
        muse = None

    for name, mod in model.named_modules():
        if any(part in name for part in _ENCODER_PARTS):
            continue
        w = getattr(mod, "weight", None)
        if isinstance(mod, ParallelLMHead):
            if isinstance(w, torch.Tensor) and w.dim() == 2:
                n, k = w.shape
                lw = prewarm_widths(lm_rows)
                for odt in (torch.float32, w.dtype):
                    add(
                        f"lm_head {n}x{k} ->{odt}",
                        ("lm", n, k, odt),
                        k,
                        lw,
                        lambda x, w=w, odt=odt: torch.mm(x, w.T, out_dtype=odt),
                    )
            continue
        if (
            isinstance(mod, LinearBase)
            and isinstance(getattr(mod, "quant_method", None), UnquantizedLinearMethod)
            and isinstance(w, torch.Tensor)
            and w.dim() == 2
            and w.dtype == torch.bfloat16
        ):
            n, k = w.shape
            shapes.add((n, k))
            key = (
                "apply",
                n,
                k,
                bool(getattr(mod, "small_m_rowmajor", False)),
                getattr(mod, "small_m_tiled_weight", None) is not None,
            )
            add(
                f"{type(mod).__name__} {n}x{k} ({name})",
                key,
                k,
                widths,
                lambda x, mod=mod: mod.quant_method.apply(mod, x),
            )
        elif (
            isinstance(mod, nn.Linear)
            and isinstance(w, torch.Tensor)
            and w.dtype == torch.bfloat16
            and mod.bias is None
        ):
            n, k = w.shape
            shapes.add((n, k))
            if muse is not None:
                for pf in (False, True):
                    add(
                        f"dense_linear {n}x{k} prefill_fp8={pf} ({name})",
                        ("dense", n, k, pf),
                        k,
                        widths,
                        lambda x, mod=mod, pf=pf: muse._dense_linear(
                            x, mod, max_m=128, prefill_fp8=pf
                        ),
                    )
        fp8w = getattr(mod, "small_m_fp8_weight", None)
        if isinstance(fp8w, tuple) and len(fp8w) == 2:
            from sglang.kernels.ops.gemm.fp8_prefill_gemm import (
                fp8_prefill_gemm,
                fp8_prefill_gemm_applies,
                quantize_rows_fp8,
            )
            from sglang.kernels.ops.gemm.fp8w_small_m_gemm import (
                fp8_gemm,
                fp8_gemm_applies,
            )

            n, k = fp8w[0].shape

            def fp8_fn(x, fp8w=fp8w):
                xq, xs = quantize_rows_fp8(x)
                if fp8_gemm_applies(xq, fp8w):
                    fp8_gemm(xq, xs, fp8w)
                if fp8_prefill_gemm_applies(x, fp8w):
                    fp8_prefill_gemm(xq, xs, fp8w)

            add(f"fp8 copy {n}x{k} ({name})", ("fp8", n, k), k, widths, fp8_fn)
        if hasattr(mod, "_project_target_hidden_tp") and isinstance(
            getattr(mod, "fc", None), nn.Linear
        ):
            # DFlash context fc on gfx950 TP: each rank projects its row slice of the replicated weight.
            from sglang.srt.runtime_context import get_parallel

            fw = mod.fc.weight
            tp = get_parallel().tp_size
            if tp > 1 and fw.shape[0] % tp == 0:
                rows = fw.shape[0] // tp
                r = get_parallel().tp_rank
                shard = fw[r * rows : (r + 1) * rows]
                shapes.add(tuple(shard.shape))

                def fc_fn(x, shard=shard):
                    from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
                        rowmajor_gemm,
                        rowmajor_gemm_applies,
                    )

                    if rowmajor_gemm_applies(x, shard):
                        return rowmajor_gemm(x, shard)
                    return F.linear(x, shard)

                add(
                    f"dflash fc row slice {rows}x{fw.shape[1]} ({name})",
                    ("dflash_fc", rows, fw.shape[1]),
                    fw.shape[1],
                    widths,
                    fc_fn,
                )
        if muse is not None and isinstance(mod, muse.MuseSpark1xMoE):
            k = mod.router.weight.shape[0]
            add(
                f"router {k}x{mod.router.weight.shape[1]} ({name})",
                ("router", tuple(mod.router.weight.shape)),
                k,
                widths,
                lambda x, mod=mod: mod._router_logits(x),
            )

    # The library entry points every bf16 projection can end in (torch's hipBLASLt heuristic and aiter's tuned
    # table), whichever route the layer takes at a given width.
    for n, k in sorted(shapes):
        dummy = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
        add(f"F.linear {n}x{k}", ("F", n, k), k, widths, lambda x, w=dummy: F.linear(x, w))
        if tgemm is not None:
            tw = sorted(set(widths) | {m for m in _aiter_tuned_widths(n, k) if m <= max_rows})
            add(
                f"aiter tgemm {n}x{k}",
                ("tgemm", n, k),
                k,
                tw,
                lambda x, w=dummy: tgemm.mm(x, w, None, otype=torch.bfloat16),
            )
    return sites


def _run_sites(sites, xs, max_rows: int, lm_rows: int) -> None:
    with torch.inference_mode():
        for label, k, widths, fn in sites:
            t0 = time.perf_counter()
            x = xs.get(k)
            if x is None:
                # Small finite values: some routes quantize the rows (FP8) and the router feeds top-k.
                x = xs[k] = torch.randn(
                    (max(max_rows, lm_rows), k), dtype=torch.bfloat16, device="cuda"
                ).mul_(0.01)
            try:
                for m in widths:
                    fn(x[:m])
                torch.cuda.synchronize()
            except Exception as e:  # a site the sweep cannot drive stays lazy; the rest still load
                logger.warning("prewarm %s failed at %d rows: %r", label, m, e)
                continue
            logger.info(
                "prewarm %s: %d widths in %.2f s", label, len(widths), time.perf_counter() - t0
            )


def prewarm_code_objects(model: nn.Module, max_rows: int, lm_rows: int, tag: str) -> None:
    free0 = torch.cuda.mem_get_info()[0]
    tic = time.perf_counter()
    sites = _sites(model, max_rows, lm_rows)
    xs: dict[int, torch.Tensor] = {}
    calls = 0
    # aiter logs every untuned (M, N, K) it meets once; the sweep would print thousands of those lines.
    aiter_logger = logging.getLogger("aiter")
    aiter_level = aiter_logger.level
    aiter_logger.setLevel(logging.WARNING)
    try:
        _run_sites(sites, xs, max_rows, lm_rows)
        calls = sum(len(w) for _, _, w, _ in sites)
    finally:
        aiter_logger.setLevel(aiter_level)
    xs.clear()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free1 = torch.cuda.mem_get_info()[0]
    logger.info(
        "Muse ROCm code-object prewarm (%s): %d GEMM sites, %d calls up to %d rows (lm_head %d) in %.1f s; "
        "device memory now held by loaded code objects / JIT modules: %.2f GiB",
        tag,
        len(sites),
        calls,
        max_rows,
        lm_rows,
        time.perf_counter() - tic,
        (free0 - free1) / (1 << 30),
    )


def maybe_prewarm_code_objects(model_runner) -> None:
    """Called after the weights load and before the KV pool is sized (``ModelRunner._prepare_loaded_model``)."""
    global _TARGET_PREWARMED
    from sglang.srt.environ import envs

    install_triton_fast_launch()
    if not envs.SGLANG_ROCM_MUSE_PREWARM_CODE_OBJECTS.get():
        return
    model = model_runner.model
    archs = getattr(model_runner.model_config.hf_config, "architectures", None) or []
    is_muse = any(a.startswith("MuseSpark") for a in archs)
    if model_runner.is_draft_worker:
        if not _TARGET_PREWARMED:
            return
    elif not is_muse:
        return
    sa = model_runner.server_args
    max_rows = max(
        sa.chunked_prefill_size or 0,
        sa.max_prefill_tokens or 0,
        8192,
    )
    draft_tokens = sa.speculative_num_draft_tokens or 1
    lm_rows = max(2048, (sa.max_running_requests or 0) * draft_tokens)
    prewarm_code_objects(
        model,
        max_rows,
        lm_rows,
        "draft" if model_runner.is_draft_worker else "target",
    )
    if not model_runner.is_draft_worker:
        _TARGET_PREWARMED = True


_TRITON_FAST_LAUNCH_INSTALLED = False


def install_triton_fast_launch() -> None:
    """Freeze hot Triton knobs in-process and replace HIPBackend.is_within_2gb's per-arg import/hasattr path.

    During eager prefill (TP4 c58), Triton calls knobs.__get__ (~4,400 getenv_bool syscalls) and
    HIPBackend.is_within_2gb (~3,650 calls with repeated `import torch` + hasattr checks) per step.
    Freezing the read-only launch knobs into each knob object's __dict__ and using a fast `type(arg) is Tensor`
    check cuts Triton Python dispatch overhead by ~10% with zero behavioral change.
    """
    global _TRITON_FAST_LAUNCH_INSTALLED
    if _TRITON_FAST_LAUNCH_INSTALLED:
        return
    try:
        import triton.knobs as tk
        from triton.backends.amd.compiler import HIPBackend

        tk.runtime.debug = bool(tk.runtime.debug)
        tk.compilation.instrumentation_mode = tk.compilation.instrumentation_mode
        tk.compilation.fpsan_homomorphic_casts = bool(
            tk.compilation.fpsan_homomorphic_casts
        )
        tk.runtime.add_stages_inspection_hook = tk.runtime.add_stages_inspection_hook
        tk.runtime.launch_enter_hook = tk.runtime.launch_enter_hook
        tk.runtime.launch_exit_hook = tk.runtime.launch_exit_hook
        tk.amd.use_buffer_ops = bool(tk.amd.use_buffer_ops)

        _tensor_cls = torch.Tensor
        _max_i32 = (1 << 31) - 1

        @staticmethod
        def _fast_is_within_2gb(arg):
            if type(arg) is _tensor_cls:
                return arg.untyped_storage().nbytes() <= _max_i32
            if hasattr(arg, "ptr_range"):
                return arg.ptr_range() <= _max_i32
            return isinstance(arg, _tensor_cls) and arg.untyped_storage().nbytes() <= _max_i32

        HIPBackend.is_within_2gb = _fast_is_within_2gb
        _TRITON_FAST_LAUNCH_INSTALLED = True
    except Exception as exc:
        logger.debug("install_triton_fast_launch skipped: %r", exc)
