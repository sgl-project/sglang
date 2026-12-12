# SPDX-License-Identifier: Apache-2.0
"""SM103a FP8 Sparse MLA Decode Runtime Dispatcher (`KmlaDecode`).

Env gates (all default OFF so baseline SGLang behavior is untouched):
  - `SGLANG_DSA_SM103_FP8_KMLA`        : `"0"` (default, off) | `"1"` (on)
  - `SGLANG_DSA_SM103_FP8_KMLA_HEADS`  : comma-separated head counts (default `"16,64"`; valid subset of `{16, 32, 64}`)
  - `SGLANG_DSA_SM103_FP8_KMLA_SPLITS` : optional forced KV split count (`"1"`, `"2"`, or `"4"`); default auto
                               `S = max(s in {4, 2, 1} : rows * s <= num_sms)`
  - `SGLANG_DSA_SM103_FP8_KMLA_PDL`    : `"0"` (default, off — 210 KB SMEM + 512 TMEM cols fills an SM) | `"1"`
  - `SGLANG_DSA_SM103_FP8_KMLA_FLAGS`  : optional comma-separated kernel flags (default `"b8,cheap,ilv,seed"`)
  - `SGLANG_DSA_SM103_FP8_KMLA_MODES`  : comma-separated forward modes (default `"decode,verify,draft_extend"`;
                               never engages on prefill `EXTEND`/`MIXED`)
  - `SGLANG_DSA_SM103_FP8_KMLA_MAX_ROWS`: optional explicit max workspace rows (default derived from SGLang
                                `max_running_requests * speculative_num_draft_tokens`)

Precision guarantees:
  - Strictly engages ONLY on pure FP8 native KV cache (576 B = 512 latent NoPE + 64 RoPE E4M3),
    FP8 E4M3 query, top-k width == 2048, non-DCP (`partial=False`, no LSE requested), non-HiSparse,
    and lossless BF16 `[rows, H, 512]` output.
  - Automatically falls back (`return None`) to `prims_ts` / `trtllm-gen` for any unsupported
    shape, dtype, prefill mode, DCP partial, NVFP4 KV, or uncompiled graph-capture shape.

CUDA-graph capture safety:
  - `prepare_for_backend()` compiles every split variant `S in _split_set(max_rows, sms)`,
    allocates its persistent FP32 split workspace, and executes 1 eager warmup per split at
    backend initialization (strictly BEFORE graph capture).
  - Zero host allocations or JIT compiles during CUDA-graph capture or replay; any replaced
    runner is retained in `_RETIRED` so captured graphs never lose their backing module.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_TOPK = 2048
_D_NOPE = 512
_D_ROPE = 64
_D_QK = 576
_SUPPORTED_HEADS = frozenset({16, 32, 64})
_SUPPORTED_SPLITS = (4, 2, 1)
_SUPPORTED_CAPABILITIES = frozenset({(10, 0), (10, 3)})
_DEFAULT_MODES = frozenset({"decode", "verify", "draft_extend"})
_DEFAULT_FLAGS = frozenset({"b8", "cheap", "ilv", "seed"})

# Runtime module caches
_SM_COUNT: dict[int, int] = {}
_RUNNERS: dict[tuple[Any, ...], Any] = {}
_RETIRED: list[Any] = []
_LOGGED: set[tuple[Any, ...]] = set()


# --------------------------------------------------------------------------------------
# Env parsing & pure-Python scheduling math (unit-testable on CPU)
# --------------------------------------------------------------------------------------

def is_enabled(env: Optional[dict[str, str]] = None) -> bool:
    if env is None:
        from sglang.srt.environ import envs

        return envs.SGLANG_DSA_SM103_FP8_KMLA.get()
    raw = env.get("SGLANG_DSA_SM103_FP8_KMLA", "0").strip().lower()
    return raw in ("1", "true", "on", "yes")


def heads_set(env: Optional[dict[str, str]] = None) -> frozenset[int]:
    if env is None:
        from sglang.srt.environ import envs

        raw = envs.SGLANG_DSA_SM103_FP8_KMLA_HEADS.get().strip()
    else:
        raw = env.get("SGLANG_DSA_SM103_FP8_KMLA_HEADS", "16,64").strip()
    if not raw:
        return frozenset()
    out: set[int] = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        h = int(tok)
        if h not in _SUPPORTED_HEADS:
            raise ValueError(
                f"SGLANG_DSA_SM103_FP8_KMLA_HEADS contains unsupported head count {h}; "
                f"expected subset of {sorted(_SUPPORTED_HEADS)}"
            )
        out.add(h)
    return frozenset(out)


def modes_set(env: Optional[dict[str, str]] = None) -> frozenset[str]:
    if env is None:
        from sglang.srt.environ import envs

        raw = envs.SGLANG_DSA_SM103_FP8_KMLA_MODES.get().strip().lower()
    else:
        raw = env.get("SGLANG_DSA_SM103_FP8_KMLA_MODES", "").strip().lower()
    if not raw:
        return _DEFAULT_MODES
    valid = {"decode", "verify", "draft_extend"}
    out = {tok.strip() for tok in raw.split(",") if tok.strip()}
    unknown = out - valid
    if unknown:
        raise ValueError(
            f"SGLANG_DSA_SM103_FP8_KMLA_MODES contains unsupported modes {sorted(unknown)}; "
            f"expected subset of {sorted(valid)}"
        )
    return frozenset(out)


def use_pdl(env: Optional[dict[str, str]] = None) -> bool:
    if env is None:
        from sglang.srt.environ import envs

        return envs.SGLANG_DSA_SM103_FP8_KMLA_PDL.get()
    return env.get("SGLANG_DSA_SM103_FP8_KMLA_PDL", "0").strip().lower() in ("1", "true", "on")


def kernel_flags(env: Optional[dict[str, str]] = None) -> frozenset[str]:
    if env is None:
        from sglang.srt.environ import envs

        raw = envs.SGLANG_DSA_SM103_FP8_KMLA_FLAGS.get().strip()
    else:
        raw = env.get("SGLANG_DSA_SM103_FP8_KMLA_FLAGS", "").strip()
    if not raw:
        return _DEFAULT_FLAGS
    return frozenset(tok.strip() for tok in raw.split(",") if tok.strip())


def forced_splits(env: Optional[dict[str, str]] = None) -> Optional[int]:
    if env is None:
        from sglang.srt.environ import envs

        raw = envs.SGLANG_DSA_SM103_FP8_KMLA_SPLITS.get().strip()
    else:
        raw = env.get("SGLANG_DSA_SM103_FP8_KMLA_SPLITS", "").strip()
    if not raw:
        return None
    s = int(raw)
    if s not in _SUPPORTED_SPLITS:
        raise ValueError(
            f"SGLANG_DSA_SM103_FP8_KMLA_SPLITS={s} unsupported; expected one of {list(_SUPPORTED_SPLITS)}"
        )
    return s


def splits_for(rows: int, sms: int, env: Optional[dict[str, str]] = None) -> int:
    """Choose the largest split factor `S in {4, 2, 1}` such that `rows * S <= sms`."""
    if rows < 1:
        raise ValueError(f"rows must be >= 1, got {rows}")
    if sms < 1:
        raise ValueError(f"sms must be >= 1, got {sms}")
    forced = forced_splits(env)
    if forced is not None:
        return forced
    for s in (4, 2):
        if rows * s <= sms:
            return s
    return 1


def split_set(max_rows: int, sms: int, env: Optional[dict[str, str]] = None) -> list[int]:
    """All split factors reachable for row counts `1..max_rows` on `sms` SMs."""
    if max_rows < 1:
        return []
    forced = forced_splits(env)
    if forced is not None:
        return [forced]
    return sorted({splits_for(r, sms, env=env) for r in range(1, max_rows + 1)})


def workspace_num_floats(max_rows: int, heads: int, splits: int) -> int:
    """FP32 element count for the persistent L2 split merge workspace."""
    if splits <= 1:
        return 1
    dpc = _D_NOPE // splits
    return max(1, max_rows * splits * (splits - 1) * dpc * heads)


def classify_forward_mode(forward_batch: Any, is_prefill: bool) -> str:
    """Classify SGLang `forward_batch` into `'decode'`, `'verify'`, `'draft_extend'`, or `'prefill'`."""
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is not None:
        if callable(getattr(fm, "is_target_verify", None)) and fm.is_target_verify():
            return "verify"
        if callable(getattr(fm, "is_draft_extend_v2", None)) and fm.is_draft_extend_v2():
            return "draft_extend"
        if callable(getattr(fm, "is_decode_or_idle", None)) and fm.is_decode_or_idle():
            return "decode"
    return "prefill" if is_prefill else "decode"


def check_kmla_eligibility(
    *,
    q_dtype_name: str,
    q_shape: tuple[int, ...],
    layer_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    kv_element_size: int,
    kv_last_dim: int,
    dsa_kv_nvfp4: bool,
    idx_dtype_name: str,
    idx_shape: tuple[int, ...],
    idx_strides: tuple[int, ...],
    partial: bool,
    hisparse_enabled: bool,
    forward_mode_tag: str,
    device_capability: Optional[tuple[int, int]],
    max_rows: int,
    env: Optional[dict[str, str]] = None,
) -> Optional[str]:
    """Pure-Python shape / compliance / mode gate. Returns `None` if eligible, else skip reason."""
    if not is_enabled(env):
        return "disabled"
    if device_capability is not None and tuple(device_capability) not in _SUPPORTED_CAPABILITIES:
        return f"capability {device_capability}"
    if forward_mode_tag not in modes_set(env):
        return f"mode {forward_mode_tag}"
    if partial:
        return "dcp_partial_lse"
    if hisparse_enabled:
        return "hisparse_enabled"
    if dsa_kv_nvfp4:
        return "nvfp4_kv_disallowed_check13"
    if kv_lora_rank != _D_NOPE or qk_rope_head_dim != _D_ROPE:
        return f"latent/rope {kv_lora_rank}/{qk_rope_head_dim}"
    if kv_element_size != 1 or kv_last_dim * kv_element_size != _D_QK:
        return f"kv_row_bytes {kv_last_dim * kv_element_size} (elem={kv_element_size})"
    if "float8_e4m3fn" not in q_dtype_name:
        return f"q_dtype {q_dtype_name}"
    if len(q_shape) != 3 or q_shape[2] != _D_QK:
        return f"q_shape {q_shape}"
    rows, heads, _ = q_shape
    if heads != layer_heads:
        return f"padded_heads {heads}!={layer_heads}"
    if heads not in heads_set(env):
        return f"heads {heads}"
    if rows < 1 or (max_rows > 0 and rows > max_rows):
        return f"rows {rows} (max {max_rows})"
    if "int32" not in idx_dtype_name or len(idx_shape) != 2 or idx_shape[1] != _TOPK:
        return f"topk {idx_dtype_name} {idx_shape}"
    if idx_shape[0] < rows:
        return f"topk_rows {idx_shape[0]}<{rows}"
    if len(idx_strides) != 2 or idx_strides[1] != 1:
        return f"topk_stride1 {idx_strides}"
    if idx_strides[0] < _TOPK or (idx_strides[0] % 4) != 0:
        return f"topk_stride0 {idx_strides[0]}"
    return None


def clear_runtime_caches() -> None:
    """Reset runtime caches (for unit tests)."""
    _SM_COUNT.clear()
    _RUNNERS.clear()
    _RETIRED.clear()
    _LOGGED.clear()


# --------------------------------------------------------------------------------------
# GPU Runner & SGLang Integration
# --------------------------------------------------------------------------------------

def _import_kernel_module():
    try:
        from sglang.srt.layers.attention.dsa import sm103_fp8_sparse_mla_kernel as K
        return K
    except ImportError:
        import sm103_fp8_sparse_mla_kernel as K
        return K


def _device_sms(device) -> int:
    import torch

    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SM_COUNT:
        _SM_COUNT[idx] = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    return _SM_COUNT[idx]


def _flatten_kv_rows_u8(kv_cache):
    """View SGLang's FP8 KV cache (`[pages, 1, page_size, 576]` or `[tokens, 1, 576]` or
    `[tokens, 576]`) as contiguous 2D `uint8` `[N, 576]` without copying."""
    import torch

    if not kv_cache.is_contiguous():
        return None
    return kv_cache.view(torch.uint8).view(-1, _D_QK)


class KmlaRunner:
    """One compiled `KmlaDecode` instance per `(device, heads, splits, pdl)` with persistent workspace."""

    def __init__(
        self,
        heads: int,
        splits: int,
        device,
        max_rows: int,
        *,
        stamps: bool = False,
        pdl: bool = False,
        flags: Optional[frozenset[str]] = None,
    ) -> None:
        import torch

        K = _import_kernel_module()
        self.heads = int(heads)
        self.splits = int(splits)
        self.max_rows = int(max_rows)
        self.pdl = bool(pdl)
        self.stamps_enabled = bool(stamps)
        self.flags = kernel_flags() if flags is None else frozenset(flags)
        self.kern = K.KmlaDecode(
            self.heads,
            self.splits,
            topk=_TOPK,
            stamps=self.stamps_enabled,
            use_pdl=self.pdl,
            flags=self.flags,
        )
        n_ws = workspace_num_floats(self.max_rows, self.heads, self.splits)
        self.ws = torch.zeros(n_ws, dtype=torch.float32, device=device)
        n_stamps = (2 * self.splits + self.max_rows * self.splits) if self.stamps_enabled else 1
        self.stamps = torch.zeros((n_stamps, 256), dtype=torch.int64, device=device)
        self.compiled = None

    def _dlpack_args(self, kv_u8, q_u8, idx, out):
        from cutlass.cute.runtime import from_dlpack

        return (
            from_dlpack(kv_u8.detach(), assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(q_u8.detach(), assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(idx.detach(), assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(out.detach(), assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(self.ws, assumed_align=16),
            from_dlpack(self.stamps, assumed_align=16),
        )

    def run(
        self,
        q,
        kv_rows_u8,
        idx,
        out,
        *,
        scale_log2: float,
        out_scale: float,
    ) -> None:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        import torch

        rows = q.shape[0]
        q_u8 = q.view(torch.uint8).reshape(rows * self.heads, _D_QK)
        kv_t, q_t, idx_t, out_t, ws_t, st_t = self._dlpack_args(kv_rows_u8, q_u8, idx, out)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        s_log2 = cutlass.Float32(scale_log2)
        o_scale = cutlass.Float32(out_scale)
        if self.compiled is None:
            self.compiled = cute.compile(
                self.kern, kv_t, q_t, idx_t, out_t, ws_t, s_log2, o_scale, st_t, stream
            )
        self.compiled(kv_t, q_t, idx_t, out_t, ws_t, s_log2, o_scale, st_t, stream)


def prepare(
    *,
    heads: int,
    max_rows: int,
    device=None,
    pdl: Optional[bool] = None,
) -> None:
    """Eagerly compile & warm up every reachable split factor before CUDA-graph capture."""
    import torch

    if not is_enabled() or heads not in heads_set() or max_rows < 1:
        return
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, str):
        device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    cap = tuple(torch.cuda.get_device_capability(device))
    if cap not in _SUPPORTED_CAPABILITIES:
        logger.info("sm103_fp8_kmla: skipping prepare on unsupported SM capability %s", cap)
        return

    sms = _device_sms(device)
    pdl_flag = use_pdl() if pdl is None else bool(pdl)
    flags = kernel_flags()
    for s in split_set(max_rows, sms):
        key = (device.index, heads, s, pdl_flag, flags)
        existing = _RUNNERS.get(key)
        if existing is not None and existing.max_rows >= max_rows:
            continue
        rows_s = [r for r in range(1, max_rows + 1) if splits_for(r, sms) == s]
        cap_rows = max(rows_s) if rows_s else max_rows
        runner = KmlaRunner(heads, s, device, cap_rows, pdl=pdl_flag, flags=flags)
        q = torch.zeros((1, heads, _D_QK), dtype=torch.float8_e4m3fn, device=device)
        kv = torch.zeros((64, _D_QK), dtype=torch.uint8, device=device)
        idx = torch.full((1, _TOPK), -1, dtype=torch.int32, device=device)
        idx[0, 0] = 0
        out = torch.empty((1, heads, _D_NOPE), dtype=torch.bfloat16, device=device)
        runner.run(q, kv, idx, out, scale_log2=1.0, out_scale=1.0)
        torch.cuda.synchronize(device)
        if existing is not None:
            _RETIRED.append(existing)
        _RUNNERS[key] = runner
        logger.info(
            "sm103_fp8_kmla: compiled sm_103a sm103_fp8_kmla (heads=%d, splits=%d, "
            "ws_rows=%d, sms=%d, pdl=%s, flags=%s)",
            heads,
            s,
            runner.max_rows,
            sms,
            pdl_flag,
            ",".join(sorted(flags)),
        )


def compute_max_rows_for_backend(backend: Any, model_runner: Any) -> int:
    """Compute max decode/verify rows per call for workspace pre-allocation."""
    from sglang.srt.environ import envs

    override = envs.SGLANG_DSA_SM103_FP8_KMLA_MAX_ROWS.get()
    if override > 0:
        return override
    max_reqs = int(getattr(model_runner, "max_running_requests", 1) or 1)
    spec_n = int(getattr(backend, "speculative_num_draft_tokens", 1) or 1)
    # Include safety floor for CUDA-graph decode buckets (e.g. bs up to 64 * draft tokens)
    return max(max_reqs * max(spec_n, 1), 1)


def prepare_for_backend(backend: Any, model_runner: Any) -> None:
    """Hook called at the end of `DeepseekSparseAttnBackend.__init__`."""
    backend._sm103_fp8_kmla_enabled = False
    backend._sm103_fp8_kmla_max_rows = 0
    if not is_enabled():
        return
    if getattr(backend, "dsa_kv_nvfp4", False):
        logger.info("sm103_fp8_kmla: disabled (nvfp4_ds_mla KV cache is unsupported; FP8 KV required)")
        return
    if getattr(backend, "kv_lora_rank", 0) != _D_NOPE or getattr(backend, "qk_rope_head_dim", 0) != _D_ROPE:
        return
    if getattr(backend, "kv_cache_dim", 0) != _D_QK:
        return
    if getattr(backend, "hisparse_coordinator", None) is not None:
        return
    cap = getattr(backend, "device_capability", None)
    if cap is not None and tuple(cap) not in _SUPPORTED_CAPABILITIES:
        return
    heads = int(getattr(backend, "num_q_heads", 0) or 0)
    if heads not in heads_set():
        return
    max_rows = compute_max_rows_for_backend(backend, model_runner)
    backend._sm103_fp8_kmla_enabled = True
    backend._sm103_fp8_kmla_max_rows = max_rows
    try:
        prepare(heads=heads, max_rows=max_rows, device=getattr(backend, "device", None))
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "sm103_fp8_kmla: eager prepare failed (%s); disabling KMLA and falling back to prims_ts",
            exc,
        )
        backend._sm103_fp8_kmla_enabled = False


def try_sm103_fp8_kmla_forward(
    *,
    backend: Any,
    q_all,
    kv_cache,
    page_table_1,
    forward_batch: Any,
    layer: Any,
    k_scale: float,
    is_prefill: bool,
    partial: bool,
    row_plan: Any,
    restore_live_rows: Callable[[Any, Any], Any],
):
    """Attempt to run `KmlaDecode` inside `DeepseekSparseAttnBackend._forward_trtllm`.

    Returns BF16 output tensor `[physical_rows, H, 512]` if engaged, or `None` to fall
    through cleanly to `_forward_prims_ts` / `trtllm-gen`.
    """
    if not getattr(backend, "_sm103_fp8_kmla_enabled", False) or not is_enabled():
        return None

    import torch

    mode_tag = classify_forward_mode(forward_batch, is_prefill)
    max_rows = int(getattr(backend, "_sm103_fp8_kmla_max_rows", 0) or 0)
    cap = getattr(backend, "device_capability", None)
    why = check_kmla_eligibility(
        q_dtype_name=str(q_all.dtype),
        q_shape=tuple(int(x) for x in q_all.shape),
        layer_heads=int(getattr(layer, "tp_q_head_num", q_all.shape[1])),
        kv_lora_rank=int(getattr(backend, "kv_lora_rank", 0)),
        qk_rope_head_dim=int(getattr(backend, "qk_rope_head_dim", 0)),
        kv_element_size=int(kv_cache.element_size()),
        kv_last_dim=int(kv_cache.shape[-1]),
        dsa_kv_nvfp4=bool(getattr(backend, "dsa_kv_nvfp4", False)),
        idx_dtype_name=str(page_table_1.dtype),
        idx_shape=tuple(int(x) for x in page_table_1.shape),
        idx_strides=tuple(int(x) for x in page_table_1.stride()),
        partial=bool(partial),
        hisparse_enabled=getattr(backend, "hisparse_coordinator", None) is not None,
        forward_mode_tag=mode_tag,
        device_capability=tuple(cap) if cap is not None else None,
        max_rows=max_rows,
    )
    if why is not None:
        log_key = ("skip", why.split(" ")[0])
        if log_key not in _LOGGED:
            _LOGGED.add(log_key)
            logger.info("sm103_fp8_kmla: falling back to stock/prims_ts (%s)", why)
        return None

    kv_rows_u8 = _flatten_kv_rows_u8(kv_cache)
    if kv_rows_u8 is None:
        return None

    if not q_all.is_contiguous():
        q_all = q_all.contiguous()

    rows, heads, _ = q_all.shape
    device = q_all.device
    sms = _device_sms(device)
    splits = splits_for(rows, sms)
    pdl_flag = use_pdl()
    flags = kernel_flags()
    key = (device.index, heads, splits, pdl_flag, flags)
    runner = _RUNNERS.get(key)
    if runner is None or rows > runner.max_rows:
        if torch.cuda.is_current_stream_capturing():
            nk = ("nocap", heads, splits, rows)
            if nk not in _LOGGED:
                _LOGGED.add(nk)
                logger.warning(
                    "sm103_fp8_kmla: no prepared runner for rows=%d heads=%d splits=%d during "
                    "CUDA-graph capture; falling back to prims_ts",
                    rows,
                    heads,
                    splits,
                )
            return None
        new_max = max(max_rows, rows)
        new_runner = KmlaRunner(heads, splits, device, new_max, pdl=pdl_flag, flags=flags)
        if runner is not None:
            _RETIRED.append(runner)
        _RUNNERS[key] = new_runner
        runner = new_runner

    out = q_all.new_empty((rows, heads, _D_NOPE), dtype=torch.bfloat16)
    sm_scale = float(getattr(layer, "scaling", 1.0))
    k_scale_f = 1.0 if k_scale is None else float(k_scale)
    bmm1_scale = sm_scale * k_scale_f
    scale_log2 = bmm1_scale * math.log2(math.e)
    out_scale = k_scale_f
    runner.run(
        q_all,
        kv_rows_u8,
        page_table_1[:rows],
        out,
        scale_log2=scale_log2,
        out_scale=out_scale,
    )

    act_key = ("active", heads, splits, pdl_flag, mode_tag)
    if act_key not in _LOGGED:
        _LOGGED.add(act_key)
        logger.info(
            "sm103_fp8_kmla: active (mode=%s, heads=%d, splits=%d, first_rows=%d, "
            "ws_rows=%d, pdl=%s)",
            mode_tag,
            heads,
            splits,
            rows,
            runner.max_rows,
            pdl_flag,
        )
    return restore_live_rows(out, row_plan)
