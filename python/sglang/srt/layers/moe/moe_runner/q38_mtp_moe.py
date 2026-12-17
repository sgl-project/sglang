"""MTPENG2 D2a (SGLANG_MTPENG1_MOE=1, read per call; q38_ab key): the Qwen4 MTP draft's routed FP8 MoE behind the
target's one-launch MoeDecodeFront.

The AR1 D6 draft (SGLANG_Q38_DRAFT_FP8_DEFER=1) runs router split-K GEMM -> per_token_group_quant_fp8 -> trtllm-gen
routing -> FC1 / act / FC2 (FlashInfer trtllm_fp8_block_scale_moe, do_finalize=False) -> the fused finalize all-reduce.
Here MoeDecodeFrontKernel (fp8 mode) computes the router logits, the top-10 Renormalize routing, the E4M3 x with the
served per-128 quant arithmetic and the pre-routed tables in one launch, and FlashInfer's DeepSeek-FP8 DA body runs
FC1 / act / FC2 at the stock op's tactic. That body only runs finalized (FlashInfer 0.7.2 policy guard), so the routed
sum comes back as y [rows, H] and the draft's finalize all-reduce runs at top-k 1 (y, weight 1.0): the finalize rounds
the routed sum to BF16 before the gated shared add in both forms.

The stock op's runner, kwargs and tactic come from its own AutoTuner.choose_one call: every eager call first runs the
stock routed experts once and records them (warmup and capture-warmup calls are eager), so the tuner key, PDL gate and
tactic are the stock call's (an untuned fallback tactic [-1, -1] runs as the launcher's default tile and config).
Captured calls whose state is missing take the stock path (MTPENG1_MOE_FALLBACK line).

SGLANG_MTPENG1_MOE=2 (form ii): the same body runs unfinalized through a FlashInfer fused-MoE module rebuilt from the
image's own sources with only the two DeepSeek FP8 DA-body do_finalize guards removed: SGLANG_MTPENG2_FI_SO (a .so
built by mtpeng2/bench/fi_build.py) if set, else the same build made at first use through FlashInfer's JIT (_fi_build).
FC2's permuted rows (the prepared gemm2_output), the front's e2p and weights then go to the unchanged top-k 10 D6
finalize, as on the target's NVFP4 front path.
"""
from __future__ import annotations

import copy
import logging
import os
import time
import types

import torch

from sglang.kernels.ops import q38_engaged as _q38e

logger = logging.getLogger(__name__)

E, TOP_K, H, K_WARPS, NL = 512, 10, 2560, 20, 128
MAX_ROWS = 8
_OP = "flashinfer::trtllm_fp8_block_scale_moe"
_STATE: dict = {}  # front fns, tables, constants
_RUN: dict = {}  # (id(experts), rows) -> (runner, runner kwargs, tactic) of the stock call
DEBUG = [None]  # check scripts set a dict: run() then keeps its last front outputs there
_FI_NAME, _FI_SHA8 = "fused_moe_trtllm_sm107_me2", "bb52ac7c"  # fi_build.py's module name and patched-launcher sha1[:8]
_FI_GUARD = 'TVM_FFI_ICHECK(args->do_finalize) << "DeepSeek FP8 DA bodies require finalized output.";'


def mode() -> int:
    """0 off, 1 finalized DA body + top-k 1 finalize, 2 unfinalized DA body (patched module) + top-k 10 finalize."""
    v = os.environ.get("SGLANG_MTPENG1_MOE", "0")
    return int(v) if v in ("1", "2") else 0


def on() -> bool:
    return mode() > 0


def _fi_build() -> str:
    """fi_build.py's module from the image's own FlashInfer sources (same JitSpec, name, patched text and flags), kept
    in FlashInfer's JIT cache: the first process on a node compiles it, later ones find ninja up to date."""
    import dataclasses
    import hashlib
    from pathlib import Path

    from filelock import FileLock
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.cpp_ext import host_compiler_is_gcc
    from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module

    spec = gen_trtllm_gen_fused_moe_sm100_module(enable_rubin=torch.cuda.get_device_capability() == (10, 7))
    src = jit_env.FLASHINFER_CSRC_DIR / "trtllm_fused_moe_kernel_launcher.cu"
    txt = src.read_text()
    assert txt.count(_FI_GUARD) == 2, f"MTPENG2: expected 2 DeepSeek FP8 DA do_finalize guards in {src}"
    new = txt.replace(_FI_GUARD, "/* MTPENG2: DeepSeek FP8 DA bodies may run unfinalized (FC2 -> gemm2_output) */")
    sha = hashlib.sha1(new.encode()).hexdigest()[:8]
    assert sha == _FI_SHA8, f"MTPENG2: patched launcher sha1[:8] {sha} != {_FI_SHA8} (not the gated FlashInfer source)"
    dst = jit_env.FLASHINFER_GEN_SRC_DIR / _FI_NAME / src.name
    srcs = [dst if Path(s) == src else s for s in spec.sources]
    assert srcs.count(dst) == 1, "MTPENG2: launcher source not found in the fused-MoE JitSpec"
    # The copy loads beside the stock module: no STB_GNU_UNIQUE merge of its template / inline statics (LLQSA1).
    gu = ["-fno-gnu-unique"] if host_compiler_is_gcc() else []
    spec2 = dataclasses.replace(
        spec, name=_FI_NAME, sources=srcs,
        extra_include_dirs=list(spec.extra_include_dirs or []) + [jit_env.FLASHINFER_CSRC_DIR],
        extra_cflags=list(spec.extra_cflags or []) + gu,
        extra_cuda_cflags=list(spec.extra_cuda_cflags or []) + [f"-Xcompiler={f}" for f in gu])
    with FileLock(spec2.lock_path, thread_local=False):
        if not dst.exists() or dst.read_text() != new:  # rewriting an equal file would make ninja rebuild
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(new)
        spec2.build()
    return str(spec2.jit_library_path)


def _fi_op():
    """The form (ii) FlashInfer fused-MoE module, loaded once outside capture: SGLANG_MTPENG2_FI_SO if set, else
    _fi_build() (scored images mount no Lustre path)."""
    if "fi_op" not in _STATE:
        if torch.cuda.is_current_stream_capturing():
            return None
        import tvm_ffi
        from flashinfer.jit.cubin_loader import setup_cubin_loader

        t0 = time.time()
        path = os.environ.get("SGLANG_MTPENG2_FI_SO", "")
        how = "env" if path else "build"
        path = path or _fi_build()
        op = tvm_ffi.load_module(path)
        setup_cubin_loader(path)
        _STATE["fi_op"], _STATE["fi_path"] = op, path
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        logger.info("MTPENG2_FI_MODULE rank=%d src=%s path=%s (%.1f s)", rank, how, path, time.time() - t0)
    return _STATE["fi_op"]


def wants(hidden: torch.Tensor, mlp) -> bool:
    rows = hidden.shape[0]
    ex = mlp.experts
    gw = mlp.gate.weight
    w13 = getattr(ex, "w13_weight", None)
    return (1 <= rows <= MAX_ROWS and mlp._q38_d6 and hidden.dtype == torch.bfloat16 and hidden.shape[1] == H
            and hidden.stride(1) == 1 and hidden.stride(0) % 8 == 0
            and gw.dtype == torch.bfloat16 and tuple(gw.shape) == (E, H) and gw.is_contiguous()
            and w13 is not None and w13.dtype == torch.float8_e4m3fn
            and ex.num_local_experts == NL and ex.num_experts == E
            and not torch.compiler.is_compiling())


def _fallback(why: str, rows: int) -> None:
    # M13/M14 q38_engaged (ENG1 form): one line per rank and (why, rows), at the first captured call
    _q38e.log_captured("MTPENG1_MOE_FALLBACK", (why, rows), "sites %s=1 (rows=%d)", why, rows)


def _record_stock(hidden, mlp):
    """Run the stock routed experts once (eager) and keep the FP8 op's runner, kwargs and tactic."""
    from flashinfer.autotuner import AutoTuner

    seen = {}
    orig = AutoTuner.choose_one

    def spy(self, custom_op, runners, tuning_config, inputs, **kw):
        out = orig(self, custom_op, runners, tuning_config, inputs, **kw)
        if custom_op == _OP and len(runners) == 1:
            seen.update(runner=runners[0], kw=dict(kw), tactic=out[1])
        return out

    AutoTuner.choose_one = spy
    try:
        deferred = mlp._forward_router_experts(hidden, defer_finalize=True)
    finally:
        AutoTuner.choose_one = orig
    if "runner" in seen and not AutoTuner.get().is_tuning_mode:
        tac = seen["tactic"]
        tac = [-1, -1] if isinstance(tac, int) else [int(v) for v in tac]
        _RUN[(id(mlp.experts), hidden.shape[0])] = (seen["runner"], seen["kw"], tac)
    return deferred


def _default_tile(rows):
    """FlashInfer selectDefaultTileN for the fallback tactic (the stock call when the tuner has no entry for rows):
    the tile below the first supported tile >= rows * top_k / local experts; the launcher then picks its default config."""
    tiles = (8, 16, 32, 64, 128)
    i = next((j for j, t in enumerate(tiles) if t >= rows * TOP_K / NL), len(tiles) - 1)
    return tiles[max(i - 1, 0)]


def _front(rows, stride, tile):
    key = ("fn", rows, stride, tile)
    if key in _STATE:
        return _STATE[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from sglang.kernels.ops.trtllm_cute.moe_decode_front import MoeDecodeFrontKernel

    kern = MoeDecodeFrontKernel(num_rows=rows, k_extent=H, k_warps=K_WARPS, use_pdl=True, num_experts=E, top_k=TOP_K,
                                num_local=NL, tile=tile, a_stride=stride, fp8=True)
    dev = torch.device("cuda", torch.cuda.current_device())
    a = torch.empty([rows, stride], dtype=torch.bfloat16, device=dev)[:, :H]
    w = torch.empty([E, H], dtype=torch.bfloat16, device=dev)
    c = torch.empty([rows, E], dtype=torch.bfloat16, device=dev)
    z = cutlass.Int64(0)
    fn = cute.compile(kern, from_dlpack(a, assumed_align=16), from_dlpack(w, assumed_align=16),
                      from_dlpack(c, assumed_align=16), z, z, z, z, z, z, z, cutlass.Int32(0), z,
                      cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    _STATE[key] = fn
    return fn


def _tables(ex, rows, tile, dev):
    """Per layer (its FP8 experts) and (rows, tile): front tables, ids, weights, staging buffer, metadata slot."""
    from flashinfer.fused_moe.core import TrtllmMoERoutingMetadataSlot

    from sglang.srt.layers.moe.moe_runner import decode_front as dfm

    key = ("tab", ex.w13_weight.data_ptr(), rows, tile)
    if key in _STATE:
        return _STATE[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    sizes = dfm._table_sizes(rows, NL, tile)
    tab = torch.zeros(sum(sizes) + dfm.AUX_PAD, dtype=torch.int32, device=dev)
    tw = torch.zeros((rows, TOP_K), dtype=torch.bfloat16, device=dev)
    tids = torch.zeros((rows, TOP_K), dtype=torch.int32, device=dev)
    stage = torch.zeros(32 * E, dtype=torch.int32, device=dev)
    e2p, p2t, cte, ctl, nct, npd = torch.split(tab[: sum(sizes)], sizes)
    i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
    md = TrtllmMoERoutingMetadataSlot(
        tile_n=tile, total_num_padded_tokens=npd, expanded_idx_to_permuted_idx=e2p, permuted_idx_to_token_idx=p2t,
        expert_weights=tw, expert_count_histogram=i32(1024), num_tokens_per_expert=i32(512),
        cta_idx_xy_to_batch_idx=cte, cta_idx_xy_to_mn_limit=ctl, num_non_exiting_ctas=nct)
    # top-k 1 finalize operands: the routed sum y is row t of its own, weight 1.0
    one = (torch.arange(rows, dtype=torch.int32, device=dev), torch.ones((rows, 1), dtype=torch.bfloat16, device=dev))
    _STATE[key] = (tab, tids, tw, stage, md, one)
    return _STATE[key]


def run(hidden: torch.Tensor, mlp):
    """The draft's routed experts as a top-k 1 deferred triple (gemm2_out = y, idx = arange, weights = 1), or the
    stock deferred output (eager calls record the stock op and fall through to D2a; missing state -> stock)."""
    from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs

    rows = hidden.shape[0]
    ex = mlp.experts
    m = mode()
    cap = torch.cuda.is_current_stream_capturing()
    if not cap:
        stock = _record_stock(hidden, mlp)
        if m == 2:
            _fi_op()
    rec = _RUN.get((id(ex), rows))
    if rec is None:
        _fallback("no_stock_record", rows)
        return stock if not cap else mlp._forward_router_experts(hidden, defer_finalize=True)
    runner, kw, tac = rec
    tile = tac[0] if min(tac) >= 0 else _default_tile(rows)  # untuned rows: the launcher resolves [-1, -1] itself
    fn = _front(rows, hidden.stride(0), tile)
    tabs = _tables(ex, rows, tile, hidden.device)
    if fn is None or tabs is None:
        _fallback("compile", rows)
        return mlp._forward_router_experts(hidden, defer_finalize=True)
    tab, tids, tw, stage, md, one = tabs
    logits = hidden.new_empty((rows, E))
    xq = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=hidden.device)
    xsf = torch.empty((H // 128, rows), dtype=torch.float32, device=hidden.device)
    out = hidden.new_empty((rows, H))

    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    P = lambda t: cutlass.Int64(t.data_ptr())  # noqa: E731
    fn(from_dlpack(hidden, assumed_align=16), from_dlpack(mlp.gate.weight, assumed_align=16),
       from_dlpack(logits, assumed_align=16), cutlass.Int64(0), P(xq), P(xsf), P(tids), P(tw), P(tab), P(stage),
       cutlass.Int32(ex.moe_ep_rank * NL), cutlass.Int64(0), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    flat = MoeRunnerInputs(output=out, routing_logits=logits, topk_ids=tids, expert_weights=tw, hidden_states=xq,
                           hidden_states_scale=xsf, gemm1_lora_delta=None, per_token_scale=None).to_list()
    mdl = list(md.tensors())
    if m == 2:
        op = _STATE.get("fi_op")
        if op is None:
            _fallback("no_fi_so", rows)
            return mlp._forward_router_experts(hidden, defer_finalize=True)
        key = ("r2", id(runner))
        if key not in _STATE:  # the stock runner (tuner state, kwargs) bound to the rebuilt module
            r2 = copy.copy(runner)
            r2.moe_op = op
            _STATE[key] = r2
        runner = _STATE[key]
    kwf = dict(kw, do_finalize=m == 1)  # stock FlashInfer 0.7.2: DeepSeek FP8 DA bodies run finalized only
    ws = runner.forward(flat, tactic=tac, do_preparation=True, da_routing_metadata=mdl, **kwf)
    r = runner.forward(flat, tactic=tac, da_routing_metadata=mdl, da_body_workspace=ws, **kwf)
    if len(r):  # DA bodies write `output` (finalized) or the prepared gemm2_output, and return []
        raise RuntimeError("MTPENG2 D2a: the DA body returned %d tensors" % len(r))
    e2p = md.expanded_idx_to_permuted_idx
    if DEBUG[0] is not None:
        DEBUG[0].update(logits=logits, xq=xq, xsf=xsf, tids=tids, tw=tw, e2p=e2p, tac=tac, ws=ws)
    _q38e.log_captured("MTPENG1_MOE", (m, rows, tile, str(tac)), "sites f%d_r%d=1 (tile=%d tactic=%s rank_off=%d)",
                       m, rows, tile, tac, ex.moe_ep_rank * NL)
    if m == 2:  # FC2's permuted rows (DeepSeekFP8DABodyBuffers FFI[4]) into the unchanged top-k 10 finalize
        g2 = ws[4] if isinstance(ws[4], torch.Tensor) else torch.from_dlpack(ws[4])
        return types.SimpleNamespace(gemm2_out=g2, expanded_idx_to_permuted_idx=e2p, expert_weights=tw)
    return types.SimpleNamespace(gemm2_out=out, expanded_idx_to_permuted_idx=one[0], expert_weights=one[1])


def q38_preflight():
    """ovlpre hook: compile the fp8 front at rows 1 / 4 and check its x quant bitwise against the served
    per_token_group_quant_fp8 on random rows (tables are not checked here)."""
    from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8

    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    dev = torch.device("cuda", torch.cuda.current_device())
    ex = types.SimpleNamespace(w13_weight=torch.empty(1, device=dev))
    w = (torch.randn(E, H, device=dev) * 0.02).to(torch.bfloat16)
    for rows in (1, 4):
        x = (torch.randn(rows, H, device=dev) * 3).to(torch.bfloat16)
        fn = _front(rows, H, 8)
        tab, tids, tw, stage, md, one = _tables(ex, rows, 8, dev)
        xq = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=dev)
        xsf = torch.empty((H // 128, rows), dtype=torch.float32, device=dev)
        P = lambda t: cutlass.Int64(t.data_ptr())  # noqa: E731
        fn(from_dlpack(x, assumed_align=16), from_dlpack(w, assumed_align=16),
           from_dlpack(torch.empty(rows, E, dtype=torch.bfloat16, device=dev), assumed_align=16), cutlass.Int64(0),
           P(xq), P(xsf), P(tids), P(tw), P(tab), P(stage), cutlass.Int32(0), cutlass.Int64(0),
           cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        a_q, a_sf = per_token_group_quant_fp8(x, 128, column_major_scales=True)
        torch.cuda.synchronize()
        assert torch.equal(xq.view(torch.uint8), a_q.view(torch.uint8)), "MTPENG2 fp8 front: x quant not bitwise"
        assert torch.equal(xsf.view(torch.int32), a_sf.t().contiguous().view(torch.int32)), "MTPENG2 fp8 front: scales"
    _STATE.pop(("tab", ex.w13_weight.data_ptr(), 1, 8), None)
    _STATE.pop(("tab", ex.w13_weight.data_ptr(), 4, 8), None)
