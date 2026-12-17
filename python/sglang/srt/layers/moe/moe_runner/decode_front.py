"""One-launch MoE decode front for an EP rank's deferred-finalize NVFP4 MoE (GB300 TEP decode).

For 4, 8, 12 or 16 rows of a 512-expert, top-10, hidden-2560 MoE with 128 local experts, the model
skips the router GEMM (defer_router) and TensorRT-LLM's MoeDecodeFrontKernel
(kernels/ops/trtllm_cute/moe_decode_front.py) computes the router logits, the top-10 Renormalize
routing, the NVFP4 activation quant and the pre-routed tables in one kernel. FlashInfer's
prepared-routing (DA) body then runs FC1 / FC2 at the tactic its tuner picks for the stock call.
Output ABI as q38_fused_routing.run.
"""
from __future__ import annotations

import torch

import os

from sglang.kernels.ops.q38_engaged import log_captured

# SGLANG_Q38_TEP_WIDE_ROWS above 16 adds the verify shapes up to the kernel's 32-token mask.
ROWS = tuple(r for r in range(4, 33, 4) if r <= max(16, int(os.environ.get("SGLANG_Q38_TEP_WIDE_ROWS", "16"))))
_WIDE_LOGGED: set = set()
E, TOP_K, H, K_WARPS = 512, 10, 2560, 20
_STATE: dict = {}
# Table buffer words past npd: 64 spare + 128 aux words (MOEC7: kernel probe stamps / LL hand-off at off_aux).
AUX_PAD = 64 + 128
# MOEC2 SGLANG_Q38_FRONT_EARLY (q38_ab key; part of the compile key): MoeDecodeFrontKernel's early PDL trigger mode.
_EARLY = int(os.environ.get("SGLANG_Q38_FRONT_EARLY", "0") or 0)
# (router logits placeholder, router weight, hidden states) from defer_router to run
_PENDING: dict = {}


def wants(hidden_states, gate_weight, experts) -> bool:
    rows = hidden_states.shape[0]
    if rows not in ROWS:
        return False
    from sglang.srt.layers.moe.moe_runner import q38_fused_routing as qfr

    w13 = getattr(experts, "w13_weight", None)
    return (qfr.wants(rows) and w13 is not None and w13.dtype == torch.uint8  # NVFP4 experts reach run()
            and hidden_states.dtype == torch.bfloat16 and hidden_states.shape[1] == H
            and hidden_states.stride(1) == 1 and hidden_states.stride(0) % 8 == 0
            and gate_weight.shape == (E, H) and gate_weight.is_contiguous()
            and getattr(experts, "num_local_experts", None) == 128
            and not torch.compiler.is_compiling())


def defer_router(hidden_states, gate_weight):
    """Placeholder router logits that run() fills (or computes itself when it falls back)."""
    logits = hidden_states.new_empty((hidden_states.shape[0], E))
    _PENDING["x"] = (logits, gate_weight, hidden_states)
    return logits


def take_pending(topk_output):
    """The deferred router of this call, or None."""
    p = _PENDING.get("x")
    if p is None or p[0] is not topk_output.router_logits:
        return None
    return _PENDING.pop("x")


def _table_sizes(rows, num_local, tile):
    rem = rows * TOP_K
    filled = min(num_local, rem)
    ctas = filled + ((rem - filled) // tile if rem > filled else 0)
    return [rows * TOP_K, (ctas + 1) * tile, ctas, ctas, 1, 1]


def _compile(rows, stride, num_local, tile, early=None, ts=False, ll=False, tk=False, tkc=False, tkr=1):
    early = _EARLY if early is None else early
    key = ("fn", rows, stride, num_local, tile, early) + (("ts",) if ts else ()) + (("ll",) if ll else ()) + (
        ("tk",) if tk else ()) + (("tkc",) if tkc else ()) + ((("tkr", tkr),) if tkr > 1 else ())
    if key in _STATE:
        return _STATE[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from sglang.kernels.ops.trtllm_cute.moe_decode_front import MoeDecodeFrontKernel

    fn = None
    if rows * TOP_K <= 32 * K_WARPS and num_local % 32 == 0 and num_local <= 32 * K_WARPS:
        kern = MoeDecodeFrontKernel(num_rows=rows, k_extent=H, k_warps=K_WARPS, use_pdl=True, num_experts=E,
                                    top_k=TOP_K, num_local=num_local, tile=tile, a_stride=stride, early=early,
                                    ts=ts, ll=ll, tk=tk, tkc=tkc, tkr=tkr)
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


def run(pending, *, hidden_states, topk_output, quant_info, moe_kwargs):
    """(the stock call's do_finalize=False result, moe_kwargs), or (None, moe_kwargs) after
    computing the skipped router GEMM: the caller then continues with q38_fused_routing's own
    path on the returned moe_kwargs."""
    from flashinfer.autotuner import AutoTuner
    from flashinfer.fused_moe.core import TrtllmMoERoutingMetadataSlot
    from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs

    from sglang.srt.layers.moe.moe_runner import q38_fused_routing as qfr
    from sglang.srt.layers.moe.utils import RoutingMethodType

    logits, gate_weight, deferred_hidden = pending

    def fallback():
        torch.mm(deferred_hidden, gate_weight.t(), out=logits)
        return None, moe_kwargs

    rows = hidden_states.shape[0]
    nl, off = quant_info.local_num_experts, quant_info.local_expert_offset
    cfg = topk_output.topk_config
    if not (
        cfg.top_k == TOP_K and cfg.correction_bias is None and not cfg.num_expert_group and not cfg.topk_group
        and quant_info.routing_method_type == RoutingMethodType.RenormalizeNaive
        and quant_info.global_num_experts == E and nl == 128 and off % nl == 0
        and qfr._quant_recipe_matches()
        and deferred_hidden is hidden_states
        and not AutoTuner.get().is_tuning_mode
    ):
        return fallback()
    dev = hidden_states.device
    if moe_kwargs.get("output") is None:
        moe_kwargs = dict(moe_kwargs, output=hidden_states.new_empty((rows, H)))
    ids = torch.empty((rows, TOP_K), dtype=torch.int32, device=dev)
    weights = torch.empty((rows, TOP_K), dtype=torch.bfloat16, device=dev)
    inputs = MoeRunnerInputs(output=moe_kwargs["output"], routing_logits=logits, topk_ids=ids, expert_weights=weights,
                             hidden_states=moe_kwargs["hidden_states"], hidden_states_scale=moe_kwargs["hidden_states_scale"],
                             gemm1_lora_delta=None, per_token_scale=None)
    runner, tuning_config, rkw = qfr._stock_runner(moe_kwargs, inputs)
    _, tactic = AutoTuner.get().choose_one(qfr._MOE_OP, [runner], tuning_config, inputs.to_list(), **rkw)
    tactic = [-1, -1] if isinstance(tactic, int) else [int(v) for v in tactic]
    tile = tactic[0] if min(tactic) >= 0 else qfr._default_tile_n(rows, nl, torch.cuda.get_device_capability(dev) == (10, 7))
    from sglang.srt.layers.moe.moe_runner import q38_fce

    maxt = _table_sizes(rows, nl, tile)[2]
    plan = q38_fce.prepare(rows=rows, tile=tile, maxt=maxt, quant_info=quant_info, moe_kwargs=moe_kwargs,
                           hidden_states=hidden_states) if q38_fce._arm is not None else None
    early = q38_fce.front_early(plan)
    fn = _compile(rows, hidden_states.stride(0), nl, tile, early=early,
                  ll=bool(q38_fce.front_ctrl(plan)), tk=q38_fce.front_tk(plan),
                  tkr=q38_fce.TK_REPS if q38_fce.front_tk(plan) else 1)
    if fn is None:
        log_captured("Q38_DECODE_FRONT_FALLBACK", ("compile", rows, tile), "why=compile rows=%d tile=%d", rows, tile)
        return fallback()
    early = _EARLY if early is None else early
    if early:
        log_captured("SGLANG_Q38_FRONT_EARLY", (rows, tile, early), "early=%d rows=%d tile=%d", early, rows, tile)
    # Per layer (keyed by its expert weights): tables, ids, weights, staging buffer; the deferred finalize reads them later.
    tkey = ("tab", quant_info.w13_weight.data_ptr(), rows, tile)
    if tkey not in _STATE:
        if torch.cuda.is_current_stream_capturing():
            log_captured("Q38_DECODE_FRONT_FALLBACK", ("table", rows, tile), "why=table rows=%d tile=%d", rows, tile)
            return fallback()
        sizes = _table_sizes(rows, nl, tile)
        tab = torch.zeros(sum(sizes) + AUX_PAD, dtype=torch.int32, device=dev)
        tw = torch.zeros((rows, TOP_K), dtype=torch.bfloat16, device=dev)
        tids = torch.zeros((rows, TOP_K), dtype=torch.int32, device=dev)
        stage = torch.zeros(32 * E, dtype=torch.int32, device=dev)
        e2p, p2t, cte, ctl, nct, npd = torch.split(tab[: sum(sizes)], sizes)
        i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
        md = TrtllmMoERoutingMetadataSlot(
            tile_n=tile, total_num_padded_tokens=npd, expanded_idx_to_permuted_idx=e2p, permuted_idx_to_token_idx=p2t,
            expert_weights=tw, expert_count_histogram=i32(1024), num_tokens_per_expert=i32(512),
            cta_idx_xy_to_batch_idx=cte, cta_idx_xy_to_mn_limit=ctl, num_non_exiting_ctas=nct)
        _STATE[tkey] = (tab, tids, tw, stage, md, e2p)
    tab, tids, tw, stage, md, e2p = _STATE[tkey]
    if rows > 16 and rows not in _WIDE_LOGGED and torch.cuda.is_current_stream_capturing():
        import logging

        _WIDE_LOGGED.add(rows)
        logging.getLogger(__name__).info("Q38_TEP_WIDE_ENGAGED site=decode_front rows=%d tile=%d", rows, tile)
    inputs = MoeRunnerInputs(output=moe_kwargs["output"], routing_logits=logits, topk_ids=tids, expert_weights=tw,
                             hidden_states=moe_kwargs["hidden_states"], hidden_states_scale=moe_kwargs["hidden_states_scale"],
                             gemm1_lora_delta=None, per_token_scale=None)
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    P = lambda t: cutlass.Int64(t.data_ptr())  # noqa: E731
    fn(from_dlpack(hidden_states, assumed_align=16), from_dlpack(gate_weight, assumed_align=16),
       from_dlpack(logits, assumed_align=16), P(quant_info.w13_input_scale_quant), P(moe_kwargs["hidden_states"]),
       P(moe_kwargs["hidden_states_scale"]), P(tids), P(tw), P(tab), P(stage), cutlass.Int32(off),
       cutlass.Int64(q38_fce.front_ctrl(plan)), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    if plan is not None:  # MOEC5: FC engine (+ shared expert) on the front's tables instead of FC1 / FC2
        g2 = q38_fce.run(plan, rows=rows, tile=tile, maxt=maxt, p2t=md.permuted_idx_to_token_idx,
                         cte=md.cta_idx_xy_to_batch_idx, ctl=md.cta_idx_xy_to_mn_limit, nct=md.num_non_exiting_ctas,
                         quant_info=quant_info, moe_kwargs=moe_kwargs, hidden_states=hidden_states, tids=tids,
                         stage=stage, local_start=off)
        return [g2, tw, e2p], moe_kwargs
    flat = inputs.to_list()
    mdl = list(md.tensors())
    ws = runner.forward(flat, tactic=tactic, do_preparation=True, da_routing_metadata=mdl, **rkw)
    gemm2 = runner.forward(flat, tactic=tactic, da_routing_metadata=mdl, da_body_workspace=ws, **rkw)[0]
    if not isinstance(gemm2, torch.Tensor):
        gemm2 = torch.from_dlpack(gemm2)
    return [gemm2, tw, e2p], moe_kwargs
