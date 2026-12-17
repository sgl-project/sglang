"""TP sum of small bf16 partials on TensorRT-LLM's Lamport one-shot (GB300 TEP decode).

The attention / GDN / draft out-projection partials of a 4-rank TEP group, 1-16 rows of hidden
2560, go through kernels/ops/trtllm_cute/tep_allreduce.build_tp_sum with the dependents released
right after its PDL wait. Captured calls only (eager keeps the stock path); the slot is the
captured call count mod 3. The workspace is built at the first eligible eager call, which every
rank makes.
"""
import logging
import os
import sys

import torch

# SGLANG_Q38_TEP_WIDE_ROWS above 16 widens to the kernel's TP_SUM_MAX_ROWS (32, the slot size build_tp_sum allocates).
_MAX_ROWS = min(max(16, int(os.environ.get("SGLANG_Q38_TEP_WIDE_ROWS", "16"))), 32)
_WIDE_LOGGED: set = set()
_PUB_LOGGED: set = set()
_STATE = {"op": None, "calls": 0, "arm": None, "pending": None}
_HCPF_MOD = "sglang.srt.layers.q38_hcpf"


def _fold_npins():
    from sglang.kernels.ops.gemm import hcpf_kern

    return {hcpf_kern.NPIN, sys.modules[_HCPF_MOD].SLOTS}


def _fold_pub_ready(rank) -> bool:
    """AR1 x LLHC2: the reduce-only folded TP sum is compiled for every partial-slot count (outside capture)."""
    from sglang.kernels.ops.gemm import hcpf_kern

    ge = os.environ.get("SGLANG_Q38_HC_GE", "0") == "1"
    return all((int(rank), int(n), True, ge) in hcpf_kern._TP_FOLD for n in _fold_npins())


def pub_mode() -> int:
    """AR1 SGLANG_Q38_TEP_PUB (read per call: q38_ab key). 1 = PUB1 (SR): the split-K GEMM before a TP sum publishes
    its output to the peers' slot and the TP sum runs reduce-only. 2 = F: that GEMM also reduces (the TP sum lands in
    its output, no TP-sum launch). 0 = the served path."""
    v = os.environ.get("SGLANG_Q38_TEP_PUB", "0")
    return 2 if v == "2" else (1 if v == "1" else 0)


def pub_on() -> bool:
    return pub_mode() != 0


def arm_publish(group) -> bool:
    """RowParallelLinear, before a GEMM whose output `group` TP-sums next: let that GEMM publish."""
    if _STATE["op"] is None or _STATE["op"].fn_pub is None or not torch.cuda.is_current_stream_capturing():
        return False
    _STATE["arm"] = group
    return True


def disarm() -> None:
    _STATE["arm"] = None


def take_publish(out, fused: bool = False):
    """The split-K GEMM runner: the three peer slot views to publish `out` into (the slot the next TP sum takes) and,
    with `fused` (F), this rank's own slot views of the peers to reduce from (else None); or None. A taken publish
    must be consumed by the next TP sum on the same tensor (all_reduce raises otherwise)."""
    group, _STATE["arm"] = _STATE["arm"], None
    if group is None or _STATE["pending"] is not None or not _eligible(group, out) or not out.is_contiguous():
        return None
    from sglang.kernels.ops.trtllm_cute import tep_allreduce

    if not tep_allreduce.TepTpSum.takes(out):
        return None
    hcpf = sys.modules.get(_HCPF_MOD)
    if hcpf is not None and hcpf.wants("attn", out.shape[0]):
        # LLHC2 fold site: the folded TP sum runs reduce-only (SR); F would skip the fold launch, so it is SR here
        if not _fold_pub_ready(_STATE["op"].rank):
            if "skip" not in _PUB_LOGGED:
                _PUB_LOGGED.add("skip")
                logging.getLogger(__name__).warning("Q38_TEP_PUB_SKIP: reduce-only fold not compiled, fold sites run served")
            return None
        fused = False
    slot = _STATE["calls"] % tep_allreduce.SLOTS
    _STATE["pending"] = (out.data_ptr(), tuple(out.shape), slot, bool(fused))
    if (out.shape[0], bool(fused)) not in _PUB_LOGGED:
        _PUB_LOGGED.add((out.shape[0], bool(fused)))
        logging.getLogger(__name__).info("Q38_TEP_PUB_ENGAGED rank=%d rows=%d mode=%s", group.rank_in_group,
                                         out.shape[0], "F" if fused else "SR")
    op = _STATE["op"]
    return op.pub_views(slot, out.shape[0]), (op.own_views(slot, out.shape[0]) if fused else None)


def _eligible(group, x) -> bool:
    if not (group.world_size == 4 and x.dtype is torch.bfloat16 and x.dim() == 2
            and x.shape[1] == 2560 and 1 <= x.shape[0] <= _MAX_ROWS):
        return False
    import torch.distributed as dist

    from sglang.srt.layers.dp_attention import is_sm103_tep

    return is_sm103_tep() and dist.get_world_size() == 4 and group.rank_in_group == dist.get_rank()


def all_reduce(group, x):
    """The summed tensor, or None when the stock all-reduce should run."""
    pending, _STATE["pending"] = _STATE["pending"], None
    if pending is not None and (pending[0] != x.data_ptr() or pending[1] != tuple(x.shape)):
        raise RuntimeError(f"tep tp_sum PUB1: a published GEMM output {pending} was not TP-summed next "
                           f"(got {x.data_ptr()} {tuple(x.shape)})")
    if not _eligible(group, x):
        if pending is not None:
            raise RuntimeError("tep tp_sum PUB1: the published output's TP sum left the TEP path")
        return None
    import torch.distributed as dist

    from sglang.kernels.ops.trtllm_cute import tep_allreduce

    capturing = torch.cuda.is_current_stream_capturing()
    if _STATE["op"] is None:
        if capturing:
            return None
        _STATE["op"] = tep_allreduce.build_tp_sum(dist.get_rank(), True, early=True)
        if _HCPF_MOD in sys.modules:  # LLHC2: compile the folded launch outside any capture
            from sglang.kernels.ops.gemm import hcpf_kern

            for npin in _fold_npins():
                for ge in hcpf_kern.ge_variants():
                    hcpf_kern._tp_fold_fn(dist.get_rank(), npin, False, ge)
    if not capturing:
        if pub_on():
            _STATE["op"].compile_pub()
            if _HCPF_MOD in sys.modules:  # AR1 x LLHC2: the reduce-only folded launch
                from sglang.kernels.ops.gemm import hcpf_kern

                for npin in _fold_npins():
                    for ge in hcpf_kern.ge_variants():
                        hcpf_kern._tp_fold_fn(dist.get_rank(), npin, True, ge)
        return None
    x = x.contiguous()
    if x.shape[0] > 16 and x.shape[0] not in _WIDE_LOGGED:
        _WIDE_LOGGED.add(x.shape[0])
        logging.getLogger(__name__).info("Q38_TEP_WIDE_ENGAGED site=tp_sum rows=%d", x.shape[0])
    slot = _STATE["calls"] % tep_allreduce.SLOTS
    _STATE["calls"] += 1
    hcpf = sys.modules.get(_HCPF_MOD)
    if hcpf is not None and hcpf.wants("attn", x.shape[0]):  # LLHC2: the attention write-back folded in
        if pending is not None:
            assert pending[2] == slot and not pending[3], (pending, slot)
        return hcpf.tp_sum(_STATE["op"], x, slot, pub=pending is not None)
    if pending is not None:
        assert pending[2] == slot, (pending, slot)
        if pending[3]:  # F: the GEMM already wrote the sum into x
            return x
        return _STATE["op"](x, slot, pub=True)
    return _STATE["op"](x, slot)
