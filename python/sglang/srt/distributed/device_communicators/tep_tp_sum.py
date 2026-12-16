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
_STATE = {"op": None, "calls": 0}
_HCPF_MOD = "sglang.srt.layers.q38_hcpf"


def all_reduce(group, x):
    """The summed tensor, or None when the stock all-reduce should run."""
    if not (group.world_size == 4 and x.dtype is torch.bfloat16 and x.dim() == 2
            and x.shape[1] == 2560 and 1 <= x.shape[0] <= _MAX_ROWS):
        return None
    import torch.distributed as dist

    from sglang.srt.layers.dp_attention import is_sm103_tep

    if not is_sm103_tep() or dist.get_world_size() != 4 or group.rank_in_group != dist.get_rank():
        return None
    from sglang.kernels.ops.trtllm_cute import tep_allreduce

    capturing = torch.cuda.is_current_stream_capturing()
    if _STATE["op"] is None:
        if capturing:
            return None
        _STATE["op"] = tep_allreduce.build_tp_sum(dist.get_rank(), True, early=True)
        if _HCPF_MOD in sys.modules:  # LLHC2: compile the folded launch outside any capture
            from sglang.kernels.ops.gemm import hcpf_kern

            for npin in {hcpf_kern.NPIN, sys.modules[_HCPF_MOD].SLOTS}:
                hcpf_kern._tp_fold_fn(dist.get_rank(), npin)
    if not capturing:
        return None
    x = x.contiguous()
    if x.shape[0] > 16 and x.shape[0] not in _WIDE_LOGGED:
        _WIDE_LOGGED.add(x.shape[0])
        logging.getLogger(__name__).info("Q38_TEP_WIDE_ENGAGED site=tp_sum rows=%d", x.shape[0])
    slot = _STATE["calls"] % tep_allreduce.SLOTS
    _STATE["calls"] += 1
    hcpf = sys.modules.get(_HCPF_MOD)
    if hcpf is not None and hcpf.wants("attn", x.shape[0]):  # LLHC2: the attention write-back folded in
        return hcpf.tp_sum(_STATE["op"], x, slot)
    return _STATE["op"](x, slot)
