"""Row layout at the NPU GLM Zigzag prefill MoE boundary."""

from typing import NamedTuple

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.cp.padding import pad_local_rows
from sglang.srt.layers.moe.utils import (
    get_deepep_mode,
    get_moe_a2a_backend,
    get_moe_ascend_ops_config,
)
from sglang.srt.runtime_context import get_forward, get_parallel


class ZigzagMoERows(NamedTuple):
    """Routing bounds for a single CP shard per EP rank."""

    local: int
    maximum: int
    routed: int

    @classmethod
    def prepare(cls, meta, query_ends):
        # Untrimmed local routing still needs the prefix bound for TopK.
        meta.moe_local_token_count = query_ends[-1]
        meta.npu_moe_rows = None
        parallel = get_parallel()
        if not (parallel.attn_cp_size == parallel.tp_size == parallel.moe_ep_size):
            return None

        backend = get_moe_a2a_backend()
        if backend.is_deepep():
            mode = get_deepep_mode().resolve(get_forward().is_extend_in_batch)
            if not mode.is_normal() or envs.SGLANG_ZBAL_LOCAL_MEM_SIZE.get() > 0:
                return None
            variable_rows = True
        elif backend.is_ascend_ops():
            if get_moe_ascend_ops_config().prefill != "fused_op":
                return None
            # A2/A3 need equal physical rows. A5 accepts unequal lengths
            # and does not accept an active mask.
            variable_rows = is_npu_arch35()
        elif backend.is_ascend_fuseep():
            variable_rows = False
        else:
            return None

        rank = parallel.attn_cp_rank
        lengths = meta.per_rank_logical_token or meta.per_rank_actual_token
        local, maximum = lengths[rank], max(lengths)
        assert 0 < local <= maximum <= meta.per_rank_actual_token[rank]
        routed = local if variable_rows else maximum
        if local == routed:
            meta.moe_local_token_count = None
        meta.npu_moe_rows = cls(local, maximum, routed)
        return meta.npu_moe_rows

    def run(self, moe_forward, hidden_states, forward_batch, input_ids_global):
        meta = forward_batch.attn_cp_metadata
        assert hidden_states.shape[0] == meta.per_rank_actual_token[0]
        if input_ids_global is not None and self.routed < hidden_states.shape[0]:
            input_ids_global = input_ids_global[: self.routed]
        output = moe_forward(
            hidden_states[: self.routed],
            forward_batch,
            input_ids_global=input_ids_global,
        )
        # Shared experts can produce nonzero values even for zero-weight routes.
        return pad_local_rows(output[: self.local], meta, dim=0)
