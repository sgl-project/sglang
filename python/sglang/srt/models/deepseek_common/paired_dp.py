"""Paired DP4 exchange for serialized BF16 mHC verification graphs."""

import torch

from sglang.kernels.ops.communication.dsv41 import mhc_peer_post
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_parallel


class PairedDpTransport:
    """Two distinct buffers private to one serialized verification graph family.

    Publishing the peer sums joins all readers of the multicast buffer.
    Every peer finishes its fold before contributing to the next multicast,
    which completes before the next peer sum can overwrite the return buffer.
    The terminal barrier covers the last fold across graph boundaries.
    """

    # The widest key has 384 gathered rows, or 2304 top-six routes.
    _KEYS = (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96)

    @classmethod
    def create(cls, config, live):
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            _on_all_ranks,
            is_multicast_supported,
        )
        from sglang.srt.layers.dp_attention import (
            get_dp_dtype,
            get_dp_hidden_size,
            world_dp_gather_enabled,
        )
        from sglang.srt.layers.moe import (
            get_moe_runner_backend,
            should_use_dp_reduce_scatterv,
        )
        from sglang.srt.layers.moe.utils import current_moe_backends

        parallel = get_parallel()
        group = parallel.tp_group
        # Vote before allocating or capturing any peer barriers. Each graph
        # runner owns both buffers, including across changing padded keys.
        supported = (
            parallel.tp_size == parallel.attn_dp_size == parallel.moe_ep_size == 4
            and parallel.attn_tp_size == parallel.attn_cp_size == parallel.pp_size == 1
            and group.rank_in_group == parallel.attn_dp_rank
            and config.model_type == "deepseek_v41"
            and config.hc_pre_from_prev_sublayer
            and config.hc_mult == 4
            and get_dp_hidden_size() == 5120
            and get_dp_dtype() == torch.bfloat16
            and should_use_dp_reduce_scatterv()
            and current_moe_backends().boundary_reduction in ("rsv", "rs+rsv")
            and get_moe_runner_backend().is_humming()
            and not world_dp_gather_enabled()
            and not envs.SGLANG_SHARED_EXPERT_TP1.get()
            and envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()
            and not envs.SGLANG_OPT_USE_FLASHINFER_MHC.get()
            and not get_exec().deterministic.enable_deterministic_inference
            and not is_batch_invariant_mode_enabled()
            and torch.cuda.get_device_capability(group.device) == (9, 0)
            and live.shape == (4,)
            and live.dtype == torch.int32
            and live.is_cuda
            and live.is_contiguous()
        )
        if not _on_all_ranks(group.cpu_group, supported):
            return None
        if not is_multicast_supported(group.cpu_group, group.device):
            return None
        obj = cls(group.device_group, device=group.device, live=live)
        mapped = bool(obj.handle.multicast_ptr and obj.gather_handle.multicast_ptr)
        if _on_all_ranks(group.cpu_group, mapped):
            return obj
        return None

    def __init__(self, group, *, device, live):
        import torch.distributed._symmetric_memory as sm

        assert group.size() == 4 and torch.cuda.get_device_capability(device)[0] == 9
        self.live = live
        capacity = 4 * self._KEYS[-1] * 5120
        self.sums = sm.empty(capacity, dtype=torch.bfloat16, device=device)
        self.handle = sm.rendezvous(self.sums, group.group_name)
        self.peers = tuple(
            self.handle.get_buffer(
                (self.handle.rank + i) % 4, (capacity,), torch.bfloat16
            )
            for i in (1, 2, 3, 4)
        )
        self.rows = sm.empty(capacity, dtype=torch.bfloat16, device=device)
        self.gather_handle = sm.rendezvous(self.rows, group.group_name)
        self.row_peers = (self.rows,) + tuple(
            self.gather_handle.get_buffer(
                (self.handle.rank + i) % 4, (capacity,), torch.bfloat16
            )
            for i in (1, 2, 3)
        )
        self.written = None
        self.pending = False
        self.pairs = self.direct = 0

    @classmethod
    def eligible(cls, batch, m):
        # All ranks capture the same padded key. The live counts, including
        # zero on idle ranks, affect only the reads inside the post kernel.
        return (
            m in cls._KEYS
            and batch.forward_mode.is_target_verify()
            and batch.dp_padding_mode.is_max_len()
            and batch.global_num_tokens_cpu == [m] * 4
        )

    def destinations(self, m):
        assert not self.pending and self.written is None and m in self._KEYS
        start = self.handle.rank * m * 5120
        rows = tuple(
            buf.narrow(0, start, m * 5120).view(m, 5120) for buf in self.row_peers
        )
        self.written = rows[0]
        return rows

    def gather(self, local):
        assert not self.pending
        assert local.dtype == torch.bfloat16 and local.shape[1:] == (5120,)
        m = local.shape[0]
        if self.written is None:
            # A shortcut may supply normalized rows without running combine.
            # Match the direct path's publication barrier in either case.
            for dest in self.destinations(m):
                dest.copy_(local)
        else:
            assert local is self.written
            self.direct += 1
        self.written = None
        self.pending = True
        self.rows_per_rank = m
        self.gather_handle.barrier()
        return self.rows[: 4 * local.numel()].view(-1, 5120)

    def publish(self, routed, shared):
        assert self.pending and routed.shape == (4 * self.rows_per_rank, 5120)
        assert routed.dtype == torch.bfloat16
        target = self.sums[: routed.numel()].view_as(routed)
        if shared is None:
            target.copy_(routed)
        else:
            assert shared.shape == routed.shape and shared.dtype == routed.dtype
            torch.add(routed, shared, out=target)
        self.handle.barrier()
        return self

    def consume_post(self, residual, post, comb):
        assert self.pending and residual.shape[0] == self.rows_per_rank
        updated = mhc_peer_post(
            self.peers, self.live, self.handle.rank, residual, post, comb
        )
        self.pending = False
        self.pairs += 1
        return updated

    def finish(self, layers):
        assert not self.pending and self.written is None and self.pairs == layers
        self.handle.barrier()
        direct = self.direct
        self.pairs = self.direct = 0
        return direct
