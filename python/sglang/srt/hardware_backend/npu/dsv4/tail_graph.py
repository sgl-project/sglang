"""Shared row buckets for Ascend V4.1 prefill after the final KV source."""

import logging
from collections import Counter
from types import SimpleNamespace

import torch

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    eager_on_graph,
)
from sglang.srt.runtime_context import get_forward, get_parallel

from .decoder_replay import ReplaySwaWrite

logger = logging.getLogger(__name__)

_WINDOW = 128
_MAX_ROWS = 1024


def bucket_rows(layout):
    if not layout or min(layout) < 0:
        return None
    peak = max(layout)
    if not 0 < peak <= _MAX_ROWS:
        return None
    return (peak + _WINDOW - 1) // _WINDOW * _WINDOW


def _group_min(value):
    group = get_parallel().tp_group
    local = torch.tensor([value], dtype=torch.int64, device="cpu")
    values = local.new_empty(group.world_size)
    all_gather_single(values, local, group=group.cpu_group)
    return values.min().item()


class _Buffers:
    """One set of stable addresses for all buckets. Only one replay runs at a time."""

    def __init__(self, cfg, device, max_rows):
        def zeros(*shape, dtype=torch.int64):
            return torch.zeros((max_rows, *shape), dtype=dtype, device=device)

        self.residual = zeros(cfg.mult, cfg.hidden, dtype=torch.bfloat16)
        self.pre = zeros(cfg.mult, dtype=torch.float32)
        self.positions = zeros()
        self.ids = zeros()
        self.write = ReplaySwaWrite.prepare(zeros())
        self.count = torch.zeros((), dtype=torch.int32, device=device)
        self.local_count = torch.zeros_like(self.count)
        self.outputs = None

    def stage(self, rows, n, state, positions, ids, write, *, tp_rank, tp_size):
        # The input may already contain TP padding. Never propagate it as live KV.
        for dst, src in (
            (self.residual, state.residual),
            (self.pre, state.pre),
            (self.positions, positions),
            (self.ids, ids),
            (self.write.slots, write.slots if write else None),
            (self.write.valid, write.valid if write else None),
        ):
            if n:
                dst[:n].copy_(src[:n])
            if n < rows:
                dst[n:rows].zero_()
        self.count.fill_(n)
        shard = rows // tp_size
        self.local_count.fill_(max(0, min(shard, n - tp_rank * shard)))

    def store(self, residual, pre, aux):
        values = (residual, pre, *aux)
        if self.outputs is None:
            max_rows = self.residual.shape[0]
            self.outputs = [
                None if x is None else x.new_empty((max_rows, *x.shape[1:]))
                for x in values
            ]
        for dst, src in zip(self.outputs, values, strict=True):
            if src is not None:
                dst[: src.shape[0]].copy_(src)

    def result(self, rows):
        # The next batch may overwrite the shared outputs before another
        # stream has consumed this batch, including the DSpark hidden states.
        residual, pre, *aux = [
            None if x is None else x[:rows].clone() for x in self.outputs
        ]
        return residual, pre, aux


@eager_on_graph
def _index(owner, layer, x, q_lora, positions, run_compressor, run_indexer):
    if owner.live is None:
        return
    backend, batch, n = owner.live
    if n:
        backend.forward_low_ratio_sources(
            layer=layer,
            x=x[:n],
            q_lora=None if q_lora is None else q_lora[:n],
            positions=positions[:n],
            forward_batch=batch,
            run_compressor=run_compressor,
            run_indexer=run_indexer,
        )


@eager_on_graph
def _attention(owner, q, layer, sink, ratio, kv, out):
    # cu_seqlens, page tables and the indexer's candidate blocks belong to
    # the current batch. They never enter a graph or a dummy request.
    n = 0 if owner.live is None else owner.live[2]
    if n:
        backend, batch, _ = owner.live
        out[:n].copy_(
            backend._forward_low_ratio_attention(
                q[:n], layer, batch, sink, ratio, None if kv is None else kv[:n]
            )
        )
    if n < out.shape[0]:
        out[n:].zero_()


def _run_layers(model, start, buf, fb):
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import prime_rope_cos_sin
    from sglang.srt.models.deepseek_v4_mhc import HcState

    rows = fb.extend_num_tokens
    state = HcState(buf.residual[:rows], buf.pre[:rows])
    aux = []
    if not fb.forward_mode.is_idle():
        prime_rope_cos_sin(
            (model.layers[i].self_attn for i in range(start, model.end_layer)),
            fb,
            fb.positions,
        )
    for i in range(start, model.end_layer):
        if model.dspark_layers_to_capture and i in model.dspark_layers_to_capture:
            from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

            aux.append(mhc_stream_mean(state.residual))
        state = model.layers[i].forward_hc_pre_from_prev(
            positions=fb.positions,
            state=state,
            input_ids=fb.input_ids,
            input_ids_global=fb.input_ids,
            forward_batch=fb,
        )
    buf.store(state.residual, state.pre, aux)


class AscendTailGraph:
    """Pre-capture fixed-width compute and communication, with live attention breaks."""

    def __init__(self):
        self.graphs = {}
        self.buffers = None
        self.live = None
        self.outcomes = Counter()

    def index(self, layer, x, q_lora, positions, run_compressor, run_indexer):
        _index(self, layer, x, q_lora, positions, run_compressor, run_indexer)

    def attention(self, q, layer, sink, ratio, kv):
        out = torch.empty_like(q)
        _attention(self, q, layer, sink, ratio, kv, out)
        return out

    @torch.inference_mode()
    def capture(self, model, runner):
        from sglang.srt.layers.dp_attention import _DpGatheredBufferWrapper as dp

        backend = runner.attn_backend
        if (
            self.graphs
            or not getattr(backend, "_decoder_replay", False)
            or hasattr(backend.token_to_kv_pool, "set_live_pages")
        ):
            return
        start = model.late_layer_start + 1
        if start >= model.end_layer or _WINDOW % get_parallel().attn_tp_size:
            return
        group = get_parallel().tp_group
        # Ascend pre-captures every bucket. Default to two SWA windows per DP.
        limit = envs.SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS
        max_rows = _group_min(min(_MAX_ROWS, limit.get() if limit.is_set() else 256))
        max_rows -= max_rows % _WINDOW
        if max_rows <= 0:
            return
        torch.npu.synchronize()
        torch.npu.empty_cache()
        stream = torch.npu.Stream()
        pool = torch.npu.graph_pool_handle()
        before = torch.npu.memory_reserved()
        self.buffers = _Buffers(model.layers[start].hc_cfg, runner.device, max_rows)
        saved = (
            dp.get_global_dp_buffer_len(),
            dp.get_local_dp_buffer_len(),
            dp.is_dp_max_padding(),
            dp.get_dp_global_num_tokens(),
            dp.get_dp_global_num_tokens_gpu(),
        )
        metadata = getattr(backend, "forward_metadata", None)
        try:
            # Probe small shapes first, before any graph pins its private pool.
            buckets = []
            for rows in range(_WINDOW, max_rows + 1, _WINDOW):
                self._run_bucket(model, start, runner, rows, stream, pool, warmup=True)
                reserved = torch.npu.memory_reserved()
                torch.npu.empty_cache()
                scratch = max(0, reserved - torch.npu.memory_reserved())
                # Budget one warmup footprint each for capture and eager work.
                # The next warmup is at most twice as wide as this one.
                free = torch.npu.mem_get_info()[0]
                if _group_min(free - 2 * scratch) < 0:
                    logger.warning(
                        "DSV41 NPU tail graph low memory after warmup, skipping "
                        "buckets >= %d rank=%d free=%.1f MiB warmup=%.1f MiB",
                        rows,
                        group.rank_in_group,
                        free / 2**20,
                        scratch / 2**20,
                    )
                    break
                buckets.append((rows, scratch))

            # Smaller graphs can reuse the largest graph's pool. Use the
            # last capture's device memory delta to budget the next one.
            estimate = 0
            for rows, scratch in reversed(buckets):
                free = torch.npu.mem_get_info()[0]
                if _group_min(free - scratch - estimate) < 0:
                    logger.warning(
                        "DSV41 NPU tail graph low memory, skipping buckets <= %d "
                        "rank=%d free=%.1f MiB warmup=%.1f MiB estimate=%.1f MiB",
                        rows,
                        group.rank_in_group,
                        free / 2**20,
                        scratch / 2**20,
                        estimate / 2**20,
                    )
                    break
                self._run_bucket(model, start, runner, rows, stream, pool, warmup=False)
                estimate = max(0, free - torch.npu.mem_get_info()[0])
        finally:
            backend.forward_metadata = metadata
            dp.set_dp_buffer_len(*saved)
        if not self.graphs:
            self.buffers = None
        torch.npu.synchronize()
        logger.info(
            "DSV41 NPU tail graph startup rank=%d buckets=%s reserved_delta=%.1f MiB",
            group.rank_in_group,
            list(self.graphs),
            (torch.npu.memory_reserved() - before) / 2**20,
        )

    def _run_bucket(self, model, start, runner, rows, stream, pool, *, warmup):
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )
        from sglang.srt.layers.dp_attention import (
            DpPaddingMode,
            set_dp_buffer_len_from_batch,
        )
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = runner.attn_backend
        logger.info(
            "DSV41 NPU tail graph rank=%d phase=%s rows=%d free=%.1f MiB",
            get_parallel().tp_group.rank_in_group,
            "warmup" if warmup else "capture",
            rows,
            torch.npu.mem_get_info()[0] / 2**20,
        )
        buf = self.buffers
        bs = rows // _WINDOW
        lengths = buf.ids.new_full((bs,), _WINDOW)
        counts = [rows] * get_parallel().attn_dp_size
        counts_gpu = lengths.new_full((len(counts),), rows, dtype=torch.int32)
        sharded = runner.attn_tp_sequence_sharded(rows)
        buf.count.fill_(rows)
        buf.local_count.fill_(rows // get_parallel().attn_tp_size)
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            global_forward_mode=ForwardMode.EXTEND,
            is_extend_in_batch=True,
            batch_size=bs,
            input_ids=buf.ids[:rows],
            positions=buf.positions[:rows],
            req_pool_indices=torch.zeros_like(lengths),
            seq_lens=lengths,
            out_cache_loc=buf.write.slots[:rows],
            seq_lens_sum=rows,
            extend_num_tokens=rows,
            extend_seq_lens_cpu=[_WINDOW] * bs,
            global_num_tokens_cpu=counts,
            global_late_layer_num_tokens_cpu=counts,
            global_num_tokens_padded_cpu=counts,
            global_num_tokens_for_logprob_cpu=counts,
            global_num_tokens_for_logprob_gpu=counts_gpu,
            global_num_tokens_gpu=counts_gpu,
            global_dp_buffer_len=sum(counts),
            dp_padding_mode=DpPaddingMode.SUM_LEN,
            global_num_token_non_padded_cpu=rows,
            global_num_token_non_padded=buf.count,
            num_token_non_padded=buf.local_count if sharded else buf.count,
            attn_tp_sequence_sharded=sharded,
        )
        fb._npu_tail_capture = self
        set_dp_buffer_len_from_batch(fb)
        # Capture uses only reserved slot zero. Actual destinations are refreshed
        # on replay, while attention and the indexer read live request metadata.
        backend.forward_metadata = SimpleNamespace(
            swa_loc=fb.out_cache_loc,
            replay_swa_write=ReplaySwaWrite(
                fb.out_cache_loc, buf.write.valid[:rows], buf.write.zero
            ),
        )
        with (
            # Capture activates recorder hooks even outside a recording pass.
            # These synthetic rows have no layer scope or expert statistics.
            get_global_expert_distribution_recorder().disable_this_region(),
            get_forward().scoped(
                forward_batch=fb,
                is_extend_in_batch=True,
                attn_tp_sequence_sharded=sharded,
            ),
            forward_context(ForwardContext(attn_backend=backend), forward_batch=fb),
        ):
            if warmup:
                for _ in range(2):
                    _run_layers(model, start, buf, fb)
                    torch.npu.synchronize()
                return
            torch.npu.synchronize()
            get_parallel().tp_group.barrier()
            graph = BreakableCUDAGraph()
            with BreakableCUDAGraphCapture(cuda_graph=graph, pool=pool, stream=stream):
                _run_layers(model, start, buf, fb)
            torch.npu.synchronize()
            self.graphs[rows] = graph

    def _record(self, reason, layout, rows):
        self.outcomes[reason] += 1
        total = sum(self.outcomes.values())
        if (
            self.outcomes[reason] == 1 or total % 100 == 0
        ) and get_parallel().tp_group.rank_in_group == 0:
            logger.info(
                "DSV41 NPU tail graph stats total=%d hit_rate=%.2f%% outcomes=%s last=%s layout=%s bucket=%s",
                total,
                100 * self.outcomes["hit"] / total,
                dict(self.outcomes),
                reason,
                layout,
                rows,
            )

    def _eligible(self, batch, state, positions, ids, fm, rows):
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )

        if (
            batch.return_logprob
            or batch.dp_spec_prefill_coordination_applied
            or state.input is not None
            or state.stats is not None
            or get_global_expert_distribution_recorder().recording
        ):
            return False
        local = batch.global_late_layer_num_tokens_cpu[get_parallel().attn_dp_rank]
        if state.residual.shape[0] != local:
            return False
        if fm is None:
            return local == 0 and batch.forward_mode.is_idle()
        tail = fm.late_layer_tail
        n = tail.token_indices.numel()
        return (
            0 < n == batch.global_num_token_non_padded_cpu
            and n + tail.pad_rows == local
            and len(tail.extend_seq_lens_cpu) == batch.batch_size
            and all(0 < length <= _WINDOW for length in tail.extend_seq_lens_cpu)
            and fm.replay_window.page_size == _WINDOW
            and fm.replay_swa_write.slots.numel() >= n
            and positions.shape == ids.shape == (local,)
            and state.pre is not None
            and state.pre.shape == self.buffers.pre[:local].shape
            and state.residual.shape == self.buffers.residual[:local].shape
            and state.residual.dtype == self.buffers.residual.dtype
        )

    @torch.inference_mode()
    def run(self, backend, batch, state, positions, ids, tail):
        layout = batch.global_late_layer_num_tokens_cpu
        rows = bucket_rows(layout)
        # Both values come from the pre-forward exchange and agree on all peers.
        if rows is None or not batch.global_late_layer_tail_graph_compatible:
            self._record("invalid_layout", layout, rows)
            return None
        if rows not in self.graphs:
            self._record("uncaptured", layout, rows)
            return None
        fm = backend.forward_metadata if tail is not None else None
        fits = self._eligible(batch, state, positions, ids, fm, rows)
        if not _group_min(int(fits)):
            self._record("incompatible", layout, rows)
            return None
        n = 0 if fm is None else batch.global_num_token_non_padded_cpu
        self.buffers.stage(
            rows,
            n,
            state,
            positions,
            ids,
            fm.replay_swa_write if n else None,
            tp_rank=get_parallel().attn_tp_rank,
            tp_size=get_parallel().attn_tp_size,
        )
        self.live = (backend, batch, n)
        try:
            self.graphs[rows].replay()
        finally:
            self.live = None
        self._record("hit", layout, rows)
        return self.buffers.result(state.residual.shape[0])
