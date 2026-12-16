"""FlashInfer QToken attention for Qwen4 with split FP4 KV storage."""

from __future__ import annotations

import inspect
import logging
import math
import threading
from collections import OrderedDict
from functools import lru_cache
from weakref import WeakValueDictionary

import torch

from sglang.srt.layers.attention.qsa.primts_storage import PageLayout

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def qtoken_api():
    try:
        from flashinfer.attention.prims_ts import (
            AttentionTuning,
        )
        from flashinfer.attention.prims_ts import (
            QTokenKvBlockSparsePagedTSWrapper as Wrapper,
        )
        from flashinfer.attention.prims_ts import (
            get_q_token_kv_block_sparse_workspace_size as workspace_size,
        )

        if (
            "kv_scale_factors" in inspect.signature(Wrapper.run).parameters
            and {"tuning", "partial_o_dtype"}
            <= inspect.signature(Wrapper.plan).parameters.keys()
            and "partial_o_dtype" in inspect.signature(workspace_size).parameters
        ):
            tuning = AttentionTuning(softmax_rescale_threshold_log2=0.0)
            return Wrapper, workspace_size, tuning
    except (ImportError, AttributeError, TypeError, ValueError):
        pass
    return None


def written_offset(mode, spec):
    # Verify writes the entire speculative window after the committed length.
    # Draft extend receives the post-write seq_lens, independent of the position
    # selected by each query (including reused positions).
    return int(spec.draft_token_num) if mode.is_target_verify() else 0


def prefill_capacity_bound(length):
    """Bucket eager prefill plans by page capacity, preserving live lengths."""
    pages = (length + 63) // 64
    if pages <= 8 or pages > 1024:
        return length
    if pages > 256:
        return 65536
    return max(32, 1 << (pages - 1).bit_length()) * 64


def is_qwen4_35b(config, *, draft=False):
    from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig

    # ModelConfig reduces the MTP text configuration to one layer.
    return (
        isinstance(config, Qwen4ExpTextConfig)
        and config.hidden_size == 2048
        and config.num_hidden_layers == (1 if draft else 40)
        and config.num_experts == 256
        and config.num_experts_per_tok == 8
        and config.num_attention_heads == 16
        and config.num_key_value_heads == 2
        and config.head_dim == 256
    )


def supports_profile(profile):
    return (
        profile is not None
        and profile.compress_ratio == 4
        and profile.block_topk == 512
    )


def _supports_planes(k, v, ks, vs):
    # Canonical SGLang token-major byte planes. The Triton swizzle directly
    # addresses dense V scales; the other three planes become strided HND views.
    if k.ndim != 3 or not k.is_cuda or not k.shape[0] or k.shape[0] % 64:
        return False
    slots = k.shape[0]
    return all(
        t is not None
        and t.device == k.device
        and t.dtype == torch.uint8
        and t.shape == (slots, 2, width)
        and t.is_contiguous()
        for t, width in ((k, 128), (v, 128), (ks, 16), (vs, 16))
    )


def _hnd(t):
    return t.view(-1, 64, 2, t.shape[-1]).transpose(1, 2)


def _aligned_query(q):
    # A contiguous slice can still start one BF16 element into its allocation.
    # Unchecked FI launches require a 16-byte-aligned Q, just like checked runs.
    query = q.contiguous()
    if query.data_ptr() % 16:
        query = query.clone(memory_format=torch.contiguous_format)
    return query


class _Execution:
    def __init__(self, v_scale):
        pages = v_scale.shape[0] // 64
        self.v_scale = torch.zeros(
            (pages, 2, 64, 16), device=v_scale.device, dtype=torch.float8_e4m3fn
        )
        self.workspace = None
        self.plans = OrderedDict()
        # FI retains its packed offsets. Live plans own these immutable tensors;
        # this per-stream lookup adds no strong reference after the last eviction.
        self.packed_offsets = WeakValueDictionary()
        self.stream_id = None
        self.retirable = False
        self.done = torch.cuda.Event()


class PrimTSReader:
    def __init__(self, phase="all", *, late_admission=False, split_kv=True):
        self.split_kv = split_kv
        if phase not in ("all", "prefill", "paged"):
            raise ValueError(f"Unknown QSA PrimTS phase: {phase!r}")
        self.phase = phase
        self.late_admission = late_admission
        self.executions = {}
        self.graph_execution = None
        self.lock = threading.Lock()
        self.reported = set()

    @classmethod
    def for_runner(cls, runner, profile, config):
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            Phase,
            check_cuda_graph_backend,
        )
        from sglang.srt.runtime_context import get_memory, get_parallel, get_spec

        if runner is None or not supports_profile(profile):
            return None
        enabled = envs.SGLANG_QSA_FP4_PRIMTS.get()
        if enabled is None:
            enabled = is_qwen4_35b(config, draft=runner.is_draft_worker)
        if not enabled or runner.kv_cache_dtype_str != "fp4_e4m3_block16":
            return None
        parallel = get_parallel()
        # HiSparse remaps logical slots into a GPU working set. Its reader
        # resolves the current mapping after each swap.
        if get_memory().enable_hisparse:
            return None
        if (
            not torch.cuda.is_available()
            or torch.cuda.get_device_capability(runner.device) != (10, 3)
            or parallel.tp_size != 1
            or parallel.pp_size != 1
            or parallel.dp_size != 1
            or parallel.dcp_size != 1
            or parallel.attn_cp_size != 1
            or get_spec().speculative_num_steps not in (None, 1)
            or runner.page_size != 64
            # Prefill graph capture requires a fixed indexer output width.
            or not check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED)
        ):
            if envs.SGLANG_QSA_FP4_PRIMTS.is_set():
                logger.warning_once(
                    "QSA PrimTS unavailable for this configuration, using the native reader"
                )
            return None
        if qtoken_api() is None:
            logger.warning_once(
                "QSA PrimTS requires FlashInfer QToken with KV scale factors, "
                "AttentionTuning and partial_o_dtype (FlashInfer #10836). Using the native reader."
            )
            return None
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

        if not isinstance(runner.token_to_kv_pool, QSATokenToKVPool):
            return None
        storage = runner.token_to_kv_pool.full_kv_pool
        if not isinstance(storage, MHATokenToKVPool) or storage.k_scale_buffer is None:
            return None
        buffers = (
            storage.k_buffer,
            storage.v_buffer,
            storage.k_scale_buffer,
            storage.v_scale_buffer,
        )
        if not buffers[0] or any(len(x) != len(buffers[0]) for x in buffers):
            return None
        if not all(
            _supports_planes(*p) and p[0].shape == buffers[0][0].shape
            for p in zip(*buffers)
        ):
            return None
        return cls(
            envs.SGLANG_QSA_FP4_PRIMTS_PHASE.get(),
            late_admission=envs.SGLANG_QSA_FP4_PRIMTS_LATE_ADMISSION.get(),
            split_kv=envs.SGLANG_QSA_FP4_PRIMTS_SPLIT_KV.get(),
        )

    @staticmethod
    def layout(
        slots,
        requests,
        written,
        pool,
        offset,
        *,
        graph,
        host_bound=None,
        check_only=False,
    ):
        k = pool.full_kv_pool.k_buffer[0]
        if (
            k.ndim != 3
            or tuple(k.shape[1:]) != (2, 128)
            or k.shape[0] % 64
            or slots.ndim != 2
            or min(slots.shape) <= 0
            or slots.stride(1) != 1
            or slots.dtype not in (torch.int32, torch.int64)
            or written.shape != requests.shape
            or requests.ndim != 1
            or requests.dtype not in (torch.int32, torch.int64)
            or written.dtype not in (torch.int32, torch.int64)
            or not (k.device == slots.device == requests.device == written.device)
            or not 0 < requests.numel() <= 8
        ):
            return None
        width = (slots.shape[1] + 63) // 64
        if not graph and host_bound is not None:
            width = min(width, max(1, (host_bound + 63) // 64))
        if check_only:
            return PageLayout.representable(
                slots, requests, written, width, k.shape[0] // 64, offset
            )
        result = PageLayout.make(
            slots, requests, written, width, k.shape[0] // 64, offset
        )
        return result if graph or not result.invalid.item() else None

    def _execution(self, v_scale, stream_id, graph, capturing):
        if graph:
            if self.graph_execution is None and not capturing:
                self.graph_execution = _Execution(v_scale)
            return self.graph_execution
        if stream_id in self.executions:
            return self.executions[stream_id]
        # CUDA allocator lifetime follows the stream that allocated the plan,
        # offsets and workspace. Never move these objects to another eager
        # stream. Completed states can be retired before allocating on a new one.
        for key in list(self.executions):
            previous = self.executions[key]
            if previous.retirable and previous.done.query():
                del self.executions[key]
        state = self.executions[stream_id] = _Execution(v_scale)
        return state

    def replay(self, launch, *args):
        # All graph buckets of this runner share a V-scale surface. The normal
        # launch stream is ordered already. Chain an event if it changes.
        with self.lock:
            state = self.graph_execution
            if state is None:
                return launch(*args)
            stream = torch.cuda.current_stream(state.v_scale.device)
            if state.stream_id is not None and state.stream_id != stream.cuda_stream:
                stream.wait_event(state.done)
            try:
                return launch(*args)
            finally:
                state.done.record(stream)
                state.stream_id = stream.cuda_stream

    def prepare_math(self, q, scale, *, prefill):
        # Q is rounded before the dot product. FlashInfer multiplies sm_scale
        # by log2(e) internally, so ln(2) leaves these scores in base two.
        if type(scale) is not float or scale != 0.0625:
            raise ValueError("QSA PrimTS expects a head dimension of 256")
        query = ((q.float() * scale) * math.log2(math.e)).bfloat16()
        return query, math.log(2.0), self.split_kv and not prefill

    def attend(
        self,
        q,
        planes,
        layout,
        blocks,
        requests,
        positions,
        scale,
        *,
        prefill,
        lengths=(),
        graph_owner=None,
        padding_row=False,
    ):
        """Ungated BF16 output. SGLang applies its usual output gate exactly once."""
        if (
            layout is None
            or type(scale) is not float
            or scale != 0.0625
            or blocks.ndim != 2
            or blocks.shape != (q.shape[0], 512)
            or q.dtype != torch.bfloat16
            or tuple(q.shape[1:]) != (16, 256)
            or not q.shape[0]
            or positions.shape != (q.shape[0],)
            or requests.shape != (q.shape[0],)
            or blocks.dtype != torch.int32
            or not (blocks.device == requests.device == positions.device == q.device)
        ):
            return None
        k, v, (ks, vs) = planes
        if (
            not _supports_planes(k, v, ks, vs)
            or k.device != q.device
            or k.shape[0] // 64 != layout.owners.numel()
        ):
            return None
        stream = torch.cuda.current_stream(q.device)
        capturing = torch.cuda.is_current_stream_capturing()
        graph = graph_owner is not None
        with self.lock:
            if capturing and not graph:
                return None
            state = self._execution(vs, stream.cuda_stream, graph, capturing)
            if state is None:
                return None
            if not graph:
                state.retirable = False
            k_view, v_view = _hnd(k), _hnd(v)
            k_sf = _hnd(ks).view(torch.float8_e4m3fn)
            # G1 also represents nonconsecutive speculative positions exactly.
            # For eager prefill group consecutive rows without crossing requests.
            group = 1
            if prefill and lengths and min(lengths) > 0 and sum(lengths) == q.shape[0]:
                group = next(g for g in (8, 4, 2, 1) if g <= max(lengths))
            routes = (
                sum((n + group - 1) // group for n in lengths)
                if group > 1
                else q.shape[0]
            )
            q, scale, split_kv = self.prepare_math(q, scale, prefill=prefill)
            query = _aligned_query(q)
            if group == 1:
                query = query.view(-1, 1, 1, 16, 256)
            ids = blocks.contiguous()
            rid = requests.to(dtype=torch.int32).contiguous()
            pos = positions.to(dtype=torch.int32).contiguous()
            output = torch.empty_like(query)
            table = layout.table_with_padding if padding_row else layout.table
            if table.dtype != torch.int32 or table.device != q.device:
                return None
            width = table.shape[1]
            # FI retains K/V, both scale pointers and qo_indptr. One wrapper per
            # binding prevents alternating layers from invalidating a graph's plan.
            key = (
                k.data_ptr(),
                v.data_ptr(),
                ks.data_ptr(),
                state.v_scale.data_ptr(),
                scale,
                tuple(lengths) if group > 1 else (),
                q.shape[0],
                table.shape,
                # All dynamic dtypes/devices and dimensions are fixed above. FI
                # also describes replacement tensors by stride (including singleton axes).
                tuple(t.stride() for t in (query, output, ids, table, rid, pos)),
                group,
                prefill,
                split_kv,
            )
            item = state.plans.get(key)
            needs_validation = item is None
            if needs_validation:
                if capturing:
                    return None
                wrapper_type, workspace_size, tuning = qtoken_api()
                indptr = None
                if group > 1:
                    offsets_key = (group, tuple(lengths))
                    if not graph:
                        indptr = state.packed_offsets.get(offsets_key)
                    if indptr is None:
                        offsets = []
                        base = 0
                        for n in lengths:
                            offsets.extend(range(base, base + n, group))
                            base += n
                        indptr = torch.tensor(
                            offsets + [base], dtype=torch.int32, device=q.device
                        )
                        if not graph:
                            state.packed_offsets[offsets_key] = indptr
                size = workspace_size(
                    query,
                    k_view,
                    table,
                    block_topk=512,
                    max_seq_len_kv=width * 64,
                    qo_indptr=indptr,
                    group_size=group,
                    kv_block_size=4,
                    split_kv=split_kv,
                    partial_o_dtype=torch.float32 if split_kv else None,
                )
                size = (size + 255) // 256 * 256
                if state.workspace is None or state.workspace.numel() < size:
                    # Captured kernels retain workspace addresses. Preserve old
                    # graph wrappers (and buffers) if a larger bucket follows.
                    if not graph:
                        state.plans.clear()
                    state.workspace = torch.zeros(
                        size, dtype=torch.uint8, device=q.device
                    )
                wrapper = wrapper_type()
                wrapper.plan(
                    routes,
                    16,
                    2,
                    256,
                    4,
                    64,
                    512,
                    width * 64,
                    device=q.device,
                    workspace_buffer=state.workspace[-size:],
                    group_size=group,
                    packed_query=indptr is not None,
                    split_kv=split_kv,
                    partial_o_dtype=torch.float32 if split_kv else None,
                    q_dtype=q.dtype,
                    kv_dtype=k.dtype,
                    out_dtype=q.dtype,
                    tuning=tuning,
                )
                item = (wrapper, indptr)
            else:
                state.plans.move_to_end(key)
            wrapper, indptr = item
            layout.fill_v_scales(vs, state.v_scale.view(torch.uint8))
            wrapper.run(
                query,
                (k_view, v_view),
                table,
                ids,
                rid,
                pos,
                qo_indptr=indptr,
                sm_scale=scale,
                v_scale=1.0,
                kv_scale_factors=(k_sf, state.v_scale),
                out=output,
                validate=needs_validation or capturing,
            )
            if needs_validation:
                # Publish only after FI has checked and retained the entire binding.
                state.plans[key] = item
                # Six widths across ten layers cover 512-token chunks through 64K.
                if not graph and len(state.plans) > 64:
                    state.plans.popitem(last=False)
            if not graph:
                state.done.record(stream)
                state.retirable = True
            signature = (prefill, graph, capturing, group, split_kv)
            if signature not in self.reported:
                self.reported.add(signature)
                logger.info(
                    "QSA PrimTS FP4 prefill=%s graph=%s capturing=%s group=%d split_kv=%s workspace_bytes=%d derived_scale_bytes=%d",
                    *signature,
                    state.workspace.numel(),
                    state.v_scale.numel(),
                )
            return output.reshape_as(q)
