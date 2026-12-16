"""Graph-owned QToken inputs gathered from the current per-token FP4 mapping."""

import torch

from sglang.kernels.ops.kvcache.qsa_primts import pack_qtoken_rows
from sglang.srt.layers.attention.qsa.primts import (
    _aligned_query,
    _supports_planes,
    qtoken_api,
)

_PAGE = 64
_PAGES = 33
_HEADS = 2


class CompactGraph:
    """One runner, one live launch stream. Each bucket owns its fixed FI binding."""

    @classmethod
    def for_runner(cls, runner, slots, pool):
        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import get_schedule, get_spec
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        spec = get_spec()
        # The forward stream retires faults through EAGLE's overlap result.
        if (
            slots is None
            or not slots.is_cuda
            or slots.ndim != 2
            or slots.stride(1) != 1
            or slots.dtype not in (torch.int32, torch.int64)
            or not get_schedule().launches_before_result
            or envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get()
            or runner.spec_algorithm is not SpeculativeAlgorithm.EAGLE
            or spec.speculative_num_steps != 1
            or spec.speculative_num_draft_tokens != 2
            or spec.speculative_eagle_topk != 1
        ):
            return None
        return cls(slots, pool)

    def __init__(self, slots, pool):
        self.slots = slots
        self.pool = pool
        # Target and draft share the request pool. Drain before the next iteration,
        # not in a later asynchronous copy that could race a reused request ID.
        if pool.primts_faults is None:
            pool.primts_faults = torch.zeros(
                slots.shape[0], dtype=torch.int32, device=slots.device
            )
        self.faults = pool.primts_faults
        self.geometry = (slots.shape, slots.stride(), slots.data_ptr())
        self.bindings = {}

    def compatible(self, backend, batch):
        slots = backend.req_to_token
        requests = batch.req_pool_indices
        lengths = batch.seq_lens
        return (
            self.pool is backend.req_to_token_pool
            and self.pool.req_to_token is self.slots is slots
            and self.geometry == (slots.shape, slots.stride(), slots.data_ptr())
            and requests.ndim == 1
            and requests.shape == lengths.shape
            and requests.numel() == batch.batch_size
            and 0 < batch.batch_size <= 8
            and requests.dtype in (torch.int32, torch.int64)
            and lengths.dtype in (torch.int32, torch.int64)
            and requests.device == lengths.device == slots.device
        )

    def attend(self, reader, q, planes, blocks, metadata, scale):
        req = metadata.row_req_pool_indices
        lengths = metadata.sequence_lengths
        rows = q.shape[0]
        if (
            planes is None
            or type(scale) is not float
            or scale != 0.0625
            or not _supports_planes(*planes[:2], *planes[2])
            or q.dtype != torch.bfloat16
            or q.shape != (rows, 16, 256)
            or not 0 < rows <= 16
            or req is None
            or req.shape != (rows,)
            or lengths.shape != (rows,)
            or req.dtype not in (torch.int32, torch.int64)
            or lengths.dtype not in (torch.int32, torch.int64)
            or blocks.dtype != torch.int32
            or blocks.shape != (rows, 512)
            or not (
                q.device
                == planes[0].device
                == self.slots.device
                == req.device
                == lengths.device
                == blocks.device
            )
        ):
            return None
        q, scale, split_kv = reader.prepare_math(q, scale, prefill=False)
        query = _aligned_query(q).view(-1, 1, 1, 16, 256)
        with reader.lock:
            capture = torch.cuda.is_current_stream_capturing()
            key = (rows, query.stride(), split_kv)
            bound = self.bindings.get(key)
            if bound is None:
                if capture:
                    return None
                bound = _Binding(query, split_kv=split_kv)
                self.bindings[key] = bound
                # Use the same cross-stream lifetime fence as direct graph readers.
                reader._execution(bound.planes[3], 0, True, False)
            pack_qtoken_rows(
                planes,
                self.slots,
                req,
                lengths,
                blocks,
                bound.planes,
                bound.counts,
                bound.invalid,
                self.faults,
            )
            result = torch.empty_like(query)
            bound.plan.run(
                query,
                bound.planes[:2],
                bound.table,
                bound.indices,
                None,
                None,
                seq_lens=bound.counts,
                sm_scale=scale,
                v_scale=1.0,
                kv_scale_factors=bound.scales,
                out=result,
                validate=True,
            )
            output = result.view_as(q)
            output.masked_fill_(((req == 0) | (bound.invalid != 0))[:, None, None], 0)
            return output


class _Binding:
    def __init__(self, query, *, split_kv):
        self.split_kv = split_kv
        device = query.device
        rows = query.shape[0]
        self.planes = tuple(
            torch.zeros(
                (rows * _PAGES, _HEADS, _PAGE, width), device=device, dtype=torch.uint8
            )
            for width in (128, 128, 16, 16)
        )
        self.scales = tuple(t.view(torch.float8_e4m3fn) for t in self.planes[2:])
        self.indices = torch.arange(512, dtype=torch.int32, device=device).repeat(
            rows, 1
        )
        self.counts = torch.empty(rows, dtype=torch.int32, device=device)
        self.invalid = torch.empty_like(self.counts)
        self.table = torch.arange(rows * _PAGES, dtype=torch.int32, device=device).view(
            rows, _PAGES
        )
        wrapper, workspace, tuning = qtoken_api()
        size = workspace(
            query,
            self.planes[0],
            self.table,
            block_topk=512,
            max_seq_len_kv=_PAGES * _PAGE,
            out_dtype=query.dtype,
            group_size=1,
            kv_block_size=4,
            split_kv=split_kv,
            partial_o_dtype=torch.float32 if split_kv else None,
        )
        self.workspace = torch.zeros(
            (size + 255) // 256 * 256, dtype=torch.uint8, device=device
        )
        self.plan = wrapper()
        self.plan.plan(
            rows,
            16,
            2,
            256,
            4,
            64,
            512,
            _PAGES * _PAGE,
            device=device,
            workspace_buffer=self.workspace,
            split_kv=split_kv,
            partial_o_dtype=torch.float32 if split_kv else None,
            q_dtype=query.dtype,
            kv_dtype=torch.uint8,
            out_dtype=query.dtype,
            tuning=tuning,
        )
