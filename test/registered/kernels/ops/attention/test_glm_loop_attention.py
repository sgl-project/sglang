"""GLM LoopLM's two sparse banks and MLA MRoPE against dense references."""

import itertools
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops._cuda_arch_guard import SM100_SM103_CAPABILITIES, is_cuda_sm_in
from sglang.kernels.ops.attention.dsa.dequant_k_cache import dequantize_k_cache
from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
    SparseDecodeWorkspace,
    max_workspace_entries,
    sparse_mla_decode,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.srt.layers.attention.dsa.dsa_loop import (
    TRTLLM_SPLIT_DECODE_MAX_ROWS,
    CurrentBankWindow,
    _trtllm_sparse_with_lse,
    forward_dual_bank,
    forward_dual_bank_prims_ts,
    forward_dual_bank_trtllm,
    forward_split_decode,
    trtllm_split_decode_applies,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsa.prims_ts import (
    _EXACT_PLAN_MAX_ROWS,
    PrimsTSSparseMLA,
    check_prims_ts_sparse_mla_support,
)
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.attention.trtllm_mla_backend import (
    make_persistent_multi_ctas_kv_counter_buffer,
)
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

# trtllm-gen sparse MLA ships SM100/SM103 kernels only.
_requires_trtllm_gen = unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "trtllm-gen sparse MLA needs SM100/SM103",
)
# FlashMLA reads a packed fp8 main cache next to a packed extra one on SM100 only.
_requires_flashmla_packed_extra = unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "FlashMLA's packed fp8 sparse decode with an extra cache needs SM100/SM103",
)


def _prims_ts_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        check_prims_ts_sparse_mla_support(
            device=torch.device("cuda"),
            num_heads=64,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )
    except (ValueError, RuntimeError):
        return False
    return True


_HAS_PRIMS_TS = _prims_ts_available()
_requires_prims_ts = unittest.skipUnless(
    _HAS_PRIMS_TS, "Prims-TS sparse MLA needs SM100/SM103/SM107"
)
# sgl-kernel builds merge_state_v2 with precise math from SM100 on, fast math
# on SM90; the fused merge reproduces the former.
_requires_precise_merge_state = unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10,
    "the fused merge reproduces sgl-kernel's SM100+ merge_state_v2",
)


class TestGlmLoopAttention(CustomTestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device("cuda")
        self.backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
        self.backend.device = self.device
        self.backend.device_capability = torch.cuda.get_device_capability()
        self.backend.device_sm_major = self.backend.device_capability[0]
        self.backend._loop_window_offsets = {}
        self.backend.physical_page_size = 64
        self.backend.kv_cache_dim = 576
        self.backend.dsa_kv_cache_store_fp8 = False
        self.backend.loop_fused_fp8_decode = False
        self.backend.loop_fused_h64_decode = False
        self.backend._trtllm_fused_q = False
        self.backend.kv_fp8_cast_on_write = False
        self.backend.dsa_kv_cache_store_fp8 = False
        self.backend._sparse_row_caches = {}
        self.backend._prims_ts = PrimsTSSparseMLA(self.device)
        # A whole number of 64-token pages, as the trtllm kernel views the cache.
        self.kv = [
            torch.randn(4608, 1, 576, device=self.device, dtype=torch.bfloat16)
            for _ in range(2)
        ]
        self._use_full_layout()
        self.layer = SimpleNamespace(
            layer_id=1,
            loop_prefix_layer_id=0,
            loop_window=128,
            loop_current_bank=None,
        )
        self.table = torch.arange(1, 4601, device=self.device).reshape(2, 2300)
        self.backend.req_to_token_pool = SimpleNamespace(req_to_token=self.table)
        self.workspace = torch.zeros(256 << 20, dtype=torch.uint8, device=self.device)

    def _inputs(self, mode, num_heads=8):
        if mode.is_decode():
            positions, owners = [0, 130, 2100], [0, 1, 0]
            requests, lengths = owners, None
        elif mode.is_target_verify():
            positions, owners = [128, 129, 130, 2100, 2101, 2102], [0] * 3 + [1] * 3
            requests, lengths = [0, 1], None
        else:
            positions, owners = [128, 129, 130, 2100, 2101], [0] * 3 + [1] * 2
            requests, lengths = [0, 1], [3, 2]
        count = len(positions)
        batch = SimpleNamespace(
            forward_mode=mode,
            positions=torch.tensor(positions, device=self.device),
            req_pool_indices=torch.tensor(requests, device=self.device),
            out_cache_loc=torch.ones(count, device=self.device, dtype=torch.int64),
            spec_info=SimpleNamespace(draft_token_num=3),
            extend_seq_lens_cpu=lengths,
            extend_seq_lens=(
                torch.tensor(lengths, device=self.device) if lengths else None
            ),
            attn_cp_metadata=None,
        )
        query = torch.randn(
            count + 1, num_heads, 576, device=self.device, dtype=torch.bfloat16
        )
        prefix = torch.full(
            (count + 1, 2048), -1, device=self.device, dtype=torch.int32
        )
        for i, (position, owner) in enumerate(zip(positions, owners)):
            selected = torch.randperm(position + 1, device=self.device)[:2048]
            prefix[i, : selected.numel()] = self.table[owner, selected].int()
        prefix[-1].fill_(0)
        return batch, query, prefix, positions, owners

    def _run(self, batch, query, prefix, num_heads=None):
        # A head-padded query carries more heads than the layer's real ones.
        self.layer.tp_q_head_num = num_heads or query.shape[1]
        # Each row's valid prefix slots lead it; the fused prefill reads their count.
        self.backend.forward_metadata = SimpleNamespace(
            dsa_cache_seqlens_int32=(prefix >= 0).sum(-1, dtype=torch.int32)
        )
        return forward_dual_bank(
            self.backend,
            layer=self.layer,
            forward_batch=batch,
            q_all=query,
            prefix_slots=prefix,
            sm_scale=256**-0.5,
            v_head_dim=512,
        )

    def _run_trtllm(self, batch, query, prefix, prefix_lens):
        rows, heads, _ = query.shape
        out = forward_dual_bank_trtllm(
            self.backend,
            layer=self.layer,
            forward_batch=batch,
            query=query.view(rows, 1, heads, 576),
            prefix_slots=prefix,
            prefix_lens=prefix_lens,
            attention_kwargs=dict(
                workspace_buffer=self.workspace,
                qk_nope_head_dim=192,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                max_seq_len=self.table.shape[1],
                bmm1_scale=256**-0.5,
                backend="trtllm-gen",
            ),
        )
        return out.view(rows, heads, 512)

    def _trtllm_lengths(self, positions):
        # Decode's seq_lens: the KV length, of which the kernel reads the first
        # min(len, top_k) Top-K entries. The padding row reads slot 0 alone.
        return torch.tensor(
            [position + 1 for position in positions] + [1],
            dtype=torch.int32,
            device=self.device,
        )

    def _run_backend_trtllm(self, batch, query, prefix, lengths, *, split_decode):
        rows, heads, _ = query.shape
        self.backend.dsa_index_kpool = 1
        self.backend.hisparse_coordinator = None
        self.backend.attn_dcp_size = 1
        self.backend.dsa_shards_index_k = False
        self.backend.kv_cache_dtype = self.kv[0].dtype
        self.backend.kv_lora_rank = 512
        self.backend.qk_nope_head_dim = 192
        self.backend.qk_rope_head_dim = 64
        self.backend.num_dcp_q_heads = heads
        self.backend.use_fused_topk = True
        self.backend.dsa_topk_backend = DSATopKBackend.SGL_KERNEL
        self.backend.workspace_buffer = self.workspace
        self.backend._multi_ctas_kv_counter_buffer = (
            make_persistent_multi_ctas_kv_counter_buffer(
                self.device, heads, max_batch_size=rows
            )
        )
        self.backend.forward_metadata = SimpleNamespace(
            cache_seqlens_int32=lengths, max_seq_len_k=self.table.shape[1]
        )
        self.layer.tp_q_head_num = heads
        self.layer.v_head_dim = 512
        self.layer.head_dim = 576
        self.layer.scaling = 256**-0.5
        self.layer.k_scale_float = 1.0
        self.layer.loop_split_decode = split_decode
        return self.backend._forward_trtllm(
            q=query[..., :512].contiguous(),
            q_rope=query[..., 512:].contiguous(),
            k=torch.zeros(rows, 1, 512, device=self.device, dtype=query.dtype),
            k_rope=torch.zeros(rows, 1, 64, device=self.device, dtype=query.dtype),
            v=None,
            layer=self.layer,
            forward_batch=batch,
            seq_lens=lengths,
            save_kv_cache=False,
            topk_indices=prefix,
            is_prefill=batch.forward_mode.is_extend(),
        ).view(rows, heads, 512)

    @_requires_trtllm_gen
    def test_trtllm_backend_entry_reads_both_loop_banks(self):
        """Losing the backend's Loop dispatch silently reads only one KV bank."""
        self.kv = [kv.to(torch.float8_e4m3fn) for kv in self.kv]
        for mode in (ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY):
            with self.subTest(mode=mode):
                batch, query, prefix, positions, owners = self._inputs(mode, 64)
                actual = self._run_backend_trtllm(
                    batch,
                    query,
                    prefix,
                    self._trtllm_lengths(positions),
                    split_decode=False,
                )
                expected = self._reference(
                    query.to(torch.float8_e4m3fn).float(), prefix, positions, owners
                )
                torch.testing.assert_close(
                    actual.float(), expected, atol=0.06, rtol=0.05
                )
                self.assertEqual(actual[-1].count_nonzero().item(), 0)

    @_requires_trtllm_gen
    def test_trtllm_backend_entry_preserves_split_query_precision(self):
        """The decode entry must retain the BF16 query before the FP8 cast."""
        self.kv = [kv.to(torch.float8_e4m3fn) for kv in self.kv]
        self.backend.loop_split_decode_workspace = SparseDecodeWorkspace()
        self.layer.loop_prefix_layer_id = None
        self.layer.tp_q_head_num = 64
        self.layer.v_head_dim = 512
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            with self.subTest(mode=mode):
                batch, query, prefix, positions, _ = self._inputs(mode, 64)
                expected = forward_split_decode(
                    self.backend,
                    layer=self.layer,
                    forward_batch=batch,
                    q=query[..., :512].contiguous(),
                    q_rope=query[..., 512:].contiguous(),
                    prefix_slots=prefix,
                    sm_scale=256**-0.5,
                ).clone()
                actual = self._run_backend_trtllm(
                    batch,
                    query,
                    prefix,
                    self._trtllm_lengths(positions),
                    split_decode=True,
                )
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def _reference(self, query, prefix, positions, owners):
        expected = torch.zeros_like(query[..., :512])
        for i, (position, owner) in enumerate(zip(positions, owners)):
            selected = prefix[i][prefix[i] >= 0].long()
            window = self.table[owner, max(0, position - 127) : position + 1]
            keys = torch.cat((self.kv[0][selected, 0], self.kv[1][window, 0])).float()
            logits = query[i].float() @ keys.T * 256**-0.5
            expected[i] = logits.softmax(-1) @ keys[:, :512]
        return expected

    def _use_full_layout(self):
        """Every slot at full length, addressed by the batch's own ids; every
        later-cycle slot reads the one current-bank cache."""
        self.backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda index: SimpleNamespace(key=lambda: self.kv[min(index, 1)]),
                plays=lambda layer_id, role: False,
            )
        )

    def _use_window_pool(self, positions, owners):
        """Store the current bank as the hybrid SWA pool does: each in-window key
        at a permuted window sub-pool id, every other row of that sub-pool
        holding unrelated values, and full ids mapped through the table."""
        window_ids = sorted(
            {
                int(token)
                for position, owner in zip(positions, owners)
                for token in self.table[
                    owner, max(0, position - 127) : position + 1
                ].tolist()
            }
        )
        full_ids = torch.tensor(window_ids, device=self.device)
        current = self.kv[1]
        window_kv = torch.randn(current.shape, device=self.device).to(current.dtype)
        swa_ids = (
            torch.randperm(current.shape[0] - 1, device=self.device)[: len(window_ids)]
            + 1
        )
        window_kv.view(torch.uint8)[swa_ids] = current.view(torch.uint8)[full_ids]
        # As the allocator's table: full ids out of every window read padding slot
        # 0, and the trailing -1 keeps an out-of-range -1 slot at -1.
        table = torch.zeros(current.shape[0] + 1, dtype=torch.int64, device=self.device)
        table[-1] = -1
        table[full_ids] = swa_ids
        banks = [self.kv[0], window_kv]
        self.backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda index: SimpleNamespace(key=lambda: banks[index]),
                plays=lambda layer_id, role: (
                    layer_id == self.layer.layer_id
                    and role == IdSpaceKind.SLIDING_WINDOW
                ),
            ),
            translate_loc_from_full_to_swa=lambda ids: table[ids],
        )

    def _run_route(self, route, batch, query, prefix, positions):
        if route == "flashmla_sparse":
            return self._run(batch, query, prefix)
        if route == "trtllm":
            return self._run_trtllm(
                batch, query, prefix, self._trtllm_lengths(positions)
            )
        if route == "prims_ts":
            return self._run_prims_ts(
                batch, query, prefix, self._trtllm_lengths(positions)
            )
        self.layer.tp_q_head_num = query.shape[1]
        self.layer.v_head_dim = 512
        return forward_split_decode(
            self.backend,
            layer=self.layer,
            forward_batch=batch,
            q=query[..., :512].contiguous(),
            q_rope=query[..., 512:].contiguous(),
            prefix_slots=prefix,
            sm_scale=256**-0.5,
        )

    def test_window_pool_reads_the_same_keys(self):
        """In the hybrid SWA layout a later cycle's own KV lives at window
        sub-pool ids. Its current bank must read those rows: the same keys in
        the same order as the full-length layout, so the output is bitwise
        equal on every route. An untranslated id reads unrelated values."""
        self.backend.dsa_index_kpool = 1
        self.backend.hisparse_coordinator = None
        self.backend.attn_dcp_size = 1
        self.backend.loop_split_decode_workspace = SparseDecodeWorkspace()
        all_modes = (ForwardMode.DECODE, ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY)
        decode_modes = (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY)
        cases = [("flashmla_sparse", torch.bfloat16, mode) for mode in all_modes]
        if torch.cuda.get_device_capability()[0] == 10:
            cases += [("trtllm", torch.float8_e4m3fn, mode) for mode in all_modes]
            cases += [
                ("split_decode", torch.float8_e4m3fn, mode) for mode in decode_modes
            ]
        if _HAS_PRIMS_TS:
            cases += [("prims_ts", torch.float8_e4m3fn, mode) for mode in all_modes]
        bf16_kv = self.kv
        for route, kv_dtype, mode in cases:
            with self.subTest(route=route, mode=mode):
                self.kv = [kv.to(kv_dtype) for kv in bf16_kv]
                self._use_full_layout()
                batch, query, prefix, positions, owners = self._inputs(mode, 64)
                if route in ("trtllm", "prims_ts"):
                    query = query.to(kv_dtype)
                full = self._run_route(route, batch, query, prefix, positions).clone()
                self._use_window_pool(positions, owners)
                windowed = self._run_route(route, batch, query, prefix, positions)
                torch.testing.assert_close(windowed, full, atol=0, rtol=0)
        self.kv = bf16_kv

    @_requires_trtllm_gen
    def test_trtllm_chunked_output_matches_separate_allocations(self):
        """Chunk slices and the final partial chunk retain the kernel's output bits."""
        import flashinfer.decode

        from sglang.srt.layers.attention.dsa.dsa_dcp import trtllm_rows_per_call

        kv = self.kv[0].to(torch.float8_e4m3fn).view(-1, 1, 64, 576)
        for heads in (32, 64):
            step = trtllm_rows_per_call(
                workspace_bytes=self.workspace.numel(), heads=heads
            )
            for rows in (step - 1, step, step + 3, 2 * step + 3):
                with self.subTest(heads=heads, rows=rows):
                    query = torch.randn(rows, 1, heads, 576, device=self.device).to(
                        torch.float8_e4m3fn
                    )
                    slots = torch.arange(
                        128, dtype=torch.int32, device=self.device
                    ).repeat(rows, 1)
                    lens = torch.full(
                        (rows,), 128, dtype=torch.int32, device=self.device
                    )
                    lens[::3] = 1
                    lens[1::3] = 17
                    kwargs = dict(
                        workspace_buffer=self.workspace,
                        qk_nope_head_dim=192,
                        kv_lora_rank=512,
                        qk_rope_head_dim=64,
                        max_seq_len=128,
                        bmm1_scale=256**-0.5,
                        backend="trtllm-gen",
                        enable_pdl=True,
                    )

                    def reference():
                        lse = torch.empty(
                            rows, heads, dtype=torch.float32, device=self.device
                        )
                        pieces = []
                        for start in range(0, rows, step):
                            end = min(rows, start + step)
                            out, _ = (
                                flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
                                    query=query[start:end],
                                    kv_cache=kv,
                                    block_tables=slots[start:end].unsqueeze(1),
                                    seq_lens=lens[start:end],
                                    sparse_mla_top_k=128,
                                    lse=lse[start:end],
                                    return_lse=True,
                                    return_lse_base="basee",
                                    **dict(kwargs, enable_pdl=rows <= step),
                                )
                            )
                            pieces.append(out.squeeze(1))
                        return torch.cat(pieces), lse

                    def run():
                        return _trtllm_sparse_with_lse(
                            query=query,
                            kv_cache=kv,
                            slots=slots,
                            lens=lens,
                            attention_kwargs=kwargs,
                        )

                    expected, expected_lse = reference()
                    output, lse = run()
                    self.assertTrue(torch.equal(output, expected))
                    self.assertTrue(torch.equal(lse, expected_lse))
                    self.assertTrue(kwargs["enable_pdl"])
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured, captured_lse = run()
                    query.copy_((query.float() * 0.5).to(query.dtype))
                    expected, expected_lse = reference()
                    graph.replay()
                    self.assertTrue(torch.equal(captured, expected))
                    self.assertTrue(torch.equal(captured_lse, expected_lse))

    @_requires_trtllm_gen
    def test_trtllm_single_bank_rows_split_matches_per_call_output(self):
        """Single-bank sparse MLA past the per-call row limit keeps each call's bits."""
        import flashinfer.decode

        from sglang.srt.layers.attention.dsa.dsa_dcp import (
            SPARSE_MLA_MAX_ROWS_PER_LAUNCH,
        )
        from sglang.srt.layers.attention.dsa_backend import (
            _trtllm_sparse_mla_in_row_chunks,
        )

        kv = self.kv[0].to(torch.float8_e4m3fn).view(-1, 1, 64, 576)
        heads = 8
        step = SPARSE_MLA_MAX_ROWS_PER_LAUNCH
        for rows in (step, step + 3, 2 * step + 3):
            with self.subTest(rows=rows):
                query = torch.randn(rows, 1, heads, 576, device=self.device).to(
                    torch.float8_e4m3fn
                )
                tables = (
                    torch.arange(128, dtype=torch.int32, device=self.device)
                    .repeat(rows, 1)
                    .unsqueeze(1)
                )
                lens = torch.full((rows,), 128, dtype=torch.int32, device=self.device)
                lens[::3] = 1
                lens[1::3] = 17
                kwargs = dict(
                    kv_cache=kv,
                    workspace_buffer=self.workspace,
                    qk_nope_head_dim=192,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    max_seq_len=128,
                    sparse_mla_top_k=128,
                    sparse_mla_top_k_lens=None,
                    bmm1_scale=256**-0.5,
                    backend="trtllm-gen",
                    enable_pdl=True,
                )
                expected = torch.cat(
                    [
                        flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
                            query=query[start : start + step],
                            block_tables=tables[start : start + step],
                            seq_lens=lens[start : start + step],
                            **dict(kwargs, enable_pdl=rows <= step),
                        )
                        for start in range(0, rows, step)
                    ]
                )
                destination = torch.full(
                    (rows + 3, 1, heads, 512),
                    float("nan"),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                output = _trtllm_sparse_mla_in_row_chunks(
                    query=query,
                    block_tables=tables,
                    seq_lens=lens,
                    attention_kwargs=kwargs,
                    out=destination[:rows],
                )
                self.assertEqual(output.data_ptr(), destination.data_ptr())
                self.assertTrue(torch.isnan(destination[rows:]).all())
                self.assertTrue(torch.equal(output, expected))

    def test_dep_split_workspace_and_graph_replay(self):
        """DEP's wider tiles must fit reserved graph buffers and retain BF16-query accuracy."""
        banks = [(kv.float() * 0.7).to(torch.float8_e4m3fn) for kv in self.kv]
        for heads in (32, 64):
            for rows in (1, 2, 3, 4, 8, 12, 16):
                with self.subTest(heads=heads, rows=rows):
                    query = (
                        torch.randn(rows, heads, 576, device=self.device) * 1.5
                    ).to(torch.bfloat16)
                    indices = [
                        torch.randint(
                            1,
                            banks[0].shape[0],
                            (rows, width),
                            dtype=torch.int32,
                            device=self.device,
                        )
                        for width in (2048, 128)
                    ]
                    indices[0][:, 1500:] = -1
                    valid = torch.ones(rows, dtype=torch.bool, device=self.device)
                    workspace = SparseDecodeWorkspace()
                    workspace.reserve(
                        entries=max_workspace_entries(rows=rows, num_heads=heads),
                        d_v=512,
                        device=self.device,
                    )
                    pointers = workspace.lse.data_ptr(), workspace.acc.data_ptr()

                    def run():
                        return sparse_mla_decode(
                            q=query[..., :512],
                            q_rope=query[..., 512:],
                            num_heads=heads,
                            kv_a=banks[0],
                            idx_a=indices[0],
                            kv_b=banks[1],
                            idx_b=indices[1],
                            sm_scale=256**-0.5,
                            d_v=512,
                            workspace=workspace,
                            valid_rows=valid,
                        )

                    def check(actual):
                        keys = torch.cat(
                            [
                                kv[idx.clamp(min=0).long(), 0].double()
                                for kv, idx in zip(banks, indices)
                            ],
                            dim=1,
                        )
                        scores = query.double() @ keys.transpose(1, 2) * 256**-0.5
                        mask = torch.cat(indices, dim=1) < 0
                        scores.masked_fill_(mask[:, None, :], float("-inf"))
                        expected = scores.softmax(-1) @ keys[..., :512]
                        expected[~valid] = 0
                        torch.testing.assert_close(
                            actual.double(), expected, rtol=0.02, atol=0.002
                        )
                        self.assertLess(
                            (actual.double() - expected).abs().mean().item(), 0.0004
                        )

                    check(run())
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = run()
                    self.assertEqual(
                        pointers, (workspace.lse.data_ptr(), workspace.acc.data_ptr())
                    )
                    query.mul_(0.5)
                    indices[0][:, 700:] = -1
                    valid[-1] = False
                    graph.replay()
                    check(output)

    def test_two_banks_equal_one_softmax(self):
        # GLM's local head counts at attention TP8/TP4/TP2/TP1.
        for num_heads in (8, 16, 32, 64):
            for mode in (
                ForwardMode.DECODE,
                ForwardMode.EXTEND,
                ForwardMode.TARGET_VERIFY,
            ):
                with self.subTest(mode=mode, num_heads=num_heads):
                    batch, query, prefix, positions, owners = self._inputs(
                        mode, num_heads
                    )
                    actual = self._run(batch, query, prefix)
                    expected = self._reference(query, prefix, positions, owners)
                    torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.02)
                    self.assertEqual(actual[-1].count_nonzero().item(), 0)

    def test_fp4_window_prefill_and_verify_match_dequantized_attention(self):
        packed, dequantized = self._packed_fp4_banks()
        self.backend.dsa_kv_cache_store_fp4 = True
        self.backend.loop_fused_fp8_decode = True
        self.backend.loop_split_decode_workspace = SparseDecodeWorkspace()
        self.layer.tp_q_head_num = 64
        self.layer.v_head_dim = 512
        for mode in (ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY):
            batch, query, prefix, positions, owners = self._inputs(mode, 64)
            self.kv = dequantized
            expected = self._reference(query, prefix, positions, owners)
            self.kv = packed
            self._use_window_pool(positions, owners)
            if mode.is_target_verify():
                actual = forward_split_decode(
                    self.backend,
                    layer=self.layer,
                    forward_batch=batch,
                    q=query,
                    prefix_slots=prefix,
                    sm_scale=256**-0.5,
                )
            else:
                lengths = [
                    max(p for p, r in zip(positions, owners) if r == i) + 1
                    for i in (0, 1)
                ]
                full_ids = torch.cat([self.table[i, :n] for i, n in enumerate(lengths)])
                ragged_ids = torch.zeros_like(self.table.flatten())
                ragged_ids[full_ids] = torch.arange(
                    full_ids.numel(), device=self.device
                )
                ragged_prefix = torch.where(prefix < 0, -1, ragged_ids[prefix]).int()
                self.backend.forward_metadata = SimpleNamespace(
                    page_table_1_flattened=full_ids,
                    topk_indices_offset=torch.tensor(
                        [lengths[0] * owner for owner in owners], device=self.device
                    ),
                )
                actual = forward_dual_bank(
                    self.backend,
                    layer=self.layer,
                    forward_batch=batch,
                    q_all=query,
                    prefix_slots=ragged_prefix,
                    sm_scale=256**-0.5,
                    v_head_dim=512,
                    ragged=True,
                )
            torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.02)

    def _packed_fp4_banks(self):
        from sglang.kernels.ops.kvcache.dsa_fp4 import gather_dsa_fp4, store_dsa_fp4

        packed = []
        dequantized = []
        for source in self.kv:
            rows = torch.zeros(
                source.shape[0], 1, 512, device=self.device, dtype=torch.uint8
            )
            loc = torch.arange(source.shape[0], device=self.device)
            store_dsa_fp4(rows, loc, source[..., :512], source[..., 512:])
            packed.append(rows)
            dequantized.append(gather_dsa_fp4(rows, loc))
        return packed, dequantized

    def test_flashmla_fp4_verify_graph_matches_dense_reference(self):
        if not is_cuda_sm_in(
            SM100_SM103_CAPABILITIES, self.device
        ) or not dsa_loop._flashmla_has_sparse_decode(torch.uint8):
            self.skipTest("requires SM100/SM103 FlashMLA with 512-byte GLM KV support")

        self.layer.tp_q_head_num = 64
        self.layer.v_head_dim = 512
        self.backend.dsa_kv_cache_store_fp4 = True
        self.backend.loop_fused_fp4_decode = None
        batch, q, slots, positions, owners = self._inputs(ForwardMode.TARGET_VERIFY, 64)
        packed, dequantized = self._packed_fp4_banks()

        def call():
            return forward_split_decode(
                self.backend,
                layer=self.layer,
                forward_batch=batch,
                q=q,
                prefix_slots=slots,
                sm_scale=256**-0.5,
            )

        with (
            envs.SGLANG_ENABLE_GLM_LOOP_FLASHMLA_FP4_DECODE.override(True),
            mock.patch.object(dsa_loop, "FLASHMLA_DECODE_MIN_ROWS", 1),
        ):
            self.kv = packed
            call()
            self.assertTrue(
                any(
                    key[-1] == torch.uint8
                    for key in self.backend.loop_flashmla_schedules
                )
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = call()
            for _ in range(2):
                graph.replay()
                self.kv = dequantized
                expected = self._reference(q, slots, positions, owners)
                torch.testing.assert_close(out, expected, atol=0.008, rtol=0.02)
                self.assertEqual(out[-1].count_nonzero().item(), 0)
                # New values at the same addresses must be picked up by the replay.
                self.kv = packed
                slots[:, 1::2].fill_(-1)
                q.neg_()

    def test_split_decode_equals_one_softmax(self):
        """The split-K decode spreads one row's keys over splits of both banks;
        its reduce must form one softmax over all of them, skip -1 slots, and
        zero the padding row, for a head-padded query as for a plain one, for a
        query split into its latent and RoPE parts, and for an fp8 cache."""
        self.backend.dsa_index_kpool = 1
        self.backend.hisparse_coordinator = None
        self.backend.attn_dcp_size = 1
        self.backend.loop_split_decode_workspace = SparseDecodeWorkspace()
        bf16_kv = self.kv
        cases = [
            (kv_dtype, split_query, num_heads, padded_heads, mode)
            for kv_dtype in (torch.bfloat16, torch.float8_e4m3fn)
            for split_query in (False, True)
            for num_heads, padded_heads in (
                (8, 64),
                (8, 8),
                (16, 16),
                (32, 32),
                (64, 64),
            )
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY)
        ]
        for kv_dtype, split_query, num_heads, padded_heads, mode in cases:
            self.kv = [kv.to(kv_dtype) for kv in bf16_kv]
            with self.subTest(
                kv_dtype=kv_dtype,
                split_query=split_query,
                mode=mode,
                num_heads=num_heads,
                padded=padded_heads,
            ):
                batch, query, prefix, positions, owners = self._inputs(
                    mode, padded_heads
                )
                query[:, num_heads:] = 0
                # The trtllm route hands the latent and RoPE parts apart.
                q, q_rope = (
                    (query[..., :512].contiguous(), query[..., 512:].contiguous())
                    if split_query
                    else (query, None)
                )
                self.layer.tp_q_head_num = num_heads
                self.layer.v_head_dim = 512
                self.layer.loop_current_bank = None
                for later_cycle in (True, False):
                    self.layer.loop_prefix_layer_id = 0 if later_cycle else None
                    actual = forward_split_decode(
                        self.backend,
                        layer=self.layer,
                        forward_batch=batch,
                        q=q,
                        q_rope=q_rope,
                        prefix_slots=prefix,
                        sm_scale=256**-0.5,
                    )
                    real = query[:, :num_heads]
                    if later_cycle:
                        expected = self._reference(real, prefix, positions, owners)
                        self.assertEqual(actual[-1].count_nonzero().item(), 0)
                    else:
                        expected = self._single_bank_reference(real, prefix)
                    torch.testing.assert_close(
                        actual[:-1], expected[:-1], atol=0.008, rtol=0.02
                    )
        self.kv = bf16_kv
        self.layer.loop_prefix_layer_id = 0

    @_requires_flashmla_packed_extra
    def test_packed_split_decode_compact_slots_match_remapped_indices(self):
        """Each bank uses its own staging row stride and masks only negative slots."""
        self.backend.dsa_kv_cache_store_fp8 = True
        self.backend.loop_split_decode_workspace = SparseDecodeWorkspace()
        self.layer.tp_q_head_num = 64
        self.layer.v_head_dim = 512
        self.kv = [
            quantize_k_cache(kv.view(-1, 64, 1, 576)).flatten(0, 1) for kv in self.kv
        ]
        batch, query, prefix, _, _ = self._inputs(ForwardMode.TARGET_VERIFY, 64)
        prefix[0, :3] = torch.tensor([0, -1, 1], device=self.device)
        prefix[-1].fill_(-1)
        strided_prefix = torch.stack((prefix, torch.full_like(prefix, -1)), dim=-1)[
            ..., 0
        ]
        compact = envs.SGLANG_ENABLE_GLM_LOOP_COMPACT_KV_DECODE

        def run(enabled, slots=prefix):
            with compact.override(enabled):
                return forward_split_decode(
                    self.backend,
                    layer=self.layer,
                    forward_batch=batch,
                    q=query,
                    prefix_slots=slots,
                    sm_scale=256**-0.5,
                )

        for prefix_layer in (None, 0):
            with self.subTest(prefix_layer=prefix_layer):
                self.layer.loop_prefix_layer_id = prefix_layer
                expected = run(False)
                actual = run(
                    None
                    if self.backend.device_capability in SM100_SM103_CAPABILITIES
                    else True
                )
                torch.testing.assert_close(
                    actual.view(torch.int16), expected.view(torch.int16)
                )
                torch.testing.assert_close(
                    run(False, strided_prefix).view(torch.int16),
                    expected.view(torch.int16),
                )
                self.assertEqual(actual[-1].count_nonzero().item(), 0)

    def test_flashmla_split_decode_equals_one_softmax(self):
        """At 64 heads (attention DP) the split decode runs FlashMLA's sparse
        decode on a bf16 or an unscaled fp8 cache, for a whole query and for one
        split into its latent and RoPE parts (the trtllm route): one softmax over
        both banks, -1 slots skipped, the padding row zeroed. The row floor is
        lowered so this test's few rows take it."""
        self.backend.dsa_index_kpool = 1
        self.backend.hisparse_coordinator = None
        self.backend.attn_dcp_size = 1
        self.layer.tp_q_head_num = 64
        self.layer.v_head_dim = 512
        bf16_kv = self.kv
        with mock.patch.object(dsa_loop, "FLASHMLA_DECODE_MIN_ROWS", 1):
            kv_dtypes = [
                kv_dtype
                for kv_dtype in (torch.bfloat16, torch.float8_e4m3fn)
                if dsa_loop.flashmla_decode_applies(
                    self.backend, self.layer, rows=1, kv_dtype=kv_dtype
                )
            ]
            if not kv_dtypes:
                self.skipTest("needs SM100 and a FlashMLA with the sparse decode")
            for kv_dtype, split_query, mode, later_cycle in itertools.product(
                kv_dtypes,
                (False, True),
                (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY),
                (True, False),
            ):
                self.kv = [kv.to(kv_dtype) for kv in bf16_kv]
                batch, query, prefix, positions, owners = self._inputs(mode, 64)
                q, q_rope = (
                    (query[..., :512].contiguous(), query[..., 512:].contiguous())
                    if split_query
                    else (query, None)
                )
                with self.subTest(
                    kv_dtype=kv_dtype,
                    split_query=split_query,
                    mode=mode,
                    later_cycle=later_cycle,
                ):
                    self.layer.loop_current_bank = None
                    self.layer.loop_prefix_layer_id = 0 if later_cycle else None
                    actual = forward_split_decode(
                        self.backend,
                        layer=self.layer,
                        forward_batch=batch,
                        q=q,
                        q_rope=q_rope,
                        prefix_slots=prefix,
                        sm_scale=256**-0.5,
                    )
                    if later_cycle:
                        expected = self._reference(query, prefix, positions, owners)
                        self.assertEqual(actual[-1].count_nonzero().item(), 0)
                    else:
                        expected = self._single_bank_reference(query, prefix)
                    torch.testing.assert_close(
                        actual[:-1], expected[:-1], atol=0.008, rtol=0.02
                    )
            # One schedule per call shape (row count, bank count, cache dtype), kept on
            # the backend.
            self.assertEqual(
                len(self.backend.loop_flashmla_schedules), 4 * len(kv_dtypes)
            )
        self.kv = bf16_kv
        self.layer.loop_prefix_layer_id = 0

    @_requires_flashmla_packed_extra
    def test_flashmla_kv_decode_reads_packed_banks_in_one_softmax(self):
        """On tile-scaled fp8 rows a flashmla_kv decode reads its banks in place.
        The result must be one softmax over the values those rows dequantize to,
        across both banks of a later cycle, with -1 slots skipped and the
        padding row zeroed even when it selects no key; a wrong row layout or a
        dropped bank moves it."""
        self.backend.dsa_kv_cache_store_fp8 = True
        self.backend.flashmla_kv_format = "V32"
        self.layer.tp_q_head_num = 64
        self.layer.v_head_dim = 512
        bf16_kv = self.kv
        packed = [quantize_k_cache(kv.view(-1, 64, 1, 576)) for kv in bf16_kv]
        stored = [dequantize_k_cache(kv).view(-1, 1, 576) for kv in packed]
        packed = [kv.view(-1, 1, kv.shape[-1]) for kv in packed]
        for mode, later_cycle in itertools.product(
            (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY), (True, False)
        ):
            with self.subTest(mode=mode, later_cycle=later_cycle):
                batch, query, prefix, positions, owners = self._inputs(mode, 64)
                if not later_cycle:
                    # MLP-sync padding of a single-bank slot selects no key at all.
                    prefix[-1].fill_(-1)
                self.layer.loop_current_bank = None
                self.layer.loop_prefix_layer_id = 0 if later_cycle else None
                self.kv = packed
                actual = dsa_loop.forward_flashmla_kv_decode(
                    self.backend,
                    layer=self.layer,
                    forward_batch=batch,
                    q_all=query,
                    prefix_slots=prefix,
                    sm_scale=256**-0.5,
                    query_heads=64,
                )
                self.kv = stored
                if later_cycle:
                    expected = self._reference(query, prefix, positions, owners)
                else:
                    expected = self._single_bank_reference(query, prefix)
                self.assertEqual(actual[-1].count_nonzero().item(), 0)
                # Measured on B300 against an fp32 attention over the same rows:
                # this kernel lands within 0.0085, the split-K path it replaces
                # within 0.0039. A dropped bank or a wrong row layout is O(1).
                torch.testing.assert_close(
                    actual[:-1], expected[:-1], atol=0.016, rtol=0.02
                )
        self.kv = bf16_kv
        self.layer.loop_prefix_layer_id = 0

    def test_trtllm_decode_assembles_its_query_in_place_for_flashmla(self):
        """On the trtllm route a decode-phase slot assembles its query in the
        padded buffer, handed over as views, exactly where FlashMLA can read it:
        64 heads and a cache dtype it decodes; never for prefill."""
        self.backend.dsa_decode_impl = "trtllm"
        self.backend.dsa_prefill_impl = "trtllm"
        self.backend.dsa_index_kpool = 1
        self.backend.hisparse_coordinator = None
        self.backend.attn_dcp_size = 1
        self.backend.use_mha = False
        self.layer.loop_split_decode = True
        self.layer.loop_force_mla = False
        for kv_dtype, num_heads, mode in itertools.product(
            (torch.bfloat16, torch.float8_e4m3fn),
            (8, 64),
            (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY, ForwardMode.EXTEND),
        ):
            with self.subTest(kv_dtype=kv_dtype, num_heads=num_heads, mode=mode):
                self.backend.kv_cache_dtype = kv_dtype
                self.layer.tp_q_head_num = num_heads
                batch = SimpleNamespace(forward_mode=mode)
                expected = (
                    64
                    if mode != ForwardMode.EXTEND
                    and dsa_loop.flashmla_decode_applies(
                        self.backend,
                        self.layer,
                        rows=dsa_loop.FLASHMLA_DECODE_MIN_ROWS,
                        kv_dtype=kv_dtype,
                    )
                    else None
                )
                self.assertEqual(
                    self.backend.loop_padded_query_heads(batch, self.layer), expected
                )

    def test_whole_query_reads_adjacent_views_in_place(self):
        """The trtllm route's latent and RoPE views of one assembled query rejoin
        without a copy; parts in separate tensors are concatenated."""
        buffer = torch.randn(5, 64, 576, device=self.device, dtype=torch.bfloat16)
        latent, rope = buffer[:4, :, :512], buffer[:4, :, 512:]
        whole = dsa_loop._whole_query(latent, rope)
        self.assertEqual(whole.data_ptr(), buffer.data_ptr())
        torch.testing.assert_close(whole, buffer[:4], atol=0, rtol=0)
        apart = dsa_loop._whole_query(latent.contiguous(), rope.contiguous())
        self.assertNotEqual(apart.data_ptr(), buffer.data_ptr())
        torch.testing.assert_close(apart, buffer[:4], atol=0, rtol=0)

    def test_flashmla_split_decode_survives_graph_capture(self):
        """As sglang captures: two eager warmups, then the capture, on one forward,
        whose state is dropped after capture and its memory reused. The graph must
        not bake in a schedule that dies with that forward."""
        self.backend.dsa_index_kpool = 1
        self.backend.hisparse_coordinator = None
        self.backend.attn_dcp_size = 1
        self.layer.tp_q_head_num = 64
        self.layer.v_head_dim = 512
        with mock.patch.object(dsa_loop, "FLASHMLA_DECODE_MIN_ROWS", 1):
            if not dsa_loop.flashmla_decode_applies(self.backend, self.layer, rows=1):
                self.skipTest("needs SM100 and a FlashMLA with the bf16 sparse decode")
            batch, query, prefix, positions, owners = self._inputs(
                ForwardMode.TARGET_VERIFY, 64
            )
            self.backend.loop_flashmla_schedules = {}
            self.layer.loop_current_bank = None
            self.layer.loop_prefix_layer_id = 0

            def run():
                return forward_split_decode(
                    self.backend,
                    layer=self.layer,
                    forward_batch=batch,
                    q=query,
                    prefix_slots=prefix,
                    sm_scale=256**-0.5,
                )

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = run()
            batch.__dict__.pop("glm_loop_flashmla_schedules", None)
            # The allocator hands a freed block back only on its own stream; 512 B
            # blocks take over any freed small block there.
            with torch.cuda.stream(stream):
                scribble = [
                    torch.full((128,), -7, dtype=torch.int32, device=self.device)
                    for _ in range(4096)
                ]
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()
            del scribble
            expected = self._reference(query, prefix, positions, owners)
            torch.testing.assert_close(
                actual[:-1], expected[:-1], atol=0.008, rtol=0.02
            )
            self.assertEqual(actual[-1].count_nonzero().item(), 0)
        self.layer.loop_prefix_layer_id = 0

    def test_trtllm_split_decode_needs_a_rotated_unit_scale_query(self):
        """The split-K decode reads q_rope as it arrives and the cache unscaled, so
        a call that rotates inside the fp8 cast or carries a KV scale, or a
        prefill, must stay on trtllm-gen. The measured BF16-query coverage through
        16 rows must remain available at every GLM attention width, and beyond it
        at 64 heads wherever FlashMLA decodes the fp8 cache."""
        self.backend.dsa_index_kpool = 1
        self.backend.hisparse_coordinator = None
        self.backend.attn_dcp_size = 1
        self.backend.kv_cache_dtype = torch.float8_e4m3fn
        self.layer.loop_split_decode = True
        self.layer.v_head_dim = 512

        def applies(
            mode=ForwardMode.TARGET_VERIFY,
            cos_sin_cache=None,
            k_scale=1.0,
            rows=4,
            num_heads=8,
        ):
            self.layer.tp_q_head_num = num_heads
            return trtllm_split_decode_applies(
                self.backend,
                layer=self.layer,
                forward_batch=SimpleNamespace(forward_mode=mode),
                q_nope=torch.zeros(
                    rows, num_heads, 512, device=self.device, dtype=torch.bfloat16
                ),
                q_rope=torch.zeros(
                    rows, num_heads, 64, device=self.device, dtype=torch.bfloat16
                ),
                cos_sin_cache=cos_sin_cache,
                k_scale=k_scale,
            )

        self.assertTrue(applies())
        self.assertTrue(applies(mode=ForwardMode.DECODE))
        self.assertTrue(applies(rows=TRTLLM_SPLIT_DECODE_MAX_ROWS))
        self.assertFalse(applies(rows=TRTLLM_SPLIT_DECODE_MAX_ROWS + 1))
        self.assertFalse(applies(rows=0))
        self.assertFalse(applies(cos_sin_cache=torch.zeros(1, device=self.device)))
        self.assertFalse(applies(k_scale=0.5))
        self.assertFalse(applies(mode=ForwardMode.EXTEND))
        for num_heads in (8, 16, 32, 64):
            for mode in (
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
                ForwardMode.DRAFT_EXTEND_V2,
            ):
                with self.subTest(num_heads=num_heads, mode=mode):
                    self.assertTrue(
                        applies(
                            mode=mode,
                            rows=16,
                            num_heads=num_heads,
                        )
                    )
                    self.assertEqual(
                        applies(
                            mode=mode,
                            rows=TRTLLM_SPLIT_DECODE_MAX_ROWS + 1,
                            num_heads=num_heads,
                        ),
                        dsa_loop.flashmla_decode_applies(
                            self.backend,
                            self.layer,
                            rows=TRTLLM_SPLIT_DECODE_MAX_ROWS + 1,
                            kv_dtype=torch.float8_e4m3fn,
                        ),
                    )

    def _single_bank_reference(self, query, prefix):
        expected = torch.zeros_like(query[..., :512])
        for i in range(query.shape[0]):
            keys = self.kv[1][prefix[i][prefix[i] >= 0].long(), 0].float()
            logits = query[i].float() @ keys.T * 256**-0.5
            expected[i] = logits.softmax(-1) @ keys[:, :512]
        return expected

    def test_decode_graph_replay_reads_new_queries_and_positions(self):
        batch, query, prefix, positions, owners = self._inputs(ForwardMode.DECODE)
        self._run(batch, query, prefix)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = self._run(batch, query, prefix)
        query.copy_(torch.randn_like(query))
        positions[1] -= 1
        batch.positions[1] -= 1
        prefix[1, prefix[1] == self.table[owners[1], positions[1] + 1]] = -1
        graph.replay()
        expected = self._reference(query, prefix, positions, owners)
        torch.testing.assert_close(output, expected, atol=0.008, rtol=0.02)

    def test_later_cycles_share_one_window_per_forward(self):
        """Every later cycle of a forward attends the window its first slot
        built, and that slot rebuilds it in the next forward with no reset in
        between, as a breakable prefill graph replays attention without the
        forward around it; a window kept from the previous forward would read
        that forward's positions and requests."""
        builder = self.layer
        reader = SimpleNamespace(**{**vars(builder), "layer_id": builder.layer_id + 1})
        bank = CurrentBankWindow(builder_layer_id=builder.layer_id)
        builder.loop_current_bank = reader.loop_current_bank = bank
        batch, query, prefix, positions, owners = self._inputs(ForwardMode.DECODE)
        self._run(batch, query, prefix)
        built = bank.slots
        self.layer = reader
        self._run(batch, query, prefix)
        self.assertIs(bank.slots, built)

        # The next forward reads other positions; nothing resets the window.
        self.layer = builder
        positions[1] -= 1
        batch.positions[1] -= 1
        prefix[1, prefix[1] == self.table[owners[1], positions[1] + 1]] = -1
        self._run(batch, query, prefix)
        self.layer = reader
        output = self._run(batch, query, prefix)
        expected = self._reference(query, prefix, positions, owners)
        torch.testing.assert_close(output, expected, atol=0.008, rtol=0.02)

        # A decode graph records the builder's build and replays it.
        self.layer = builder
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = self._run(batch, query, prefix)
        positions[1] -= 1
        batch.positions[1] -= 1
        prefix[1, prefix[1] == self.table[owners[1], positions[1] + 1]] = -1
        graph.replay()
        expected = self._reference(query, prefix, positions, owners)
        torch.testing.assert_close(output, expected, atol=0.008, rtol=0.02)

    @_requires_trtllm_gen
    def test_trtllm_two_banks_equal_one_softmax(self):
        """The trtllm-gen kernel reads each row's leading ``seq_len`` slots and
        does not mask -1, so a window built with its in-range slots trailing
        would attend garbage for every query in a request's first 127 tokens."""
        for kv_dtype, atol, rtol in (
            (torch.bfloat16, 0.008, 0.02),
            # fp8 attention also quantizes the softmax weights for the PV GEMM.
            (torch.float8_e4m3fn, 0.06, 0.05),
        ):
            self.kv = [kv.to(kv_dtype) for kv in self.kv]
            for num_heads in (8, 16, 32, 64):
                for mode in (
                    ForwardMode.DECODE,
                    ForwardMode.EXTEND,
                    ForwardMode.TARGET_VERIFY,
                ):
                    with self.subTest(kv_dtype=kv_dtype, mode=mode, heads=num_heads):
                        batch, query, prefix, positions, owners = self._inputs(
                            mode, num_heads
                        )
                        query = query.to(kv_dtype)
                        actual = self._run_trtllm(
                            batch, query, prefix, self._trtllm_lengths(positions)
                        )
                        expected = self._reference(query, prefix, positions, owners)
                        torch.testing.assert_close(
                            actual.float(), expected.float(), atol=atol, rtol=rtol
                        )
                        self.assertEqual(actual[-1].count_nonzero().item(), 0)

    @_requires_trtllm_gen
    def test_trtllm_lse_autotune_keeps_the_workspace_bounded(self):
        import flashinfer

        from sglang.srt.model_executor.runner.flashinfer_autotune import (
            get_flashinfer_autotune_skip_ops,
        )
        from sglang.srt.runtime_context import get_context

        batch, query, prefix, positions, _ = self._inputs(ForwardMode.TARGET_VERIFY, 32)
        query = query.to(torch.float8_e4m3fn)
        self.kv = [kv.to(torch.float8_e4m3fn) for kv in self.kv]
        lengths = self._trtllm_lengths(positions)
        expected = self._run_trtllm(batch, query, prefix, lengths)
        with get_context().override_server_args(
            model_path="dummy", flashinfer_autotune_skip_ops=["trtllm_batch_decode_mla"]
        ):
            skip_ops = get_flashinfer_autotune_skip_ops()
            with flashinfer.autotune(True, skip_ops=skip_ops):
                actual = self._run_trtllm(batch, query, prefix, lengths)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @_requires_trtllm_gen
    def test_trtllm_decode_graph_replay_reads_new_queries_and_positions(self):
        batch, query, prefix, positions, owners = self._inputs(ForwardMode.DECODE, 16)
        lengths = self._trtllm_lengths(positions)
        self._run_trtllm(batch, query, prefix, lengths)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = self._run_trtllm(batch, query, prefix, lengths)
        query.copy_(torch.randn_like(query))
        positions[1] -= 1
        batch.positions[1] -= 1
        lengths[1] -= 1
        prefix[1, prefix[1] == self.table[owners[1], positions[1] + 1]] = -1
        # The kernel reads the leading entries, so keep the row's valid slots first.
        valid = prefix[1][prefix[1] >= 0]
        prefix[1].fill_(-1)
        prefix[1, : valid.numel()] = valid
        graph.replay()
        expected = self._reference(query, prefix, positions, owners)
        torch.testing.assert_close(output, expected, atol=0.008, rtol=0.02)

    def _run_prims_ts(self, batch, query, prefix, prefix_lens):
        return forward_dual_bank_prims_ts(
            self.backend,
            layer=self.layer,
            forward_batch=batch,
            query=query,
            prefix_slots=prefix,
            prefix_lens=prefix_lens,
            sm_scale=256**-0.5,
        )

    @_requires_prims_ts
    def test_prims_ts_two_banks_equal_one_softmax(self):
        """Prims-TS reads the window as its second pool in the same softmax; a
        padding row gets no keys in either bank and comes out zero."""
        self.kv = [kv.to(torch.float8_e4m3fn) for kv in self.kv]
        for num_heads in (8, 64):
            for mode in (
                ForwardMode.DECODE,
                ForwardMode.EXTEND,
                ForwardMode.TARGET_VERIFY,
            ):
                with self.subTest(mode=mode, heads=num_heads):
                    batch, query, prefix, positions, owners = self._inputs(
                        mode, num_heads
                    )
                    query = query.to(torch.float8_e4m3fn)
                    actual = self._run_prims_ts(
                        batch, query, prefix, self._trtllm_lengths(positions)
                    )
                    expected = self._reference(query, prefix, positions, owners)
                    torch.testing.assert_close(
                        actual.float(), expected.float(), atol=0.06, rtol=0.05
                    )
                    self.assertEqual(actual[-1].count_nonzero().item(), 0)

    @_requires_prims_ts
    def test_prims_ts_padded_single_bank_keeps_the_result(self):
        """A loop model's 64-head single-bank calls of 512 to 1024 rows plan an
        empty second pool, held once and sliced; other calls are not padded;
        either way the result is the plain single-bank one."""
        plain = PrimsTSSparseMLA(self.device)
        padded = PrimsTSSparseMLA(self.device)
        padded.pad_single_bank = True
        kv = (torch.randn(8192, 576, device=self.device) * 0.5).to(torch.float8_e4m3fn)
        for rows in (24, 512, 1000, 1025):
            with self.subTest(rows=rows):
                q = torch.randn(rows, 64, 576, device=self.device).to(
                    torch.float8_e4m3fn
                )
                idx = torch.stack(
                    [
                        torch.randperm(8192, device=self.device)[:2048]
                        for _ in range(rows)
                    ]
                ).int()
                lens = torch.randint(
                    1, 2049, (rows,), device=self.device, dtype=torch.int32
                )
                args = dict(
                    q=q,
                    kv_cache=kv,
                    indices=idx,
                    lengths=lens,
                    sm_scale=256**-0.5,
                    kv_scale=1.0,
                )
                expected, expected_lse = plain.forward(**args)
                actual, actual_lse = padded.forward(**args)
                torch.testing.assert_close(actual, expected, atol=5e-3, rtol=1e-2)
                torch.testing.assert_close(
                    actual_lse, expected_lse, atol=1e-3, rtol=1e-3
                )
        # (rows or capacity, heads, width, packed, extra width)
        self.assertEqual(
            {(key[0], key[4]) for key in padded._plans},
            {(24, 0), (512, 128), (1000, 128), (2048, 0)},
        )
        self.assertEqual(
            tuple(padded._empty_pool[1].shape), (_EXACT_PLAN_MAX_ROWS, 128)
        )

    def test_mrope_accepts_strided_mla_heads(self):
        rope = MRotaryEmbedding(
            head_size=64,
            rotary_dim=64,
            max_position_embeddings=256,
            base=1000000,
            is_neox_style=False,
            dtype=torch.bfloat16,
            mrope_section=[8, 12, 12],
            mrope_interleaved=True,
            mrope_interleaved_glm=True,
        ).to(self.device)
        positions = torch.tensor(
            [[3, 4, 5], [6, 7, 8], [9, 10, 11]], device=self.device
        )
        query = torch.randn(3, 8, 256, device=self.device, dtype=torch.bfloat16)[
            ..., -64:
        ]
        key = torch.randn(3, 1, 256, device=self.device, dtype=torch.bfloat16)[
            ..., -64:
        ]
        axes = torch.tensor(
            [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2], device=self.device
        )
        lanes = torch.arange(32, device=self.device)
        cache = rope.cos_sin_cache[positions]
        cos, sin = cache[..., :32][axes, :, lanes].T, cache[..., 32:][axes, :, lanes].T

        def rotate(tensor):
            pairs = tensor.float().reshape(3, -1, 32, 2)
            even, odd = pairs[..., 0], pairs[..., 1]
            return (
                torch.stack(
                    (
                        even * cos[:, None] - odd * sin[:, None],
                        odd * cos[:, None] + even * sin[:, None],
                    ),
                    dim=-1,
                )
                .reshape(tensor.shape)
                .to(tensor.dtype)
            )

        expected = rotate(query), rotate(key)
        native = rope.forward_native(positions, query, key)
        for result, reference in zip(native, expected):
            torch.testing.assert_close(result, reference, atol=0.016, rtol=0.01)
        actual = rope.forward_cuda(positions, query, key)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, atol=0.016, rtol=0.01)

    def test_padded_query_reads_like_the_split_query(self):
        """A query assembled in the head-padded buffer must give the dual bank
        the bits the split q_nope/q_pe route gives it; reading the padding heads
        of either bank's output or LSE would shift every later-cycle slot."""
        for num_heads in (8, 16, 32, 64):
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                with self.subTest(mode=mode, num_heads=num_heads):
                    batch, query, prefix, _, _ = self._inputs(mode, num_heads)
                    padded = torch.zeros(
                        query.shape[0], 64, 576, device=self.device, dtype=query.dtype
                    )
                    padded[:, :num_heads] = query
                    split = self._run(batch, query, prefix)
                    assembled = self._run(batch, padded, prefix, num_heads=num_heads)
                    self.assertEqual(assembled.shape, split.shape)
                    self.assertTrue(torch.equal(assembled, split))

    @_requires_precise_merge_state
    def test_fused_merge_is_merge_state_bit_for_bit(self):
        """The fused merge replaces lse * ln2, merge_state_v2 and the padding-row
        mask; any change to its rounding (exp, division, the fma order) breaks
        the later cycles' bitwise match with the reference implementation."""
        from sglang.kernels.ops.attention.merge_state import merge_attn_banks
        from sglang.srt.layers.attention.merge_state import merge_state

        for rows, lse_scale in ((1, math.log(2.0)), (37, math.log(2.0)), (37, 1.0)):
            with self.subTest(rows=rows, lse_scale=lse_scale):
                outs = [
                    torch.randn(rows, 64, 512, device=self.device).bfloat16()
                    for _ in range(2)
                ]
                lses = [
                    torch.randn(rows, 64, device=self.device) * 4 + 8 for _ in range(2)
                ]
                if rows > 3:
                    lses[0][1] = float("-inf")
                    lses[1][2, :3] = float("inf")
                    lses[0][3] -= 120.0
                valid = torch.rand(rows, device=self.device) > 0.2
                heads = 8
                a, b = (out[:, :heads] for out in outs)
                a_lse, b_lse = (lse[:, :heads] for lse in lses)
                expected, _ = merge_state(
                    a.contiguous(),
                    (a_lse * lse_scale).contiguous(),
                    b.contiguous(),
                    (b_lse * lse_scale).contiguous(),
                )
                expected = torch.where(valid.reshape(-1, 1, 1), expected, 0)
                destination = torch.empty_like(expected)
                actual = merge_attn_banks(
                    a,
                    a_lse,
                    b,
                    b_lse,
                    lse_scale=lse_scale,
                    valid_rows=valid,
                    out=destination,
                )
                self.assertIs(actual, destination)
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )

    def test_mrope_into_matches_the_in_place_rotation(self):
        """MLA's strided q_pe and k_pe are rotated without contiguous copies, by
        the model's call and by forward_into straight into the padded query;
        both must be the bits of the in-place kernel on contiguous copies, and
        neither may write the caller's slices or the padded query's other lanes."""
        from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused

        rows = 37
        positions = torch.randint(0, 4096, (3, rows), device=self.device)
        for neox in (False, True):
            with self.subTest(is_neox_style=neox):
                rope = MRotaryEmbedding(
                    head_size=64,
                    rotary_dim=64,
                    max_position_embeddings=4096,
                    base=1000000,
                    is_neox_style=neox,
                    dtype=torch.bfloat16,
                    mrope_section=[8, 12, 12],
                    mrope_interleaved=not neox,
                    mrope_interleaved_glm=not neox,
                ).to(self.device)
                q = torch.randn(rows, 8, 256, device=self.device).bfloat16()
                latent = torch.randn(rows, 2624, device=self.device).bfloat16()
                q_pe, k_pe = q[..., 192:], latent[:, 2560:].unsqueeze(1)
                q_before, latent_before = q.clone(), latent.clone()

                # The serving call first casts the cos/sin cache to q's dtype.
                rope._match_cos_sin_cache_dtype(q)
                q_ref = q_pe.contiguous().view(rows, -1)
                k_ref = k_pe.contiguous().view(rows, -1)
                triton_mrope_fused(
                    q_ref,
                    k_ref,
                    rope.cos_sin_cache,
                    positions,
                    rope.mrope_section,
                    64,
                    rope.rotary_dim,
                    rope.mrope_interleaved,
                    rope.mrope_interleaved_glm,
                    neox,
                    rope._legacy_axis_map,
                )
                reference = q_ref.view(q_pe.shape), k_ref.view(k_pe.shape)
                native = rope.forward_native(positions, q_pe.clone(), k_pe.clone())
                for result, expected in zip(native, reference):
                    torch.testing.assert_close(result, expected, atol=0.016, rtol=0.01)

                # The model's call, whatever the op dispatches to.
                called = rope(positions, q_pe, k_pe)
                for result, expected in zip(called, reference):
                    self.assertTrue(result.is_contiguous())
                    self.assertTrue(torch.equal(result, expected))
                self.assertTrue(torch.equal(q, q_before))
                self.assertTrue(torch.equal(latent, latent_before))

                padded = torch.zeros(rows, 64, 576, device=self.device).bfloat16()
                key = rope.forward_into(
                    positions, q_pe, k_pe, query_out=padded[:, :8, 512:]
                )
                self.assertTrue(torch.equal(padded[:, :8, 512:], reference[0]))
                self.assertTrue(torch.equal(key, reference[1]))
                self.assertEqual(padded[:, :8, :512].count_nonzero().item(), 0)
                self.assertEqual(padded[:, 8:].count_nonzero().item(), 0)


class TestGlmLoopCompactKVDispatch(CustomTestCase):
    def test_fp4_single_bank_dispatch(self):
        from sglang.kernels.ops.attention import glm_loop_sparse_decode

        kv = torch.empty((1, 1, 512), dtype=torch.uint8)
        expanded = torch.empty((1, 1, 576), dtype=torch.bfloat16)
        layer = SimpleNamespace(
            layer_id=0, loop_prefix_layer_id=None, tp_q_head_num=64, v_head_dim=512
        )
        backend = SimpleNamespace(
            device_capability=(10, 0),
            device_sm_major=10,
            dsa_kv_cache_store_fp4=True,
            kv_layers=SimpleNamespace(read=lambda _: SimpleNamespace(key=lambda: kv)),
            loop_split_decode_workspace=None,
            loop_fused_fp8_decode=False,
        )
        for rows, override, single_split, fused in (
            (1, None, True, False),
            (1, True, True, True),
            (2, None, True, False),
            (6, None, True, False),
            (6, True, True, True),
            (42, None, True, False),
            (42, True, True, True),
            (42, False, True, False),
            (42, None, False, False),
            (42, True, False, True),
            (11, None, True, False),
            (11, True, True, True),
        ):
            indices = torch.zeros((rows, 2048), dtype=torch.int32)
            backend.loop_fused_fp4_decode = override
            with (
                self.subTest(rows=rows, override=override, single_split=single_split),
                envs.SGLANG_ENABLE_GLM_LOOP_FLASHMLA_FP4_DECODE.override(False),
                envs.SGLANG_ENABLE_GLM_LOOP_COMPACT_KV_DECODE.override(True),
                envs.SGLANG_OPT_GLM_LOOP_SINGLE_SPLIT_OUTPUT.override(single_split),
                mock.patch.object(
                    dsa_loop, "dequant_selected", return_value=(expanded, indices)
                ) as dequant,
                mock.patch.object(
                    glm_loop_sparse_decode, "sparse_mla_decode"
                ) as decode,
            ):
                forward_split_decode(
                    backend,
                    layer=layer,
                    forward_batch=None,
                    q=torch.empty((rows, 64, 576), dtype=torch.bfloat16),
                    prefix_slots=indices,
                    sm_scale=256**-0.5,
                )
                decode.assert_called_once()
                args = decode.call_args.kwargs
                self.assertIs(args["kv_a"], kv if fused else expanded)
                self.assertIs(args["idx_a"], indices)
                self.assertEqual(args["compact_kv"], not fused)
                self.assertEqual(
                    args["enable_single_split_output"],
                    fused and rows == 42 and single_split,
                )
                if fused:
                    dequant.assert_not_called()
                else:
                    dequant.assert_called_once_with(
                        kv, indices, keep_physical_slots=True
                    )

    def test_flashmla_fp4_dispatch_guards(self):
        from sglang.kernels.ops.attention import glm_loop_sparse_decode

        kv = torch.empty(64, 1, 512, dtype=torch.uint8)
        layer = SimpleNamespace(
            layer_id=0, loop_prefix_layer_id=None, tp_q_head_num=64, v_head_dim=512
        )
        backend = SimpleNamespace(
            device_sm_major=10,
            dsa_kv_cache_store_fp4=True,
            kv_layers=SimpleNamespace(read=lambda _: SimpleNamespace(key=lambda: kv)),
            loop_split_decode_workspace=None,
            loop_fused_fp8_decode=False,
        )
        # Each invocation is a real dispatch, with only the GPU kernels replaced.
        for enabled, marker, fused, sm, rows, index_offset, expected in (
            (True, True, None, (10, 0), 48, 0, True),
            (True, True, None, (10, 3), 48, 0, True),
            (False, True, None, (10, 0), 48, 0, False),
            (True, False, None, (10, 0), 48, 0, False),
            (True, True, False, (10, 0), 48, 0, False),
            (True, True, None, (9, 0), 48, 0, False),
            (True, True, None, (10, 7), 48, 0, False),
            (True, True, None, (12, 0), 48, 0, False),
            (True, True, None, (10, 0), 6, 0, True),
            (True, True, None, (10, 3), 6, 0, True),
            (True, True, None, (10, 0), 1, 0, False),
            (True, True, None, (10, 0), 48, 1, False),
        ):
            backend.device_capability = sm
            backend.loop_fused_fp4_decode = fused
            q = torch.empty(rows, 64, 576, dtype=torch.bfloat16)
            slots = torch.empty(rows * 2048 + 1, dtype=torch.int32)
            slots = slots[index_offset : index_offset + rows * 2048].view(rows, 2048)
            with (
                self.subTest(
                    enabled=enabled,
                    marker=marker,
                    fused=fused,
                    sm=sm,
                    rows=rows,
                    offset=index_offset,
                ),
                envs.SGLANG_ENABLE_GLM_LOOP_FLASHMLA_FP4_DECODE.override(enabled),
                mock.patch.object(
                    dsa_loop, "_flashmla_has_sparse_decode", return_value=marker
                ),
                mock.patch.object(dsa_loop, "_flashmla_split_decode") as native,
                mock.patch.object(
                    dsa_loop, "dequant_selected", return_value=(kv, slots)
                ),
                mock.patch.object(glm_loop_sparse_decode, "sparse_mla_decode") as split,
            ):
                forward_split_decode(
                    backend,
                    layer=layer,
                    forward_batch=None,
                    q=q,
                    prefix_slots=slots,
                    sm_scale=256**-0.5,
                )
                self.assertEqual(native.called, expected)
                self.assertEqual(split.called, not expected)
                if expected:
                    self.assertIs(native.call_args.kwargs["kv"], kv)
                    self.assertIs(native.call_args.kwargs["slots"], slots)

    def test_compact_kv_dispatch_guards(self):
        from sglang.kernels.ops.attention import glm_loop_sparse_decode

        compact = envs.SGLANG_ENABLE_GLM_LOOP_COMPACT_KV_DECODE
        kv = torch.empty((64, 1, 656), dtype=torch.float8_e4m3fn)
        q = torch.empty((2, 64, 576), dtype=torch.bfloat16)
        indices = torch.zeros((2, 128), dtype=torch.int32)
        strided_indices = torch.zeros((2, 256), dtype=torch.int32)[:, ::2]
        valid_rows = torch.ones(2, dtype=torch.bool)
        # capability, local heads, override, index layout, compact dispatch
        cases = (
            ((10, 0), 64, None, "contiguous", True),
            ((10, 0), 64, False, "contiguous", False),
            ((10, 3), 64, None, "contiguous", True),
            ((10, 3), 64, False, "contiguous", False),
            ((10, 7), 64, None, "contiguous", False),
            ((12, 0), 64, None, "contiguous", False),
            ((9, 0), 64, True, "contiguous", False),
            ((10, 0), 16, None, "contiguous", False),
            ((10, 0), 16, True, "contiguous", True),
            ((10, 0), 64, None, "strided prefix", False),
            ((10, 0), 64, True, "strided current", False),
        )
        for capability, heads, override, layout, expected in cases:
            with self.subTest(
                capability=capability, heads=heads, override=override, layout=layout
            ):
                backend = SimpleNamespace(
                    device_capability=capability,
                    device_sm_major=capability[0],
                    dsa_kv_cache_store_fp8=True,
                    kv_layers=SimpleNamespace(
                        read=lambda _: SimpleNamespace(key=lambda: kv)
                    ),
                    loop_split_decode_workspace=None,
                    loop_fused_fp8_decode=False,
                )
                layer = SimpleNamespace(
                    layer_id=1,
                    loop_prefix_layer_id=0,
                    tp_q_head_num=heads,
                    v_head_dim=512,
                )
                prefix = strided_indices if layout == "strided prefix" else indices
                current = strided_indices if layout == "strided current" else indices
                with (
                    compact.override(override),
                    mock.patch.object(
                        dsa_loop,
                        "_current_bank_window",
                        return_value=(current, valid_rows, None),
                    ),
                    mock.patch.object(
                        dsa_loop, "dequant_selected", return_value=(kv, indices)
                    ) as dequant,
                    mock.patch.object(
                        glm_loop_sparse_decode, "sparse_mla_decode"
                    ) as decode,
                ):
                    if override is None:
                        compact.clear()
                    forward_split_decode(
                        backend,
                        layer=layer,
                        forward_batch=None,
                        q=q,
                        prefix_slots=prefix,
                        sm_scale=256**-0.5,
                    )
                self.assertEqual(decode.call_args.kwargs["compact_kv"], expected)
                self.assertEqual(
                    [
                        call.kwargs["keep_physical_slots"]
                        for call in dequant.call_args_list
                    ],
                    [expected, expected],
                )


@unittest.skipUnless(
    is_cuda_sm_in(SM100_SM103_CAPABILITIES),
    "the physical FP4 split decode targets SM100/SM103",
)
class TestGlmLoopPhysicalFp4SplitDecode(CustomTestCase):
    def test_fp4_expansion_matches_direct_flashmla_on_graph_replay(self):
        if not dsa_loop._flashmla_has_sparse_decode(torch.uint8):
            self.skipTest("requires FlashMLA with the GLM FP4 V-prefix layout")
        from sglang.kernels.ops.kvcache.dsa_fp4 import store_dsa_fp4

        torch.manual_seed(17)
        # Twelve rows exercises the shape-specific split-K schedule on B200.
        q = torch.randn(12, 64, 576, device="cuda", dtype=torch.bfloat16)
        source = torch.randn(257, 576, device="cuda", dtype=torch.bfloat16)
        loc = torch.arange(257, device="cuda")
        kv = torch.empty(257, 1, 512, dtype=torch.uint8, device="cuda")
        store_dsa_fp4(kv, loc, source[:, :512], source[:, 512:])
        kv[0].copy_(kv[1])
        slots = torch.randint(-1, 257, (12, 2050), device="cuda", dtype=torch.int32)[
            :, :2048
        ]
        window = slots[:, :128]
        backend = SimpleNamespace(loop_fused_fp4_decode=None)
        layer = SimpleNamespace(tp_q_head_num=64, v_head_dim=512)
        for dual in (False, True):

            def decode():
                return dsa_loop._flashmla_split_decode(
                    backend,
                    layer=layer,
                    forward_batch=SimpleNamespace(),
                    q=q,
                    kv=kv,
                    slots=slots,
                    extra_kv=kv if dual else None,
                    extra_slots=window if dual else None,
                    valid_rows=None,
                    sm_scale=576**-0.5,
                )

            backend.loop_fused_fp4_decode = None
            decode()
            decode()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                expanded = decode()
            backend.loop_fused_fp4_decode = True
            for _ in range(2):
                slots.random_(-1, 257)
                slots[:, 0] = -1
                slots[:, 1] = 0
                slots[:, 2] = kv.shape[0]
                slots[:, 3] = -2
                q.neg_()
                graph.replay()
                assert torch.equal(
                    expanded.view(torch.int16), decode().view(torch.int16)
                )

    def test_flashmla_reserved_slot_zero_matches_triton(self):
        if not dsa_loop._flashmla_has_sparse_decode(torch.uint8):
            self.skipTest("requires FlashMLA with the GLM FP4 V-prefix layout")

        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_with_kvcache,
            get_mla_metadata,
        )
        from sglang.kernels.ops.kvcache.dsa_fp4 import gather_dsa_fp4, store_dsa_fp4

        q = torch.zeros(1, 64, 576, device="cuda", dtype=torch.bfloat16)
        slots = torch.tensor([0, 1, -1, -1], device="cuda", dtype=torch.int32).repeat(
            1, 16
        )
        loc = torch.ones(1, device="cuda", dtype=torch.int32)

        def bank(value):
            kv = torch.empty(2, 1, 512, device="cuda", dtype=torch.uint8)
            row = torch.full_like(q[0, :1], value)
            store_dsa_fp4(kv, loc, row[:, :512], row[:, 512:])
            # Reserved slot zero can contain the same bytes as a valid row.
            kv[0].copy_(kv[1])
            return kv, gather_dsa_fp4(kv, loc)[0, 0, :512].float()

        main, main_value = bank(1)
        extra, extra_value = bank(4)
        for dual in (False, True):
            with self.subTest(dual=dual):
                native, lse = flash_mla_with_kvcache(
                    q.unsqueeze(1),
                    main.unsqueeze(1),
                    None,
                    None,
                    512,
                    get_mla_metadata()[0],
                    indices=slots.unsqueeze(1),
                    extra_k_cache=extra.unsqueeze(1) if dual else None,
                    extra_indices_in_kvcache=slots.unsqueeze(1) if dual else None,
                    is_fp8_kvcache=True,
                    use_legacy=False,
                )
                triton_out = sparse_mla_decode(
                    q=q,
                    num_heads=64,
                    kv_a=main,
                    idx_a=slots,
                    kv_b=extra if dual else None,
                    idx_b=slots if dual else None,
                    sm_scale=576**-0.5,
                    d_v=512,
                    workspace=SparseDecodeWorkspace(),
                )
                # Zero queries give every nonnegative index equal softmax weight.
                expected = (main_value + extra_value) / 4 if dual else main_value / 2
                expected = expected.to(torch.bfloat16).expand_as(triton_out)
                torch.testing.assert_close(triton_out, expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    native.squeeze(1), triton_out, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    lse, torch.full_like(lse, math.log(64 if dual else 32))
                )

    def test_matches_gather_then_compact_decode(self):
        from sglang.kernels.ops.kvcache.dsa_fp4 import store_dsa_fp4

        gen = torch.Generator(device="cuda").manual_seed(32)

        def bank(slots, padding):
            storage = torch.empty(
                (slots, 1, 512 + 2 * padding), device="cuda", dtype=torch.uint8
            )
            kv = storage[..., padding : padding + 512]
            rows = torch.arange(slots, device="cuda")
            data = torch.randn(
                slots, 576, dtype=torch.bfloat16, device="cuda", generator=gen
            )
            # Alternate rows with different block exponent spans.
            span = 1 << (rows % 4 + 1)
            exp = -(torch.arange(32, device="cuda") % span[:, None])
            data[:, :512].view(slots, 32, 16).mul_(torch.exp2(exp.float())[:, :, None])
            store_dsa_fp4(kv, rows, data[:, :512], data[:, 512:])
            return kv

        physical_a, physical_b = bank(4097, 0), bank(2887, 2)
        for rows, dual in itertools.product(
            (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 18, 24, 30, 36, 42, 48), (False, True)
        ):
            with self.subTest(rows=rows, dual=dual):
                q = torch.randn(
                    (rows, 64, 576), dtype=torch.bfloat16, device="cuda", generator=gen
                )

                def slots(cols, capacity):
                    ids = torch.randint(
                        1,
                        capacity,
                        (rows, cols),
                        device="cuda",
                        dtype=torch.int32,
                        generator=gen,
                    )
                    ids[:, ::9] = -1
                    ids[:, 3] = ids[:, 4]
                    ids[:, 7] = 0
                    ids[0, 64:128] = -1
                    if rows > 1:
                        ids[1].fill_(-1)
                    return ids

                ia = slots(2048, len(physical_a))
                ib = slots(128, len(physical_b)) if dual else None
                valid = (
                    torch.ones(rows, dtype=torch.bool, device="cuda") if dual else None
                )
                if dual and rows > 1:
                    valid[-1] = False
                direct = rows in (42, 48) and not dual
                old_ws, new_ws = SparseDecodeWorkspace(), SparseDecodeWorkspace()

                def launch(compact, workspace):
                    a, b = physical_a, physical_b if dual else None
                    if compact:
                        a, _ = dsa_loop.dequant_selected(
                            a, ia, keep_physical_slots=True
                        )
                        if dual:
                            b, _ = dsa_loop.dequant_selected(
                                b, ib, keep_physical_slots=True
                            )
                    return sparse_mla_decode(
                        q=q,
                        num_heads=64,
                        kv_a=a,
                        idx_a=ia,
                        kv_b=b,
                        idx_b=ib,
                        sm_scale=256**-0.5,
                        d_v=512,
                        workspace=workspace,
                        valid_rows=valid,
                        compact_kv=compact,
                        enable_single_split_output=direct
                        and (rows == 48 or not compact),
                    )

                def check(actual, expected):
                    # Integer views distinguish all BF16 bit patterns, including signed zero.
                    torch.testing.assert_close(
                        actual.view(torch.int16),
                        expected.view(torch.int16),
                        rtol=0,
                        atol=0,
                    )
                    self.assertTrue(torch.isfinite(actual).all().item())
                    if rows > 1:
                        self.assertEqual(actual[1].count_nonzero().item(), 0)
                    if dual:
                        self.assertEqual(actual[~valid].count_nonzero().item(), 0)

                expected = launch(True, old_ws)
                check(launch(False, new_ws), expected)
                if direct and is_cuda_sm_in(SM100_SM103_CAPABILITIES):
                    self.assertEqual(old_ws.acc is None, rows == 48)
                    self.assertIsNone(new_ws.acc)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = launch(False, new_ws)
                # Replay at fixed addresses with changing query, slots, and physical cache data.
                q.mul_(0.5)
                ia.copy_(ia.roll(17, dims=-1))
                physical_a[..., 384:].view(torch.bfloat16).neg_()
                if dual:
                    ib.copy_(ib.roll(5, dims=-1))
                    physical_b[..., :256].bitwise_xor_(0x88)
                    valid.fill_(True)
                    valid[0] = False
                graph.replay()
                expected = launch(True, old_ws)
                check(actual, expected)


if __name__ == "__main__":
    unittest.main()
