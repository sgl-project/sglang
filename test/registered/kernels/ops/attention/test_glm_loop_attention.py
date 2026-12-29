"""GLM LoopLM sparse dual-bank attention and H64 FP8 decode."""

import math
import sys
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.attention.glm_loop_fp8_dual_bank_decode_h64 import (
    sparse_mla_dual_bank_decode_fp8_h64,
)
from sglang.kernels.ops.attention.glm_loop_sparse_decode import SparseDecodeWorkspace
from sglang.srt.layers.attention.dsa import dsa_loop, dsa_loop_hip
from sglang.srt.layers.attention.dsa.dsa_loop import (
    FUSED_H64_SINGLE_BANK_MAX_ROWS,
    FUSED_H64_SPLITS,
    forward_dual_bank,
    forward_dual_bank_prims_ts,
    forward_dual_bank_trtllm,
    forward_split_decode,
    fused_h64_decode_applies,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsa.prims_ts import (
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
from sglang.srt.utils.device import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")


def _prims_ts_available() -> bool:
    if is_hip() or not torch.cuda.is_available():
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
_requires_sm100 = unittest.skipUnless(
    not is_hip()
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() in ((10, 0), (10, 3)),
    "Requires SM100/SM103 GPU",
)


class _LoopBackend(DeepseekSparseAttnBackend):
    def __init__(self, device):
        self.device = device
        self.device_capability = torch.cuda.get_device_capability()
        self.device_sm_major = self.device_capability[0]
        self._loop_window_offsets = {}
        self.physical_page_size, self.kv_cache_dim = 64, 576
        self.dsa_kv_cache_store_fp8 = self.kv_fp8_cast_on_write = False
        self.loop_fused_fp8_decode = self.loop_fused_h64_decode = False
        self._trtllm_fused_q = False
        self._prims_ts = PrimsTSSparseMLA(self.device)


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA GPU")
class TestGlmLoopAttention(CustomTestCase):
    def setUp(self):
        torch.manual_seed(42)
        d = self.device = torch.device("cuda")
        self.backend = _LoopBackend(d)
        self.kv = [
            torch.randn(4608, 1, 576, device=d, dtype=torch.bfloat16) for _ in range(2)
        ]
        self._use_full_layout()
        self.layer = NS(
            layer_id=1, loop_prefix_layer_id=0, loop_window=128, loop_current_bank=None
        )
        self.table = torch.arange(1, 4601, device=d).reshape(2, 2300)
        self.backend.req_to_token_pool = NS(req_to_token=self.table)
        self.workspace = torch.zeros(256 << 20, dtype=torch.uint8, device=d)

    def _use_full_layout(self):
        r = NS(
            read=lambda i: NS(key=lambda: self.kv[min(i, 1)]), plays=lambda *_: False
        )
        self.backend.token_to_kv_pool = NS(layer_router=r)

    def _use_window_pool(self, positions, owners):
        d, cur = self.device, self.kv[1]
        w_ids = sorted(
            {
                int(t)
                for p, o in zip(positions, owners)
                for t in self.table[o, max(0, p - 127) : p + 1].tolist()
            }
        )
        full_ids = torch.tensor(w_ids, device=d)
        w_kv = torch.randn(cur.shape, device=d).to(cur.dtype)
        swa_ids = torch.randperm(cur.shape[0] - 1, device=d)[: len(w_ids)] + 1
        w_kv.view(torch.uint8)[swa_ids] = cur.view(torch.uint8)[full_ids]
        tbl = torch.zeros(cur.shape[0] + 1, dtype=torch.int64, device=d)
        tbl[-1], tbl[full_ids], banks = -1, swa_ids, [self.kv[0], w_kv]
        plays = lambda lid, role: (
            lid == self.layer.layer_id and role == IdSpaceKind.SLIDING_WINDOW
        )
        r = NS(read=lambda i: NS(key=lambda: banks[i]), plays=plays)
        self.backend.token_to_kv_pool = NS(
            layer_router=r, translate_loc_from_full_to_swa=lambda ids: tbl[ids]
        )

    def _inputs(self, mode, num_heads=64):
        d = self.device
        if mode.is_decode():
            pos, own, reqs, lens = [0, 130, 2100], [0, 1, 0], [0, 1, 0], None
        elif mode.is_target_verify():
            pos, own, reqs, lens = (
                [128, 129, 130, 2100, 2101, 2102],
                [0] * 3 + [1] * 3,
                [0, 1],
                None,
            )
        else:
            pos, own, reqs, lens = (
                [128, 129, 130, 2100, 2101],
                [0] * 3 + [1] * 2,
                [0, 1],
                [3, 2],
            )
        n = len(pos)
        ext_t = torch.tensor(lens, device=d) if lens else None
        loc = torch.ones(n, device=d, dtype=torch.int64)
        batch = NS(
            forward_mode=mode,
            positions=torch.tensor(pos, device=d),
            req_pool_indices=torch.tensor(reqs, device=d),
            out_cache_loc=loc,
            spec_info=NS(draft_token_num=3),
            extend_seq_lens_cpu=lens,
            extend_seq_lens=ext_t,
            attn_cp_metadata=None,
        )
        q = torch.randn(n + 1, num_heads, 576, device=d, dtype=torch.bfloat16)
        pfx = torch.full((n + 1, 2048), -1, device=d, dtype=torch.int32)
        for i, (p, o) in enumerate(zip(pos, own)):
            sel = torch.randperm(p + 1, device=d)[:2048]
            pfx[i, : sel.numel()] = self.table[o, sel].int()
        pfx[-1].fill_(0)
        return batch, q, pfx, pos, own

    def _reference(self, query, prefix, positions, owners):
        out = torch.zeros_like(query[..., :512])
        for i, (p, o) in enumerate(zip(positions, owners)):
            sel = prefix[i][prefix[i] >= 0].long()
            win = self.table[o, max(0, p - 127) : p + 1]
            keys = torch.cat((self.kv[0][sel, 0], self.kv[1][win, 0])).float()
            out[i] = (query[i].float() @ keys.T * 256**-0.5).softmax(-1) @ keys[:, :512]
        return out

    def _run_route(self, route, batch, query, prefix, positions):
        lens = torch.tensor(
            [p + 1 for p in positions] + [1], dtype=torch.int32, device=self.device
        )
        b, lyr, sc = self.backend, self.layer, 256**-0.5
        lyr.tp_q_head_num, lyr.v_head_dim = query.shape[1], 512
        if route == "triton":
            return self._run_triton(batch, query, prefix)
        if route == "flashmla_sparse":
            b.forward_metadata = NS(
                dsa_cache_seqlens_int32=(prefix >= 0).sum(-1, dtype=torch.int32)
            )
            return forward_dual_bank(
                b,
                layer=lyr,
                forward_batch=batch,
                q_all=query,
                prefix_slots=prefix,
                sm_scale=sc,
                v_head_dim=512,
            )
        if route == "trtllm":
            rows, heads, _ = query.shape
            akw = dict(
                workspace_buffer=self.workspace,
                qk_nope_head_dim=192,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                max_seq_len=self.table.shape[1],
                bmm1_scale=sc,
                backend="trtllm-gen",
            )
            return forward_dual_bank_trtllm(
                b,
                layer=lyr,
                forward_batch=batch,
                query=query.view(rows, 1, heads, 576),
                prefix_slots=prefix,
                prefix_lens=lens,
                attention_kwargs=akw,
            ).view(rows, heads, 512)
        if route == "prims_ts":
            return forward_dual_bank_prims_ts(
                b,
                layer=lyr,
                forward_batch=batch,
                query=query,
                prefix_slots=prefix,
                prefix_lens=lens,
                sm_scale=sc,
            )
        return forward_split_decode(
            b,
            layer=lyr,
            forward_batch=batch,
            q=query[..., :512].contiguous(),
            q_rope=query[..., 512:].contiguous(),
            prefix_slots=prefix,
            sm_scale=sc,
        )

    def _run_triton(self, batch, query, prefix):
        self.layer.tp_q_head_num = query.shape[1]
        self.layer.v_head_dim = 512
        return dsa_loop_hip.forward_dual_bank_triton(
            self.backend,
            layer=self.layer,
            forward_batch=batch,
            q_nope=query[..., :512],
            q_rope=query[..., 512:],
            prefix_slots=prefix,
            sm_scale=256**-0.5,
        )

    def _use_triton_backend(self):
        self.backend.loop_split_decode_workspace = SparseDecodeWorkspace()
        self.backend._triton_sparse_mla_workspaces = {}
        self.backend.loop_split_decode_workspace.reserve(
            entries=dsa_loop.split_decode_workspace_entries(64),
            d_v=512,
            device=self.device,
        )

    @unittest.skipUnless(is_hip(), "ROCm dual-bank backend validation")
    def test_rocm_dual_bank_requires_triton(self):
        dsa_loop.check_dual_bank_supported(
            layer=self.layer, dsa_impl="triton", fused_topk_is_ragged=False
        )
        with self.assertRaisesRegex(NotImplementedError, "triton.*tilelang"):
            dsa_loop.check_dual_bank_supported(
                layer=self.layer, dsa_impl="tilelang", fused_topk_is_ragged=False
            )

    @unittest.skipUnless(is_hip(), "the triton dual-bank route serves ROCm")
    def test_triton_two_banks_equal_one_softmax(self):
        """The ROCm triton route reads both banks in one softmax for every
        forward mode and local head count, on the fused split-K (few rows) and on
        the per-bank split-K with an LSE merge (more rows), and zeroes the padding
        row."""
        self._use_triton_backend()
        for fused_max_rows in (dsa_loop_hip.TRITON_DUAL_BANK_FUSED_MAX_ROWS, 0):
            for num_heads in (8, 16, 32, 64):
                for mode in (
                    ForwardMode.DECODE,
                    ForwardMode.EXTEND,
                    ForwardMode.TARGET_VERIFY,
                ):
                    with (
                        self.subTest(
                            mode=mode,
                            num_heads=num_heads,
                            fused_max_rows=fused_max_rows,
                        ),
                        mock.patch.object(
                            dsa_loop_hip,
                            "TRITON_DUAL_BANK_FUSED_MAX_ROWS",
                            fused_max_rows,
                        ),
                    ):
                        batch, query, prefix, positions, owners = self._inputs(
                            mode, num_heads
                        )
                        actual = self._run_triton(batch, query, prefix)
                        expected = self._reference(query, prefix, positions, owners)
                        torch.testing.assert_close(
                            actual, expected, atol=0.008, rtol=0.02
                        )
                        self.assertEqual(actual[-1].count_nonzero().item(), 0)

    @unittest.skipUnless(is_hip(), "the triton dual-bank route serves ROCm")
    def test_triton_two_banks_read_a_raw_fp8_cache(self):
        """Both banks of a raw fp8_e4m3 cache (576-wide rows, no scales), as ROCm
        stores them. The fused split-K upcasts the keys and keeps the bf16 query, so
        it matches the reference on the same fp8 values as closely as bf16 does. The
        per-bank split-K runs fp8 dots, as the regular slots do, and the query
        rounding bounds its error."""
        self._use_triton_backend()
        bf16_kv = self.kv
        fp8_kv = [kv.to(torch.float8_e4m3fn) for kv in bf16_kv]
        for fused_max_rows in (dsa_loop_hip.TRITON_DUAL_BANK_FUSED_MAX_ROWS, 0):
            for num_heads in (8, 64):
                for mode in (ForwardMode.DECODE, ForwardMode.EXTEND):
                    with (
                        self.subTest(
                            mode=mode,
                            num_heads=num_heads,
                            fused_max_rows=fused_max_rows,
                        ),
                        mock.patch.object(
                            dsa_loop_hip,
                            "TRITON_DUAL_BANK_FUSED_MAX_ROWS",
                            fused_max_rows,
                        ),
                    ):
                        batch, query, prefix, positions, owners = self._inputs(
                            mode, num_heads
                        )
                        self.kv = fp8_kv
                        actual = self._run_triton(batch, query, prefix)
                        self.kv = [kv.bfloat16() for kv in fp8_kv]
                        expected = self._reference(query, prefix, positions, owners)
                        self.kv = bf16_kv
                        self.assertEqual(actual[-1].count_nonzero().item(), 0)
                        # at 64 heads ROCm runs the per-bank split-K up to 8 rows too
                        if fused_max_rows and num_heads < 64:
                            torch.testing.assert_close(
                                actual, expected, atol=0.008, rtol=0.02
                            )
                        else:
                            error = (actual - expected)[:-1].float().norm()
                            scale = expected[:-1].float().norm()
                            self.assertLess((error / scale).item(), 0.06)

    @unittest.skipUnless(is_hip(), "the triton dual-bank route serves ROCm")
    def test_triton_decode_graph_replay_reads_new_queries_and_positions(self):
        """A captured step replays new queries and positions on both routes; the
        fused route keeps the workspace reserved before capture."""
        for fused_max_rows in (dsa_loop_hip.TRITON_DUAL_BANK_FUSED_MAX_ROWS, 0):
            with (
                self.subTest(fused_max_rows=fused_max_rows),
                mock.patch.object(
                    dsa_loop_hip, "TRITON_DUAL_BANK_FUSED_MAX_ROWS", fused_max_rows
                ),
            ):
                self._use_triton_backend()
                reserved = self.backend.loop_split_decode_workspace.acc.data_ptr()
                batch, query, prefix, positions, owners = self._inputs(
                    ForwardMode.DECODE, 8
                )
                self._run_triton(batch, query, prefix)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = self._run_triton(batch, query, prefix)
                self.assertEqual(
                    self.backend.loop_split_decode_workspace.acc.data_ptr(), reserved
                )
                query.copy_(torch.randn_like(query))
                positions[1] -= 1
                batch.positions[1] -= 1
                prefix[1, prefix[1] == self.table[owners[1], positions[1] + 1]] = -1
                graph.replay()
                expected = self._reference(query, prefix, positions, owners)
                torch.testing.assert_close(output, expected, atol=0.008, rtol=0.02)

    def test_window_pool_and_dense_parity_across_routes(self):
        b = self.backend
        b.dsa_index_kpool, b.hisparse_coordinator, b.attn_dcp_size = 1, None, 1
        b.loop_split_decode_workspace = SparseDecodeWorkspace()
        modes = (ForwardMode.DECODE, ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY)
        route = "triton" if is_hip() else "flashmla_sparse"
        cases = [(route, torch.bfloat16, m) for m in modes]
        if is_hip():
            self._use_triton_backend()
        elif torch.cuda.get_device_capability()[0] == 10:
            cases += [("trtllm", torch.float8_e4m3fn, m) for m in modes]
            cases += [
                ("split_decode", torch.float8_e4m3fn, m)
                for m in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY)
            ]
        if _HAS_PRIMS_TS:
            cases += [("prims_ts", torch.float8_e4m3fn, m) for m in modes]
        bf16_kv = self.kv
        for route, dt, mode in cases:
            with self.subTest(route=route, mode=mode):
                self.kv = [kv.to(dt) for kv in bf16_kv]
                self._use_full_layout()
                batch, q, pfx, pos, own = self._inputs(mode, 64)
                q_in = q.to(dt) if route in ("trtllm", "prims_ts") else q
                full = self._run_route(route, batch, q_in, pfx, pos).clone()
                ref = self._reference(q_in.float(), pfx, pos, own)
                torch.testing.assert_close(full.float(), ref, atol=0.06, rtol=0.05)
                self.assertEqual(full[-1].count_nonzero().item(), 0)
                self._use_window_pool(pos, own)
                torch.testing.assert_close(
                    self._run_route(route, batch, q_in, pfx, pos), full, atol=0, rtol=0
                )
        self.kv = bf16_kv

    @_requires_sm100
    def test_backend_trtllm_entry_and_fused_merge_mrope(self):
        from sglang.kernels.ops.attention.merge_state import merge_attn_banks
        from sglang.srt.layers.attention.merge_state import merge_state

        d, b, lyr = self.device, self.backend, self.layer
        self.kv = [kv.to(torch.float8_e4m3fn) for kv in self.kv]
        batch, q, pfx, pos, own = self._inputs(ForwardMode.TARGET_VERIFY, 64)
        rows, heads, _ = q.shape
        lens = torch.tensor([p + 1 for p in pos] + [1], dtype=torch.int32, device=d)
        b.dsa_index_kpool, b.hisparse_coordinator, b.attn_dcp_size = 1, None, 1
        b.dsa_shards_index_k, b.use_fused_topk = False, True
        b.kv_cache_dtype, b.dsa_topk_backend = (
            self.kv[0].dtype,
            DSATopKBackend.SGL_KERNEL,
        )
        b.kv_lora_rank, b.qk_nope_head_dim, b.qk_rope_head_dim, b.num_dcp_q_heads = (
            512,
            192,
            64,
            heads,
        )
        b.workspace_buffer = self.workspace
        b._multi_ctas_kv_counter_buffer = make_persistent_multi_ctas_kv_counter_buffer(
            d, heads, max_batch_size=rows
        )
        b.forward_metadata = NS(
            cache_seqlens_int32=lens, max_seq_len_k=self.table.shape[1]
        )
        lyr.tp_q_head_num, lyr.v_head_dim, lyr.head_dim = heads, 512, 576
        lyr.scaling, lyr.k_scale_float, lyr.loop_split_decode = 256**-0.5, 1.0, False
        zk = torch.zeros(rows, 1, 512, device=d, dtype=q.dtype)
        zkr = torch.zeros(rows, 1, 64, device=d, dtype=q.dtype)
        actual = b._forward_trtllm(
            q[..., :512].contiguous(),
            zk,
            None,
            lyr,
            batch,
            lens,
            save_kv_cache=False,
            q_rope=q[..., 512:].contiguous(),
            k_rope=zkr,
            topk_indices=pfx,
            is_prefill=False,
        ).view(rows, heads, 512)
        expected = self._reference(q.to(torch.float8_e4m3fn).float(), pfx, pos, own)
        torch.testing.assert_close(actual.float(), expected, atol=0.06, rtol=0.05)

        outs = [torch.randn(17, 8, 512, device=d).bfloat16() for _ in range(2)]
        lses = [torch.randn(17, 8, device=d) * 4 + 8 for _ in range(2)]
        valid, sc = torch.rand(17, device=d) > 0.2, math.log(2.0)
        ref_m, _ = merge_state(
            outs[0], (lses[0] * sc).contiguous(), outs[1], (lses[1] * sc).contiguous()
        )
        ref_m = torch.where(valid.reshape(-1, 1, 1), ref_m, 0)
        got_m = merge_attn_banks(
            outs[0], lses[0], outs[1], lses[1], lse_scale=sc, valid_rows=valid
        )
        self.assertTrue(torch.equal(got_m.view(torch.int16), ref_m.view(torch.int16)))

        rope = MRotaryEmbedding(
            64,
            64,
            4096,
            1000000,
            False,
            torch.bfloat16,
            mrope_section=[8, 12, 12],
            mrope_interleaved=True,
            mrope_interleaved_glm=True,
        ).to(d)
        pos3 = torch.randint(0, 4096, (3, 17), device=d)
        q_raw = torch.randn(17, 8, 256, device=d).bfloat16()
        lat = torch.randn(17, 2624, device=d).bfloat16()
        q_rot, k_rot = rope(
            pos3, q_raw[..., 192:].clone(), lat[:, 2560:].unsqueeze(1).clone()
        )
        padded = torch.zeros(17, 64, 576, device=d).bfloat16()
        k_into = rope.forward_into(
            pos3,
            q_raw[..., 192:].clone(),
            lat[:, 2560:].unsqueeze(1).clone(),
            padded[:, :8, 512:],
        )
        self.assertTrue(
            torch.equal(padded[:, :8, 512:], q_rot) and torch.equal(k_into, k_rot)
        )
        self.assertTrue(
            torch.equal(rope.forward_single_triton(pos3, q_raw[..., 192:]), q_rot)
        )


@unittest.skipUnless(
    not is_hip()
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() in ((10, 0), (10, 3)),
    "Fused 64-head FP8 decode requires SM100/SM103",
)
class TestGlmLoopFp8DualBankDecodeH64(CustomTestCase):
    def test_parity_masked_rows_and_cuda_graph_replay(self):
        gen, sc, fp8 = (
            torch.Generator(device="cuda").manual_seed(901),
            576**-0.5,
            torch.float8_e4m3fn,
        )
        r_fp8 = lambda *sh: (torch.randn(*sh, generator=gen, device="cuda") * 0.5).to(
            fp8
        )
        for rows, splits, dual in ((4, 8, True), (64, 2, True), (128, 1, False)):
            with self.subTest(rows=rows, dual=dual):
                kv_a, q = r_fp8(4096, 576), r_fp8(rows, 64, 576)
                idx_a = torch.stack(
                    [
                        torch.randperm(4032, generator=gen, device="cuda")[:2048]
                        for _ in range(rows)
                    ]
                ).to(torch.int32)
                idx_a[:, ::7] = -1
                kv_b = r_fp8(4096, 576) if dual else None
                idx_b = (
                    (
                        torch.arange(4032 - rows, 4032, device="cuda")[:, None]
                        + torch.arange(-127, 1, device="cuda")[None, :]
                    ).to(torch.int32)
                    if dual
                    else None
                )
                valid = torch.ones(rows, dtype=torch.bool, device="cuda")
                valid[rows // 2], idx_a[rows // 2] = False, 0
                if dual:
                    idx_b[rows // 2] = 0

                def _ref():
                    outs, banks = (
                        [],
                        [(kv_a, idx_a)] + ([(kv_b, idx_b)] if dual else []),
                    )
                    for r in range(rows):
                        if not bool(valid[r]):
                            outs.append(torch.zeros((64, 512), device="cuda"))
                            continue
                        k = torch.cat(
                            [
                                kv[idx[r].clamp(min=0).long()].float()
                                for kv, idx in banks
                            ]
                        )
                        m = torch.cat([idx[r] >= 0 for _, idx in banks])
                        outs.append(
                            torch.softmax(
                                (q[r].float() @ k.T * sc).masked_fill(
                                    ~m[None, :], float("-inf")
                                ),
                                dim=-1,
                            )
                            @ k[:, :512]
                        )
                    return torch.stack(outs)

                run = lambda: sparse_mla_dual_bank_decode_fp8_h64(
                    q=q,
                    kv_a=kv_a,
                    idx_a=idx_a,
                    kv_b=kv_b,
                    idx_b=idx_b,
                    valid_rows=valid,
                    sm_scale=sc,
                    splits=splits,
                    tile_keys=128,
                    stages=2,
                )
                rel_err = lambda a, b: (
                    (
                        (a.float() - b).flatten(1).norm(dim=1)
                        / b.flatten(1).norm(dim=1).clamp(min=1e-6)
                    )
                    .max()
                    .item()
                )
                out = run()
                self.assertLess(rel_err(out, _ref()), 0.06)
                self.assertTrue((out[rows // 2] == 0).all())
                if rows == 64:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        cg_out = run()
                    q.copy_(r_fp8(rows, 64, 576))
                    g.replay()
                    torch.cuda.synchronize()
                    self.assertLess(rel_err(cg_out, _ref()), 0.06)

        b = NS(
            loop_fused_h64_decode=True,
            dsa_index_kpool=1,
            attn_dcp_size=1,
            device_sm_major=10,
            kv_cache_dtype=fp8,
            kv_cache_dim=576,
        )
        fb = NS(forward_mode=ForwardMode.TARGET_VERIFY)
        s_lyr = NS(
            loop_split_decode=True,
            tp_q_head_num=64,
            v_head_dim=512,
            loop_prefix_layer_id=None,
        )
        d_lyr = NS(
            loop_split_decode=True,
            tp_q_head_num=64,
            v_head_dim=512,
            loop_prefix_layer_id=0,
        )
        self.assertTrue(
            fused_h64_decode_applies(
                b,
                layer=s_lyr,
                forward_batch=fb,
                rows=FUSED_H64_SINGLE_BANK_MAX_ROWS,
                k_scale=1.0,
            )
        )
        self.assertFalse(
            fused_h64_decode_applies(
                b,
                layer=d_lyr,
                forward_batch=fb,
                rows=FUSED_H64_SPLITS[-1][0] + 1,
                k_scale=1.0,
            )
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
