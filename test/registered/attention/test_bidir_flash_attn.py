"""Numerical parity tests for FlashAttention (FA3/FA4) block-bidirectional extend."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.bidir_flash_attn import (
    forward_bidir_flash_extend,
    plan_bidir_flash_extend,
)
from sglang.srt.layers.attention.flashattention_backend import _load_fa4_kernels
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")

_SM_MAJOR = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0


def _load_varlen():
    if _SM_MAJOR >= 10:
        fn, _, _ = _load_fa4_kernels(torch.cuda.get_device_capability())
        return fn, 4
    from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_varlen_func

    return flash_attn_varlen_func, 3


def _eager_reference(
    q_ext, k_pool, v_pool, req_to_token, prefix_lens, extend_lens, boundaries
):
    h_q, h_kv, d = q_ext.shape[1], k_pool.shape[1], q_ext.shape[2]
    outs = []
    off = 0
    for i, ((P, E), P0, ext) in enumerate(zip(boundaries, prefix_lens, extend_lens)):
        L = P0 + ext
        slots = req_to_token[i, :L]
        k = k_pool[slots].repeat_interleave(h_q // h_kv, dim=1)
        v = v_pool[slots].repeat_interleave(h_q // h_kv, dim=1)
        q_i = q_ext[off : off + ext]
        q_abs = torch.arange(P0, L, device=q_ext.device)[:, None]
        k_abs = torch.arange(L, device=q_ext.device)[None, :]
        mask = (k_abs <= q_abs) | (
            (P >= 0) & ((k_abs < P) | ((q_abs >= P) & (k_abs < E)))
        )
        scores = torch.einsum("qhd,khd->qhk", q_i.float(), k.float()) * (d**-0.5)
        scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
        outs.append(torch.einsum("qhk,khd->qhd", F.softmax(scores, dim=-1), v.float()))
        off += ext
    return torch.cat(outs, dim=0)


@unittest.skipUnless(_SM_MAJOR >= 9, "FA3/FA4 requires SM90 or newer")
class TestBidirFlashAttn(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def _run_case(
        self,
        *,
        h_q,
        h_kv,
        d,
        prefix_lens,
        extend_lens,
        boundaries,
        group_ids,
        shared_prefix_groups=None,
        non_identity_v2p=False,
    ):
        torch.manual_seed(0)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        fa_varlen, ver = _load_varlen()

        n_reqs = len(boundaries)
        max_seq = max(p + e for p, e in zip(prefix_lens, extend_lens))
        req_to_token = torch.zeros((n_reqs, max_seq), dtype=torch.int32, device=device)

        # Allocate KV pool slots; requests in the same shared_prefix_groups entry
        # physically share the exact same prefix slot indices.
        next_slot = 0
        shared_slots: dict[int, torch.Tensor] = {}
        for i, (P0, ext) in enumerate(zip(prefix_lens, extend_lens)):
            sg = shared_prefix_groups[i] if shared_prefix_groups is not None else None
            if sg is not None and P0 > 0:
                if sg not in shared_slots:
                    shared_slots[sg] = torch.arange(
                        next_slot, next_slot + P0, dtype=torch.int32, device=device
                    )
                    next_slot += P0
                req_to_token[i, :P0] = shared_slots[sg]
            elif P0 > 0:
                req_to_token[i, :P0] = torch.arange(
                    next_slot, next_slot + P0, dtype=torch.int32, device=device
                )
                next_slot += P0
            req_to_token[i, P0 : P0 + ext] = torch.arange(
                next_slot, next_slot + ext, dtype=torch.int32, device=device
            )
            next_slot += ext

        k_pool = torch.randn((next_slot, h_kv, d), dtype=dtype, device=device) * 0.2
        v_pool = torch.randn((next_slot, h_kv, d), dtype=dtype, device=device) * 0.2
        total_ext = sum(extend_lens)
        q_ext = torch.randn((total_ext, h_q, d), dtype=dtype, device=device) * 0.2
        k_ext = torch.empty((total_ext, h_kv, d), dtype=dtype, device=device)
        v_ext = torch.empty((total_ext, h_kv, d), dtype=dtype, device=device)
        off = 0
        for i, (P0, ext) in enumerate(zip(prefix_lens, extend_lens)):
            slots = req_to_token[i, P0 : P0 + ext]
            k_ext[off : off + ext] = k_pool[slots]
            v_ext[off : off + ext] = v_pool[slots]
            off += ext

        read_source = None
        k_kv_pool, v_kv_pool = k_pool, v_pool
        if non_identity_v2p:
            from sglang.srt.mem_cache.kv.alloc.runner_ids import ReadTable

            v2p = torch.randperm(next_slot, dtype=torch.int64, device=device)
            k_kv_pool = torch.empty_like(k_pool)
            v_kv_pool = torch.empty_like(v_pool)
            k_kv_pool[v2p] = k_pool
            v_kv_pool[v2p] = v_pool
            read_source = ReadTable(
                ids=req_to_token,
                row_ids=torch.arange(n_reqs, dtype=torch.int64, device=device),
                row_stride=req_to_token.stride(0),
                entry_page_size=1,
                is_translated=True,
                v2p=v2p,
            )

        plan = plan_bidir_flash_extend(
            bidir_blocks=boundaries,
            extend_prefix_lens_cpu=prefix_lens,
            extend_seq_lens_cpu=extend_lens,
            bidir_state_group_ids=group_ids,
            req_pool_indices=list(range(n_reqs)),
            req_to_token=req_to_token,
            device=device,
            read_source=read_source,
        )
        layer = SimpleNamespace(
            tp_q_head_num=h_q,
            tp_k_head_num=h_kv,
            tp_v_head_num=h_kv,
            head_dim=d,
            v_head_dim=d,
            scaling=d**-0.5,
            logit_cap=0.0,
            pack_gqa=None,
            k_scale=None,
            v_scale=None,
        )
        out = forward_bidir_flash_extend(
            plan=plan,
            q=q_ext.view(-1, h_q * d),
            k=k_ext.view(-1, h_kv * d),
            v=v_ext.view(-1, h_kv * d),
            key_cache=k_kv_pool,
            value_cache=v_kv_pool,
            layer=layer,
            flash_attn_varlen_func=fa_varlen,
            ver=ver,
            fa4_casts_fp8_kv=False,
        ).view(-1, h_q, d)
        ref = _eager_reference(
            q_ext, k_pool, v_pool, req_to_token, prefix_lens, extend_lens, boundaries
        )
        torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)
        return plan

    def test_mixed_batch_matches_eager_reference(self):
        # Causal, empty state, shared state A (2 questions), shared state B (2 questions),
        # hybrid partial-state tail (0 < P0 < P), fresh state+question, and retracted tail (L > E).
        for h_q, h_kv, d in ((8, 2, 128), (16, 4, 256)):
            with self.subTest(h_q=h_q, h_kv=h_kv, d=d):
                plan = self._run_case(
                    h_q=h_q,
                    h_kv=h_kv,
                    d=d,
                    prefix_lens=[32, 0, 128, 128, 96, 96, 64, 0, 40],
                    extend_lens=[48, 80, 24, 30, 18, 22, 60, 150, 90],
                    boundaries=[
                        (-1, -1),
                        (0, 80),
                        (128, 152),
                        (128, 158),
                        (96, 114),
                        (96, 118),
                        (90, 124),
                        (110, 150),
                        (80, 110),
                    ],
                    group_ids=[-1, -1, 0, 0, 1, 1, 2, 3, 4],
                    shared_prefix_groups=[None, None, 0, 0, 1, 1, None, None, None],
                )
                # Shared states A (128) and B (96) each appear once in q_group_kv_slots,
                # plus the 3 unshared groups (90 + 110 + 80).
                self.assertEqual(
                    plan.q_group_kv_slots.numel(), 128 + 96 + 90 + 110 + 80
                )

    def test_pure_fresh_state_and_pure_shared_questions_fast_paths(self):
        plan_state = self._run_case(
            h_q=16,
            h_kv=4,
            d=256,
            prefix_lens=[0, 0],
            extend_lens=[512, 1088],
            boundaries=[(512, 512), (1088, 1088)],
            group_ids=[-1, -1],
        )
        self.assertTrue(plan_state.fresh_is_identity)

        # 8 questions sharing one 2048-token cached state block.
        n_q = 8
        q_lens = [20 + 3 * i for i in range(n_q)]
        plan_q = self._run_case(
            h_q=16,
            h_kv=4,
            d=256,
            prefix_lens=[2048] * n_q,
            extend_lens=q_lens,
            boundaries=[(2048, 2048 + ql) for ql in q_lens],
            group_ids=[0] * n_q,
            shared_prefix_groups=[0] * n_q,
        )
        self.assertTrue(plan_q.q_is_identity)
        self.assertEqual(plan_q.q_group_kv_slots.numel(), 2048)

    def test_non_identity_unified_memory_v2p_mapping(self):
        # Simulates --enable-unified-memory after page moves: virtual IDs in
        # req_to_token map through a non-identity v2p table to physical KV pages.
        plan = self._run_case(
            h_q=16,
            h_kv=4,
            d=256,
            prefix_lens=[64, 128, 128, 48, 32],
            extend_lens=[16, 20, 28, 42, 16],
            boundaries=[(-1, -1), (128, 148), (128, 156), (90, 90), (20, 32)],
            group_ids=[-1, 0, 0, -1, -1],
            shared_prefix_groups=[None, 0, 0, None, None],
            non_identity_v2p=True,
        )
        self.assertEqual(plan.q_group_kv_slots.numel(), 128)

    def test_kv_gather_workspace_matches_direct_and_reuses_gpu_buffers(self):
        from sglang.srt.layers.attention.bidir_flash_attn import (
            BidirKvGatherWorkspace,
        )

        torch.manual_seed(17)
        state_len, q_len, num_q = 256, 24, 8
        h_q, h_kv, d = 16, 2, 128
        key_cache = torch.randn(512, h_kv, d, device="cuda", dtype=torch.bfloat16)
        val_cache = torch.randn(512, h_kv, d, device="cuda", dtype=torch.bfloat16)
        perm = torch.randperm(512, device="cuda", dtype=torch.int32)[:state_len]
        req_to_token = torch.zeros(
            (num_q, state_len + q_len), device="cuda", dtype=torch.int32
        )
        req_to_token[:, :state_len] = perm.unsqueeze(0)
        plan = plan_bidir_flash_extend(
            bidir_blocks=[(state_len, state_len + q_len)] * num_q,
            extend_prefix_lens_cpu=[state_len] * num_q,
            extend_seq_lens_cpu=[q_len] * num_q,
            bidir_state_group_ids=[0] * num_q,
            req_pool_indices=list(range(num_q)),
            req_to_token=req_to_token,
            device=torch.device("cuda"),
        )
        layer = SimpleNamespace(
            head_dim=d,
            qk_head_dim=d,
            v_head_dim=d,
            tp_q_head_num=h_q,
            tp_k_head_num=h_kv,
            tp_v_head_num=h_kv,
            scaling=d**-0.5,
            logit_cap=0.0,
            pack_gqa=None,
            k_scale=None,
            v_scale=None,
        )
        fa_fn, fa_ver = _load_varlen()
        q = torch.randn(num_q * q_len, h_q * d, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(num_q * q_len, h_kv * d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(num_q * q_len, h_kv * d, device="cuda", dtype=torch.bfloat16)
        ws = BidirKvGatherWorkspace()
        out_direct = forward_bidir_flash_extend(
            plan=plan,
            q=q,
            k=k,
            v=v,
            key_cache=key_cache,
            value_cache=val_cache,
            layer=layer,
            flash_attn_varlen_func=fa_fn,
            ver=fa_ver,
        )
        out_ws1 = forward_bidir_flash_extend(
            plan=plan,
            q=q,
            k=k,
            v=v,
            key_cache=key_cache,
            value_cache=val_cache,
            layer=layer,
            flash_attn_varlen_func=fa_fn,
            ver=fa_ver,
            kv_workspace=ws,
        )
        k_ptr, v_ptr = ws._k_buf.data_ptr(), ws._v_buf.data_ptr()
        for _ in range(4):
            out_ws2 = forward_bidir_flash_extend(
                plan=plan,
                q=q,
                k=k,
                v=v,
                key_cache=key_cache,
                value_cache=val_cache,
                layer=layer,
                flash_attn_varlen_func=fa_fn,
                ver=fa_ver,
                kv_workspace=ws,
            )
        torch.cuda.synchronize()
        self.assertEqual(ws._k_buf.data_ptr(), k_ptr)
        self.assertEqual(ws._v_buf.data_ptr(), v_ptr)
        self.assertTrue(torch.equal(out_ws1, out_direct))
        self.assertTrue(torch.equal(out_ws2, out_direct))


if __name__ == "__main__":
    unittest.main(verbosity=3)
