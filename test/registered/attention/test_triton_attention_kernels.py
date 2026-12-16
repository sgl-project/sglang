import itertools
import random
import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.decode_attention import (
    decode_attention_fwd,
    decode_attention_fwd_grouped,
    decode_attention_fwd_normal,
)
from sglang.kernels.ops.attention.extend_attention import (
    _compact_extend_q_tiles_per_head,
    align_window_kv_to_tiles,
    build_unified_kv_indices,
    extend_attention_fwd,
    extend_attention_fwd_unified,
)
from sglang.kernels.ops.attention.prefill_attention import (
    context_attention_fwd,
)
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import get_device, is_hip
from sglang.srt.utils.common import temp_set_env
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.extend_attention import redundant_attention
from sglang.test.test_utils import CustomTestCase, is_in_amd_ci

# Triton attention kernel unit tests (decode, extend, prefill)
register_cuda_ci(est_time=55, stage="base-b", runner_config="1-gpu-large")
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")


def extend_attention_fwd_torch(
    q: torch.Tensor,  # [extend_tokens, H_Q, D]
    k: torch.Tensor,  # [extend_tokens, H_KV, D]
    v: torch.Tensor,  # [extend_tokens, H_KV, D]
    o: torch.Tensor,  # [extend_tokens, H_Q, D]
    k_cache: torch.Tensor,  # [total_tokens, H_KV, D]
    v_cache: torch.Tensor,  # [total_tokens, H_KV, D]
    qo_indptr: torch.Tensor,  # [B+1]
    kv_indptr: torch.Tensor,  # [B+1]
    kv_indices: torch.Tensor,  # [prefix_tokens]
    sliding_window_size: int,
):
    B = qo_indptr.size(0) - 1
    _, H_Q, D = q.shape
    _, H_KV, _ = k.shape

    group_size = H_Q // H_KV
    scale = 1.0 / D**0.5

    for i in range(B):
        q_start = int(qo_indptr[i].item())
        q_end = int(qo_indptr[i + 1].item())
        kv_start = int(kv_indptr[i].item())
        kv_end = int(kv_indptr[i + 1].item())

        prefix_indices = kv_indices[kv_start:kv_end]
        k_prefix = k_cache[prefix_indices]  # [prefix_len, H_KV, D]
        v_prefix = v_cache[prefix_indices]  # [prefix_len, H_KV, D]

        k_extend = k[q_start:q_end]  # [extend_len, H_KV, D]
        v_extend = v[q_start:q_end]  # [extend_len, H_KV, D]
        q_extend = q[q_start:q_end]  # [extend_len, H_Q,  D]

        k_full = torch.cat([k_prefix, k_extend], dim=0)  # [total_len, H_KV, D]
        v_full = torch.cat([v_prefix, v_extend], dim=0)  # [total_len, H_KV, D]

        if group_size != 1:
            k_full_hq = k_full.repeat_interleave(
                group_size, dim=1
            )  # [total_len, H_Q, D]
            v_full_hq = v_full.repeat_interleave(
                group_size, dim=1
            )  # [total_len, H_Q, D]
        else:
            k_full_hq = k_full
            v_full_hq = v_full

        prefix_len = k_prefix.size(0)
        extend_len = k_extend.size(0)
        total_len = prefix_len + extend_len

        # causal
        pos_keys = torch.arange(total_len, device=q.device)
        t = prefix_len + torch.arange(extend_len, device=q.device)  # [extend_len]
        causal_mask = pos_keys.unsqueeze(0) <= t.unsqueeze(1)

        # sliding window
        if sliding_window_size is not None and sliding_window_size > 0:
            start = (t - (sliding_window_size)).clamp_min(0)  # [extend_len]
        else:
            start = torch.zeros_like(t)
        window_mask = pos_keys.unsqueeze(0) >= start.unsqueeze(1)

        final_mask = causal_mask & window_mask

        attn_scores = (
            torch.einsum("qhd,khd->qhk", q_extend, k_full_hq) * scale
        )  # [extend_len, H_Q, total_len]
        attn_scores = attn_scores.masked_fill(~final_mask.unsqueeze(1), float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        o[q_start:q_end] = torch.einsum("qhk,khd->qhd", attn_weights, v_full_hq)


def decode_attention_fwd_torch(
    q: torch.Tensor,  # [B, H_Q, D]
    k_buffer: torch.Tensor,  # [total_tokens, H_KV, D]
    v_buffer: torch.Tensor,  # [total_tokens, H_KV, D]
    kv_indptr: torch.Tensor,  # [B+1]
    kv_indices: torch.Tensor,  # [prefix_tokens]
    sm_scale: float,
):
    """
    Torch reference implementation for decode attention with stable softmax.
    Supports both MHA and GQA configurations.
    """
    B = kv_indptr.size(0) - 1
    _, H_Q, D = q.shape
    _, H_KV, _ = k_buffer.shape

    assert H_Q % H_KV == 0, "H_Q must be divisible by H_KV for GQA"
    group_size = H_Q // H_KV

    o_ref = torch.empty((B, H_Q, D), dtype=torch.float32, device=q.device)

    for b in range(B):
        start = int(kv_indptr[b].item())
        end = int(kv_indptr[b + 1].item())
        idx = kv_indices[start:end]

        k_seq = k_buffer.index_select(0, idx)  # [L, H_KV, D]
        v_seq = v_buffer.index_select(0, idx)  # [L, H_KV, D]

        if H_KV != H_Q:
            k_seq = k_seq.repeat_interleave(group_size, dim=1)  # [L, H_Q, D]
            v_seq = v_seq.repeat_interleave(group_size, dim=1)  # [L, H_Q, D]

        q_f32 = q[b].to(torch.float32)  # [H_Q, D]
        k_f32 = k_seq.to(torch.float32)  # [L, H_Q, D]
        v_f32 = v_seq.to(torch.float32)  # [L, H_Q, D]

        # logits: [H_Q, L]
        logits = torch.einsum("hd,lhd->hl", q_f32, k_f32) * float(sm_scale)
        logits = logits - logits.max(dim=-1, keepdim=True).values
        p = torch.softmax(logits, dim=-1)  # [H_Q, L]

        # out: [H_Q, D]
        o_ref[b] = torch.einsum("hl,lhd->hd", p, v_f32)

    return o_ref


class TestTritonAttention(CustomTestCase):
    def _set_all_seeds(self, seed):
        """Set all random seeds for reproducibility."""
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def setUp(self):
        # Set seeds before each test method
        self._set_all_seeds(42)

    def _test_extend_attention_once(self, B, N_CTX, H_Q, H_KV, D):
        dtype = torch.bfloat16
        device = get_device()

        b_seq_len_prefix = torch.randint(
            1, N_CTX // 2, (B,), dtype=torch.int32, device=device
        )
        b_seq_len_extend = torch.randint(
            1, N_CTX // 2, (B,), dtype=torch.int32, device=device
        )
        b_seq_len = b_seq_len_prefix + b_seq_len_extend
        max_len_in_batch = torch.max(b_seq_len, 0)[0].item()

        b_req_idx = torch.arange(B, dtype=torch.int32, device=device)
        b_start_loc = torch.zeros((B,), dtype=torch.int32, device=device)
        b_start_loc[1:] = torch.cumsum(b_seq_len[:-1], 0)
        b_start_loc_extend = torch.zeros((B,), dtype=torch.int32, device=device)
        b_start_loc_extend[1:] = torch.cumsum(b_seq_len_extend[:-1], 0)

        kv_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        kv_indptr[1 : B + 1] = torch.cumsum(b_seq_len_prefix[:B], dim=0)
        kv_indices = torch.zeros(
            (b_seq_len_prefix.sum().item(),), dtype=torch.int32, device=device
        )

        for i in range(B):
            kv_indices[kv_indptr[i] : kv_indptr[i + 1]] = torch.arange(
                b_start_loc[i], b_start_loc[i] + b_seq_len_prefix[i]
            )

        total_token_num = torch.sum(b_seq_len).item()
        extend_token_num = torch.sum(b_seq_len_extend).item()
        k_buffer = torch.empty(
            (total_token_num, H_KV, D), dtype=dtype, device=device
        ).normal_(mean=0.1, std=0.2)
        v_buffer = torch.empty(
            (total_token_num, H_KV, D), dtype=dtype, device=device
        ).normal_(mean=0.1, std=0.2)

        k_extend = torch.empty((extend_token_num, H_KV, D), dtype=dtype, device=device)
        v_extend = torch.empty((extend_token_num, H_KV, D), dtype=dtype, device=device)
        q_extend = torch.empty((extend_token_num, H_Q, D), dtype=dtype, device=device)
        for i in range(B):
            extend_start_in_buffer = b_start_loc[i] + b_seq_len_prefix[i]
            extend_end_in_buffer = b_start_loc[i] + b_seq_len[i]
            extend_start = b_start_loc_extend[i]
            extend_end = b_start_loc_extend[i] + b_seq_len_extend[i]
            k_extend[extend_start:extend_end] = k_buffer[
                extend_start_in_buffer:extend_end_in_buffer
            ]
            v_extend[extend_start:extend_end] = v_buffer[
                extend_start_in_buffer:extend_end_in_buffer
            ]
            q_extend[extend_start:extend_end] = torch.empty(
                (b_seq_len_extend[i], H_Q, D), dtype=dtype, device=device
            ).normal_(mean=0.1, std=0.2)

        o_extend = torch.empty((extend_token_num, H_Q, D), dtype=dtype, device=device)
        o_extend_mask = torch.empty(
            (extend_token_num, H_Q, D), dtype=dtype, device=device
        )
        o_redundant = torch.empty(
            (extend_token_num, H_Q, D), dtype=dtype, device=device
        )

        b_seq_len_extend = b_seq_len - b_seq_len_prefix
        max_len_extend = torch.max(b_seq_len_extend, 0)[0].item()
        qo_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        qo_indptr[1 : B + 1] = torch.cumsum(b_seq_len_extend[:B], dim=0)

        custom_mask = None
        mask_indptr = None

        extend_attention_fwd(
            q_extend,
            k_extend,
            v_extend,
            o_extend,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            custom_mask,
            True,
            mask_indptr,
            max_len_extend,
            1.0,
            1.0,
        )

        b_seq_mask_len = b_seq_len_extend * b_seq_len
        custom_mask = torch.ones(
            (b_seq_mask_len.sum().item(),), dtype=torch.bool, device=device
        )
        mask_indptr = torch.zeros((B + 1,), dtype=torch.int64, device=device)
        mask_indptr[1 : B + 1] = torch.cumsum(b_seq_mask_len[:B], dim=0)
        for i in range(B):
            causal_mask = (
                torch.tril(
                    torch.ones(b_seq_len_extend[i], b_seq_len_extend[i]), diagonal=0
                )
                == 1
            )
            prefix_mask = torch.ones(
                b_seq_len_extend[i], b_seq_len_prefix[i], dtype=torch.bool
            )
            mask_flatten = torch.cat([prefix_mask, causal_mask], dim=1).flatten()
            custom_mask[mask_indptr[i] : mask_indptr[i + 1]] = mask_flatten

        extend_attention_fwd(
            q_extend,
            k_extend,
            v_extend,
            o_extend_mask,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            custom_mask,
            True,
            mask_indptr,
            max_len_extend,
            1.0,
            1.0,
        )

        redundant_attention(
            q_extend,
            o_redundant,
            k_buffer,
            v_buffer,
            b_req_idx,
            b_start_loc,
            b_seq_len,
            b_seq_len_prefix,
            max_len_in_batch,
        )

        self.assertTrue(torch.allclose(o_extend, o_redundant, rtol=1e-2, atol=1e-3))
        self.assertTrue(
            torch.allclose(o_extend_mask, o_redundant, rtol=1e-2, atol=1e-3)
        )

    def test_extend_attention(self):

        # Define the varying parameter values
        # 256 covers the head_dim > 128 block-size branch (tuned on gfx95)
        attention_values = [256, 128, 96, 80, 13]

        # Loop through the values and call the method
        for value in attention_values:
            self._test_extend_attention_once(19, 12331, 12, 4, value)

    def test_extend_attention_block_sizes(self):
        from sglang.kernels.ops.attention import extend_attention as ea

        if not ea._is_hip:
            self.skipTest("HIP-only block-size selection")
        # head_dim <= 256: tuned tile on gfx95, default elsewhere. 64 is gpt-oss,
        # 128 is the llama/qwen family, 256 is gemma -- all measured on MI350X.
        expected = (128, 64, 8) if ea._is_gfx95 else (64, 64, 4)
        for head_dim in (64, 128, 256):
            self.assertEqual(
                ea._get_block_sizes_for_extend_attention(head_dim, head_dim)[3:],
                expected,
            )
        # head_dim > 256 falls back to the default unless the automatic
        # Triton-3.7 gfx950 Lq=576/Lv=512 spill workaround applies.
        self.assertEqual(
            ea._get_block_sizes_for_extend_attention(576, 576)[3:], (64, 64, 4)
        )
        with unittest.mock.patch.object(ea, "_is_triton_ge_37", True):
            expected_spill = (64, 32, 4) if ea._is_gfx95 else (64, 64, 4)
            self.assertEqual(
                ea._get_block_sizes_for_extend_attention(576, 512)[3:],
                expected_spill,
            )
        with unittest.mock.patch.object(ea, "_is_triton_ge_37", False):
            self.assertEqual(
                ea._get_block_sizes_for_extend_attention(576, 512)[3:],
                (64, 64, 4),
            )

    def test_extend_attention_triton37_lq576_n32(self):
        from sglang.kernels.ops.attention import extend_attention as ea

        if not (ea._is_gfx95 and ea._is_triton_ge_37):
            self.skipTest("Triton >=3.7 gfx950-only spill workaround")

        device = get_device()
        dtype = torch.bfloat16
        extend_lens = [32, 23]
        prefix_lens = [64, 96]
        h_q, h_kv, l_q, l_v = 12, 1, 576, 512
        n_ext, n_prefix = sum(extend_lens), sum(prefix_lens)

        q = torch.randn(n_ext, h_q, l_q, dtype=dtype, device=device)
        k = torch.randn(n_ext, h_kv, l_q, dtype=dtype, device=device)
        v = torch.randn(n_ext, h_kv, l_v, dtype=dtype, device=device)
        k_buffer = torch.randn(n_prefix, h_kv, l_q, dtype=dtype, device=device)
        v_buffer = torch.randn(n_prefix, h_kv, l_v, dtype=dtype, device=device)
        qo_indptr = torch.tensor([0, 32, 55], dtype=torch.int32, device=device)
        kv_indptr = torch.tensor([0, 64, 160], dtype=torch.int32, device=device)
        kv_indices = torch.arange(n_prefix, dtype=torch.int64, device=device)
        reference = torch.empty(n_ext, h_q, l_v, dtype=dtype, device=device)
        candidate = torch.empty_like(reference)

        def run(output):
            extend_attention_fwd(
                q,
                k,
                v,
                output,
                k_buffer,
                v_buffer,
                qo_indptr,
                kv_indptr,
                kv_indices,
                None,
                True,
                None,
                max(extend_lens),
                1.0,
                1.0,
                sm_scale=1.0 / (l_q**0.5),
                extend_seq_lens_cpu=extend_lens,
            )

        with unittest.mock.patch.object(ea, "_is_triton_ge_37", False):
            run(reference)
        with unittest.mock.patch.object(ea, "_is_triton_ge_37", True):
            run(candidate)
        torch.testing.assert_close(candidate, reference, atol=2e-2, rtol=1e-2)

    def test_compact_extend_attention_tile_count(self):
        self.assertEqual(
            _compact_extend_q_tiles_per_head(
                batch_size=16,
                max_len_extend=1000,
                total_extend_tokens=1015,
                block_m=64,
                extend_seq_lens_cpu=[1] * 15 + [1000],
            ),
            31,
        )
        self.assertEqual(
            _compact_extend_q_tiles_per_head(
                batch_size=2,
                max_len_extend=4224,
                total_extend_tokens=5376,
                block_m=64,
                extend_seq_lens_cpu=[1152, 4224],
            ),
            84,
        )
        self.assertIsNone(
            _compact_extend_q_tiles_per_head(
                batch_size=4,
                max_len_extend=64,
                total_extend_tokens=256,
                block_m=64,
                extend_seq_lens_cpu=[64, 64, 64, 64],
            )
        )

    def test_extend_attention_compact_grid(self):
        dtype = torch.bfloat16
        device = get_device()
        B, H_Q, H_KV, D = 4, 8, 2, 64

        b_seq_len_prefix = torch.tensor(
            [8, 16, 32, 64], dtype=torch.int32, device=device
        )
        b_seq_len_extend = torch.tensor(
            [1, 7, 13, 129], dtype=torch.int32, device=device
        )
        b_seq_len = b_seq_len_prefix + b_seq_len_extend
        b_start_loc = torch.zeros((B,), dtype=torch.int32, device=device)
        b_start_loc[1:] = torch.cumsum(b_seq_len[:-1], 0)
        b_start_loc_extend = torch.zeros((B,), dtype=torch.int32, device=device)
        b_start_loc_extend[1:] = torch.cumsum(b_seq_len_extend[:-1], 0)

        kv_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        kv_indptr[1 : B + 1] = torch.cumsum(b_seq_len_prefix, dim=0)
        kv_indices = torch.empty(
            (int(b_seq_len_prefix.sum().item()),), dtype=torch.int32, device=device
        )
        for i in range(B):
            kv_indices[int(kv_indptr[i]) : int(kv_indptr[i + 1])] = torch.arange(
                int(b_start_loc[i].item()),
                int(b_start_loc[i].item()) + int(b_seq_len_prefix[i].item()),
                device=device,
            )

        total_token_num = int(b_seq_len.sum().item())
        extend_token_num = int(b_seq_len_extend.sum().item())
        k_buffer = torch.empty(
            (total_token_num, H_KV, D), dtype=dtype, device=device
        ).normal_(mean=0.1, std=0.2)
        v_buffer = torch.empty(
            (total_token_num, H_KV, D), dtype=dtype, device=device
        ).normal_(mean=0.1, std=0.2)
        k_extend = torch.empty((extend_token_num, H_KV, D), dtype=dtype, device=device)
        v_extend = torch.empty((extend_token_num, H_KV, D), dtype=dtype, device=device)
        q_extend = torch.empty((extend_token_num, H_Q, D), dtype=dtype, device=device)
        for i in range(B):
            extend_start_in_buffer = b_start_loc[i] + b_seq_len_prefix[i]
            extend_end_in_buffer = b_start_loc[i] + b_seq_len[i]
            extend_start = b_start_loc_extend[i]
            extend_end = b_start_loc_extend[i] + b_seq_len_extend[i]
            k_extend[extend_start:extend_end] = k_buffer[
                extend_start_in_buffer:extend_end_in_buffer
            ]
            v_extend[extend_start:extend_end] = v_buffer[
                extend_start_in_buffer:extend_end_in_buffer
            ]
            q_extend[extend_start:extend_end] = torch.empty(
                (int(b_seq_len_extend[i].item()), H_Q, D),
                dtype=dtype,
                device=device,
            ).normal_(mean=0.1, std=0.2)

        max_len_extend = int(b_seq_len_extend.max().item())
        qo_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        qo_indptr[1 : B + 1] = torch.cumsum(b_seq_len_extend, dim=0)
        extend_seq_lens_cpu = b_seq_len_extend.cpu().tolist()

        o_legacy = torch.empty_like(q_extend)
        o_compact = torch.empty_like(q_extend)
        for output, use_compact in ((o_legacy, False), (o_compact, True)):
            with temp_set_env(
                allow_sglang=True,
                SGLANG_TRITON_COMPACT_EXTEND_ATTENTION=str(use_compact),
            ):
                extend_attention_fwd(
                    q_extend,
                    k_extend,
                    v_extend,
                    output,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    custom_mask=None,
                    is_causal=True,
                    mask_indptr=None,
                    max_len_extend=max_len_extend,
                    k_scale=1.0,
                    v_scale=1.0,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                )

        self.assertTrue(
            torch.allclose(o_legacy, o_compact, rtol=1e-2, atol=1e-3),
            f"compact grid output differs from legacy grid. "
            f"Max diff: {(o_legacy - o_compact).abs().max()}",
        )

    def _test_extend_attention_sliding_window_once(
        self, B, N_CTX, H_Q, H_KV, D, WINDOW_SIZE
    ):
        dtype = torch.bfloat16
        device = get_device()

        b_seq_len_prefix = torch.randint(
            1, N_CTX // 2, (B,), dtype=torch.int32, device=device
        )
        b_seq_len_extend = torch.randint(
            1, N_CTX // 2, (B,), dtype=torch.int32, device=device
        )
        b_seq_len = b_seq_len_prefix + b_seq_len_extend

        b_start_loc = torch.zeros((B,), dtype=torch.int32, device=device)
        b_start_loc[1:] = torch.cumsum(b_seq_len[:-1], 0)
        b_start_loc_extend = torch.zeros((B,), dtype=torch.int32, device=device)
        b_start_loc_extend[1:] = torch.cumsum(b_seq_len_extend[:-1], 0)

        kv_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        kv_indptr[1 : B + 1] = torch.cumsum(b_seq_len_prefix[:B], dim=0)
        kv_indices = torch.zeros(
            (b_seq_len_prefix.sum().item(),), dtype=torch.int32, device=device
        )

        for i in range(B):
            kv_indices[kv_indptr[i] : kv_indptr[i + 1]] = torch.arange(
                b_start_loc[i], b_start_loc[i] + b_seq_len_prefix[i]
            )

        total_token_num = torch.sum(b_seq_len).item()
        extend_token_num = torch.sum(b_seq_len_extend).item()
        k_buffer = torch.empty(
            (total_token_num, H_KV, D), dtype=dtype, device=device
        ).normal_(mean=0.1, std=0.2)
        v_buffer = torch.empty(
            (total_token_num, H_KV, D), dtype=dtype, device=device
        ).normal_(mean=0.1, std=0.2)

        k_extend = torch.empty((extend_token_num, H_KV, D), dtype=dtype, device=device)
        v_extend = torch.empty((extend_token_num, H_KV, D), dtype=dtype, device=device)
        q_extend = torch.empty((extend_token_num, H_Q, D), dtype=dtype, device=device)
        for i in range(B):
            extend_start_in_buffer = b_start_loc[i] + b_seq_len_prefix[i]
            extend_end_in_buffer = b_start_loc[i] + b_seq_len[i]
            extend_start = b_start_loc_extend[i]
            extend_end = b_start_loc_extend[i] + b_seq_len_extend[i]
            k_extend[extend_start:extend_end] = k_buffer[
                extend_start_in_buffer:extend_end_in_buffer
            ]
            v_extend[extend_start:extend_end] = v_buffer[
                extend_start_in_buffer:extend_end_in_buffer
            ]
            q_extend[extend_start:extend_end] = torch.empty(
                (b_seq_len_extend[i], H_Q, D), dtype=dtype, device=device
            ).normal_(mean=0.1, std=0.2)

        o_extend_triton = torch.empty(
            (extend_token_num, H_Q, D), dtype=dtype, device=device
        )
        o_extend_torch = torch.empty(
            (extend_token_num, H_Q, D), dtype=dtype, device=device
        )

        b_seq_len_extend = b_seq_len - b_seq_len_prefix
        max_len_extend = torch.max(b_seq_len_extend, 0)[0].item()
        qo_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        qo_indptr[1 : B + 1] = torch.cumsum(b_seq_len_extend[:B], dim=0)

        extend_attention_fwd(
            q_extend,
            k_extend,
            v_extend,
            o_extend_triton,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            custom_mask=None,
            is_causal=True,
            mask_indptr=None,
            max_len_extend=max_len_extend,
            k_scale=1.0,
            v_scale=1.0,
            sliding_window_size=WINDOW_SIZE,
        )

        extend_attention_fwd_torch(
            q_extend,
            k_extend,
            v_extend,
            o_extend_torch,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            WINDOW_SIZE,
        )

        self.assertTrue(
            torch.allclose(o_extend_triton, o_extend_torch, rtol=1e-3, atol=1e-3)
        )

    def test_extend_attention_sliding_window(self):
        window_sizes = [-1, 127]
        for window_size in window_sizes:
            self._test_extend_attention_sliding_window_once(
                19, 12331, 64, 8, 128, window_size
            )

    def _test_extend_attention_block_bidirectional_once(
        self, H_Q, H_KV, D, prefix_lens, extend_lens, boundaries
    ):
        dtype = torch.bfloat16
        device = get_device()

        def indptr(lens):
            return torch.cat([lens.new_zeros(1), torch.cumsum(lens, 0)]).int()

        prefix = torch.tensor(prefix_lens, dtype=torch.int32, device=device)
        extend = torch.tensor(extend_lens, dtype=torch.int32, device=device)
        kv_indptr, qo_indptr = indptr(prefix), indptr(extend)
        n_kv, n_ext = int(prefix.sum()), int(extend.sum())
        k_buffer = torch.randn((n_kv, H_KV, D), dtype=dtype, device=device) * 0.2
        v_buffer = torch.randn_like(k_buffer)
        q_extend = torch.randn((n_ext, H_Q, D), dtype=dtype, device=device) * 0.2
        k_extend = torch.randn((n_ext, H_KV, D), dtype=dtype, device=device) * 0.2
        v_extend = torch.randn_like(k_extend)
        o = torch.empty_like(q_extend)
        extend_attention_fwd(
            q_extend=q_extend,
            k_extend=k_extend,
            v_extend=v_extend,
            o_extend=o,
            k_buffer=k_buffer,
            v_buffer=v_buffer,
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            kv_indices=torch.arange(n_kv, dtype=torch.int32, device=device),
            custom_mask=None,
            is_causal=True,
            mask_indptr=None,
            max_len_extend=int(extend.max()),
            k_scale=1.0,
            v_scale=1.0,
            sm_scale=D**-0.5,
            block_boundaries=torch.tensor(boundaries, dtype=torch.int32, device=device),
        )
        for i, (P, E) in enumerate(boundaries):
            P0, L = prefix_lens[i], prefix_lens[i] + extend_lens[i]
            qs = slice(qo_indptr[i], qo_indptr[i + 1])
            ks = slice(kv_indptr[i], kv_indptr[i + 1])
            k = torch.cat([k_buffer[ks], k_extend[qs]]).repeat_interleave(
                H_Q // H_KV, dim=1
            )
            v = torch.cat([v_buffer[ks], v_extend[qs]]).repeat_interleave(
                H_Q // H_KV, dim=1
            )
            q_abs = torch.arange(P0, L, device=device)[:, None]
            k_abs = torch.arange(L, device=device)[None, :]
            mask = (k_abs <= q_abs) | (
                (P >= 0) & ((k_abs < P) | ((q_abs >= P) & (k_abs < E)))
            )
            s = torch.einsum("qhd,khd->qhk", q_extend[qs].float(), k.float())
            s = (s * D**-0.5).masked_fill(~mask[:, None, :], float("-inf"))
            ref = torch.einsum("qhk,khd->qhd", F.softmax(s, dim=-1), v.float())
            torch.testing.assert_close(o[qs].float(), ref, rtol=1e-2, atol=1e-2)

    def test_extend_attention_block_bidirectional(self):
        # Causal, fully bidirectional, state end at or past the cached prefix end,
        # and a retracted request whose question block ends before its outputs (E < L).
        self._test_extend_attention_block_bidirectional_once(
            H_Q=8,
            H_KV=2,
            D=128,
            prefix_lens=[0, 0, 96, 100, 37],
            extend_lens=[150, 200, 70, 90, 131],
            boundaries=[(-1, -1), (0, 200), (96, 166), (130, 190), (90, 140)],
        )
        # Qwen3.5-shaped heads, tile-aligned (1088 = 17 * 64) and unaligned boundaries.
        self._test_extend_attention_block_bidirectional_once(
            H_Q=16,
            H_KV=4,
            D=256,
            prefix_lens=[0, 0, 0, 0],
            extend_lens=[1150, 1157, 3128, 1150],
            boundaries=[(-1, -1), (1088, 1157), (3059, 3128), (1088, 1120)],
        )

    def _test_context_attention_once(self, head_dim, is_causal):
        # Set up a simple test case
        device = get_device()
        num_heads = 4
        seq_lens = [8, 12]
        max_seq_len = max(seq_lens)

        # Create random input tensors
        q = torch.randn(sum(seq_lens), num_heads, head_dim, device=device)
        k = torch.randn(sum(seq_lens), num_heads, head_dim, device=device)
        v = torch.randn(sum(seq_lens), num_heads, head_dim, device=device)
        o = torch.zeros(sum(seq_lens), num_heads, head_dim, device=device)

        # Create b_start_loc and b_seq_len tensors
        b_start_loc = torch.tensor([0, seq_lens[0]], device=device)
        b_seq_len = torch.tensor(seq_lens, device=device)

        context_attention_fwd(
            q, k, v, o, b_start_loc, b_seq_len, max_seq_len, is_causal=is_causal
        )

        cu_seq_lens = [0] * (len(seq_lens) + 1)
        for i, seq_len in enumerate(seq_lens):
            cu_seq_lens[i + 1] = cu_seq_lens[i] + seq_len

        for i in range(len(seq_lens)):
            start, end = cu_seq_lens[i], cu_seq_lens[i + 1]
            o_torch = torch.nn.functional.scaled_dot_product_attention(
                q[start:end].permute(1, 0, 2),
                k[start:end].permute(1, 0, 2),
                v[start:end].permute(1, 0, 2),
                is_causal=is_causal,
            ).permute(1, 0, 2)

            cos_sim = torch.nn.functional.cosine_similarity(
                o[start:end].flatten(), o_torch.flatten(), dim=0
            )
            self.assertTrue(cos_sim.item() > 1 - (1e-5))
            self.assertTrue(torch.allclose(o[start:end], o_torch, atol=1e-2))

    def test_extend_attention_int32_kv_indices_above_2g(self):
        """Regression for int32 KV offset overflow in the extend kernels.

        With int32 kv_indices, slot * stride wraps once slot >= 2**31 / stride.
        Slots sit just below 2**32 / stride so a wrapped offset lands on the
        zero rows in front of the buffer and shows up as a mismatch, not a
        fault. Needs ~8.6 GB.
        """
        device = get_device()
        dtype = torch.bfloat16
        B, P, E, H_Q, D = 2, 64, 16, 8, 128
        pad, num_slots = 256, 2**32 // D
        big = torch.zeros(pad + num_slots, 1, D, dtype=dtype, device=device)
        kv_buffer = big[pad:]

        q = torch.randn(B * E, H_Q, D, dtype=dtype, device=device)
        kv = torch.randn(B, P + E, 1, D, dtype=dtype, device=device)
        k_ext = kv[:, P:].reshape(B * E, 1, D)
        slots = torch.arange(B * (P + E), dtype=torch.int32, device=device)
        high_slots = slots + (num_slots - pad)
        kv_buffer[high_slots.long()] = kv.flatten(0, 1)
        ref_buffer = kv.flatten(0, 1)

        qo_indptr = torch.arange(0, (B + 1) * E, E, dtype=torch.int32, device=device)
        prefix_indptr = torch.arange(
            0, (B + 1) * P, P, dtype=torch.int32, device=device
        )
        unified_indptr = torch.arange(
            0, (B + 1) * (P + E), P + E, dtype=torch.int32, device=device
        )
        prefix_lens = torch.full((B,), P, dtype=torch.int32, device=device)

        def run(buf, idx, unified):
            o = torch.empty_like(q)
            if unified:
                extend_attention_fwd_unified(
                    q,
                    o,
                    buf,
                    buf,
                    1.0,
                    1.0,
                    qo_indptr,
                    unified_indptr,
                    idx,
                    prefix_lens,
                    max_len_extend=E,
                )
            else:
                prefix_idx = idx.view(B, P + E)[:, :P].flatten()
                extend_attention_fwd(
                    q,
                    k_ext,
                    k_ext,
                    o,
                    buf,
                    buf,
                    qo_indptr,
                    prefix_indptr,
                    prefix_idx,
                    None,
                    True,
                    None,
                    E,
                    1.0,
                    1.0,
                )
            return o

        for unified in (False, True):
            with self.subTest(unified=unified):
                torch.testing.assert_close(
                    run(kv_buffer, high_slots, unified),
                    run(ref_buffer, slots, unified),
                    atol=1e-2,
                    rtol=1e-2,
                )

    def test_context_attention(self):
        head_dim = [128, 96, 80, 13]

        for dim in head_dim:
            for is_causal in [True, False]:
                self._test_context_attention_once(dim, is_causal)

    def _test_decode_attention_once(self, B, H_Q, H_KV, D):
        device = get_device()
        dtype = torch.bfloat16
        seq_len = 10  # This represents the number of tokens already in the sequence
        total_tokens = B * seq_len
        sm_scale = 1.0 / (D**0.5)
        max_kv_splits = 8
        num_kv_splits = torch.full((B,), 4, dtype=torch.int32, device=device)

        # q represents the new token being generated, one per batch
        q = torch.randn(B, H_Q, D, dtype=dtype, device=device)

        # k_buffer and v_buffer represent all previous tokens
        k_buffer = torch.randn(total_tokens, H_KV, D, dtype=dtype, device=device)
        v_buffer = torch.randn(total_tokens, H_KV, D, dtype=dtype, device=device)

        # o will have the same shape as q
        o = torch.zeros(B, H_Q, D, dtype=dtype, device=device)

        b_seq_len = torch.full((B,), seq_len, device=device)

        kv_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        kv_indptr[1 : B + 1] = torch.cumsum(b_seq_len[:B], dim=0)
        kv_indices = torch.arange(total_tokens, device=device)

        attn_logits = torch.empty(
            (B, H_Q, max_kv_splits, D),
            dtype=torch.float32,
            device=device,
        )
        attn_lse = torch.empty(
            (B, H_Q, max_kv_splits),
            dtype=torch.float32,
            device=device,
        )

        decode_attention_fwd(
            q,
            k_buffer,
            v_buffer,
            o,
            kv_indptr,
            kv_indices,
            attn_logits,
            attn_lse,
            num_kv_splits,
            max_kv_splits,
            sm_scale,
            1.0,
            1.0,
        )

        # Correctness reference (float32, stable softmax)
        o_ref = decode_attention_fwd_torch(
            q, k_buffer, v_buffer, kv_indptr, kv_indices, sm_scale
        )

        max_abs_err = (o.to(torch.float32) - o_ref).abs().max().item()
        self.assertTrue(
            torch.allclose(o.to(torch.float32), o_ref, atol=1e-2, rtol=1e-2),
            msg=f"decode_attention mismatch, max_abs_err={max_abs_err}",
        )

    def test_decode_attention(self):
        # Test configurations
        configs = [
            (2, 4, 4, 64),  # MHA
            (2, 4, 2, 64),  # GQA
            (2, 4, 4, 80),  # Non-standard head dim
            (2, 4, 4, 13),  # Prime number head dim
        ]

        for B, H_Q, H_KV, D in configs:
            self._test_decode_attention_once(B, H_Q, H_KV, D)

    def test_decode_attention_gqa_group_above_tile(self):
        """Every query head reads its own KV head when a GQA group is wider than
        the grouped kernel's 16-head tile, also when it is not a multiple of 16."""
        # groups of 24 (GLM-4-32B at TP 1) and 20, then 8, 16 and 32
        for H_Q, H_KV in ((48, 2), (40, 2), (16, 2), (32, 2), (64, 2)):
            with self.subTest(H_Q=H_Q, H_KV=H_KV):
                self._test_decode_attention_once(2, H_Q, H_KV, 128)

    def _test_grouped_decode_attention_once(self, B, S, H_Q, H_KV, D, D_V):
        dtype = torch.bfloat16
        device = get_device()
        seq_len = S  # This represents the number of tokens already in the sequence
        total_tokens = B * seq_len
        sm_scale = 1.0 / (D**0.5)
        max_kv_splits = 8
        num_kv_splits = torch.full((B,), 4, dtype=torch.int32, device=device)

        # q represents the new token being generated, one per batch
        q = torch.randn(B, H_Q, D, dtype=dtype, device=device)

        # k_buffer and v_buffer represent all previous tokens
        k_buffer = torch.randn(total_tokens, H_KV, D, dtype=dtype, device=device)
        v_buffer = torch.randn(total_tokens, H_KV, D_V, dtype=dtype, device=device)

        # o will have the same shape as q
        o = torch.zeros(B, H_Q, D_V, dtype=dtype, device=device)
        o_grouped = torch.zeros(B, H_Q, D_V, dtype=dtype, device=device)

        b_seq_len = torch.full((B,), seq_len, device=device)

        kv_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        kv_indptr[1 : B + 1] = torch.cumsum(b_seq_len[:B], dim=0)
        kv_indices = torch.arange(total_tokens, device=device)

        attn_logits = torch.empty(
            (B, H_Q, max_kv_splits, D_V),
            dtype=torch.float32,
            device=device,
        )
        attn_lse = torch.empty(
            (B, H_Q, max_kv_splits),
            dtype=torch.float32,
            device=device,
        )

        decode_attention_fwd_normal(
            q,
            k_buffer,
            v_buffer,
            o,
            kv_indptr,
            kv_indices,
            attn_logits,
            attn_lse,
            num_kv_splits,
            max_kv_splits,
            sm_scale,
            1.0,
        )

        attn_logits1 = torch.empty(
            (B, H_Q, max_kv_splits, D_V),
            dtype=torch.float32,
            device=device,
        )
        attn_lse1 = torch.empty(
            (B, H_Q, max_kv_splits, D_V),
            dtype=torch.float32,
            device=device,
        )

        decode_attention_fwd_grouped(
            q,
            k_buffer,
            v_buffer,
            o_grouped,
            kv_indptr,
            kv_indices,
            attn_logits1,
            attn_lse1,
            num_kv_splits,
            max_kv_splits,
            sm_scale,
            1.0,
        )

        cos_sim = torch.nn.functional.cosine_similarity(
            o.flatten(), o_grouped.flatten(), dim=0
        )
        print(cos_sim.item())
        self.assertTrue(cos_sim.item() > 0.99)
        if is_in_amd_ci():
            self.assertTrue(torch.allclose(o, o_grouped, atol=5e-2))
        else:
            self.assertTrue(torch.allclose(o, o_grouped, atol=3e-2))

    def test_grouped_decode_attention(self):
        seq_lens = [5, 100, 128, 500]
        configs = [
            (2, 16, 16, 64, 64),
            (2, 16, 1, 64, 64),
            (2, 64, 1, 13, 13),
            (2, 128, 1, 80, 80),
            (2, 128, 2, 512, 512),
            (2, 128, 1, 576, 512),
        ]

        for S in seq_lens:
            for B, H_Q, H_KV, D, D_V in configs:
                self._test_grouped_decode_attention_once(B, S, H_Q, H_KV, D, D_V)

    def test_grouped_decode_attention_v_tokens_last_bitwise(self):
        """The V_TOKENS_LAST form of the grouped kernel matches the default form bitwise:
        shuffled kv_indices and a partial last tile, with and without paged addressing."""
        from unittest import mock

        from sglang.kernels.ops.attention import decode_attention as da

        if is_in_amd_ci():
            self.skipTest("V_TOKENS_LAST is not enabled on AMD")
        device = get_device()
        dtype = torch.bfloat16
        # 1000 tokens = 31 tiles of 32 and a partial one
        H_Q, H_KV, D, seq_len, splits = 64, 8, 64, 1000, 4
        torch.manual_seed(0)
        q = torch.randn(1, H_Q, D, dtype=dtype, device=device)
        k_buffer = torch.randn(2 * seq_len, H_KV, D, dtype=dtype, device=device)
        v_buffer = torch.randn(2 * seq_len, H_KV, D, dtype=dtype, device=device)
        kv_indices = torch.randperm(2 * seq_len, device=device)[:seq_len]
        kv_indptr = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
        num_kv_splits = torch.full((1,), splits, dtype=torch.int32, device=device)

        def run(v_tokens_last, page_size):
            o = torch.zeros(1, H_Q, D, dtype=dtype, device=device)
            mid_o = torch.empty(1, H_Q, splits, D, dtype=torch.float32, device=device)
            mid_lse = torch.empty(1, H_Q, splits, dtype=torch.float32, device=device)
            with mock.patch.object(da, "_v_tokens_last", return_value=v_tokens_last):
                decode_attention_fwd_grouped(
                    q,
                    k_buffer,
                    v_buffer,
                    o,
                    kv_indptr,
                    kv_indices,
                    mid_o,
                    mid_lse,
                    num_kv_splits,
                    splits,
                    D**-0.5,
                    1.0,
                    page_size=page_size,
                )
            return o, mid_lse

        for page_size in (1, 16):
            (o_new, lse_new), (o_ref, lse_ref) = (
                run(True, page_size),
                run(False, page_size),
            )
            self.assertTrue(torch.equal(o_new, o_ref), f"page_size={page_size}")
            self.assertTrue(torch.equal(lse_new, lse_ref), f"page_size={page_size}")

    def test_grouped_decode_attention_split_programs_bitwise(self):
        """Above _MAX_SPLIT_PROGRAMS splits (deterministic mode sizes the split budget
        by the context length) stage 1 can run fewer blocks that loop over the
        splits. With and without stage 2 stopping at each request's own count
        (deterministic mode's stop_at_request_splits), the output must be bitwise
        the same as with one block per split. One block per split must also compile
        without the split loop, which slows stage 1 (#56817)."""
        from unittest import mock

        from sglang.kernels.ops.attention import decode_attention as da

        device = get_device()
        dtype = torch.bfloat16
        H_Q, H_KV, D, tile, max_kv_splits = 64, 8, 64, 256, 128
        seq_lens = [1, 255, 1500, 2049, 8000, 20000]
        B = len(seq_lens)
        lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        total = int(lens.sum())
        kv_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        kv_indptr[1:] = torch.cumsum(lens, dim=0)
        num_kv_splits = ((lens + tile - 1) // tile).to(torch.int32)
        stage1 = da._fwd_grouped_kernel_stage1
        stage1_run = stage1.run

        cases = [(torch.bfloat16, 1)]
        if not is_in_amd_ci():
            cases.append((torch.float8_e4m3fn, 16))
        for kv_dtype, page_size in cases:
            case = f"kv_dtype={kv_dtype}, page_size={page_size}"
            torch.manual_seed(0)
            q = torch.randn(B, H_Q, D, dtype=dtype, device=device)
            k_buffer = torch.randn(total, H_KV, D, device=device).to(kv_dtype)
            v_buffer = torch.randn(total, H_KV, D, device=device).to(kv_dtype)
            kv_indices = torch.randperm(total, device=device)
            sinks = torch.randn(H_Q, dtype=torch.float32, device=device)

            def run(max_split_programs, stop_at_request_splits):
                """Returns the output and the loop count of the stage-1 kernel."""
                compiled = []

                def run_and_keep(*args, **kwargs):
                    compiled.append(stage1_run(*args, **kwargs))
                    return compiled[-1]

                old = da._MAX_SPLIT_PROGRAMS, da._device_core_count
                # One core: the block count is _MAX_SPLIT_PROGRAMS, whatever the device.
                da._MAX_SPLIT_PROGRAMS = max_split_programs
                da._device_core_count = lambda device_index: 1
                try:
                    o = torch.zeros(B, H_Q, D, dtype=dtype, device=device)
                    attn_logits = torch.empty(
                        (B, H_Q, max_kv_splits, D), dtype=torch.float32, device=device
                    )
                    attn_lse = torch.empty(
                        (B, H_Q, max_kv_splits), dtype=torch.float32, device=device
                    )
                    with mock.patch.object(stage1, "run", run_and_keep):
                        decode_attention_fwd_grouped(
                            q,
                            k_buffer,
                            v_buffer,
                            o,
                            kv_indptr,
                            kv_indices,
                            attn_logits,
                            attn_lse,
                            num_kv_splits,
                            max_kv_splits,
                            D**-0.5,
                            1.0,
                            sinks=sinks,
                            page_size=page_size,
                            stop_at_request_splits=stop_at_request_splits,
                        )
                    (kernel,) = compiled
                    return o, kernel.asm["ttir"].count("scf.for")
                finally:
                    da._MAX_SPLIT_PROGRAMS, da._device_core_count = old

            for stop in (False, True):
                one_block_per_split, loops = run(max_kv_splits, stop)
                for programs in (1, 8, 32):
                    o, looping_loops = run(programs, stop)
                    self.assertTrue(
                        torch.equal(o, one_block_per_split),
                        f"{programs} blocks per request and head tile differ "
                        f"(stop_at_request_splits={stop}, {case})",
                    )
                    self.assertLess(
                        loops,
                        looping_loops,
                        f"one block per split still compiles the split loop ({case})",
                    )

    def test_grouped_decode_split_programs_cover_the_device(self):
        """Stage 1 loops over splits only while the blocks still cover the device: a
        budget sized by the core count (normal-mode MLA) keeps one block per split at
        small batch, and a large batch still gets _MAX_SPLIT_PROGRAMS blocks."""
        from sglang.kernels.ops.attention.decode_attention import _split_programs

        # (batch, head_tiles, max_kv_splits, core_count, expected)
        for batch, tiles, budget, cores, expected in [
            (1, 1, 256, 256, 0),  # MLA, 16 heads per rank, batch 1: one per split
            (2, 1, 256, 256, 128),
            (8, 1, 256, 256, 32),
            (64, 4, 512, 256, 32),  # deterministic budget at a large batch
            (1, 4, 512, 256, 64),
            (1, 1, 32, 256, 0),
        ]:
            with self.subTest(batch=batch, tiles=tiles, budget=budget, cores=cores):
                self.assertEqual(_split_programs(batch, tiles, budget, cores), expected)

    def test_decode_attention_uneven_batch_graph_replay(self):
        """One captured decode graph replayed over uniform, padded and ragged batches.

        TritonAttnBackend refreshes num_kv_splits and the uneven_batch flag in place
        before each replay, and the captured stage-1 kernels read the flag at run time,
        so every replay must see its own flag and match an eager run without rotation.
        """
        device = get_device()
        dtype = torch.bfloat16
        bs, pool, D, max_kv_splits = 8, 8192, 128, 8
        rounds = [
            ([600] * bs, 0),
            ([600, 610, 620, 630, 640, 1, 1, 1], 1),  # CUDA-graph padding rows
            ([600] * bs, 0),
            ([1000] + [64] * (bs - 1), 1),
            ([700] * bs, 0),
        ]
        for H_Q, H_KV in ((8, 8), (16, 2)):
            backend = TritonAttnBackend.__new__(TritonAttnBackend)
            backend.num_head, backend.num_kv_head = H_Q, H_KV
            backend.max_kv_splits = max_kv_splits
            backend.device_core_count = torch.cuda.get_device_properties(
                device
            ).multi_processor_count
            backend.static_kv_splits = False
            backend.enable_deterministic = False
            backend.split_tile_size = None
            backend.decode_split_min_tokens = 0
            backend.cuda_graph_num_kv_splits = torch.zeros(
                bs, dtype=torch.int32, device=device
            )
            backend.cuda_graph_uneven_batch = torch.zeros(
                1, dtype=torch.int32, device=device
            )
            backend._update_decode_kv_buffers = lambda plan, n, lens, req: (None, lens)

            seq_lens = torch.zeros(bs, dtype=torch.int32, device=device)
            kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=device)
            kv_indices = torch.zeros(pool, dtype=torch.int64, device=device)
            q = torch.randn(bs, H_Q, D, dtype=dtype, device=device)
            k_buffer = torch.randn(pool, H_KV, D, dtype=dtype, device=device)
            v_buffer = torch.randn(pool, H_KV, D, dtype=dtype, device=device)
            o = torch.empty(bs, H_Q, D, dtype=dtype, device=device)
            attn_logits = torch.empty(
                bs, H_Q, max_kv_splits, D, dtype=torch.float32, device=device
            )
            attn_lse = torch.empty(
                bs, H_Q, max_kv_splits, dtype=torch.float32, device=device
            )

            def update(lens):
                seq_lens.copy_(torch.tensor(lens, dtype=torch.int32))
                kv_indptr[1:] = torch.cumsum(seq_lens, 0)
                kv_indices[: sum(lens)] = torch.randperm(pool, device=device)[
                    : sum(lens)
                ]
                backend._apply_cuda_graph_metadata(
                    None, bs, None, seq_lens, ForwardMode.DECODE, None
                )

            def decode(out, uneven_batch):
                decode_attention_fwd(
                    q,
                    k_buffer,
                    v_buffer,
                    out,
                    kv_indptr,
                    kv_indices,
                    attn_logits,
                    attn_lse,
                    backend.cuda_graph_num_kv_splits,
                    max_kv_splits,
                    D**-0.5,
                    1.0,
                    1.0,
                    enable_lean=False,
                    uneven_batch=uneven_batch,
                )

            update(rounds[1][0])
            decode(o, backend.cuda_graph_uneven_batch)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                decode(o, backend.cuda_graph_uneven_batch)
            flag_ptr = backend.cuda_graph_uneven_batch.data_ptr()
            for lens, uneven in rounds:
                with self.subTest(H_Q=H_Q, H_KV=H_KV, lens=lens):
                    update(lens)
                    graph.replay()
                    ref = torch.empty_like(o)
                    decode(ref, None)
                    self.assertEqual(
                        backend.cuda_graph_uneven_batch.data_ptr(), flag_ptr
                    )
                    self.assertEqual(backend.cuda_graph_uneven_batch.item(), uneven)
                    self.assertTrue(torch.equal(o, ref))

    def test_decode_attention_large_batch_int64_offset(self):
        """Regression for int32 Mid_O offset overflow (PR #28788).

        Under deterministic inference, max_kv_splits ~= ceil(context_len / 256)
        can be ~792 for long-context MLA models. Combined with CUDA-graph batch
        sizes, batch * num_head * max_kv_splits * head_dim can exceed 2**31 and
        int32 cur_batch * stride_mid_ob overflows into a GPU memory fault.
        """
        device = get_device()
        dtype = torch.bfloat16
        B = 64
        H_Q = 128
        H_KV = 1
        D = 576
        D_V = 512
        max_kv_splits = 792
        seq_len = 256
        total_tokens = B * seq_len
        sm_scale = 1.0 / (D**0.5)
        num_kv_splits = torch.full(
            (B,), max_kv_splits, dtype=torch.int32, device=device
        )

        q = torch.randn(B, H_Q, D, dtype=dtype, device=device)
        k_buffer = torch.randn(total_tokens, H_KV, D, dtype=dtype, device=device)
        v_buffer = torch.randn(total_tokens, H_KV, D_V, dtype=dtype, device=device)
        o = torch.zeros(B, H_Q, D_V, dtype=dtype, device=device)
        kv_indptr = torch.arange(
            0, (B + 1) * seq_len, seq_len, dtype=torch.int32, device=device
        )
        kv_indices = torch.arange(total_tokens, device=device)
        attn_logits = torch.empty(
            (B, H_Q, max_kv_splits, D_V), dtype=torch.float32, device=device
        )
        attn_lse = torch.empty(
            (B, H_Q, max_kv_splits), dtype=torch.float32, device=device
        )

        decode_attention_fwd(
            q,
            k_buffer,
            v_buffer,
            o,
            kv_indptr,
            kv_indices,
            attn_logits,
            attn_lse,
            num_kv_splits,
            max_kv_splits,
            sm_scale,
            1.0,
            1.0,
            has_mla=True,
        )

        self.assertTrue(torch.isfinite(o).all())

    def _test_extend_attention_unified_vs_regular_once(self, B, N_CTX, H_Q, H_KV, D):
        """Test that unified kernel produces same results as 2-stage kernel."""
        dtype = torch.bfloat16
        device = get_device()

        b_seq_len_prefix = torch.randint(
            1, N_CTX // 2, (B,), dtype=torch.int32, device=device
        )
        b_seq_len_extend = torch.randint(
            1, N_CTX // 2, (B,), dtype=torch.int32, device=device
        )
        b_seq_len = b_seq_len_prefix + b_seq_len_extend

        b_start_loc = torch.zeros((B,), dtype=torch.int32, device=device)
        b_start_loc[1:] = torch.cumsum(b_seq_len[:-1], 0)
        b_start_loc_extend = torch.zeros((B,), dtype=torch.int32, device=device)
        b_start_loc_extend[1:] = torch.cumsum(b_seq_len_extend[:-1], 0)

        # Setup prefix KV indices
        kv_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        kv_indptr[1 : B + 1] = torch.cumsum(b_seq_len_prefix[:B], dim=0)
        kv_indices = torch.zeros(
            (b_seq_len_prefix.sum().item(),), dtype=torch.int64, device=device
        )

        for i in range(B):
            kv_indices[kv_indptr[i] : kv_indptr[i + 1]] = torch.arange(
                b_start_loc[i], b_start_loc[i] + b_seq_len_prefix[i]
            )

        total_token_num = torch.sum(b_seq_len).item()
        extend_token_num = torch.sum(b_seq_len_extend).item()
        k_buffer = torch.empty(
            (total_token_num, H_KV, D), dtype=dtype, device=device
        ).normal_(mean=0.1, std=0.2)
        v_buffer = torch.empty(
            (total_token_num, H_KV, D), dtype=dtype, device=device
        ).normal_(mean=0.1, std=0.2)

        k_extend = torch.empty((extend_token_num, H_KV, D), dtype=dtype, device=device)
        v_extend = torch.empty((extend_token_num, H_KV, D), dtype=dtype, device=device)
        q_extend = torch.empty((extend_token_num, H_Q, D), dtype=dtype, device=device)

        for i in range(B):
            extend_start_in_buffer = b_start_loc[i] + b_seq_len_prefix[i]
            extend_end_in_buffer = b_start_loc[i] + b_seq_len[i]
            extend_start = b_start_loc_extend[i]
            extend_end = b_start_loc_extend[i] + b_seq_len_extend[i]
            k_extend[extend_start:extend_end] = k_buffer[
                extend_start_in_buffer:extend_end_in_buffer
            ]
            v_extend[extend_start:extend_end] = v_buffer[
                extend_start_in_buffer:extend_end_in_buffer
            ]
            q_extend[extend_start:extend_end] = torch.empty(
                (b_seq_len_extend[i], H_Q, D), dtype=dtype, device=device
            ).normal_(mean=0.1, std=0.2)

        # Setup for extend attention
        max_len_extend = torch.max(b_seq_len_extend, 0)[0].item()
        qo_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        qo_indptr[1 : B + 1] = torch.cumsum(b_seq_len_extend[:B], dim=0)

        # Run 2-stage kernel
        o_regular = torch.empty((extend_token_num, H_Q, D), dtype=dtype, device=device)
        extend_attention_fwd(
            q_extend,
            k_extend,
            v_extend,
            o_regular,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            custom_mask=None,
            is_causal=True,
            mask_indptr=None,
            max_len_extend=max_len_extend,
            k_scale=1.0,
            v_scale=1.0,
        )

        # Build unified KV indices
        extend_kv_indices = torch.arange(
            total_token_num - extend_token_num,
            total_token_num,
            dtype=torch.int64,
            device=device,
        )
        extend_start_loc = torch.zeros((B,), dtype=torch.int32, device=device)
        extend_start_loc[1:] = torch.cumsum(b_seq_len_extend[:-1], 0)

        unified_kv_indptr, unified_kv_indices, prefix_lens = build_unified_kv_indices(
            kv_indptr,
            kv_indices,
            extend_start_loc,
            b_seq_len_extend,
            extend_kv_indices,
            B,
        )

        # Run unified kernel
        o_unified = torch.empty((extend_token_num, H_Q, D), dtype=dtype, device=device)
        extend_attention_fwd_unified(
            q_extend,
            o_unified,
            k_buffer,
            v_buffer,
            1.0,
            1.0,
            qo_indptr,
            unified_kv_indptr,
            unified_kv_indices,
            prefix_lens,
            max_len_extend=max_len_extend,
            custom_mask=None,
            mask_indptr=None,
            sm_scale=None,
            logit_cap=0.0,
            is_causal=True,
        )

        # Compare results
        if is_in_amd_ci():
            self.assertTrue(
                torch.allclose(o_regular, o_unified, rtol=0.15, atol=0.17),
                f"Unified kernel output differs from 2-stage kernel. "
                f"Max diff: {(o_regular - o_unified).abs().max()}",
            )
        else:
            self.assertTrue(
                torch.allclose(o_regular, o_unified, rtol=0.15, atol=0.15),
                f"Unified kernel output differs from 2-stage kernel. "
                f"Max diff: {(o_regular - o_unified).abs().max()}",
            )

    def test_extend_attention_unified_vs_regular(self):
        """Test unified kernel matches 2-stage kernel across different configs."""
        configs = [
            (4, 512, 32, 8, 128),  # Standard config
            (2, 2048, 32, 8, 128),  # Long sequence (test 2048 specifically)
            (8, 256, 64, 8, 80),  # Non-standard head dim
        ]

        for B, N_CTX, H_Q, H_KV, D in configs:
            with self.subTest(B=B, N_CTX=N_CTX, H_Q=H_Q, H_KV=H_KV, D=D):
                self._test_extend_attention_unified_vs_regular_once(
                    B, N_CTX, H_Q, H_KV, D
                )

    def test_extend_attention_unified_gfx950_tile_bitwise(self):
        """Deterministic mode relies on the gfx950 unified-kernel tile keeping the reduction
        order: its output must equal the default tile's output bit for bit."""
        from sglang.kernels.ops.attention import extend_attention as ea

        if not ea._is_gfx95:
            self.skipTest("gfx950-only tile")
        device = get_device()
        torch.manual_seed(0)
        prefix_lens, extend_lens = [0, 1500, 4096], [700, 2048, 333]
        for H_Q, H_KV, D in ((32, 8, 128), (64, 8, 64)):
            seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
            q = torch.randn(
                sum(extend_lens), H_Q, D, dtype=torch.bfloat16, device=device
            )
            k = torch.randn(sum(seq_lens), H_KV, D, dtype=torch.bfloat16, device=device)
            v = torch.randn_like(k)
            qo_indptr = torch.tensor(
                [0, *itertools.accumulate(extend_lens)],
                dtype=torch.int32,
                device=device,
            )
            kv_indptr = torch.tensor(
                [0, *itertools.accumulate(seq_lens)], dtype=torch.int32, device=device
            )
            kv_indices = torch.arange(sum(seq_lens), dtype=torch.int64, device=device)
            prefix = torch.tensor(prefix_lens, dtype=torch.int32, device=device)

            def run():
                o = torch.empty_like(q)
                extend_attention_fwd_unified(
                    q,
                    o,
                    k,
                    v,
                    1.0,
                    1.0,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    prefix,
                    max_len_extend=max(extend_lens),
                )
                return o

            o_tuned = run()
            with unittest.mock.patch.object(ea, "_is_gfx95", False):
                o_default = run()
            self.assertTrue(torch.equal(o_tuned, o_default), f"head_dim {D}")

    def test_build_unified_kv_indices(self):
        """Test build_unified_kv_indices correctness."""
        B = 4
        dtype = torch.int64
        device = get_device()

        # Setup test data
        prefix_lens = torch.tensor([10, 20, 15, 25], dtype=torch.int32, device=device)
        extend_lens = torch.tensor([5, 3, 7, 4], dtype=torch.int32, device=device)

        # Build prefix indices
        prefix_kv_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        prefix_kv_indptr[1:] = torch.cumsum(prefix_lens, dim=0)
        prefix_kv_indices = torch.arange(
            prefix_lens.sum().item(), dtype=dtype, device=device
        )

        # Build extend indices
        extend_start_loc = torch.zeros((B,), dtype=torch.int32, device=device)
        extend_start_loc[1:] = torch.cumsum(extend_lens[:-1], dim=0)
        extend_kv_indices = torch.arange(
            prefix_lens.sum().item(),
            prefix_lens.sum().item() + extend_lens.sum().item(),
            dtype=dtype,
            device=device,
        )

        # Build unified indices
        unified_kv_indptr, unified_kv_indices, returned_prefix_lens = (
            build_unified_kv_indices(
                prefix_kv_indptr,
                prefix_kv_indices,
                extend_start_loc,
                extend_lens,
                extend_kv_indices,
                B,
            )
        )

        # Verify unified_kv_indptr
        expected_lens = prefix_lens + extend_lens
        expected_indptr = torch.zeros((B + 1,), dtype=torch.int32, device=device)
        expected_indptr[1:] = torch.cumsum(expected_lens, dim=0)
        self.assertTrue(torch.equal(unified_kv_indptr, expected_indptr))

        # Verify prefix_lens
        self.assertTrue(torch.equal(returned_prefix_lens, prefix_lens))

        # Verify unified_kv_indices structure
        for i in range(B):
            start_idx = int(unified_kv_indptr[i])
            end_idx = int(unified_kv_indptr[i + 1])
            prefix_len = int(prefix_lens[i])
            extend_len = int(extend_lens[i])

            # Check that prefix and extend are concatenated correctly
            unified_seq = unified_kv_indices[start_idx:end_idx]
            self.assertEqual(len(unified_seq), prefix_len + extend_len)

    def test_unified_sliding_window_chunked_matches_unchunked(self):
        """Deterministic inference: a chunk whose window starts off a tile boundary
        must match the unchunked prefill bit for bit."""
        torch.manual_seed(0)
        device = get_device()
        seq_len, window, prefix = 3000, 128, 2192  # window starts at 2064
        q = torch.randn(seq_len, 8, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(seq_len, 8, 64, dtype=torch.bfloat16, device=device)
        v = torch.randn_like(k)
        i32 = lambda *x: torch.tensor(x, dtype=torch.int32, device=device)
        arange = lambda lo, hi: torch.arange(lo, hi, device=device)

        def run(prefix_len):
            win = min(prefix_len, window)
            indptr, indices = align_window_kv_to_tiles(
                i32(0, win),
                arange(prefix_len - win, prefix_len),
                i32(prefix_len - win),
                1,
            )
            extend_len = seq_len - prefix_len
            kv_indptr, kv_indices, kv_prefix_lens = build_unified_kv_indices(
                indptr, indices, i32(0), i32(extend_len), arange(prefix_len, seq_len), 1
            )
            o = torch.empty_like(q[prefix_len:])
            extend_attention_fwd_unified(
                q[prefix_len:],
                o,
                k,
                v,
                1.0,
                1.0,
                i32(0, extend_len),
                kv_indptr,
                kv_indices,
                kv_prefix_lens.to(torch.int32),
                extend_len,
                sm_scale=0.125,
                sliding_window_size=window,
                window_start_pos=i32(prefix_len) - (indptr[1:] - indptr[:-1]),
            )
            return o

        self.assertTrue(torch.equal(run(prefix), run(0)[prefix:]))

    def test_unified_sliding_window_tree_mask_matches_reference(self):
        """A speculative tree mask has full-length rows. On a sliding-window layer
        the rail holds only the last `window` prefix keys, so the kernel must read
        the mask with the full row stride, starting at the window's first column."""
        torch.manual_seed(0)
        device = get_device()
        window, num_draft, heads, head_dim = 64, 4, 8, 64
        parents = [-1, 0, 0, 1]
        i32 = lambda *x: torch.tensor(x, dtype=torch.int32, device=device)
        arange = lambda lo, hi: torch.arange(lo, hi, device=device)

        for prefix_len in (window - 8, window, window + 1, 3 * window + 7):
            with self.subTest(prefix_len=prefix_len):
                total = prefix_len + num_draft
                q = torch.randn(
                    num_draft, heads, head_dim, dtype=torch.bfloat16, device=device
                )
                k = torch.randn(
                    total, heads, head_dim, dtype=torch.bfloat16, device=device
                )
                v = torch.randn_like(k)

                mask = torch.zeros(num_draft, total, dtype=torch.bool)
                mask[:, :prefix_len] = True
                for row in range(num_draft):
                    node = row
                    while node != -1:
                        mask[row, prefix_len + node] = True
                        node = parents[node]
                mask = mask.to(device)

                sm_scale = head_dim**-0.5
                scores = torch.einsum("qhd,khd->qhk", q.float(), k.float()) * sm_scale
                q_pos = prefix_len + arange(0, num_draft)
                k_pos = arange(0, total)
                allowed = mask & (q_pos[:, None] <= k_pos[None, :] + window)
                scores = scores.masked_fill(~allowed[:, None, :], float("-inf"))
                expected = torch.einsum(
                    "qhk,khd->qhd", torch.softmax(scores, dim=-1), v.float()
                )

                rail_len = min(prefix_len, window)
                kv_indptr, kv_indices, kv_prefix_lens = build_unified_kv_indices(
                    i32(0, rail_len),
                    arange(prefix_len - rail_len, prefix_len),
                    i32(0),
                    i32(num_draft),
                    arange(prefix_len, total),
                    1,
                )
                o = torch.empty_like(q)
                extend_attention_fwd_unified(
                    q,
                    o,
                    k,
                    v,
                    1.0,
                    1.0,
                    i32(0, num_draft),
                    kv_indptr,
                    kv_indices,
                    kv_prefix_lens.to(torch.int32),
                    num_draft,
                    custom_mask=mask.flatten(),
                    mask_indptr=torch.tensor(
                        [0, num_draft * total], dtype=torch.int64, device=device
                    ),
                    sm_scale=sm_scale,
                    sliding_window_size=window,
                    window_start_pos=i32(prefix_len - rail_len),
                )
                torch.testing.assert_close(o.float(), expected, atol=3e-2, rtol=3e-2)

    def test_unified_sliding_window_tree_mask_batched_and_aligned(self):
        """Batches of requests with different prefix lengths, with the window rail
        either exact or padded to the tile boundary by align_window_kv_to_tiles,
        with more draft nodes than one query block, and with grouped-query heads
        in fp16 as well as the default multi-head bf16."""
        device = get_device()
        window, head_dim, tile = 64, 64, 128
        i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=device)
        arange = lambda lo, hi: torch.arange(lo, hi, device=device)
        mha = (8, 8, torch.bfloat16)  # query heads, kv heads, dtype
        gqa = (16, 4, torch.float16)
        cases = [
            ([56, 65, 199], 4, False, mha),
            ([56, 65, 199], 4, True, mha),
            ([300, 135, 64], 4, True, mha),
            ([199, 300], 80, False, mha),
            ([199, 300], 80, True, mha),
            ([56, 65, 199], 4, False, gqa),
            ([199, 300], 80, True, gqa),
        ]
        for prefixes, num_draft, aligned, (heads, kv_heads, dtype) in cases:
            with self.subTest(
                prefixes=prefixes,
                num_draft=num_draft,
                aligned=aligned,
                heads=heads,
                kv_heads=kv_heads,
                dtype=dtype,
            ):
                torch.manual_seed(1)
                rng = random.Random(1)
                bs = len(prefixes)
                totals = [p + num_draft for p in prefixes]
                bases = [sum(totals[:i]) for i in range(bs)]
                k = torch.randn(
                    sum(totals), kv_heads, head_dim, dtype=dtype, device=device
                )
                v = torch.randn_like(k)
                q = torch.randn(
                    bs * num_draft, heads, head_dim, dtype=dtype, device=device
                )
                sm_scale = head_dim**-0.5

                masks, expected = [], []
                for i, prefix_len in enumerate(prefixes):
                    parents = [-1] + [rng.randrange(-1, n) for n in range(1, num_draft)]
                    mask = torch.zeros(num_draft, totals[i], dtype=torch.bool)
                    mask[:, :prefix_len] = True
                    for row in range(num_draft):
                        node = row
                        while node != -1:
                            mask[row, prefix_len + node] = True
                            node = parents[node]
                    masks.append(mask)
                    qi = q[i * num_draft : (i + 1) * num_draft]
                    group = heads // kv_heads
                    ki = k[bases[i] : bases[i] + totals[i]].repeat_interleave(
                        group, dim=1
                    )
                    vi = v[bases[i] : bases[i] + totals[i]].repeat_interleave(
                        group, dim=1
                    )
                    scores = (
                        torch.einsum("qhd,khd->qhk", qi.float(), ki.float()) * sm_scale
                    )
                    q_pos = prefix_len + arange(0, num_draft)
                    k_pos = arange(0, totals[i])
                    allowed = mask.to(device) & (
                        q_pos[:, None] <= k_pos[None, :] + window
                    )
                    scores = scores.masked_fill(~allowed[:, None, :], float("-inf"))
                    expected.append(
                        torch.einsum(
                            "qhk,khd->qhd", torch.softmax(scores, dim=-1), vi.float()
                        )
                    )
                expected = torch.cat(expected)

                rail_lens = [min(p, window) for p in prefixes]
                rail_indptr = i32([0, *torch.tensor(rail_lens).cumsum(0).tolist()])
                rail_indices = torch.cat(
                    [
                        bases[i] + arange(prefixes[i] - rail_lens[i], prefixes[i])
                        for i in range(bs)
                    ]
                )
                window_start = i32([p - r for p, r in zip(prefixes, rail_lens)])
                if aligned:
                    rail_indptr, rail_indices = align_window_kv_to_tiles(
                        rail_indptr, rail_indices, window_start, bs, tile
                    )
                    window_start = i32(prefixes) - (rail_indptr[1:] - rail_indptr[:-1])
                kv_indptr, kv_indices, kv_prefix_lens = build_unified_kv_indices(
                    rail_indptr,
                    rail_indices,
                    i32([i * num_draft for i in range(bs)]),
                    i32([num_draft] * bs),
                    torch.cat(
                        [
                            bases[i] + prefixes[i] + arange(0, num_draft)
                            for i in range(bs)
                        ]
                    ),
                    bs,
                )
                mask_flat = torch.cat([m.flatten() for m in masks]).to(device)
                mask_indptr = torch.tensor(
                    [
                        0,
                        *torch.tensor([num_draft * t for t in totals])
                        .cumsum(0)
                        .tolist(),
                    ],
                    dtype=torch.int64,
                    device=device,
                )
                o = torch.empty_like(q)
                extend_attention_fwd_unified(
                    q,
                    o,
                    k,
                    v,
                    1.0,
                    1.0,
                    i32([i * num_draft for i in range(bs + 1)]),
                    kv_indptr,
                    kv_indices,
                    kv_prefix_lens.to(torch.int32),
                    num_draft,
                    custom_mask=mask_flat,
                    mask_indptr=mask_indptr,
                    sm_scale=sm_scale,
                    sliding_window_size=window,
                    window_start_pos=window_start,
                )
                tol = 3e-2 if dtype == torch.bfloat16 else 4e-3
                torch.testing.assert_close(o.float(), expected, atol=tol, rtol=tol)

    @unittest.skipIf(
        is_hip(), "fp4_mx_block16 inline Triton path not yet validated on HIP"
    )
    def test_decode_attention_fp4_mx_block16(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        device = get_device()
        cases = [
            # (H_Q, H_KV, D, seq_lens, page_size, dtype)
            (8, 8, 128, [1, 17, 127, 256], 1, torch.bfloat16),  # MHA, page_size=1
            (32, 8, 128, [1, 17, 127, 513], 1, torch.bfloat16),  # GQA, page_size=1
            (32, 8, 128, [15, 33, 128, 257], 16, torch.bfloat16),  # GQA, page_size=16
            (32, 8, 128, [17, 129, 300], 64, torch.bfloat16),  # GQA, page_size=64
            (8, 8, 64, [7, 64, 193], 16, torch.bfloat16),  # MHA, D=64, page_size=16
            (32, 8, 256, [15, 130], 1, torch.bfloat16),  # GQA, D=256
            (32, 8, 96, [13, 131], 16, torch.bfloat16),  # GQA, non-pow2 D=96
            (32, 8, 128, [17, 257], 1, torch.float16),  # GQA, FP16
        ]
        for H_Q, H_KV, D, seq_lens, page_size, dtype in cases:
            with self.subTest(
                H_Q=H_Q,
                H_KV=H_KV,
                D=D,
                seq_lens=seq_lens,
                page_size=page_size,
                dtype=dtype,
            ):
                B = len(seq_lens)
                total_tokens = sum(seq_lens)
                pool_tokens = (
                    (total_tokens + 64 + page_size - 1) // page_size
                ) * page_size
                k_bf16 = torch.randn((pool_tokens, H_KV, D), dtype=dtype, device=device)
                v_bf16 = torch.randn((pool_tokens, H_KV, D), dtype=dtype, device=device)
                k_fp4, k_sf = FP4MXBlock16KVQuantizeUtil.batched_quantize(k_bf16)
                v_fp4, v_sf = FP4MXBlock16KVQuantizeUtil.batched_quantize(v_bf16)
                k_ref = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                    k_fp4, k_sf, dtype=dtype
                )
                v_ref = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                    v_fp4, v_sf, dtype=dtype
                )

                q = torch.randn((B, H_Q, D), dtype=dtype, device=device)
                kv_indptr = torch.zeros(B + 1, dtype=torch.int32, device=device)
                kv_indptr[1:] = torch.cumsum(
                    torch.tensor(seq_lens, dtype=torch.int32, device=device), dim=0
                )
                # Non-contiguous random slot assignment to exercise indirect gather + page math
                kv_indices = torch.randperm(
                    pool_tokens, device=device, dtype=torch.int32
                )[:total_tokens]

                max_kv_splits = 8
                num_kv_splits = torch.full(
                    (B,), max_kv_splits, dtype=torch.int32, device=device
                )
                sm_scale = 1.0 / (D**0.5)

                o_fp4 = torch.empty_like(q)
                attn_logits = torch.empty(
                    (B, H_Q, max_kv_splits, D), dtype=torch.float32, device=device
                )
                attn_lse = torch.empty(
                    (B, H_Q, max_kv_splits), dtype=torch.float32, device=device
                )
                decode_attention_fwd(
                    q,
                    k_fp4,
                    v_fp4,
                    o_fp4,
                    kv_indptr,
                    kv_indices,
                    attn_logits,
                    attn_lse,
                    num_kv_splits,
                    max_kv_splits,
                    sm_scale,
                    1.0,
                    1.0,
                    page_size=page_size,
                    k_scale_buffer=k_sf,
                    v_scale_buffer=v_sf,
                )

                o_ref = torch.empty_like(q)
                decode_attention_fwd(
                    q,
                    k_ref,
                    v_ref,
                    o_ref,
                    kv_indptr,
                    kv_indices,
                    attn_logits,
                    attn_lse,
                    num_kv_splits,
                    max_kv_splits,
                    sm_scale,
                    1.0,
                    1.0,
                    page_size=page_size,
                )
                # Grouped FP4 decode uses BLOCK_N=64 (vs 32 for BF16), so online-softmax
                # reduction order can differ by ~1 BF16 ULP (~7.8e-3 rel).
                atol, rtol = (5e-3, 1e-2) if dtype == torch.bfloat16 else (1e-3, 1e-3)
                torch.testing.assert_close(o_fp4, o_ref, atol=atol, rtol=rtol)

    @unittest.skipIf(
        is_hip(), "fp4_mx_block16 inline Triton path not yet validated on HIP"
    )
    def test_extend_attention_fp4_mx_block16(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        device = get_device()
        cases = [
            # (H_Q, H_KV, D, prefix_lens, extend_lens, page_size, dtype)
            (8, 8, 128, [0, 17, 65, 130], [1, 13, 32, 77], 1, torch.bfloat16),
            (32, 8, 128, [16, 33, 129], [5, 32, 67], 1, torch.bfloat16),
            (32, 8, 128, [15, 64, 145], [8, 19, 64], 16, torch.bfloat16),
            (8, 8, 64, [11, 48], [9, 33], 16, torch.bfloat16),
            (32, 8, 96, [17, 65], [11, 33], 16, torch.bfloat16),
            (32, 8, 128, [19, 80], [7, 35], 1, torch.float16),
        ]
        for H_Q, H_KV, D, prefix_lens, extend_lens, page_size, dtype in cases:
            with self.subTest(
                H_Q=H_Q,
                H_KV=H_KV,
                D=D,
                prefix_lens=prefix_lens,
                extend_lens=extend_lens,
                page_size=page_size,
                dtype=dtype,
            ):
                B = len(prefix_lens)
                total_prefix = sum(prefix_lens)
                total_extend = sum(extend_lens)
                total_tokens = total_prefix + total_extend
                pool_tokens = (
                    (total_tokens + 64 + page_size - 1) // page_size
                ) * page_size

                k_bf16 = torch.randn((pool_tokens, H_KV, D), dtype=dtype, device=device)
                v_bf16 = torch.randn((pool_tokens, H_KV, D), dtype=dtype, device=device)
                k_fp4, k_sf = FP4MXBlock16KVQuantizeUtil.batched_quantize(k_bf16)
                v_fp4, v_sf = FP4MXBlock16KVQuantizeUtil.batched_quantize(v_bf16)
                k_ref = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                    k_fp4, k_sf, dtype=dtype
                )
                v_ref = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                    v_fp4, v_sf, dtype=dtype
                )

                perm = torch.randperm(pool_tokens, device=device, dtype=torch.int32)
                prefix_kv_indices = perm[:total_prefix]
                extend_kv_indices = perm[total_prefix:total_tokens]

                prefix_indptr = torch.zeros(B + 1, dtype=torch.int32, device=device)
                prefix_indptr[1:] = torch.cumsum(
                    torch.tensor(prefix_lens, dtype=torch.int32, device=device), dim=0
                )
                qo_indptr = torch.zeros(B + 1, dtype=torch.int32, device=device)
                qo_indptr[1:] = torch.cumsum(
                    torch.tensor(extend_lens, dtype=torch.int32, device=device), dim=0
                )
                max_len_extend = max(extend_lens)
                sm_scale = 1.0 / (D**0.5)

                q_ext = torch.randn((total_extend, H_Q, D), dtype=dtype, device=device)
                k_ext = k_ref[extend_kv_indices].contiguous()
                v_ext = v_ref[extend_kv_indices].contiguous()

                # 1) 2-stage extend_attention_fwd (prefix from FP4 pool + dense extend)
                o_fp4 = torch.empty_like(q_ext)
                extend_attention_fwd(
                    q_ext,
                    k_ext,
                    v_ext,
                    o_fp4,
                    k_fp4,
                    v_fp4,
                    qo_indptr,
                    prefix_indptr,
                    prefix_kv_indices,
                    None,
                    True,
                    None,
                    max_len_extend,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    page_size=page_size,
                    k_scale_buffer=k_sf,
                    v_scale_buffer=v_sf,
                )
                o_ref = torch.empty_like(q_ext)
                extend_attention_fwd(
                    q_ext,
                    k_ext,
                    v_ext,
                    o_ref,
                    k_ref,
                    v_ref,
                    qo_indptr,
                    prefix_indptr,
                    prefix_kv_indices,
                    None,
                    True,
                    None,
                    max_len_extend,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    page_size=page_size,
                )
                torch.testing.assert_close(o_fp4, o_ref, atol=1e-3, rtol=1e-3)

                # 2) Unified 1-stage extend_attention_fwd_unified (both prefix & extend from FP4 pool)
                extend_seq_lens_t = torch.tensor(
                    extend_lens, dtype=torch.int32, device=device
                )
                unified_indptr, unified_indices, prefix_lens_t = (
                    build_unified_kv_indices(
                        prefix_indptr,
                        prefix_kv_indices,
                        qo_indptr[:-1],
                        extend_seq_lens_t,
                        extend_kv_indices,
                        B,
                    )
                )
                o_uni_fp4 = torch.empty_like(q_ext)
                extend_attention_fwd_unified(
                    q_ext,
                    o_uni_fp4,
                    k_fp4,
                    v_fp4,
                    1.0,
                    1.0,
                    qo_indptr,
                    unified_indptr,
                    unified_indices,
                    prefix_lens_t.to(torch.int32),
                    max_len_extend,
                    sm_scale=sm_scale,
                    is_causal=True,
                    page_size=page_size,
                    k_scale_buffer=k_sf,
                    v_scale_buffer=v_sf,
                )
                o_uni_ref = torch.empty_like(q_ext)
                extend_attention_fwd_unified(
                    q_ext,
                    o_uni_ref,
                    k_ref,
                    v_ref,
                    1.0,
                    1.0,
                    qo_indptr,
                    unified_indptr,
                    unified_indices,
                    prefix_lens_t.to(torch.int32),
                    max_len_extend,
                    sm_scale=sm_scale,
                    is_causal=True,
                    page_size=page_size,
                )
                torch.testing.assert_close(o_uni_fp4, o_uni_ref, atol=1e-3, rtol=1e-3)

    @unittest.skipIf(
        is_hip(), "fp4_mx_block16 inline Triton path not yet validated on HIP"
    )
    def test_triton_backend_fp4_mx_block16_skips_full_pool_dequant(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            FP4MXBlock16KVCacheMethod,
        )
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        device = get_device()
        dtype = torch.bfloat16
        H_Q, H_KV, D = 16, 4, 128
        pool_size = 256
        quant_method = FP4MXBlock16KVCacheMethod()
        pool = MHATokenToKVPool(
            size=pool_size,
            page_size=1,
            dtype=dtype,
            head_num=H_KV,
            head_dim=D,
            layer_num=2,
            device=device,
            enable_memory_saver=False,
            quant_method=quant_method,
        )

        seq_len = 64
        loc = torch.arange(1, 1 + seq_len, dtype=torch.int64, device=device)
        cache_k = torch.randn((seq_len, H_KV, D), dtype=dtype, device=device)
        cache_v = torch.randn((seq_len, H_KV, D), dtype=dtype, device=device)
        layer = SimpleNamespace(layer_id=0, qk_head_dim=D, v_head_dim=D)
        pool.set_kv_buffer(layer, loc, cache_k, cache_v)

        # Build reference BF16 pool before locking down full-pool dequant
        k_ref = pool.get_key_buffer(0)
        v_ref = pool.get_value_buffer(0)

        class _TritonBackendHarness(TritonAttnBackend):
            def __init__(self, kv_pool):
                self.token_to_kv_pool = kv_pool

        backend = _TritonBackendHarness(pool)

        def _forbid_full_pool_dequant(*args, **kwargs):
            raise AssertionError(
                "Full-pool _get_key_buffer/_get_value_buffer must not be called for fp4_mx_block16"
            )

        with (
            patch.object(
                pool, "_get_key_buffer", side_effect=_forbid_full_pool_dequant
            ),
            patch.object(
                pool, "_get_value_buffer", side_effect=_forbid_full_pool_dequant
            ),
        ):
            self.assertEqual(pool.get_v_head_dim(), D)
            k_buf, v_buf, k_sf, v_sf = backend._read_kv_buffers(layer)
            self.assertEqual(k_buf.dtype, torch.uint8)
            self.assertEqual(v_buf.dtype, torch.uint8)
            self.assertEqual(k_buf.shape[-1], D // 2)
            self.assertIsNotNone(k_sf)
            self.assertIsNotNone(v_sf)

            q = torch.randn((1, H_Q, D), dtype=dtype, device=device)
            kv_indptr = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
            kv_indices = loc.to(torch.int32)
            num_kv_splits = torch.tensor([4], dtype=torch.int32, device=device)
            attn_logits = torch.empty(
                (1, H_Q, 4, D), dtype=torch.float32, device=device
            )
            attn_lse = torch.empty((1, H_Q, 4), dtype=torch.float32, device=device)
            o_fp4 = torch.empty_like(q)
            decode_attention_fwd(
                q,
                k_buf,
                v_buf,
                o_fp4,
                kv_indptr,
                kv_indices,
                attn_logits,
                attn_lse,
                num_kv_splits,
                4,
                1.0 / (D**0.5),
                1.0,
                1.0,
                k_scale_buffer=k_sf,
                v_scale_buffer=v_sf,
            )

        o_ref = torch.empty_like(q)
        decode_attention_fwd(
            q,
            k_ref,
            v_ref,
            o_ref,
            kv_indptr,
            kv_indices,
            attn_logits,
            attn_lse,
            num_kv_splits,
            4,
            1.0 / (D**0.5),
            1.0,
            1.0,
        )
        torch.testing.assert_close(o_fp4, o_ref, atol=5e-3, rtol=1e-2)

    @unittest.skipIf(
        is_hip(), "fp4_mx_block16 inline Triton path not yet validated on HIP"
    )
    def test_fp4_mx_block16_fp16_q_65504_no_overflow(self):
        """Regression test for FP16-Q with quantized 65504 -> 65536 dequant values.

        FP4MXBlock16KVCacheMethod's plain KV contract is BF16. Finite FP16 max
        (65504) quantizes to E2M1 code 6 (4.0) with E8M0 scale 141 (2^14=16384),
        which dequantizes to 65536 — finite in BF16, but +inf in FP16. Inline
        dequant must stay in BF16 so FP16 queries match BF16-KV FP32 attention
        without producing NaN (large K) or inf (large V).
        """
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        device = get_device()
        D = 64
        page_size = 16
        pool_tokens = 32
        slots = [29, 2]
        sm_scale = 1.0 / (D**0.5)

        def _build_sentinel_pool(H_KV, sentinel_kind):
            k_src = torch.zeros(
                (pool_tokens, H_KV, D), dtype=torch.float16, device=device
            )
            v_src = torch.zeros(
                (pool_tokens, H_KV, D), dtype=torch.float16, device=device
            )
            if sentinel_kind == "large_k":
                k_src[slots[0], :, 0] = 65504.0
                v_src[slots[0], :, 0] = 4.0
            else:
                v_src[slots[0], :, 0] = 65504.0
            k_fp4, k_sf = FP4MXBlock16KVQuantizeUtil.batched_quantize(k_src)
            v_fp4, v_sf = FP4MXBlock16KVQuantizeUtil.batched_quantize(v_src)
            k_bf16 = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                k_fp4, k_sf, dtype=torch.bfloat16
            )
            v_bf16 = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                v_fp4, v_sf, dtype=torch.bfloat16
            )
            if sentinel_kind == "large_k":
                self.assertEqual(int(k_sf[slots[0], 0].item()), 141)
                self.assertEqual(int(k_fp4[slots[0], 0, 0].item()) & 0x0F, 6)
                self.assertEqual(k_bf16[slots[0], 0, 0].float().item(), 65536.0)
            else:
                self.assertEqual(int(v_sf[slots[0], 0].item()), 141)
                self.assertEqual(int(v_fp4[slots[0], 0, 0].item()) & 0x0F, 6)
                self.assertEqual(v_bf16[slots[0], 0, 0].float().item(), 65536.0)
            return k_fp4, k_sf, v_fp4, v_sf, k_bf16, v_bf16

        def _fp32_ref(q_fp16, k_bf16_seq, v_bf16_seq):
            # q_fp16: [1, H_Q, D], k/v_bf16_seq: [2, H_KV, D]
            group = q_fp16.shape[1] // k_bf16_seq.shape[1]
            qf = q_fp16.float()
            kf = k_bf16_seq.float().repeat_interleave(group, dim=1)
            vf = v_bf16_seq.float().repeat_interleave(group, dim=1)
            logits = torch.einsum("qhd,khd->hqk", qf, kf) * sm_scale
            probs = torch.softmax(logits, dim=-1)
            out = torch.einsum("hqk,khd->qhd", probs, vf)
            return out.to(torch.float16)

        for sentinel_kind, expected_scalar in (
            ("large_k", 3.5234375),
            ("large_v", 32768.0),
        ):
            for H_Q, H_KV in ((2, 2), (4, 2)):
                with self.subTest(
                    path="decode", sentinel=sentinel_kind, H_Q=H_Q, H_KV=H_KV
                ):
                    k_fp4, k_sf, v_fp4, v_sf, k_bf16, v_bf16 = _build_sentinel_pool(
                        H_KV, sentinel_kind
                    )
                    q = torch.zeros((1, H_Q, D), dtype=torch.float16, device=device)
                    if sentinel_kind == "large_k":
                        q[:, :, 0] = 2.0**-12
                    kv_indptr = torch.tensor([0, 2], dtype=torch.int32, device=device)
                    kv_indices = torch.tensor(slots, dtype=torch.int32, device=device)
                    num_kv_splits = torch.tensor([1], dtype=torch.int32, device=device)
                    attn_logits = torch.empty(
                        (1, H_Q, 1, D), dtype=torch.float32, device=device
                    )
                    attn_lse = torch.empty(
                        (1, H_Q, 1), dtype=torch.float32, device=device
                    )
                    o = torch.empty_like(q)
                    decode_attention_fwd(
                        q,
                        k_fp4,
                        v_fp4,
                        o,
                        kv_indptr,
                        kv_indices,
                        attn_logits,
                        attn_lse,
                        num_kv_splits,
                        1,
                        sm_scale,
                        1.0,
                        1.0,
                        page_size=page_size,
                        k_scale_buffer=k_sf,
                        v_scale_buffer=v_sf,
                    )
                    expected = _fp32_ref(q, k_bf16[slots], v_bf16[slots])
                    self.assertEqual(expected[0, 0, 0].item(), expected_scalar)
                    self.assertTrue(torch.isfinite(o).all())
                    torch.testing.assert_close(o, expected, atol=1e-2, rtol=1e-2)

                with self.subTest(
                    path="extend_prefix", sentinel=sentinel_kind, H_Q=H_Q, H_KV=H_KV
                ):
                    k_fp4, k_sf, v_fp4, v_sf, k_bf16, v_bf16 = _build_sentinel_pool(
                        H_KV, sentinel_kind
                    )
                    q = torch.zeros((1, H_Q, D), dtype=torch.float16, device=device)
                    if sentinel_kind == "large_k":
                        q[:, :, 0] = 2.0**-12
                    k_ext = torch.zeros(
                        (1, H_KV, D), dtype=torch.float16, device=device
                    )
                    v_ext = torch.zeros(
                        (1, H_KV, D), dtype=torch.float16, device=device
                    )
                    qo_indptr = torch.tensor([0, 1], dtype=torch.int32, device=device)
                    prefix_indptr = torch.tensor(
                        [0, 1], dtype=torch.int32, device=device
                    )
                    prefix_kv_indices = torch.tensor(
                        [slots[0]], dtype=torch.int32, device=device
                    )
                    o = torch.empty_like(q)
                    extend_attention_fwd(
                        q,
                        k_ext,
                        v_ext,
                        o,
                        k_fp4,
                        v_fp4,
                        qo_indptr,
                        prefix_indptr,
                        prefix_kv_indices,
                        None,
                        True,
                        None,
                        1,
                        1.0,
                        1.0,
                        sm_scale=sm_scale,
                        page_size=page_size,
                        k_scale_buffer=k_sf,
                        v_scale_buffer=v_sf,
                    )
                    expected = _fp32_ref(q, k_bf16[slots], v_bf16[slots])
                    self.assertTrue(torch.isfinite(o).all())
                    torch.testing.assert_close(o, expected, atol=1e-2, rtol=1e-2)

                    # Also verify cross-page prefix slots [29, 2] via skip_extend=True
                    # and unified extend_attention_fwd_unified, plus BF16 k_extend/v_extend
                    # (target-verify dequantized path).
                    if H_Q == 4 and H_KV == 2:
                        o_skip = torch.empty_like(q)
                        extend_attention_fwd(
                            q,
                            k_ext,
                            v_ext,
                            o_skip,
                            k_fp4,
                            v_fp4,
                            qo_indptr,
                            torch.tensor([0, 2], dtype=torch.int32, device=device),
                            torch.tensor(slots, dtype=torch.int32, device=device),
                            None,
                            True,
                            None,
                            1,
                            1.0,
                            1.0,
                            sm_scale=sm_scale,
                            skip_extend=True,
                            page_size=page_size,
                            k_scale_buffer=k_sf,
                            v_scale_buffer=v_sf,
                        )
                        self.assertTrue(torch.isfinite(o_skip).all())
                        torch.testing.assert_close(
                            o_skip, expected, atol=1e-2, rtol=1e-2
                        )

                        o_bf16_ext = torch.empty_like(q)
                        extend_attention_fwd(
                            q,
                            k_bf16[slots[0] : slots[0] + 1].contiguous(),
                            v_bf16[slots[0] : slots[0] + 1].contiguous(),
                            o_bf16_ext,
                            k_fp4,
                            v_fp4,
                            qo_indptr,
                            prefix_indptr,
                            torch.tensor([slots[1]], dtype=torch.int32, device=device),
                            None,
                            True,
                            None,
                            1,
                            1.0,
                            1.0,
                            sm_scale=sm_scale,
                            page_size=page_size,
                            k_scale_buffer=k_sf,
                            v_scale_buffer=v_sf,
                        )
                        self.assertTrue(torch.isfinite(o_bf16_ext).all())
                        torch.testing.assert_close(
                            o_bf16_ext, expected, atol=1e-2, rtol=1e-2
                        )

                        o_uni = torch.empty_like(q)
                        extend_attention_fwd_unified(
                            q,
                            o_uni,
                            k_fp4,
                            v_fp4,
                            1.0,
                            1.0,
                            qo_indptr,
                            torch.tensor([0, 2], dtype=torch.int32, device=device),
                            torch.tensor(slots, dtype=torch.int32, device=device),
                            torch.tensor([1], dtype=torch.int32, device=device),
                            1,
                            sm_scale=sm_scale,
                            is_causal=True,
                            page_size=page_size,
                            k_scale_buffer=k_sf,
                            v_scale_buffer=v_sf,
                        )
                        self.assertTrue(torch.isfinite(o_uni).all())
                        torch.testing.assert_close(
                            o_uni, expected, atol=1e-2, rtol=1e-2
                        )


if __name__ == "__main__":
    unittest.main()
