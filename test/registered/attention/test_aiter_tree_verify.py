"""Target verify under a tree mask on the AITER backend: a speculative draft tree
(topk > 1), or a chain (topk 1) when the unified verify is off.

AITER has no tree-masked verify kernel, so the backend runs a Triton kernel over
its own metadata: on gfx95x the split-KV verify kernel in tree mode (see
``verify_splitkv.py``), and the extend kernel for a verify that kernel declines,
such as one over an fp8 KV cache. Each case runs
``AiterAttnBackend.forward_extend`` with the real kernels and compares the output
with fp32 attention under the mask.
"""

import itertools
import random
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

_RUNNABLE = is_hip() and is_gfx95_supported()
if _RUNNABLE:
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
    from sglang.kernels.ops.attention.verify_splitkv import verify_splitkv_fwd
    from sglang.kernels.ops.quantization.fp8_kernel import (
        fp8_dtype,
        scaled_fp8_quant,
    )
    from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
    from sglang.srt.model_executor.forward_mode import ForwardMode

_DEVICE = "cuda"
# Qwen3.8-27B at TP1.
_NUM_Q_HEADS = 24
_NUM_KV_HEADS = 4
_HEAD_DIM = 256
_SCALING = _HEAD_DIM**-0.5


class _FakeKVPool:
    def __init__(self, k_cache, v_cache):
        self.k_cache = k_cache
        self.v_cache = v_cache
        self.start_layer = 0
        self.layer_num = 1
        self.layer_transfer_counter = None
        self.layer_router = PlainPoolRouter(self, "full")

    def get_kv_buffer(self, _layer_id):
        return self.k_cache, self.v_cache

    def get_key_buffer(self, _layer_id):
        return self.k_cache

    def get_value_buffer(self, _layer_id):
        return self.v_cache


def _tree_rows(n, rng):
    """[n, n] bool: node i sees itself and its ancestors; node 0 is the root."""
    parent = [-1] + [rng.randrange(0, i) for i in range(1, n)]
    rows = torch.zeros(n, n, dtype=torch.bool)
    for i in range(n):
        j = i
        while j >= 0:
            rows[i, j] = True
            j = parent[j]
    return rows


def _reference_attention(q, k, v, visible):
    """fp32 attention for one request; q is [Lq, Hq, D], k / v are [Lk, Hkv, D],
    visible is [Lq, Lk]."""
    group = q.shape[1] // k.shape[1]
    k = k.float().repeat_interleave(group, dim=1)
    v = v.float().repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k) * _SCALING
    scores = scores.masked_fill(~visible, float("-inf"))
    return torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v)


@unittest.skipUnless(_RUNNABLE, "requires gfx95x with AITER")
class TestAiterTreeVerify(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _run(self, fp8_cache, split_kv_tree=True, chain=False):
        """Returns the backend's output, the fp32 reference, and what the split-KV
        kernel answered each time the backend asked it. ``chain``: the mask of a
        top-k 1 draft, where every node sees all the nodes before it."""
        prefix_lens = [700, 33, 2100]
        width = 12
        batch = len(prefix_lens)
        offsets = [0, *itertools.accumulate(prefix_lens)]
        rng = random.Random(0)

        def randn(rows, heads, gain=1.0):
            x = gain * torch.randn(rows, heads, _HEAD_DIM, device=_DEVICE)
            return x.to(torch.bfloat16)

        q = randn(batch * width, _NUM_Q_HEADS)
        k_draft = randn(batch * width, _NUM_KV_HEADS, 0.5)
        v_draft = randn(batch * width, _NUM_KV_HEADS)
        # (stored cache, fp32 values it holds, scale) of the committed prefix.
        prefix = []
        for x in (
            randn(offsets[-1], _NUM_KV_HEADS, 0.5),
            randn(offsets[-1], _NUM_KV_HEADS),
        ):
            if fp8_cache:
                scale = (x.abs().float().amax() / torch.finfo(fp8_dtype).max).view(1)
                stored, _ = scaled_fp8_quant(x.view(offsets[-1], -1), scale)
                stored = stored.view(x.shape)
                prefix.append((stored, stored.float() * scale, scale))
            else:
                prefix.append((x, x.float(), None))
        (k_cache, k_deq, k_scale), (v_cache, v_deq, v_scale) = prefix

        # The backend's tree mask: per request, `width` rows of prefix + width
        # columns; every node sees the whole prefix.
        visible, mask_starts = [], [0]
        for prefix_len in prefix_lens:
            rows = torch.ones(width, prefix_len + width, dtype=torch.bool)
            rows[:, prefix_len:] = (
                torch.ones(width, width, dtype=torch.bool).tril()
                if chain
                else _tree_rows(width, rng)
            )
            visible.append(rows.to(_DEVICE))
            mask_starts.append(mask_starts[-1] + rows.numel())

        backend = object.__new__(AiterAttnBackend)
        backend.use_mla = False
        backend.kv_cache_is_vectorized_5d = False
        backend.use_triton_unified_attention = False
        backend._use_unified_verify = False
        backend.dcp_world_size = 1
        backend.kv_cache_dtype = fp8_dtype if fp8_cache else torch.bfloat16
        backend.input_dtype = torch.bfloat16
        backend.page_size = 1
        backend.logits_soft_cap = 0.0
        backend.q_scale = torch.ones(1, dtype=torch.float32, device=_DEVICE)
        backend.k_scale = torch.ones(1, dtype=torch.float32, device=_DEVICE)
        backend.v_scale = torch.ones(1, dtype=torch.float32, device=_DEVICE)
        backend.token_to_kv_pool = _FakeKVPool(k_cache, v_cache)
        backend.extend_attention_fwd = extend_attention_fwd
        backend.use_verify_splitkv_tree = split_kv_tree
        answers = []

        def recording_verify_splitkv_fwd(*args, **kwargs):
            answers.append((verify_splitkv_fwd(*args, **kwargs), kwargs))
            return answers[-1][0]

        backend.verify_splitkv_fwd = recording_verify_splitkv_fwd
        backend.forward_metadata = SimpleNamespace(
            qo_indptr=torch.arange(
                0, (batch + 1) * width, width, dtype=torch.int32, device=_DEVICE
            ),
            kv_indptr=torch.tensor(offsets, dtype=torch.int32, device=_DEVICE),
            kv_indices=torch.arange(offsets[-1], dtype=torch.int32, device=_DEVICE),
            custom_mask=torch.cat([rows.flatten() for rows in visible]).to(torch.uint8),
            mask_indptr=torch.tensor(mask_starts, dtype=torch.int64, device=_DEVICE),
            max_extend_len=width,
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=_NUM_Q_HEADS,
            tp_k_head_num=_NUM_KV_HEADS,
            tp_v_head_num=_NUM_KV_HEADS,
            qk_head_dim=_HEAD_DIM,
            v_head_dim=_HEAD_DIM,
            head_dim=_HEAD_DIM,
            k_scale=k_scale,
            v_scale=v_scale,
            k_scale_float=k_scale.item() if fp8_cache else None,
            v_scale_float=v_scale.item() if fp8_cache else None,
            sliding_window_size=-1,
            scaling=_SCALING,
            logit_cap=0.0,
            xai_temperature_len=-1,
            is_cross_attention=False,
        )
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            attn_attend_prefix_cache=False,
            out_cache_loc=None,
        )

        out = backend.forward_extend(
            q, k_draft, v_draft, layer, forward_batch, save_kv_cache=False
        )

        expected = torch.cat(
            [
                _reference_attention(
                    q[b * width : (b + 1) * width],
                    torch.cat([k_deq[s:e], k_draft[b * width : (b + 1) * width]]),
                    torch.cat([v_deq[s:e], v_draft[b * width : (b + 1) * width]]),
                    visible[b],
                )
                for b, (s, e) in enumerate(zip(offsets, offsets[1:]))
            ]
        )
        out = out.view(-1, _NUM_Q_HEADS, _HEAD_DIM).float()
        self.assertTrue(bool(torch.isfinite(out).all()))
        return out, expected, answers

    def test_tree_verify_runs_split_kv(self):
        out, expected, answers = self._run(fp8_cache=False)
        ((ran, options),) = answers
        self.assertTrue(ran)
        self.assertTrue(options["tree_mask"])
        # Sized by the batches that ran, not by a request pool.
        self.assertNotIn("max_bs", options)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=1e-2)

    def test_chain_verify_runs_split_kv(self):
        # Without the unified verify a top-k 1 chain takes the same path under
        # its (causal) mask.
        out, expected, answers = self._run(fp8_cache=False, chain=True)
        self.assertEqual([ran for ran, _ in answers], [True])
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=1e-2)

    def test_tree_verify_over_fp8_cache_keeps_extend_kernel(self):
        out, expected, answers = self._run(fp8_cache=True)
        self.assertEqual([ran for ran, _ in answers], [False])
        # The fp8 rounding of q leaves a few percent of error; a tree mask or a
        # KV scale that is not applied is off by far more.
        rel_err = ((out - expected).norm() / expected.norm()).item()
        self.assertLess(rel_err, 0.15, f"relative L2 error {rel_err:.4f}")

    def test_tree_verify_without_split_kv(self):
        # SGLANG_ROCM_SPLITKV_VERIFY_TREE=0, or not gfx95x.
        out, expected, answers = self._run(fp8_cache=False, split_kv_tree=False)
        self.assertEqual(answers, [])
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
