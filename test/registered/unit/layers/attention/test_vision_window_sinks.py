"""Packed vision attention must honor local windows and value-less per-head sinks."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention import vision
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


def _reference(q, k, v, cu, window, sinks, scale):
    pos = torch.arange(len(q), device=q.device)
    segment = torch.bucketize(pos, cu[1:], right=True)
    keep = segment[:, None] == segment
    left, right = window
    if left >= 0:
        keep &= pos[:, None] - pos <= left
    if right >= 0:
        keep &= pos - pos[:, None] <= right
    q, k, v = (x.float().transpose(0, 1) for x in (q, k, v))
    logits = (q @ k.transpose(1, 2) * scale).masked_fill(~keep, -torch.inf)
    if sinks is not None:
        extra = sinks.float()[:, None, None].expand(-1, len(pos), 1)
        logits = torch.cat((logits, extra), dim=-1)
        v = F.pad(v, (0, 0, 0, 1))
    return (logits.softmax(-1) @ v).transpose(0, 1)


class TestVisionWindowSinks(CustomTestCase):
    def _check_backend(self, backend, device="cpu"):
        # A non-aligned second segment spans three 128-key tiles.
        cu = torch.tensor([0, 5, 266, 269], dtype=torch.int32, device=device)
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        gen = torch.Generator().manual_seed(42)
        q, k, v = torch.randn(269, 3, 4, 64, generator=gen).to(device, dtype).unbind(1)
        sinks = torch.tensor([-4, 0, 3, 7], dtype=dtype, device=device)
        args = dict(bsz=1, seq_len=len(q), cu_seqlens=cu, softmax_scale=0.1875)
        for window, sink in (
            ((-1, -1), None),
            ((2, 2), None),
            ((1, 0), None),
            ((-1, 3), None),
            ((-1, -1), sinks),
            ((3, 1), sinks),
            ((0, -1), sinks),
        ):
            with self.subTest(window=window, sink=sink is not None):
                actual = backend(q, k, v, **args, window_size=window, s_aux=sink)
                expected = _reference(q, k, v, cu, window, sink, 0.1875)
                tol = 2e-5 if device == "cpu" else 2e-2
                torch.testing.assert_close(actual.float(), expected, atol=tol, rtol=tol)

    def test_sdpa(self):
        backend = vision.VisionSdpaAttention(
            head_dim=64,
            num_heads=4,
            num_kv_heads=4,
            flatten_batch=True,
            softmax_scale=0.1875,
        )
        self._check_backend(backend)

    def test_sdpa_masked_rows_and_padding(self):
        backend = vision.VisionSdpaAttention(head_dim=8, num_heads=4, num_kv_heads=2)
        q = torch.ones(8, 4, 8)
        k = torch.zeros(8, 2, 8)
        v = torch.arange(8.0).view(8, 1, 1).expand_as(k)
        cu = torch.tensor([0, 2, 6])
        mask = torch.ones(2, 1, 4, 4, dtype=torch.bool)
        mask[1, :, 1] = False
        for m in (
            mask,
            torch.zeros_like(mask, dtype=torch.float).masked_fill(~mask, -torch.inf),
        ):
            out = backend(
                q, k, v, bsz=2, cu_seqlens=cu, attention_mask=m, window_size=(0, 0)
            )
            torch.testing.assert_close(
                out[:, 0, 0], torch.tensor([0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 6.0, 7.0])
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_triton(self):
        self._check_backend(vision.VisionTritonAttention(), "cuda")

    def test_cuda_backend_guards(self):
        def attend(q, k, v, *args, **kwargs):
            return F.scaled_dot_product_attention(
                *(x.transpose(0, 1) for x in (q, k, v))
            ).transpose(0, 1)

        def tuple_output(*args, **kwargs):
            return (attend(*args, **kwargs), None)

        q = torch.zeros(2, 1, 8)
        v = torch.arange(16.0).reshape_as(q)
        cu = torch.tensor([0, 2], dtype=torch.int32)
        meta = vision.prepare_flashinfer_cudnn_vision_attention_metadata(
            cu, q.device, elem_per_token=8
        )
        args = dict(bsz=1, seq_len=2, cu_seqlens=cu, forward_metadata=meta)
        with (
            patch.multiple(
                vision,
                create=True,
                _is_cuda=True,
                flash_attn_func=attend,
                _is_fa3_supported=lambda: False,
                cudnn_batch_prefill_with_kv_cache=tuple_output,
            ),
            patch.object(torch.ops.aten, "_flash_attention_forward", tuple_output),
        ):
            for name in ("flashinfer_cudnn", "fa3", "fa2"):
                backend = vision.QKV_BACKEND_IMPL[name]()
                # CUDA FA3 falls back to FA2, which still handles windows.
                options = {"s_aux": torch.zeros(1)}
                if name != "fa3":
                    options["window_size"] = (0, 1)
                for key, value in options.items():
                    with (
                        self.subTest(name=name, key=key),
                        self.assertRaisesRegex(NotImplementedError, f"{name}.*{key}"),
                    ):
                        backend(q, q, v, **args, **{key: value})
                for window in (None, (-1, -1)):
                    out = backend(q, q, v, **args, window_size=window, s_aux=None)
                    torch.testing.assert_close(out, v.mean(0).expand_as(q))


if __name__ == "__main__":
    unittest.main(verbosity=3)
