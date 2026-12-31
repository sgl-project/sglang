"""gfx1250 Gluon per-tensor FP8 MoE GEMM, driven through the GPT-OSS backend.

Guards the expert-parallel contract on gpt-oss's hidden and intermediate size
(2880, not a multiple of the 256/128 K tiles): every gate this rank owns matches
an fp32 reference built from the same FP8 operands, on EP ranks 0 and 1 and on
every block_m the routing picks; tokens routed only to the other rank, and
padded tokens past num_token_non_padded, contribute exactly zero.
"""

import functools
import types
import unittest

import torch

from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, empty_gpu_cache

register_amd_ci(est_time=120, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

_HIDDEN = 2880
_INTERMEDIATE = 2880
_NUM_EXPERTS = 16
_EP_SIZE = 2
_LOCAL_EXPERTS = _NUM_EXPERTS // _EP_SIZE
_TOP_K = 4
_ALPHA = 1.702
_LIMIT = 7.0
# block_m follows n_gates // num_experts: 16, 16, 16, 32, 64 and 128.
_NUM_TOKENS = (1, 5, 33, 130, 250, 600)
_NUM_PADDED = 3
_PADDED_INTERMEDIATE = 2944


def _gfx1250_ready() -> bool:
    if not (torch.cuda.is_available() and is_hip() and is_gfx1250_supported()):
        return False
    from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import (
        _import_aiter_w4a8,
    )

    return _import_aiter_w4a8() is not None


def _quantize_per_expert(w: torch.Tensor):
    scale = w.abs().amax(dim=(1, 2)).clamp(min=1e-12) / 448.0
    q = (w / scale[:, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale.float()


def _dequant(t_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return t_fp8.float() * scale.float().reshape(-1)[0]


@functools.lru_cache(maxsize=1)
def _weights():
    gen = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape, std):
        return torch.randn(*shape, generator=gen, device="cuda") * std

    w13, w13_scale = _quantize_per_expert(
        randn(_NUM_EXPERTS, 2 * _INTERMEDIATE, _HIDDEN, std=_HIDDEN**-0.5)
    )
    w2, w2_scale = _quantize_per_expert(
        randn(_NUM_EXPERTS, _HIDDEN, _INTERMEDIATE, std=_INTERMEDIATE**-0.5)
    )
    b13 = randn(_NUM_EXPERTS, 2 * _INTERMEDIATE, std=0.1)
    b2 = randn(_NUM_EXPERTS, _HIDDEN, std=0.1)
    return w13, w13_scale, b13, w2, w2_scale, b2


def _aiter_padded(w13: torch.Tensor, w2: torch.Tensor):
    # AITER zero-pads w13 rows (2 * 2880 -> 5888) and w2 columns (2880 -> 2944);
    # float8 has no F.pad, so copy into zeros. The bias keeps its 5760 width.
    padded_w13 = torch.zeros(
        w13.shape[0],
        2 * _PADDED_INTERMEDIATE,
        w13.shape[2],
        dtype=w13.dtype,
        device=w13.device,
    )
    padded_w13[:, : w13.shape[1]] = w13
    padded_w2 = torch.zeros(
        w2.shape[0], w2.shape[1], _PADDED_INTERMEDIATE, dtype=w2.dtype, device=w2.device
    )
    padded_w2[:, :, : w2.shape[2]] = w2
    return padded_w13, padded_w2


def _backend(ep_rank: int, *, padded: bool = False):
    from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import (
        _import_aiter_w4a8,
    )
    from sglang.srt.layers.moe.gpt_oss_fp8_gluon import GptOssFp8GluonMoeBackend

    w13, w13_scale, b13, w2, w2_scale, b2 = _weights()
    local = slice(ep_rank * _LOCAL_EXPERTS, (ep_rank + 1) * _LOCAL_EXPERTS)
    local_w13, local_w2 = w13[local], w2[local]
    if padded:
        local_w13, local_w2 = _aiter_padded(local_w13, local_w2)
    backend = GptOssFp8GluonMoeBackend()
    backend.layer = types.SimpleNamespace(layer_id=1)
    backend.experts = types.SimpleNamespace(
        w13_weight=local_w13,
        w2_weight=local_w2,
        w13_weight_scale=w13_scale[local],
        w2_weight_scale=w2_scale[local],
        w13_weight_bias=b13[local],
        w2_weight_bias=b2[local],
        w13_input_scale=None,
        w2_input_scale=None,
    )
    backend.top_k = _TOP_K
    backend.num_experts = _NUM_EXPERTS
    backend.num_local_experts = _LOCAL_EXPERTS
    backend.ep_rank = ep_rank
    backend.alpha = _ALPHA
    backend.limit = _LIMIT
    backend.routing_mod = _import_aiter_w4a8()[0]
    backend.prepare_weights()
    return backend


def _routing(num_tokens: int, ep_rank: int):
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    topk_ids = torch.argsort(
        torch.rand(num_tokens, _NUM_EXPERTS, generator=gen, device="cuda"), dim=-1
    )[:, :_TOP_K].to(torch.int32)
    # Token 0 routes only to the other rank's experts.
    remote = (1 - ep_rank) * _LOCAL_EXPERTS
    topk_ids[0] = torch.arange(remote, remote + _TOP_K, device="cuda")
    topk_weights = torch.softmax(
        torch.randn(num_tokens, _TOP_K, generator=gen, device="cuda"), dim=-1
    )
    return topk_weights, topk_ids


def _reference(x, topk_weights, topk_ids, num_valid, ep_rank):
    from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant

    w13, w13_scale, b13, w2, w2_scale, b2 = _weights()
    x_dq = _dequant(*scaled_fp8_quant(x))
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    per_expert = []
    for e in range(ep_rank * _LOCAL_EXPERTS, (ep_rank + 1) * _LOCAL_EXPERTS):
        tokens, slots = (topk_ids[:num_valid] == e).nonzero(as_tuple=True)
        if tokens.numel() == 0:
            continue
        h = x_dq[tokens] @ (w13[e].float() * w13_scale[e]).T + b13[e]
        gate = h[:, 0::2].clamp(max=_LIMIT)
        up = h[:, 1::2].clamp(-_LIMIT, _LIMIT)
        s = gate * torch.sigmoid(_ALPHA * gate)
        per_expert.append((e, tokens, slots, (s * (up + 1)).to(torch.bfloat16)))
    if not per_expert:
        return out
    # One per-tensor scale over every local gate, as the backend quantizes it.
    acts_dq = _dequant(
        *scaled_fp8_quant(torch.cat([act for *_, act in per_expert]))
    ).split([act.shape[0] for *_, act in per_expert])
    for (e, tokens, slots, _), act in zip(per_expert, acts_dq):
        y = act @ (w2[e].float() * w2_scale[e]).T + b2[e]
        out.index_add_(0, tokens, topk_weights[tokens, slots, None] * y)
    return out


@unittest.skipUnless(_gfx1250_ready(), "requires one gfx1250 GPU with aiter routing")
class TestGluonMoeGfx1250(CustomTestCase):
    @classmethod
    def tearDownClass(cls):
        _weights.cache_clear()
        empty_gpu_cache()
        super().tearDownClass()

    def test_ep_rank_output_matches_reference(self):
        for ep_rank in range(_EP_SIZE):
            backend = _backend(ep_rank)
            for num_tokens in _NUM_TOKENS:
                with self.subTest(ep_rank=ep_rank, num_tokens=num_tokens):
                    self._check(backend, ep_rank, num_tokens)

    def test_aiter_padded_layout_matches_reference(self):
        """With AITER padding on (w13 rows 5888, w2 columns 2944, bias 5760) the
        backend must give the same result as the unpadded reference."""
        for ep_rank in range(_EP_SIZE):
            backend = _backend(ep_rank, padded=True)
            self.assertEqual(backend.intermediate_size, _PADDED_INTERMEDIATE)
            for num_tokens in (5, 250):
                with self.subTest(ep_rank=ep_rank, num_tokens=num_tokens):
                    self._check(backend, ep_rank, num_tokens)

    def _check(self, backend, ep_rank, num_tokens):
        name = f"ep_rank{ep_rank}_m{num_tokens}"
        num_valid = (
            num_tokens - _NUM_PADDED if num_tokens > 2 * _NUM_PADDED else num_tokens
        )
        gen = torch.Generator(device="cuda").manual_seed(1000 + num_tokens)
        x = torch.randn(num_tokens, _HIDDEN, generator=gen, device="cuda").to(
            torch.bfloat16
        )
        topk_weights, topk_ids = _routing(num_tokens, ep_rank)
        # TopK writes -1 into the ids of padded rows.
        topk_ids[num_valid:] = -1

        output = backend._run_experts(
            hidden_states=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            num_token_non_padded=torch.tensor([num_valid], device="cuda"),
        )
        torch.cuda.synchronize()
        self.assertEqual(output.shape, x.shape)
        self.assertEqual(output.dtype, torch.bfloat16)

        start = ep_rank * _LOCAL_EXPERTS
        has_local = ((topk_ids >= start) & (topk_ids < start + _LOCAL_EXPERTS)).any(-1)
        has_local[num_valid:] = False
        no_local_valid = ~has_local
        no_local_valid[num_valid:] = False
        # The EP all-reduce adds these rows from every rank, so they must be zero.
        self.assertTrue(bool(no_local_valid[0]), name)
        self.assertEqual(output[no_local_valid].abs().max().item(), 0.0, name)
        # Padded gates are masked like non-local ones: no expert work, zero output.
        if num_valid < num_tokens:
            self.assertEqual(output[num_valid:].abs().max().item(), 0.0, name)
        if not has_local.any():
            return

        expected = _reference(x, topk_weights, topk_ids, num_valid, ep_rank)[has_local]
        actual = output[has_local].float()
        self.assertTrue(torch.isfinite(actual).all().item(), name)
        rms = expected.square().mean().sqrt().item()
        self.assertGreater(rms, 0, name)
        err = (actual - expected).abs()
        relative_rmse = err.square().mean().sqrt().item() / rms
        relative_max = err.max().item() / rms
        outliers = (err > 0.05 * rms + 0.05 * expected.abs()).float().mean().item()
        print(
            f"NUMERICS {name}: relative_rmse={relative_rmse:.6g} "
            f"relative_max={relative_max:.6g} outlier_fraction={outliers:.3g}"
        )
        # Measured on MI455X: rmse <= 0.0087, max <= 0.075 rms, outliers <= 3e-6.
        # A per-element bound alone is flaky: an intermediate value that rounds to
        # the adjacent FP8 step in the kernel but not the reference moves a few outputs.
        self.assertLess(relative_rmse, 0.015, name)
        self.assertLess(relative_max, 0.15, name)
        self.assertLess(outliers, 1e-4, name)


if __name__ == "__main__":
    unittest.main(verbosity=3)
