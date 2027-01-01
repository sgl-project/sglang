# SPDX-License-Identifier: Apache-2.0
"""ulysses_comm_quantization: validation and the per-request switch."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.distributed.device_communicators import ipc_a2a_multi
from sglang.multimodal_gen.runtime.layers.attention import layer as attention_layer
from sglang.multimodal_gen.runtime.layers.attention.parallel import (
    ulysses_fp8_exchange,
)
from sglang.multimodal_gen.runtime.layers.attention.parallel.ulysses_fp8_exchange import (
    Fp8ExchangeFormat,
    request_wants_fp8_exchange,
    set_high_precision_comm,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    set_forward_context,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


def _cuda_shard(ptr=0x1000, *, strides=(8192, 512, 128, 1)):
    return SimpleNamespace(
        is_cuda=True,
        dtype=torch.bfloat16,
        shape=(1, 16, 4, 128),
        stride=lambda dim=None: strides if dim is None else strides[dim],
        device=torch.device("cuda:0"),
        data_ptr=lambda: ptr,
    )


# Fresh objects at fixed pointers mirror Wan rebuilding views after yielding.
def _qkv_shards():
    return _cuda_shard(0x1000), _cuda_shard(0x2000), _cuda_shard(0x3000)


def _make_usp_attention(
    *,
    mode="ulysses",
    backend=AttentionBackendEnum.FA,
    offer=None,
):
    attn = attention_layer.USPAttention.__new__(attention_layer.USPAttention)
    attn.skip_sequence_parallel = False
    attn.enable_packed_qkv_input_a2a = False
    attn.sp_attention_mode = mode
    attn.backend = backend
    attn.causal = False
    attn.softmax_scale = None
    attn._pipeline_declined = set()
    attn.attn_impl = SimpleNamespace(
        forward=lambda q, k, v, meta: "bf16",
        ulysses_qkv_format=offer,
    )
    return attn


@contextmanager
def _cuda_vote_env(
    capability=(8, 9),
    group_ok=True,
    *,
    hip=None,
    compiling=False,
    capturing=False,
):
    votes = []

    def vote(key, local_ok, group, device):
        votes.append((key, local_ok, group, device))
        return local_ok and group_ok

    with (
        patch.object(envs, "SGLANG_DIFFUSION_FLASHINFER_ULYSSES", False),
        patch.object(torch.version, "hip", hip),
        patch.object(torch.cuda, "get_device_capability", return_value=capability),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=capturing),
        patch.object(torch.compiler, "is_compiling", return_value=compiling),
        patch.object(
            ulysses_fp8_exchange,
            "get_sp_group",
            lambda: SimpleNamespace(ulysses_group="ulysses"),
        ),
        patch.object(ulysses_fp8_exchange, "group_agrees", side_effect=vote),
    ):
        yield votes


@contextmanager
def _wan_fp8_env(
    *,
    groups=-1,
    quant="fp8",
    cap=(8, 9),
    group_ok=True,
    high_comm=False,
    pipelined="pipelined",
    capturing=False,
):
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(ulysses_comm_quantization=quant),
        extra={},
    )
    set_high_precision_comm(high_comm)
    try:
        with (
            patch.multiple(
                attention_layer,
                get_sequence_parallel_world_size=lambda: 2,
                get_ulysses_parallel_world_size=lambda: 2,
                get_ring_parallel_world_size=lambda: 1,
                get_sp_group=lambda: SimpleNamespace(ulysses_group="ulysses"),
                ulysses_attention_in_format=lambda fmt, q, k, v: (
                    "fp8" if isinstance(fmt, Fp8ExchangeFormat) else fmt
                ),
                _usp_input_all_to_all_qkv=lambda q, k, v: (q, k, v),
                _usp_output_all_to_all=lambda out, head_dim=2: out,
            ),
            patch.object(
                ipc_a2a_multi,
                "ulysses_pipelined_attention",
                lambda *args, **kwargs: pipelined,
            ),
            patch.object(envs, "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", groups),
            patch.object(envs, "SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT", True),
            set_forward_context(0, None, forward_batch=batch),
            _cuda_vote_env(cap, group_ok, capturing=capturing) as votes,
            patch.object(
                Fp8ExchangeFormat, "supports", wraps=Fp8ExchangeFormat.supports
            ) as supports_spy,
        ):
            yield supports_spy, votes
    finally:
        set_high_precision_comm(False)


class TestUlyssesCommQuantization(unittest.TestCase):
    def test_values(self):
        SamplingParams(prompt="p")
        SamplingParams(prompt="p", ulysses_comm_quantization="fp8")
        SamplingParams(prompt="p", ulysses_comm_quantization="fp8", quality="high")
        with self.assertRaises(ValueError):
            SamplingParams(prompt="p", ulysses_comm_quantization="int8")
        with self.assertRaises(ValueError):
            SamplingParams(prompt="p", ulysses_comm_quantization="fp8", quality="exact")

    def test_request_switch(self):
        self.addCleanup(set_high_precision_comm, False)
        self.assertFalse(request_wants_fp8_exchange())
        for value, wanted in ((None, False), ("fp8", True)):
            batch = SimpleNamespace(
                sampling_params=SimpleNamespace(ulysses_comm_quantization=value)
            )
            with set_forward_context(0, None, forward_batch=batch):
                self.assertEqual(request_wants_fp8_exchange(), wanted)
                set_high_precision_comm(True)
                self.assertFalse(request_wants_fp8_exchange())
                set_high_precision_comm(False)
                self.assertEqual(request_wants_fp8_exchange(), wanted)
        with set_forward_context(0, None):
            self.assertFalse(request_wants_fp8_exchange())

    def test_supports_preconditions(self):
        """Rank-consistent preconditions reject before any collective vote."""
        q = _cuda_shard()
        for world, kwargs in (
            (1, {}),
            (2, {"hip": "6.0"}),
            (2, {"compiling": True}),
            (2, {"capturing": True}),
        ):
            with self.subTest(world=world, **kwargs), _cuda_vote_env(**kwargs) as votes:
                self.assertFalse(Fp8ExchangeFormat.supports(q, q, q, world))
                self.assertEqual(votes, [])

    def test_wan_fp8_probe_matrix(self):
        """Each Wan attention path probes FP8 at most once and selects the right format."""
        q1, k1, v1 = _qkv_shards()
        q2, k2, v2 = _qkv_shards()
        cases = (
            ("fp8_default_yields", {}, {}, (1, 0), "fp8", True),
            ("pg0_skips_shortcut", {}, {"groups": 0}, (0, 1), "fp8", True),
            (
                "non_pipelined_backend",
                {"backend": AttentionBackendEnum.TORCH_SDPA},
                {},
                (0, 1),
                "fp8",
                True,
            ),
            (
                "backend_format_priority",
                {
                    "backend": AttentionBackendEnum.FP8_FA_SM120,
                    "offer": lambda *_: "backend_fmt",
                },
                {},
                (0, 0),
                "backend_fmt",
                None,
            ),
            (
                "below_sm89_keeps_pipeline",
                {},
                {"cap": (8, 6)},
                (1, 0),
                "pipelined",
                False,
            ),
            (
                "mixed_group_keeps_pipeline",
                {},
                {"cap": (9, 0), "group_ok": False},
                (1, 0),
                "pipelined",
                True,
            ),
            (
                "vetoed_pipeline_declined",
                {},
                {"cap": (8, 6), "pipelined": None},
                (1, 0),
                "bf16",
                False,
            ),
            ("high_precision_step", {}, {"high_comm": True}, (0, 0), "pipelined", None),
            ("bf16_default", {}, {"quant": None}, (0, 0), "pipelined", None),
            ("kv_gather_mode", {"mode": "kv_gather"}, {}, (0, 0), "pipelined", None),
            ("graph_capture_falls_back", {}, {"capturing": True}, (0, 1), "bf16", None),
        )
        for name, attn_kw, env_kw, want_calls, want_out, want_vote in cases:
            with self.subTest(case=name), _wan_fp8_env(**env_kw) as (spy, votes):
                attn = _make_usp_attention(**attn_kw)
                out = attn.forward_qk_filled(q1, k1, v1, None)
                qk_calls = spy.call_count
                # At most one pipeline capture check and one per FP8 probe.
                self.assertLessEqual(
                    torch.cuda.is_current_stream_capturing.call_count, 1 + qk_calls
                )
                if want_out == "pipelined":
                    self.assertEqual(out, "pipelined")
                    self.assertIsNone(attn._fp8_exchange_decision)
                else:
                    self.assertIsNone(out)
                    self.assertEqual(attn.forward(q2, k2, v2), want_out)
                fwd_calls = spy.call_count - qk_calls
                self.assertEqual((qk_calls, fwd_calls), want_calls)
                self.assertEqual(
                    votes,
                    []
                    if want_vote is None
                    else [("ulysses_fp8_exchange", want_vote, "ulysses", q1.device)],
                )

    def test_fp8_decision_is_one_shot_and_layout_checked(self):
        """Handoff is consumed on the next forward() and never reused across layouts."""
        q1, k1, v1 = _qkv_shards()
        q2, k2, v2 = _qkv_shards()
        q_bad_stride = _cuda_shard(0x1000, strides=(8192, 512, 1, 128))

        with self.subTest("one_shot"), _wan_fp8_env() as (spy, _):
            attn = _make_usp_attention()
            self.assertIsNone(attn.forward_qk_filled(q1, k1, v1, None))
            self.assertEqual(attn.forward(q2, k2, v2), "fp8")
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(attn.forward(q2, k2, v2), "fp8")
            self.assertEqual(spy.call_count, 2)

        with (
            self.subTest("same_ptr_incompatible_stride"),
            _wan_fp8_env(pipelined=None) as (spy, _),
        ):
            attn = _make_usp_attention()
            self.assertIsNone(attn.forward_qk_filled(q1, k1, v1, None))
            self.assertEqual(attn.forward(q_bad_stride, k2, v2), "bf16")
            self.assertEqual(spy.call_count, 2)

        with self.subTest("early_exit_forward_clears"), _wan_fp8_env() as (spy, _):
            attn = _make_usp_attention()
            self.assertIsNone(attn.forward_qk_filled(q1, k1, v1, None))
            self.assertEqual(
                attn.forward(q2, k2, v2, skip_sequence_parallel_override=True), "bf16"
            )
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(attn.forward(q2, k2, v2), "fp8")
            self.assertEqual(spy.call_count, 2)

        with self.subTest("non_yielding_shortcut_clears"), _wan_fp8_env() as (spy, _):
            attn = _make_usp_attention()
            self.assertIsNone(attn.forward_qk_filled(q1, k1, v1, None))
            with patch.object(envs, "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", 0):
                self.assertIsNone(attn.forward_qk_filled(q1, k1, v1, None))
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(attn.forward(q2, k2, v2), "fp8")
            self.assertEqual(spy.call_count, 2)


if __name__ == "__main__":
    unittest.main()
