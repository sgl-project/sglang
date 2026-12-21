"""Unit tests for sglang.srt.hardware_backend.npu.modules.deepseek_v2_attention_mla_npu.

Covers DCP extend metadata/padding helpers, ModelSlim KV scheme wiring,
interleaved RoPE, and the MHA/MLA/DSA prepare and core forward paths using
stubbed NPU/kernel boundaries.
"""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.dcp_extend_gather import (  # noqa: E402
    NPUDecodeContextParallelMetadata,
)
from sglang.srt.hardware_backend.npu.modules import (  # noqa: E402
    deepseek_v2_attention_mla_npu as mod,
)
from sglang.srt.layers.dcp.metadata import (  # noqa: E402
    DecodeContextParallelMetadata,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402

_TOKENS = 2
_Q_LORA = 4
_KV_LORA = 4
_ROPE = 4
_NOPE = 4
_HEAD_DIM = _NOPE + _ROPE
_V_DIM = 4
_HEADS = 1
_DTYPE = torch.bfloat16


def _zeros(*shape):
    return torch.zeros(*shape, dtype=_DTYPE)


class _Proj:
    """Linear stand-in recording its last input and returning ``(output, None)``."""

    def __init__(self, out_dim):
        self.out_dim = out_dim
        self.last_input = None

    def __call__(self, x):
        self.last_input = x
        return (
            torch.zeros(x.shape[0], self.out_dim, dtype=_DTYPE),
            None,
        )


class _Norm:
    variance_epsilon = 1e-6

    def __init__(self):
        self.weight = _zeros(_KV_LORA)

    def __call__(self, x):
        return x


class _KVPool:
    def __init__(self):
        self.set_calls = []

    def set_kv_buffer(self, *args, **kwargs):
        self.set_calls.append((args, kwargs))


def _module(**attrs) -> Any:
    """An attention-module double shared across MHA/MLA/DSA tests."""
    m = SimpleNamespace(
        q_lora_rank=_Q_LORA,
        kv_lora_rank=_KV_LORA,
        qk_rope_head_dim=_ROPE,
        qk_nope_head_dim=_NOPE,
        qk_head_dim=_HEAD_DIM,
        v_head_dim=_V_DIM,
        num_local_heads=_HEADS,
        layer_id=0,
        use_dsa=False,
        use_deepseek_yarn_rope=False,
        alt_stream=None,
        skip_topk=False,
        is_nextn=False,
        next_skip_topk=False,
        rotary_emb=None,
        attn_mqa=SimpleNamespace(),
        attn_mqa_for_dsa_token_shard=None,
        q_a_layernorm=_Norm(),
        kv_a_layernorm=_Norm(),
        q_b_proj=_Proj(_HEAD_DIM),
        kv_b_proj=_Proj(_HEADS * (_NOPE + _V_DIM)),
        fused_qkv_a_proj_with_mqa=_Proj(_Q_LORA + _KV_LORA + _ROPE),
        w_kc=_zeros(1, _NOPE, _KV_LORA),
        w_vc=_zeros(1, _KV_LORA, _V_DIM),
        o_proj=_Proj(6),
    )
    for key, value in attrs.items():
        setattr(m, key, value)
    return m


def _forward_batch(**attrs) -> Any:
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend_or_draft_extend_or_mixed=lambda: False),
        out_cache_loc=torch.arange(_TOKENS, dtype=torch.int64),
        attn_dcp_metadata=None,
    )
    for key, value in attrs.items():
        setattr(batch, key, value)
    return batch


def _dcp_backend():
    return SimpleNamespace(uses_dcp_partial_attention=lambda fb: False, page_size=1)


def _tp_context(latent_width):
    latent = torch.arange(_TOKENS * latent_width, dtype=torch.float32).reshape(
        _TOKENS, latent_width
    )
    return SimpleNamespace(
        fetch_qkv_latent=MagicMock(return_value=latent),
    )


class TestDsaDcpExtendGathersKv(CustomTestCase):
    def _backend(self, is_draft_worker=False):
        return SimpleNamespace(is_draft_worker=is_draft_worker)

    def test_true_when_plan_present(self):
        meta = NPUDecodeContextParallelMetadata(extend_gather_plan=object())
        fb = SimpleNamespace(attn_dcp_metadata=meta)
        with patch.object(
            mod.forward_context, "get_attn_backend", return_value=self._backend()
        ):
            self.assertTrue(mod._dsa_dcp_extend_gathers_kv(fb))

    def test_false_without_plan(self):
        meta = NPUDecodeContextParallelMetadata()
        fb = SimpleNamespace(attn_dcp_metadata=meta)
        with patch.object(
            mod.forward_context, "get_attn_backend", return_value=self._backend()
        ):
            self.assertFalse(mod._dsa_dcp_extend_gathers_kv(fb))

    def test_false_for_draft_worker(self):
        meta = NPUDecodeContextParallelMetadata(extend_gather_plan=object())
        fb = SimpleNamespace(attn_dcp_metadata=meta)
        with patch.object(
            mod.forward_context,
            "get_attn_backend",
            return_value=self._backend(is_draft_worker=True),
        ):
            self.assertFalse(mod._dsa_dcp_extend_gathers_kv(fb))

    def test_false_for_plain_metadata(self):
        fb = SimpleNamespace(attn_dcp_metadata=object())
        with patch.object(
            mod.forward_context, "get_attn_backend", return_value=self._backend()
        ):
            self.assertFalse(mod._dsa_dcp_extend_gathers_kv(fb))


class TestInitModelslimMlaKv(CustomTestCase):
    def test_skips_when_inapplicable(self):
        cases = [
            ("no_quant_config", None, False),
            ("non_modelslim_quant", "w8a8", False),
            ("dsa_enabled", "modelslim", True),
        ]
        for case, quant_name, use_dsa in cases:
            with self.subTest(case=case):
                init_kv = MagicMock()
                quant_config = (
                    None
                    if quant_name is None
                    else SimpleNamespace(
                        get_name=lambda name=quant_name: name,
                        init_kv_cache=init_kv,
                    )
                )
                m = SimpleNamespace(
                    quant_config=quant_config,
                    use_dsa=use_dsa,
                    attn_mha=SimpleNamespace(),
                )
                mod.init_modelslim_mla_kv(m, "p")
                self.assertFalse(hasattr(m.attn_mha, "scheme"))
                init_kv.assert_not_called()

    def test_installs_scheme(self):
        scheme = object()
        quant_config = SimpleNamespace(
            get_name=lambda: "modelslim",
            init_kv_cache=MagicMock(return_value=scheme),
        )
        m = SimpleNamespace(
            quant_config=quant_config,
            use_dsa=False,
            attn_mqa="mqa",
            kv_lora_rank=8,
            qk_rope_head_dim=4,
            attn_mha=SimpleNamespace(),
        )
        mod.init_modelslim_mla_kv(m, "p")
        self.assertIs(m.attn_mha.scheme, scheme)

    def test_none_scheme_leaves_mha(self):
        quant_config = SimpleNamespace(
            get_name=lambda: "modelslim",
            init_kv_cache=MagicMock(return_value=None),
        )
        m = SimpleNamespace(
            quant_config=quant_config,
            use_dsa=False,
            attn_mqa="mqa",
            kv_lora_rank=8,
            qk_rope_head_dim=4,
            attn_mha=SimpleNamespace(),
        )
        mod.init_modelslim_mla_kv(m, "p")
        self.assertFalse(hasattr(m.attn_mha, "scheme"))


class TestInterleavedRope(CustomTestCase):
    def test_applies_rope(self):
        t, h, d = 3, 2, 8
        q = torch.zeros(t, h, d, dtype=torch.bfloat16)
        k = torch.zeros(t, 1, d, dtype=torch.bfloat16)
        rotary = SimpleNamespace(
            position_cos=torch.zeros(t, d, dtype=torch.bfloat16),
            position_sin=torch.zeros(t, d, dtype=torch.bfloat16),
            get_cos_sin_with_position=MagicMock(),
        )
        seen_shapes = []

        def _fake_rope(x, cos, sin):
            seen_shapes.append((tuple(x.shape), tuple(cos.shape), tuple(sin.shape)))
            return x

        with patch.object(mod, "interleave_rope", side_effect=_fake_rope):
            q_out, k_out = mod._apply_interleaved_rope_with_half_output(
                rotary, torch.zeros(t, dtype=torch.int64), q, k
            )
        self.assertEqual(q_out.shape, (t, h, d))
        self.assertEqual(k_out.shape, (t, 1, d))
        self.assertEqual(
            seen_shapes,
            [
                ((t, h, 1, d), (t, 1, 1, d), (t, 1, 1, d)),
                ((t, 1, 1, d), (t, 1, 1, d), (t, 1, 1, d)),
            ],
        )
        rotary.get_cos_sin_with_position.assert_called_once()


class TestPrepareDcpExtendMetadata(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            patch.object(
                mod.forward_context,
                "get_attn_backend",
                return_value=SimpleNamespace(page_size=16),
            )
        )
        self.enterContext(
            patch.object(
                mod,
                "get_mla_dcp_backend",
                return_value=SimpleNamespace(is_draft_worker=False),
            )
        )

    def _m(self, use_dsa=True):
        return SimpleNamespace(
            use_dsa=use_dsa,
            config=SimpleNamespace(
                num_attention_heads=4, kv_lora_rank=8, qk_rope_head_dim=4
            ),
        )

    def test_not_dsa_returns_none(self):
        self.assertIsNone(
            mod.prepare_dcp_extend_metadata_npu(
                self._m(use_dsa=False), torch.bfloat16, 8, [4]
            )
        )

    def test_unsupported_dtype_returns_none(self):
        self.assertIsNone(
            mod.prepare_dcp_extend_metadata_npu(self._m(), torch.float32, 8, [4])
        )

    def test_gather_not_chosen_returns_none(self):
        parallel = SimpleNamespace(attn_dcp_size=2, attn_tp_size=1)
        with (
            patch.object(mod, "dcp_extend_gathers_kv", return_value=False),
            patch.object(mod.runtime_context, "get_parallel", return_value=parallel),
        ):
            self.assertIsNone(
                mod.prepare_dcp_extend_metadata_npu(self._m(), torch.bfloat16, 8, [4])
            )

    def test_metadata_none_returns_none(self):
        parallel = SimpleNamespace(attn_dcp_size=2, attn_tp_size=1)
        backend = SimpleNamespace(page_size=16)
        with (
            patch.object(mod, "dcp_extend_gathers_kv", return_value=True),
            patch.object(mod.runtime_context, "get_parallel", return_value=parallel),
            patch.object(mod.forward_context, "get_attn_backend", return_value=backend),
            patch.object(
                mod, "prepare_decode_context_parallel_metadata", return_value=None
            ),
        ):
            self.assertIsNone(
                mod.prepare_dcp_extend_metadata_npu(self._m(), torch.bfloat16, 8, [4])
            )

    def test_success_wraps_metadata(self):
        parallel = SimpleNamespace(attn_dcp_size=2, attn_tp_size=1)
        backend = SimpleNamespace(page_size=16)
        with (
            patch.object(mod, "dcp_extend_gathers_kv", return_value=True),
            patch.object(mod.runtime_context, "get_parallel", return_value=parallel),
            patch.object(mod.forward_context, "get_attn_backend", return_value=backend),
            patch.object(mod, "get_dsa_index_topk", return_value=2048),
            patch.object(
                mod,
                "prepare_decode_context_parallel_metadata",
                return_value=DecodeContextParallelMetadata(),
            ),
        ):
            out = mod.prepare_dcp_extend_metadata_npu(self._m(), torch.bfloat16, 8, [4])
        self.assertIsInstance(out, NPUDecodeContextParallelMetadata)


class TestPadDcpExtendSend(CustomTestCase):
    def test_lays_out_at_padded_offsets(self):
        shards = torch.arange(12).reshape(3, 4)
        plan = SimpleNamespace(send_rows=5, local_lens=[2, 1], padded_lens=[3, 2])
        send = mod._pad_dcp_extend_send(shards, plan)
        self.assertEqual(send.shape, (5, 4))
        self.assertTrue(torch.equal(send[0:2], shards[0:2]))
        self.assertEqual(send[2].abs().sum().item(), 0)
        self.assertTrue(torch.equal(send[3], shards[2]))


class TestForwardMhaPrepare(CustomTestCase):
    def _run(self, m):
        pool = _KVPool()

        def _concat(k_nope, k_pe, forward_batch):
            return torch.cat([k_nope, k_pe], dim=-1)

        m._concat_and_cast_mha_k = _concat
        with (
            patch.object(
                mod,
                "get_attn_tp_context",
                return_value=_tp_context(_Q_LORA + _HEAD_DIM),
            ),
            patch.object(mod, "get_token_to_kv_pool", return_value=pool),
        ):
            result = mod.forward_mha_prepare_npu(
                m,
                positions=torch.arange(_TOKENS),
                hidden_states=_zeros(_TOKENS, 8),
                forward_batch=_forward_batch(),
                zero_allocator="zero",
                input_on_attn_tp_slices=False,
            )
        return result, pool

    def test_lora_path_writes_kv_cache_and_returns_qkv(self):
        m = _module()
        (q, k, v, forward_batch), pool = self._run(m)

        self.assertEqual(tuple(q.shape), (_TOKENS, _HEADS, _HEAD_DIM))
        self.assertEqual(tuple(k.shape), (_TOKENS, 1, _HEAD_DIM))
        self.assertEqual(tuple(v.shape), (_TOKENS, _HEADS, _V_DIM))
        self.assertIsInstance(forward_batch, SimpleNamespace)
        # kv_quant_scheme is None, so the module itself owns the KV write.
        self.assertEqual(len(pool.set_calls), 1)
        self.assertIs(pool.set_calls[0][0][0], m)

    def test_non_lora_path_uses_projections(self):
        m = _module(
            q_lora_rank=None,
            q_proj=_Proj(_HEAD_DIM),
            kv_a_proj_with_mqa=_Proj(_KV_LORA + _ROPE),
        )
        (q, _, _, _), pool = self._run(m)

        self.assertEqual(tuple(q.shape), (_TOKENS, _HEADS, _HEAD_DIM))
        self.assertEqual(len(pool.set_calls), 1)


class TestForwardMhaCore(CustomTestCase):
    def _run(self, m, *, attn_out=None, gate=None):
        if attn_out is None:
            attn_out = _zeros(_TOKENS, _HEADS * _V_DIM)
        attn = MagicMock(return_value=attn_out)
        m.attn_mha = attn
        with patch.object(mod, "get_token_to_kv_pool", MagicMock()):
            out = mod.forward_mha_core_npu(
                m,
                q=_zeros(_TOKENS, _HEADS, _HEAD_DIM),
                k=_zeros(_TOKENS, 1, _HEAD_DIM),
                v=_zeros(_TOKENS, _HEADS, _V_DIM),
                forward_batch=_forward_batch(),
                gate=gate,
            )
        return out, attn

    def test_projects_attention_output(self):
        out, attn = self._run(_module())

        self.assertEqual(tuple(out.shape), (_TOKENS, 6))
        self.assertFalse(attn.call_args.kwargs["save_kv_cache"])

    def test_gate_is_applied_when_present(self):
        m = _module()
        m._apply_gated = lambda x, gate: x * gate
        gate = torch.full((_TOKENS, _HEADS * _V_DIM), 2.0, dtype=_DTYPE)
        attn_out = torch.ones(_TOKENS, _HEADS * _V_DIM, dtype=_DTYPE)

        out, _ = self._run(m, attn_out=attn_out, gate=gate)

        self.assertTrue(torch.equal(m.o_proj.last_input, gate))
        self.assertEqual(tuple(out.shape), (_TOKENS, 6))


class TestForwardMlaPrepare(CustomTestCase):
    def _run(self, m):
        with (
            patch.object(mod, "is_mla_preprocess_enabled", return_value=False),
            patch.object(
                mod,
                "get_attn_tp_context",
                return_value=_tp_context(_Q_LORA + _HEAD_DIM),
            ),
            patch.object(mod, "dsa_use_prefill_cp", return_value=False),
            patch.object(
                mod.forward_context,
                "get_attn_backend",
                return_value=SimpleNamespace(page_size=1),
            ),
            patch.object(mod, "get_mla_dcp_backend", return_value=_dcp_backend()),
        ):
            return mod.forward_mla_prepare_npu(
                m,
                positions=torch.arange(_TOKENS),
                hidden_states=_zeros(_TOKENS, 8),
                forward_batch=_forward_batch(),
                zero_allocator="zero",
                input_on_attn_tp_slices=False,
            )

    def test_unfused_split_projects_q(self):
        m = _module(_disable_npu_fused_split_qk_norm=True)

        (
            q_pe,
            k_pe,
            q_nope_out,
            k_nope,
            _,
            zero_allocator,
            _,
            topk_indices,
            q_descale,
        ) = self._run(m)

        self.assertEqual(tuple(q_pe.shape), (_TOKENS, _HEADS, _ROPE))
        self.assertEqual(tuple(k_pe.shape), (_TOKENS, 1, _ROPE))
        self.assertEqual(tuple(q_nope_out.shape), (_TOKENS, _HEADS, _KV_LORA))
        self.assertEqual(tuple(k_nope.shape), (_TOKENS, 1, _KV_LORA))
        self.assertEqual(zero_allocator, "zero")
        # No DSA indexer on this path.
        self.assertIsNone(topk_indices)
        self.assertIsNone(q_descale)

    def test_dsa_indexer_produces_topk(self):
        m = _module(_disable_npu_fused_split_qk_norm=True, use_dsa=True)
        m.indexer = MagicMock(return_value="topk")

        result = self._run(m)

        self.assertEqual(result[7], "topk")
        m.indexer.assert_called_once()


class TestForwardMlaCore(CustomTestCase):
    def _run(self, m, *, q_descale=None, gate=None, bmm_out=None):
        if bmm_out is None:
            bmm_out = _zeros(_TOKENS, _HEADS, _V_DIM)
        with (
            patch.object(mod, "get_mla_dcp_backend", return_value=_dcp_backend()),
            patch.object(
                mod.forward_context,
                "get_attn_backend",
                return_value=SimpleNamespace(page_size=1),
            ),
            patch.object(
                mod,
                "forward_mla_attention_npu",
                MagicMock(return_value=_zeros(_TOKENS, _HEADS, _KV_LORA)),
            ) as attention,
            patch.object(
                mod,
                "batch_matmul_transpose",
                MagicMock(return_value=bmm_out),
            ),
        ):
            out = mod.forward_mla_core_npu(
                m,
                q_pe=_zeros(_TOKENS, _HEADS, _ROPE),
                k_pe=_zeros(_TOKENS, 1, _ROPE),
                q_nope_out=_zeros(_TOKENS, _HEADS, _KV_LORA),
                k_nope=_zeros(_TOKENS, 1, _KV_LORA),
                forward_batch=_forward_batch(),
                zero_allocator="zero",
                positions=torch.arange(_TOKENS),
                topk_indices=None,
                q_descale=q_descale,
                gate=gate,
            )
        return out, attention

    def test_projects_attention_output(self):
        out, attention = self._run(_module())

        self.assertEqual(tuple(out.shape), (_TOKENS, 6))
        self.assertNotIn("topk_indices", attention.call_args.kwargs)
        self.assertNotIn("q_descale", attention.call_args.kwargs)

    def test_quantized_scheme_forwards_descale(self):
        m = _module(attn_mqa=SimpleNamespace(scheme=object()))
        descale = torch.ones(_TOKENS, 1, dtype=torch.float32)

        _, attention = self._run(m, q_descale=descale)

        self.assertIs(attention.call_args.kwargs["q_descale"], descale)

    def test_gate_is_applied_to_bmm_output(self):
        m = _module()
        m._apply_gated = lambda x, gate: x * gate
        gate = torch.full((_TOKENS, _HEADS * _V_DIM), 2.0, dtype=_DTYPE)
        bmm_out = torch.ones(_TOKENS, _HEADS, _V_DIM, dtype=_DTYPE)

        out, _ = self._run(m, gate=gate, bmm_out=bmm_out)

        self.assertTrue(torch.equal(m.o_proj.last_input, gate))
        self.assertEqual(tuple(out.shape), (_TOKENS, 6))


class TestForwardDsaPrepare(CustomTestCase):
    def _run(self, m, prev_topk: Any = None):
        with (
            patch.object(mod, "get_dsa_token_shard_plan", return_value=None),
            patch.object(mod, "is_mla_preprocess_enabled", return_value=False),
            patch.object(mod, "dsa_use_prefill_cp", return_value=False),
            patch.object(
                mod,
                "batch_matmul_transpose",
                MagicMock(
                    side_effect=lambda q, w, **kw: _zeros(_TOKENS, _HEADS, _KV_LORA)
                ),
            ),
            patch.object(
                mod.forward_context,
                "get_attn_backend",
                return_value=SimpleNamespace(page_size=1),
            ),
            patch.object(mod, "get_mla_dcp_backend", return_value=_dcp_backend()),
            patch.object(
                mod,
                "maybe_capture_indexer_topk",
                side_effect=lambda layer_id, topk: topk,
            ),
        ):
            return mod.forward_dsa_prepare_npu(
                m,
                positions=torch.arange(_TOKENS),
                hidden_states=_zeros(_TOKENS, 8),
                forward_batch=_forward_batch(),
                zero_allocator="zero",
                input_on_attn_tp_slices=False,
                prev_topk_indices=prev_topk,
            )

    def test_nope_layer_runs_indexer(self):
        m = _module()
        m.indexer = MagicMock(return_value="topk")

        (
            q_pe,
            k_pe,
            q_nope_out,
            k_nope,
            topk_indices,
            _,
            zero_allocator,
            _,
            mla_preprocess_used,
        ) = self._run(m)

        assert isinstance(q_pe, torch.Tensor)
        assert isinstance(k_pe, torch.Tensor)
        self.assertEqual(tuple(q_pe.shape), (_TOKENS, _HEADS, _ROPE))
        self.assertEqual(tuple(k_pe.shape), (_TOKENS, 1, _ROPE))
        self.assertEqual(tuple(q_nope_out.shape), (_TOKENS, _HEADS, _KV_LORA))
        self.assertEqual(tuple(k_nope.shape), (_TOKENS, 1, _KV_LORA))
        self.assertEqual(topk_indices, "topk")
        self.assertEqual(zero_allocator, "zero")
        self.assertFalse(mla_preprocess_used)
        m.indexer.assert_called_once()

    def test_skip_topk_reuses_previous_indices(self):
        m = _module(skip_topk=True)
        m.indexer = MagicMock(side_effect=AssertionError("indexer must not run"))

        result = self._run(m, prev_topk="previous-topk")

        self.assertEqual(result[4], "previous-topk")
        m.indexer.assert_not_called()


class TestDcpGatherExtendKv(CustomTestCase):
    def _metadata(self, plan) -> Any:
        return SimpleNamespace(
            extend_gather_plan=plan,
            dcp_local_prefix_kv_indices=torch.tensor([0, 1]),
        )

    def test_empty_plan_returns_empty_buffers(self):
        plan = SimpleNamespace(
            pieces=[], send_rows=0, scratch_rows=0, local_lens=[], padded_lens=[]
        )
        parallel = SimpleNamespace(dcp_size=1, dcp_group=MagicMock())

        with patch.object(mod.runtime_context, "get_parallel", return_value=parallel):
            out_nope, out_rope = mod._dcp_gather_extend_kv_npu(
                _module(),
                self._metadata(plan),
                _zeros(2, 1, _KV_LORA),
                _zeros(2, 1, _ROPE),
            )

        self.assertEqual(tuple(out_nope.shape), (0, 1, _KV_LORA))
        self.assertEqual(tuple(out_rope.shape), (0, 1, _ROPE))
        parallel.dcp_group.all_gather_into_tensor.assert_not_called()

    def test_piece_gathers_prefix_and_appends_extend(self):
        plan = SimpleNamespace(
            pieces=[
                SimpleNamespace(
                    send_start=0,
                    send_end=2,
                    extend_start=0,
                    extend_end=2,
                    out_start=0,
                    out_end=4,
                    index=torch.tensor([0, 1, 2, 3]),
                )
            ],
            send_rows=2,
            scratch_rows=4,
            local_lens=[2],
            padded_lens=[2],
        )
        prefix_nope = torch.arange(2 * _KV_LORA, dtype=_DTYPE).view(2, 1, _KV_LORA)
        prefix_rope = torch.ones(2, 1, _ROPE, dtype=_DTYPE)
        own_nope = torch.full((2, 1, _KV_LORA), 9.0, dtype=_DTYPE)
        own_rope = torch.full((2, 1, _ROPE), 3.0, dtype=_DTYPE)
        pool = SimpleNamespace(
            get_mla_kv_buffer=MagicMock(return_value=(prefix_nope, prefix_rope))
        )

        def _all_gather(output, send):
            output.copy_(send)

        parallel = SimpleNamespace(
            dcp_size=1,
            dcp_group=SimpleNamespace(all_gather_into_tensor=_all_gather),
        )

        with (
            patch.object(mod.runtime_context, "get_parallel", return_value=parallel),
            patch.object(mod, "get_token_to_kv_pool", return_value=pool),
        ):
            out_nope, out_rope = mod._dcp_gather_extend_kv_npu(
                _module(),
                self._metadata(plan),
                own_nope,
                own_rope,
            )

        self.assertEqual(tuple(out_nope.shape), (4, 1, _KV_LORA))
        self.assertEqual(tuple(out_rope.shape), (4, 1, _ROPE))
        self.assertTrue(torch.equal(out_nope[:2], prefix_nope))
        self.assertTrue(torch.equal(out_nope[2:], own_nope))
        self.assertTrue(torch.equal(out_rope[:2], prefix_rope))
        self.assertTrue(torch.equal(out_rope[2:], own_rope))

    def test_padding_path_pads_send_before_collective(self):
        plan = SimpleNamespace(
            pieces=[
                SimpleNamespace(
                    send_start=0,
                    send_end=3,
                    extend_start=0,
                    extend_end=1,
                    out_start=0,
                    out_end=3,
                    index=torch.tensor([0, 1, 3]),
                )
            ],
            send_rows=3,
            scratch_rows=4,
            local_lens=[2],
            padded_lens=[3],
        )
        prefix_nope = torch.arange(2 * _KV_LORA, dtype=_DTYPE).view(2, 1, _KV_LORA)
        prefix_rope = torch.ones(2, 1, _ROPE, dtype=_DTYPE)
        own_nope = torch.full((2, 1, _KV_LORA), 9.0, dtype=_DTYPE)
        own_rope = torch.full((2, 1, _ROPE), 3.0, dtype=_DTYPE)
        pool = SimpleNamespace(
            get_mla_kv_buffer=MagicMock(return_value=(prefix_nope, prefix_rope))
        )

        def _all_gather(output, send):
            self.assertEqual(send.shape[0], 3)
            self.assertEqual(send[2].abs().sum().item(), 0)
            output.copy_(send)

        parallel = SimpleNamespace(
            dcp_size=1,
            dcp_group=SimpleNamespace(all_gather_into_tensor=_all_gather),
        )

        with (
            patch.object(mod.runtime_context, "get_parallel", return_value=parallel),
            patch.object(mod, "get_token_to_kv_pool", return_value=pool),
        ):
            out_nope, out_rope = mod._dcp_gather_extend_kv_npu(
                _module(),
                self._metadata(plan),
                own_nope,
                own_rope,
            )

        self.assertEqual(tuple(out_nope.shape), (3, 1, _KV_LORA))
        self.assertTrue(torch.equal(out_nope[:2], prefix_nope))
        self.assertTrue(torch.equal(out_nope[2:], own_nope[:1]))
        self.assertEqual(tuple(out_rope.shape), (3, 1, _ROPE))


class TestForwardDsaCore(CustomTestCase):
    def _run(self, m, *, gathers_kv=False, topk: Any = "topk"):
        # None selects the piecewise _dcp_gather_extend_kv_npu path.
        metadata = SimpleNamespace(extend_gather_plan=None)

        def _run_attention(*args, **kwargs):
            return _zeros(_TOKENS, _HEADS, _KV_LORA)

        with (
            patch.object(mod, "_dsa_dcp_extend_gathers_kv", return_value=gathers_kv),
            patch.object(
                mod, "_dcp_gather_extend_kv_npu", return_value=("nope", "rope")
            ) as gather,
            patch.object(mod, "get_dsa_token_shard_plan", return_value=None),
            patch.object(
                mod.forward_context,
                "get_attn_backend",
                return_value=SimpleNamespace(page_size=1),
            ),
            patch.object(mod, "get_mla_dcp_backend", return_value=_dcp_backend()),
            patch.object(mod, "forward_mla_attention_npu", side_effect=_run_attention),
            patch.object(
                mod,
                "batch_matmul_transpose",
                MagicMock(
                    side_effect=lambda x, w, **kw: _zeros(_TOKENS, _HEADS, _V_DIM)
                ),
            ),
        ):
            result = mod.forward_dsa_core_npu(
                m,
                q_pe=_zeros(_TOKENS, _HEADS, _ROPE),
                k_pe=_zeros(_TOKENS, 1, _ROPE),
                q_nope_out=_zeros(_TOKENS, _HEADS, _KV_LORA),
                k_nope=_zeros(_TOKENS, 1, _KV_LORA),
                topk_indices=topk,
                forward_batch=_forward_batch(attn_dcp_metadata=metadata),
                zero_allocator="zero",
                positions=torch.arange(_TOKENS),
                mla_preprocess_used=False,
            )
        return result, metadata, gather

    def test_returns_projection_without_next_topk(self):
        result, _, gather = self._run(_module())

        output, topk = result
        self.assertEqual(tuple(output.shape), (_TOKENS, 6))
        self.assertIsNone(topk)
        gather.assert_not_called()

    def test_returns_topk_for_next_layer(self):
        result, _, _ = self._run(_module(next_skip_topk=True))

        self.assertEqual(result[1], "topk")

    def test_dcp_gather_is_cleared_after_use(self):
        result, metadata, gather = self._run(_module(), gathers_kv=True)

        gather.assert_called_once()
        self.assertIsNone(metadata.extend_kv)
        self.assertEqual(tuple(result[0].shape), (_TOKENS, 6))


class TestPyramidDcpPrefillTopkTrim(CustomTestCase):
    def _pool(self, layer_num: int):
        return SimpleNamespace(
            start_layer=0, layer_num=layer_num, end_layer=layer_num - 1
        )

    def test_disabled_by_default(self):
        topk = torch.arange(2048, dtype=torch.int32).unsqueeze(0).expand(4, -1).clone()
        fb = _forward_batch(forward_mode=ForwardMode.EXTEND)
        with patch.object(mod, "get_token_to_kv_pool", return_value=self._pool(61)):
            out = mod._maybe_trim_pyramid_dcp_prefill_topk(
                topk, layer_id=30, is_nextn=False, forward_batch=fb, dcp_size=2
            )
        self.assertIs(out, topk)

    def test_trims_only_middle_extend_layers_with_dynamic_end(self):
        topk = torch.arange(2048, dtype=torch.int32).unsqueeze(0).expand(4, -1).clone()
        fb = _forward_batch(forward_mode=ForwardMode.EXTEND)
        with (
            patch.object(
                mod.envs.SGLANG_NPU_PYRAMID_PREFILL_TOPK, "get", return_value=1024
            ),
            patch.object(
                mod.envs.SGLANG_NPU_PYRAMID_START_LAYER, "get", return_value=24
            ),
            patch.object(mod.envs.SGLANG_NPU_PYRAMID_END_LAYER, "get", return_value=-1),
            patch.object(mod, "get_token_to_kv_pool", return_value=self._pool(61)),
        ):
            # Protected shallow and final readout layers remain full width.
            for lid in (0, 23, 57, 60):
                out = mod._maybe_trim_pyramid_dcp_prefill_topk(
                    topk, layer_id=lid, is_nextn=False, forward_batch=fb, dcp_size=2
                )
                self.assertEqual(tuple(out.shape), (4, 2048))
            # Middle layers L24..L56 are trimmed to 1024 and match prefix exactly.
            for lid in (24, 40, 56):
                out = mod._maybe_trim_pyramid_dcp_prefill_topk(
                    topk, layer_id=lid, is_nextn=False, forward_batch=fb, dcp_size=2
                )
                self.assertEqual(tuple(out.shape), (4, 1024))
                self.assertTrue(out.is_contiguous())
                self.assertTrue(torch.equal(out, topk[:, :1024]))

    def test_shallow_model_safely_noop(self):
        topk = torch.arange(2048, dtype=torch.int32).unsqueeze(0).expand(2, -1).clone()
        fb = _forward_batch(forward_mode=ForwardMode.EXTEND)
        with (
            patch.object(
                mod.envs.SGLANG_NPU_PYRAMID_PREFILL_TOPK, "get", return_value=1024
            ),
            patch.object(
                mod.envs.SGLANG_NPU_PYRAMID_START_LAYER, "get", return_value=24
            ),
            patch.object(mod.envs.SGLANG_NPU_PYRAMID_END_LAYER, "get", return_value=-1),
            patch.object(mod, "get_token_to_kv_pool", return_value=self._pool(16)),
        ):
            for lid in range(16):
                out = mod._maybe_trim_pyramid_dcp_prefill_topk(
                    topk, layer_id=lid, is_nextn=False, forward_batch=fb, dcp_size=2
                )
                self.assertEqual(tuple(out.shape), (2, 2048))

    def test_guards_non_extend_nextn_and_non_dcp(self):
        topk = torch.arange(2048, dtype=torch.int32).unsqueeze(0).expand(2, -1).clone()
        with (
            patch.object(
                mod.envs.SGLANG_NPU_PYRAMID_PREFILL_TOPK, "get", return_value=1024
            ),
            patch.object(
                mod.envs.SGLANG_NPU_PYRAMID_START_LAYER, "get", return_value=24
            ),
            patch.object(mod.envs.SGLANG_NPU_PYRAMID_END_LAYER, "get", return_value=56),
        ):
            for mode in (
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
                ForwardMode.MIXED,
            ):
                fb = _forward_batch(forward_mode=mode)
                out = mod._maybe_trim_pyramid_dcp_prefill_topk(
                    topk, layer_id=30, is_nextn=False, forward_batch=fb, dcp_size=2
                )
                self.assertEqual(tuple(out.shape), (2, 2048))

            fb_ext = _forward_batch(forward_mode=ForwardMode.EXTEND)
            self.assertEqual(
                tuple(
                    mod._maybe_trim_pyramid_dcp_prefill_topk(
                        topk,
                        layer_id=30,
                        is_nextn=True,
                        forward_batch=fb_ext,
                        dcp_size=2,
                    ).shape
                ),
                (2, 2048),
            )
            self.assertEqual(
                tuple(
                    mod._maybe_trim_pyramid_dcp_prefill_topk(
                        topk,
                        layer_id=30,
                        is_nextn=False,
                        forward_batch=fb_ext,
                        dcp_size=1,
                    ).shape
                ),
                (2, 2048),
            )

    def _run_prepare(self, m, remapped, fb, *, prev_topk=None):
        dcp_backend = SimpleNamespace(
            uses_dcp_partial_attention=lambda batch: True, page_size=1
        )
        parallel = SimpleNamespace(attn_dcp_size=2, attn_dcp_rank=0)
        captured = []

        def _capture(lid, tk):
            captured.append((lid, tk))
            return tk

        with (
            patch.object(mod, "get_dsa_token_shard_plan", return_value=None),
            patch.object(mod, "is_mla_preprocess_enabled", return_value=False),
            patch.object(mod, "dsa_use_prefill_cp", return_value=False),
            patch.object(
                mod,
                "batch_matmul_transpose",
                MagicMock(
                    side_effect=lambda q, w, **kw: _zeros(_TOKENS, _HEADS, _KV_LORA)
                ),
            ),
            patch.object(
                mod.forward_context,
                "get_attn_backend",
                return_value=SimpleNamespace(page_size=1),
            ),
            patch.object(mod, "get_mla_dcp_backend", return_value=dcp_backend),
            patch.object(mod.runtime_context, "get_parallel", return_value=parallel),
            patch.object(
                mod.dcp_layout, "remap_dcp_sparse_indices", return_value=remapped
            ),
            patch.object(
                mod.dcp_comm,
                "all_gather_q_for_mla_decode",
                side_effect=lambda q_nope, q_pe: (q_nope, q_pe),
            ),
            patch.object(mod, "maybe_capture_indexer_topk", side_effect=_capture),
            patch.object(mod, "get_token_to_kv_pool", return_value=self._pool(61)),
            patch.object(
                mod.envs.SGLANG_NPU_PYRAMID_PREFILL_TOPK, "get", return_value=1024
            ),
        ):
            inner_state = mod.forward_dsa_prepare_npu(
                m,
                positions=torch.arange(_TOKENS),
                hidden_states=_zeros(_TOKENS, 8),
                forward_batch=fb,
                zero_allocator="zero",
                input_on_attn_tp_slices=False,
                prev_topk_indices=prev_topk,
            )
        return inner_state, captured

    def _run_core(self, m, inner_state):
        dcp_backend = SimpleNamespace(
            uses_dcp_partial_attention=lambda batch: True, page_size=1
        )
        parallel = SimpleNamespace(attn_dcp_size=2, attn_dcp_rank=0)
        seen_attn_topk = []

        def _run_attention(*args, **kwargs):
            seen_attn_topk.append(kwargs["topk_indices"])
            return _zeros(_TOKENS, _HEADS, _KV_LORA)

        with (
            patch.object(mod, "_dsa_dcp_extend_gathers_kv", return_value=False),
            patch.object(mod, "get_dsa_token_shard_plan", return_value=None),
            patch.object(
                mod.forward_context,
                "get_attn_backend",
                return_value=SimpleNamespace(page_size=1),
            ),
            patch.object(mod, "get_mla_dcp_backend", return_value=dcp_backend),
            patch.object(mod.runtime_context, "get_parallel", return_value=parallel),
            patch.object(mod, "forward_mla_attention_npu", side_effect=_run_attention),
            patch.object(
                mod,
                "batch_matmul_transpose",
                MagicMock(
                    side_effect=lambda x, w, **kw: _zeros(_TOKENS, _HEADS, _V_DIM)
                ),
            ),
            patch.object(mod, "get_token_to_kv_pool", return_value=self._pool(61)),
            patch.object(
                mod.envs.SGLANG_NPU_PYRAMID_PREFILL_TOPK, "get", return_value=1024
            ),
        ):
            result = mod.forward_dsa_core_npu(m, *inner_state)
        return result, seen_attn_topk[0]

    def test_forward_dsa_prepare_keeps_unsliced_topk_and_core_trims_for_attention(self):
        remapped = (
            torch.arange(2048, dtype=torch.int32)
            .unsqueeze(0)
            .expand(_TOKENS, -1)
            .clone()
        )
        m = _module(layer_id=30, is_nextn=False, next_skip_topk=False)
        m.indexer = MagicMock(return_value=remapped)
        fb = _forward_batch(forward_mode=ForwardMode.EXTEND)

        inner_state, captured = self._run_prepare(m, remapped, fb)
        self.assertIs(inner_state[4], remapped)
        self.assertEqual(tuple(captured[0][1].shape), (_TOKENS, 2048))

        (output, next_topk), attn_topk = self._run_core(m, inner_state)
        self.assertEqual(tuple(output.shape), (_TOKENS, 6))
        self.assertIsNone(next_topk)
        self.assertEqual(tuple(attn_topk.shape), (_TOKENS, 1024))
        self.assertTrue(torch.equal(attn_topk, remapped[:, :1024]))

    def test_skip_topk_outside_pyramid_range_reuses_unsliced_indices(self):
        remapped = (
            torch.arange(2048, dtype=torch.int32)
            .unsqueeze(0)
            .expand(_TOKENS, -1)
            .clone()
        )
        fb = _forward_batch(forward_mode=ForwardMode.EXTEND)

        # Layer 56 (inside L24..L56) trims for its own attention but forwards
        # the unsliced width-2048 indices to layer 57.
        m56 = _module(layer_id=56, is_nextn=False, skip_topk=False, next_skip_topk=True)
        m56.indexer = MagicMock(return_value=remapped)
        state56, _ = self._run_prepare(m56, remapped, fb)
        (_, forwarded_topk), attn_topk_56 = self._run_core(m56, state56)

        self.assertEqual(tuple(attn_topk_56.shape), (_TOKENS, 1024))
        self.assertTrue(torch.equal(attn_topk_56, remapped[:, :1024]))
        self.assertIs(forwarded_topk, remapped)
        self.assertEqual(tuple(forwarded_topk.shape), (_TOKENS, 2048))

        # Layer 57 (outside L24..L56) is a skip_topk layer and retains full width.
        m57 = _module(layer_id=57, is_nextn=False, skip_topk=True, next_skip_topk=False)
        m57.indexer = MagicMock(side_effect=AssertionError("indexer must not run"))
        state57, _ = self._run_prepare(m57, remapped, fb, prev_topk=forwarded_topk)
        (_, next_topk_57), attn_topk_57 = self._run_core(m57, state57)

        self.assertIsNone(next_topk_57)
        self.assertIs(attn_topk_57, remapped)
        self.assertEqual(tuple(attn_topk_57.shape), (_TOKENS, 2048))
        m57.indexer.assert_not_called()

    def test_skip_topk_inside_pyramid_range_trims_and_preserves_unsliced_reuse(self):
        remapped = (
            torch.arange(2048, dtype=torch.int32)
            .unsqueeze(0)
            .expand(_TOKENS, -1)
            .clone()
        )
        fb = _forward_batch(forward_mode=ForwardMode.EXTEND)

        # Layer 23 (outside L24..L56) runs full width and shares unsliced indices.
        m23 = _module(layer_id=23, is_nextn=False, skip_topk=False, next_skip_topk=True)
        m23.indexer = MagicMock(return_value=remapped)
        state23, _ = self._run_prepare(m23, remapped, fb)
        (_, forwarded_23), attn_topk_23 = self._run_core(m23, state23)

        self.assertIs(attn_topk_23, remapped)
        self.assertIs(forwarded_23, remapped)

        # Layer 24 (inside L24..L56, skip_topk=True) trims for its own attention
        # while still forwarding the unsliced tensor onward.
        m24 = _module(layer_id=24, is_nextn=False, skip_topk=True, next_skip_topk=True)
        m24.indexer = MagicMock(side_effect=AssertionError("indexer must not run"))
        state24, _ = self._run_prepare(m24, remapped, fb, prev_topk=forwarded_23)
        (_, forwarded_24), attn_topk_24 = self._run_core(m24, state24)

        self.assertEqual(tuple(attn_topk_24.shape), (_TOKENS, 1024))
        self.assertTrue(torch.equal(attn_topk_24, remapped[:, :1024]))
        self.assertIs(forwarded_24, remapped)
        m24.indexer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
