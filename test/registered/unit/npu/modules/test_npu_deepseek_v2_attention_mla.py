"""Unit tests for sglang.srt.hardware_backend.npu.modules.deepseek_v2_attention_mla_npu.

Covers DCP extend metadata/padding helpers, ModelSlim KV scheme wiring,
interleaved RoPE, and the MHA/MLA/DSA prepare and core forward paths using
stubbed NPU/kernel boundaries.
"""

import unittest
from functools import partial
from itertools import product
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
    return SimpleNamespace(
        uses_dcp_partial_attention=lambda fb: False,
        page_size=1,
        kv_cache_is_mxfp4=False,
    )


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


class TestDcpQProjection(CustomTestCase):
    def test_mlaprolog_unquantized_packs_local_and_full_heads(self):
        from sglang.srt.hardware_backend.npu.attention import mla_preprocess as mla

        weight = torch.arange(2 * _HEAD_DIM * _Q_LORA, dtype=_DTYPE).view(-1, _Q_LORA)
        decode = SimpleNamespace(disaggregation_mode="decode")
        with (
            patch.object(mod, "get_disagg", return_value=decode),
            patch.object(mla, "get_disagg", return_value=decode),
            patch.object(mla, "is_npu_arch35", return_value=True),
            patch.object(mla, "npu_format_cast", side_effect=lambda x: x),
            patch.object(
                mla.NPUFusedMLAPreprocess, "forward", return_value=(None,) * 8
            ),
        ):
            for replicate in (False, True):
                m = _module(
                    use_dsa=True,
                    dcp_size=2,
                    quant_config=None,
                    rotary_emb=SimpleNamespace(),
                    q_b_proj_qrep=None,
                    q_b_proj_qrep_weight=weight if replicate else None,
                    w_kc=_zeros(1, _KV_LORA, _NOPE).transpose(1, 2),
                    w_kc_qrep=_zeros(2, _NOPE, _KV_LORA) if replicate else None,
                )
                m.kv_a_layernorm.hidden_size = _KV_LORA
                for proj in (m.fused_qkv_a_proj_with_mqa, m.q_b_proj):
                    proj.input_size = _Q_LORA
                    proj.quant_method = object()
                m.fused_qkv_a_proj_with_mqa.weight = _zeros(
                    _Q_LORA + _KV_LORA + _ROPE, _Q_LORA
                )
                m.q_b_proj.weight = weight[:_HEAD_DIM].clone()
                mod.npu_mla_preprocess(m, None, None, None, None)
                prep = m.mla_preprocess
                self.assertEqual(prep.weight_quant_mode, 0)
                self.assertEqual(m.w_kc.untyped_storage().nbytes(), 0)
                self.assertGreater(prep.w_kc.untyped_storage().nbytes(), 0)
                prep.mlaprolog_preprocess_weight()
                self.assertIsNone(m.q_b_proj_qrep_weight)
                self.assertIsNone(prep.q_b_proj_qrep_weight)
                self.assertEqual(prep.qkv_a_proj.weight.untyped_storage().nbytes(), 0)
                expected = weight if replicate else weight[:_HEAD_DIM]
                torch.testing.assert_close(prep.q_b_proj_weight, expected.T)

    def test_mlaprolog_reuses_replicated_weights_across_idle_and_decode(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA as MLA

        m = _module(
            use_dsa=True,
            skip_topk=True,
            indexer=None,
            quant_config=None,
            dcp_size=2,
            q_b_proj_qrep=_Proj(2 * _HEAD_DIM),
            q_b_proj_qrep_weight=None,
            w_kc_qrep=_zeros(2, _NOPE, _KV_LORA),
        )
        m.is_dcp_q_replicate_phase = partial(MLA.is_dcp_q_replicate_phase, m)
        backend = _dcp_backend()
        backend.uses_dcp_partial_attention = lambda fb: not fb.forward_mode.is_idle()
        batch = _forward_batch(npu_dsa_token_shard_plan=None)
        with (
            patch.object(mod, "is_mla_preprocess_enabled", return_value=True),
            patch.object(mod, "get_disagg") as disagg,
            patch.object(mod.forward_context, "get_attn_backend", return_value=backend),
            patch.object(mod, "NPUFusedMLAPreprocess") as init,
            patch.object(mod.dcp_comm, "all_gather_q_for_mla_decode") as gather,
            mod.runtime_context.get_parallel().override(dcp_replicate_q_proj=True),
        ):
            disagg.return_value.disaggregation_mode = "decode"
            prolog = init.return_value
            prolog.uses_mlaprolog.return_value = True
            prolog.weight_quant_mode = 2
            prolog.forward.return_value = (None,) * 5 + (batch, None, None)
            modes = (
                ForwardMode.IDLE,
                ForwardMode.DECODE,
                ForwardMode.IDLE,
                ForwardMode.TARGET_VERIFY,
            )
            for mode in modes:
                batch.forward_mode = mode
                mod.forward_dsa_prepare_npu(m, None, None, batch, None, False)
            gather.assert_not_called()
            init.assert_called_once()
            self.assertEqual(prolog.forward.call_count, len(modes))
            replica = init.call_args.args
            self.assertIs(replica[3], m.q_b_proj_qrep)
            self.assertIs(replica[4], m.w_kc_qrep)
            self.assertEqual(replica[7], 2)

    def test_replication_matches_gathered_queries(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA as MLA

        x = torch.eye(_TOKENS, _Q_LORA, dtype=_DTYPE)
        weight = torch.arange(2 * _HEAD_DIM * _Q_LORA, dtype=_DTYPE).view(-1, _Q_LORA)
        kc = torch.eye(_NOPE, _KV_LORA, dtype=_DTYPE)
        kv = _zeros(_TOKENS, _KV_LORA + _ROPE)

        def local(x):
            return x @ weight[:_HEAD_DIM].T, None

        m = _module(
            dcp_size=2,
            skip_topk=True,
            q_b_proj_qrep=None,
            w_kc=kc.unsqueeze(0),
            kv_a_proj_with_mqa=lambda x: (kv, None),
            fused_qkv_a_proj_with_mqa=lambda x: (torch.cat([x, kv], dim=1), None),
        )
        m.is_dcp_q_replicate_phase = partial(MLA.is_dcp_q_replicate_phase, m)
        m.q_b_proj_replicated_forward = partial(MLA.q_b_proj_replicated_forward, m)

        # Reference: project one head per rank and gather the peer's packed Q.
        q = torch.stack([x @ shard.T for shard in weight.chunk(2)], dim=1)
        nope, pe = q.split([_NOPE, _ROPE], dim=-1)
        expected = torch.stack([nope[:, 0] @ kc, nope[:, 1] @ (2 * kc)], dim=1)
        peer = torch.cat([pe[:, 1], expected[:, 1]], dim=-1).unsqueeze(0)
        group = MagicMock(world_size=2)
        group.all_gather.side_effect = lambda x, dim: torch.cat([x, peer], dim=dim)
        backend = SimpleNamespace(uses_dcp_partial_attention=MagicMock())
        # Keep replicas loaded in the disabled case to isolate the runtime flag.
        cases = (
            (ForwardMode.DECODE, "replicate"),
            (ForwardMode.TARGET_VERIFY, "replicate"),
            (ForwardMode.DECODE, "disabled"),
            (ForwardMode.TARGET_VERIFY, "unprepared"),
            (ForwardMode.EXTEND, "prefill"),
        )
        for dsa, (mode, case) in product((False, True), cases):
            # Without a gathered prefix, DSA prefill still needs a Q all-gather.
            partial_attention = dsa or case != "prefill"
            backend.uses_dcp_partial_attention.return_value = partial_attention
            prepared = case != "unprepared"
            m.q_b_proj_qrep_weight = weight if prepared else None
            m.w_kc_qrep = torch.stack([kc, 2 * kc]) if prepared else None
            m.use_dsa = dsa
            m.q_lora_rank = _Q_LORA if dsa else None
            m.q_proj = None if dsa else local
            m.q_b_proj = local if dsa else None
            prepare = (
                mod.forward_dsa_prepare_npu if dsa else mod.forward_mla_prepare_npu
            )
            batch = _forward_batch(forward_mode=mode, npu_dsa_token_shard_plan=None)
            group.all_gather.reset_mock()
            with (
                self.subTest(dsa=dsa, mode=mode, case=case),
                mod.runtime_context.get_parallel().override(
                    dcp_group=group, dcp_replicate_q_proj=case != "disabled"
                ),
                patch.object(
                    mod.forward_context, "get_attn_backend", return_value=backend
                ),
                patch.object(mod, "is_mla_preprocess_enabled", return_value=False),
                patch.object(mod, "dsa_use_prefill_cp", return_value=False),
                patch.object(
                    mod,
                    "batch_matmul_transpose",
                    lambda q, w, **kw: torch.einsum("thd,hdv->thv", q, w),
                ),
            ):
                result = prepare(m, torch.arange(_TOKENS), x, batch, None, False)
                self.assertEqual(
                    group.all_gather.call_count,
                    int(partial_attention and case != "replicate"),
                )
                heads = pe.size(1) if partial_attention else m.num_local_heads
                torch.testing.assert_close(result[0], pe[:, :heads])
                torch.testing.assert_close(result[2], expected[:, :heads])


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

    def _alt_stream(self, order=None):
        # torch.npu.stream / wait_stream / record_event are stubbed; the
        # stream object itself only needs the stream-API surface used.
        # record_event returns a fixed event (``stream.event``) so tests
        # can assert that the main stream waits on exactly that event, and
        # every stream op appends to ``order`` so call sequencing is
        # observable.
        event = MagicMock(name="alt_event")

        def _record_event():
            if order is not None:
                order.append("alt.record_event")
            return event

        def _wait_stream(*args, **kwargs):
            if order is not None:
                order.append("alt.wait_stream")

        return SimpleNamespace(
            wait_stream=MagicMock(side_effect=_wait_stream),
            record_event=MagicMock(side_effect=_record_event),
            event=event,
        )

    def _alt_patches(self, order=None):
        # CPU runners: torch.npu may be absent or stream-less; swap in a
        # stub namespace so the overlap branch is drivable end to end.
        active_stream = [None]

        class _NullStreamCtx:
            def __init__(self, s):
                self.s = s
                self.previous = None

            def __enter__(self):
                self.previous = active_stream[0]
                active_stream[0] = self.s
                return self.s

            def __exit__(self, *exc):
                active_stream[0] = self.previous
                return False

        def _wait_event(*args, **kwargs):
            if order is not None:
                order.append("main.wait_event")

        # Track the logical stream selected by torch.npu.stream().
        main_stream = SimpleNamespace(wait_event=MagicMock(side_effect=_wait_event))
        active_stream[0] = main_stream
        stub = SimpleNamespace(
            stream=_NullStreamCtx,
            # forward_dsa_prepare_npu syncs via _main_stream.wait_event(...)
            # around the alt-stream overlap.
            current_stream=lambda: active_stream[0],
        )
        return (
            # create=True: CPU-only torch builds have no torch.npu attribute
            # to replace — create the stub namespace and drop it on exit.
            patch.object(torch, "npu", stub, create=True),
            # CPU tensors cannot record_stream; allocator semantics are not
            # under test here.
            patch.object(torch.Tensor, "record_stream", lambda self, s: None),
            main_stream,
        )

    def _decode_batch(self):
        return _forward_batch(
            npu_dsa_token_shard_plan=None,
            forward_mode=SimpleNamespace(
                is_decode=lambda: True,
                is_decode_or_idle=lambda: True,
                is_target_verify=lambda: False,
                is_idle=lambda: False,
                is_extend=lambda **kw: False,
                is_extend_or_draft_extend_or_mixed=lambda: False,
            ),
        )

    def test_alt_stream_nope_overlap_runs_indexer_concurrently(self):
        m = _module()
        order = []

        indexer_streams = []

        def _run_indexer(*args, **kwargs):
            indexer_streams.append(torch.npu.current_stream())
            return order.append("indexer") or "topk"

        m.indexer = MagicMock(
            side_effect=_run_indexer,
            rotary_emb=None,
        )
        stream = self._alt_stream(order)
        gather = MagicMock()
        project_streams = []
        norm_streams = []
        matmul_streams = []
        original_project_q = mod._project_q

        def _project_q(*args, **kwargs):
            project_streams.append(torch.npu.current_stream())
            return original_project_q(*args, **kwargs)

        def _kv_a_layernorm(x):
            norm_streams.append(torch.npu.current_stream())
            return x

        def _batch_matmul_transpose(q, w, **kwargs):
            matmul_streams.append(torch.npu.current_stream())
            return torch.einsum("thd,hdv->thv", q, w)

        m.kv_a_layernorm = MagicMock(side_effect=_kv_a_layernorm)

        npu_patch, record_patch, main_stream = self._alt_patches(order)
        with (
            # override(), not patch.dict: with frozen env reads the
            # os.environ patch is invisible to envs...get(); override()
            # drops the frozen cache so the gate sees the new value.
            mod.envs.SGLANG_NPU_USE_MULTI_STREAM.override(True),
            patch.object(mod, "get_dsa_token_shard_plan", return_value=None),
            patch.object(mod, "is_mla_preprocess_enabled", return_value=False),
            patch.object(mod, "dsa_use_prefill_cp", return_value=False),
            patch.object(mod, "is_npu_arch35", return_value=True),
            patch.object(mod, "_project_q", side_effect=_project_q),
            npu_patch,
            record_patch,
            patch.object(
                mod.forward_context,
                "get_attn_backend",
                return_value=SimpleNamespace(page_size=1),
            ),
            patch.object(mod, "get_mla_dcp_backend", return_value=_dcp_backend()),
            patch.object(mod.dcp_comm, "all_gather_q_for_mla_decode", gather),
            patch.object(
                mod,
                "batch_matmul_transpose",
                side_effect=_batch_matmul_transpose,
            ),
            patch.object(
                mod,
                "maybe_capture_indexer_topk",
                side_effect=lambda layer_id, topk: topk,
            ),
        ):
            m.alt_stream = stream
            result = mod.forward_dsa_prepare_npu(
                m,
                positions=torch.arange(_TOKENS),
                hidden_states=_zeros(_TOKENS, 8),
                forward_batch=self._decode_batch(),
                zero_allocator="zero",
                input_on_attn_tp_slices=False,
                prev_topk_indices=None,
            )

        # The projections were queued on the alt stream first, the indexer
        # then ran on the main stream *before* the main stream waited on the
        # alt-stream event — that interleaving is the overlap this branch
        # exists for, and it also rules out a silent fallback to the serial
        # path (which waits before running the indexer).
        self.assertEqual(
            order,
            ["alt.wait_stream", "alt.record_event", "indexer", "main.wait_event"],
        )
        m.indexer.assert_called_once()
        self.assertEqual(indexer_streams, [main_stream])
        self.assertEqual(project_streams, [stream])
        self.assertEqual(matmul_streams, [stream])
        self.assertEqual(norm_streams, [stream])
        stream.wait_stream.assert_called_once_with(main_stream)
        # The main stream must wait on exactly the event recorded on the alt
        # stream around the overlapped projections.
        main_stream.wait_event.assert_called_once_with(stream.event)
        q_pe, k_pe, q_nope_out, k_nope, topk_indices = result[:5]
        self.assertEqual(tuple(q_pe.shape), (_TOKENS, _HEADS, _ROPE))
        self.assertEqual(tuple(k_pe.shape), (_TOKENS, 1, _ROPE))
        self.assertEqual(tuple(q_nope_out.shape), (_TOKENS, _HEADS, _KV_LORA))
        self.assertEqual(tuple(k_nope.shape), (_TOKENS, 1, _KV_LORA))
        self.assertEqual(topk_indices, "topk")

    def test_alt_stream_nope_overlap_falls_back_for_rope_indexer(self):
        """An indexer with RoPE must keep the serial stream ordering."""
        m = _module()
        order = []
        m.indexer = MagicMock(
            side_effect=lambda *a, **kw: order.append("indexer") or "topk",
            rotary_emb=object(),
        )
        stream = self._alt_stream(order)
        gather = MagicMock()

        npu_patch, record_patch, main_stream = self._alt_patches(order)
        with (
            mod.envs.SGLANG_NPU_USE_MULTI_STREAM.override(True),
            patch.object(mod, "get_dsa_token_shard_plan", return_value=None),
            patch.object(mod, "is_mla_preprocess_enabled", return_value=False),
            patch.object(mod, "dsa_use_prefill_cp", return_value=False),
            patch.object(mod, "is_npu_arch35", return_value=True),
            npu_patch,
            record_patch,
            patch.object(
                mod.forward_context,
                "get_attn_backend",
                return_value=SimpleNamespace(page_size=1),
            ),
            patch.object(mod, "get_mla_dcp_backend", return_value=_dcp_backend()),
            patch.object(mod.dcp_comm, "all_gather_q_for_mla_decode", gather),
            patch.object(
                mod,
                "batch_matmul_transpose",
                lambda q, w, **kw: torch.einsum("thd,hdv->thv", q, w),
            ),
            patch.object(
                mod,
                "maybe_capture_indexer_topk",
                side_effect=lambda layer_id, topk: topk,
            ),
        ):
            m.alt_stream = stream
            result = mod.forward_dsa_prepare_npu(
                m,
                positions=torch.arange(_TOKENS),
                hidden_states=_zeros(_TOKENS, 8),
                forward_batch=self._decode_batch(),
                zero_allocator="zero",
                input_on_attn_tp_slices=False,
                prev_topk_indices=None,
            )

        self.assertEqual(
            order,
            ["alt.wait_stream", "alt.record_event", "main.wait_event", "indexer"],
        )
        m.indexer.assert_called_once()
        main_stream.wait_event.assert_called_once_with(stream.event)
        self.assertEqual(result[4], "topk")

    def test_alt_stream_nope_overlap_respects_replicate(self):
        """The overlap branch must follow _dcp_q_mode, not hardcode q_b_proj.

        With DCP Q-replication active the branch projects through
        q_b_proj_replicated_forward and pairs it with w_kc_qrep, skipping
        all_gather_q_for_mla_decode exactly like the serial path. The
        replicated Q and its w_kc_qrep contraction are also checked
        numerically against an independently computed reference, so a
        wrong operand (e.g. m.w_kc) or a broadcast in place of the
        per-rank einsum cannot pass silently.
        """
        from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA as MLA

        x = torch.eye(_TOKENS, _Q_LORA, dtype=_DTYPE)
        weight = torch.arange(2 * _HEAD_DIM * _Q_LORA, dtype=_DTYPE).view(-1, _Q_LORA)
        kc = torch.eye(_NOPE, _KV_LORA, dtype=_DTYPE)

        m = _module(
            dcp_size=2,
            fused_qkv_a_proj_with_mqa=lambda h: (
                torch.cat([x, _zeros(_TOKENS, _KV_LORA + _ROPE)], dim=1),
                None,
            ),
        )
        order = []
        m.indexer = MagicMock(
            # A real int tensor: the partial path feeds it straight into
            # dcp_layout.remap_dcp_sparse_indices, which needs tensor ops.
            side_effect=lambda *a, **kw: (
                order.append("indexer") or torch.arange(_TOKENS, dtype=torch.int64)
            ),
            rotary_emb=None,
        )
        m.is_dcp_q_replicate_phase = partial(MLA.is_dcp_q_replicate_phase, m)
        m.q_b_proj_replicated_forward = partial(MLA.q_b_proj_replicated_forward, m)
        # None selects the F.linear(q_b_proj_qrep_weight) branch of
        # q_b_proj_replicated_forward; a real q_b_proj_qrep module is not
        # under test here.
        m.q_b_proj_qrep = None
        m.q_b_proj_qrep_weight = weight
        m.w_kc_qrep = torch.stack([kc, 2 * kc])
        m.w_kc = kc.unsqueeze(0)
        stream = self._alt_stream(order)
        gather = MagicMock()
        backend = SimpleNamespace(
            uses_dcp_partial_attention=lambda fb: True, page_size=1
        )

        npu_patch, record_patch, main_stream = self._alt_patches(order)
        with (
            # override(), not patch.dict: frozen env reads would keep the
            # cached default; override() drops the frozen cache (see the
            # env=1 test above).
            mod.envs.SGLANG_NPU_USE_MULTI_STREAM.override(True),
            patch.object(mod, "get_dsa_token_shard_plan", return_value=None),
            patch.object(mod, "is_npu_arch35", return_value=True),
            npu_patch,
            record_patch,
            patch.object(mod, "is_mla_preprocess_enabled", return_value=False),
            patch.object(mod, "dsa_use_prefill_cp", return_value=False),
            patch.object(mod.forward_context, "get_attn_backend", return_value=backend),
            patch.object(mod.dcp_comm, "all_gather_q_for_mla_decode", gather),
            patch.object(
                mod,
                "batch_matmul_transpose",
                lambda q, w, **kw: torch.einsum("thd,hdv->thv", q, w),
            ),
            patch.object(
                mod,
                "maybe_capture_indexer_topk",
                side_effect=lambda layer_id, topk: topk,
            ),
            # attn_dcp_size/attn_dcp_rank are derived widths; nothing
            # publishes them in a unit test, so state them via override —
            # the remap call in the partial path reads both.
            mod.runtime_context.get_parallel().override(
                dcp_replicate_q_proj=True, attn_dcp_size=2, attn_dcp_rank=0
            ),
        ):
            m.alt_stream = stream
            result = mod.forward_dsa_prepare_npu(
                m,
                positions=torch.arange(_TOKENS),
                hidden_states=x,
                forward_batch=self._decode_batch(),
                zero_allocator="zero",
                input_on_attn_tp_slices=False,
                prev_topk_indices=None,
            )

        # Replicated projection + w_kc_qrep, so no decode-time Q all-gather.
        gather.assert_not_called()
        m.indexer.assert_called_once()
        stream.wait_stream.assert_called_once_with(main_stream)
        main_stream.wait_event.assert_called_once_with(stream.event)
        # The overlapped interleaving, not the serial wait-then-indexer one.
        self.assertEqual(
            order,
            ["alt.wait_stream", "alt.record_event", "indexer", "main.wait_event"],
        )
        # Both replicated heads present (num_local_heads * dcp_size).
        self.assertEqual(tuple(result[0].shape), (_TOKENS, 2 * _HEADS, _ROPE))
        self.assertEqual(tuple(result[2].shape), (_TOKENS, 2 * _HEADS, _KV_LORA))

        # Independent reference: replicate the Q via F.linear against the
        # same qrep weight, split off the NoPE half per replicated head,
        # and contract each head with its own w_kc_qrep slice. Rank 1's
        # slice is 2 * kc, so mixing in m.w_kc (plain kc) or broadcasting
        # instead of the per-rank einsum produces a visible mismatch.
        q_pe, k_pe, q_nope_out, k_nope, _ = result[:5]
        q_ref = torch.nn.functional.linear(x, weight).view(-1, _HEADS * 2, _HEAD_DIM)
        q_nope_ref, q_pe_ref = q_ref.split([_NOPE, _ROPE], dim=-1)
        expected_q_nope_out = torch.einsum("thd,hdv->thv", q_nope_ref, m.w_kc_qrep)
        torch.testing.assert_close(q_nope_out, expected_q_nope_out)
        torch.testing.assert_close(q_pe, q_pe_ref)
        # latent_cache is all zeros here, so k_nope must be too.
        self.assertTrue(torch.equal(k_nope, torch.zeros_like(k_nope)))

    def test_alt_stream_nope_overlap_requires_multi_stream_env(self):
        """alt_stream alone must not trigger the overlap branch.

        Stock models may allocate auxiliary streams unconditionally (e.g.
        KimiK3LinearModel off HIP), so with SGLANG_NPU_USE_MULTI_STREAM
        unset the prepare must stay on the stock serial path: the q
        projection still overlaps on alt_stream, but the main stream waits
        on the q_event *before* the indexer runs, instead of running the
        indexer between record_event and wait_event.
        """
        m = _module()
        order = []
        m.indexer = MagicMock(
            side_effect=lambda *a, **kw: order.append("indexer") or "topk",
            rotary_emb=None,
        )
        stream = self._alt_stream(order)
        gather = MagicMock()

        npu_patch, record_patch, main_stream = self._alt_patches(order)
        # Scoped clear inside an override: the test still exercises the
        # unset default (the gate must see False), and the original value
        # is restored afterward. clear() alone would not restore, and
        # patch.dict(os.environ) is invisible under frozen env reads.
        with (
            patch.object(mod, "get_dsa_token_shard_plan", return_value=None),
            patch.object(mod, "is_mla_preprocess_enabled", return_value=False),
            patch.object(mod, "dsa_use_prefill_cp", return_value=False),
            patch.object(mod, "is_npu_arch35", return_value=True),
            npu_patch,
            record_patch,
            patch.object(
                mod.forward_context,
                "get_attn_backend",
                return_value=SimpleNamespace(page_size=1),
            ),
            patch.object(mod, "get_mla_dcp_backend", return_value=_dcp_backend()),
            patch.object(mod.dcp_comm, "all_gather_q_for_mla_decode", gather),
            patch.object(
                mod,
                "batch_matmul_transpose",
                lambda q, w, **kw: torch.einsum("thd,hdv->thv", q, w),
            ),
            patch.object(
                mod,
                "maybe_capture_indexer_topk",
                side_effect=lambda layer_id, topk: topk,
            ),
        ):
            with mod.envs.SGLANG_NPU_USE_MULTI_STREAM.override(None):
                mod.envs.SGLANG_NPU_USE_MULTI_STREAM.clear()
                m.alt_stream = stream
                result = mod.forward_dsa_prepare_npu(
                    m,
                    positions=torch.arange(_TOKENS),
                    hidden_states=_zeros(_TOKENS, 8),
                    forward_batch=self._decode_batch(),
                    zero_allocator="zero",
                    input_on_attn_tp_slices=False,
                    prev_topk_indices=None,
                )

        # Serial path: wait on the q_event before the indexer, i.e. the
        # opposite interleaving of the overlap branch above.
        self.assertEqual(
            order,
            ["alt.wait_stream", "alt.record_event", "main.wait_event", "indexer"],
        )
        m.indexer.assert_called_once()
        self.assertEqual(result[4], "topk")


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


if __name__ == "__main__":
    unittest.main()
