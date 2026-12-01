"""The gates that route ROCm MLA through fused RoPE + KV-write kernels.

Two predicates: the gfx95 one that also folds in the q absorb, and the gfx1250
decode one for fused_qk_rope_cat_and_cache_mla. Every term names a branch the
unfused path would otherwise have taken, so the fused path is only equivalent
where all of them hold. A term quietly dropped would route a shape the kernel
does not implement, and the wrong answer would look like a plausible one.

The gfx95 caller carries one further term, ``not q_replicate_active``, which
needs a ForwardBatch to evaluate and so is not part of that predicate.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.attention_forward_methods import (
    forward_mla_rocm,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_CAN_FUSE = forward_mla_rocm._can_fuse_bmm_rope_cat_and_cache


def _attn(**overrides):
    """An attention module every term accepts, before the caller breaks one."""
    attn = SimpleNamespace(
        w_kc=SimpleNamespace(dtype=torch.float8_e4m3fn),
        rotary_emb=object(),
        current_attention_backend="dsa",
        use_deep_gemm_bmm=False,
        dcp_size=1,
        kv_b_proj=SimpleNamespace(set_lora=False),
        _skip_rope_for_dsa_tilelang_fused=lambda: True,
    )
    for k, v in overrides.items():
        setattr(attn, k, v)
    return attn


class TestFusedAbsorbGate(CustomTestCase):
    def setUp(self):
        # The first term is the platform, and it short-circuits everything else;
        # patch it so the remaining terms are reachable off gfx95.
        self._saved = forward_mla_rocm._use_aiter_gfx95
        forward_mla_rocm._use_aiter_gfx95 = True
        self.addCleanup(setattr, forward_mla_rocm, "_use_aiter_gfx95", self._saved)

    def test_dcp_turns_it_off(self):
        """DCP decode all-gathers q_nope_out, which this path never produces.

        Without this term the fused branch sets q_nope_out to None and
        all_gather_q_for_mla_decode dereferences it.
        """
        self.assertFalse(_CAN_FUSE(_attn(dcp_size=2)))


_ROPE_HEAD_DIM = 64
_LAYER_ID = 3
_SENTINEL = 7.0


class _CoreDone(Exception):
    pass


class _Mqa:
    """attn_mqa stand-in that stops core once the rope / KV-write choice is made."""

    def __init__(self):
        self.layer_id = _LAYER_ID
        self.k_scale = torch.tensor(0.5)
        self.save_kv_cache = None

    def __call__(self, q, k, v, forward_batch, *, save_kv_cache):
        self.save_kv_cache = save_kv_cache
        raise _CoreDone


def _rope(rope_cls=RotaryEmbedding, **kwargs):
    with mock.patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True):
        return rope_cls(
            head_size=_ROPE_HEAD_DIM,
            rotary_dim=_ROPE_HEAD_DIM,
            max_position_embeddings=32,
            base=10000,
            is_neox_style=False,
            dtype=torch.float32,
            **kwargs,
        )


class _RocmAttn(forward_mla_rocm.DeepseekMLARocmForwardMixin):
    """An attention module every gfx1250 term accepts, before a case breaks one."""

    def __init__(self, **overrides):
        self.current_attention_backend = "aiter"
        self.kv_cache_dtype = "auto"
        self.use_dsa = False
        self.dcp_size = 1
        self.rotary_emb = _rope()
        self.attn_mqa = _Mqa()
        self._fuse_rope_for_trtllm_mla = lambda forward_batch: False
        vars(self).update(overrides)


def _pool(key):
    layers = {_LAYER_ID: SimpleNamespace(key=lambda: key)}
    return SimpleNamespace(
        dtype=key.dtype, layer_router=SimpleNamespace(read=layers.__getitem__)
    )


def _batch(mode=ForwardMode.DECODE, **fields):
    return SimpleNamespace(forward_mode=mode, **fields)


class _Gfx1250Case(CustomTestCase):
    def setUp(self):
        # The first term is the platform and short-circuits everything else;
        # patch it so the remaining terms are reachable off gfx1250.
        self.patch_attr(forward_mla_rocm, "_use_gfx1250_fused_mla_rope", True)
        self.use_pool(SimpleNamespace(dtype=torch.bfloat16))

    def patch_attr(self, target, name, value):
        patcher = mock.patch.object(target, name, value, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def use_pool(self, key):
        self.patch_attr(forward_mla_rocm, "get_token_to_kv_pool", lambda: _pool(key))

    def fuses(self, attn, forward_batch=None):
        return attn._fuse_rope_for_gfx1250_mla(forward_batch or _batch())


class TestGfx1250RopePlacement(_Gfx1250Case):
    def run_core(self, attn, forward_batch):
        """Returns whether core took the fused kernel."""
        calls = []

        def kernel(q_nope, q_pe, k_nope, k_pe, *args, q_out_dtype):
            calls.append(args)
            return torch.cat([q_nope, q_pe], -1), None, None, k_nope

        self.patch_attr(forward_mla_rocm, "fused_qk_rope_cat_and_cache_mla", kernel)
        tokens, heads = 2, 4
        with self.assertRaises(_CoreDone):
            attn.forward_absorb_rocm_core(
                q_pe=torch.zeros(tokens, heads, _ROPE_HEAD_DIM),
                k_pe=torch.zeros(tokens, 1, _ROPE_HEAD_DIM),
                q_nope_out=torch.zeros(tokens, heads, 512),
                k_nope=torch.zeros(tokens, 1, 512),
                forward_batch=forward_batch,
                zero_allocator=None,
                positions=torch.zeros(tokens, dtype=torch.int64),
                topk_indices=None,
                llama_4_scaling=None,
            )
        # The fused kernel writes the cache, so the backend must not write it again.
        self.assertEqual(attn.attn_mqa.save_kv_cache, not calls)
        return bool(calls)

    def test_rope_is_applied_exactly_once(self):
        """Prepare skips rope exactly when core fuses it; a mismatch rotates
        q and k twice or not at all."""
        for mode in ForwardMode:
            with self.subTest(mode=mode.name):
                attn = _RocmAttn()
                forward_batch = _batch(mode, out_cache_loc=torch.zeros(2))
                fused = self.run_core(attn, forward_batch)
                self.assertEqual(fused, mode == ForwardMode.DECODE)
                self.assertNotEqual(attn._applies_rope_in_prepare(forward_batch), fused)


class TestGfx1250FusedRopeCall(_Gfx1250Case):
    def test_kernel_arguments(self):
        """sglang's cache is [cos | sin] per position; swapped halves rotate
        every query and key the wrong way. gfx1250 decode also needs bf16 Q
        even over an fp8 KV cache, and AITER reads slot_mapping with stride 1."""
        kv_cache = torch.zeros(8, 1, 576, dtype=torch.bfloat16)
        self.use_pool(kv_cache)
        attn = _RocmAttn(kv_cache_dtype="fp8_e4m3")
        rope = attn.rotary_emb
        positions = torch.tensor([5])
        storage = torch.tensor([3, 21, 5, 22])
        out_cache_loc = storage[::2]
        calls = []

        def kernel(*args, q_out_dtype):
            args[4].fill_(_SENTINEL)
            calls.append((args, q_out_dtype))
            return args[0], None, None, args[2]

        self.patch_attr(forward_mla_rocm, "fused_qk_rope_cat_and_cache_mla", kernel)
        forward_mla_rocm._fused_rope_cat_and_cache(
            attn,
            torch.empty(1, 16, 512, dtype=torch.bfloat16),
            None,
            None,
            None,
            positions,
            out_cache_loc,
        )

        ((args, q_out_dtype),) = calls
        cache, slot_mapping, kernel_positions, cos, sin, k_scale, is_neox = args[4:]
        self.assertTrue(torch.all(kv_cache == _SENTINEL))
        self.assertTrue(slot_mapping.is_contiguous())
        torch.testing.assert_close(slot_mapping, torch.tensor([3, 5]))
        self.assertIs(kernel_positions, positions)
        self.assertIs(k_scale, attn.attn_mqa.k_scale)
        self.assertIs(is_neox, rope.is_neox_style)
        self.assertEqual(q_out_dtype, torch.bfloat16)
        position = 5
        inv_freq = rope._compute_inv_freq(rope.base)
        for table, expected in ((cos, torch.cos), (sin, torch.sin)):
            self.assertEqual(table.stride(), (rope.rotary_dim, 1))
            torch.testing.assert_close(table[position], expected(position * inv_freq))


class TestKimiK3OutputGateFusionHip(CustomTestCase):
    """Runtime lifecycle of Kimi-K3 MLA output gate fusion on gfx950."""

    def test_skip_empty_fork_and_single_consume_including_noncontig_gate(self):
        """_fork_output_gate skips empty stream forks when _mono_pre holds gate;
        consume_mla_output_gate_hip consumes once, never reruns g_proj on rejection
        or non-unit inner stride gate output."""
        from sglang.srt.models.kimi_k3 import KimiK3MLAAttention
        from sglang.srt.models.kimi_k3_amd.kimi_k3_hip import (
            consume_mla_output_gate_hip,
            has_mono_output_gate_hip,
            mono_output_gate_hip,
        )

        class _GateStub(KimiK3MLAAttention):
            def __init__(self, *, o_proj, g_proj, gate_alt_stream, mono_pre=None):
                torch.nn.Module.__init__(self)
                self.use_output_gate = True
                self._gate_hidden_states = None
                self._gate_computed = None
                self._gate_pending_stream = None
                self._gate_alt_stream = gate_alt_stream
                self._gate_bs_limit = 64
                self.o_proj = o_proj
                self.g_proj = g_proj
                if mono_pre is not None:
                    self.__dict__["_mono_pre"] = mono_pre

        tokens, heads, v_dim = 8, 12, 128
        gate = torch.randn(tokens, heads * v_dim, dtype=torch.bfloat16)
        fake_stream = mock.MagicMock()
        attn = _GateStub(
            o_proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
            g_proj=None,
            gate_alt_stream=fake_stream,
            mono_pre={"gate": gate},
        )
        attn._gate_hidden_states = torch.empty(tokens, 7168, dtype=torch.bfloat16)

        with (
            mock.patch("sglang.srt.models.kimi_k3._is_gfx95", True),
            mock.patch(
                "sglang.srt.models.kimi_k3.has_mono_output_gate_hip",
                has_mono_output_gate_hip,
                create=True,
            ),
            mock.patch(
                "sglang.srt.models.kimi_k3.mono_output_gate_hip",
                mono_output_gate_hip,
                create=True,
            ),
            mock.patch(
                "sglang.srt.models.kimi_k3.get_is_capture_mode", return_value=True
            ),
        ):
            attn._fork_output_gate(attn._gate_hidden_states)
            self.assertIsNone(attn._gate_pending_stream)
            self.assertEqual(fake_stream.wait_stream.call_count, 0)

            got = consume_mla_output_gate_hip(
                attn, tokens=tokens, heads=heads, v_dim=v_dim
            )
        self.assertIs(got, gate)
        self.assertIsNone(attn._gate_hidden_states)
        self.assertIsNone(
            consume_mla_output_gate_hip(attn, tokens=tokens, heads=heads, v_dim=v_dim)
        )

        # Non-unit inner stride from g_proj must be made contiguous and consumed once.
        noncontig_gate = torch.randn(
            heads * v_dim, tokens, dtype=torch.bfloat16
        ).transpose(0, 1)
        self.assertNotEqual(noncontig_gate.stride(-1), 1)
        g_proj_calls = []

        def fake_g_proj(hidden):
            g_proj_calls.append(hidden)
            return noncontig_gate, None

        fake_g_proj.weight = torch.empty(heads * v_dim, 7168, dtype=torch.bfloat16)
        attn2 = _GateStub(
            o_proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
            g_proj=fake_g_proj,
            gate_alt_stream=None,
        )
        attn2._gate_hidden_states = torch.empty(tokens, 7168, dtype=torch.bfloat16)
        got2 = consume_mla_output_gate_hip(
            attn2, tokens=tokens, heads=heads, v_dim=v_dim
        )
        self.assertEqual(len(g_proj_calls), 1)
        self.assertIsNotNone(got2)
        self.assertEqual(got2.stride(-1), 1)
        self.assertTrue(torch.equal(got2, noncontig_gate))
        self.assertIsNone(attn2._gate_hidden_states)

        # Incompatible g_proj output width must be rejected before invoking g_proj.
        g_proj_bad = mock.MagicMock()
        g_proj_bad.weight = torch.empty(heads * v_dim + 16, 7168, dtype=torch.bfloat16)
        attn3 = _GateStub(
            o_proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
            g_proj=g_proj_bad,
            gate_alt_stream=None,
        )
        attn3._gate_hidden_states = torch.empty(tokens, 7168, dtype=torch.bfloat16)
        self.assertIsNone(
            consume_mla_output_gate_hip(attn3, tokens=tokens, heads=heads, v_dim=v_dim)
        )
        self.assertEqual(g_proj_bad.call_count, 0)
        self.assertIsNotNone(attn3._gate_hidden_states)

        # Post-projection rejection (e.g., FP32 gate output despite BF16 weights) must
        # hand the computed gate to the fallback without calling g_proj a second time.
        fp32_gate = torch.randn(tokens, heads * v_dim, dtype=torch.float32)
        fp32_calls = []

        def fake_fp32_g_proj(hidden):
            fp32_calls.append(hidden)
            return fp32_gate, None

        fake_fp32_g_proj.weight = torch.empty(heads * v_dim, 7168, dtype=torch.bfloat16)
        attn4 = _GateStub(
            o_proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
            g_proj=fake_fp32_g_proj,
            gate_alt_stream=None,
        )
        attn4._gate_hidden_states = torch.empty(tokens, 7168, dtype=torch.bfloat16)
        self.assertIsNone(
            consume_mla_output_gate_hip(attn4, tokens=tokens, heads=heads, v_dim=v_dim)
        )
        self.assertIs(attn4._compute_output_gate(attn4._gate_hidden_states), fp32_gate)
        self.assertEqual(len(fp32_calls), 1)


class TestFuseFp4IndexFrontGate(CustomTestCase):
    def test_excludes_layer_split_pool_direct_and_wrapped(self):
        """fuse_fp4_index_front rejects LayerSplitDSATokenToKVPool directly or inside
        HybridLinearKVPool, and rejects plain LayerNorm (requires Fp32LayerNormHip)."""
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.layers.layernorm import LayerNorm
        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            LayerSplitDSATokenToKVPool,
        )
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
        from sglang.srt.model_executor.forward_mode import ForwardMode

        kn = dsa_indexer_hip.Fp32LayerNormHip(128, dtype=torch.float32, eps=1e-6)
        indexer = SimpleNamespace(
            fp4_index_k=True,
            skip_rope=True,
            bf16_head_gate=True,
            head_dim=128,
            block_size=128,
            k_norm=kn,
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        direct_split = LayerSplitDSATokenToKVPool.__new__(LayerSplitDSATokenToKVPool)
        direct_split.index_page_size = 64

        wrapped_split = HybridLinearKVPool.__new__(HybridLinearKVPool)
        wrapped_split.full_kv_pool = direct_split
        wrapped_split.page_size = 64

        plain_pool = SimpleNamespace(index_page_size=64)

        with mock.patch("sglang.srt.layers.cp.utils.is_cp_active", return_value=False):
            with mock.patch(
                "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                return_value=plain_pool,
            ):
                self.assertTrue(dsa_indexer_hip.fuse_fp4_index_front(indexer, fb))
                indexer_plain_ln = SimpleNamespace(
                    **{
                        **indexer.__dict__,
                        "k_norm": LayerNorm(128, dtype=torch.float32),
                    }
                )
                self.assertFalse(
                    dsa_indexer_hip.fuse_fp4_index_front(indexer_plain_ln, fb)
                )
            with mock.patch(
                "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                return_value=direct_split,
            ):
                self.assertFalse(dsa_indexer_hip.fuse_fp4_index_front(indexer, fb))
            with mock.patch(
                "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                return_value=wrapped_split,
            ):
                self.assertFalse(dsa_indexer_hip.fuse_fp4_index_front(indexer, fb))
            with (
                mock.patch(
                    "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                    return_value=plain_pool,
                ),
                mock.patch(
                    "sglang.kernels.ops.attention.fla.layernorm_gated.calc_rows_per_block",
                    side_effect=lambda m, _dev: 1 if m <= 512 else 2,
                ),
            ):
                self.assertTrue(
                    dsa_indexer_hip.fuse_fp4_index_front(
                        indexer, fb, num_rows=512, device=torch.device("cuda", 0)
                    )
                )
                self.assertFalse(
                    dsa_indexer_hip.fuse_fp4_index_front(
                        indexer, fb, num_rows=576, device=torch.device("cuda", 0)
                    )
                )


if __name__ == "__main__":
    unittest.main()
