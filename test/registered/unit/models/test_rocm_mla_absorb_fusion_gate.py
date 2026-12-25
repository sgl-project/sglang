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
    forward_mla,
    forward_mla_rocm,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=9, suite="base-b-test-1-gpu-small-amd-mi35x")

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

    def __call__(self, q, k, v, forward_batch, *, save_kv_cache=True, **kwargs):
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
        self.patch_attr(forward_mla_rocm, "_use_aiter_gfx95", False)
        self.patch_attr(forward_mla_rocm, "_is_gfx95_supported", False)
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
        self.assertEqual(attn.attn_mqa.save_kv_cache, attn.save_kv_cache and not calls)
        return bool(calls)

    def test_shared_kv_write_ownership(self):
        """Shared-KV consumers must preserve provider rows on both decode routes."""
        for dcp_size in (1, 2):
            for save_kv_cache in (True, False):
                with self.subTest(dcp_size=dcp_size, save_kv_cache=save_kv_cache):
                    attn = _RocmAttn(
                        current_attention_backend="dsa",
                        use_dsa=True,
                        rotary_emb=None,
                        dcp_size=dcp_size,
                        save_kv_cache=save_kv_cache,
                        is_dcp_mla_decode_phase=lambda batch: dcp_size > 1,
                    )
                    attn.attn_mqa_for_dcp_decode = attn.attn_mqa
                    self.assertFalse(self.run_core(attn, _batch()))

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


class _MonoPreAttn(forward_mla_rocm.DeepseekMLARocmForwardMixin):
    _split_q_nope_pe = forward_mla.DeepseekMLAForwardMixin._split_q_nope_pe

    def __init__(
        self,
        *,
        pre: dict,
        use_dsa: bool = True,
        indexer=None,
        dcp_size: int = 1,
        q_rep_phase: bool = False,
        has_w_kc_qrep: bool = False,
        has_q_b_proj_qrep: bool = False,
        run_indexer: bool = True,
    ):
        self.q_lora_rank = 16
        self.kv_lora_rank = 8
        self.qk_nope_head_dim = 4
        self.qk_rope_head_dim = 4
        self.qk_head_dim = 8
        self.num_local_heads = 2
        self.dcp_size = dcp_size
        self.use_dsa = use_dsa
        self.use_deep_gemm_bmm = False
        self.save_kv_cache = False
        self.rotary_emb = None
        self.w_kc_qrep = torch.empty(1) if has_w_kc_qrep else None
        self.q_b_proj_qrep_weight = torch.empty(1) if has_q_b_proj_qrep else None
        self.indexer = indexer
        self.layer_id = 3
        self._q_rep_phase = q_rep_phase
        self._run_indexer = run_indexer
        self._mono_pre = pre

    def is_dcp_q_replicate_phase(self, forward_batch):
        return self._q_rep_phase

    def is_dcp_mla_decode_phase(self, forward_batch):
        return True

    def _dcp_q_gather_dtype(self):
        return None

    def should_run_indexer(self, prev_topk_indices=None):
        return self._run_indexer

    def _applies_rope_in_prepare(self, forward_batch):
        return False


def _mono_pre(*, rows: int, q_heads: int, include_q_lora: bool = True) -> dict:
    pre = {
        "q": torch.zeros(rows, q_heads * 8, dtype=torch.bfloat16),
        "latent": torch.zeros(rows, 12, dtype=torch.bfloat16),
        "k_nope": torch.zeros(rows, 8, dtype=torch.bfloat16),
        "q_nope_out": torch.zeros(rows, q_heads, 8, dtype=torch.bfloat16),
    }
    if include_q_lora:
        pre["q_lora"] = torch.zeros(rows, 16, dtype=torch.bfloat16)
    return pre


def _prepare(
    attn: _MonoPreAttn,
    *,
    rows: int,
    prev_topk_indices=None,
    gather_calls=None,
):
    def _gather(q_nope_out, q_pe, dtype):
        if gather_calls is not None:
            gather_calls.append((q_nope_out, q_pe, dtype))
        return q_nope_out, q_pe

    with mock.patch.object(
        forward_mla_rocm,
        "all_gather_q_for_mla_decode",
        side_effect=_gather,
    ):
        return attn.forward_absorb_rocm_prepare(
            positions=torch.zeros(rows, dtype=torch.int64),
            hidden_states=torch.zeros(rows, 16, dtype=torch.bfloat16),
            forward_batch=_batch(ForwardMode.TARGET_VERIFY),
            zero_allocator=None,
            prev_topk_indices=prev_topk_indices,
        )


class TestMonoPreQReplicateShape(CustomTestCase):
    def test_q_heads_follow_q_replicate_active(self):
        """Replicated full-head Q keeps the token count and skips the DCP Q gather.

        Q stays at local heads and runs the DCP Q gather unless the q-replicate phase is on and both replicated weights exist.
        """
        cases = [
            (True, True, True, 16, False),
            (False, True, True, 2, True),
            (True, False, False, 2, True),
            (True, True, False, 2, True),
            (True, False, True, 2, True),
        ]
        for q_rep_phase, has_w_kc, has_q_b, q_heads, expect_gather in cases:
            with self.subTest(
                q_rep_phase=q_rep_phase, has_w_kc=has_w_kc, has_q_b=has_q_b
            ):
                attn = _MonoPreAttn(
                    pre=_mono_pre(rows=4, q_heads=q_heads),
                    dcp_size=8,
                    q_rep_phase=q_rep_phase,
                    has_w_kc_qrep=has_w_kc,
                    has_q_b_proj_qrep=has_q_b,
                    run_indexer=False,
                )
                gather_calls = []
                result = _prepare(attn, rows=4, gather_calls=gather_calls)
                q_pe, q_nope_out = result[0], result[2]
                self.assertEqual(tuple(q_pe.shape), (4, q_heads, 4))
                self.assertEqual(tuple(q_nope_out.shape), (4, q_heads, 8))
                if expect_gather:
                    self.assertEqual(len(gather_calls), 1)
                    gathered_q_nope_out, gathered_q_pe, _ = gather_calls[0]
                    self.assertEqual(tuple(gathered_q_pe.shape), (4, 2, 4))
                    self.assertEqual(tuple(gathered_q_nope_out.shape), (4, 2, 8))
                else:
                    self.assertEqual(gather_calls, [])

    def test_mismatched_q_width_raises_instead_of_silently_reshaping(self):
        """A Q whose shape disagrees with the latent row count or active head width raises ValueError."""
        cases = [
            # 8 rows of local-width Q fill one full-head row, so view(-1, ...) would pass.
            ("local_width_under_q_replicate", _mono_pre(rows=8, q_heads=2)),
            # Same total elements (1024) as (8, 16, 8) with wrong row count, so bare view(8, 16, 8) would pass.
            (
                "same_numel_wrong_rows",
                {
                    **_mono_pre(rows=8, q_heads=16),
                    "q": torch.zeros(16, 64, dtype=torch.bfloat16),
                },
            ),
        ]
        for label, pre in cases:
            with self.subTest(case=label):
                attn = _MonoPreAttn(
                    pre=pre,
                    dcp_size=8,
                    q_rep_phase=True,
                    has_w_kc_qrep=True,
                    has_q_b_proj_qrep=True,
                    run_indexer=False,
                )
                with self.assertRaisesRegex(
                    ValueError, r"_mono_pre\['q'\].*q_replicate_active=True"
                ):
                    _prepare(attn, rows=8)


class TestMonoPreIndexerGuard(CustomTestCase):
    def test_mono_pre_runs_indexer_only_for_dsa(self):
        """A non-DSA handoff without q_lora returns no top-k indices.

        A DSA handoff runs the indexer, or reuses the previous layer's top-k without it.
        """
        pre = _mono_pre(rows=2, q_heads=2, include_q_lora=False)
        result = _prepare(_MonoPreAttn(pre=pre, use_dsa=False), rows=2)
        self.assertIs(result[2], pre["q_nope_out"])
        self.assertIsNone(result[7])

        sentinel = torch.tensor([[0, 1], [1, 0]])
        calls = []

        def fake_indexer(**kwargs):
            calls.append(kwargs)
            return sentinel

        attn = _MonoPreAttn(pre=_mono_pre(rows=2, q_heads=2), indexer=fake_indexer)
        self.assertIs(_prepare(attn, rows=2)[7], sentinel)
        self.assertEqual(len(calls), 1)

        prev = torch.tensor([[1, 0], [0, 1]])
        attn = _MonoPreAttn(
            pre=_mono_pre(rows=2, q_heads=2),
            indexer=fake_indexer,
            run_indexer=False,
        )
        self.assertIs(_prepare(attn, rows=2, prev_topk_indices=prev)[7], prev)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
