"""The gates that route ROCm MLA through fused RoPE + KV-write kernels.

Two predicates: the gfx95 one that also folds in the q absorb, and the gfx1250
decode one for fused_qk_rope_cat_and_cache_mla. Every term names a branch the
unfused path would otherwise have taken, so the fused path is only equivalent
where all of them hold. A term quietly dropped would route a shape the kernel
does not implement, and the wrong answer would look like a plausible one.

The gfx95 caller carries one further term, ``not q_replicate_active``, which
needs a ForwardBatch to evaluate and so is not part of that predicate.

On gfx942 an FP8 ``w_vc`` reaches the V absorb's torch.bmm, which takes bf16.
``post_load_weights`` dequantizes it once (``w_vc_bf16``); a reload writes into the
same tensor, which CUDA graphs captured before the reload still read. CP decode
attention TP cuts ``w_vc`` to a rank's heads for a decode step, and the kept
tensor with it.
"""

import contextlib
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.cp import cp_decode_attn_tp
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v2
from sglang.srt.models.deepseek_common import deepseek_weight_loader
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


class _AbsorbedMqa(_Mqa):
    def __call__(self, q, k, v, forward_batch, *, save_kv_cache, **kwargs):
        super().__call__(q, k, v, forward_batch, save_kv_cache=save_kv_cache)


class TestIndexerFrontMlaRows(CustomTestCase):
    """The KV rows the FP4 indexer front may store in place of the DSA backend."""

    def test_offered_only_where_the_backend_stores_them_unchanged(self):
        """Rows with RoPE still due or from prefill must stay with the backend."""
        latent = torch.randn(4, 576).bfloat16()
        k_nope = torch.randn(4, 512).bfloat16()

        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

        fp4_indexer = mock.Mock(spec=Indexer, fp4_index_k=True)

        def offered(mode=ForwardMode.TARGET_VERIFY, **overrides):
            attn = _attn(
                attn_mqa=SimpleNamespace(is_cross_attention=False),
                is_dcp_mla_decode_phase=lambda batch: False,
                **{
                    "indexer": fp4_indexer,
                    "rotary_emb": None,
                    "kv_lora_rank": 512,
                    "save_kv_cache": True,
                    **overrides,
                },
            )
            batch = _batch(
                mode, out_cache_loc=torch.arange(4), out_cache_loc_is_physical=False
            )
            with mock.patch.object(forward_mla_rocm, "_use_aiter_gfx95", True):
                return forward_mla_rocm._indexer_front_mla_rows(
                    attn, batch, k_nope, latent, pack_q8_for_asm=False
                )

        rows = offered()
        self.assertIs(rows.k_nope, k_nope)
        self.assertTrue(torch.equal(rows.k_rope, latent[:, 512:]))
        self.assertFalse(rows.stored)
        self.assertIsNone(offered(rotary_emb=object()))
        self.assertIsNone(offered(mode=ForwardMode.EXTEND))
        # a layer that reads another layer's KV must not store any
        self.assertIsNone(offered(save_kv_cache=False))

    def test_core_stores_the_rows_unless_the_front_did(self):
        """A front that fell back leaves the store to the backend; a stored row
        is not written twice."""
        from sglang.kernels.ops.kvcache.mla_buffer import Fp8DsMlaRows

        for stored in (False, True):
            attn = _RocmAttn(
                current_attention_backend="dsa",
                rotary_emb=None,
                attn_mqa=_AbsorbedMqa(),
                _skip_rope_for_dsa_tilelang_fused=lambda: False,
                is_dcp_mla_decode_phase=lambda forward_batch: False,
            )
            rows = Fp8DsMlaRows(
                k_nope=torch.empty(2, 512), k_rope=torch.empty(2, 64), stored=stored
            )
            # the gfx950 value projection reads the published exec config
            with (
                mock.patch.object(forward_mla_rocm, "_use_aiter_gfx95", False),
                self.assertRaises(_CoreDone),
            ):
                attn.forward_absorb_rocm_core(
                    torch.empty(2, 1, 64),
                    torch.empty(2, 1, 64),
                    torch.empty(2, 1, 512),
                    torch.empty(2, 1, 512),
                    _batch(ForwardMode.TARGET_VERIFY),
                    None,
                    torch.zeros(2, dtype=torch.int64),
                    None,
                    None,
                    None,
                    mla_rows=rows,
                )
            self.assertEqual(attn.attn_mqa.save_kv_cache, not stored)


class TestPrepareHandsTheRowsToTheFrontAndCore(CustomTestCase):
    """Each prepare branch that runs the indexer offers it the KV rows and returns
    them, so core stores the KV exactly when the front did not."""

    T, H = 2, 4

    def _attn(self, calls, front_stores, **overrides):
        def indexer(**kwargs):
            calls.append(kwargs)
            if front_stores and "mla_rows" in kwargs:
                kwargs["mla_rows"].stored = True
            return "topk"

        fields = dict(
            current_attention_backend="dsa",
            rotary_emb=None,
            attn_mqa=_AbsorbedMqa(),
            _skip_rope_for_dsa_tilelang_fused=lambda: False,
            is_dcp_mla_decode_phase=lambda forward_batch: False,
            is_dcp_q_replicate_phase=lambda forward_batch: False,
            should_run_indexer=lambda prev_topk_indices: True,
            _split_q_nope_pe=lambda q, latent: (
                q[..., :128],
                q[..., 128:],
                latent[..., 512:].unsqueeze(1),
            ),
            indexer=indexer,
            layer_id=_LAYER_ID,
            q_lora_rank=16,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            qk_head_dim=192,
            num_local_heads=self.H,
            use_dsa=True,
            use_deep_gemm_bmm=False,
            alt_stream=None,
            q_a_layernorm=lambda x: x,
            kv_a_layernorm=lambda x: x,
            q_b_proj=SimpleNamespace(weight=torch.empty(1)),
            q_b_proj_forward=lambda q: torch.zeros(self.T, self.H, 192),
            w_kc_qrep=None,
            q_b_proj_qrep_weight=None,
        )
        fields.update(overrides)
        return _RocmAttn(**fields)

    def _prepare(self, attn, mode):
        T, H = self.T, self.H
        qkv = torch.zeros(T, 16 + 576)
        with (
            mock.patch.object(forward_mla_rocm, "_use_aiter_gfx95", False),
            mock.patch.object(forward_mla_rocm, "_use_aiter", False),
            mock.patch.object(
                forward_mla_rocm,
                "get_attn_tp_context",
                return_value=SimpleNamespace(fetch_qkv_latent=lambda: qkv),
            ),
            mock.patch.object(
                forward_mla_rocm,
                "rocm_absorb_q_bmm",
                side_effect=lambda attn, q_nope, **kw: torch.zeros(H, T, 512),
            ),
        ):
            return attn.forward_absorb_rocm_prepare(
                torch.zeros(T, dtype=torch.int64),
                torch.zeros(T, 8),
                _batch(mode),
                None,
            )

    def test_every_indexer_branch_hands_the_rows_on(self):
        from sglang.kernels.ops.kvcache.mla_buffer import Fp8DsMlaRows

        T, H = self.T, self.H
        pre = {
            "q": torch.zeros(T, H * 192),
            "latent": torch.zeros(T, 576),
            "k_nope": torch.zeros(T, 512),
            "q_lora": torch.zeros(T, 16),
            "q_nope_out": torch.zeros(T, H, 512),
        }
        stream = mock.MagicMock()
        # name, prepare's operands, forward mode, patches that pick the branch
        branches = (
            ("monokernel front", dict(_mono_pre=pre), ForwardMode.TARGET_VERIFY, ()),
            ("q_lora", {}, ForwardMode.TARGET_VERIFY, ()),
            (
                "alt-stream decode capture",
                dict(alt_stream=stream),
                ForwardMode.DECODE,
                (
                    mock.patch(
                        "sglang.srt.model_executor.runner.get_is_capture_mode",
                        return_value=True,
                    ),
                    mock.patch.object(
                        torch.cuda, "current_stream", return_value=stream
                    ),
                    mock.patch.object(
                        torch.cuda, "stream", return_value=mock.MagicMock()
                    ),
                ),
            ),
        )
        for name, operands, mode, patches in branches:
            for offered, front_stores in ((False, False), (True, False), (True, True)):
                with self.subTest(name, offered=offered, front_stores=front_stores):
                    calls = []
                    attn = self._attn(calls, front_stores, **operands)
                    rows = (
                        Fp8DsMlaRows(
                            k_nope=torch.empty(T, 512), k_rope=torch.empty(T, 64)
                        )
                        if offered
                        else None
                    )
                    with contextlib.ExitStack() as stack:
                        for patch in patches:
                            stack.enter_context(patch)
                        stack.enter_context(
                            mock.patch.object(
                                forward_mla_rocm,
                                "_indexer_front_mla_rows",
                                return_value=rows,
                            )
                        )
                        state = self._prepare(attn, mode)
                    self.assertEqual(len(calls), 1)
                    self.assertIs(calls[0].get("mla_rows"), rows)
                    self.assertIs(state[-1], rows)
                    with (
                        mock.patch.object(forward_mla_rocm, "_use_aiter_gfx95", False),
                        self.assertRaises(_CoreDone),
                    ):
                        attn.forward_absorb_rocm_core(*state)
                    self.assertEqual(attn.attn_mqa.save_kv_cache, not front_stores)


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


_HEADS, _NOPE, _V, _RANK = 2, 32, 32, 64


def _fp8_kv_b_proj(seed):
    """kv_b_proj as a per-tensor FP8 checkpoint stores it: e4m3fn, one scale for the
    layer. post_load_weights turns it into e4m3fnuz where the platform's FP8 is."""
    rows = _HEADS * (_NOPE + _V)
    w = torch.randn(rows, _RANK, generator=torch.Generator().manual_seed(seed))
    scale = w.abs().max() / 448.0
    return (w / scale).to(torch.float8_e4m3fn), scale.view(1)


def _unloaded_attn(weight, weight_scale=None):
    kv_b_proj = SimpleNamespace(weight=weight, quant_method=None, scheme=None)
    if weight_scale is not None:
        kv_b_proj.weight_scale = weight_scale
    return SimpleNamespace(
        kv_b_proj=kv_b_proj,
        o_proj=SimpleNamespace(weight=torch.empty(0, dtype=torch.bfloat16)),
        num_local_heads=_HEADS,
        qk_nope_head_dim=_NOPE,
        v_head_dim=_V,
        w_kc=None,
        w_vc=None,
        w_scale=1.0,
        w_vc_bf16=None,
        w_scale_k=None,
        w_scale_v=None,
        use_deep_gemm_bmm=False,
    )


def _post_load(attn):
    model = SimpleNamespace(
        config=SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"]),
        model=SimpleNamespace(
            start_layer=0, end_layer=1, layers=[SimpleNamespace(self_attn=attn)]
        ),
        quant_config=None,
    )
    with mock.patch.multiple(
        deepseek_weight_loader,
        _is_gfx942_supported=True,
        _is_fp8_fnuz=True,  # is_fp8_fnuz() is the gfx94x check
        _use_aiter_gfx95=False,
        _is_hip=True,
    ):
        deepseek_weight_loader.DeepseekV2WeightLoaderMixin.post_load_weights(model)


def _v_absorb(attn, attn_output, *, piecewise):
    kernel = SimpleNamespace(enable_amd_monokernel=False)
    with mock.patch.multiple(
        forward_mla_rocm,
        _use_aiter_gfx95=False,
        _use_gfx1250_absorb_bmm=False,
        is_in_tc_piecewise_cuda_graph=lambda: piecewise,
        get_exec=lambda: SimpleNamespace(kernel=kernel),
    ):
        return forward_mla_rocm.rocm_absorb_v_bmm(attn, attn_output)


@contextmanager
def _decode_attn_tp(attn, *, size, rank):
    """``attn`` inside DeepseekV2AttentionMLA.maybe_use_decode_attn_tp, on a decode
    step of rank ``rank`` of ``size`` attention CP ranks."""
    # what the method reads of the module besides its absorbed weights
    attn.q_lora_rank = _RANK
    attn.num_heads = _HEADS
    attn.q_b_proj = SimpleNamespace(output_size_per_partition=_HEADS)
    attn.o_proj.output_size_per_partition = _HEADS
    attn.attn_mqa = SimpleNamespace(tp_q_head_num=_HEADS)
    attn.defer_cp_decode_attn_tp = False
    # the switch under both of its names: the older flag and the mode after it
    parallel = SimpleNamespace(
        enable_cp_decode_attn_tp=True,
        cp_decode_attn_mode="tp",
        attn_cp_size=size,
        attn_cp_rank=rank,
    )
    with ExitStack() as stack:
        stack.enter_context(
            mock.patch.multiple(
                cp_decode_attn_tp,
                get_parallel=lambda: parallel,
                is_cp_active=lambda forward_batch: False,
                dsa_use_prefill_cp=lambda forward_batch: False,
            )
        )
        ctx = cp_decode_attn_tp.CpDecodeAttnTpContext()
        stack.enter_context(
            mock.patch.object(deepseek_v2, "get_cp_decode_attn_tp_ctx", lambda: ctx)
        )
        stack.enter_context(
            deepseek_v2.DeepseekV2AttentionMLA.maybe_use_decode_attn_tp(attn, _batch())
        )
        yield


class TestVAbsorbWeight(CustomTestCase):
    def test_reload_rewrites_the_tensor_captured_graphs_read(self):
        """A reload writes the new bf16 w_vc into the tensor kept at the first load,
        which CUDA graphs captured before the reload still read.
        Red if post_load_weights gives w_vc_bf16 a new tensor on a reload,
        or leaves the old weight in the kept one."""
        attn = _unloaded_attn(*_fp8_kv_b_proj(0))
        _post_load(attn)
        kept, before = attn.w_vc_bf16, attn.w_vc_bf16.clone()

        attn.kv_b_proj.weight, attn.kv_b_proj.weight_scale = _fp8_kv_b_proj(1)
        _post_load(attn)
        self.assertIs(attn.w_vc_bf16, kept)
        self.assertFalse(torch.equal(kept, before))
        reloaded = forward_mla_rocm._absorb_weight_bf16(attn.w_vc, attn.w_scale)
        self.assertTrue(torch.equal(kept, reloaded))

    def test_absorb_reads_the_kept_weight_with_the_same_result(self):
        """The V absorb reads the kept bf16 w_vc, in a piecewise CUDA graph or not,
        and its output has the bits of dequantizing w_vc on the call.
        Red if rocm_absorb_v_bmm dequantizes w_vc again while one is kept,
        or the kept one changes the output by a bit."""
        attn = _unloaded_attn(*_fp8_kv_b_proj(0))
        _post_load(attn)
        self.assertEqual(attn.w_vc.dtype, torch.float8_e4m3fnuz)
        kept = attn.w_vc_bf16
        attn_output = torch.randn(3, _HEADS, _RANK).bfloat16()
        for piecewise in (False, True):
            with self.subTest(piecewise=piecewise):
                attn.w_vc_bf16 = None
                per_call = _v_absorb(attn, attn_output, piecewise=piecewise)
                attn.w_vc_bf16 = kept
                with mock.patch.object(
                    forward_mla_rocm,
                    "_absorb_weight_bf16",
                    side_effect=AssertionError("dequantized w_vc again"),
                ):
                    out = _v_absorb(attn, attn_output, piecewise=piecewise)
                self.assertEqual(out.shape, (3, _HEADS * _V))
                self.assertTrue(torch.equal(out, per_call))

    def test_cp_decode_attn_tp_cuts_the_kept_weight_with_w_vc(self):
        """Under CP decode attention TP a decode step runs on this rank's heads:
        maybe_use_decode_attn_tp cuts w_vc to them for the block, and the absorb
        reads the kept tensor of the same heads. Both are whole again after it.
        Red if maybe_use_decode_attn_tp leaves w_vc_bf16 out of the tensors it cuts."""
        attn = _unloaded_attn(*_fp8_kv_b_proj(0))
        _post_load(attn)
        whole, whole_kept = attn.w_vc, attn.w_vc_bf16
        size, rank = 2, 1
        heads = _HEADS // size
        mine = slice(rank * heads, (rank + 1) * heads)
        attn_output = torch.randn(3, heads, _RANK).bfloat16()
        with _decode_attn_tp(attn, size=size, rank=rank):
            self.assertEqual(attn.num_local_heads, heads)
            self.assertEqual(attn.w_vc.shape[0], heads)
            kept = attn.w_vc_bf16
            # the kept tensor is the dequantized slice of w_vc
            sliced = forward_mla_rocm._absorb_weight_bf16(attn.w_vc, attn.w_scale)
            self.assertTrue(torch.equal(kept, sliced))
            self.assertTrue(torch.equal(kept, whole_kept[mine]))
            for piecewise in (False, True):
                with self.subTest(piecewise=piecewise):
                    attn.w_vc_bf16 = None
                    per_call = _v_absorb(attn, attn_output, piecewise=piecewise)
                    attn.w_vc_bf16 = kept
                    out = _v_absorb(attn, attn_output, piecewise=piecewise)
                    self.assertEqual(out.shape, (3, heads * _V))
                    self.assertTrue(torch.equal(out, per_call))
        self.assertIs(attn.w_vc, whole)
        self.assertIs(attn.w_vc_bf16, whole_kept)
        self.assertEqual(attn.num_local_heads, _HEADS)


if __name__ == "__main__":
    unittest.main()
