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

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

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


class TestMlaValueProjectionRequest(CustomTestCase):
    """The request that lets the DSA Triton sparse MLA merge its split reduce
    with the v absorb and the output gate (_mla_value_projection)."""

    _ROWS, _HEADS, _V_DIM = 8, 12, 128

    def setUp(self):
        from sglang.srt.models.kimi_k3_amd import kimi_k3_hip

        kernel = SimpleNamespace(
            enable_amd_monokernel=True, dsa_decode_backend="triton"
        )
        for target, name, value in (
            (forward_mla_rocm, "_use_aiter_gfx95", True),
            (forward_mla_rocm, "get_exec", lambda: SimpleNamespace(kernel=kernel)),
            (forward_mla_rocm, "is_in_tc_piecewise_cuda_graph", lambda: False),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for name, value in (
            ("_is_gfx95", True),
            ("has_mono_output_gate_hip", kimi_k3_hip.has_mono_output_gate_hip),
            ("mono_output_gate_hip", kimi_k3_hip.mono_output_gate_hip),
        ):
            patcher = mock.patch(
                f"sglang.srt.models.kimi_k3.{name}", value, create=True
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    def _attn(self, *, mono_gate=None, g_proj=None, **overrides):
        from sglang.srt.models.kimi_k3 import KimiK3MLAAttention

        class _Attn(KimiK3MLAAttention):
            def __init__(self):
                torch.nn.Module.__init__(self)

        attn = _Attn()
        fields = dict(
            use_dsa=True,
            current_attention_backend="dsa",
            dcp_size=1,
            use_deep_gemm_bmm=False,
            w_vc=torch.empty(
                self._HEADS, self._V_DIM, 512, dtype=torch.bfloat16
            ).transpose(1, 2),
            w_scale=1.0,
            num_local_heads=self._HEADS,
            kv_lora_rank=512,
            kv_b_proj=SimpleNamespace(set_lora=False),
            o_proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
            g_proj=g_proj,
            use_output_gate=True,
            _gate_hidden_states=torch.empty(self._ROWS, 64, dtype=torch.bfloat16),
            _gate_pending_stream=None,
            _gate_alt_stream=None,
        )
        fields.update(overrides)
        for name, value in fields.items():
            setattr(attn, name, value)
        if mono_gate is not None:
            attn.__dict__["_mono_pre"] = {"gate": mono_gate}
        return attn

    def _request(self, attn):
        return forward_mla_rocm._mla_value_projection(
            attn, _batch(ForwardMode.TARGET_VERIFY), self._ROWS
        )

    def test_off_where_core_works_between_attention_and_absorb(self):
        """DCP merges the ranks' latents after attention, and a kv_b LoRA corrects
        v from the latent: a projection inside attention would skip either one
        without a trace."""
        self.assertIsNotNone(self._request(self._attn()))
        self.assertIsNone(self._request(self._attn(dcp_size=2)))
        lora = SimpleNamespace(set_lora=True)
        self.assertIsNone(self._request(self._attn(kv_b_proj=lora)))

    def test_takes_only_a_monokernel_gate_and_only_once(self):
        """The output gate is applied exactly once: a monokernel gate moves into the
        request and out of the o_proj wrapper's reach; without one the request
        carries none, and g_proj still runs beside attention, not before it."""
        gate = torch.randn(self._ROWS, self._HEADS * self._V_DIM).bfloat16()
        attn = self._attn(mono_gate=gate)
        request = self._request(attn)
        self.assertIs(request.gate, gate)
        self.assertIsNone(attn._gate_hidden_states)
        self.assertEqual(request.out.shape, (self._ROWS, self._HEADS, self._V_DIM))
        self.assertFalse(request.projected)

        g_proj = mock.MagicMock()
        attn = self._attn(g_proj=g_proj)
        hidden = attn._gate_hidden_states
        request = self._request(attn)
        self.assertIsNone(request.gate)
        self.assertIs(attn._gate_hidden_states, hidden)
        self.assertEqual(g_proj.call_count, 0)

    def test_no_request_for_weights_the_tiles_do_not_cover(self):
        """A v_head_dim not a multiple of 32, a kv_lora_rank not a multiple of 64,
        or a w_vc not shaped like the latent makes no request, before it can take
        the gate: rocm_absorb_v_bmm's bmm and the o_proj wrapper's gate run."""
        heads = self._HEADS
        for rank, k, v_dim in ((512, 512, 48), (96, 96, 128), (256, 512, 128)):
            w_vc = torch.empty(heads, v_dim, k, dtype=torch.bfloat16).transpose(1, 2)
            gate = torch.randn(self._ROWS, heads * v_dim).bfloat16()
            attn = self._attn(mono_gate=gate, w_vc=w_vc, kv_lora_rank=rank)
            hidden = attn._gate_hidden_states
            self.assertIsNone(self._request(attn), (rank, k, v_dim))
            self.assertIs(attn._gate_hidden_states, hidden)

    def test_gate_applied_once_on_both_sides_of_the_row_limit(self):
        """Through o_proj's wrapper, a layer's output is absorb * sigmoid(gate) with
        the gate applied exactly once: by the attention that served the request,
        by the finishing absorb when attention declined it, and past the row
        limit, where no request is made, by rocm_absorb_v_bmm's absorb."""
        from sglang.kernels.ops.attention.dsa import mla_v_absorb as _vab

        heads, k, v_dim = self._HEADS, 512, self._V_DIM
        limit = _vab.REDUCE_MAX_TOKENS
        torch.manual_seed(0)
        w_vc = torch.randn(heads, v_dim, k).bfloat16().transpose(1, 2)
        gates = []

        def absorb(latent, weight, out, gate=None):
            torch.bmm(latent.transpose(0, 1), weight, out=out.transpose(0, 1))
            if gate is not None:
                out.mul_(torch.sigmoid(gate).view_as(out))
            gates.append(gate)
            return out

        for rows, served in (
            (limit - 1, True),
            (limit, True),
            (limit, False),
            (limit + 1, None),
        ):
            gates.clear()
            gate = torch.randn(rows, heads * v_dim).bfloat16()
            latent = torch.randn(rows, heads, k).bfloat16()
            want = torch.bmm(latent.transpose(0, 1), w_vc).transpose(0, 1)
            want = want.flatten(1, 2) * torch.sigmoid(gate)
            attn = self._attn(
                mono_gate=gate,
                w_vc=w_vc,
                w_kc=torch.empty(1, dtype=torch.bfloat16),
                _gate_hidden_states=torch.empty(rows, 64, dtype=torch.bfloat16),
                _cached_output_gate=None,
                _return_pre_o_proj=False,
                _orig_o_proj_forward=lambda x, *args, **kwargs: x,
            )
            request = forward_mla_rocm._mla_value_projection(
                attn, _batch(ForwardMode.TARGET_VERIFY), rows
            )
            with mock.patch.object(_vab, "mla_v_absorb", absorb):
                if served is None:
                    self.assertIsNone(request)
                    x = forward_mla_rocm.rocm_absorb_v_bmm(attn, latent)
                else:
                    self.assertIs(request.gate, gate)
                    if served:
                        absorb(latent, request.weight, request.out, request.gate)
                        request.projected = True
                    x = forward_mla_rocm._finish_mla_value_projection(
                        attn, latent.flatten(1, 2), request
                    )
            self.assertEqual(len(gates), 1, (rows, served))
            self.assertIs(gates[0], gate)
            self.assertIsNone(attn._gate_hidden_states)
            got = attn._gated_o_proj_forward(x)
            self.assertTrue(torch.equal(got, want), (rows, served))

    def test_request_travels_from_the_attention_core_to_the_kernel_and_back(self):
        """forward_absorb_rocm_core hands its request to attn_mqa, the DSA backend
        hands it to triton_sparse_mla_fwd unchanged, and the core finishes only what
        the kernel did not: o_proj sees the gated absorb exactly once either way."""
        from sglang.kernels.ops.attention.dsa import mla_v_absorb as _vab
        from sglang.kernels.ops.attention.dsa import triton_sparse_mla as tsm
        from sglang.srt.layers.attention import dsa_backend

        rows, heads, k, v_dim = self._ROWS, self._HEADS, 512, self._V_DIM
        torch.manual_seed(1)
        w_vc = torch.randn(heads, v_dim, k).bfloat16().transpose(1, 2)
        latent = torch.randn(rows, heads, k).bfloat16()
        gate = torch.randn(rows, heads * v_dim).bfloat16()
        absorbed = torch.bmm(latent.transpose(0, 1), w_vc).transpose(0, 1)
        want = absorbed.flatten(1, 2) * torch.sigmoid(gate)

        def project(request):
            torch.bmm(
                latent.transpose(0, 1), request.weight, out=request.out.transpose(0, 1)
            )
            request.out.mul_(torch.sigmoid(request.gate).view_as(request.out))
            request.projected = True

        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            head_dim=k + 64,
            v_head_dim=k,
            scaling=0.1,
            is_cross_attention=False,
        )
        backend = mock.MagicMock()
        backend.dsa_decode_impl = "triton"
        backend.use_mha = False
        backend.attn_dcp_size = 1
        backend.dsa_shards_index_k = False
        backend.use_fused_topk = True
        backend.forward_metadata.dcp_gathered_prefill = False
        backend.forward_metadata.max_seq_len_k = 100
        backend._resolve_kpool_tail_backend = lambda topk, impl: impl
        backend._pad_topk_indices = lambda topk, n: topk
        backend._get_fused_topk_page_table = lambda topk: topk
        backend.dsa_index_kpool = 0
        backend.hisparse_coordinator = None
        batch = _batch(ForwardMode.TARGET_VERIFY)
        seen = []

        def cpu_absorb(x, weight, out, gate=None):
            torch.bmm(x.transpose(0, 1), weight, out=out.transpose(0, 1))
            if gate is not None:
                out.mul_(torch.sigmoid(gate).view_as(out))
            return out

        for kernel_projects in (True, False):
            seen.clear()

            def kernel(**kwargs):
                request = kwargs["value_projection"]
                seen.append(request)
                if kernel_projects:
                    project(request)
                    return request.out.unsqueeze(0)
                return latent.flatten(1, 2).view(1, rows, heads, k)

            def attn_mqa(q, k_, v_, fb, **kwargs):
                request = kwargs["value_projection"]
                result = dsa_backend.DeepseekSparseAttnBackend.forward_extend(
                    backend,
                    q,
                    None,
                    None,
                    layer,
                    fb,
                    q_rope=kwargs["q_rope"],
                    topk_indices=kwargs["topk_indices"],
                    value_projection=request,
                    save_kv_cache=False,
                )
                return result

            attn = self._attn(mono_gate=gate, w_vc=w_vc)
            attn.attn_mqa = attn_mqa
            attn._orig_o_proj_forward = lambda x, *args, **kwargs: x
            attn._return_pre_o_proj = False
            attn._cached_output_gate = None
            attn.o_proj = lambda x: (attn._gated_o_proj_forward(x), None)
            attn.o_proj.weight = torch.empty(1, dtype=torch.bfloat16)
            attn.next_skip_topk = None
            attn.save_kv_cache = False
            attn.rotary_emb = None
            q_nope_out = torch.zeros(rows, heads, k, dtype=torch.bfloat16)
            q_pe = torch.zeros(rows, heads, 64, dtype=torch.bfloat16)
            topk = torch.zeros(rows, 4, dtype=torch.int32)
            with (
                mock.patch.object(tsm, "triton_sparse_mla_fwd", kernel),
                mock.patch.object(_vab, "mla_v_absorb", cpu_absorb),
                mock.patch.object(dsa_backend, "_IS_GFX95", False),
                mock.patch.object(attn, "is_dcp_mla_decode_phase", lambda fb: False),
            ):
                out = attn.forward_absorb_rocm_core(
                    q_pe, None, q_nope_out, None, batch, None, None, topk, None
                )
            self.assertEqual(len(seen), 1, kernel_projects)
            self.assertIs(seen[0].gate, gate)
            self.assertEqual(seen[0].projected, kernel_projects)
            self.assertTrue(torch.equal(out, want), kernel_projects)

    def test_finish_without_the_absorb_runs_the_bmm_and_the_gate_it_took(self):
        """A latent mla_v_absorb does not take (fp32 here) gets the bmm and the
        gate the request took, as rocm_absorb_v_bmm and the o_proj wrapper would
        have applied them."""
        from sglang.kernels.ops.attention.dsa import mla_v_absorb as _vab

        rows, heads, k, v_dim = self._ROWS, self._HEADS, 512, self._V_DIM
        torch.manual_seed(0)
        w_vc = torch.randn(heads, v_dim, k).bfloat16().transpose(1, 2)
        attn = SimpleNamespace(
            num_local_heads=heads,
            kv_lora_rank=k,
            o_proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
        )
        latent = torch.randn(rows, heads * k)
        absorbed = torch.bmm(
            latent.view(rows, heads, k).bfloat16().transpose(0, 1), w_vc
        )
        absorbed = absorbed.transpose(0, 1).flatten(1, 2)
        for gate in (None, torch.randn(rows, heads * v_dim).bfloat16()):
            request = _vab.MlaValueProjection(
                weight=w_vc,
                out=torch.empty(rows, heads, v_dim, dtype=torch.bfloat16),
                gate=gate,
            )
            got = forward_mla_rocm._finish_mla_value_projection(attn, latent, request)
            want = absorbed if gate is None else absorbed * torch.sigmoid(gate)
            self.assertTrue(torch.equal(got, want))


class TestDeclinedGateIsCachedNotRecomputed(CustomTestCase):
    def test_declined_gate_is_cached_once_and_g_proj_runs_once(self):
        """A gate the absorb cannot take (fp32 here) is kept on the layer, and the real
        o_proj wrapper applies it once without running g_proj again."""
        from sglang.srt.models import kimi_k3
        from sglang.srt.models.kimi_k3 import KimiK3MLAAttention
        from sglang.srt.models.kimi_k3_amd.kimi_k3_hip import (
            consume_mla_output_gate_hip,
        )

        tokens, heads, v_dim = 8, 12, 128

        class _Proj:
            def __init__(self):
                self.weight = torch.empty(heads * v_dim, 4, dtype=torch.bfloat16)
                self.calls = 0

            def __call__(self, x):
                self.calls += 1
                return (torch.zeros(x.shape[0], heads * v_dim, dtype=torch.float32),)

        class _Attn(KimiK3MLAAttention):
            def __init__(self, proj):
                torch.nn.Module.__init__(self)
                self.use_output_gate = True
                self._gate_hidden_states = torch.empty(tokens, 4, dtype=torch.bfloat16)
                self._gate_pending_stream = None
                self._gate_alt_stream = None
                self._gate_bs_limit = 64
                self.o_proj = SimpleNamespace(
                    weight=torch.empty(1, dtype=torch.bfloat16)
                )
                self.g_proj = proj

        proj = _Proj()
        attn = _Attn(proj)
        with mock.patch.object(kimi_k3, "_is_gfx95", False):
            gate = consume_mla_output_gate_hip(
                attn, tokens=tokens, heads=heads, v_dim=v_dim
            )
        self.assertIsNone(gate)
        self.assertEqual(proj.calls, 1)
        self.assertIsNotNone(attn._cached_output_gate)
        self.assertEqual(attn._cached_output_gate.dtype, torch.float32)

        cached = attn._cached_output_gate
        x = torch.randn(tokens, heads * v_dim).bfloat16()
        attn._return_pre_o_proj = False
        attn._orig_o_proj_forward = lambda value, *args, **kwargs: value
        out = attn._gated_o_proj_forward(x)
        torch.testing.assert_close(out, x * torch.sigmoid(cached))
        self.assertEqual(proj.calls, 1)
        self.assertIsNone(attn._cached_output_gate)
        self.assertIsNone(attn._gate_hidden_states)


class TestOutputGateStreamJoin(CustomTestCase):
    def test_failed_gate_projection_still_joins_and_clears_the_pending_stream(self):
        """A g_proj that raises on the side stream must still join it and clear the
        pending fork, so the next forward does not wait on a stale stream."""
        from sglang.srt.models import kimi_k3
        from sglang.srt.models.kimi_k3 import KimiK3MLAAttention

        alt = mock.MagicMock(name="alt_stream")
        current = mock.MagicMock(name="current_stream")

        def failing_proj(_hidden):
            raise RuntimeError("g_proj failed")

        stub = SimpleNamespace(_gate_pending_stream=alt, g_proj=failing_proj)
        with (
            mock.patch.object(kimi_k3, "_is_gfx95", False),
            mock.patch.object(torch.cuda, "current_stream", return_value=current),
            mock.patch.object(torch.cuda, "stream", return_value=mock.MagicMock()),
        ):
            with self.assertRaisesRegex(RuntimeError, "g_proj failed"):
                KimiK3MLAAttention._compute_output_gate(stub, torch.zeros(1))
        current.wait_stream.assert_called_once_with(alt)
        self.assertIsNone(stub._gate_pending_stream)


class TestGateStateDoesNotOutliveForward(CustomTestCase):
    def test_a_forward_that_fails_before_o_proj_leaves_no_gate_for_the_next(self):
        """A gate cached by a forward that raises before o_proj must not reach the next forward."""
        from sglang.srt.models import kimi_k3
        from sglang.srt.models.kimi_k3 import KimiK3MLAAttention

        base = KimiK3MLAAttention.__mro__[1]
        stale = torch.full((2, 4), 0.5)
        seen = []

        def fake_forward(self, positions, hidden_states, *args, **kwargs):
            seen.append(self._cached_output_gate)
            if len(seen) == 1:
                self._cached_output_gate = stale
                raise RuntimeError("attention failed before o_proj")

        class _Attn(KimiK3MLAAttention):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.use_output_gate = True
                self._gate_alt_stream = None
                self._gate_bs_limit = 0
                self._gate_pending_stream = None
                self._cached_output_gate = None

        attn = _Attn()
        hidden = torch.zeros(2, 4)
        with (
            mock.patch.object(kimi_k3, "_is_gfx95", False),
            mock.patch.object(base, "forward", fake_forward),
        ):
            with self.assertRaisesRegex(RuntimeError, "before o_proj"):
                attn.forward(hidden, hidden, None, None)
            attn.forward(hidden, hidden, None, None)
        self.assertIsNone(seen[1])
        self.assertIsNone(attn._cached_output_gate)
        self.assertIs(attn._gate_hidden_states, None)


class TestUngatedForwardLeavesNoGateState(CustomTestCase):
    def test_ungated_forward_neither_reads_nor_raises_on_gate_state(self):
        from sglang.srt.models.kimi_k3 import KimiK3MLAAttention

        base = KimiK3MLAAttention.__mro__[1]

        class _Attn(KimiK3MLAAttention):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.use_output_gate = False

        attn = _Attn()
        x = torch.zeros(1)
        with mock.patch.object(base, "forward", lambda self, *a, **k: "done"):
            self.assertEqual(attn.forward(x, x, None, None), "done")

        def failing(self, *args, **kwargs):
            raise RuntimeError("attention failed")

        with (
            mock.patch.object(base, "forward", failing),
            self.assertRaisesRegex(RuntimeError, "attention failed"),
        ):
            attn.forward(x, x, None, None)


class TestRocmAbsorbGateNeedsGfx95(CustomTestCase):
    def test_monokernel_absorb_takes_no_gate_off_gfx95(self):
        """The monokernel flag alone does not make the absorb consume the K3 gate."""
        from sglang.kernels.ops.attention.dsa import mla_v_absorb as vab

        heads, v_dim, rows = 12, 128, 8
        attn = SimpleNamespace(
            w_vc=torch.empty(heads, 512, v_dim, dtype=torch.bfloat16),
            w_scale=1.0,
            num_local_heads=heads,
            kv_lora_rank=512,
            o_proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
        )
        attn_output = torch.zeros(rows, heads, 512, dtype=torch.bfloat16)
        consume = mock.MagicMock(return_value=None)
        absorb = mock.MagicMock()
        kernel = SimpleNamespace(enable_amd_monokernel=True)
        with (
            mock.patch.object(forward_mla_rocm, "_use_aiter_gfx95", False),
            mock.patch.object(
                forward_mla_rocm, "get_exec", lambda: SimpleNamespace(kernel=kernel)
            ),
            mock.patch.object(forward_mla_rocm, "_is_block_scale_fp8", lambda _: False),
            mock.patch.object(forward_mla_rocm, "is_kv_b_lora_active", lambda _: False),
            mock.patch.object(vab, "covered", lambda *_: True),
            mock.patch.object(vab, "mla_v_absorb", absorb),
            mock.patch(
                "sglang.srt.models.kimi_k3_amd.kimi_k3_hip.consume_mla_output_gate_hip",
                consume,
            ),
        ):
            forward_mla_rocm.rocm_absorb_v_bmm(attn, attn_output)
        consume.assert_not_called()
        self.assertIsNone(absorb.call_args.kwargs["gate"])


if __name__ == "__main__":
    unittest.main()
