"""CPU unit tests for ROCm DSpark GQA draft fastpath wiring in triton_draft_hip."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.kernels.ops.attention.verify_mla as verify_mla_mod
import sglang.srt.layers.attention.triton_backend as triton_backend_mod
import sglang.srt.layers.attention.triton_draft_hip as draft_hip_mod
from sglang.srt.layers.attention.triton_backend import ForwardMetadata
from sglang.srt.layers.attention.triton_backend_hip import (
    init_m31_draft,
    skips_proposal_kv_save,
)
from sglang.srt.layers.attention.triton_draft_hip import init_draft_backend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels.triton_draft import make_triton_backend
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_K31_DRAFT = "DSparkDraftModel"
_M31_DRAFT = "DSparkMiniMaxDraftModel"
_BF16_BUF = torch.empty((1, 2, 4), dtype=torch.bfloat16)
_FP8_BUF = torch.empty((1, 2, 4), dtype=torch.float8_e4m3fn)


def _make_runner(arch):
    alg = SimpleNamespace(
        is_dflash_family=lambda: True,
        is_dflash=lambda: False,
        is_dspark=lambda: True,
    )
    hf = SimpleNamespace(
        architectures=[arch],
        speculators_config={"algorithm": "dspark"},
    )
    return SimpleNamespace(
        spec_algorithm=alg,
        model_config=SimpleNamespace(hf_config=hf),
        gpu_id=0,
    )


def _make_batch(mode, locs, *, mha_one_shot=False, attend_prefix=False):
    return SimpleNamespace(
        forward_mode=mode,
        out_cache_loc=torch.tensor(locs, dtype=torch.int64),
        out_cache_loc_is_physical=True,
        mha_one_shot=mha_one_shot,
        attn_attend_prefix_cache=attend_prefix,
        spec_info=None,
        extend_seq_lens_cpu=None,
    )


def _verify(backend, k_buffer):
    return backend.verify_shared_kv_fwd(None, None, None, None, k_buffer)


def _hip_stub():
    return SimpleNamespace(
        check_extend=lambda *_args, **_kwargs: None,
        skips_proposal_kv_save=skips_proposal_kv_save,
        takes_rel_extend=lambda *_args, **_kwargs: False,
        takes_draft_block=lambda *_args, **_kwargs: False,
    )


def _build_backend_fixture():
    k_cache = torch.full((8, 2, 4), -7.0)
    v_cache = torch.full((8, 2, 4), -9.0)
    write_calls = []

    def _store(layer, loc_info, k, v, *_args):
        write_calls.append(loc_info.loc.clone())
        k_cache[loc_info.loc] = k.view(-1, 2, 4)
        v_cache[loc_info.loc] = v.view(-1, 2, 4)

    pool = SimpleNamespace(
        start_layer=0,
        layer_num=1,
        layer_transfer_counter=None,
        set_kv_buffer=_store,
        get_key_buffer=lambda _lid: k_cache,
        get_value_buffer=lambda _lid: v_cache,
        get_kv_buffer=lambda _lid: (k_cache, v_cache),
    )
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)

    backend = make_triton_backend(window=2047, pool=pool)
    backend.use_verify_gfx115 = False
    backend.use_verify_shared_kv = True
    backend.use_verify_splitkv = True
    backend.verify_shared_kv_fwd = lambda *_args, **_kwargs: False
    backend.verify_mla_draft_fwd = None
    backend.dllm_attention = None
    backend.allow_bidirectional_attention_in_extend = False
    backend.forward_metadata = ForwardMetadata(
        attn_logits=None,
        attn_lse=None,
        max_extend_len=2,
        num_kv_splits=None,
        kv_indptr=torch.tensor([0, 2], dtype=torch.int32),
        kv_indices=torch.tensor([4, 5], dtype=torch.int64),
        qo_indptr=torch.tensor([0, 2], dtype=torch.int32),
        custom_mask=None,
        mask_indptr=None,
    )

    layer = SimpleNamespace(
        layer_id=0,
        qk_head_dim=4,
        v_head_dim=4,
        tp_q_head_num=4,
        tp_k_head_num=2,
        tp_v_head_num=2,
        k_scale=None,
        v_scale=None,
        k_scale_float=1.0,
        v_scale_float=1.0,
        logit_capping_method="tanh",
        logit_cap=0.0,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
        sliding_window_size=-1,
        scaling=0.5,
        xai_temperature_len=-1,
        window_anchor_at_start=False,
    )
    return backend, layer, k_cache, v_cache, write_calls


class TestDsparkGqaDraftBinding(CustomTestCase):
    """Which verify kernel a gfx950 DSpark draft binds, and when proposal KV writes are skipped."""

    def _bind(self, arch, *, base_accepts=True, dcp_size=1, deterministic=False):
        hip_calls, mla_calls = [], []

        def _record(calls, accepted):
            return lambda *_args, **kwargs: (calls.append(kwargs), accepted)[1]

        backend = SimpleNamespace(
            sliding_window_size=2047 if arch == _K31_DRAFT else 4095,
            use_mla=False,
            use_verify_shared_kv=True,
            topk=1,
            dcp_size=1,
            skip_proposal_kv_save=False,
        )
        with (
            get_context().override_server_args(
                quantization="quark", enable_deterministic_inference=deterministic
            ),
            get_parallel().override(attn_dcp_size=dcp_size),
            patch(
                "sglang.srt.layers.attention.triton_backend_hip.is_gfx95_supported",
                return_value=True,
            ),
            patch.object(draft_hip_mod, "is_gfx950_device", return_value=True),
            patch.object(
                draft_hip_mod,
                "verify_gqa_window_hip_fwd",
                side_effect=_record(hip_calls, True),
            ),
            patch.object(
                verify_mla_mod,
                "verify_shared_kv_fwd",
                side_effect=_record(mla_calls, base_accepts),
            ),
        ):
            hf_config = _make_runner(arch).model_config.hf_config
            init_m31_draft(backend, hf_config)
            init_draft_backend(backend, _make_runner(arch))
        return backend, hip_calls, mla_calls

    def test_bf16_cache_stays_on_base_verify_when_it_accepts(self):
        backend, hip_calls, mla_calls = self._bind(_K31_DRAFT)
        self.assertTrue(_verify(backend, _BF16_BUF))
        self.assertEqual(len(mla_calls), 1)
        self.assertFalse(mla_calls[0]["allow_sliding_window"])
        self.assertEqual(hip_calls, [])

    def test_fp8_cache_routes_to_window_kernel_with_bf16_dot(self):
        backend, hip_calls, mla_calls = self._bind(_K31_DRAFT)
        self.assertTrue(_verify(backend, _FP8_BUF))
        self.assertEqual(mla_calls, [])
        self.assertEqual(len(hip_calls), 1)
        self.assertTrue(hip_calls[0]["allow_sliding_window"])
        self.assertTrue(hip_calls[0]["bf16_dot"])
        self.assertIsInstance(hip_calls[0]["runner_cache"], dict)

    def test_base_verify_decline_falls_through_to_window_kernel(self):
        backend, hip_calls, mla_calls = self._bind(_K31_DRAFT, base_accepts=False)
        self.assertTrue(_verify(backend, _BF16_BUF))
        self.assertEqual(len(mla_calls), 1)
        self.assertEqual(len(hip_calls), 1)

    def test_minimax_m31_draft_keeps_its_own_binding_and_kv_writes(self):
        backend, hip_calls, mla_calls = self._bind(_M31_DRAFT)
        self.assertTrue(_verify(backend, _FP8_BUF))
        self.assertEqual(hip_calls, [])
        self.assertTrue(mla_calls[0]["allow_sliding_window"])
        self.assertNotIn("bf16_dot", mla_calls[0])
        self.assertFalse(backend.skip_proposal_kv_save)

    def test_proposal_kv_skip_is_off_under_dcp_and_deterministic_inference(self):
        cases = {
            "default": (dict(), True),
            "dcp": (dict(dcp_size=8), False),
            "deterministic": (dict(deterministic=True), False),
        }
        for name, (kwargs, expected) in cases.items():
            with self.subTest(name):
                backend, _, _ = self._bind(_K31_DRAFT, **kwargs)
                self.assertEqual(backend.skip_proposal_kv_save, expected)


class TestDsparkProposalKvSkip(CustomTestCase):
    """forward_extend drops the dead proposal KV write but keeps every committed write."""

    def setUp(self):
        backend, self.layer, self.k_cache, self.v_cache, self.write_calls = (
            _build_backend_fixture()
        )
        self.seen_kv = []

        def _fake_verify_fwd(_q, _k, _v, o, kb, vb, *_args, **_kwargs):
            self.seen_kv.append((kb[4:6].clone(), vb[4:6].clone()))
            o.fill_(1.0)
            return True

        def _fake_extend_kernel(_layer, _q, _k, _v, o, *_args, **_kwargs):
            o.fill_(2.0)

        backend._forward_extend_kernel = _fake_extend_kernel
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            get_context().override_server_args(enable_deterministic_inference=False)
        )
        stack.enter_context(get_parallel().override(attn_dcp_size=1))
        stack.enter_context(patch.object(triton_backend_mod, "_is_hip", True))
        stack.enter_context(
            patch.object(triton_backend_mod, "_hip", _hip_stub(), create=True)
        )
        stack.enter_context(
            patch.object(draft_hip_mod, "is_gfx950_device", return_value=True)
        )
        stack.enter_context(
            patch.object(draft_hip_mod, "verify_gqa_window_hip_fwd", _fake_verify_fwd)
        )
        init_draft_backend(backend, _make_runner(_K31_DRAFT))
        self.backend = backend

    def _extend(self, fill, batch):
        k = torch.full((2, 2 * 4), fill)
        v = torch.full((2, 2 * 4), fill + 1.0)
        q = torch.zeros((2, 4 * 4))
        return self.backend.forward_extend(
            q, k, v, self.layer, batch, save_kv_cache=True
        )

    def _assert_slots(self, cache, rows, fill):
        self.assertTrue(torch.equal(cache[rows], torch.full((2, 2, 4), fill)))

    def test_target_verify_proposal_skips_kv_write(self):
        out = self._extend(5.0, _make_batch(ForwardMode.TARGET_VERIFY, [4, 5]))
        self.assertTrue(torch.equal(out, torch.full_like(out, 1.0)))
        self.assertEqual(self.write_calls, [])
        self._assert_slots(self.k_cache, slice(4, 6), -7.0)
        self._assert_slots(self.v_cache, slice(4, 6), -9.0)

    def test_commit_into_skipped_slot_is_read_by_next_verify(self):
        self._extend(5.0, _make_batch(ForwardMode.TARGET_VERIFY, [4, 5]))
        self._extend(3.0, _make_batch(ForwardMode.EXTEND, [4, 5]))
        self.assertEqual(len(self.write_calls), 1)
        self._extend(5.0, _make_batch(ForwardMode.TARGET_VERIFY, [4, 5]))
        self.assertEqual(len(self.write_calls), 1)
        self.assertTrue(torch.equal(self.seen_kv[-1][0], torch.full((2, 2, 4), 3.0)))
        self.assertTrue(torch.equal(self.seen_kv[-1][1], torch.full((2, 2, 4), 4.0)))

    def test_one_shot_verify_without_prefix_still_writes_kv(self):
        batch = _make_batch(
            ForwardMode.TARGET_VERIFY, [2, 3], mha_one_shot=True, attend_prefix=False
        )
        self._extend(3.0, batch)
        self.assertEqual(len(self.write_calls), 1)
        self._assert_slots(self.k_cache, slice(2, 4), 3.0)
        self._assert_slots(self.v_cache, slice(2, 4), 4.0)


class TestTargetVerifyReturnLse(CustomTestCase):
    def test_return_lse_falls_back_to_extend_kernel_on_plain_backend(self):
        """Target-verify with return_lse must return the extend kernel's lse on any
        backend (CUDA included); the split-KV / shared-KV verify kernels write o only."""
        backend, layer, *_ = _build_backend_fixture()
        verify_calls = []

        def _fake_verify_fwd(_q, _k, _v, o, *_args, **_kwargs):
            verify_calls.append(True)
            o.fill_(1.0)
            return True

        def _fake_extend_kernel(_layer, _q, _k, _v, o, *_args, lse_extend=None, **_kw):
            o.fill_(2.0)
            if lse_extend is not None:
                lse_extend.fill_(4.25)

        backend.verify_shared_kv_fwd = _fake_verify_fwd
        backend._forward_extend_kernel = _fake_extend_kernel
        q = torch.zeros((2, 4 * 4))
        k = torch.full((2, 2 * 4), 5.0)
        v = torch.full((2, 2 * 4), 6.0)
        batch = _make_batch(ForwardMode.TARGET_VERIFY, [4, 5])

        with patch.object(triton_backend_mod, "_is_hip", False):
            out, lse = backend.forward_extend(
                q, k, v, layer, batch, save_kv_cache=True, return_lse=True
            )
            self.assertEqual(verify_calls, [])
            self.assertTrue(torch.equal(out, torch.full_like(out, 2.0)))
            self.assertTrue(torch.equal(lse, torch.full_like(lse, 4.25)))

            out = backend.forward_extend(q, k, v, layer, batch, save_kv_cache=True)
            self.assertEqual(len(verify_calls), 1)
            self.assertTrue(torch.equal(out, torch.full_like(out, 1.0)))


if __name__ == "__main__":
    unittest.main()
