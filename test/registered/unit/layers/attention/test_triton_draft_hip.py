"""CPU unit tests for ROCm DSpark GQA draft fastpath wiring in triton_draft_hip."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.triton_backend import (
    ForwardMetadata,
    TritonAttnBackend,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDsparkGqaDraftFastpath(CustomTestCase):
    @staticmethod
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

    @staticmethod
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

    def _build_backend_fixture(self):
        from sglang.srt.mem_cache.kv.router import PlainPoolRouter

        k_cache = torch.full((8, 2, 4), -7.0)
        v_cache = torch.full((8, 2, 4), -9.0)
        write_calls = []

        def _store(layer, loc_info, k, v, *_args):
            write_calls.append(loc_info.loc.clone())
            k_cache[loc_info.loc] = k.view(-1, 2, 4)
            v_cache[loc_info.loc] = v.view(-1, 2, 4)

        pool = SimpleNamespace(
            start_layer=0,
            layer_transfer_counter=None,
            set_kv_buffer=_store,
            get_key_buffer=lambda _lid: k_cache,
            get_value_buffer=lambda _lid: v_cache,
            get_kv_buffer=lambda _lid: (k_cache, v_cache),
        )
        pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)

        backend = object.__new__(TritonAttnBackend)
        backend.dcp_size = 1
        backend.topk = 1
        backend.sliding_window_size = 2047
        backend.enable_deterministic = False
        backend.use_mla = False
        backend.use_dense_fp8_chunked_prefill = False
        backend.use_verify_gfx115 = False
        backend.use_verify_shared_kv = True
        backend.use_verify_splitkv = True
        backend.verify_shared_kv_fwd = lambda *_args, **_kwargs: False
        backend.verify_mla_draft_fwd = None
        backend.page_size = 1
        backend.dllm_attention = None
        backend.allow_bidirectional_attention_in_extend = False
        backend.is_gfx950_m31_draft = False
        backend.token_to_kv_pool = pool
        backend.req_to_token_pool = SimpleNamespace(size=4)
        backend.window_write_sub_pools = frozenset()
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

    def test_binding_routes_non_m31_gqa_draft_and_gates_proposal_skip(self):
        import sglang.kernels.ops.attention.verify_gqa_window_hip as verify_hip_mod
        import sglang.kernels.ops.attention.verify_mla as verify_mla_mod
        from sglang.srt.layers.attention.triton_backend_hip import init_m31_draft
        from sglang.srt.layers.attention.triton_draft_hip import init_draft_backend

        hip_calls = []
        mla_calls = []

        def _make_stub_backend(sliding_window_size):
            return SimpleNamespace(
                sliding_window_size=sliding_window_size,
                use_mla=False,
                use_verify_shared_kv=True,
                topk=1,
                dcp_size=1,
                forward_extend=lambda *args, **kwargs: None,
            )

        with (
            get_context().override_server_args(
                quantization="quark", enable_deterministic_inference=False
            ),
            get_parallel().override(attn_dcp_size=1),
            patch(
                "sglang.srt.layers.attention.triton_backend_hip.is_gfx95_supported",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.attention.triton_draft_hip._is_gfx950_device",
                return_value=True,
            ),
            patch.object(
                verify_hip_mod,
                "verify_gqa_window_hip_fwd",
                side_effect=lambda *args, **kwargs: (hip_calls.append(kwargs), True)[1],
            ),
            patch.object(
                verify_mla_mod,
                "verify_shared_kv_fwd",
                side_effect=lambda *args, **kwargs: (mla_calls.append(kwargs), True)[1],
            ),
        ):
            k31_backend = _make_stub_backend(2047)
            k31_runner = self._make_runner("DSparkDraftModel")
            init_m31_draft(k31_backend, k31_runner.model_config.hf_config)
            init_draft_backend(k31_backend, k31_runner)
            # Non-windowed non-FP8 shapes stay on base_verify_fwd when it accepts.
            self.assertTrue(k31_backend.verify_shared_kv_fwd())
            self.assertEqual(len(mla_calls), 1)
            self.assertFalse(mla_calls[-1]["allow_sliding_window"])
            self.assertEqual(len(hip_calls), 0)

            # FP8 caches with draft_bf16_dot route straight to verify_gqa_window_hip_fwd.
            fp8_buf = torch.empty((1, 2, 4), dtype=torch.float8_e4m3fn)
            self.assertTrue(k31_backend.verify_shared_kv_fwd(k_buffer=fp8_buf))
            self.assertEqual(len(hip_calls), 1)
            self.assertTrue(hip_calls[-1]["allow_sliding_window"])
            self.assertTrue(hip_calls[-1]["bf16_dot"])
            self.assertIsInstance(hip_calls[-1]["runner_cache"], dict)
            self.assertTrue(k31_backend.skip_proposal_kv_save)
            self.assertEqual(len(mla_calls), 1)

            # When base_verify_fwd declines (e.g. windowed or kv_group_num=6),
            # dispatch falls through to verify_gqa_window_hip_fwd.
            with patch.object(
                verify_mla_mod, "verify_shared_kv_fwd", return_value=False
            ):
                win_backend = _make_stub_backend(2047)
                init_m31_draft(win_backend, k31_runner.model_config.hf_config)
                init_draft_backend(win_backend, k31_runner)
                self.assertTrue(win_backend.verify_shared_kv_fwd())
                self.assertEqual(len(hip_calls), 2)

            m31_backend = _make_stub_backend(4095)
            m31_runner = self._make_runner("DSparkMiniMaxDraftModel")
            init_m31_draft(m31_backend, m31_runner.model_config.hf_config)
            init_draft_backend(m31_backend, m31_runner)
            self.assertTrue(m31_backend.verify_shared_kv_fwd())
            self.assertEqual(len(mla_calls), 2)
            self.assertTrue(mla_calls[-1]["allow_sliding_window"])
            self.assertNotIn("bf16_dot", mla_calls[-1])
            self.assertFalse(m31_backend.skip_proposal_kv_save)

            with get_parallel().override(attn_dcp_size=8):
                dcp_backend = _make_stub_backend(2047)
                init_m31_draft(dcp_backend, k31_runner.model_config.hf_config)
                init_draft_backend(dcp_backend, k31_runner)
                self.assertFalse(dcp_backend.skip_proposal_kv_save)

            with get_context().override_server_args(
                quantization="quark", enable_deterministic_inference=True
            ):
                det_backend = _make_stub_backend(2047)
                init_m31_draft(det_backend, k31_runner.model_config.hf_config)
                init_draft_backend(det_backend, k31_runner)
                self.assertFalse(det_backend.skip_proposal_kv_save)

    def test_proposal_skip_and_commit_into_skipped_slot_reads_committed_kv(self):
        import sglang.kernels.ops.attention.verify_gqa_window_hip as verify_hip_mod
        import sglang.srt.layers.attention.triton_backend as triton_backend_mod
        from sglang.srt.layers.attention.triton_draft_hip import init_draft_backend

        backend, layer, k_cache, v_cache, write_calls = self._build_backend_fixture()
        seen_kv = []

        def _fake_verify_fwd(q, k, v, o, kb, vb, *_args, **_kwargs):
            seen_kv.append((kb[4:6].clone(), vb[4:6].clone()))
            o.fill_(1.0)
            return True

        def _fake_extend_kernel(_layer, _q, _k, _v, o, *_args, **_kwargs):
            o.fill_(2.0)

        backend._forward_extend_kernel = _fake_extend_kernel
        hip_stub = SimpleNamespace(
            check_extend=lambda *_args, **_kwargs: None,
            takes_rel_extend=lambda *_args, **_kwargs: False,
            takes_draft_block=lambda *_args, **_kwargs: False,
        )
        q = torch.zeros((2, 4 * 4))
        k_prop = torch.full((2, 2 * 4), 5.0)
        v_prop = torch.full((2, 2 * 4), 6.0)
        k_commit = torch.full((2, 2 * 4), 3.0)
        v_commit = torch.full((2, 2 * 4), 4.0)

        with (
            get_context().override_server_args(enable_deterministic_inference=False),
            get_parallel().override(attn_dcp_size=1),
            patch.object(triton_backend_mod, "_is_hip", True),
            patch.object(triton_backend_mod, "_hip", hip_stub, create=True),
            patch(
                "sglang.srt.layers.attention.triton_draft_hip._is_gfx950_device",
                return_value=True,
            ),
            patch.object(verify_hip_mod, "verify_gqa_window_hip_fwd", _fake_verify_fwd),
        ):
            init_draft_backend(backend, self._make_runner("DSparkDraftModel"))

            out = backend.forward_extend(
                q,
                k_prop,
                v_prop,
                layer,
                self._make_batch(ForwardMode.TARGET_VERIFY, [4, 5]),
                save_kv_cache=True,
            )
            self.assertTrue(torch.equal(out, torch.full_like(out, 1.0)))
            self.assertEqual(len(write_calls), 0)
            self.assertTrue(torch.equal(k_cache[4:6], torch.full((2, 2, 4), -7.0)))
            self.assertTrue(torch.equal(v_cache[4:6], torch.full((2, 2, 4), -9.0)))

            backend.forward_extend(
                q,
                k_commit,
                v_commit,
                layer,
                self._make_batch(ForwardMode.EXTEND, [4, 5]),
                save_kv_cache=True,
            )
            self.assertEqual(len(write_calls), 1)
            self.assertTrue(torch.equal(k_cache[4:6], torch.full((2, 2, 4), 3.0)))
            self.assertTrue(torch.equal(v_cache[4:6], torch.full((2, 2, 4), 4.0)))

            backend.forward_extend(
                q,
                k_prop,
                v_prop,
                layer,
                self._make_batch(ForwardMode.TARGET_VERIFY, [4, 5]),
                save_kv_cache=True,
            )
            self.assertEqual(len(write_calls), 1)
            self.assertTrue(torch.equal(seen_kv[-1][0], torch.full((2, 2, 4), 3.0)))
            self.assertTrue(torch.equal(seen_kv[-1][1], torch.full((2, 2, 4), 4.0)))

            backend.forward_extend(
                q,
                k_commit,
                v_commit,
                layer,
                self._make_batch(
                    ForwardMode.TARGET_VERIFY,
                    [2, 3],
                    mha_one_shot=True,
                    attend_prefix=False,
                ),
                save_kv_cache=True,
            )
            self.assertEqual(len(write_calls), 2)
            self.assertTrue(torch.equal(k_cache[2:4], torch.full((2, 2, 4), 3.0)))
            self.assertTrue(torch.equal(v_cache[2:4], torch.full((2, 2, 4), 4.0)))

    def test_return_lse_bypasses_verify_fwd_for_keyword_and_positional_calls(self):
        import sglang.kernels.ops.attention.verify_gqa_window_hip as verify_hip_mod
        import sglang.srt.layers.attention.triton_backend as triton_backend_mod
        from sglang.srt.layers.attention.triton_draft_hip import init_draft_backend

        backend, layer, _k_cache, _v_cache, _write_calls = self._build_backend_fixture()
        verify_calls = []
        base_verify_calls = []

        def _fake_base_verify_fwd(*_args, **_kwargs):
            base_verify_calls.append(True)
            return False

        backend.verify_shared_kv_fwd = _fake_base_verify_fwd

        def _fake_verify_fwd(_q, _k, _v, o, *_args, **_kwargs):
            verify_calls.append(True)
            o.fill_(1.0)
            return True

        def _fake_extend_kernel(_layer, _q, _k, _v, o, *_args, lse_extend=None, **_kw):
            o.fill_(2.0)
            if lse_extend is not None:
                lse_extend.fill_(4.25)

        backend._forward_extend_kernel = _fake_extend_kernel
        hip_stub = SimpleNamespace(
            check_extend=lambda *_args, **_kwargs: None,
            takes_rel_extend=lambda *_args, **_kwargs: False,
            takes_draft_block=lambda *_args, **_kwargs: False,
        )
        q = torch.zeros((2, 4 * 4))
        k_prop = torch.full((2, 2 * 4), 5.0)
        v_prop = torch.full((2, 2 * 4), 6.0)
        batch = self._make_batch(ForwardMode.TARGET_VERIFY, [4, 5])

        with (
            get_context().override_server_args(enable_deterministic_inference=False),
            get_parallel().override(attn_dcp_size=1),
            patch.object(triton_backend_mod, "_is_hip", True),
            patch.object(triton_backend_mod, "_hip", hip_stub, create=True),
            patch(
                "sglang.srt.layers.attention.triton_draft_hip._is_gfx950_device",
                return_value=True,
            ),
            patch.object(verify_hip_mod, "verify_gqa_window_hip_fwd", _fake_verify_fwd),
        ):
            init_draft_backend(backend, self._make_runner("DSparkDraftModel"))

            out_kw, lse_kw = backend.forward_extend(
                q, k_prop, v_prop, layer, batch, save_kv_cache=True, return_lse=True
            )
            self.assertEqual(len(verify_calls), 0)
            self.assertEqual(len(base_verify_calls), 0)
            self.assertTrue(torch.equal(out_kw, torch.full_like(out_kw, 2.0)))
            self.assertTrue(torch.equal(lse_kw, torch.full_like(lse_kw, 4.25)))

            out_pos, lse_pos = backend.forward_extend(
                q,
                k_prop,
                v_prop,
                layer,
                batch,
                True,
                None,
                None,
                None,
                None,
                True,
            )
            self.assertEqual(len(verify_calls), 0)
            self.assertEqual(len(base_verify_calls), 0)
            self.assertTrue(torch.equal(out_pos, torch.full_like(out_pos, 2.0)))
            self.assertTrue(torch.equal(lse_pos, torch.full_like(lse_pos, 4.25)))

            out_fast = backend.forward_extend(
                q, k_prop, v_prop, layer, batch, save_kv_cache=True, return_lse=False
            )
            self.assertEqual(len(verify_calls), 1)
            self.assertTrue(torch.equal(out_fast, torch.full_like(out_fast, 1.0)))


if __name__ == "__main__":
    unittest.main()
