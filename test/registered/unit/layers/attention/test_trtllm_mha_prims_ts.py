# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""trtllm_mha's Prims-TS verify attention: family selection and plan forcing (CPU,
FlashInfer internals faked)."""

import contextlib
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import trtllm_mha_backend, trtllm_mha_prims_ts
from sglang.srt.layers.attention import trtllm_mha_prims_ts_fi as pts_fi
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

envs = trtllm_mha_backend.envs


class _Attn:
    """A RadixAttention stand-in (isinstance is patched to accept it)."""

    def __init__(self, window, attn_type=AttentionType.DECODER):
        self.sliding_window_size = window
        self.attn_type = attn_type
        self.tp_q_head_num, self.tp_k_head_num = 8, 1
        self.head_dim = self.v_head_dim = 128


class _FakeSelection:
    def __init__(self):
        self.calls = []

        def make_decode_config(*args, **kwargs):
            self.calls.append(kwargs)
            return kwargs

        self.make_decode_config = make_decode_config


class _FakeCache:
    def __init__(self):
        self.cleared = 0

    def cache_clear(self):
        self.cleared += 1


def _fake_fi(selection, launch_spec, extra=None):
    modules = {
        "selection": selection,
        "launch": SimpleNamespace(resolve_decode_launch_spec=launch_spec),
    }
    modules.update(extra or {})
    return patch.object(pts_fi, "module", side_effect=lambda role: modules[role])


class TestForcedKVSplits(CustomTestCase):
    def test_forces_splits_mode_and_fields_then_restores(self):
        selection, launch_spec = _FakeSelection(), _FakeCache()
        original = selection.make_decode_config
        with _fake_fi(selection, launch_spec):
            with trtllm_mha_prims_ts.forced_kv_splits(
                32,
                "gmem_reduction_with_separate_kernel",
                (("tile_size_q", 16), ("kv_stages", 6)),
                min_loop_iters=1,
            ):
                selection.make_decode_config(128, args="caller")
            self.assertIs(selection.make_decode_config, original)
        (call,) = selection.calls
        self.assertEqual(call["splits_kv"], 32)
        self.assertEqual(call["max_splits_kv"], 32)
        self.assertEqual(call["min_loop_iters_per_split"], 1)
        self.assertEqual(call["split_kv_mode"], "gmem_reduction_with_separate_kernel")
        self.assertEqual(call["args"], ("caller", {"tile_size_q": 16, "kv_stages": 6}))
        self.assertEqual(launch_spec.cleared, 2)

    def test_pdl_split_plan_pins_the_no_pdl_geometry(self):
        # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PDL: the no-PDL resolution's Q/MMA
        # geometry is pinned on the PDL call, whose mode is the standalone reducer.
        calls = []

        def make_decode_config(*args, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                use_split_kv=True,
                use_separate_reduction_kernel=True,
                use_cluster_smem_reduction=False,
                use_persistent_scheduler=False,
                tile_size_q=16,
                use_keeps_mma_ab=True,
            )

        selection = SimpleNamespace(make_decode_config=make_decode_config)
        with _fake_fi(selection, _FakeCache()):
            with trtllm_mha_prims_ts.forced_kv_splits(
                32, launch_fields=(("use_pdl", True),)
            ):
                selection.make_decode_config(128, args=None)
        probe, final = calls
        self.assertEqual(probe["args"][1]["use_pdl"], False)
        self.assertNotIn("split_kv_mode", probe)
        self.assertEqual(final["split_kv_mode"], "gmem_reduction_with_separate_kernel")
        self.assertEqual(
            final["args"],
            (None, {"use_pdl": True}, {"tile_size_q": 16, "use_keeps_mma_ab": True}),
        )

    def test_nothing_forced_is_a_no_op(self):
        selection, launch_spec = _FakeSelection(), _FakeCache()
        with _fake_fi(selection, launch_spec):
            with trtllm_mha_prims_ts.forced_kv_splits(0):
                selection.make_decode_config(128)
        self.assertEqual(selection.calls, [{}])
        self.assertEqual(launch_spec.cleared, 0)


class TestEarlyRelease(CustomTestCase):
    """SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_EARLY_TRIGGER on stock FlashInfer: a
    launch_dependents after every griddepcontrol wait while planning, a separate
    compile-cache key, and everything restored afterwards."""

    def test_wait_releases_dependents_and_cache_key_changes(self):
        import enum
        import functools

        from sglang.srt.layers.attention import trtllm_mha_prims_ts_early as early

        class GridDepAction(enum.Enum):
            WAIT = 0
            LAUNCH_DEPENDENTS = 1

        emitted = []
        prims = SimpleNamespace(
            GridDepAction=GridDepAction,
            griddepcontrol=lambda kind: emitted.append(kind),
        )
        kernel = SimpleNamespace(prims=prims)
        reduction = SimpleNamespace(prims=prims)
        builds = []

        @functools.cache
        def get_compiled_decode():
            return object()

        launch = SimpleNamespace(
            get_compiled_decode=get_compiled_decode,
            build_and_load_attention_kernel=lambda *a, extra=(): builds.append(
                (a[1], extra)
            ),
        )
        modules = {"kernel": kernel, "reduction": reduction, "launch": launch}
        original_build = launch.build_and_load_attention_kernel
        with patch.object(pts_fi, "module", side_effect=lambda role: modules[role]):
            self.assertEqual(early.supported.__wrapped__(), "")
            first = get_compiled_decode()
            with early.early_release():
                self.assertTrue(early.active())
                self.assertIsNot(get_compiled_decode(), first)
                kernel.prims.griddepcontrol(kind=kernel.prims.GridDepAction.WAIT)
                reduction.prims.griddepcontrol(kind=GridDepAction.LAUNCH_DEPENDENTS)
                launch.build_and_load_attention_kernel("decode", "main", 0, "", None)
                launch.build_and_load_attention_kernel("decode", "reducer", 0, "", None)
            self.assertFalse(early.active())
        self.assertIs(kernel.prims, prims)
        self.assertIs(reduction.prims, prims)
        self.assertIs(launch.build_and_load_attention_kernel, original_build)
        self.assertEqual(
            emitted,
            [
                GridDepAction.WAIT,
                GridDepAction.LAUNCH_DEPENDENTS,
                GridDepAction.LAUNCH_DEPENDENTS,
            ],
        )
        self.assertEqual([kind for kind, _ in builds], ["main", "reducer"])
        for _, extra in builds:
            self.assertEqual(extra[0][0], "sglang_prims_ts_early_release")


class TestDraftPlanBs(CustomTestCase):
    """SGLANG_OPT_ERGO_PRIMS_TS_DRAFT_PLAN_BS: per-batch draft plans from a minimum
    batch size up (P3's "3:32:16:6,8:32:8:6,14:32:16:6")."""

    _DRAFT = {"tile_size_q": 16, "kv_stages": 6}

    def _family(self, spec):
        plans = trtllm_mha_prims_ts.parse_draft_bs_plans(spec, 32, self._DRAFT)
        return trtllm_mha_prims_ts.PrimsTSFamily(
            name="swa",
            mask_type="causal",
            window_left=127,
            num_qo_heads=8,
            num_kv_heads=1,
            head_dim=128,
            splits=32,
            config_fields=tuple(self._DRAFT.items()),
            bs_plans=plans,
        )

    def test_entries_apply_from_their_min_batch(self):
        fam = self._family("3:32:16:6,8:32:8:6,14:32:16:6")
        self.assertTrue(fam.per_batch())
        tq16 = (("tile_size_q", 16), ("kv_stages", 6))
        tq32 = (("tile_size_q", 32), ("kv_stages", 6))
        for bs, splits, fields in (
            (1, 32, tq16),
            (2, 32, tq16),
            (3, 16, tq32),
            (7, 16, tq32),
            (8, 8, tq32),
            (13, 8, tq32),
            (14, 16, tq32),
            (40, 16, tq32),
        ):
            self.assertEqual(fam.splits_for(bs, 8), splits, bs)
            self.assertEqual(fam.fields_for(bs, 8), fields, bs)

    def test_zero_fields_keep_the_draft_default_and_empty_is_off(self):
        fam = self._family("4:0:0:0")
        self.assertEqual(fam.splits_for(5), 32)
        self.assertEqual(dict(fam.fields_for(5)), self._DRAFT)
        self.assertFalse(self._family("").per_batch())
        with self.assertRaises(ValueError):
            trtllm_mha_prims_ts.parse_draft_bs_plans("3:32:16", 32, self._DRAFT)
        with self.assertRaises(ValueError):
            trtllm_mha_prims_ts.parse_draft_bs_plans("0:32:16:6", 32, self._DRAFT)


class TestWideReducerMode(CustomTestCase):
    def test_parse_and_resolve(self):
        from sglang.srt.layers.attention.trtllm_mha_prims_ts_reducer import (
            WideReducerMode,
            parse_reducer_mode,
        )

        self.assertIsNone(parse_reducer_mode(""))
        self.assertIsNone(parse_reducer_mode("off"))
        mode = parse_reducer_mode("wide:trigger=1")
        self.assertEqual(mode, WideReducerMode(threads=128, batch=0, trigger=True))
        # Automatic load batch: ceil(splits / 4), so 32 draft splits load 8 at once.
        self.assertEqual(mode.resolve(32).batch, 8)
        self.assertEqual(mode.resolve(32).tag, "wide_t128_b8_g1")
        for bad in ("narrow", "wide:threads=48", "wide:batch=64", "wide:x=1"):
            with self.assertRaises(ValueError):
                parse_reducer_mode(bad)


class TestPaddedRows(CustomTestCase):
    """SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PADDED_ROWS: Q rows past batch * q_len
    (eager MLP-sync padding) are zero in the output; off, the call falls back."""

    def _attention(self, padded_rows):
        fam = trtllm_mha_prims_ts.PrimsTSFamily(
            name="swa",
            mask_type="causal",
            window_left=511,
            num_qo_heads=2,
            num_kv_heads=1,
            head_dim=4,
        )
        att = trtllm_mha_prims_ts.PrimsTSVerifyAttention.__new__(
            trtllm_mha_prims_ts.PrimsTSVerifyAttention
        )
        att.families = {"swa": fam}
        att.strict, att.padded_rows = False, padded_rows
        att.q_dtype = att.kv_dtype = att.out_dtype = torch.float32
        att._validated, att._logged = set(), set()

        def run(q, kv, seq_lens, page_table, *, out, **kwargs):
            self.assertEqual(tuple(q.shape), (2, 3, 2, 4))
            out.fill_(1.0)

        att._wrappers = {("swa", 2, 3): SimpleNamespace(run=run)}
        return att

    def _run(self, att):
        q = torch.randn(8, 2, 4)  # batch 2 x q_len 3 = 6 rows + 2 pad rows
        k = torch.zeros(1, 1, 64, 4)
        with patch.object(
            trtllm_mha_prims_ts.torch.cuda,
            "is_current_stream_capturing",
            return_value=False,
        ):
            return self._launch(att, q, k)

    def _launch(self, att, q, k):
        return att.run(
            "swa",
            q,
            (k, k),
            torch.ones(2, dtype=torch.int32),
            torch.zeros(2, 1, dtype=torch.int32),
            q_len=3,
            num_qo_heads=2,
            num_kv_heads=1,
            head_dim=4,
            window_left=511,
            softmax_scale=1.0,
            output_scale=1.0,
        )

    def test_pad_rows_are_zero(self):
        out = self._run(self._attention(True))
        self.assertEqual(tuple(out.shape), (8, 2, 4))
        self.assertTrue(torch.equal(out[:6], torch.ones(6, 2, 4)))
        self.assertTrue(torch.equal(out[6:], torch.zeros(2, 2, 4)))

    def test_off_is_uncovered(self):
        self.assertIsNone(self._run(self._attention(False)))


def _backend(*, draft_runner, data_type, swa_data_type=None):
    backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    backend.is_draft_runner = draft_runner
    backend.data_type = data_type
    backend.swa_data_type = swa_data_type
    backend.q_data_type = torch.bfloat16
    backend.is_xqa_impl = False
    backend.is_nvfp4_kvcache = False
    backend.speculative_num_draft_tokens = 8
    backend.decode_seq_len_splits = 1
    backend.expand_encoder_only_verify = False
    backend.device = "cpu"
    backend.page_size = 64
    backend.max_num_pages = 16
    return backend


@contextlib.contextmanager
def _prims_ts_env(**flags):
    with contextlib.ExitStack() as stack:
        for name, value in flags.items():
            stack.enter_context(getattr(envs, name).override(value))
        stack.enter_context(
            patch.object(
                trtllm_mha_backend.torch.cuda,
                "get_device_capability",
                return_value=(10, 7),
            )
        )
        stack.enter_context(
            patch.object(
                trtllm_mha_backend.trtllm_mha_prims_ts_fi,
                "available",
                return_value=True,
            )
        )
        stack.enter_context(patch.object(trtllm_mha_backend, "RadixAttention", _Attn))
        made = []
        stack.enter_context(
            patch.object(
                trtllm_mha_backend,
                "PrimsTSVerifyAttention",
                side_effect=lambda families, **kw: (
                    made.append((families, kw))
                    or SimpleNamespace(families=families, **kw)
                ),
            )
        )
        yield made


def _runner(*modules):
    return SimpleNamespace(model=SimpleNamespace(modules=lambda: list(modules)))


class TestPrimsTSFamilies(CustomTestCase):
    def test_target_runner_plans_bf16_swa_and_logs_bf16q_target(self):
        backend = _backend(
            draft_runner=False,
            data_type=torch.float8_e4m3fn,
            swa_data_type=torch.bfloat16,
        )
        runner = _runner(_Attn(-1), _Attn(511), _Attn(-1, AttentionType.ENCODER_ONLY))
        with (
            _prims_ts_env(
                SGLANG_TRTLLM_MHA_PRIMS_TS_TARGET=True,
                SGLANG_TRTLLM_MHA_PRIMS_TS_SWA=True,
                SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT=True,
            ) as made,
            self.assertLogs(trtllm_mha_backend.logger, logging.INFO) as logs,
        ):
            prims_ts = backend._init_prims_ts(runner)
        self.assertIsNotNone(prims_ts)
        ((families, kwargs),) = made
        (swa,) = families
        self.assertEqual(
            (swa.name, swa.window_left, swa.q_dtype, swa.kv_dtype, swa.splits),
            ("swa", 511, torch.bfloat16, torch.bfloat16, 0),
        )
        self.assertTrue(kwargs["strict"])
        self.assertTrue(
            any(
                "Prims-TS target family not planned: BF16-Q target verify" in line
                for line in logs.output
            )
        )

    def test_window_split_tables_on_stock_flashinfer(self):
        # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS without FlashInfer patch
        # 0005: split entries run one split with their fields; "vts" runs "vt".
        backend = _backend(
            draft_runner=False,
            data_type=torch.float8_e4m3fn,
            swa_data_type=torch.bfloat16,
        )
        cases = {
            "3:5:num_insts_kv=1": ((3, 1, (("num_insts_kv", 1),)),),
            "vts": (
                (20, 1, (("num_insts_kv", 1), ("kv_stages", 6))),
                (100000, 1, (("num_insts_kv", 1),)),
            ),
            "auto": (),
        }
        for spec, table in cases.items():
            with (
                self.subTest(spec=spec),
                _prims_ts_env(
                    SGLANG_TRTLLM_MHA_PRIMS_TS_SWA=True,
                    SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS=spec,
                ) as made,
                patch.object(
                    trtllm_mha_backend,
                    "prims_ts_window_split_supported",
                    return_value=False,
                ),
            ):
                backend._init_prims_ts(_runner(_Attn(511)))
                ((families, _),) = made
                (swa,) = families
                self.assertEqual(swa.batch_splits, table)
                self.assertEqual(swa.split_kv_mode, "")
                self.assertEqual(swa.splits_for(2, 8), 0)
                if table:
                    self.assertEqual(dict(swa.fields_for(2, 8))["num_insts_kv"], 1)

    def test_window_split_table_with_patch_0005(self):
        backend = _backend(
            draft_runner=False,
            data_type=torch.float8_e4m3fn,
            swa_data_type=torch.bfloat16,
        )
        with (
            _prims_ts_env(
                SGLANG_TRTLLM_MHA_PRIMS_TS_SWA=True,
                SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS="vts",
            ) as made,
            patch.object(
                trtllm_mha_backend,
                "prims_ts_window_split_supported",
                return_value=True,
            ),
        ):
            backend._init_prims_ts(_runner(_Attn(511)))
        ((families, _),) = made
        (swa,) = families
        self.assertEqual(swa.split_kv_mode, "cluster_smem_reduction")
        self.assertEqual(swa.min_loop_iters, 1)
        self.assertEqual(swa.splits_for(4, 8), 5)
        self.assertEqual(swa.splits_for(6, 7), 5)  # tile_q 16 at every q_len (VR)
        self.assertEqual(dict(swa.fields_for(6, 7))["tile_size_q"], 16)
        self.assertEqual(swa.splits_for(12, 8), 0)

    def test_swa_tg_bs_vt_routes_large_batches_to_trtllm_gen(self):
        backend = _backend(
            draft_runner=False,
            data_type=torch.float8_e4m3fn,
            swa_data_type=torch.bfloat16,
        )
        backend._swa_tg_spec, backend._swa_tg_by_kv_heads = "vt", {}
        backend._prims_ts = SimpleNamespace(run=lambda *a, **kw: "prims_ts")
        served = {}
        for bs in (106, 107):
            backend.forward_metadata = SimpleNamespace(
                is_ragged_verify=False,
                cache_seqlens_int32=torch.zeros(bs, dtype=torch.int32),
                max_seq_len_q=8,
            )
            with patch.object(
                trtllm_mha_backend.torch.cuda,
                "get_device_capability",
                return_value=(10, 7),
            ):
                served[bs] = backend._run_prims_ts_verify(
                    None, None, None, _Attn(511), 1.0, 1.0
                )
        self.assertEqual(served, {106: "prims_ts", 107: None})

    def test_draft_runner_plan(self):
        backend = _backend(draft_runner=True, data_type=torch.bfloat16)
        with _prims_ts_env(SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT=True) as made:
            backend._init_prims_ts(_runner(_Attn(32767)))
        ((families, _),) = made
        (swa,) = families
        self.assertEqual(swa.splits, 32)
        self.assertEqual(swa.split_kv_mode, "gmem_reduction_with_separate_kernel")
        self.assertEqual(dict(swa.config_fields), {"tile_size_q": 16, "kv_stages": 6})

    def test_draft_runner_without_draft_flag_stays_on_trtllm_gen(self):
        backend = _backend(draft_runner=True, data_type=torch.bfloat16)
        with _prims_ts_env(
            SGLANG_TRTLLM_MHA_PRIMS_TS_SWA=True,
            SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT=True,
        ) as made:
            self.assertIsNone(backend._init_prims_ts(_runner(_Attn(32767))))
        self.assertEqual(made, [])

    def test_strict_refuses_an_unavailable_prims_ts(self):
        backend = _backend(draft_runner=False, data_type=torch.float8_e4m3fn)
        with (
            _prims_ts_env(
                SGLANG_TRTLLM_MHA_PRIMS_TS_SWA=True,
                SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT=True,
            ),
            patch.object(
                trtllm_mha_backend.trtllm_mha_prims_ts_fi,
                "available",
                return_value=False,
            ),
            self.assertRaisesRegex(RuntimeError, "Prims-TS verify attention"),
        ):
            backend._init_prims_ts(_runner(_Attn(511)))


if __name__ == "__main__":
    unittest.main()
