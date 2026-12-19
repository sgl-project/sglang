"""--kv-cache-dtype nvfp4_ds_mla resolution.

nvfp4_ds_mla stores the DSA MLA cache as 352 B NVFP4 records read only by
Prims-TS, but its element and query dtype stay E4M3, so it must not reach the
float4_e2m1fn_x2 ("nvfp4") pool recipe. The pool row width, the pool writer and
the DSA backend all follow one resolved flag; a draft that inherits the string
keeps raw FP8 unless it is itself a DSA model.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.overrides import _check_dsa_backend_constraints
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    resolve_kv_cache_quant,
)
from sglang.srt.mem_cache import kv_cache_configurator, kv_cache_dtype
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_CUDA = SimpleNamespace(is_cpu=lambda: False)


def _resolve(**kwargs):
    args = dict(
        server_args_kv_cache_dtype="nvfp4_ds_mla",
        quant_config=None,
        model_dtype=torch.bfloat16,
        is_draft_worker=False,
        is_dflash=False,
        speculative_draft_attention_backend=None,
    )
    args.update(kwargs)
    with (
        patch.object(kv_cache_dtype, "current_platform", _CUDA),
        patch(
            "sglang.srt.configs.model_config.is_deepseek_dsa",
            side_effect=lambda cfg: cfg.dsa,
        ),
    ):
        return kv_cache_dtype.configure_kv_cache_dtype(**args)


class TestNvfp4DsMlaDtype(CustomTestCase):
    def test_target_resolves_to_e4m3_not_the_fp4_recipe(self):
        self.assertEqual(
            _resolve(model_config=SimpleNamespace(hf_config=SimpleNamespace(dsa=True))),
            ("nvfp4_ds_mla", torch.float8_e4m3fn),
        )
        # The FP4 pool branches key off this registry; nvfp4_ds_mla must miss it.
        self.assertIsNone(resolve_kv_cache_quant("nvfp4_ds_mla"))
        self.assertTrue(kv_cache_dtype.is_fp8_family_kv_cache_dtype("nvfp4_ds_mla"))
        self.assertFalse(kv_cache_dtype.is_fp8_family_kv_cache_dtype("nvfp4"))

    def test_draft_inherits_raw_fp8_unless_dsa(self):
        """A non-DSA draft (DFLASH cutedsl_mla) has no NVFP4 reader; its runner
        string must read fp8_e4m3 so FP8 consumers keep treating it as such."""
        non_dsa = SimpleNamespace(hf_config=SimpleNamespace(dsa=False))
        dsa = SimpleNamespace(hf_config=SimpleNamespace(dsa=True))
        for model_config, expected in (
            (None, "fp8_e4m3"),
            (non_dsa, "fp8_e4m3"),
            (dsa, "nvfp4_ds_mla"),
        ):
            with self.subTest(model_config=model_config):
                self.assertEqual(
                    _resolve(is_draft_worker=True, model_config=model_config),
                    (expected, torch.float8_e4m3fn),
                )

    def test_non_dsa_target_rejected(self):
        """Only a DSA MLA pool stores the records; a non-DSA target must fail at
        startup rather than run a plain FP8 cache under the nvfp4_ds_mla label."""
        non_dsa = SimpleNamespace(hf_config=SimpleNamespace(dsa=False))
        for model_config in (non_dsa, None):
            with self.subTest(model_config=model_config):
                with self.assertRaisesRegex(ValueError, "requires a DSA model"):
                    _resolve(model_config=model_config)


class TestNvfp4DsMlaRowWidth(CustomTestCase):
    """calculate_mla_kv_cache_dim sizes the pool from the local role and the
    runner's own KV label."""

    @staticmethod
    def _dim(*, kv_dtype, mode, prefill, decode):
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(), kv_lora_rank=512, qk_rope_head_dim=64
        )
        exec_ = SimpleNamespace(
            kernel=SimpleNamespace(
                dsa_prefill_backend=prefill, dsa_decode_backend=decode
            )
        )
        with (
            patch.object(kv_cache_configurator, "is_deepseek_dsa", return_value=True),
            patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
            patch.object(kv_cache_configurator, "get_exec", return_value=exec_),
            patch.object(
                kv_cache_configurator,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode=mode),
            ),
        ):
            return kv_cache_configurator.calculate_mla_kv_cache_dim(
                model_config=model_config,
                kv_cache_dtype=torch.float8_e4m3fn,
                kv_cache_dtype_str=kv_dtype,
            )

    def test_local_role_layout(self):
        self.assertEqual(
            self._dim(
                kv_dtype="nvfp4_ds_mla", mode="decode", prefill=None, decode="prims_ts"
            ),
            352,
        )
        self.assertEqual(
            self._dim(
                kv_dtype="fp8_e4m3", mode="null", prefill="prims_ts", decode="prims_ts"
            ),
            576,
        )
        with self.assertRaisesRegex(ValueError, "prims_ts for every local role"):
            self._dim(
                kv_dtype="nvfp4_ds_mla",
                mode="null",
                prefill="prims_ts",
                decode="trtllm",
            )


class TestNvfp4DsMlaDsaBackendChecks(CustomTestCase):
    """Generic DSA path: one pool serves both phases, and only Prims-TS reads
    the records."""

    @patch("torch.cuda.get_device_capability", return_value=(10, 3))
    def test_nvfp4_ds_mla_needs_prims_ts_on_both_phases(self, _capability):
        # One pool serves both phases, and only Prims-TS reads the 352 B records.
        _check_dsa_backend_constraints(
            "nvfp4_ds_mla",
            "prims_ts",
            "prims_ts",
            hip=False,
            dcp_size=8,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )
        with self.assertRaisesRegex(ValueError, "prims_ts"):
            _check_dsa_backend_constraints(
                "nvfp4_ds_mla",
                "prims_ts",
                "trtllm",
                hip=False,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
            )
        with self.assertRaisesRegex(ValueError, "CUDA"):
            _check_dsa_backend_constraints(
                "nvfp4_ds_mla",
                "prims_ts",
                "prims_ts",
                hip=True,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
            )


class TestKimiK31Nvfp4DsMlaBackends(CustomTestCase):
    """--kv-cache-dtype nvfp4_ds_mla: Kimi-K3.1 DSA resolves both phases to
    prims_ts, the only reader of the records."""

    @staticmethod
    def _resolve(*, capability=(10, 0), latent=(512, 64), **fields):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _dsa_split_backend_resolution

        hf = SimpleNamespace(
            architectures=["KimiK31ForConditionalGeneration"], index_topk=2048
        )
        args = dict(
            kv_cache_dtype="fp8_e4m3",
            dsa_prefill_backend=None,
            dsa_decode_backend=None,
            enable_hisparse=False,
            dcp_size=1,
        )
        args.update(fields)
        model_config = SimpleNamespace(
            hf_config=hf, kv_lora_rank=latent[0], qk_rope_head_dim=latent[1]
        )
        view = ResolvedView(SimpleNamespace(_model_config=model_config, **args))
        with (
            patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
            override_platform(is_npu=False),
            override_platform(is_xpu=False),
            override_platform(is_hip=False),
            patch("torch.cuda.get_device_capability", return_value=capability),
        ):
            return _dsa_split_backend_resolution(view)

    def test_nvfp4_ds_mla_selects_prims_ts_with_dcp(self):
        """nvfp4_ds_mla rows have one reader (Prims-TS): an unset phase must not
        fall back to the flashmla_kv default, and DCP stays allowed."""
        both = {"dsa_prefill_backend": "prims_ts", "dsa_decode_backend": "prims_ts"}
        self.assertEqual(self._resolve(kv_cache_dtype="nvfp4_ds_mla"), both)
        self.assertEqual(self._resolve(kv_cache_dtype="nvfp4_ds_mla", dcp_size=8), both)

    def test_nvfp4_ds_mla_rejections(self):
        cases = [
            (dict(dsa_decode_backend="trtllm"), "read only by the prims_ts"),
            (dict(dsa_prefill_backend="flashmla_kv"), "read only by the prims_ts"),
            (dict(capability=(9, 0)), "SM100 or SM103"),
            (dict(capability=(12, 0)), "SM100 or SM103"),
            (dict(latent=(512, 0)), "D576"),
        ]
        for fields, pattern in cases:
            with self.subTest(**fields):
                with self.assertRaisesRegex(ValueError, pattern):
                    self._resolve(kv_cache_dtype="nvfp4_ds_mla", **fields)

    def test_kv_cache_dtype_accepts_nvfp4_ds_mla_not_fp4_recipe(self):
        from sglang.srt.arg_groups.overrides import _kimi_k31_kv_cache_dtype

        with override_platform(is_hip=False):
            self.assertEqual(
                _kimi_k31_kv_cache_dtype(
                    SimpleNamespace(kv_cache_dtype="nvfp4_ds_mla")
                ),
                {},
            )
            # "nvfp4" is the float4_e2m1fn_x2 pool recipe, a different layout.
            with self.assertRaisesRegex(ValueError, "nvfp4_ds_mla"):
                _kimi_k31_kv_cache_dtype(SimpleNamespace(kv_cache_dtype="nvfp4"))


class TestDcpKvGeometryMismatchMessage(CustomTestCase):
    """A PD DCP geometry mismatch must name each side's KV layout, not only two
    opaque item lengths."""

    def test_dcp_geometry_mismatch_names_both_layouts(self):
        manager = SimpleNamespace(
            kv_args=SimpleNamespace(
                page_size=64,
                num_draft_entries=0,
                kv_item_lens=[64 * 352],
                kv_cache_dtype_str="nvfp4_ds_mla",
            )
        )
        with self.assertRaises(RuntimeError) as ctx:
            CommonKVManager.prepare_dcp_token_item_lens(manager, [64 * 576], 8)
        message = str(ctx.exception)
        self.assertIn("src 352 B/token, nvfp4_ds_mla", message)
        self.assertIn("dst 576 B/token, fp8_e4m3 raw rows", message)


class TestNvfp4DsMlaDsaPoolBuild(CustomTestCase):
    """The DSA pool build passes the row width and the NVFP4 flag from the same
    runner label, so a DSA draft labelled fp8_e4m3 (an explicit
    --speculative-draft-kv-cache-dtype under an nvfp4_ds_mla target) gets raw
    FP8 rows and no NVFP4 flag."""

    @staticmethod
    def _build(*, label, is_draft_worker):
        built = {}

        class _RecordingPool:
            def __init__(self, size, **kwargs):
                built.update(kwargs)

        configurator = SimpleNamespace(
            is_draft_worker=is_draft_worker,
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_dtype_str=label,
            post_capture_kv_active=False,
            loc_space_scale=1,
            pool_page_size=64,
            kv_shard_rank=None,
            device="cpu",
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(), kv_lora_rank=512, qk_rope_head_dim=64
            ),
            layer_info=SimpleNamespace(
                start_layer=0, end_layer=1, num_effective_layers=1
            ),
        )
        exec_ = SimpleNamespace(
            kernel=SimpleNamespace(
                dsa_prefill_backend="prims_ts",
                dsa_decode_backend="prims_ts",
                enable_fp4_indexer=False,
            ),
            features=SimpleNamespace(enable_memory_saver=False),
        )
        kcc = kv_cache_configurator
        with (
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_cp_layer_shard_info",
                return_value=(None, None),
            ),
            patch.object(
                kcc, "get_memory", return_value=SimpleNamespace(enable_hisparse=False)
            ),
            patch.object(kcc, "get_exec", return_value=exec_),
            patch.object(
                kcc,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch.object(kcc, "is_deepseek_dsa", return_value=True),
            patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
            patch.object(kcc, "_should_elide_dsa_index_k", return_value=False),
            patch.object(kcc, "get_dsa_index_head_dim", return_value=128),
            patch.object(kcc, "get_dsa_index_kpool", return_value=1),
            patch.object(kcc, "get_dsa_index_kpool_compress", return_value=1),
            patch.object(kcc, "max_speculative_num_draft_tokens", return_value=0),
            patch.object(kcc, "is_kimi_k31", return_value=True),
        ):
            kcc.KVCacheConfigurator._build_dsa_kv_pool(
                configurator,
                max_total_num_tokens=64,
                max_running_requests=8,
                dsa_pool_class=_RecordingPool,
            )
        return built

    def test_draft_label_sets_rows_and_flag_together(self):
        draft = self._build(label="fp8_e4m3", is_draft_worker=True)
        self.assertEqual(draft["kv_cache_dim"], 576)
        self.assertNotIn("nvfp4_ds_mla", draft)
        target = self._build(label="nvfp4_ds_mla", is_draft_worker=False)
        self.assertEqual(target["kv_cache_dim"], 352)
        self.assertTrue(target["nvfp4_ds_mla"])


class TestNvfp4DsMlaEagleDraftLabel(CustomTestCase):
    """The private EAGLE/MTP draft KV budget follows the draft's own label:
    nvfp4_ds_mla and fp8_e4m3 both store float8_e4m3fn, in 352 B and 576 B
    rows."""

    @staticmethod
    def _draft(draft_flag):
        from sglang.srt.model_executor import pool_configurator

        kvc = SimpleNamespace(
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_dtype_str="nvfp4_ds_mla",
            model_dtype=torch.bfloat16,
            model_config=SimpleNamespace(hf_config=SimpleNamespace(dsa=True)),
            spec_aux_config=SimpleNamespace(draft_model_config=None),
        )
        spec = SimpleNamespace(
            speculative_draft_kv_cache_dtype=draft_flag,
            speculative_draft_attention_backend=None,
        )
        with (
            patch.object(pool_configurator, "get_spec", return_value=spec),
            patch.object(kv_cache_dtype, "current_platform", _CUDA),
            patch(
                "sglang.srt.configs.model_config.is_deepseek_dsa",
                side_effect=lambda cfg: cfg.dsa,
            ),
        ):
            return pool_configurator._eagle_draft_kv_cache_dtype(kvc)

    def test_fp8_draft_under_nvfp4_target_is_sized_by_its_own_label(self):
        # Inherited: the target's label, so the draft scales the target's rows.
        self.assertEqual(self._draft(None), ("nvfp4_ds_mla", torch.float8_e4m3fn))
        # Explicit fp8_e4m3: same torch dtype, different label and row width.
        label, dtype = self._draft("fp8_e4m3")
        self.assertEqual((label, dtype), ("fp8_e4m3", torch.float8_e4m3fn))
        row_width = TestNvfp4DsMlaRowWidth._dim(
            kv_dtype=label, mode="null", prefill="prims_ts", decode="prims_ts"
        )
        self.assertEqual(row_width, 576)


class TestNvfp4DsMlaEmptyWrite(CustomTestCase):
    """A write with no tokens returns before reshaping its 0-row inputs."""

    def test_empty_write_leaves_pool_unchanged(self):
        from sglang.kernels.ops.kvcache.mla_buffer import (
            NVFP4_DS_MLA_ROW_BYTES,
            set_mla_kv_buffer_nvfp4_ds_mla_triton,
        )

        kv_buffer = torch.full(
            (8, 1, NVFP4_DS_MLA_ROW_BYTES), 7, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        before = kv_buffer.view(torch.uint8).clone()
        set_mla_kv_buffer_nvfp4_ds_mla_triton(
            kv_buffer,
            torch.empty(0, dtype=torch.int64),
            torch.empty((0, 1, 512), dtype=torch.bfloat16),
            torch.empty((0, 1, 64), dtype=torch.bfloat16),
            dcp_world_size=1,
            dcp_rank=0,
        )
        self.assertTrue(torch.equal(kv_buffer.view(torch.uint8), before))


if __name__ == "__main__":
    unittest.main()
