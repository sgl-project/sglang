"""Server-argument admission for the GLM-5.3 MXFP4 KV cache (``--kv-cache-dtype mxfp4_ds_mla``)."""

import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace as NS
from unittest import mock

import torch

from sglang.srt.arg_groups import mxfp4_glm_policy as policy
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import prepare_server_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def arguments(**changes):
    cfg = NS(
        model_path="/models/GLM-5.3",
        kv_cache_dtype="mxfp4_ds_mla",
        speculative_draft_kv_cache_dtype=None,
        speculative_algorithm="EAGLE",
        speculative_draft_attention_backend=None,
        dsa_prefill_backend="mxfp4_ds_mla",
        dsa_decode_backend="mxfp4_ds_mla",
        prefill_attention_backend="dsa",
        decode_attention_backend="dsa",
        page_size=64,
        cuda_graph_config=NS(decode=NS(backend="full"), prefill=NS(backend="disabled")),
        disable_cuda_graph=False,
        enable_hierarchical_cache=False,
        dcp_size=1,
        attn_cp_size=1,
        enable_prefill_cp=False,
        disaggregation_mode="null",
        radix_cache_backend=None,
        enable_lmcache=False,
        enable_unified_cache_external_linker=False,
        enable_flexkv=False,
        enable_memory_saver=False,
        enable_unified_memory=False,
        enable_hisparse=False,
        enable_page_major_kv_layout=False,
        enable_kv_cache_sharding=False,
        enable_torch_compile=False,
        enable_mixed_chunk=False,
        attn_dp_size=1,
        ep_join_mode=None,
        pp_size=1,
    )
    cfg.__dict__.update(changes)
    model = NS(
        hf_config=NS(architectures=["GlmMoeDsaForCausalLM"], learnable_sink=False),
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        head_dim=256,
        dtype=torch.bfloat16,
    )
    return cfg, model


@contextmanager
def policy_context(cfg, model, *, hip=True, gfx95=True):
    with ExitStack() as stack:
        for name, value in dict(
            resolving_view=lambda _: cfg,
            resolved_view=lambda _: cfg,
            model_config_of=lambda _: model,
            get_platform=lambda: NS(is_hip=hip, is_gfx95=gfx95),
            attention_backends_of=lambda v: (
                v.prefill_attention_backend,
                v.decode_attention_backend,
            ),
            _mxfp4_gpu_architecture=lambda: (
                "gfx950" if hip and gfx95 else "unsupported"
            ),
        ).items():
            stack.enter_context(mock.patch.object(policy, name, value))
        yield


class TestMXFP4Admission(CustomTestCase):
    def test_every_capability_row_is_reachable(self):
        cases = [("target", None, 1), ("target", None, 64)]
        cases += [(role, "EAGLE", 64) for role in ("target", "draft")]
        reached = set()
        for role, algorithm, page in cases:
            with self.subTest(role=role, algorithm=algorithm, page=page):
                cfg, model = arguments(speculative_algorithm=algorithm, page_size=page)
                with policy_context(cfg, model):
                    cap = policy._mxfp4_capability_of(cfg, role=role)
                self.assertIsNotNone(cap)
                reached.add(cap)
        self.assertEqual(reached, policy.MXFP4_KV_CACHE_CAPABILITY_MATRIX)

    def test_unsupported_configurations_are_rejected(self):
        cfg_changes = [
            dict(dsa_decode_backend="tilelang"),
            dict(dsa_decode_backend="triton"),
            dict(dsa_prefill_backend="triton"),
            dict(dsa_prefill_backend=None),
            dict(prefill_attention_backend="triton"),
            dict(page_size=32),
            dict(speculative_algorithm="EAGLE3"),
            # The draft dtype flag is never allowed under mxfp4.
            dict(speculative_draft_kv_cache_dtype="fp8_e4m3"),
            dict(speculative_draft_kv_cache_dtype="auto"),
            dict(
                cuda_graph_config=NS(
                    decode=NS(backend="full"), prefill=NS(backend="full")
                )
            ),
            dict(attn_dp_size=2),
            dict(pp_size=2),
            dict(enable_prefill_cp=True),
            # The NextN draft must write the 400-byte pool through DSA.
            dict(speculative_draft_attention_backend="triton"),
            dict(speculative_draft_attention_backend="flashinfer"),
        ] + [
            {flag: True}
            for flag in (
                "enable_hierarchical_cache",
                "enable_torch_compile",
                "enable_mixed_chunk",
                "enable_unified_memory",
                "enable_hisparse",
                "enable_page_major_kv_layout",
                "enable_kv_cache_sharding",
                "enable_lmcache",
                "enable_flexkv",
            )
        ]
        # The 400-byte row needs exactly 512 NoPE + 64 RoPE ints; an equal 576-wide
        # latent split differently, or float types, must not pass.
        model_changes = [
            dict(hf_config=NS(architectures=["DeepseekV4ForCausalLM"])),
            dict(kv_lora_rank=576, qk_rope_head_dim=0),
            dict(kv_lora_rank=512.0),
            dict(qk_rope_head_dim=64.0),
            dict(dtype=torch.float16),
            dict(dtype=torch.float32),
        ]
        cases = [(c, {}, True, True) for c in cfg_changes]
        cases += [({}, m, True, True) for m in model_changes]
        cases += [({}, {}, False, True), ({}, {}, True, False)]
        for cfg_change, model_change, hip, gfx95 in cases:
            cfg, model = arguments(**cfg_change)
            model.__dict__.update(model_change)
            with (
                self.subTest(cfg=cfg_change, model=model_change, hip=hip, gfx95=gfx95),
                policy_context(cfg, model, hip=hip, gfx95=gfx95),
                self.assertRaises(ValueError),
            ):
                policy.handle_mxfp4_kv_cache_compatibility(cfg)

    def test_dsa_draft_backend_is_admitted(self):
        cfg, model = arguments(speculative_draft_attention_backend="dsa")
        with policy_context(cfg, model):
            policy.handle_mxfp4_kv_cache_compatibility(cfg)

    def test_fp8_prefill_policy_flag_is_rejected(self):
        # The FP8 baseline picks TileLang or AITER prefill with
        # --dsa-prefill-policy; an MXFP4 recipe that keeps it must not start.
        argv = ["--model-path", "dummy"]
        argv += ["--kv-cache-dtype", "mxfp4_ds_mla"]
        argv += ["--dsa-prefill-backend", "mxfp4_ds_mla"]
        argv += ["--dsa-decode-backend", "mxfp4_ds_mla"]
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            prepare_server_args(
                argv + ["--dsa-prefill-policy", "glm53-mi350x-tp4-fp8-v1"]
            )

    def test_early_checks_do_not_load_the_model(self):
        cfg, model = arguments(model_path="dummy")
        with (
            policy_context(cfg, model),
            mock.patch.object(
                policy, "model_config_of", side_effect=AssertionError("model loaded")
            ),
        ):
            with self.assertRaises(ValueError):
                policy.handle_pre_model_mxfp4_compatibility(cfg)
        # A non-mxfp4 configuration queries neither the model nor the device.
        cfg, model = arguments(kv_cache_dtype="fp8_e4m3")
        with (
            policy_context(cfg, model),
            mock.patch.object(
                policy, "get_platform", side_effect=AssertionError("device queried")
            ),
            mock.patch.object(
                policy, "model_config_of", side_effect=AssertionError("model queried")
            ),
        ):
            policy.handle_mxfp4_kv_cache_compatibility(cfg)


class TestDSAMXFP4Resolution(CustomTestCase):
    def invoke(
        self,
        dtype="mxfp4_ds_mla",
        *,
        arch="GlmMoeDsaForCausalLM",
        gfx950=True,
        sink=False,
        prefill="mxfp4_ds_mla",
        decode="mxfp4_ds_mla",
    ):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _dsa_kv_cache_dtype_default

        hf = NS(architectures=[arch], learnable_sink=sink)
        view = ResolvedView(
            NS(
                _model_config=NS(hf_config=hf),
                kv_cache_dtype=dtype,
                dsa_prefill_backend=prefill,
                dsa_decode_backend=decode,
            )
        )
        with (
            mock.patch(
                "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True
            ),
            override_platform(is_npu=False, is_xpu=False),
            mock.patch.object(
                policy,
                "_mxfp4_gpu_architecture",
                return_value="gfx950" if gfx950 else "unsupported",
            ),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 5)),
        ):
            return _dsa_kv_cache_dtype_default(view)

    def test_only_glm53_on_gfx950_survives_early_resolution(self):
        self.assertEqual(self.invoke(), {})
        for change in (
            dict(gfx950=False),
            dict(prefill="tilelang"),
            dict(decode="triton"),
            dict(prefill=None),
            dict(arch="DeepseekV32ForCausalLM"),
            dict(sink=True),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.invoke(**change)

    def test_backend_without_MXFP4_is_rejected(self):
        for dtype in ("fp8_e4m3", "bfloat16", "auto"):
            for change in (
                dict(prefill="mxfp4_ds_mla"),
                dict(decode="mxfp4_ds_mla"),
            ):
                with (
                    self.subTest(dtype=dtype, change=change),
                    self.assertRaises(ValueError),
                ):
                    self.invoke(
                        dtype, **{"prefill": "tilelang", "decode": "tilelang", **change}
                    )

    def test_gpu_architecture_reader(self):
        for architecture, expected in (
            ("gfx950", "gfx950"),
            ("gfx950:sramecc+:xnack-", "gfx950"),
            ("gfx942", "unsupported"),
            ("gfx951", "unsupported"),
            ("gfx9500", "unsupported"),
        ):
            with (
                self.subTest(architecture=architecture),
                mock.patch.object(policy, "get_platform", return_value=NS(is_hip=True)),
                mock.patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=NS(gcnArchName=architecture),
                ),
            ):
                self.assertEqual(policy._mxfp4_gpu_architecture(), expected)
        with (
            mock.patch.object(policy, "get_platform", return_value=NS(is_hip=False)),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=AssertionError("non-HIP device query"),
            ),
        ):
            self.assertEqual(policy._mxfp4_gpu_architecture(), "unsupported")


if __name__ == "__main__":
    unittest.main()
