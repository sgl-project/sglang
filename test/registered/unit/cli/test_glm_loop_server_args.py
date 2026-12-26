import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from sglang.srt.arg_groups.glm_loop_hook import (
    apply_glm_loop_autotune_skips,
    apply_glm_loop_defaults,
    validate_glm_loop_server_args,
)
from sglang.srt.arg_groups.model_override_base import ResolvedView
from sglang.srt.arg_groups.overrides import (
    _deepseek_moe_quant_resolution,
    _moe_runner_backend_quant_constraints,
    collect_model_override_declarations,
    resolution_result,
)
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_encoder_disaggregation
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def make_hf_config(**overrides):
    d = dict(loop_prelude_layers=26, loop_layers=28, loop_cycles=2, loop_coda_layers=24)
    d.update(loop_swa_window=128, num_attention_heads=64, kv_lora_rank=512)
    d.update(qk_rope_head_dim=64, index_topk=2048)
    d.update(overrides)
    return NS(
        model_type="glm_loop",
        architectures=["GlmLoopForConditionalGeneration"],
        index_topk=2048,
        text_config=NS(**d),
    )


def make_server_args(**overrides):
    d = dict(encoder_only=False, language_only=False, language_model_only=False)
    d.update(enable_prefix_mm_cache=False, enable_token_space_processor=False)
    d.update(
        disaggregation_transfer_backend="mooncake", encoder_transfer_backend="auto"
    )
    d.update(encoder_urls=[], tp_size=8, dp_size=1, attn_dp_size=1, pp_size=1)
    d.update(
        moe_a2a_backend="none", enable_two_batch_overlap=False, enable_prefill_cp=False
    )
    d.update(attn_cp_size=1, cp_strategy=None, cp_kv_layout=None, dcp_size=1)
    d.update(enable_dsa_cache_layer_split=False, enable_kv_cache_sharding=False)
    d.update(enable_eplb=False, init_expert_location="trivial", cpu_offload_gb=0)
    d.update(
        enable_flashinfer_allreduce_fusion=False, enable_aiter_allreduce_fusion=False
    )
    d.update(
        attention_backend="dsa",
        prefill_attention_backend=None,
        decode_attention_backend=None,
    )
    d.update(
        dsa_prefill_backend="flashmla_sparse", dsa_decode_backend="flashmla_sparse"
    )
    d.update(kv_cache_dtype="bfloat16", disable_cuda_graph_padding=False)
    d.update(speculative_algorithm=None, speculative_eagle_topk=1)
    d.update(
        speculative_draft_attention_backend=None, speculative_draft_kv_cache_dtype=None
    )
    d.update(
        enable_hierarchical_cache=False,
        enable_lmcache=False,
        swa_full_tokens_ratio=None,
    )
    d.update(disable_hybrid_swa_memory=False, disaggregation_mode="null")
    d.update(enable_unified_memory=False, enable_hisparse=False)
    d.update(overrides)
    return NS(**d)


def _cuda_platform(*, is_cuda=True, is_sm90=False, device_sm=100):
    kw = dict(
        is_cuda=is_cuda, is_npu=False, is_xpu=False, is_hip=False, is_sm90=is_sm90
    )
    return override_platform(
        is_sm100=is_cuda and device_sm >= 100, device_sm=device_sm, **kw
    )


def resolve_and_validate(args, hf_config=None, *, has_prims_ts=True, **plat_kw):
    hf = hf_config or make_hf_config()
    p_target = "sglang.srt.arg_groups.model_overrides.glm_loop._prims_ts_available"
    with _cuda_platform(**plat_kw), patch(p_target, return_value=has_prims_ts):
        args._resolved_overrides = collect_model_override_declarations(
            "GlmLoopForConditionalGeneration", args, hf
        )
        validate_glm_loop_server_args(args, hf)
    return {k: v for _, fields in args._resolved_overrides for k, v in fields.items()}


class TestGlmLoopServerArgs(CustomTestCase):
    def test_platform_backend_and_dtype_resolution_matrix(self):
        base = dict(
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            dsa_prefill_backend=None,
            dsa_decode_backend=None,
            kv_cache_dtype="auto",
        )
        for plat_kw, arg_kw, exp_pre, exp_dec, exp_dt in (
            (dict(device_sm=100), {}, "trtllm", "trtllm", "fp8_e4m3"),
            (
                dict(device_sm=103),
                dict(attn_dp_size=8),
                "prims_ts",
                "trtllm",
                "fp8_e4m3",
            ),
            (
                dict(device_sm=103),
                dict(attn_dp_size=8, disaggregation_mode="decode"),
                "trtllm",
                "trtllm",
                "fp8_e4m3",
            ),
            (
                dict(is_sm90=True, device_sm=90),
                {},
                "flashmla_sparse",
                "flashmla_sparse",
                "fp8_e4m3",
            ),
            (
                dict(is_sm90=True, device_sm=90),
                dict(disaggregation_mode="prefill"),
                "flashmla_sparse",
                "flashmla_sparse",
                "bfloat16",
            ),
            (
                dict(is_cuda=False, device_sm=0),
                {},
                "flashmla_sparse",
                "flashmla_sparse",
                "bfloat16",
            ),
        ):
            got = resolve_and_validate(make_server_args(**base, **arg_kw), **plat_kw)
            self.assertEqual(
                (
                    got["dsa_prefill_backend"],
                    got["dsa_decode_backend"],
                    got["kv_cache_dtype"],
                ),
                (exp_pre, exp_dec, exp_dt),
            )
            self.assertEqual(got["swa_full_tokens_ratio"], 0.1)

    def test_validation_rejects_unsupported_topologies_and_backends(self):
        hf = make_hf_config()
        with _cuda_platform(device_sm=100):
            for bad_kw in (
                dict(pp_size=2),
                dict(enable_two_batch_overlap=True),
                dict(dcp_size=2),
                dict(cpu_offload_gb=4),
                dict(enable_prefill_cp=True, cp_strategy="ring"),
                dict(
                    enable_prefill_cp=True,
                    cp_strategy="interleave",
                    enable_kv_cache_sharding=True,
                ),
                dict(speculative_eagle_topk=2),
                dict(dsa_decode_backend="flashmla"),
                dict(
                    kv_cache_dtype="fp8_e4m3",
                    dsa_prefill_backend="trtllm",
                    dsa_decode_backend="flashmla_sparse",
                ),
                dict(
                    enable_unified_memory=True,
                    dsa_prefill_backend="trtllm",
                    dsa_decode_backend="trtllm",
                ),
                dict(enable_hisparse=True),
            ):
                with self.assertRaises(ValueError, msg=str(bad_kw)):
                    validate_glm_loop_server_args(make_server_args(**bad_kw), hf)

        with _cuda_platform(is_sm90=True, device_sm=90):
            bad_sm90 = make_server_args(
                kv_cache_dtype="fp8_e4m3",
                dsa_prefill_backend="trtllm",
                dsa_decode_backend="trtllm",
            )
            with self.assertRaises(ValueError):
                validate_glm_loop_server_args(bad_sm90, hf)
        validate_glm_loop_server_args(
            make_server_args(encoder_only=True, pp_size=4), hf
        )

    def test_eagle_defaults_pd_cp_transfer_and_prefill_cg_cp_gating(self):
        hf = make_hf_config()
        a_skip = make_server_args(flashinfer_autotune_skip_ops=None)
        apply_glm_loop_autotune_skips(a_skip, hf)
        self.assertIn(
            "trtllm_batch_decode_mla",
            resolution_result(a_skip, "flashinfer_autotune_skip_ops"),
        )

        for extra, exp in (
            (
                dict(
                    attn_dp_size=8,
                    moe_a2a_backend="megamoe",
                    speculative_algorithm="EAGLE",
                ),
                (5, 1, 6),
            ),
            (
                dict(
                    attn_dp_size=1,
                    moe_a2a_backend="none",
                    speculative_algorithm="nextn",
                ),
                (3, 1, 4),
            ),
        ):
            a = make_server_args(
                speculative_eagle_topk=None,
                speculative_num_steps=None,
                speculative_num_draft_tokens=None,
                speculative_adaptive=False,
                **extra,
            )
            apply_glm_loop_defaults(a, hf)
            got_spec = (
                resolution_result(a, "speculative_num_steps"),
                resolution_result(a, "speculative_eagle_topk"),
                resolution_result(a, "speculative_num_draft_tokens"),
            )
            self.assertEqual(got_spec, exp)

        with envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.override(False):
            envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.clear()
            apply_glm_loop_defaults(make_server_args(disaggregation_mode="decode"), hf)
            self.assertTrue(envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.get())

        base_cg = with_phase(
            with_phase(default_cuda_graph_config(), Phase.DECODE, max_bs=8),
            Phase.PREFILL,
            backend=Backend.BREAKABLE,
            max_bs=2048,
        )
        non_cp = make_server_args(
            device="cuda",
            enable_prefill_cp=False,
            chunked_prefill_size=32768,
            max_running_requests=64,
            cuda_graph_max_bs_prefill=None,
            cuda_graph_config=base_cg,
        )
        apply_glm_loop_defaults(non_cp, hf)
        cg_res = resolution_result(non_cp, "cuda_graph_config")
        self.assertEqual((cg_res.prefill.max_bs, cg_res.decode.max_bs), (2048, 64))

        for pre_cap, bk, want in (
            (None, Backend.DISABLED, 32768),
            (4096, Backend.BREAKABLE, 4096),
        ):
            cp_a = make_server_args(
                device="cuda",
                enable_prefill_cp=True,
                chunked_prefill_size=65536,
                cuda_graph_max_bs_prefill=pre_cap,
                cuda_graph_config=with_phase(
                    default_cuda_graph_config(),
                    Phase.PREFILL,
                    backend=bk,
                    max_bs=pre_cap or 2048,
                ),
            )
            apply_glm_loop_defaults(cp_a, hf)
            self.assertEqual(
                resolution_result(cp_a, "cuda_graph_config").prefill.max_bs, want
            )

        for backend_name, ok in (
            ("zmq_to_tokenizer", True),
            ("zmq_to_scheduler", False),
        ):
            epd = make_server_args(
                language_only=True,
                attn_dp_size=8,
                encoder_transfer_backend=backend_name,
                encoder_urls=["http://127.0.0.1:30000"],
                _model_config=NS(hf_config=hf),
            )
            if ok:
                handle_encoder_disaggregation(epd)
            else:
                with self.assertRaises(ValueError):
                    handle_encoder_disaggregation(epd)

    def test_sm100_ep1_mxfp8_backend_resolution(self):
        mxfp8_cfg = {
            "quant_method": "mxfp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [1, 32],
        }
        fp8_cfg = {"quant_method": "fp8", "weight_block_size": [128, 128]}

        def make_view(
            *,
            quant_cfg=mxfp8_cfg,
            tp_size=8,
            ep_size=1,
            moe_a2a_backend="none",
            moe_runner_backend="auto",
        ):
            hf = NS(
                architectures=["GlmLoopForConditionalGeneration"],
                quantization_config=quant_cfg,
            )
            return ResolvedView(
                NS(
                    quantization=None,
                    _quantization_explicitly_unset=False,
                    tp_size=tp_size,
                    ep_size=ep_size,
                    moe_a2a_backend=moe_a2a_backend,
                    moe_runner_backend=moe_runner_backend,
                    _model_config=NS(hf_config=hf),
                )
            )

        with _cuda_platform(device_sm=100):
            self.assertEqual(
                _deepseek_moe_quant_resolution(make_view(quant_cfg=fp8_cfg)),
                {"quantization": "fp8", "moe_runner_backend": "flashinfer_trtllm"},
            )
            self.assertEqual(
                _deepseek_moe_quant_resolution(
                    make_view(
                        quant_cfg=fp8_cfg,
                        moe_runner_backend="flashinfer_trtllm_mxfp8_decode",
                    )
                ),
                {"quantization": "fp8"},
            )
            for cfg in (mxfp8_cfg, {"quant_method": "mxfp8", "scale_fmt": "ue8m0"}):
                self.assertEqual(
                    _deepseek_moe_quant_resolution(make_view(quant_cfg=cfg)),
                    {
                        "quantization": "mxfp8",
                        "moe_runner_backend": "flashinfer_trtllm_mxfp8_decode",
                    },
                )
            self.assertEqual(
                _moe_runner_backend_quant_constraints(
                    NS(
                        quantization="mxfp8",
                        moe_a2a_backend="none",
                        moe_runner_backend="flashinfer_trtllm_mxfp8_decode",
                    )
                ),
                {},
            )
            for kwargs in (
                dict(ep_size=8),
                dict(tp_size=1),
                dict(quant_cfg={"quant_method": "mxfp8", "weight_block_size": [1, 64]}),
            ):
                self.assertEqual(
                    _deepseek_moe_quant_resolution(make_view(**kwargs)).get(
                        "moe_runner_backend"
                    ),
                    "flashinfer_trtllm",
                )
            self.assertNotIn(
                "moe_runner_backend",
                _deepseek_moe_quant_resolution(make_view(moe_a2a_backend="megamoe")),
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
