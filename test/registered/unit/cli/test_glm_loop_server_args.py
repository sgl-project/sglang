"""Unit tests for srt/arg_groups/glm_loop_hook: LoopLM deployment validation."""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.glm_loop_hook import (
    apply_glm_loop_autotune_skips,
    apply_glm_loop_defaults,
    validate_glm_loop_server_args,
)
from sglang.srt.arg_groups.overrides import (
    collect_model_override_declarations,
    resolution_result,
    validate_declarations,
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

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def graphs_off():
    graphs = default_cuda_graph_config()
    for phase in (Phase.DECODE, Phase.PREFILL):
        graphs = with_phase(graphs, phase, backend=Backend.DISABLED)
    return graphs


def make_hf_config(**overrides):
    text_config = SimpleNamespace(
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        loop_swa_window=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_topk=2048,
    )
    for key, value in overrides.items():
        setattr(text_config, key, value)
    return SimpleNamespace(
        model_type="glm_loop",
        architectures=["GlmLoopForConditionalGeneration"],
        index_topk=2048,
        text_config=text_config,
    )


def make_server_args(**overrides):
    args = SimpleNamespace(
        encoder_only=False,
        dp_size=1,
        tp_size=1,
        pp_size=1,
        pp_stage_tp_sizes=None,
        pp_stage_cp_sizes=None,
        pp_stage_ep_sizes=None,
        moe_a2a_backend="none",
        pp_stage_cp_min_tokens=0,
        enable_two_batch_overlap=False,
        enable_prefill_cp=False,
        attn_cp_size=1,
        cp_strategy=None,
        cp_kv_layout=None,
        enable_dsa_cache_layer_split=False,
        enable_kv_cache_sharding=False,
        dcp_size=1,
        enable_eplb=False,
        init_expert_location="trivial",
        cpu_offload_gb=0,
        enable_flashinfer_allreduce_fusion=False,
        enable_aiter_allreduce_fusion=False,
        attention_backend="dsa",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        dsa_prefill_backend="flashmla_sparse",
        dsa_decode_backend="flashmla_sparse",
        kv_cache_dtype="bfloat16",
        speculative_eagle_topk=1,
        speculative_draft_attention_backend=None,
        speculative_draft_kv_cache_dtype=None,
        enable_hierarchical_cache=False,
        enable_lmcache=False,
        enable_unified_cache_external_linker=False,
        swa_full_tokens_ratio=None,
        disable_hybrid_swa_memory=False,
        disaggregation_mode="null",
        disaggregation_transfer_backend="mooncake",
        enable_unified_memory=False,
        enable_hisparse=False,
        enable_dynamic_chunking=False,
        speculative_algorithm=None,
        cuda_graph_config=graphs_off(),
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def resolve_and_validate(
    args, hf_config, *, is_cuda=True, is_sm90=False, device_sm=100
):
    """Stash the model declarations, then validate, in model_hook's order."""
    with override_platform(
        is_cuda=is_cuda,
        is_npu=False,
        is_xpu=False,
        is_hip=False,
        is_sm90=is_sm90,
        is_sm100=is_cuda and not is_sm90,
        device_sm=device_sm,
    ):
        args._resolved_overrides = collect_model_override_declarations(
            "GlmLoopForConditionalGeneration", args, hf_config
        )
        validate_glm_loop_server_args(args, hf_config)
    return {
        key: value
        for _, fields in args._resolved_overrides
        for key, value in fields.items()
    }


class TestGlmLoopServerArgs(CustomTestCase):
    def test_dsa_defaults_reach_the_new_architecture(self):
        args = make_server_args(
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            dcp_size=1,
        )
        with override_platform(is_npu=False, is_xpu=False, is_hip=False):
            declarations = collect_model_override_declarations(
                "GlmLoopForConditionalGeneration", args, make_hf_config()
            )
        resolved = {
            key: value for _, fields in declarations for key, value in fields.items()
        }
        self.assertEqual(resolved["attention_backend"], "dsa")
        self.assertEqual(resolved["page_size"], 64)

    def test_default_launch_resolves_onto_the_dual_bank_route(self):
        """A launch without DSA flags resolves to fp8_e4m3 + trtllm on SM100+,
        fp8_e4m3 + flashmla_sparse on Hopper SM90, and bfloat16 + flashmla_sparse
        on older/non-CUDA platforms."""
        resolved = resolve_and_validate(
            make_server_args(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                kv_cache_dtype="auto",
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            ),
            make_hf_config(),
        )
        self.assertEqual(resolved["dsa_prefill_backend"], "trtllm")
        self.assertEqual(resolved["dsa_decode_backend"], "trtllm")
        self.assertEqual(resolved["kv_cache_dtype"], "fp8_e4m3")

        resolved_sm90 = resolve_and_validate(
            make_server_args(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                kv_cache_dtype="auto",
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            ),
            make_hf_config(),
            is_sm90=True,
            device_sm=90,
        )
        self.assertEqual(resolved_sm90["dsa_prefill_backend"], "flashmla_sparse")
        self.assertEqual(resolved_sm90["dsa_decode_backend"], "flashmla_sparse")
        self.assertEqual(resolved_sm90["kv_cache_dtype"], "fp8_e4m3")

        resolved_non_cuda = resolve_and_validate(
            make_server_args(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                kv_cache_dtype="auto",
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            ),
            make_hf_config(),
            is_cuda=False,
            is_sm90=False,
            device_sm=0,
        )
        self.assertEqual(resolved_non_cuda["dsa_prefill_backend"], "flashmla_sparse")
        self.assertEqual(resolved_non_cuda["dsa_decode_backend"], "flashmla_sparse")
        self.assertEqual(resolved_non_cuda["kv_cache_dtype"], "bfloat16")

    def test_fp8_kv_cache_defaults_onto_trtllm(self):
        """The two phases of an fp8 launch must read one row layout, so its
        backends default together onto trtllm."""
        resolved = resolve_and_validate(
            make_server_args(
                kv_cache_dtype="fp8_e4m3",
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            ),
            make_hf_config(),
        )
        self.assertEqual(resolved["dsa_prefill_backend"], "trtllm")
        self.assertEqual(resolved["dsa_decode_backend"], "trtllm")
        # An explicit choice is never replaced, so an unsupported pair is rejected.
        with self.assertRaises(ValueError):
            resolve_and_validate(
                make_server_args(kv_cache_dtype="fp8_e4m3", dsa_decode_backend=None),
                make_hf_config(),
            )

    def test_recommended_deployment_is_accepted(self):
        with override_platform(
            is_cuda=True,
            is_npu=False,
            is_xpu=False,
            is_hip=False,
            is_sm90=False,
            is_sm100=True,
            device_sm=100,
        ):
            validate_glm_loop_server_args(make_server_args(), make_hf_config())
            for overrides in (
                dict(kv_cache_dtype="bf16"),
                dict(dsa_prefill_backend="trtllm", dsa_decode_backend="trtllm"),
                dict(dsa_decode_backend="trtllm"),
                dict(
                    kv_cache_dtype="fp8_e4m3",
                    dsa_prefill_backend="trtllm",
                    dsa_decode_backend="trtllm",
                ),
                dict(
                    kv_cache_dtype="fp8_e4m3",
                    dsa_prefill_backend="prims_ts",
                    dsa_decode_backend="trtllm",
                ),
                # flashmla_sparse for both phases: the packed rows it dequantizes
                dict(kv_cache_dtype="fp8_e4m3"),
                dict(kv_cache_dtype="fp4_mx_block16"),
                # flashmla_kv decodes those packed rows in place
                dict(kv_cache_dtype="fp8_e4m3", dsa_decode_backend="flashmla_kv"),
            ):
                with self.subTest(**overrides):
                    validate_glm_loop_server_args(
                        make_server_args(**overrides), make_hf_config()
                    )

    def test_hopper_sm90_fp8_kv_defaults_and_rejections(self):
        resolved = resolve_and_validate(
            make_server_args(
                kv_cache_dtype="fp8_e4m3",
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            ),
            make_hf_config(),
            is_sm90=True,
            device_sm=90,
        )
        self.assertEqual(resolved["dsa_prefill_backend"], "flashmla_sparse")
        self.assertEqual(resolved["dsa_decode_backend"], "flashmla_sparse")

        with override_platform(
            is_cuda=True,
            is_npu=False,
            is_xpu=False,
            is_hip=False,
            is_sm90=True,
            is_sm100=False,
            device_sm=90,
        ):
            for overrides in (
                dict(dsa_prefill_backend="trtllm", dsa_decode_backend="trtllm"),
                dict(
                    kv_cache_dtype="fp8_e4m3",
                    dsa_prefill_backend="prims_ts",
                    dsa_decode_backend="trtllm",
                ),
                dict(kv_cache_dtype="fp8_e4m3", dsa_decode_backend="flashmla_kv"),
            ):
                with self.subTest(sm90_reject=overrides):
                    with self.assertRaises(ValueError):
                        validate_glm_loop_server_args(
                            make_server_args(**overrides), make_hf_config()
                        )

    def test_rocm_capability_90_is_not_misclassified_as_hopper_sm90(self):
        with override_platform(
            is_cuda=False,
            is_hip=True,
            is_npu=False,
            is_xpu=False,
            is_sm90=False,
            is_sm100=False,
            device_sm=90,
        ):
            args = make_server_args(
                kv_cache_dtype="fp8_e4m3",
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            )
            declarations = collect_model_override_declarations(
                "GlmLoopForConditionalGeneration", args, make_hf_config()
            )
            resolved = {
                key: value
                for _, fields in declarations
                for key, value in fields.items()
            }
            self.assertEqual(resolved["dsa_prefill_backend"], "trtllm")
            self.assertEqual(resolved["dsa_decode_backend"], "trtllm")

            validate_glm_loop_server_args(
                make_server_args(
                    kv_cache_dtype="fp8_e4m3",
                    dsa_prefill_backend="trtllm",
                    dsa_decode_backend="trtllm",
                ),
                make_hf_config(),
            )
            with self.assertRaises(ValueError):
                validate_glm_loop_server_args(
                    make_server_args(
                        kv_cache_dtype="fp8_e4m3",
                        enable_prefill_cp=True,
                        attn_cp_size=8,
                        cp_strategy="interleave",
                    ),
                    make_hf_config(),
                )

    def test_encoder_only_server_skips_the_language_model_checks(self):
        """An EPD encoder runs the vision tower alone, so nothing about the
        loop region or its attention backends applies to it."""
        args = make_server_args(
            encoder_only=True,
            kv_cache_dtype="auto",
            dsa_prefill_backend=None,
            dsa_decode_backend=None,
            enable_eplb=True,
        )
        resolved = resolve_and_validate(args, make_hf_config())
        self.assertNotIn("kv_cache_dtype", resolved)

    def test_three_stage_loop_pipeline(self):
        resolve_and_validate(
            make_server_args(pp_size=3, pp_stage_tp_sizes=[2, 4, 2]), make_hf_config()
        )

    def test_one_gpu_stages_may_cut_the_loop(self):
        resolve_and_validate(make_server_args(pp_size=8), make_hf_config())
        resolve_and_validate(
            make_server_args(
                pp_size=8,
                disaggregation_mode="prefill",
                disaggregation_transfer_backend="mooncake",
            ),
            make_hf_config(),
        )

    def test_a_pipeline_that_cuts_the_loop_defaults_to_eager(self):
        """The loop hand-off has no graph input buffers; a decode graph would
        replay the first captured batch's cycle-0 KV rows."""
        args = make_server_args(
            pp_size=8,
            cuda_graph_config=default_cuda_graph_config(),
            _cuda_graph_config_locked=set(),
        )
        apply_glm_loop_defaults(args, make_hf_config())
        graphs = resolution_result(args, "cuda_graph_config")
        self.assertEqual(graphs.decode.backend, Backend.DISABLED)
        self.assertEqual(graphs.prefill.backend, Backend.DISABLED)

    def test_a_warm_up_without_loop_state_is_rejected_by_name(self):
        """Its forwards reach a stage that waits for the open cycle and die on a
        missing hand-off field, after the weights are loaded."""
        with envs.SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP.override(True):
            resolve_and_validate(make_server_args(), make_hf_config())
            with self.assertRaisesRegex(
                ValueError, "SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP"
            ):
                resolve_and_validate(make_server_args(pp_size=2), make_hf_config())

    def test_query_parallel_loop_stage(self):
        with override_platform(
            is_cuda=True,
            is_npu=False,
            is_xpu=False,
            is_hip=False,
            is_sm90=False,
            is_sm100=True,
            device_sm=100,
        ):
            validate_glm_loop_server_args(
                make_server_args(
                    pp_size=3,
                    pp_stage_tp_sizes=[2, 4, 2],
                    pp_stage_cp_sizes=[1, 4, 1],
                    enable_prefill_cp=True,
                    attn_cp_size=2,
                    cp_strategy="interleave",
                ),
                make_hf_config(),
            )

    def test_unrelated_model_is_untouched(self):
        """The hook must be inert for every other architecture."""
        other = SimpleNamespace(
            model_type="glm_moe_dsa",
            architectures=["GlmMoeDsaForCausalLM"],
        )
        validate_glm_loop_server_args(make_server_args(pp_size=4), other)

    def test_rejected_deployments(self):
        with override_platform(
            is_cuda=True,
            is_npu=False,
            is_xpu=False,
            is_hip=False,
            is_sm90=False,
            is_sm100=True,
            device_sm=100,
        ):
            for overrides in (
                dict(pp_size=2, tp_size=2),
                dict(pp_size=2, speculative_algorithm="NEXTN"),
                dict(pp_size=2, disaggregation_mode="decode"),
                dict(
                    pp_size=2,
                    disaggregation_mode="prefill",
                    disaggregation_transfer_backend="nixl",
                ),
                dict(pp_size=2, disable_hybrid_swa_memory=True),
                dict(pp_size=2, enable_hierarchical_cache=True),
                dict(pp_size=2, enable_unified_cache_external_linker=True),
                dict(
                    pp_size=2,
                    cuda_graph_config=with_phase(
                        graphs_off(), Phase.DECODE, backend=Backend.FULL
                    ),
                ),
                dict(pp_size=2, pp_stage_tp_sizes=[2, 4]),
                dict(pp_stage_cp_sizes=[1, 2, 1]),
                dict(pp_stage_ep_sizes=[1, 4, 1]),
                dict(
                    pp_size=3,
                    pp_stage_tp_sizes=[2, 4, 2],
                    pp_stage_ep_sizes=[1, 3, 1],
                ),
                dict(
                    pp_size=3,
                    pp_stage_tp_sizes=[2, 4, 2],
                    pp_stage_ep_sizes=[1, 4, 1],
                    moe_a2a_backend="mooncake",
                ),
                dict(
                    pp_size=3,
                    pp_stage_tp_sizes=[2, 4, 2],
                    pp_stage_cp_sizes=[1, 3, 1],
                    enable_prefill_cp=True,
                    cp_strategy="interleave",
                ),
                dict(
                    pp_size=3,
                    pp_stage_tp_sizes=[2, 4, 2],
                    pp_stage_cp_sizes=[2, 4, 1],
                    enable_prefill_cp=True,
                    cp_strategy="interleave",
                ),
                dict(
                    pp_size=3,
                    pp_stage_tp_sizes=[2, 4, 2],
                    pp_stage_cp_sizes=[1, 4, 2],
                    enable_prefill_cp=True,
                    cp_strategy="interleave",
                ),
                dict(
                    pp_size=3,
                    pp_stage_tp_sizes=[2, 4, 2],
                    pp_stage_ep_sizes=[1, 2, 1],
                    moe_a2a_backend="deepep",
                ),
                dict(
                    pp_size=3,
                    pp_stage_tp_sizes=[2, 4, 2],
                    pp_stage_cp_sizes=[1, 2, 1],
                ),
                dict(enable_two_batch_overlap=True),
                dict(attn_cp_size=8),
                dict(enable_prefill_cp=True, attn_cp_size=8, cp_strategy="zigzag"),
                dict(dcp_size=2),
                dict(cpu_offload_gb=16),
                dict(enable_aiter_allreduce_fusion=True),
                dict(attention_backend="fa3"),
                dict(dsa_prefill_backend="flashmla_kv"),
                dict(dsa_decode_backend="flashmla_kv"),
                dict(kv_cache_dtype="fp8_e4m3", dsa_decode_backend="trtllm"),
                dict(kv_cache_dtype="fp8_e4m3", dsa_prefill_backend="prims_ts"),
                dict(
                    kv_cache_dtype="fp8_e4m3",
                    dsa_prefill_backend="trtllm",
                    dsa_decode_backend="flashmla_kv",
                ),
                dict(kv_cache_dtype="fp8_e4m3", enable_hisparse=True),
                dict(kv_cache_dtype="fp8_e4m3", disaggregation_mode="prefill"),
                dict(
                    kv_cache_dtype="fp8_e4m3",
                    enable_prefill_cp=True,
                    attn_cp_size=8,
                    cp_strategy="interleave",
                ),
                dict(speculative_eagle_topk=2),
            ):
                with self.subTest(**overrides):
                    with self.assertRaises(ValueError):
                        validate_glm_loop_server_args(
                            make_server_args(**overrides), make_hf_config()
                        )

    def test_prefill_cp_runs_interleave_over_whole_kv_layers(self):
        """Interleave prefill CP shards the query rows and stores every layer
        whole on each rank, which the dual-bank read needs; a layout that keeps
        a layer or a page range on another rank is rejected at launch rather
        than read from a missing bank. The window sub-pool is whole on each
        rank too, so it runs under CP with the same rejections."""
        cp = dict(enable_prefill_cp=True, attn_cp_size=8, cp_strategy="interleave")
        validate_glm_loop_server_args(make_server_args(**cp), make_hf_config())
        for overrides in (
            dict(enable_dsa_cache_layer_split=True),
            dict(enable_kv_cache_sharding=True),
            dict(cp_kv_layout="sharded"),
        ):
            with self.subTest(**overrides):
                with self.assertRaises(ValueError):
                    validate_glm_loop_server_args(
                        make_server_args(**cp, **overrides), make_hf_config()
                    )

    def test_single_cycle_skips_the_dual_bank_requirements(self):
        """Without a repeat there is no second bank, so the sparse-kernel and
        bf16-KV constraints do not apply."""
        single = make_hf_config(loop_cycles=1, loop_swa_window=None)
        validate_glm_loop_server_args(
            make_server_args(kv_cache_dtype="fp8_e4m3", attention_backend="fa3"),
            single,
        )
        # The layout-independent rejections still hold.
        with self.assertRaises(ValueError):
            validate_glm_loop_server_args(
                make_server_args(enable_two_batch_overlap=True), single
            )

    def test_hybrid_swa_sizes_the_window_sub_pool_small(self):
        """The generic ratio (0.8) sizes the window sub-pool almost like a full
        one, which forfeits the layout's capacity; an explicit ratio stays."""
        resolved = resolve_and_validate(make_server_args(), make_hf_config())
        self.assertEqual(resolved["swa_full_tokens_ratio"], 0.1)
        for overrides in (
            dict(swa_full_tokens_ratio=0.3),
            dict(disable_hybrid_swa_memory=True),
        ):
            resolved = resolve_and_validate(
                make_server_args(**overrides), make_hf_config()
            )
            self.assertNotIn("swa_full_tokens_ratio", resolved)

    def test_autotune_skips_the_fixed_tactic_mla_decode(self):
        """TRTLLM MLA decode has one tactic, and autotuning it with synthetic
        LSE buckets overruns its workspace; the user's own skips stay. The
        launch declares it on a real ServerArgs, whose publish gate also
        admits every model-override field."""
        from sglang.srt.server_args import ServerArgs

        args = ServerArgs(
            model_path="dummy", flashinfer_autotune_skip_ops=["bf16_gemm"]
        )
        apply_glm_loop_autotune_skips(args, make_hf_config())
        self.assertEqual(
            resolution_result(args, "flashinfer_autotune_skip_ops"),
            ["bf16_gemm", "trtllm_batch_decode_mla"],
        )
        with override_platform(is_npu=False, is_xpu=False, is_hip=False):
            declarations = collect_model_override_declarations(
                "GlmLoopForConditionalGeneration", args, make_hf_config()
            )
        validate_declarations(args, declarations)

    def test_hybrid_swa_rejects_unvalidated_deployments(self):
        """The window layout runs on the static SWA pool, colocated or as a
        prefill/decode pair; a unified-memory launch must fail at startup, and
        --disable-hybrid-swa-memory must still restore the full-length layout."""
        validate_glm_loop_server_args(make_server_args(), make_hf_config())
        for mode in ("prefill", "decode"):
            validate_glm_loop_server_args(
                make_server_args(disaggregation_mode=mode), make_hf_config()
            )
        with self.assertRaises(ValueError):
            validate_glm_loop_server_args(
                make_server_args(enable_unified_memory=True), make_hf_config()
            )
        validate_glm_loop_server_args(
            make_server_args(
                enable_unified_memory=True, disable_hybrid_swa_memory=True
            ),
            make_hf_config(),
        )

    def test_hisparse_keeps_later_cycles_in_the_window_sub_pool(self):
        """A HiSparse decode server buffers only the Top-K rows of the full
        sub-pool, so a later cycle's current-bank window must stay in the
        device-resident window sub-pool; folding it into the full-length
        layout must fail at launch."""
        hisparse = dict(enable_hisparse=True, disaggregation_mode="decode")
        validate_glm_loop_server_args(make_server_args(**hisparse), make_hf_config())
        with self.assertRaises(ValueError):
            validate_glm_loop_server_args(
                make_server_args(**hisparse, disable_hybrid_swa_memory=True),
                make_hf_config(),
            )

    def test_language_only_server_and_its_attention_dp_transport(self):
        """A language-only LoopLM server is accepted for encoder
        disaggregation. With attention DP the scheduler-side embedding route
        hung the server: it waits for one delivery per TP rank while a request
        lives on one attention-DP rank."""

        def epd_args(**overrides):
            args = SimpleNamespace(
                language_model_only=False,
                enable_prefix_mm_cache=False,
                enable_token_space_processor=False,
                encoder_only=False,
                language_only=True,
                disaggregation_mode="null",
                disaggregation_transfer_backend="mooncake",
                encoder_transfer_backend="auto",
                encoder_urls=["http://127.0.0.1:30001"],
                tp_size=8,
                attn_dp_size=1,
                _model_config=SimpleNamespace(hf_config=make_hf_config()),
            )
            for key, value in overrides.items():
                setattr(args, key, value)
            return args

        handle_encoder_disaggregation(epd_args())
        handle_encoder_disaggregation(
            epd_args(attn_dp_size=8, encoder_transfer_backend="zmq_to_tokenizer")
        )
        with self.assertRaises(ValueError):
            handle_encoder_disaggregation(epd_args(attn_dp_size=8))

    def test_sm100_ep1_block_fp8_backend_resolution(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deepseek_moe_quant_resolution

        hf_config = SimpleNamespace(
            architectures=["GlmLoopForConditionalGeneration"],
            quantization_config={
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            },
        )

        def resolve(moe_runner_backend):
            view = ResolvedView(
                SimpleNamespace(
                    quantization=None,
                    _quantization_explicitly_unset=False,
                    tp_size=8,
                    ep_size=1,
                    moe_a2a_backend="none",
                    moe_runner_backend=moe_runner_backend,
                    _model_config=SimpleNamespace(hf_config=hf_config),
                )
            )
            return _deepseek_moe_quant_resolution(view)

        with override_platform(is_sm100=True):
            self.assertEqual(
                resolve("auto"),
                {"quantization": "fp8", "moe_runner_backend": "flashinfer_trtllm"},
            )
            self.assertEqual(
                resolve("flashinfer_trtllm_mxfp8_decode"),
                {"quantization": "fp8"},
            )

    def test_native_mxfp8_ep1_defaults_to_flashinfer_trtllm_mxfp8_decode(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _deepseek_moe_quant_resolution,
            _moe_runner_backend_quant_constraints,
        )
        from sglang.srt.environ import envs

        mxfp8_cfg = {
            "quant_method": "mxfp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [1, 32],
        }

        def make_view(
            *,
            quant_cfg=mxfp8_cfg,
            tp_size=8,
            ep_size=1,
            moe_a2a_backend="none",
            moe_runner_backend="auto",
        ):
            hf = SimpleNamespace(
                architectures=["GlmLoopForConditionalGeneration"],
                quantization_config=quant_cfg,
            )
            return ResolvedView(
                SimpleNamespace(
                    quantization=None,
                    _quantization_explicitly_unset=False,
                    tp_size=tp_size,
                    ep_size=ep_size,
                    moe_a2a_backend=moe_a2a_backend,
                    moe_runner_backend=moe_runner_backend,
                    _model_config=SimpleNamespace(hf_config=hf),
                )
            )

        with override_platform(is_cuda=True, is_sm100=True, is_hip=False, is_npu=False):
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
                    SimpleNamespace(
                        quantization="mxfp8",
                        moe_a2a_backend="none",
                        moe_runner_backend="flashinfer_trtllm_mxfp8_decode",
                    )
                ),
                {},
            )
            with envs.SGLANG_OPT_TRTLLM_MOE_BLOCK_FP8_AS_MXFP8.override(False):
                self.assertEqual(
                    _deepseek_moe_quant_resolution(make_view()),
                    {
                        "quantization": "mxfp8",
                        "moe_runner_backend": "flashinfer_trtllm_mxfp8_decode",
                    },
                )
            for label, kwargs in (
                ("ep8", dict(ep_size=8)),
                ("tp1", dict(tp_size=1)),
                (
                    "bad_block_size",
                    dict(
                        quant_cfg={
                            "quant_method": "mxfp8",
                            "weight_block_size": [1, 64],
                        }
                    ),
                ),
            ):
                with self.subTest(case=label):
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

    def test_sm103_h64_fp8_prefill_defaults_to_prims_ts_and_honors_guards(self):
        from unittest.mock import patch

        hf_d576 = make_hf_config(
            num_attention_heads=64, kv_lora_rank=512, qk_rope_head_dim=64
        )

        def run(
            args,
            *,
            is_sm100=True,
            is_sm90=False,
            device_sm=103,
            has_prims_ts=True,
            hf=hf_d576,
        ):
            with (
                override_platform(
                    is_cuda=True,
                    is_npu=False,
                    is_xpu=False,
                    is_hip=False,
                    is_sm90=is_sm90,
                    is_sm100=is_sm100,
                    device_sm=device_sm,
                ),
                patch(
                    "sglang.srt.arg_groups.model_overrides.glm_loop._prims_ts_available",
                    return_value=has_prims_ts,
                ),
            ):
                args._resolved_overrides = collect_model_override_declarations(
                    "GlmLoopForConditionalGeneration", args, hf
                )
                validate_glm_loop_server_args(args, hf)
            return {
                key: value
                for _, fields in args._resolved_overrides
                for key, value in fields.items()
            }

        for label, overrides in (
            (
                "4p_prefill",
                dict(
                    tp_size=4,
                    attn_dp_size=4,
                    disaggregation_mode="prefill",
                ),
            ),
            ("dep8", dict(tp_size=8, attn_dp_size=8)),
            ("dep4", dict(tp_size=4, attn_dp_size=4)),
            ("tp1", dict(tp_size=1, attn_dp_size=1)),
        ):
            with self.subTest(positive=label):
                resolved = run(
                    make_server_args(
                        kv_cache_dtype="fp8_e4m3",
                        dsa_prefill_backend=None,
                        dsa_decode_backend=None,
                        **overrides,
                    )
                )
                self.assertEqual(resolved["dsa_prefill_backend"], "prims_ts")
                self.assertEqual(resolved["dsa_decode_backend"], "trtllm")

        for explicit in ("trtllm", "flashmla_sparse"):
            with self.subTest(explicit_prefill=explicit):
                args = make_server_args(
                    kv_cache_dtype="fp8_e4m3",
                    tp_size=8,
                    attn_dp_size=8,
                    dsa_prefill_backend=explicit,
                    dsa_decode_backend=explicit,
                )
                resolved = run(args)
                self.assertNotIn("dsa_prefill_backend", resolved)

        for label, overrides, plat_kw in (
            (
                "4d_decode_worker",
                dict(tp_size=4, attn_dp_size=4, disaggregation_mode="decode"),
                {},
            ),
            ("tp8_h8", dict(tp_size=8, attn_dp_size=1), {}),
            ("tp4_h16", dict(tp_size=4, attn_dp_size=1), {}),
            (
                "tp8_pcp8_h8",
                dict(
                    tp_size=8,
                    dp_size=1,
                    ep_size=1,
                    attn_dp_size=1,
                    moe_dense_tp_size=None,
                    moe_a2a_backend="none",
                    enable_prefill_cp=True,
                    attn_cp_size=8,
                    cp_strategy="interleave",
                ),
                {},
            ),
            (
                "unified_memory",
                dict(tp_size=8, attn_dp_size=8, enable_unified_memory=True),
                {},
            ),
            (
                "hisparse",
                dict(tp_size=8, attn_dp_size=8, enable_hisparse=True),
                {},
            ),
            ("sm100_b200", dict(tp_size=8, attn_dp_size=8), dict(device_sm=100)),
            (
                "missing_prims_ts",
                dict(tp_size=8, attn_dp_size=8),
                dict(has_prims_ts=False),
            ),
        ):
            with self.subTest(guard=label):
                resolved = run(
                    make_server_args(
                        kv_cache_dtype="fp8_e4m3",
                        dsa_prefill_backend=None,
                        dsa_decode_backend=None,
                        **overrides,
                    ),
                    **plat_kw,
                )
                self.assertEqual(resolved["dsa_prefill_backend"], "trtllm")
                self.assertEqual(resolved["dsa_decode_backend"], "trtllm")

        resolved_sm90 = run(
            make_server_args(
                kv_cache_dtype="fp8_e4m3",
                tp_size=8,
                attn_dp_size=8,
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            ),
            is_sm100=False,
            is_sm90=True,
            device_sm=90,
        )
        self.assertEqual(resolved_sm90["dsa_prefill_backend"], "flashmla_sparse")
        self.assertEqual(resolved_sm90["dsa_decode_backend"], "flashmla_sparse")

        resolved_auto = run(
            make_server_args(
                kv_cache_dtype="auto",
                tp_size=8,
                attn_dp_size=8,
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            )
        )
        self.assertEqual(resolved_auto["dsa_prefill_backend"], "prims_ts")
        self.assertEqual(resolved_auto["dsa_decode_backend"], "trtllm")
        self.assertEqual(resolved_auto["kv_cache_dtype"], "fp8_e4m3")

        resolved_bf16 = run(
            make_server_args(
                kv_cache_dtype="bfloat16",
                tp_size=8,
                attn_dp_size=8,
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            )
        )
        self.assertEqual(resolved_bf16["dsa_prefill_backend"], "flashmla_sparse")
        self.assertEqual(resolved_bf16["dsa_decode_backend"], "flashmla_sparse")
        self.assertNotIn("kv_cache_dtype", resolved_bf16)

        hf_other_dims = make_hf_config(
            num_attention_heads=64, kv_lora_rank=256, qk_rope_head_dim=64
        )
        resolved_dims = run(
            make_server_args(
                kv_cache_dtype="fp8_e4m3",
                tp_size=8,
                attn_dp_size=8,
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            ),
            hf=hf_other_dims,
        )
        self.assertEqual(resolved_dims["dsa_prefill_backend"], "trtllm")

    def test_kv_cache_dtype_auto_respects_incompatible_flags(self):
        # SM100 with explicit flashmla_sparse or hisparse falls back to bfloat16.
        for overrides in (
            dict(dsa_prefill_backend="flashmla_sparse", dsa_decode_backend=None),
            dict(
                enable_hisparse=True, dsa_prefill_backend=None, dsa_decode_backend=None
            ),
        ):
            with self.subTest(sm100_fallback=overrides):
                resolved = resolve_and_validate(
                    make_server_args(kv_cache_dtype="auto", **overrides),
                    make_hf_config(),
                )
                self.assertEqual(resolved["kv_cache_dtype"], "bfloat16")
                self.assertEqual(resolved["dsa_decode_backend"], "flashmla_sparse")

        # SM90 packed fp8 forbids PD/hisparse/unified-memory, so auto falls back to bfloat16.
        for overrides in (
            dict(disaggregation_mode="prefill"),
            dict(enable_hisparse=True),
            dict(enable_unified_memory=True, disable_hybrid_swa_memory=True),
        ):
            with self.subTest(sm90_fallback=overrides):
                resolved = resolve_and_validate(
                    make_server_args(
                        kv_cache_dtype="auto",
                        dsa_prefill_backend=None,
                        dsa_decode_backend=None,
                        **overrides,
                    ),
                    make_hf_config(),
                    is_sm90=True,
                    device_sm=90,
                )
                self.assertEqual(resolved["kv_cache_dtype"], "bfloat16")

        # SM80 (pre-Hopper CUDA) falls back to bfloat16.
        with override_platform(
            is_cuda=True,
            is_npu=False,
            is_xpu=False,
            is_hip=False,
            is_sm90=False,
            is_sm100=False,
            device_sm=80,
        ):
            args = make_server_args(
                kv_cache_dtype="auto",
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            )
            args._resolved_overrides = collect_model_override_declarations(
                "GlmLoopForConditionalGeneration", args, make_hf_config()
            )
            validate_glm_loop_server_args(args, make_hf_config())
            resolved = {
                k: v
                for _, fields in args._resolved_overrides
                for k, v in fields.items()
            }
            self.assertEqual(resolved["kv_cache_dtype"], "bfloat16")
            self.assertEqual(resolved["dsa_prefill_backend"], "flashmla_sparse")

    def test_megamoe_dp_and_prefill_cp_defaults(self):
        from sglang.srt.server_args import ServerArgs

        # MegaMoE DP-attention defaults moe_dense_tp_size=1 and enable_dp_lm_head=True.
        resolved = resolve_and_validate(
            make_server_args(
                tp_size=8,
                attn_dp_size=8,
                moe_a2a_backend="megamoe",
                moe_dense_tp_size=None,
                enable_dp_lm_head=False,
                enable_tp_lm_head_all_to_all=None,
            ),
            make_hf_config(),
        )
        self.assertEqual(resolved["moe_dense_tp_size"], 1)
        self.assertTrue(resolved["enable_dp_lm_head"])

        # Explicit moe_dense_tp_size and explicit enable_tp_lm_head_all_to_all are respected.
        resolved_explicit = resolve_and_validate(
            make_server_args(
                tp_size=8,
                attn_dp_size=8,
                moe_a2a_backend="megamoe",
                moe_dense_tp_size=8,
                enable_dp_lm_head=False,
                enable_tp_lm_head_all_to_all=True,
            ),
            make_hf_config(),
        )
        self.assertNotIn("moe_dense_tp_size", resolved_explicit)
        self.assertNotIn("enable_dp_lm_head", resolved_explicit)

        # Prefill CP defaults cp_strategy='interleave' and preserves explicit attn_cp_size.
        resolved_cp = resolve_and_validate(
            make_server_args(
                tp_size=8,
                attn_dp_size=1,
                ep_size=1,
                enable_prefill_cp=True,
                attn_cp_size=4,
                cp_strategy=None,
                moe_dense_tp_size=None,
            ),
            make_hf_config(),
        )
        self.assertEqual(resolved_cp["cp_strategy"], "interleave")
        self.assertEqual(resolved_cp["attn_cp_size"], 4)

        # Explicit --cp-strategy zigzag is still rejected.
        with self.assertRaises(ValueError):
            resolve_and_validate(
                make_server_args(
                    tp_size=8,
                    attn_dp_size=1,
                    ep_size=1,
                    enable_prefill_cp=True,
                    attn_cp_size=8,
                    cp_strategy="zigzag",
                    moe_dense_tp_size=None,
                ),
                make_hf_config(),
            )

        # Real ServerArgs publish gate accepts every newly declared model-override field.
        real_cp = ServerArgs(
            model_path="dummy",
            tp_size=8,
            enable_prefill_cp=True,
            kv_cache_dtype="auto",
        )
        real_dp = ServerArgs(
            model_path="dummy",
            tp_size=8,
            attn_dp_size=8,
            ep_size=8,
            moe_a2a_backend="megamoe",
            kv_cache_dtype="auto",
        )
        with override_platform(
            is_cuda=True, is_npu=False, is_xpu=False, is_hip=False, is_sm100=True
        ):
            for sa in (real_cp, real_dp):
                decls = collect_model_override_declarations(
                    "GlmLoopForConditionalGeneration", sa, make_hf_config()
                )
                validate_declarations(sa, decls)

    def test_eagle_defaults_pd_cp_transfer_and_decode_cg_alignment(self):
        from sglang.srt.environ import envs

        # MegaMoE DP-attention EAGLE -> 5/1/6; dense TP EAGLE -> 3/1/4.
        for label, extra, expected in (
            (
                "megamoe_dp",
                dict(
                    attn_dp_size=8,
                    moe_a2a_backend="megamoe",
                    speculative_algorithm="EAGLE",
                ),
                (5, 1, 6),
            ),
            (
                "dense_tp_nextn",
                dict(
                    attn_dp_size=1,
                    moe_a2a_backend="none",
                    speculative_algorithm="nextn",
                ),
                (3, 1, 4),
            ),
            (
                "partial_steps",
                dict(
                    attn_dp_size=8,
                    moe_a2a_backend="megamoe",
                    speculative_algorithm="EAGLE",
                    speculative_num_steps=4,
                ),
                (4, 1, 5),
            ),
            (
                "explicit_override",
                dict(
                    attn_dp_size=8,
                    moe_a2a_backend="megamoe",
                    speculative_algorithm="EAGLE",
                    speculative_num_steps=3,
                    speculative_eagle_topk=1,
                    speculative_num_draft_tokens=4,
                ),
                (3, 1, 4),
            ),
        ):
            with self.subTest(spec=label):
                args = make_server_args(
                    **{
                        "speculative_eagle_topk": None,
                        "speculative_num_steps": None,
                        "speculative_num_draft_tokens": None,
                        "speculative_adaptive": False,
                        **extra,
                    }
                )
                apply_glm_loop_defaults(args, make_hf_config())
                self.assertEqual(
                    (
                        resolution_result(args, "speculative_num_steps"),
                        resolution_result(args, "speculative_eagle_topk"),
                        resolution_result(args, "speculative_num_draft_tokens"),
                    ),
                    expected,
                )

        # Explicit invalid topk=2 is preserved so validate_glm_loop_server_args rejects it.
        bad_spec = make_server_args(
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=2,
            speculative_num_steps=None,
            speculative_num_draft_tokens=None,
        )
        apply_glm_loop_defaults(bad_spec, make_hf_config())
        with self.assertRaises(ValueError):
            validate_glm_loop_server_args(bad_spec, make_hf_config())

        # PD prefill CP and PD decode symmetrically auto-enable
        # SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER unless explicitly set=0.
        with envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.override(False):
            envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.clear()
            apply_glm_loop_defaults(
                make_server_args(
                    disaggregation_mode="prefill", enable_prefill_cp=False
                ),
                make_hf_config(),
            )
            self.assertFalse(envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.get())

            for mode_kwargs in (
                dict(disaggregation_mode="prefill", enable_prefill_cp=True),
                dict(disaggregation_mode="decode", enable_prefill_cp=False),
            ):
                with self.subTest(pd_all_cp=mode_kwargs):
                    envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.clear()
                    apply_glm_loop_defaults(
                        make_server_args(**mode_kwargs),
                        make_hf_config(),
                    )
                    self.assertTrue(
                        envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.get()
                    )

                    envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.set(0)
                    apply_glm_loop_defaults(
                        make_server_args(**mode_kwargs),
                        make_hf_config(),
                    )
                    self.assertFalse(
                        envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.get()
                    )

        # Decode CG floor alignment: DP ceil, PP ceil, 512 cap, and explicit lock respect.
        for label, extra, expected_max_bs in (
            (
                "dp_ceil",
                dict(
                    max_running_requests=100,
                    attn_dp_size=8,
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(), Phase.DECODE, max_bs=12
                    ),
                ),
                13,
            ),
            (
                "pp_ceil",
                dict(
                    max_running_requests=192,
                    pp_size=3,
                    pp_stage_tp_sizes=[2, 4, 2],
                    attn_dp_size=1,
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(), Phase.DECODE, max_bs=32
                    ),
                ),
                64,
            ),
            (
                "cap_512_raise",
                dict(
                    max_running_requests=2048,
                    attn_dp_size=1,
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(), Phase.DECODE, max_bs=128
                    ),
                ),
                512,
            ),
            (
                "preserve_higher_current_bs",
                dict(
                    max_running_requests=2048,
                    attn_dp_size=1,
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(), Phase.DECODE, max_bs=2048
                    ),
                ),
                2048,
            ),
            (
                "explicit_locked",
                dict(
                    max_running_requests=768,
                    attn_dp_size=8,
                    _cuda_graph_config_locked={(Phase.DECODE, "max_bs")},
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(), Phase.DECODE, max_bs=64
                    ),
                ),
                64,
            ),
        ):
            with self.subTest(decode_cg=label):
                args = make_server_args(
                    device="cuda",
                    disable_cuda_graph_padding=False,
                    speculative_algorithm="EAGLE",
                    **extra,
                )
                apply_glm_loop_defaults(args, make_hf_config())
                cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(cg.decode.max_bs, expected_max_bs)

        for label, extra, expected_prefill_max_bs in (
            (
                "pcp_default_16k",
                dict(
                    enable_prefill_cp=True,
                    chunked_prefill_size=16384,
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(),
                        Phase.PREFILL,
                        backend=Backend.DISABLED,
                        max_bs=8192,
                    ),
                ),
                16384,
            ),
            (
                "pcp_cap_32k",
                dict(
                    enable_prefill_cp=True,
                    chunked_prefill_size=65536,
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(),
                        Phase.PREFILL,
                        backend=Backend.DISABLED,
                        max_bs=8192,
                    ),
                ),
                32768,
            ),
            (
                "dp_divides_chunk",
                dict(
                    attn_dp_size=8,
                    chunked_prefill_size=65536,
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(),
                        Phase.PREFILL,
                        backend=Backend.BREAKABLE,
                        max_bs=8192,
                    ),
                ),
                8192,
            ),
            (
                "pp_disabled_noop",
                dict(
                    pp_size=3,
                    pp_stage_tp_sizes=[2, 4, 2],
                    enable_prefill_cp=True,
                    chunked_prefill_size=16384,
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(),
                        Phase.PREFILL,
                        backend=Backend.DISABLED,
                        max_bs=8192,
                    ),
                ),
                8192,
            ),
            (
                "pp_optin_breakable_16k",
                dict(
                    pp_size=3,
                    pp_stage_tp_sizes=[2, 4, 2],
                    enable_prefill_cp=True,
                    chunked_prefill_size=16384,
                    _cuda_graph_config_locked={(Phase.PREFILL, "backend")},
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(),
                        Phase.PREFILL,
                        backend=Backend.BREAKABLE,
                        max_bs=8192,
                    ),
                ),
                16384,
            ),
            (
                "explicit_locked_max_bs",
                dict(
                    enable_prefill_cp=True,
                    chunked_prefill_size=16384,
                    _cuda_graph_config_locked={(Phase.PREFILL, "max_bs")},
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(),
                        Phase.PREFILL,
                        backend=Backend.BREAKABLE,
                        max_bs=8192,
                    ),
                ),
                8192,
            ),
            (
                "decode_disagg_noop",
                dict(
                    disaggregation_mode="decode",
                    chunked_prefill_size=16384,
                    cuda_graph_config=with_phase(
                        default_cuda_graph_config(),
                        Phase.PREFILL,
                        backend=Backend.BREAKABLE,
                        max_bs=8192,
                    ),
                ),
                8192,
            ),
        ):
            with self.subTest(prefill_cg=label):
                args = make_server_args(
                    device="cuda",
                    disable_cuda_graph_padding=False,
                    speculative_algorithm="EAGLE",
                    **extra,
                )
                apply_glm_loop_defaults(args, make_hf_config())
                cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(cg.prefill.max_bs, expected_prefill_max_bs)

        with self.subTest(prefill_cg="deepep_aligns_buckets_mod8"):
            args = make_server_args(
                device="cuda",
                disable_cuda_graph_padding=False,
                moe_a2a_backend="deepep",
                chunked_prefill_size=16384,
                cuda_graph_config=with_phase(
                    default_cuda_graph_config(),
                    Phase.PREFILL,
                    backend=Backend.BREAKABLE,
                    max_bs=2048,
                ),
            )
            apply_glm_loop_defaults(args, make_hf_config())
            cg = resolution_result(args, "cuda_graph_config")
            self.assertEqual(cg.prefill.max_bs, 16384)
            self.assertTrue(all(b % 8 == 0 for b in cg.prefill.bs))


if __name__ == "__main__":
    unittest.main()
