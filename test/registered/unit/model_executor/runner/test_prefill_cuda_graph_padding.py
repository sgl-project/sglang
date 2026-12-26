import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as runner_module
from sglang.srt.layers import dp_attention
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.dp_attention import note_rank_barrier_in_prefill_graph
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.layers.quantization import fp4_utils
from sglang.srt.layers.quantization.fp4_utils import Fp4GemmRunnerBackend
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.modelopt_quant import (
    GDN_FP8_PREFILL_MAX_TOKENS,
    ModelOptFp4LinearMethod,
    ModelOptFp8Config,
    ModelOptFp8LinearMethod,
    enable_gdn_fp8_prefill,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.managers.scheduler_components.dp_attn import (
    _local_prefill_cuda_graph_vote,
)
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
    _gdn_prefill_padding_max_tokens,
    configure_gdn_prefill_model,
)
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_parallel,
    override_platform,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")
register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")


class TestPrefillCudaGraphPadding(CustomTestCase):
    def _make_runner(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = False
        runner.enable_lora = False
        runner._capture_chunked_prefix = False
        runner.prefill_backend_name = Backend.TC_PIECEWISE
        runner.prefer_eager_mixed_prefill = False
        runner.capture_hidden_mode = CaptureHiddenMode.NULL
        runner.capture_num_tokens = [4, 16]
        runner.max_context_size = None
        runner.max_seq_len = None
        runner.max_num_tokens = 16
        return runner

    def _make_forward_batch(self, num_tokens, mode=ForwardMode.EXTEND):
        return SimpleNamespace(
            batch_size=1,
            input_embeds=None,
            replace_embeds=None,
            mm_inputs=None,
            contains_mm_inputs=lambda: False,
            forward_mode=mode,
            global_forward_mode=None,
            _original_forward_mode=None,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            global_num_tokens_cpu=None,
            return_logprob=False,
            input_ids=list(range(num_tokens)),
            extend_prefix_lens_cpu=[0],
            seq_lens_cpu=torch.tensor([num_tokens], dtype=torch.int64),
            seq_lens=torch.tensor([num_tokens], dtype=torch.int64),
            bidir_blocks=None,
        )

    def test_rejects_more_than_two_x_token_padding(self):
        runner = self._make_runner()

        self.assertFalse(runner.can_run_graph(self._make_forward_batch(5)))

    def test_accepts_two_x_token_padding(self):
        runner = self._make_runner()

        self.assertTrue(runner.can_run_graph(self._make_forward_batch(8)))

    def test_padding_below_first_bucket_still_honors_gdn_safety(self):
        runner = self._make_runner()
        batch = self._make_forward_batch(1)
        # The waste bound does not apply below the first bucket. The captured
        # shape must still fit the actual GDN kernels used by that bucket.
        for limit, expected in ((None, True), (0, False), (3, False), (4, True)):
            with self.subTest(limit=limit):
                runner._prefill_padding_max_tokens = limit
                self.assertEqual(runner.can_run_graph(batch), expected)

    def test_mixed_batch_uses_scoped_runner_policy(self):
        runner = self._make_runner()
        batch = self._make_forward_batch(8, mode=ForwardMode.MIXED)

        self.assertTrue(runner.can_run_graph(batch))
        runner.prefer_eager_mixed_prefill = True
        self.assertFalse(runner.can_run_graph(batch))

    @contextmanager
    def _megamoe_no_prefill_cp(self):
        with (
            mock.patch.object(
                forward_batch_info,
                "get_flags",
                return_value=SimpleNamespace(
                    dp=SimpleNamespace(prefill_graph_has_dp_gather=False)
                ),
            ),
            mock.patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=MoeA2ABackend.MEGAMOE,
            ),
            mock.patch(
                "sglang.srt.layers.attention.dsa.utils.is_dsa_enable_prefill_cp",
                return_value=False,
            ),
            mock.patch(
                "sglang.srt.layers.cp.utils.is_mla_cp_enabled",
                return_value=False,
            ),
            mock.patch.object(dp_attention, "_is_hip", False),
            mock.patch.object(dp_attention, "_is_gfx1250", False),
        ):
            yield

    def test_megamoe_idle_rank_replays_after_rank_barrier_capture(self):
        """An idle DP rank must not force every rank eager once the graphs hold
        rank-barrier breaks; those breaks capture only on steps every rank reaches."""
        runner = self._make_runner()
        with (
            self._megamoe_no_prefill_cp(),
            get_flags().dp.override(
                capturing_prefill_graph=True,
                prefill_graph_shape_has_rank_barrier=False,
            ),
        ):
            note_rank_barrier_in_prefill_graph()
            self.assertFalse(
                runner._has_inactive_dp_rank(
                    SimpleNamespace(global_num_tokens_cpu=[8, 0])
                )
            )

    def test_rejects_context_above_fixed_maximum(self):
        runner = self._make_runner()
        runner.max_context_size = 700

        much_shorter = self._make_forward_batch(4)
        much_shorter.seq_lens_cpu.fill_(200)
        self.assertTrue(runner.can_run_graph(much_shorter))

        uncovered = self._make_forward_batch(4)
        uncovered.seq_lens_cpu.fill_(701)
        self.assertFalse(runner.can_run_graph(uncovered))

    def test_sequence_bound_votes_eager_for_active_and_idle_dp_ranks(self):
        runner = self._make_runner()
        runner.prefill_backend_name = Backend.BREAKABLE
        runner.max_seq_len = 16384
        for context_len, expected in ((16384, True), (17000, False)):
            with self.subTest(context_len=context_len):
                active = self._make_forward_batch(4)
                active.seq_lens_cpu.fill_(context_len)
                schedule_batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=lambda: 1,
                    extend_num_tokens=4,
                    input_embeds=None,
                    replace_embeds=None,
                    prefix_lens=[context_len - 4],
                    return_logprob=False,
                    multimodal_inputs=None,
                    seq_lens_cpu=active.seq_lens_cpu,
                    reqs=[],
                    has_bidir_reqs=False,
                )
                votes = [
                    _local_prefill_cuda_graph_vote(
                        local_batch=batch,
                        num_tokens=4,
                        prefill_graph_runner=runner,
                        coordinated_prefill=True,
                        breakable_prefill=True,
                        spec_algorithm=None,
                        model_config=None,
                    )
                    for batch in (schedule_batch, None)
                ]
                self.assertEqual(votes, [expected, True])
                # The padded idle request fits; it must still honor the vote.
                idle = self._make_forward_batch(4)
                for batch in (active, idle):
                    batch.global_num_tokens_cpu = [4, 4]
                    batch.can_run_dp_prefill_cuda_graph = all(votes)
                    self.assertEqual(runner.can_run_graph(batch), expected)

    def test_context_and_sequence_bounds_both_apply(self):
        runner = self._make_runner()
        for context_limit, sequence_limit in ((700, 900), (900, 700)):
            with self.subTest(context=context_limit, sequence=sequence_limit):
                runner.max_context_size = context_limit
                runner.max_seq_len = sequence_limit
                batch = self._make_forward_batch(4)
                batch.seq_lens_cpu.fill_(700)
                self.assertTrue(runner.can_run_graph(batch))
                batch.seq_lens_cpu.fill_(701)
                self.assertFalse(runner.can_run_graph(batch))

    @contextmanager
    def _gdn_platform(
        self,
        *,
        is_cuda=True,
        is_sm100=True,
        is_sm120=False,
        device_capability=None,
        sequence_parallel=False,
    ):
        if device_capability is None:
            if is_sm100:
                device_capability = (10, 0)
            elif is_sm120:
                device_capability = (12, 0)
            elif is_cuda:
                device_capability = (9, 0)
            else:
                device_capability = (None, None)
        with (
            get_context().override_server_args(enable_deterministic_inference=False),
            mock.patch.object(runner_module, "is_cuda", return_value=is_cuda),
            override_platform(
                is_cuda=is_cuda,
                is_sm100=is_sm100,
                is_sm120=is_sm120,
                device_capability=device_capability,
            ),
            get_flags().sp.override(enabled=sequence_parallel),
            get_parallel().override(tp_size=1, pp_size=1),
        ):
            yield

    def _make_projection(
        self,
        method_cls=ModelOptFp8LinearMethod,
        linear_cls=LinearBase,
    ):
        # Inspect real post-load module/method types without allocating GPU
        # weights or running distributed model initialization in CPU policy tests.
        projection = linear_cls.__new__(linear_cls)
        torch.nn.Module.__init__(projection)
        projection.quant_method = method_cls.__new__(method_cls)
        projection.quant_method.use_marlin = False
        projection.quant_method.use_sm120_fp8 = False
        projection.quant_method.quant_mode = "w4a4"
        projection.use_flashinfer_bmm = True
        projection.input_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        projection.params_dtype = torch.bfloat16
        weight_dtype = {
            ModelOptFp8LinearMethod: torch.float8_e4m3fn,
            ModelOptFp4LinearMethod: torch.uint8,
        }.get(method_cls, torch.bfloat16)
        projection.weight = torch.nn.Parameter(
            torch.empty(8, 8, dtype=weight_dtype), requires_grad=False
        )
        projection.bias = None
        projection.gather_output = False
        return projection

    def _make_gdn_policy_runner(self, method_cls=ModelOptFp8LinearMethod, gdn_cls=None):
        if gdn_cls is None:
            from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

            gdn_cls = Qwen3_5GatedDeltaNet
        gdn = gdn_cls.__new__(gdn_cls)
        torch.nn.Module.__init__(gdn)
        gdn.in_proj_qkvz = self._make_projection(method_cls, MergedColumnParallelLinear)
        gdn.in_proj_ba = self._make_projection(
            UnquantizedLinearMethod, MergedColumnParallelLinear
        )
        gdn.out_proj = self._make_projection(method_cls, RowParallelLinear)
        # Both remain BF16 in otherwise quantized checkpoints: conv1d consumes
        # weights directly, and in_proj_ba uses the row-invariant prefill helper.
        gdn.conv1d = self._make_projection(
            UnquantizedLinearMethod, ColumnParallelLinear
        )
        gdn._fused_in_proj_weight = None
        gdn.num_v_heads, gdn.head_v_dim, gdn.attn_tp_size = 48, 128, 1
        layer = torch.nn.Module()
        layer.linear_attn = gdn
        layer.self_attn = torch.nn.Module()
        layer.self_attn.qkv_proj = self._make_projection(method_cls)
        layer.self_attn.o_proj = self._make_projection(method_cls)
        layer.mlp = torch.nn.Module()
        layer.mlp.gate_up_proj = self._make_projection(method_cls)
        layer.mlp.down_proj = self._make_projection(method_cls)
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([layer])
        backend = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
        backend.linear_attn_backend = GDNAttnBackend.__new__(GDNAttnBackend)
        return SimpleNamespace(
            attn_backend=backend,
            model=model,
            model_config=SimpleNamespace(quantization="modelopt_mixed"),
        )

    def _assert_gdn_bucket_policy(self, model_runner, *, exact):
        expected_limit = 0 if exact else None
        self.assertEqual(_gdn_prefill_padding_max_tokens(model_runner), expected_limit)
        if isinstance(getattr(model_runner, "model", None), torch.nn.Module):
            configure_gdn_prefill_model(
                model_runner.model, attn_backend=model_runner.attn_backend
            )
        runner = self._make_runner()
        runner.prefill_backend_name = Backend.BREAKABLE
        runner.capture_num_tokens = [16, 20]
        runner.max_num_tokens = 20
        runner._prefill_padding_max_tokens = _gdn_prefill_padding_max_tokens(
            model_runner
        )
        # Exercise admission of a real EXTEND shape, not just the stored flag.
        self.assertEqual(runner.can_run_graph(self._make_forward_batch(17)), not exact)
        for num_tokens in (16, 20):
            self.assertTrue(runner.can_run_graph(self._make_forward_batch(num_tokens)))

    def test_effective_fp8_methods_allow_padding_independent_of_checkpoint_label(self):
        model_runner = self._make_gdn_policy_runner()
        for quantization in (None, "modelopt_fp4", "modelopt_mixed", "fp8"):
            for mixed_chunk in (False, True):
                with (
                    self.subTest(quantization=quantization, mixed_chunk=mixed_chunk),
                    self._gdn_platform(),
                    get_context().override_server_args(enable_mixed_chunk=mixed_chunk),
                ):
                    model_runner.model_config.quantization = quantization
                    self._assert_gdn_bucket_policy(model_runner, exact=False)

    def test_bf16_in_each_remaining_projection_requires_exact_buckets(self):
        projection_paths = (
            "linear_attn.in_proj_qkvz",
            "linear_attn.out_proj",
            "self_attn.qkv_proj",
            "self_attn.o_proj",
            "mlp.gate_up_proj",
            "mlp.down_proj",
        )
        for path in projection_paths:
            for mixed_chunk in (False, True):
                with (
                    self.subTest(projection=path, mixed_chunk=mixed_chunk),
                    self._gdn_platform(),
                    get_context().override_server_args(enable_mixed_chunk=mixed_chunk),
                ):
                    model_runner = self._make_gdn_policy_runner()
                    # Keep the FP4 checkpoint label while changing only the
                    # effective method of one loaded projection.
                    model_runner.model_config.quantization = "modelopt_fp4"
                    projection = model_runner.model.model.layers[0].get_submodule(path)
                    projection.quant_method = UnquantizedLinearMethod()
                    projection.weight = torch.nn.Parameter(
                        torch.empty_like(projection.weight, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    self._assert_gdn_bucket_policy(model_runner, exact=True)

    def test_effective_fp4_w4a4_flashinfer_allows_padding(self):
        for backend in (
            Fp4GemmRunnerBackend.FLASHINFER_CUDNN,
            Fp4GemmRunnerBackend.FLASHINFER_CUTLASS,
            Fp4GemmRunnerBackend.FLASHINFER_TRTLLM,
            Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL,
        ):
            with (
                self.subTest(backend=backend),
                self._gdn_platform(),
                mock.patch.object(fp4_utils, "FP4_GEMM_RUNNER_BACKEND", backend),
            ):
                model_runner = self._make_gdn_policy_runner(ModelOptFp4LinearMethod)
                model_runner.model_config.quantization = None
                self._assert_gdn_bucket_policy(model_runner, exact=False)

    def test_fp8_kernel_fallback_requires_exact_buckets(self):
        for use_marlin, use_flashinfer_bmm in ((True, True), (False, False)):
            with (
                self.subTest(
                    use_marlin=use_marlin, use_flashinfer_bmm=use_flashinfer_bmm
                ),
                self._gdn_platform(),
            ):
                model_runner = self._make_gdn_policy_runner()
                projection = model_runner.model.model.layers[0].linear_attn.out_proj
                projection.quant_method.use_marlin = use_marlin
                projection.use_flashinfer_bmm = use_flashinfer_bmm
                self._assert_gdn_bucket_policy(model_runner, exact=True)

    def test_fp4_kernel_fallback_requires_exact_buckets(self):
        for backend, quant_mode in (
            (Fp4GemmRunnerBackend.AUTO, "w4a4"),
            (Fp4GemmRunnerBackend.MARLIN, "w4a4"),
            (Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL, "w4a16"),
        ):
            with (
                self.subTest(backend=backend, quant_mode=quant_mode),
                self._gdn_platform(),
                mock.patch.object(fp4_utils, "FP4_GEMM_RUNNER_BACKEND", backend),
            ):
                model_runner = self._make_gdn_policy_runner(ModelOptFp4LinearMethod)
                projection = model_runner.model.model.layers[0].linear_attn.out_proj
                projection.quant_method.quant_mode = quant_mode
                self._assert_gdn_bucket_policy(model_runner, exact=True)

    def test_gdn_padding_policy_is_scoped_to_cuda_and_sm100(self):
        for is_cuda, is_sm100, exact in (
            (False, False, False),
            (True, False, True),
            (True, True, False),
        ):
            with (
                self.subTest(is_cuda=is_cuda, is_sm100=is_sm100),
                self._gdn_platform(is_cuda=is_cuda, is_sm100=is_sm100),
            ):
                model_runner = self._make_gdn_policy_runner()
                self._assert_gdn_bucket_policy(model_runner, exact=exact)

    def test_non_gdn_attention_keeps_padding(self):
        hybrid_non_gdn = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
        hybrid_non_gdn.linear_attn_backend = SimpleNamespace()
        for backend in (SimpleNamespace(), hybrid_non_gdn):
            with (
                self.subTest(backend=type(backend).__name__),
                self._gdn_platform(is_sm100=False),
            ):
                # Non-GDN models need neither a checkpoint label nor a loaded
                # GDN projection hierarchy to retain ordinary graph admission.
                self._assert_gdn_bucket_policy(
                    SimpleNamespace(attn_backend=backend), exact=False
                )

    def test_fp8_without_static_input_scale_or_with_bias_requires_exact_buckets(self):
        for fallback in ("dynamic_scale", "bias"):
            with self.subTest(fallback=fallback), self._gdn_platform():
                model_runner = self._make_gdn_policy_runner()
                projection = model_runner.model.model.layers[0].linear_attn.out_proj
                if fallback == "dynamic_scale":
                    projection.input_scale = None
                else:
                    projection.bias = torch.nn.Parameter(
                        torch.zeros(8, dtype=torch.bfloat16), requires_grad=False
                    )
                self._assert_gdn_bucket_policy(model_runner, exact=True)

    def test_quant_method_without_quantized_weights_requires_exact_buckets(self):
        for method_cls in (ModelOptFp8LinearMethod, ModelOptFp4LinearMethod):
            with (
                self.subTest(method=method_cls.__name__),
                self._gdn_platform(),
                mock.patch.object(
                    fp4_utils,
                    "FP4_GEMM_RUNNER_BACKEND",
                    Fp4GemmRunnerBackend.FLASHINFER_CUTLASS,
                ),
            ):
                model_runner = self._make_gdn_policy_runner(method_cls)
                projection = model_runner.model.model.layers[0].linear_attn.out_proj
                projection.weight = torch.nn.Parameter(
                    torch.empty(8, 8, dtype=torch.bfloat16), requires_grad=False
                )
                self._assert_gdn_bucket_policy(model_runner, exact=True)

    def test_ba_exemption_requires_the_actual_persistent_helper_path(self):
        class WrappedMergedLinear(MergedColumnParallelLinear):
            pass

        for fallback in (
            "wrapped_linear",
            "params_dtype",
            "weight_dtype",
            "bias",
            "gather_output",
            "sequence_parallel",
        ):
            with (
                self.subTest(fallback=fallback),
                self._gdn_platform(sequence_parallel=fallback == "sequence_parallel"),
            ):
                model_runner = self._make_gdn_policy_runner()
                gdn = model_runner.model.model.layers[0].linear_attn
                if fallback == "wrapped_linear":
                    gdn.in_proj_ba = self._make_projection(
                        UnquantizedLinearMethod, WrappedMergedLinear
                    )
                elif fallback == "params_dtype":
                    gdn.in_proj_ba.params_dtype = torch.float16
                elif fallback == "weight_dtype":
                    gdn.in_proj_ba.weight = torch.nn.Parameter(
                        torch.empty(8, 8, dtype=torch.float16), requires_grad=False
                    )
                elif fallback == "bias":
                    gdn.in_proj_ba.bias = torch.nn.Parameter(
                        torch.zeros(8, dtype=torch.bfloat16), requires_grad=False
                    )
                elif fallback == "gather_output":
                    gdn.in_proj_ba.gather_output = True
                self._assert_gdn_bucket_policy(model_runner, exact=True)

    def test_unknown_effective_projection_method_requires_exact_buckets(self):
        # Native FP8 has additional block/MX/Marlin/fallback dispatch branches;
        # its class alone does not certify the qualified ModelOpt BMM path.
        native_fp8 = Fp8LinearMethod.__new__(Fp8LinearMethod)
        for method in (None, object(), native_fp8):
            with self.subTest(method=type(method).__name__), self._gdn_platform():
                model_runner = self._make_gdn_policy_runner()
                projection = model_runner.model.model.layers[0].mlp.down_proj
                projection.quant_method = method
                self._assert_gdn_bucket_policy(model_runner, exact=True)

    def test_remaining_decoder_layers_are_inspected(self):
        with self._gdn_platform():
            model_runner = self._make_gdn_policy_runner()
            later_layer = self._make_gdn_policy_runner().model.model.layers[0]
            later_layer.mlp.down_proj = self._make_projection(UnquantizedLinearMethod)
            model_runner.model.model.layers.append(later_layer)
            self._assert_gdn_bucket_policy(model_runner, exact=True)

    def test_only_language_transformer_projections_affect_padding(self):
        with self._gdn_platform():
            model_runner = self._make_gdn_policy_runner()
            model_runner.model.lm_head = self._make_projection(UnquantizedLinearMethod)
            wrapper = torch.nn.Module()
            wrapper.language_model = model_runner.model
            wrapper.visual = self._make_projection(UnquantizedLinearMethod)
            model_runner.model = wrapper
            self._assert_gdn_bucket_policy(model_runner, exact=False)

    def test_gdn_backend_without_recognized_gdn_module_requires_exact_buckets(self):
        with self._gdn_platform():
            model_runner = self._make_gdn_policy_runner()
            layer = model_runner.model.model.layers[0]
            layer.linear_attn = torch.nn.Module()
            layer.linear_attn.in_proj_qkvz = self._make_projection()
            self._assert_gdn_bucket_policy(model_runner, exact=True)

    def test_qwen_next_and_direct_gdn_backend_allow_safe_padding(self):
        from sglang.srt.models.qwen3_next import Qwen3GatedDeltaNet

        with self._gdn_platform():
            model_runner = self._make_gdn_policy_runner(gdn_cls=Qwen3GatedDeltaNet)
            model_runner.attn_backend = GDNAttnBackend.__new__(GDNAttnBackend)
            self._assert_gdn_bucket_policy(model_runner, exact=False)

    def test_sm120_fixed_projection_limit_is_checked_at_the_capture_bucket(self):
        with self._gdn_platform(is_sm100=False, is_sm120=True):
            model_runner = self._make_gdn_policy_runner()
            for projection in model_runner.model.model.modules():
                if isinstance(projection, LinearBase) and (
                    type(projection.quant_method) is ModelOptFp8LinearMethod
                ):
                    projection.quant_method._gdn_prefill_config = (64, 128, 64)
                    projection.quant_method.use_sm120_fp8 = True
            limit = _gdn_prefill_padding_max_tokens(model_runner)
            self.assertEqual(limit, GDN_FP8_PREFILL_MAX_TOKENS)
            runner = self._make_runner()
            runner.prefill_backend_name = Backend.BREAKABLE
            runner.capture_num_tokens = [128, 256, 512]
            runner.max_num_tokens = 512
            runner._prefill_padding_max_tokens = limit
            for tokens, expected in (
                (193, True),
                (256, True),
                (257, False),
                (512, True),
            ):
                with self.subTest(tokens=tokens):
                    self.assertEqual(
                        runner.can_run_graph(self._make_forward_batch(tokens)), expected
                    )
            # The effective kernel at the captured M matters: a valid 193-row
            # kernel cannot replay a 384-row graph that selected cuBLAS, even
            # though the padding ratio still fits the ordinary 2x limit.
            runner.capture_num_tokens = [128, 384]
            runner.max_num_tokens = 384
            self.assertFalse(runner.can_run_graph(self._make_forward_batch(193)))

    def test_dp_gathered_counts_checked_against_common_replay_bucket(self):
        with (
            mock.patch.object(
                forward_batch_info,
                "prefill_graph_tolerates_sum_len",
                return_value=False,
            ),
            mock.patch.object(
                runner_module,
                "prefill_graph_tolerates_sum_len",
                return_value=False,
            ),
        ):
            runner = self._make_runner()
            runner.prefill_backend_name = Backend.BREAKABLE
            runner.capture_num_tokens = [128, 256, 512]
            runner.max_num_tokens = 512
            runner._prefill_padding_max_tokens = GDN_FP8_PREFILL_MAX_TOKENS
            # Rank 0 (193 -> local 256 <= 256) and Rank 1 (exact 512) both pass
            # local checks, but the shared 512 bucket exceeds the 256 ceiling.
            self.assertTrue(runner.can_run_graph(self._make_forward_batch(193)))
            self.assertTrue(runner.can_run_graph(self._make_forward_batch(512)))
            self.assertFalse(runner.can_replay_dp_tokens([193, 512]))
            self.assertTrue(runner.can_replay_dp_tokens([193, 256]))
            self.assertFalse(runner.can_replay_dp_padding([193, 256], 512))
            self.assertTrue(runner.can_replay_dp_tokens([512, 512]))

            dp_batch = self._make_forward_batch(193)
            dp_batch.global_num_tokens_cpu = [193, 512]
            dp_batch.can_run_dp_prefill_cuda_graph = True
            self.assertFalse(runner.can_run_graph(dp_batch))

            runner._prefill_padding_max_tokens = 0
            self.assertFalse(runner.can_replay_dp_tokens([128, 256]))
            self.assertTrue(runner.can_replay_dp_tokens([256, 256]))

    def _run_prepare_mlp_sync_extend(
        self,
        runner,
        *,
        local_tokens: int,
        global_counts: list[int],
        raw_prefill_bs: list[int],
        attn_tp_size: int = 1,
        moe_a2a_backend: MoeA2ABackend = MoeA2ABackend.NONE,
    ):
        batch = forward_batch_info.ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(local_tokens, dtype=torch.int64),
            req_pool_indices=torch.zeros(1, dtype=torch.int64),
            seq_lens=torch.tensor([local_tokens], dtype=torch.int32),
            orig_seq_lens=torch.tensor([local_tokens], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([local_tokens], dtype=torch.int32),
            out_cache_loc=torch.arange(local_tokens, dtype=torch.int64),
            seq_lens_sum=local_tokens,
            positions=torch.arange(local_tokens, dtype=torch.int64),
            extend_seq_lens=torch.tensor([local_tokens], dtype=torch.int32),
            extend_prefix_lens=torch.zeros(1, dtype=torch.int64),
            extend_seq_lens_cpu=[local_tokens],
            extend_prefix_lens_cpu=[0],
            extend_logprob_start_lens_cpu=[0],
            is_extend_in_batch=True,
            can_run_dp_prefill_cuda_graph=True,
            original_global_num_tokens_cpu=list(global_counts),
            global_num_tokens_cpu=list(global_counts),
            global_num_tokens_for_logprob_cpu=[1] * len(global_counts),
            global_num_tokens_gpu=torch.zeros(len(global_counts), dtype=torch.int64),
            global_num_token_non_padded=torch.tensor(local_tokens, dtype=torch.int32),
            global_num_token_non_padded_cpu=local_tokens,
        )
        model_runner = SimpleNamespace(
            model_config=SimpleNamespace(),
            is_draft_worker=False,
            prefill_cuda_graph_runner=runner,
            attn_tp_sequence_sharded=lambda n: False,
            attn_backend=SimpleNamespace(
                get_cpu_graph_seq_len_fill_value=lambda: 0,
                get_cuda_graph_seq_len_fill_value=lambda: 0,
                late_layer_num_tokens=lambda fb: None,
            ),
        )
        parallel = SimpleNamespace(
            attn_tp_size=attn_tp_size,
            attn_dp_size=2,
            attn_dp_rank=0,
            num_dp_ranks=2,
            attn_dp_enabled=True,
            tp_size=2 * attn_tp_size,
            tp_rank=0,
            ep_join_rank_offset=0,
        )
        with (
            mock.patch.object(
                forward_batch_info,
                "get_flags",
                return_value=SimpleNamespace(
                    dp=SimpleNamespace(
                        prefill_graph_has_dp_gather=True,
                        max_len_with_idle=False,
                    )
                ),
            ),
            mock.patch.object(
                forward_batch_info,
                "get_exec",
                return_value=SimpleNamespace(
                    graph=SimpleNamespace(
                        cuda_graph_config=SimpleNamespace(
                            prefill=SimpleNamespace(bs=list(raw_prefill_bs))
                        )
                    )
                ),
            ),
            mock.patch.object(
                forward_batch_info, "get_parallel", return_value=parallel
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.get_parallel", return_value=parallel
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.get_flags",
                return_value=SimpleNamespace(
                    dp=SimpleNamespace(
                        use_world_group_for_gather=False,
                        joiner_skip_all_gather=False,
                        scoped_gather_slot=None,
                        max_len_with_idle=False,
                    )
                ),
            ),
            mock.patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=moe_a2a_backend,
            ),
            mock.patch.object(
                forward_batch_info, "_kernel_writes_metadata", return_value=False
            ),
            mock.patch.object(
                forward_batch_info, "is_pin_memory_available", return_value=False
            ),
            mock.patch.object(
                forward_batch_info, "_dspark_fixed_block_alignment", return_value=None
            ),
            mock.patch.object(
                forward_batch_info,
                "_elastic_should_preserve_local_token_counts",
                return_value=False,
            ),
            mock.patch.object(forward_batch_info, "mambaish_config", return_value=None),
            mock.patch.object(
                forward_batch_info, "set_dp_buffer_len_from_batch", lambda fb: None
            ),
            mock.patch.object(
                forward_batch_info, "set_is_extend_in_batch", lambda flag: None
            ),
            mock.patch(
                "sglang.srt.batch_overlap.two_batch_overlap.TboForwardBatchPreparer.prepare",
                lambda **kwargs: None,
            ),
            mock.patch.object(
                forward_batch_info,
                "prefill_graph_tolerates_sum_len",
                return_value=False,
            ),
            mock.patch.object(
                runner_module,
                "prefill_graph_tolerates_sum_len",
                return_value=False,
            ),
        ):
            batch.prepare_mlp_sync_batch(model_runner)
            can_run = runner.can_run_graph(batch)
        return batch, can_run

    def test_dp_padding_uses_aligned_runner_capture_buckets(self):
        runner = self._make_runner()
        runner.prefill_backend_name = Backend.BREAKABLE
        runner.capture_num_tokens = [4, 8]
        runner.max_num_tokens = 8
        runner._prefill_padding_max_tokens = 0

        with mock.patch.object(
            runner, "can_replay_dp_tokens", wraps=runner.can_replay_dp_tokens
        ) as spy_dp_tokens:
            batch, can_run = self._run_prepare_mlp_sync_extend(
                runner,
                local_tokens=4,
                global_counts=[4, 4],
                raw_prefill_bs=[3, 8],
                attn_tp_size=2,
            )
        self.assertTrue(batch.can_run_dp_prefill_cuda_graph)
        self.assertEqual(batch.global_num_tokens_padded_cpu, [4, 4])
        self.assertTrue(can_run)
        spy_dp_tokens.assert_not_called()

    def test_dp_decode_skips_prefill_runner_lookup(self):
        class _DecodeOnlyRunner:
            model_config = SimpleNamespace()
            is_draft_worker = False
            attn_tp_sequence_sharded = staticmethod(lambda n: False)
            attn_backend = SimpleNamespace(
                get_cpu_graph_seq_len_fill_value=lambda: 0,
                get_cuda_graph_seq_len_fill_value=lambda: 0,
            )

            @property
            def prefill_cuda_graph_runner(self):
                raise AssertionError("decode step must not query prefill runner")

        batch = forward_batch_info.ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
            input_ids=torch.arange(2, dtype=torch.int64),
            req_pool_indices=torch.zeros(2, dtype=torch.int64),
            seq_lens=torch.ones(2, dtype=torch.int32),
            orig_seq_lens=torch.ones(2, dtype=torch.int32),
            seq_lens_cpu=torch.ones(2, dtype=torch.int32),
            out_cache_loc=torch.arange(2, dtype=torch.int64),
            seq_lens_sum=2,
            positions=torch.arange(2, dtype=torch.int64),
            is_extend_in_batch=False,
            can_run_dp_prefill_cuda_graph=False,
            original_global_num_tokens_cpu=[2, 2],
            global_num_tokens_cpu=[2, 2],
            global_num_tokens_for_logprob_cpu=[1, 1],
            global_num_tokens_gpu=torch.zeros(2, dtype=torch.int64),
            global_num_token_non_padded=torch.tensor(2, dtype=torch.int32),
            global_num_token_non_padded_cpu=2,
        )
        parallel = SimpleNamespace(
            attn_tp_size=1,
            attn_dp_size=2,
            attn_dp_rank=0,
            num_dp_ranks=2,
            attn_dp_enabled=True,
            tp_size=2,
            tp_rank=0,
            ep_join_rank_offset=0,
        )
        with (
            mock.patch.object(
                forward_batch_info,
                "get_exec",
                side_effect=AssertionError("decode step must not query prefill config"),
            ),
            mock.patch.object(
                forward_batch_info, "get_parallel", return_value=parallel
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.get_parallel", return_value=parallel
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.get_flags",
                return_value=SimpleNamespace(
                    dp=SimpleNamespace(
                        use_world_group_for_gather=False,
                        joiner_skip_all_gather=False,
                        scoped_gather_slot=None,
                        max_len_with_idle=False,
                    )
                ),
            ),
            mock.patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=MoeA2ABackend.NONE,
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention._decode_sum_len_fits_custom_all_reduce",
                return_value=False,
            ),
            mock.patch.object(
                forward_batch_info, "_kernel_writes_metadata", return_value=False
            ),
            mock.patch.object(
                forward_batch_info, "is_pin_memory_available", return_value=False
            ),
            mock.patch.object(
                forward_batch_info, "_dspark_fixed_block_alignment", return_value=None
            ),
            mock.patch.object(
                forward_batch_info,
                "_elastic_should_preserve_local_token_counts",
                return_value=False,
            ),
            mock.patch.object(forward_batch_info, "mambaish_config", return_value=None),
            mock.patch.object(
                forward_batch_info, "_dp_tp_moe_skips_pad_rows", return_value=False
            ),
            mock.patch.object(
                forward_batch_info, "set_dp_buffer_len_from_batch", lambda fb: None
            ),
            mock.patch.object(
                forward_batch_info, "set_is_extend_in_batch", lambda flag: None
            ),
            mock.patch(
                "sglang.srt.batch_overlap.two_batch_overlap.TboForwardBatchPreparer.prepare",
                lambda **kwargs: None,
            ),
        ):
            batch.prepare_mlp_sync_batch(_DecodeOnlyRunner())
        self.assertFalse(batch._dp_prefill_padding_checked)

    def test_kda_dp_local_and_shared_counts_checked_once_at_padding(self):
        runner = self._make_runner()
        runner.prefill_backend_name = Backend.BREAKABLE
        runner.capture_num_tokens = [8, 16]
        runner.max_num_tokens = 16
        route_calls = []
        boundary = 10

        def route_matches(batch_size, num_tokens, bucket_tokens):
            route_calls.append((batch_size, num_tokens, bucket_tokens))
            if num_tokens == 0:
                return True
            return not (num_tokens < boundary <= bucket_tokens)

        runner._backend_prefill_graph_replay_matches_eager = route_matches

        self.assertTrue(runner.can_replay_dp_tokens([8, 16]))
        self.assertEqual(route_calls, [])

        for tokens in (8, 16):
            route_calls.clear()
            batch, can_run = self._run_prepare_mlp_sync_extend(
                runner,
                local_tokens=tokens,
                global_counts=[tokens],
                raw_prefill_bs=[8, 16],
                moe_a2a_backend=MoeA2ABackend.DEEPEP,
            )
            self.assertTrue(batch.can_run_dp_prefill_cuda_graph)
            self.assertTrue(can_run)
            self.assertEqual(
                route_calls, [(None, tokens, tokens), (1, tokens, tokens)]
            )

        route_calls.clear()
        batch, can_run = self._run_prepare_mlp_sync_extend(
            runner,
            local_tokens=8,
            global_counts=[8, 16],
            raw_prefill_bs=[8, 16],
        )
        self.assertFalse(batch.can_run_dp_prefill_cuda_graph)
        self.assertFalse(can_run)
        self.assertEqual(route_calls, [(None, 8, 16)])

        boundary = 20
        route_calls.clear()
        batch, can_run = self._run_prepare_mlp_sync_extend(
            runner,
            local_tokens=8,
            global_counts=[8, 16],
            raw_prefill_bs=[8, 16],
        )
        self.assertTrue(batch.can_run_dp_prefill_cuda_graph)
        self.assertTrue(can_run)
        self.assertEqual(route_calls, [(None, 8, 16), (None, 16, 16), (1, 16, 16)])

    def test_shared_gdn_subclass_and_rocm_wrapper_hooks(self):
        import sglang.srt.models.qwen3_5 as qwen3_5_mod
        from sglang.srt.model_loader.loader import DefaultModelLoader
        from sglang.srt.models.gigachat35 import GigaChat35GatedDeltaNet

        self.assertNotIn(
            "prepare_before_cuda_graph_capture",
            qwen3_5_mod.Qwen3_5ForConditionalGeneration.__dict__,
        )

        with self._gdn_platform():
            model_runner = self._make_gdn_policy_runner(
                method_cls=UnquantizedLinearMethod,
                gdn_cls=GigaChat35GatedDeltaNet,
            )
            DefaultModelLoader.postprocess_weights(
                model_runner.model, torch.device("cpu")
            )
            gdn = model_runner.model.model.layers[0].linear_attn
            self.assertEqual(gdn._gdn_prefill_max_tokens, 0)
            self.assertEqual(gdn.in_proj_ba._gdn_prefill_max_tokens, 0)

    def test_sm120_fixed_prefill_requires_a_single_model_worker(self):
        for tp_size, pp_size in ((2, 1), (1, 2)):
            with (
                self.subTest(tp_size=tp_size, pp_size=pp_size),
                self._gdn_platform(is_sm100=False, is_sm120=True),
                get_parallel().override(
                    tp_size=tp_size,
                    pp_size=pp_size,
                    attn_tp_size=tp_size,
                    moe_tp_size=tp_size,
                ),
            ):
                model_runner = self._make_gdn_policy_runner()
                for projection in model_runner.model.model.modules():
                    if isinstance(projection, LinearBase) and (
                        type(projection.quant_method) is ModelOptFp8LinearMethod
                    ):
                        projection.quant_method._gdn_prefill_config = (64, 128, 64)
                        projection.quant_method.use_sm120_fp8 = True
                self._assert_gdn_bucket_policy(model_runner, exact=True)

    def test_sm120_requires_every_fp8_projection_to_have_a_fixed_prefill_path(self):
        with self._gdn_platform(is_sm100=False, is_sm120=True):
            model_runner = self._make_gdn_policy_runner()
            for projection in model_runner.model.model.modules():
                if isinstance(projection, LinearBase) and (
                    type(projection.quant_method) is ModelOptFp8LinearMethod
                ):
                    projection.quant_method._gdn_prefill_config = (64, 128, 64)
                    projection.quant_method.use_sm120_fp8 = True
            self.assertEqual(
                configure_gdn_prefill_model(
                    model_runner.model, attn_backend=model_runner.attn_backend
                ),
                GDN_FP8_PREFILL_MAX_TOKENS,
            )
            self.assertEqual(
                model_runner.model.model.layers[0].linear_attn._gdn_prefill_max_tokens,
                GDN_FP8_PREFILL_MAX_TOKENS,
            )
            self.assertTrue(
                model_runner.model.model.layers[
                    0
                ].linear_attn.out_proj._gdn_model_prefill_enabled
            )
            model_runner.model.model.layers[
                0
            ].mlp.down_proj.quant_method._gdn_prefill_config = None
            self._assert_gdn_bucket_policy(model_runner, exact=True)
            self.assertEqual(
                configure_gdn_prefill_model(
                    model_runner.model, attn_backend=model_runner.attn_backend
                ),
                0,
            )
            self.assertFalse(
                model_runner.model.model.layers[
                    0
                ].linear_attn.out_proj._gdn_model_prefill_enabled
            )

    def test_sm121_gb10_uses_exact_buckets_and_native_prefill_kernels(self):
        with (
            self._gdn_platform(
                is_sm100=False, is_sm120=True, device_capability=(12, 1)
            ),
            mock.patch.object(
                fp4_utils,
                "FP4_GEMM_RUNNER_BACKEND",
                Fp4GemmRunnerBackend.FLASHINFER_CUTLASS,
            ),
        ):
            fp8_runner = self._make_gdn_policy_runner(ModelOptFp8LinearMethod)
            for projection in fp8_runner.model.model.modules():
                if isinstance(projection, LinearBase) and (
                    type(projection.quant_method) is ModelOptFp8LinearMethod
                ):
                    projection.quant_method._gdn_prefill_config = (64, 128, 64)
                    projection.quant_method.use_sm120_fp8 = True
            self._assert_gdn_bucket_policy(fp8_runner, exact=True)
            self.assertEqual(
                configure_gdn_prefill_model(
                    fp8_runner.model, attn_backend=fp8_runner.attn_backend
                ),
                0,
            )
            gdn = fp8_runner.model.model.layers[0].linear_attn
            self.assertEqual(gdn._gdn_prefill_max_tokens, 0)
            self.assertEqual(gdn.in_proj_ba._gdn_prefill_max_tokens, 0)
            self.assertFalse(gdn.out_proj._gdn_model_prefill_enabled)

            fp4_runner = self._make_gdn_policy_runner(ModelOptFp4LinearMethod)
            for projection in fp4_runner.model.model.modules():
                if isinstance(projection, LinearBase) and (
                    type(projection.quant_method) is ModelOptFp4LinearMethod
                ):
                    projection.input_size_per_partition = 5120
                    projection.output_size_per_partition = 34816
            self._assert_gdn_bucket_policy(fp4_runner, exact=True)
            with override_platform(device_capability=(12, 0)):
                self.assertEqual(
                    _gdn_prefill_padding_max_tokens(fp4_runner),
                    GDN_FP8_PREFILL_MAX_TOKENS,
                )

    def test_existing_deterministic_path_is_not_limited_by_the_new_optimization(self):
        for device_capability in ((12, 0), (12, 1)):
            with (
                self.subTest(device_capability=device_capability),
                self._gdn_platform(
                    is_sm100=False,
                    is_sm120=True,
                    device_capability=device_capability,
                ),
            ):
                model_runner = self._make_gdn_policy_runner()
                for projection in model_runner.model.model.modules():
                    if isinstance(projection, LinearBase) and (
                        type(projection.quant_method) is ModelOptFp8LinearMethod
                    ):
                        projection.quant_method.use_sm120_fp8 = True
                        projection.use_flashinfer_bmm = False
                self._assert_gdn_bucket_policy(model_runner, exact=True)
                with (
                    get_exec().deterministic.override(
                        enable_deterministic_inference=True
                    ),
                    get_parallel().override(
                        tp_size=2, pp_size=1, attn_tp_size=2, moe_tp_size=2
                    ),
                ):
                    self._assert_gdn_bucket_policy(model_runner, exact=False)
                    self.assertIsNone(
                        configure_gdn_prefill_model(
                            model_runner.model, attn_backend=model_runner.attn_backend
                        )
                    )

    def test_external_prefill_body_is_not_certified_by_python_projection_types(self):
        with self._gdn_platform():
            model_runner = self._make_gdn_policy_runner()
            self.assertIsNone(
                configure_gdn_prefill_model(
                    model_runner.model, attn_backend=model_runner.attn_backend
                )
            )
            runner_module.set_external_prefill_body(model_runner.model, object())
            self._assert_gdn_bucket_policy(model_runner, exact=True)
            self.assertEqual(
                model_runner.model.model.layers[
                    0
                ].linear_attn.in_proj_ba._gdn_prefill_max_tokens,
                0,
            )

    def test_fixed_prefill_requires_model_opt_in_and_a_qualified_loaded_shape(self):
        projection = self._make_projection()
        projection.quant_method.use_sm120_fp8 = True
        projection.orig_dtype = torch.bfloat16
        projection.weight_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        projection.weight = torch.nn.Parameter(
            torch.empty(5120, 16384, dtype=torch.float8_e4m3fn, device="meta"),
            requires_grad=False,
        )
        method = projection.quant_method
        with self._gdn_platform(is_sm100=False, is_sm120=True):
            method._prepare_gdn_prefill(projection)
            self.assertEqual(method.gdn_prefill_max_tokens, 0)
            for tp_size, pp_size in ((2, 1), (1, 2)):
                with get_parallel().override(
                    tp_size=tp_size,
                    pp_size=pp_size,
                    attn_tp_size=tp_size,
                    moe_tp_size=tp_size,
                ):
                    enable_gdn_fp8_prefill(torch.nn.ModuleList([projection]))
                    method._prepare_gdn_prefill(projection)
                    self.assertEqual(method.gdn_prefill_max_tokens, 0)
            # SM121/GB10 (12, 1) reports major 12 (use_sm120_fp8=True) but must
            # not enable the 188-SM SM120 Triton FP8 prefill path.
            with override_platform(device_capability=(12, 1)):
                enable_gdn_fp8_prefill(torch.nn.ModuleList([projection]))
                method._prepare_gdn_prefill(projection)
                self.assertEqual(method.gdn_prefill_max_tokens, 0)
            with get_parallel().override(tp_size=1, pp_size=1):
                enable_gdn_fp8_prefill(torch.nn.ModuleList([projection]))
            method._prepare_gdn_prefill(projection)
            self.assertEqual(method.gdn_prefill_max_tokens, 256)
            with override_platform(device_capability=(12, 1)):
                method._prepare_gdn_prefill(projection)
                self.assertEqual(method.gdn_prefill_max_tokens, 0)
            method._prepare_gdn_prefill(projection)
            self.assertEqual(method.gdn_prefill_max_tokens, 256)
            # Weight reload must clear a previously qualified path, not retain stale
            # eligibility after a dtype/shape change.
            projection.weight = torch.nn.Parameter(
                torch.empty(4096, 4096, dtype=torch.float8_e4m3fn, device="meta"),
                requires_grad=False,
            )
            method._prepare_gdn_prefill(projection)
            self.assertEqual(method.gdn_prefill_max_tokens, 0)

    def test_exact_prefill_bucket_guard_and_dp_vote_consensus(self):
        """When exact GDN prefill buckets are required, padded token counts run
        eagerly while exact buckets replay, and active/idle DP ranks agree."""
        runner = self._make_runner()
        runner.prefill_backend_name = Backend.BREAKABLE
        runner.capture_num_tokens = [4, 8, 12, 16, 20, 24, 28, 32]
        runner.max_num_tokens = 32
        runner._prefill_padding_max_tokens = 0

        padded_cases = (13, 14, 17, 21, 27, 29)
        exact_cases = (4, 16, 20, 24, 28, 32)

        for num_tokens in padded_cases:
            with self.subTest(local_only=num_tokens):
                self.assertFalse(
                    runner.can_run_graph(self._make_forward_batch(num_tokens))
                )
        for num_tokens in exact_cases:
            with self.subTest(local_only=num_tokens):
                self.assertTrue(
                    runner.can_run_graph(self._make_forward_batch(num_tokens))
                )

        for num_tokens, expected in [
            *((n, False) for n in padded_cases),
            *((n, True) for n in exact_cases),
        ]:
            with self.subTest(dp_tokens=num_tokens, expected=expected):
                active = self._make_forward_batch(num_tokens)
                schedule_batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=lambda: 1,
                    extend_num_tokens=num_tokens,
                    input_embeds=None,
                    replace_embeds=None,
                    prefix_lens=[0],
                    return_logprob=False,
                    multimodal_inputs=None,
                    seq_lens_cpu=active.seq_lens_cpu,
                    reqs=[],
                    has_bidir_reqs=False,
                )
                votes = [
                    _local_prefill_cuda_graph_vote(
                        local_batch=batch,
                        num_tokens=num_tokens if batch is not None else 0,
                        prefill_graph_runner=runner,
                        coordinated_prefill=True,
                        breakable_prefill=True,
                        spec_algorithm=None,
                        model_config=None,
                    )
                    for batch in (schedule_batch, None)
                ]
                self.assertEqual(votes, [expected, True])
                bucket = min(b for b in runner.capture_num_tokens if b >= num_tokens)
                idle = self._make_forward_batch(bucket)
                for batch in (active, idle):
                    batch.global_num_tokens_cpu = (
                        [bucket, bucket] if expected else [num_tokens, 0]
                    )
                    batch.can_run_dp_prefill_cuda_graph = all(votes)
                    self.assertEqual(runner.can_run_graph(batch), expected)


@unittest.skipUnless(
    torch.cuda.is_available(), "CUDA required for invariant GDN prefill"
)
class TestGDNBatchInvariantBaProjCUDA(CustomTestCase):
    @torch.no_grad()
    def test_fixed_gated_norm_preserves_rows_across_tiny_buckets_and_graph_replay(self):
        from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd

        gen = torch.Generator(device="cuda").manual_seed(49613)
        heads, dim = 48, 128
        x = torch.randn(
            (16 * heads, dim), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        weight = torch.randn((dim,), device="cuda", dtype=torch.bfloat16, generator=gen)
        # Exercise the 3D strided gate used by the real Qwen3.5 prefill path.
        z = torch.randn(
            (16, heads, 2 * dim), device="cuda", dtype=torch.bfloat16, generator=gen
        )[..., :dim]

        def norm(value, gate):
            return _layer_norm_fwd(
                value,
                weight,
                None,
                1e-6,
                z=gate,
                is_rms_norm=True,
                norm_before_gate=True,
                batch_invariant=True,
            )[0]

        for real_tokens, bucket_tokens in ((7, 8), (15, 16)):
            with self.subTest(real_tokens=real_tokens, bucket_tokens=bucket_tokens):
                rows = real_tokens * heads
                expected = norm(x[:rows], z[:real_tokens])
                actual = norm(x[: bucket_tokens * heads], z[:bucket_tokens])
                self.assertTrue(torch.equal(actual[:rows], expected))
                reference = (
                    x[:rows].float()
                    * (x[:rows].float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
                    * weight.float()
                    * torch.nn.functional.silu(
                        z[:real_tokens].reshape(rows, dim).float()
                    )
                )
                torch.testing.assert_close(
                    expected.float(), reference, atol=1e-2, rtol=1e-2
                )

        static_x = torch.zeros_like(x)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            norm(static_x, z)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = norm(static_x, z)
        static_x[: 15 * heads].copy_(x[: 15 * heads])
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(actual[: 15 * heads], norm(x[: 15 * heads], z[:15]))
        )

    def test_ba_proj_extend_is_batch_invariant_and_cuda_graph_safe(self):
        """EXTEND GDN ba_proj must keep real rows bit-identical across padded
        buckets and CUDA graph replay (default and side stream), while leaving
        DECODE and TARGET_VERIFY on the standard linear path."""
        import types

        import torch.nn as nn
        import torch.nn.functional as F

        import sglang.srt.models.qwen3_5 as qwen3_5_mod
        import sglang.srt.models.qwen3_next as qwen3_next_mod
        from sglang.srt.layers.linear import MergedColumnParallelLinear
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            model_capture_mode,
        )
        from sglang.srt.utils import LazyValue

        device = torch.device("cuda")
        hidden_size = 5120
        num_v_heads = 48
        out_features = 2 * num_v_heads
        gen = torch.Generator(device=device).manual_seed(49133)

        ba_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[num_v_heads, num_v_heads],
            bias=False,
            params_dtype=torch.bfloat16,
            parallel_group="replicated",
        ).to(device)
        ba_proj.weight.data.copy_(
            (
                torch.randn((out_features, hidden_size), generator=gen, device=device)
                * 0.02
            ).to(torch.bfloat16)
        )
        x_full = torch.randn(
            (128, hidden_size), generator=gen, device=device, dtype=torch.bfloat16
        )
        extend_batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        mixed_batch = SimpleNamespace(forward_mode=ForwardMode.MIXED)
        decode_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        verify_batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)

        for helper in (qwen3_5_mod._forward_ba_proj, qwen3_next_mod._forward_ba_proj):
            ref_13 = helper(ba_proj, x_full[:13].contiguous(), extend_batch)
            ref_fp32 = F.linear(x_full[:13].float(), ba_proj.weight.float()).to(
                torch.bfloat16
            )
            torch.testing.assert_close(ref_13, ref_fp32, atol=1e-2, rtol=1e-2)

            for padded_m in (16, 20, 24, 28, 32, 48, 64, 96, 128):
                x_padded = torch.zeros(
                    (padded_m, hidden_size), device=device, dtype=torch.bfloat16
                )
                x_padded[:13].copy_(x_full[:13])
                out_extend = helper(ba_proj, x_padded, extend_batch)
                self.assertEqual(tuple(out_extend.shape), (padded_m, out_features))
                self.assertTrue(
                    torch.equal(out_extend[:13], ref_13),
                    f"padded M={padded_m} diverged from M=13 on EXTEND",
                )
                out_mixed = helper(ba_proj, x_padded, mixed_batch)
                self.assertTrue(torch.equal(out_mixed[:13], ref_13))

            # Also verify 48 -> 96 and 64 -> 128 where Ampere cuBLAS F.linear splits.
            ref_48 = helper(ba_proj, x_full[:48].contiguous(), extend_batch)
            for padded_m in (64, 96, 128):
                x_padded = torch.zeros(
                    (padded_m, hidden_size), device=device, dtype=torch.bfloat16
                )
                x_padded[:48].copy_(x_full[:48])
                self.assertTrue(
                    torch.equal(
                        helper(ba_proj, x_padded, extend_batch)[:48],
                        ref_48,
                    )
                )
            # DECODE and TARGET_VERIFY stay on ba_proj.forward directly.
            for non_prefill_batch in (decode_batch, verify_batch, None):
                with mock.patch.object(
                    ba_proj, "forward", wraps=ba_proj.forward
                ) as spy_fwd:
                    out_non_prefill = helper(
                        ba_proj, x_full[:4].contiguous(), non_prefill_batch
                    )
                    spy_fwd.assert_called_once()
                expected_direct, _ = ba_proj(x_full[:4].contiguous())
                self.assertTrue(torch.equal(out_non_prefill, expected_direct))

            # Exact-bucket and bounded-bucket models keep native linear ba_proj
            # outside the active padded token ceiling with zero RuntimeContext
            # lookups; deterministic mode stamps None at configuration time.
            for limit, m_native in ((0, 13), (32, 48)):
                ba_proj._gdn_prefill_max_tokens = limit
                try:
                    with (
                        mock.patch(
                            "sglang.srt.runtime_context.get_context",
                            side_effect=AssertionError(
                                "unexpected per-layer get_context"
                            ),
                        ),
                        mock.patch.object(
                            ba_proj, "forward", wraps=ba_proj.forward
                        ) as spy_exact,
                    ):
                        out_exact = helper(
                            ba_proj, x_full[:m_native].contiguous(), extend_batch
                        )
                        spy_exact.assert_called_once()
                    expected_exact, _ = ba_proj(x_full[:m_native].contiguous())
                    self.assertTrue(torch.equal(out_exact, expected_exact))
                    if limit > 0:
                        self.assertTrue(
                            torch.equal(
                                helper(ba_proj, x_full[:13].contiguous(), extend_batch),
                                ref_13,
                            )
                        )
                finally:
                    del ba_proj._gdn_prefill_max_tokens

        # Verify _forward_input_proj CUDA graph capture + replay on both
        # default stream and alt_stream for Qwen3.5 and Qwen3-Next GDN.
        qkvz_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[256, 256],
            bias=False,
            params_dtype=torch.bfloat16,
            parallel_group="replicated",
        ).to(device)
        qkvz_proj.weight.data.normal_(0.0, 0.02, generator=gen)

        class _DummyGDN(nn.Module):
            def __init__(self, gdn_cls, alt_stream):
                super().__init__()
                self.in_proj_qkvz = qkvz_proj
                self.in_proj_ba = ba_proj
                self._fused_in_proj_weight = None
                self._fused_in_proj_scale = None
                self._fused_input_proj_cpu_enabled = LazyValue(lambda: False)
                self.alt_stream = alt_stream
                self._forward_input_proj = types.MethodType(
                    gdn_cls._forward_input_proj, self
                )

        bucket_m = 32
        for gdn_cls in (
            qwen3_5_mod.Qwen3_5GatedDeltaNet,
            qwen3_next_mod.Qwen3GatedDeltaNet,
        ):
            eager_gdn = _DummyGDN(gdn_cls, alt_stream=None)
            _, eager_ba_13 = eager_gdn._forward_input_proj(
                x_full[:13].contiguous(), extend_batch
            )
            for use_alt_stream in (False, True):
                alt_stream = (
                    torch.cuda.Stream(device=device) if use_alt_stream else None
                )
                gdn = _DummyGDN(gdn_cls, alt_stream=alt_stream)
                static_x = torch.zeros(
                    (bucket_m, hidden_size), device=device, dtype=torch.bfloat16
                )
                capture_stream = torch.cuda.Stream(device=device)
                capture_stream.wait_stream(torch.cuda.current_stream(device))
                with model_capture_mode():
                    with torch.cuda.stream(capture_stream):
                        for _ in range(2):
                            gdn._forward_input_proj(static_x, extend_batch)
                    torch.cuda.current_stream(device).wait_stream(capture_stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=capture_stream):
                        _, static_ba = gdn._forward_input_proj(static_x, extend_batch)

                static_x.zero_()
                static_x[:13].copy_(x_full[:13])
                graph.replay()
                torch.cuda.synchronize(device)
                self.assertTrue(
                    torch.equal(static_ba[:13], eager_ba_13),
                    f"{gdn_cls.__name__} replay (alt_stream={use_alt_stream}) diverged",
                )


class TestPrefillGraphRankBarrierBreaks(CustomTestCase):
    """Breaks that capture behind TP-group barriers live only in shapes at or
    above a token threshold; under MegaMoE each DP rank replays its own bucket."""

    _SHAPES = [512, 1024, 2048, 4096, 8192, 16384]
    _BARRIER_SHAPES = frozenset({2048, 4096, 8192, 16384})

    def _make_runner(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.capture_num_tokens = self._SHAPES
        runner.enable_cp_bcg_capture = False
        runner._capture_chunked_prefix = False
        runner._rank_barrier_shapes = frozenset()
        return runner

    def test_step_lets_breaks_capture_only_when_every_rank_reaches_them(self):
        """A rank whose bucket is below the threshold keeps those breaks inline and
        never reaches their barriers; letting the others capture hung the step."""
        runner = self._make_runner()
        runner._rank_barrier_shapes = self._BARRIER_SHAPES
        for counts, expected in (
            ([8000, 50, 3000, 16384], False),
            ([8000, 2000, 3000, 16384], True),
            ([8000, 0, 3000, 4096], False),
            ([8000, 1024, 3000, 4096], False),
        ):
            with self.subTest(counts=counts):
                batch = SimpleNamespace(global_num_tokens_cpu=counts, input_ids=[])
                self.assertIs(runner._every_rank_reaches_rank_barrier(batch), expected)
        runner._rank_barrier_shapes = frozenset()
        batch = SimpleNamespace(global_num_tokens_cpu=[8000] * 4, input_ids=[])
        self.assertFalse(runner._every_rank_reaches_rank_barrier(batch))

    def test_capture_notes_rank_barriers_per_shape(self):
        """Shapes capture largest first, so a barrier noted by a large shape must
        not mark the smaller shapes captured after it."""
        runner = self._make_runner()

        def capture_one_shape(num_tokens, prefix_num_chunks=0):
            if num_tokens >= 2048:
                note_rank_barrier_in_prefill_graph()

        runner.capture_one_shape = capture_one_shape
        with get_flags().dp.override(
            capturing_prefill_graph=True,
            prefill_graph_shape_has_rank_barrier=False,
        ):
            for num_tokens in reversed(self._SHAPES):
                runner._capture_shape(num_tokens)
        self.assertEqual(runner._rank_barrier_shapes, self._BARRIER_SHAPES)

    def test_startup_prime_runs_with_every_rank_reaching_the_breaks(self):
        """The prime is the startup step on which every rank's breaks capture
        together; without the flag they would skip capture and leave it to serving."""
        runner = self._make_runner()
        runner.use_captured_attn_metadata = True
        runner.device_module = mock.Mock()
        runner.backend = SimpleNamespace(replay_session=nullcontext)
        runner.model_runner = SimpleNamespace(model=SimpleNamespace())
        forward_batch = SimpleNamespace(
            lora_ids=None,
            moe_num_token_non_padded=lambda: None,
            moe_dp_real_rows=lambda: None,
        )
        runner.capture_prepare = mock.Mock(return_value=(forward_batch, mock.Mock()))
        seen = []
        runner._run_forward = mock.Mock(
            side_effect=lambda batch, num_tokens: seen.append(
                get_flags().dp.every_rank_reaches_rank_barrier
            )
        )
        parallel = SimpleNamespace(tp_group=mock.Mock(), tp_rank=1)
        with mock.patch.object(runner_module, "get_parallel", return_value=parallel):
            runner._prime_rank_barrier_breaks()
            runner._run_forward.assert_not_called()
            runner._rank_barrier_shapes = self._BARRIER_SHAPES
            runner._prime_rank_barrier_breaks()
        self.assertEqual(seen, [True])
        self.assertIn(runner.capture_prepare.call_args.args[0], self._BARRIER_SHAPES)
        self.assertFalse(get_flags().dp.every_rank_reaches_rank_barrier)


class TestMaterializesDummyExtendNoHostSync(CustomTestCase):
    """An idle DP rank materializing a MAX_LEN dummy extend must not call
    ``torch.tensor(..., device=dev)``, whose pageable H2D copy triggers
    ``cudaStreamSynchronize`` and breaks overlap scheduling."""

    def test_idle_dummy_extend_uses_device_full_not_host_tensor(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        batch = forward_batch_info.ForwardBatch(
            forward_mode=ForwardMode.IDLE,
            batch_size=0,
            input_ids=torch.empty(0, dtype=torch.int64, device=dev),
            req_pool_indices=torch.empty(0, dtype=torch.int64, device=dev),
            seq_lens=torch.empty(0, dtype=torch.int32, device=dev),
            orig_seq_lens=torch.empty(0, dtype=torch.int32, device=dev),
            seq_lens_cpu=torch.empty(0, dtype=torch.int32),
            out_cache_loc=torch.empty(0, dtype=torch.int64, device=dev),
            seq_lens_sum=0,
            positions=torch.empty(0, dtype=torch.int64, device=dev),
            is_extend_in_batch=True,
            can_run_dp_prefill_cuda_graph=True,
            global_num_tokens_cpu=[0, 4096],
            global_num_tokens_for_logprob_cpu=[0, 1],
            global_num_tokens_gpu=torch.zeros(2, dtype=torch.int64, device=dev),
            global_num_token_non_padded=torch.zeros((), dtype=torch.int32, device=dev),
            global_num_token_non_padded_cpu=0,
        )
        prefill_runner = SimpleNamespace(
            can_replay_dp_padding=lambda logical_counts, bucket_tokens: True,
        )
        model_runner = SimpleNamespace(
            model_config=SimpleNamespace(),
            is_draft_worker=False,
            prefill_cuda_graph_runner=prefill_runner,
            attn_tp_sequence_sharded=lambda n: False,
            attn_backend=SimpleNamespace(
                get_cpu_graph_seq_len_fill_value=lambda: 0,
                get_cuda_graph_seq_len_fill_value=lambda: 0,
                late_layer_num_tokens=lambda fb: None,
            ),
        )
        device_tensor_calls = []
        orig_tensor = torch.tensor

        def spy_tensor(*args, **kwargs):
            target = kwargs.get("device")
            if target is not None and torch.device(target).type != "cpu":
                device_tensor_calls.append((args, kwargs))
            return orig_tensor(*args, **kwargs)

        flags_ctx = mock.patch.object(
            forward_batch_info,
            "get_flags",
            return_value=SimpleNamespace(
                dp=SimpleNamespace(
                    prefill_graph_has_dp_gather=True,
                    max_len_with_idle=False,
                )
            ),
        )
        exec_ctx = mock.patch.object(
            forward_batch_info,
            "get_exec",
            return_value=SimpleNamespace(
                graph=SimpleNamespace(
                    cuda_graph_config=SimpleNamespace(
                        prefill=SimpleNamespace(bs=[512, 4096])
                    )
                )
            ),
        )
        parallel = SimpleNamespace(
            attn_tp_size=1,
            attn_dp_size=2,
            attn_dp_rank=0,
            num_dp_ranks=2,
            attn_dp_enabled=True,
            tp_size=2,
            tp_rank=0,
            ep_join_rank_offset=0,
        )
        with (
            flags_ctx,
            exec_ctx,
            mock.patch.object(
                forward_batch_info, "get_parallel", return_value=parallel
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.get_parallel", return_value=parallel
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.get_flags",
                return_value=SimpleNamespace(
                    dp=SimpleNamespace(
                        use_world_group_for_gather=False,
                        joiner_skip_all_gather=False,
                        scoped_gather_slot=None,
                        max_len_with_idle=False,
                    )
                ),
            ),
            mock.patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=MoeA2ABackend.MEGAMOE,
            ),
            mock.patch.object(
                forward_batch_info, "_kernel_writes_metadata", return_value=False
            ),
            mock.patch.object(
                forward_batch_info, "is_pin_memory_available", return_value=False
            ),
            mock.patch.object(
                forward_batch_info, "_dspark_fixed_block_alignment", return_value=None
            ),
            mock.patch.object(
                forward_batch_info,
                "_elastic_should_preserve_local_token_counts",
                return_value=False,
            ),
            mock.patch.object(forward_batch_info, "mambaish_config", return_value=None),
            mock.patch.object(
                forward_batch_info, "set_dp_buffer_len_from_batch", lambda fb: None
            ),
            mock.patch.object(
                forward_batch_info, "set_is_extend_in_batch", lambda flag: None
            ),
            mock.patch(
                "sglang.srt.batch_overlap.two_batch_overlap.TboForwardBatchPreparer.prepare",
                lambda **kwargs: None,
            ),
            mock.patch.object(torch, "tensor", side_effect=spy_tensor),
        ):
            batch.prepare_mlp_sync_batch(model_runner)

        self.assertEqual(device_tensor_calls, [])
        self.assertEqual(batch.forward_mode, ForwardMode.EXTEND)
        self.assertEqual(batch._original_forward_mode, ForwardMode.IDLE)
        self.assertEqual(batch.batch_size, 1)
        self.assertEqual(batch.extend_seq_lens.tolist(), [4096])
        self.assertEqual(batch.seq_lens.tolist(), [4096])
        self.assertEqual(batch.orig_seq_lens.tolist(), [4096])
        self.assertEqual(batch.extend_seq_lens_cpu, [4096])
        self.assertEqual(batch.extend_prefix_lens_cpu, [0])
        self.assertEqual(batch.global_num_token_non_padded.item(), 0)
        self.assertEqual(batch.global_num_token_non_padded_cpu, 0)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "SM120 (12.0) required for fixed FP8 GDN prefill",
)
class TestGDNFixedFp8PrefillCUDA(CustomTestCase):
    def setUp(self):
        super().setUp()
        runtime = get_context().override_server_args(
            enable_deterministic_inference=False
        )
        runtime.install()
        self.addCleanup(runtime.restore)

    @torch.no_grad()
    def test_loaded_fp8_prefill_is_row_invariant_and_decode_is_unchanged(self):
        from sglang.kernels.ops.quantization.fp8_kernel import static_quant_fp8

        gen = torch.Generator(device="cuda").manual_seed(49613)
        for k, n in ((5120, 16384), (6144, 5120), (5120, 14336)):
            with self.subTest(k=k, n=n):
                layer = MergedColumnParallelLinear(
                    input_size=k,
                    output_sizes=[n],
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=ModelOptFp8Config(
                        is_checkpoint_fp8_serialized=True, packed_modules_mapping={}
                    ),
                    parallel_group="replicated",
                ).cuda()
                layer.weight.copy_(
                    torch.randn(
                        (n, k), device="cuda", dtype=torch.bfloat16, generator=gen
                    )
                )
                layer.weight_scale.fill_(0.02)
                layer.input_scale.fill_(0.02)
                with get_parallel().override(tp_size=1, pp_size=1):
                    enable_gdn_fp8_prefill(torch.nn.ModuleList([layer]))
                method = layer.quant_method
                method.process_weights_after_loading(layer)
                self.assertEqual(method.gdn_prefill_max_tokens, 256)
                x = torch.randn(
                    (512, k), device="cuda", dtype=torch.bfloat16, generator=gen
                )
                ctx = ForwardContext(attn_backend=None, forward_mode=ForwardMode.EXTEND)
                with forward_context(ctx):
                    for real_m, padded_m in ((13, 16), (17, 20), (193, 256)):
                        real = method.apply(layer, x[:real_m])
                        padded = torch.zeros(
                            (padded_m, k), device="cuda", dtype=x.dtype
                        )
                        padded[:real_m].copy_(x[:real_m])
                        self.assertTrue(
                            torch.equal(real, method.apply(layer, padded)[:real_m])
                        )
                    q, scale = static_quant_fp8(x[:13], layer.input_scale)
                    reference = (
                        (q.float() @ layer.weight.float()) * scale * layer.weight_scale
                    )
                    torch.testing.assert_close(
                        method.apply(layer, x[:13]).float(),
                        reference,
                        atol=1e-2,
                        rtol=1e-2,
                    )
                    eager_193 = method.apply(layer, x[:193])
                    static_x = torch.zeros((256, k), device="cuda", dtype=x.dtype)
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        method.apply(layer, static_x)
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        result = method.apply(layer, static_x)
                    static_x[:193].copy_(x[:193])
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(result[:193], eager_193))
                native_193 = method.apply(layer, x[:193])
                layer._gdn_model_prefill_enabled = False
                try:
                    with forward_context(ctx):
                        self.assertTrue(
                            torch.equal(method.apply(layer, x[:193]), native_193)
                        )
                finally:
                    del layer._gdn_model_prefill_enabled
                for mode, m in (
                    (ForwardMode.DECODE, 4),
                    (ForwardMode.TARGET_VERIFY, 17),
                    (ForwardMode.DRAFT_EXTEND_V2, 17),
                    (ForwardMode.EXTEND, 257),
                ):
                    # No active forward context uses the pre-existing dispatcher.
                    expected = method.apply(layer, x[:m])
                    with forward_context(
                        ForwardContext(attn_backend=None, forward_mode=mode)
                    ):
                        self.assertTrue(
                            torch.equal(method.apply(layer, x[:m]), expected)
                        )
                # An explicit deterministic-inference request must not change
                # its math merely because a prefill forward context is present.
                with get_exec().deterministic.override(
                    enable_deterministic_inference=True
                ):
                    deterministic = method.apply(layer, x[:193])
                    with forward_context(ctx):
                        self.assertTrue(
                            torch.equal(method.apply(layer, x[:193]), deterministic)
                        )


if __name__ == "__main__":
    unittest.main()
