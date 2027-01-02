"""Integration tests for the reusable dual GEMM model layer."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.cutedsl_dual_gemm import DualGemmQuantMode
from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=39, stage="base-b", runner_config="4-gpu-b200")
# TestQuackSwigluSm90: the SM90 path (no decode dual GEMM).
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-large")
# SM103 (B300 / GB300) takes the same SM10x paths.
register_cuda_ci(est_time=39, stage="base-c", runner_config="2-gpu-gb300")

_HIDDEN_SIZE = 2048
_INTERMEDIATE_SIZE = 2048
# What DualGemm reads from the exec config at construction: serving defaults.
_EXECUTION = SimpleNamespace(
    deterministic=SimpleNamespace(
        enable_deterministic_inference=False, rl_on_policy_target=None
    ),
    kernel=SimpleNamespace(bf16_gemm_backend="auto"),
)


def _initialize_mlp_weights(mlp, dtype):
    generator = torch.Generator(device="cuda").manual_seed(20261010)
    with torch.no_grad():
        mlp.gate_up_proj.weight.copy_(
            torch.randn(
                mlp.gate_up_proj.weight.shape,
                device="cuda",
                dtype=dtype,
                generator=generator,
            )
            * 0.02
        )
        mlp.down_proj.weight.copy_(
            torch.randn(
                mlp.down_proj.weight.shape,
                device="cuda",
                dtype=dtype,
                generator=generator,
            )
            * 0.02
        )
    return mlp, generator


def _make_llama_mlp(
    quant_config=None,
    dtype=torch.bfloat16,
    execution=_EXECUTION,
    intermediate_size=_INTERMEDIATE_SIZE,
):
    from sglang.srt.models.llama import LlamaMLP

    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with (
            get_parallel().override(tp_rank=0, tp_size=1),
            patch("sglang.srt.layers.dual_gemm.get_exec", return_value=execution),
        ):
            mlp = LlamaMLP(
                _HIDDEN_SIZE,
                intermediate_size,
                "silu",
                quant_config=quant_config,
                reduce_results=False,
            ).cuda()
    finally:
        torch.set_default_dtype(original_dtype)
    return _initialize_mlp_weights(mlp, dtype)


def _make_qwen2_mlp(dtype=torch.bfloat16, execution=_EXECUTION):
    from sglang.srt.models.qwen2 import Qwen2MLP

    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with (
            get_parallel().override(tp_rank=0, tp_size=1),
            patch("sglang.srt.layers.dual_gemm.get_exec", return_value=execution),
        ):
            mlp = Qwen2MLP(
                _HIDDEN_SIZE,
                _INTERMEDIATE_SIZE,
                "silu",
            ).cuda()
    finally:
        torch.set_default_dtype(original_dtype)
    return _initialize_mlp_weights(mlp, dtype)


def _make_qwen2_moe_mlp(dtype=torch.bfloat16, execution=_EXECUTION):
    from sglang.srt.models.qwen2_moe import Qwen2MoeMLP

    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with (
            get_parallel().override(tp_rank=0, tp_size=1),
            patch("sglang.srt.layers.dual_gemm.get_exec", return_value=execution),
        ):
            mlp = Qwen2MoeMLP(
                _HIDDEN_SIZE,
                _INTERMEDIATE_SIZE,
                "silu",
                reduce_results=False,
            ).cuda()
    finally:
        torch.set_default_dtype(original_dtype)
    return _initialize_mlp_weights(mlp, dtype)


class _SplitGateUpQuantConfig:
    """Stands in for a ModelSlim config that keeps gate and up as separate layers."""

    def get_name(self):
        return "modelslim"

    def should_split_merged_linear(self, prefix, shard_prefixes):
        return True

    def get_quant_method(self, layer, prefix):
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        return UnquantizedLinearMethod()


def _make_qwen2_moe_split_mlp(dtype=torch.bfloat16):
    from sglang.srt.models.qwen2_moe import Qwen2MoeMLP

    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with (
            get_parallel().override(tp_rank=0, tp_size=1),
            patch("sglang.srt.layers.dual_gemm.get_exec", return_value=_EXECUTION),
        ):
            mlp = Qwen2MoeMLP(
                _HIDDEN_SIZE,
                _INTERMEDIATE_SIZE,
                "silu",
                quant_config=_SplitGateUpQuantConfig(),
                reduce_results=False,
                allow_mixed_precision=True,
            ).cuda()
    finally:
        torch.set_default_dtype(original_dtype)
    generator = torch.Generator(device="cuda").manual_seed(20261010)
    with torch.no_grad():
        for layer in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            layer.weight.copy_(
                torch.randn(
                    layer.weight.shape, device="cuda", dtype=dtype, generator=generator
                )
                * 0.02
            )
    return mlp, generator


def _make_gemma3_mlp(dtype=torch.bfloat16, execution=_EXECUTION):
    from sglang.srt.models.gemma3_causal import Gemma3MLP

    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with (
            get_parallel().override(tp_rank=0, tp_size=1),
            patch("sglang.srt.layers.dual_gemm.get_exec", return_value=execution),
        ):
            mlp = Gemma3MLP(
                _HIDDEN_SIZE,
                _INTERMEDIATE_SIZE,
                "gelu_pytorch_tanh",
                reduce_results=False,
            ).cuda()
    finally:
        torch.set_default_dtype(original_dtype)
    return _initialize_mlp_weights(mlp, dtype)


def _quack_prefill_gate(min_tokens):
    """Lower the QuACK prefill gate to ``min_tokens`` for these small test layers."""
    return patch.multiple(
        "sglang.srt.layers.dual_gemm",
        QUACK_PREFILL_MIN_TOKENS=min_tokens,
        QUACK_PREFILL_MIN_OUTPUTS=0,
    )


def _forward_mode(mode):
    """Publish a batch in ``mode``, as ModelRunner does for each forward."""
    return get_forward().scoped(
        forward_batch=SimpleNamespace(forward_mode=mode, logical_forward_mode=mode)
    )


def _dp_converted_decode_batch(num_reqs):
    """A decode ScheduleBatch after DP attention's convert_decode_to_extend (a peer
    rank runs extend), published as ModelRunner publishes its ForwardBatch."""
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    batch = ScheduleBatch(
        reqs=[SimpleNamespace(refresh_fill_ids=lambda: None) for _ in range(num_reqs)],
        forward_mode=ForwardMode.DECODE,
        seq_lens_cpu=torch.arange(10, 10 + num_reqs),
    )
    batch.convert_decode_to_extend()
    return get_forward().scoped(
        forward_batch=SimpleNamespace(
            forward_mode=batch.forward_mode, logical_forward_mode=ForwardMode.DECODE
        )
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDualGemm(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not current_arch().is_sm(10):
            raise unittest.SkipTest("NVIDIA SM10x required")

    def test_decode_token_gate(self):
        """The integration must fall back outside the kernel's token contract."""
        mlp, _ = _make_llama_mlp()
        self.assertIsNone(
            mlp.dual_gemm.select(
                torch.empty((0, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16),
                mlp.gate_up_proj,
            )
        )
        self.assertIsNotNone(
            mlp.dual_gemm.select(
                torch.empty((16, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16),
                mlp.gate_up_proj,
            )
        )
        self.assertIsNone(
            mlp.dual_gemm.select(
                torch.empty((17, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16),
                mlp.gate_up_proj,
            )
        )

    def test_gate_up_lora_wrapper_falls_back(self):
        """Replacing gate/up with a LoRA wrapper must bypass the fused kernel."""

        class GateUpWrapper(torch.nn.Module):
            def __init__(self, base_layer):
                super().__init__()
                self.base_layer = base_layer
                self.called = False

            def forward(self, x):
                self.called = True
                return self.base_layer(x)

        mlp, generator = _make_llama_mlp()
        x = torch.randn(
            (16, _HIDDEN_SIZE),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        with (
            torch.inference_mode(),
            get_parallel().override(tp_group=object()),
            patch(
                "sglang.kernels.ops.gemm.dual_gemm_swiglu",
                side_effect=AssertionError("LoRA wrapper used the fused gate/up path"),
            ),
        ):
            gate_up, _ = mlp.gate_up_proj(x)
            expected, _ = mlp.down_proj(mlp.act_fn(gate_up))

            wrapper = GateUpWrapper(mlp.gate_up_proj)
            mlp.gate_up_proj = wrapper
            self.assertIsNone(mlp.dual_gemm.select(x, mlp.gate_up_proj))
            actual = mlp(x)

        self.assertTrue(wrapper.called)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2.5e-1)

    def test_float16_integration(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                mlp, generator = _make_llama_mlp(dtype=dtype)
                x = torch.randn(
                    (16, _HIDDEN_SIZE),
                    device="cuda",
                    dtype=dtype,
                    generator=generator,
                )
                with torch.inference_mode(), get_parallel().override(tp_group=object()):
                    gate_up, _ = mlp.gate_up_proj(x)
                    expected, _ = mlp.down_proj(mlp.act_fn(gate_up))
                    self.assertEqual(
                        mlp.dual_gemm.mode,
                        DualGemmQuantMode.UNQUANT,
                    )
                    actual = mlp(x)

                torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2.5e-1)

    def test_qwen2_integration(self):
        """Qwen2 must route eligible MLP inputs through the shared layer."""
        mlp, generator = _make_qwen2_mlp()
        x = torch.randn(
            (16, _HIDDEN_SIZE),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        execution = SimpleNamespace(
            deterministic=SimpleNamespace(rl_on_policy_target=None)
        )
        with (
            torch.inference_mode(),
            get_parallel().override(tp_group=object()),
            patch("sglang.srt.models.qwen2.get_exec", return_value=execution),
        ):
            gate_up, _ = mlp.gate_up_proj(x)
            expected, _ = mlp.down_proj(mlp.act_fn(gate_up))
            self.assertEqual(mlp.dual_gemm.mode, DualGemmQuantMode.UNQUANT)
            with patch.object(
                mlp.gate_up_proj,
                "forward",
                side_effect=AssertionError("Qwen2 used the unfused gate/up path"),
            ):
                actual = mlp(x)

        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2.5e-1)

    def test_quack_swiglu_prefill_token_gate(self):
        """SM100 / SM90 QuACK SwiGLU takes batches at/above the token gate only."""

        with _quack_prefill_gate(64):
            mlp, generator = _make_llama_mlp()
        self.assertEqual(mlp.dual_gemm.mode, DualGemmQuantMode.UNQUANT)
        x = torch.randn(
            (64, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        with (
            torch.inference_mode(),
            get_parallel().override(tp_group=object()),
            _forward_mode(ForwardMode.EXTEND),
        ):
            self.assertFalse(
                mlp.dual_gemm.select(x[:63], mlp.gate_up_proj) == "prefill"
            )
            self.assertFalse(
                mlp.dual_gemm.select(x[:16], mlp.gate_up_proj) == "prefill"
            )
            self.assertIsNotNone(mlp.dual_gemm.select(x[:16], mlp.gate_up_proj))
            self.assertTrue(mlp.dual_gemm.select(x, mlp.gate_up_proj) == "prefill")
            gate_up, _ = mlp.gate_up_proj(x)
            expected, _ = mlp.down_proj(mlp.act_fn(gate_up))
            with patch(
                "sglang.kernels.ops.gemm.dual_gemm_swiglu",
                side_effect=AssertionError("decode dual GEMM used at the QuACK gate"),
            ):
                actual = mlp(x)

        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2.5e-1)

    def test_quack_prefill_gate_scales_with_narrow_gate_up(self):
        """A narrow gate_up (e.g. a TP-sharded shared expert) needs QUACK_PREFILL_MIN_OUTPUTS
        gate_up outputs before it takes QuACK; a wide one keeps the token gate."""
        from sglang.srt.layers.dual_gemm import (
            QUACK_PREFILL_MIN_OUTPUTS,
            QUACK_PREFILL_MIN_TOKENS,
        )

        wide, _ = _make_llama_mlp()
        self.assertEqual(
            wide.dual_gemm.quack_prefill_min_tokens, QUACK_PREFILL_MIN_TOKENS
        )
        # 512 columns divide 4M; 384 do not (ceil, not floor: 10923 tokens).
        for intermediate_size in (256, 192):
            with self.subTest(columns=2 * intermediate_size):
                narrow, generator = _make_llama_mlp(intermediate_size=intermediate_size)
                min_tokens = math.ceil(
                    QUACK_PREFILL_MIN_OUTPUTS / (2 * intermediate_size)
                )
                self.assertEqual(narrow.dual_gemm.quack_prefill_min_tokens, min_tokens)
                x = torch.randn(
                    (min_tokens, _HIDDEN_SIZE),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                with torch.inference_mode(), _forward_mode(ForwardMode.EXTEND):
                    self.assertNotEqual(
                        narrow.dual_gemm.select(
                            x[: min_tokens - 1], narrow.gate_up_proj
                        ),
                        "prefill",
                    )
                    self.assertEqual(
                        narrow.dual_gemm.select(x, narrow.gate_up_proj), "prefill"
                    )

    def test_quack_swiglu_prefill_skips_non_extend_modes(self):
        """A batch above the token gate takes QuACK only in a mode the prefill CUDA graph
        runner replays (EXTEND, MIXED, DRAFT_EXTEND_V2, DLLM_EXTEND)."""

        with _quack_prefill_gate(64):
            mlp, generator = _make_llama_mlp()
        x = torch.randn(
            (64, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        with torch.inference_mode(), get_parallel().override(tp_group=object()):
            # No published batch, as in decode CUDA-graph capture.
            self.assertFalse(mlp.dual_gemm.select(x, mlp.gate_up_proj) == "prefill")
            for mode in (
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
                ForwardMode.IDLE,
            ):
                with self.subTest(mode=mode.name), _forward_mode(mode):
                    self.assertFalse(
                        mlp.dual_gemm.select(x, mlp.gate_up_proj) == "prefill"
                    )
                    self.assertIsNone(mlp.dual_gemm.select(x, mlp.gate_up_proj))
            with _forward_mode(ForwardMode.DECODE):
                gate_up, _ = mlp.gate_up_proj(x)
                expected, _ = mlp.down_proj(mlp.act_fn(gate_up))
                with patch(
                    "sglang.kernels.ops.gemm.dual_gemm_swiglu_quack_prefill",
                    side_effect=AssertionError("QuACK prefill GEMM used in decode"),
                ):
                    actual = mlp(x)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for mode in (
                ForwardMode.EXTEND,
                ForwardMode.MIXED,
                ForwardMode.DRAFT_EXTEND_V2,
                ForwardMode.DLLM_EXTEND,
            ):
                with self.subTest(mode=mode.name), _forward_mode(mode):
                    self.assertTrue(
                        mlp.dual_gemm.select(x, mlp.gate_up_proj) == "prefill"
                    )

    def test_dp_decode_run_as_extend_takes_quack_prefill(self):
        """DP attention runs a decode batch as an extend when a peer rank runs extend
        (convert_decode_to_extend, or the MLP-sync relabel to a padded 1-token extend).
        It replays the extend CUDA graphs, so above the gate it takes QuACK like any
        extend; below the gate it keeps the decode path."""
        with _quack_prefill_gate(64):
            mlp, generator = _make_llama_mlp()
        x = torch.randn(
            (64, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        relabelled = get_forward().scoped(
            forward_batch=SimpleNamespace(
                forward_mode=ForwardMode.EXTEND, logical_forward_mode=ForwardMode.DECODE
            )
        )
        for name, published in (
            ("converted", _dp_converted_decode_batch(64)),
            ("relabelled", relabelled),
        ):
            with (
                self.subTest(name),
                torch.inference_mode(),
                get_parallel().override(tp_group=object()),
                published,
            ):
                self.assertEqual(mlp.dual_gemm.select(x, mlp.gate_up_proj), "prefill")
                self.assertEqual(mlp.dual_gemm.select(x[:16], mlp.gate_up_proj), "mode")

    def test_prefill_graph_modes_match_the_runner(self):
        """DualGemm and ModelRunner share ForwardMode.is_prefill_cuda_graph; pin its set."""
        self.assertEqual(
            {mode for mode in ForwardMode if mode.is_prefill_cuda_graph()},
            {
                ForwardMode.EXTEND,
                ForwardMode.MIXED,
                ForwardMode.DRAFT_EXTEND_V2,
                ForwardMode.DLLM_EXTEND,
            },
        )

    def test_extend_graph_replay_matches_eager_in_every_replay_mode(self):
        """A CUDA graph captured as EXTEND (as the prefill graph runner captures) and
        replayed for a batch in each mode that runner replays gives bitwise the output
        of the eager forward in that mode: eager picks the kernel the graph holds."""
        with _quack_prefill_gate(64):
            mlp, generator = _make_llama_mlp()

        def rand():
            return torch.randn(
                (64, _HIDDEN_SIZE),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )

        def relabelled_decode():
            return get_forward().scoped(
                forward_batch=SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    logical_forward_mode=ForwardMode.DECODE,
                )
            )

        static_x = rand()
        with torch.inference_mode(), get_parallel().override(tp_group=object()):
            with _forward_mode(ForwardMode.EXTEND):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    mlp(static_x)  # compile before capture
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out = mlp(static_x)
            replay_modes = [
                (mode.name, lambda mode=mode: _forward_mode(mode))
                for mode in (
                    ForwardMode.EXTEND,
                    ForwardMode.MIXED,
                    ForwardMode.DRAFT_EXTEND_V2,
                    ForwardMode.DLLM_EXTEND,
                )
            ] + [
                ("dp_converted_decode", lambda: _dp_converted_decode_batch(64)),
                ("dp_relabelled_decode", relabelled_decode),
            ]
            for name, published in replay_modes:
                with self.subTest(name), published():
                    x = rand()
                    self.assertEqual(
                        mlp.dual_gemm.select(x, mlp.gate_up_proj), "prefill"
                    )
                    static_x.copy_(x)
                    graph.replay()
                    eager = mlp(x)
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(static_out, eager))

    def test_cpu_input_keeps_unfused_path(self):
        """A CPU tensor (the CPU engine on a host with a CUDA GPU) never takes a
        CUDA kernel, above or below the token gate."""
        with _quack_prefill_gate(64):
            mlp, _ = _make_llama_mlp()
        with (
            torch.inference_mode(),
            get_parallel().override(tp_group=object()),
            _forward_mode(ForwardMode.EXTEND),
        ):
            for tokens in (16, 64):
                x = torch.empty((tokens, _HIDDEN_SIZE), dtype=torch.bfloat16)
                self.assertIsNone(mlp.dual_gemm.select(x, mlp.gate_up_proj))

    def test_forward_hooks_keep_unfused_path(self):
        """The fused kernels skip gate_up_proj and act_fn, so a forward hook on either
        keeps the unfused path and still fires, below and above the token gate."""
        with _quack_prefill_gate(64):
            mlp, generator = _make_llama_mlp()
        calls = []
        for module in (mlp.act_fn, mlp.gate_up_proj):
            handle = module.register_forward_hook(lambda *args: calls.append(1))
            try:
                with (
                    torch.inference_mode(),
                    get_parallel().override(tp_group=object()),
                    _forward_mode(ForwardMode.EXTEND),
                ):
                    for tokens in (16, 64):
                        x = torch.randn(
                            (tokens, _HIDDEN_SIZE),
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=generator,
                        )
                        self.assertIsNone(
                            mlp.dual_gemm.select(x, mlp.gate_up_proj, mlp.act_fn)
                        )
                        before = len(calls)
                        mlp(x)
                        self.assertEqual(len(calls), before + 1)
            finally:
                handle.remove()
        # Without hooks the fused paths come back.
        x = torch.empty((16, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode(), get_parallel().override(tp_group=object()):
            self.assertIsNotNone(mlp.dual_gemm.select(x, mlp.gate_up_proj, mlp.act_fn))

    def test_selection_is_passed_to_call(self):
        """select() returns the kernel and __call__ takes it as given: a decode-sized
        call is not selected twice, and the DualGemm keeps no per-call state."""
        with _quack_prefill_gate(64):
            mlp, generator = _make_llama_mlp()
        x = torch.randn(
            (64, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        with (
            torch.inference_mode(),
            get_parallel().override(tp_group=object()),
            _forward_mode(ForwardMode.EXTEND),
        ):
            self.assertEqual(mlp.dual_gemm.select(x[:16], mlp.gate_up_proj), "mode")
            self.assertEqual(mlp.dual_gemm.select(x, mlp.gate_up_proj), "prefill")
            with patch.object(
                mlp.dual_gemm,
                "_select",
                side_effect=AssertionError("selected again in __call__"),
            ):
                mlp.dual_gemm(x[:16], mlp.gate_up_proj, "mode")
                with patch(
                    "sglang.kernels.ops.gemm.dual_gemm_swiglu_quack_prefill",
                    return_value=torch.empty(0),
                ) as prefill:
                    mlp.dual_gemm(x, mlp.gate_up_proj, "prefill")
                prefill.assert_called_once()
        self.assertFalse(hasattr(mlp.dual_gemm, "_choice"))

    def test_disable_turns_off_quack_prefill(self):
        """disable() (Inkling's interleaved gate/up) also keeps prefill off QuACK."""
        with _quack_prefill_gate(64):
            mlp, generator = _make_llama_mlp()
        mlp.dual_gemm.disable()
        x = torch.randn(
            (64, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        with (
            torch.inference_mode(),
            get_parallel().override(tp_group=object()),
            _forward_mode(ForwardMode.EXTEND),
        ):
            self.assertIsNone(mlp.dual_gemm.select(x, mlp.gate_up_proj))
            gate_up, _ = mlp.gate_up_proj(x)
            expected, _ = mlp.down_proj(mlp.act_fn(gate_up))
            with patch(
                "sglang.kernels.ops.gemm.dual_gemm_swiglu_quack_prefill",
                side_effect=AssertionError("QuACK prefill GEMM used after disable()"),
            ):
                actual = mlp(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_quack_prefill_off_for_deterministic_rl_and_torch_backend(self):
        off = _EXECUTION.deterministic
        for execution in (
            SimpleNamespace(
                deterministic=SimpleNamespace(
                    enable_deterministic_inference=True, rl_on_policy_target=None
                ),
                kernel=_EXECUTION.kernel,
            ),
            SimpleNamespace(
                deterministic=SimpleNamespace(
                    enable_deterministic_inference=False, rl_on_policy_target="fsdp"
                ),
                kernel=_EXECUTION.kernel,
            ),
            # --bf16-gemm-backend torch promises cuBLAS.
            SimpleNamespace(
                deterministic=off, kernel=SimpleNamespace(bf16_gemm_backend="torch")
            ),
        ):
            with self.subTest(execution=execution):
                mlp, _ = _make_llama_mlp(execution=execution)
                self.assertIsNone(mlp.dual_gemm.quack_prefill_min_tokens)

    def test_prefill_only_short_batch_skips_lora_and_sp_checks(self):
        """With no decode mode, a batch below the gate returns before reading SP state."""
        mlp, generator = _make_llama_mlp()
        mlp.dual_gemm.mode = (
            None  # as on SM90, where only the QuACK prefill path exists
        )
        mlp.dual_gemm.tp_size = 2
        x = torch.randn(
            (1, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        with patch(
            "sglang.srt.layers.dual_gemm.get_forward",
            side_effect=AssertionError("SP state read for a short batch"),
        ):
            self.assertIsNone(mlp.dual_gemm.select(x, mlp.gate_up_proj))

    def test_fp8_decode_selects_mode(self):
        """Without a QuACK prefill path, a decode-sized call selects the dual GEMM."""
        from sglang.srt.layers.quantization.fp8 import Fp8Config

        mlp, generator = _make_llama_mlp(Fp8Config())
        self.assertIsNone(mlp.dual_gemm.quack_prefill_min_tokens)
        x = torch.randn(
            (16, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        with torch.inference_mode(), get_parallel().override(tp_group=object()):
            self.assertEqual(mlp.dual_gemm.select(x, mlp.gate_up_proj), "mode")

    def test_fp8_handoff_skips_down_quantization(self):
        from sglang.srt.layers.quantization.fp8 import Fp8Config

        mlp, generator = _make_llama_mlp(Fp8Config())
        for projection in (mlp.gate_up_proj, mlp.down_proj):
            projection.quant_method.process_weights_after_loading(projection)

        x = torch.randn(
            (16, _HIDDEN_SIZE),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        with torch.inference_mode(), get_parallel().override(tp_group=object()):
            gate_up, _ = mlp.gate_up_proj(x)
            expected, _ = mlp.down_proj(mlp.act_fn(gate_up))
            self.assertEqual(
                mlp.dual_gemm.mode,
                DualGemmQuantMode.DYNAMIC_PER_TOKEN,
            )
            with patch(
                "sglang.srt.layers.quantization.fp8_utils.sglang_per_token_quant_fp8",
                side_effect=AssertionError("down projection requantized its input"),
            ):
                actual = mlp(x)

        torch.testing.assert_close(actual, expected, rtol=1e-1, atol=5e-1)

    def test_static_fp8_handoff_skips_down_quantization(self):
        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig,
        )

        quant_config = CompressedTensorsConfig.from_config(
            {
                "format": "naive-quantized",
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {
                            "num_bits": 8,
                            "type": "float",
                            "strategy": "tensor",
                            "symmetric": True,
                            "dynamic": False,
                        },
                        "input_activations": {
                            "num_bits": 8,
                            "type": "float",
                            "strategy": "tensor",
                            "symmetric": True,
                            "dynamic": False,
                        },
                    }
                },
            }
        )
        mlp, generator = _make_llama_mlp(quant_config, dtype=torch.float16)
        with torch.no_grad():
            mlp.gate_up_proj.weight_scale.fill_(0.02)
            mlp.gate_up_proj.input_scale.fill_(0.01)
            mlp.down_proj.weight_scale.fill_(0.02)
            mlp.down_proj.input_scale.fill_(0.01)
        for projection in (mlp.gate_up_proj, mlp.down_proj):
            projection.quant_method.process_weights_after_loading(projection)

        x = torch.randn(
            (16, _HIDDEN_SIZE),
            device="cuda",
            dtype=torch.float16,
            generator=generator,
        )
        quantized_x, x_scale = scaled_fp8_quant(x, mlp.gate_up_proj.input_scale)
        prequantized_x = quantized_x, x_scale, x.dtype
        with torch.inference_mode(), get_parallel().override(tp_group=object()):
            gate_up, _ = mlp.gate_up_proj(prequantized_x)
            activation = mlp.act_fn(gate_up)
            quantized_activation, activation_scale = scaled_fp8_quant(
                activation, mlp.down_proj.input_scale
            )
            expected, _ = mlp.down_proj(
                (quantized_activation, activation_scale, activation.dtype)
            )
            self.assertEqual(
                mlp.dual_gemm.mode,
                DualGemmQuantMode.STATIC_PER_TENSOR,
            )
            with (
                patch(
                    "sglang.kernels.ops.quantization.fp8_kernel.scaled_fp8_quant",
                    side_effect=AssertionError("MLP requantized its input"),
                ),
                patch(
                    "sglang.srt.layers.quantization.fp8_utils.static_quant_fp8",
                    side_effect=AssertionError("down projection requantized its input"),
                ),
                patch(
                    "sglang.srt.layers.quantization.fp8_utils._apply_fallback_scaled_mm",
                    side_effect=AssertionError(
                        "down projection used the unfused scaling fallback"
                    ),
                ),
            ):
                actual = mlp(prequantized_x)

        torch.testing.assert_close(actual, expected, rtol=1e-1, atol=5e-1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDualGemmSplitGateUp(CustomTestCase):
    def test_split_gate_up_keeps_dual_gemm_off(self):
        """A Qwen2MoeMLP with gate_up_proj None builds on CUDA and forwards the split layers."""
        with _quack_prefill_gate(64):
            mlp, generator = _make_qwen2_moe_split_mlp()
        self.assertIsNone(mlp.gate_up_proj)
        self.assertFalse(mlp.dual_gemm.enabled)
        self.assertIsNone(mlp.dual_gemm.mode)
        self.assertIsNone(mlp.dual_gemm.quack_prefill_min_tokens)
        x = torch.randn(
            (256, _HIDDEN_SIZE),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        with (
            torch.inference_mode(),
            get_parallel().override(tp_group=object()),
            _forward_mode(ForwardMode.EXTEND),
        ):
            gate, _ = mlp.gate_proj(x)
            up, _ = mlp.up_proj(x)
            expected, _ = mlp.down_proj(mlp.act_fn(torch.cat((gate, up), dim=-1)))
            with patch(
                "sglang.kernels.ops.gemm.dual_gemm_swiglu_quack_prefill",
                side_effect=AssertionError(
                    "QuACK prefill GEMM used without gate_up_proj"
                ),
            ):
                actual = mlp(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestQuackSwigluSm90(CustomTestCase):
    """SM90 has no decode dual GEMM; the QuACK SwiGLU opt-in takes gated prefill batches only."""

    @classmethod
    def setUpClass(cls):
        if not current_arch().is_sm(9, 0):
            raise unittest.SkipTest("NVIDIA SM90 required")

    def _make(self, mlp_fn):
        with _quack_prefill_gate(64):
            return mlp_fn()

    def test_token_gate_and_parity(self):
        for mlp_fn in (_make_llama_mlp, _make_qwen2_mlp):
            mlp, generator = self._make(mlp_fn)
            self.assertIsNone(mlp.dual_gemm.mode)
            x = torch.randn(
                (256, _HIDDEN_SIZE),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
            execution = SimpleNamespace(
                deterministic=SimpleNamespace(rl_on_policy_target=None)
            )
            with (
                torch.inference_mode(),
                get_parallel().override(tp_group=object()),
                patch("sglang.srt.models.qwen2.get_exec", return_value=execution),
                _forward_mode(ForwardMode.EXTEND),
            ):
                self.assertIsNone(mlp.dual_gemm.select(x[:63], mlp.gate_up_proj))
                self.assertIsNotNone(mlp.dual_gemm.select(x[:64], mlp.gate_up_proj))
                for m in (63, 64, 256):
                    gate_up, _ = mlp.gate_up_proj(x[:m])
                    expected, _ = mlp.down_proj(mlp.act_fn(gate_up))
                    torch.testing.assert_close(
                        mlp(x[:m]), expected, rtol=2e-2, atol=2.5e-1
                    )

    def test_on_by_default(self):
        """No env flag: bf16 prefill takes QuACK at the default gate."""
        from sglang.srt.layers.dual_gemm import QUACK_PREFILL_MIN_TOKENS

        mlp, _ = _make_llama_mlp()
        self.assertIsNone(mlp.dual_gemm.mode)
        self.assertEqual(
            mlp.dual_gemm.quack_prefill_min_tokens, QUACK_PREFILL_MIN_TOKENS
        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestQuackGatedPrefillMoreMlps(CustomTestCase):
    """Qwen2MoeMLP (SwiGLU) and Gemma3MLP (GeGLU) take the SM100 / SM90 QuACK prefill
    path only."""

    @classmethod
    def setUpClass(cls):
        if not (current_arch().is_sm(10) or current_arch().is_sm(9, 0)):
            raise unittest.SkipTest("NVIDIA SM10x or SM90 required")

    def _make(self, mlp_fn):
        with _quack_prefill_gate(64):
            return mlp_fn()

    def test_geglu_kernel_matches_fp32_reference(self):
        from sglang.kernels.ops.gemm import dual_gemm_swiglu_quack_prefill

        generator = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(
            (512, _HIDDEN_SIZE),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        w = (
            torch.randn(
                (2 * _INTERMEDIATE_SIZE, _HIDDEN_SIZE),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.02
        )
        gate, up = (x.float() @ w.float().T).chunk(2, dim=-1)
        expected = torch.nn.functional.gelu(gate, approximate="tanh") * up
        actual = dual_gemm_swiglu_quack_prefill(x, w, "geglu")
        torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)

    def test_token_gate_and_parity(self):
        for mlp_fn in (_make_qwen2_moe_mlp, _make_gemma3_mlp):
            with self.subTest(mlp=mlp_fn.__name__):
                mlp, generator = self._make(mlp_fn)
                # Prefill only: no decode dual GEMM / SM120 mode for these MLPs.
                self.assertIsNone(mlp.dual_gemm.mode)
                self.assertEqual(mlp.dual_gemm.quack_prefill_min_tokens, 64)
                x = torch.randn(
                    (256, _HIDDEN_SIZE),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                with (
                    torch.inference_mode(),
                    get_parallel().override(tp_group=object()),
                    _forward_mode(ForwardMode.EXTEND),
                ):
                    self.assertIsNone(mlp.dual_gemm.select(x[:1], mlp.gate_up_proj))
                    self.assertIsNone(mlp.dual_gemm.select(x[:63], mlp.gate_up_proj))
                    self.assertIsNotNone(mlp.dual_gemm.select(x[:64], mlp.gate_up_proj))
                    for m in (1, 63, 64, 256):
                        gate_up, _ = mlp.gate_up_proj(x[:m])
                        expected, _ = mlp.down_proj(mlp.act_fn(gate_up))
                        torch.testing.assert_close(
                            mlp(x[:m]), expected, rtol=2e-2, atol=2.5e-1
                        )

    def test_forward_honors_act_fn_hooks(self):
        """A hook on act_fn keeps the unfused path at the gate (the fused kernel
        never calls act_fn) and still fires."""
        for mlp_fn in (_make_qwen2_moe_mlp, _make_gemma3_mlp):
            with self.subTest(mlp=mlp_fn.__name__):
                mlp, generator = self._make(mlp_fn)
                x = torch.randn(
                    (256, _HIDDEN_SIZE),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                with (
                    torch.inference_mode(),
                    get_parallel().override(tp_group=object()),
                    _forward_mode(ForwardMode.EXTEND),
                ):
                    calls = []
                    handle = mlp.act_fn.register_forward_hook(
                        lambda *args: calls.append(1)
                    )
                    try:
                        self.assertIsNone(
                            mlp.dual_gemm.select(x, mlp.gate_up_proj, mlp.act_fn)
                        )
                        mlp(x)
                        self.assertEqual(len(calls), 1)
                    finally:
                        handle.remove()
                    self.assertEqual(
                        mlp.dual_gemm.select(x, mlp.gate_up_proj, mlp.act_fn),
                        "prefill",
                    )

    def test_decode_above_token_gate_skips_quack(self):
        """prefill_only: a decode batch above the token gate keeps the unfused path."""
        for mlp_fn in (_make_qwen2_moe_mlp, _make_gemma3_mlp):
            with self.subTest(mlp=mlp_fn.__name__):
                mlp, generator = self._make(mlp_fn)
                x = torch.randn(
                    (256, _HIDDEN_SIZE),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                with (
                    torch.inference_mode(),
                    get_parallel().override(tp_group=object()),
                ):
                    # No published batch, as in decode CUDA-graph capture.
                    self.assertIsNone(mlp.dual_gemm.select(x, mlp.gate_up_proj))
                    for mode in (
                        ForwardMode.DECODE,
                        ForwardMode.TARGET_VERIFY,
                        ForwardMode.IDLE,
                    ):
                        with _forward_mode(mode):
                            self.assertIsNone(mlp.dual_gemm.select(x, mlp.gate_up_proj))
                    with _forward_mode(ForwardMode.DECODE):
                        gate_up, _ = mlp.gate_up_proj(x)
                        expected, _ = mlp.down_proj(mlp.act_fn(gate_up))
                        with patch(
                            "sglang.kernels.ops.gemm.dual_gemm_swiglu_quack_prefill",
                            side_effect=AssertionError(
                                "QuACK prefill GEMM used in decode"
                            ),
                        ):
                            actual = mlp(x)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_moe_shared_expert_keeps_unfused_path(self):
        """A MoE shared expert is a Qwen2MoeMLP with a narrow gate_up, where the QuACK
        prefill GEMM is slower than cuBLAS + silu_and_mul, so the MoE block turns
        its DualGemm off: a prefill batch at the gate keeps the unfused path."""
        from sglang.srt.models.interns2_mobius import InternS2MobiusLayerMlp

        config = SimpleNamespace(
            hidden_size=_HIDDEN_SIZE,
            shared_expert_intermediate_size=_INTERMEDIATE_SIZE,
            hidden_act="silu",
        )
        original_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with (
                get_parallel().override(tp_rank=0, tp_size=1),
                patch("sglang.srt.layers.dual_gemm.get_exec", return_value=_EXECUTION),
                _quack_prefill_gate(64),
            ):
                shared_expert = InternS2MobiusLayerMlp(config, None, "").shared_expert
        finally:
            torch.set_default_dtype(original_dtype)
        x = torch.randn((64, _HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16)
        with (
            torch.inference_mode(),
            get_parallel().override(tp_group=object()),
            _forward_mode(ForwardMode.EXTEND),
        ):
            self.assertIsNone(
                shared_expert.dual_gemm.select(
                    x, shared_expert.gate_up_proj, shared_expert.act_fn
                )
            )


if __name__ == "__main__":
    unittest.main()
