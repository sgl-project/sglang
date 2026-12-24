"""
Usage:
python3 -m unittest test_cpu_graph.TestCPUGraph.test_mmlu_torch_compile_cpu
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.layer_boundary.residual.stream as stream_mod
import sglang.srt.model_executor.cpu_graph_runner as cpu_graph_runner_module
import sglang.srt.model_executor.model_runner_components.cuda_graph_setup as graph_setup
from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_prefill_cuda_graph_batch_sizes,
    handle_cuda_graph_config,
)
from sglang.srt.arg_groups.memory_hook import handle_gpu_memory_settings
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.environ import envs
from sglang.srt.layers.attention.intel_amx_backend import IntelAMXAttnBackend
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.rotary_embedding.utils import rotary_embedding_cpu
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.cpu_graph_runner import (
    CPUGraphRunner,
    _make_compile_wrapper,
    _mark_dynamic,
    cpu_graph_patch_boundary_classes,
    validate_cpu_graph_dp_support,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
    default_prefill_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_forward_context,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_cpu_ids_by_node, kill_process_tree
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    get_tp_cpu_bind,
    intel_amx_benchmark,
    is_in_ci,
    popen_launch_server,
)

register_cpu_ci(est_time=315, suite="extra-tp-test-cpu-intel")


def _make_cpu_graph_runner():
    runner = CPUGraphRunner.__new__(CPUGraphRunner)
    runner.capture_num_tokens = [128, 256, 390]
    runner.disable_padding = False
    runner.prefill_max_num_tokens = 390
    runner.prefill_max_bs = 4
    runner.prefill_graphs = {390: object()}
    runner.prefill_graphs_bs1 = {}
    runner.prefill_dynamic_graph = None
    runner.prefill_dynamic_graph_bs1 = None
    runner.dynamic_prefill_max_tokens = 1024
    runner.capture_hidden_mode = CaptureHiddenMode.NULL
    runner.enable_torch_compile = False
    runner.is_encoder_decoder = False
    return runner


def _make_dummy_attn_backend():
    return SimpleNamespace(
        init_forward_metadata=lambda fb: None,
        init_forward_metadata_replay_cpu_graph=lambda fb: None,
    )


def _make_cpu_prefill_forward_batch(num_tokens=6, batch_size=2):
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        global_forward_mode=ForwardMode.EXTEND,
        batch_size=batch_size,
        input_ids=torch.arange(num_tokens, dtype=torch.int64),
        positions=torch.arange(num_tokens, dtype=torch.int64),
        out_cache_loc=torch.arange(num_tokens, dtype=torch.int64),
        mrope_positions=torch.arange(3 * num_tokens, dtype=torch.int64).reshape(
            3, num_tokens
        ),
        seq_lens=torch.full((batch_size,), num_tokens // batch_size, dtype=torch.int64),
        seq_lens_cpu=torch.full(
            (batch_size,), num_tokens // batch_size, dtype=torch.int64
        ),
        req_pool_indices=torch.arange(batch_size, dtype=torch.int64),
        extend_seq_lens=torch.full(
            (batch_size,), num_tokens // batch_size, dtype=torch.int64
        ),
        extend_prefix_lens=torch.zeros(batch_size, dtype=torch.int64),
        extend_start_loc=torch.zeros(batch_size, dtype=torch.int64),
        seq_lens_sum=num_tokens,
        extend_num_tokens=num_tokens,
        extend_seq_lens_cpu=[num_tokens // batch_size] * batch_size,
        extend_prefix_lens_cpu=[0] * batch_size,
        return_logprob=False,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        return_hidden_states_before_norm=False,
    )


class _MiniTransformerBlock(torch.nn.Module):
    """Minimal transformer block incorporating RoPE, linears, MLP, and layer boundary."""

    def __init__(self):
        super().__init__()
        self.head_size = 128
        self.cos_sin_cache = torch.randn(2048, 128, dtype=torch.bfloat16)
        self.q_proj = torch.nn.Linear(2048, 2048, bias=False, dtype=torch.bfloat16)
        self.k_proj = torch.nn.Linear(2048, 2048, bias=False, dtype=torch.bfloat16)
        self.v_proj = torch.nn.Linear(2048, 2048, bias=False, dtype=torch.bfloat16)
        self.out_proj = torch.nn.Linear(2048, 2048, bias=False, dtype=torch.bfloat16)
        self.mlp_gate = torch.nn.Linear(2048, 4096, bias=False, dtype=torch.bfloat16)
        self.mlp_down = torch.nn.Linear(4096, 2048, bias=False, dtype=torch.bfloat16)

    def forward(self, input_ids, positions, forward_batch):
        # Access active forward context
        _ = get_forward_context()
        q = self.q_proj(input_ids)
        k = self.k_proj(input_ids)
        v = self.v_proj(input_ids)
        q, k = rotary_embedding_cpu(
            positions, q, k, self.head_size, self.cos_sin_cache, is_neox=True
        )
        attn = q * k + v
        hidden = self.out_proj(attn)

        # Layer boundary / residual stream compatibility
        contrib = stream_mod.Contribution(hidden, hidden)
        decl = stream_mod.DeclaredSum("group", complete_sum=lambda x: x + 1.0)
        normed = decl.complete(contrib.value)

        # Non-linear activation & MLP projection
        gate = torch.relu(self.mlp_gate(normed))
        return self.mlp_down(gate) + normed


class TestCPUGraph(CustomTestCase):
    def _resolve_cpu_graph_args(self, **overrides):
        args = ServerArgs(model_path="dummy", device="cpu", **overrides)
        args._model_config = SimpleNamespace(
            is_multimodal=False,
            is_generation=True,
            is_encoder_decoder=False,
            is_mrope=False,
            is_deepseek_v4=False,
            attention_arch=None,
            is_mla=False,
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            head_dim=128,
            num_hidden_layers=32,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        )
        handle_cuda_graph_config(args)
        with (
            patch(
                "sglang.srt.arg_groups.memory_hook.use_mla_backend", return_value=False
            ),
            patch(
                "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                return_value=None,
            ),
        ):
            handle_gpu_memory_settings(args)
        return resolved_view(args)

    def test_cpu_prefill_backend_defaults_to_disabled(self):
        self.assertEqual(default_prefill_backend(), Backend.DISABLED)

    def test_intel_amx_swa_cpu_graph_buffer_isolated_from_eager(self):
        model_runner = SimpleNamespace(
            device=torch.device("cpu"),
            req_to_token_pool=SimpleNamespace(row_width=64, size=2),
            token_to_kv_pool=SimpleNamespace(
                layer_router=SimpleNamespace(
                    routes_to=lambda space: space == IdSpaceKind.SLIDING_WINDOW,
                    layer_ids=lambda: [0],
                ),
                get_value_buffer=lambda layer_id: torch.empty((1, 4)),
            ),
            runner_ids=SimpleNamespace(ids_in=lambda _, locs: locs + 10),
            use_mla_backend=False,
            model_config=SimpleNamespace(context_len=64, num_attention_heads=2),
        )
        exec_ctx = SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=CudaGraphConfig(
                    prefill=PhaseConfig(bs=[4]), decode=PhaseConfig(bs=[4])
                )
            )
        )
        with patch.multiple(
            "sglang.srt.layers.attention.intel_amx_backend",
            get_parallel=lambda: SimpleNamespace(attn_tp_size=1),
            get_spec=lambda: SimpleNamespace(speculative_num_draft_tokens=0),
            get_schedule=lambda: SimpleNamespace(max_prefill_tokens=32),
            get_exec=lambda: exec_ctx,
        ):
            backend = IntelAMXAttnBackend(model_runner)
            backend.init_cpu_graph_state(max_bs=1, max_num_tokens=4)

        buf = backend._cpu_graph_swa_out_cache_loc
        self.assertEqual((backend.max_context_len, buf.numel()), (64, 64))
        snapshot = buf.clone()

        # Eager path stays zero-copy and never touches the pinned graph buffer.
        eager_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=1,
            out_cache_loc=torch.arange(65),
        )
        backend.init_forward_metadata(eager_batch)
        self.assertTrue(torch.equal(buf, snapshot))
        self.assertTrue(
            torch.equal(backend.swa_out_cache_loc, eager_batch.out_cache_loc + 10)
        )

        # CPU graph replay writes in-place into the pinned buffer.
        replay_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=1,
            out_cache_loc=torch.tensor([3, 5]),
        )
        backend.init_forward_metadata_replay_cpu_graph(replay_batch)
        self.assertEqual(backend.swa_out_cache_loc.data_ptr(), buf.data_ptr())
        self.assertTrue(torch.equal(buf[:2], torch.tensor([13, 15])))

    def test_cpu_graph_plain_dp_support_allows_replica_dp(self):
        validate_cpu_graph_dp_support(
            attn_dp_enabled=False,
            require_mlp_tp_gather=False,
            require_mlp_sync=False,
            require_gathered_buffer=False,
            require_attn_tp_gather=False,
        )

    def test_cpu_graph_plain_dp_support_rejects_dp_attention_and_gather(self):
        unsupported_options = (
            "attn_dp_enabled",
            "require_mlp_tp_gather",
            "require_mlp_sync",
            "require_gathered_buffer",
            "require_attn_tp_gather",
        )
        for option in unsupported_options:
            with self.subTest(option=option):
                kwargs = {
                    "attn_dp_enabled": False,
                    "require_mlp_tp_gather": False,
                    "require_mlp_sync": False,
                    "require_gathered_buffer": False,
                    "require_attn_tp_gather": False,
                }
                kwargs[option] = True
                with self.assertRaises(AssertionError):
                    validate_cpu_graph_dp_support(**kwargs)

    def test_cpu_graph_boundary_patch_is_reentrant_and_restores(self):
        import msgspec.structs

        from sglang.srt.layers.layer_boundary import exit as exit_mod
        from sglang.srt.layers.layer_boundary import output as output_mod
        from sglang.srt.layers.layer_boundary import prepare as prepare_mod
        from sglang.srt.layers.layer_boundary import stage as stage_mod
        from sglang.srt.layers.layer_boundary.fusions import allreduce as allreduce_mod
        from sglang.srt.layers.layer_boundary.fusions import cutedsl as cutedsl_mod
        from sglang.srt.layers.layer_boundary.residual import access as access_mod

        patched_refs = [
            (stream_mod, "Contribution", "_DynamoCompatibleContribution"),
            (stream_mod, "DeclaredSum", "_DynamoCompatibleDeclaredSum"),
            (prepare_mod, "DeclaredSum", "_DynamoCompatibleDeclaredSum"),
            (stage_mod, "DeclaredSum", "_DynamoCompatibleDeclaredSum"),
            (stream_mod, "OwedOutput", "_DynamoCompatibleOwedOutput"),
            (access_mod, "OwedOutput", "_DynamoCompatibleOwedOutput"),
            (exit_mod, "ExitDecision", "_DynamoCompatibleExitDecision"),
            (stream_mod, "UnreducedOutput", "_DynamoCompatibleUnreducedOutput"),
            (prepare_mod, "UnreducedOutput", "_DynamoCompatibleUnreducedOutput"),
            (access_mod, "UnreducedOutput", "_DynamoCompatibleUnreducedOutput"),
            (exit_mod, "UnreducedOutput", "_DynamoCompatibleUnreducedOutput"),
            (output_mod, "UnreducedOutput", "_DynamoCompatibleUnreducedOutput"),
            (allreduce_mod, "UnreducedOutput", "_DynamoCompatibleUnreducedOutput"),
            (cutedsl_mod, "UnreducedOutput", "_DynamoCompatibleUnreducedOutput"),
        ]
        original_refs = [
            (module, name, getattr(module, name)) for module, name, _ in patched_refs
        ]
        original_replace = msgspec.structs.replace

        with cpu_graph_runner_module.cpu_graph_patch_boundary_classes():
            capture_refs = [getattr(module, name) for module, name, _ in patched_refs]
            for (module, name, expected_name), actual in zip(
                patched_refs, capture_refs
            ):
                self.assertIs(
                    actual,
                    getattr(cpu_graph_runner_module, expected_name),
                    f"unexpected patched class for {module.__name__}.{name}",
                )

            with cpu_graph_runner_module.cpu_graph_patch_boundary_classes():
                nested_refs = [
                    getattr(module, name) for module, name, _ in patched_refs
                ]
                self.assertEqual(capture_refs, nested_refs)

        self.assertIs(msgspec.structs.replace, original_replace)
        for module, name, original in original_refs:
            self.assertIs(getattr(module, name), original)

        with cpu_graph_runner_module.cpu_graph_patch_boundary_classes():
            replay_refs = [getattr(module, name) for module, name, _ in patched_refs]
            self.assertEqual(capture_refs, replay_refs)

        self.assertIs(msgspec.structs.replace, original_replace)
        for module, name, original in original_refs:
            self.assertIs(getattr(module, name), original)

    def test_prefill_graph_dispatches_inner_language_model(self):
        class ToyLanguageModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Identity()])

            def forward(self, input_ids, positions, forward_batch, input_embeds=None):
                return input_embeds if input_embeds is not None else input_ids

        class ToyOuterModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = ToyLanguageModel()
                self.pp_group = SimpleNamespace(is_last_rank=True)

            def forward(self, input_ids, positions, forward_batch):
                return self.model(
                    input_ids=None,
                    positions=positions,
                    forward_batch=forward_batch,
                    input_embeds=input_ids,
                )

        runner = CPUGraphRunner.__new__(CPUGraphRunner)
        runner.is_generation = True
        runner.model_runner = SimpleNamespace(model=ToyOuterModel())
        inner_model = runner._get_prefill_graph_model()
        original_forward = inner_model.forward
        dispatcher = cpu_graph_runner_module._install_prefill_forward_dispatcher(
            inner_model
        )
        compiled_calls = []

        def compiled_forward(*args, **kwargs):
            compiled_calls.append((args, kwargs))
            return kwargs["input_embeds"] + 1

        input_ids = torch.ones(2)
        positions = torch.zeros(2)
        forward_batch = SimpleNamespace()
        eager_output = runner.model_runner.model(input_ids, positions, forward_batch)
        with cpu_graph_runner_module._use_prefill_forward(dispatcher, compiled_forward):
            output = runner.model_runner.model(input_ids, positions, forward_batch)

        self.assertTrue(torch.equal(eager_output, input_ids))
        self.assertTrue(torch.equal(output, torch.ones(2) + 1))
        self.assertEqual(len(compiled_calls), 1)
        self.assertIs(runner.model_runner.model.model, inner_model)
        self.assertIs(inner_model.forward, dispatcher)
        self.assertIs(dispatcher.original_forward.__self__, original_forward.__self__)
        self.assertIs(dispatcher.original_forward.__func__, original_forward.__func__)

    def test_prefill_dispatcher_is_stable_for_decode_compile(self):
        class ToyLanguageModel(torch.nn.Module):
            def forward(self, input_ids, positions, forward_batch):
                return input_ids.sin() + positions

        class ToyOuterModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = ToyLanguageModel()

            def forward(self, input_ids, positions, forward_batch):
                return self.model(input_ids, positions, forward_batch)

        model = ToyOuterModel()
        cpu_graph_runner_module._install_prefill_forward_dispatcher(model.model)
        compile_count = 0

        def backend(graph_module, example_inputs):
            nonlocal compile_count
            compile_count += 1
            return graph_module.forward

        compiled = torch.compile(model, backend=backend, dynamic=True)
        for num_tokens in (4, 7, 9, 4):
            input_ids = torch.arange(num_tokens, dtype=torch.float32)
            output = compiled(
                input_ids,
                torch.ones(num_tokens),
                SimpleNamespace(),
            )
            self.assertTrue(torch.allclose(output, input_ids.sin() + 1))

        self.assertEqual(compile_count, 1)

    def test_cpu_graph_transformer_layer_has_no_graph_break(self):
        model = _MiniTransformerBlock()

        num_tokens = 8
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.randn(num_tokens, 2048, dtype=torch.bfloat16),
            positions=torch.arange(num_tokens, dtype=torch.int64),
            seq_lens=torch.tensor([num_tokens], dtype=torch.int64),
            out_cache_loc=torch.arange(num_tokens, dtype=torch.int64),
            req_pool_indices=torch.tensor([0], dtype=torch.int64),
            seq_lens_sum=num_tokens,
        )

        with cpu_graph_patch_boundary_classes():
            with forward_context(ForwardContext(attn_backend=None), forward_batch=fb):
                explanation = torch._dynamo.explain(model)(
                    fb.input_ids, fb.positions, fb
                )

        self.assertEqual(
            explanation.graph_count,
            1,
            f"Expected exactly 1 compiled graph, got {explanation.graph_count}. "
            f"Break reasons: {explanation.break_reasons}",
        )
        self.assertEqual(
            len(explanation.break_reasons),
            0,
            f"Unexpected graph break(s) detected: {explanation.break_reasons}",
        )

    def test_gemma_cpu_ops_have_fake_tensor_implementations(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        op_names = (
            "gemma4_fused_routing_cpu",
            "gemma_routing_post_topk_cpu",
            "gemma_qkv_rmsnorm_cpu",
            "gemma_rmsnorm_residual_scalar_cpu",
            "gemma_dual_rmsnorm_residual_scalar_cpu",
        )
        missing_ops = [
            name for name in op_names if not hasattr(torch.ops.sgl_kernel, name)
        ]
        if missing_ops:
            self.skipTest(f"CPU kernel does not provide Gemma ops: {missing_ops}")

        cpu_graph_runner_module.register_fake_ops(tp_size=1)
        with FakeTensorMode():
            gating_output = torch.empty((2, 8), dtype=torch.bfloat16)
            expert_scale = torch.empty((8,), dtype=torch.bfloat16)
            weights, ids = torch.ops.sgl_kernel.gemma4_fused_routing_cpu(
                gating_output, expert_scale, 2
            )
            self.assertEqual(weights.shape, (2, 2))
            self.assertEqual(weights.dtype, torch.float32)
            self.assertEqual(ids.shape, (2, 2))
            self.assertEqual(ids.dtype, torch.int32)

            topk_logits = torch.empty((2, 2), dtype=torch.bfloat16)
            topk_ids = torch.empty((2, 2), dtype=torch.int64)
            weights, ids = torch.ops.sgl_kernel.gemma_routing_post_topk_cpu(
                topk_logits, topk_ids, expert_scale
            )
            self.assertEqual(weights.shape, (2, 2))
            self.assertEqual(weights.dtype, torch.float32)
            self.assertEqual(ids.shape, (2, 2))
            self.assertEqual(ids.dtype, torch.int32)

            q = torch.empty((2, 32), dtype=torch.bfloat16)
            k = torch.empty((2, 16), dtype=torch.bfloat16)
            v = torch.empty_like(k)
            q_weight = torch.empty((8,), dtype=torch.bfloat16)
            k_weight = torch.empty_like(q_weight)
            self.assertIsNone(
                torch.ops.sgl_kernel.gemma_qkv_rmsnorm_cpu(
                    q, k, v, q_weight, k_weight, 4, 2, 8, 1e-6
                )
            )

            input = torch.empty((2, 16), dtype=torch.bfloat16)
            weight = torch.empty((16,), dtype=torch.bfloat16)
            residual = torch.empty_like(input)
            scalar = torch.ones((1,), dtype=torch.float32)
            output = torch.ops.sgl_kernel.gemma_rmsnorm_residual_scalar_cpu(
                input, weight, residual, scalar, 1e-6
            )
            self.assertEqual(output.shape, input.shape)
            self.assertEqual(output.dtype, input.dtype)

            output = torch.ops.sgl_kernel.gemma_dual_rmsnorm_residual_scalar_cpu(
                input, weight, input, weight, weight, residual, scalar, 1e-6, 1e-6, 1e-6
            )
            self.assertEqual(output.shape, input.shape)
            self.assertEqual(output.dtype, input.dtype)

    def test_cpu_graph_dynamic_shapes_have_no_unexpected_recompilation(self):
        model = _MiniTransformerBlock()

        compile_count = [0]

        def count_backend(graph_module, example_inputs):
            compile_count[0] += 1
            return graph_module.forward

        with cpu_graph_patch_boundary_classes():
            # A. Prefill dynamic token sequence length changes (8 -> 16 -> 24 -> 8)
            torch._dynamo.reset()
            compile_count[0] = 0
            compiled_prefill = torch.compile(model, backend=count_backend, dynamic=True)
            for n in (8, 16, 24, 8):
                fb = ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=1,
                    input_ids=torch.randn(n, 2048, dtype=torch.bfloat16),
                    positions=torch.arange(n, dtype=torch.int64),
                    seq_lens=torch.tensor([n], dtype=torch.int64),
                    out_cache_loc=torch.arange(n, dtype=torch.int64),
                    req_pool_indices=torch.tensor([0], dtype=torch.int64),
                    seq_lens_sum=n,
                )
                _mark_dynamic(fb.input_ids, fb.positions, max_value=64)
                with forward_context(
                    ForwardContext(attn_backend=None), forward_batch=fb
                ):
                    _ = compiled_prefill(fb.input_ids, fb.positions, fb)
                self.assertEqual(
                    compile_count[0],
                    1,
                    f"Unexpected recompile on prefill token count {n}: count={compile_count[0]}",
                )

            # B. Decode dynamic batch size changes (2 -> 3 -> 4 -> 2)
            torch._dynamo.reset()
            compile_count[0] = 0
            compiled_decode = torch.compile(model, backend=count_backend, dynamic=True)
            for bs in (2, 3, 4, 2):
                fb = ForwardBatch(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=bs,
                    input_ids=torch.randn(bs, 2048, dtype=torch.bfloat16),
                    positions=torch.zeros(bs, dtype=torch.int64),
                    seq_lens=torch.ones(bs, dtype=torch.int64),
                    out_cache_loc=torch.arange(bs, dtype=torch.int64),
                    req_pool_indices=torch.arange(bs, dtype=torch.int64),
                    seq_lens_sum=bs,
                )
                _mark_dynamic(fb.input_ids, fb.positions, max_value=16)
                with forward_context(
                    ForwardContext(attn_backend=None), forward_batch=fb
                ):
                    _ = compiled_decode(fb.input_ids, fb.positions, fb)
                self.assertEqual(
                    compile_count[0],
                    1,
                    f"Unexpected recompile on decode batch size {bs}: count={compile_count[0]}",
                )

    def test_dynamic_decode_initializes_metadata_before_marking_swa_locations(self):
        runner = _make_cpu_graph_runner()
        runner.disable_padding, runner.max_bs = True, 2
        runner.graphs = runner.graphs_cross = {}
        runner.dynamic_decode_max_bs, runner.enable_torch_compile = 8, True
        runner._prefill_uses_eager_logits_tail = False
        runner.prefill_dynamic_batch_template = None
        events, axes = [], []
        backend = SimpleNamespace(swa_out_cache_loc=None)

        def init_metadata(batch):
            backend.swa_out_cache_loc = torch.empty(4, dtype=torch.int64)
            events.append("metadata")

        backend.init_forward_metadata_replay_cpu_graph = init_metadata
        runner.model_runner = SimpleNamespace(attn_backend=backend)
        runner.decode_dynamic_graphs = {True: lambda *args: events.append("graph")}
        runner.decode_dynamic_batch_templates = {}
        batch = _make_cpu_prefill_forward_batch(num_tokens=3, batch_size=1)
        batch.forward_mode, batch.batch_size = ForwardMode.DECODE, 3
        mark = lambda tensor, dim, max_value=None: (
            (events.append("mark"), axes.append((dim, max_value)))
            if tensor is backend.swa_out_cache_loc
            else None
        )
        with patch.object(cpu_graph_runner_module, "_mark_dynamic_axis", mark):
            runner.execute(batch)
        self.assertEqual(events, ["metadata", "mark", "graph"])
        self.assertEqual(axes, [(0, 8)])

        for dynamic in (False, True):
            events.clear()
            axes.clear()
            batch = _make_cpu_prefill_forward_batch(num_tokens=6, batch_size=2)
            previous = backend.swa_out_cache_loc
            with patch.object(cpu_graph_runner_module, "_mark_dynamic_axis", mark):
                runner._run_prefill_once(
                    lambda *args: None, batch, dynamic_token_axis=dynamic
                )
            self.assertIsNot(backend.swa_out_cache_loc, previous)
            self.assertEqual(events, ["metadata", "mark"] if dynamic else ["metadata"])
            self.assertEqual(axes, [(0, 1024)] if dynamic else [])

    def test_cpu_graph_default_decode_buckets_are_generated(self):
        args = self._resolve_cpu_graph_args()

        self.assertEqual(args.cuda_graph_config.decode.bs[-1], 32)
        self.assertEqual(args.cuda_graph_config.decode.max_bs, 32)
        self.assertEqual(args.torch_compile_max_bs, 32)
        self.assertEqual(args.cuda_graph_config.prefill.backend, Backend.DISABLED)

    def test_cpu_prefill_graph_requires_explicit_full_backend(self):
        args = self._resolve_cpu_graph_args(
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(backend=Backend.FULL, max_bs=512)
            )
        )

        self.assertEqual(args.cuda_graph_config.prefill.backend, Backend.FULL)
        self.assertEqual(
            args.cuda_graph_config.prefill.bs,
            generate_prefill_cuda_graph_batch_sizes(
                args.cuda_graph_config.prefill.max_bs
            ),
        )

    def test_cpu_decode_graph_size_options_have_expected_precedence(self):
        args = self._resolve_cpu_graph_args(torch_compile_max_bs=4)
        self.assertEqual(args.torch_compile_max_bs, 4)
        self.assertEqual(args.cuda_graph_config.decode.max_bs, 4)
        self.assertEqual(args.cuda_graph_config.decode.bs[-1], 4)

        args = self._resolve_cpu_graph_args(
            cuda_graph_bs_decode=[1, 2, 4],
        )
        self.assertEqual(args.torch_compile_max_bs, 4)
        self.assertEqual(args.cuda_graph_config.decode.max_bs, 4)
        self.assertEqual(args.cuda_graph_config.decode.bs, [1, 2, 4])

        # Explicit decode.max_bs overrides default torch_compile_max_bs (32)
        args = self._resolve_cpu_graph_args(
            cuda_graph_config=CudaGraphConfig(decode=PhaseConfig(max_bs=4))
        )
        self.assertEqual(args.torch_compile_max_bs, 4)
        self.assertEqual(args.cuda_graph_config.decode.max_bs, 4)
        self.assertEqual(args.cuda_graph_config.decode.bs[-1], 4)

        args = self._resolve_cpu_graph_args(
            cuda_graph_config=CudaGraphConfig(decode=PhaseConfig(max_bs=64))
        )
        self.assertEqual(args.torch_compile_max_bs, 64)
        self.assertEqual(args.cuda_graph_config.decode.max_bs, 64)
        self.assertEqual(args.cuda_graph_config.decode.bs[-1], 64)

    def test_fused_experts_cpu_fake_dispatch_omits_optional_activation(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        cpu_graph_runner_module.register_fake_ops(1)
        hidden = torch.randn(2, 64, dtype=torch.bfloat16)
        w1 = torch.randn(4, 64, 128, dtype=torch.bfloat16)
        w2 = torch.randn(4, 128, 64, dtype=torch.bfloat16)
        topk_weights = torch.ones(2, 2, dtype=torch.float32)
        topk_ids = torch.zeros(2, 2, dtype=torch.int32)

        with FakeTensorMode(allow_non_fake_inputs=True):
            out = torch.ops.sgl_kernel.fused_experts_cpu(
                hidden,
                w1,
                w2,
                topk_weights,
                topk_ids,
                False,
                0,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                True,
            )
            self.assertEqual(out.shape, hidden.shape)
            self.assertEqual(out.dtype, torch.bfloat16)

    @staticmethod
    def _patch_graph_setup_context(
        *,
        enable_torch_compile: bool = True,
        prefill_backend: Backend = Backend.FULL,
        decode_backend: Backend = Backend.FULL,
        prefill_max_bs: int = 128,
        decode_max_bs: int = 4,
    ):
        from contextlib import ExitStack

        import sglang.srt.model_executor.cuda_graph_config as cuda_graph_config_mod

        exec_ctx = SimpleNamespace(
            moe=SimpleNamespace(enable_paged_experts=False),
            graph=SimpleNamespace(
                cuda_graph_config=CudaGraphConfig(
                    prefill=PhaseConfig(backend=prefill_backend, max_bs=prefill_max_bs),
                    decode=PhaseConfig(backend=decode_backend, max_bs=decode_max_bs),
                )
            ),
        )
        flags_ctx = SimpleNamespace(
            capture=SimpleNamespace(enable_torch_compile=enable_torch_compile)
        )
        model_ctx = SimpleNamespace(model_impl="auto")

        stack = ExitStack()
        stack.enter_context(
            patch.object(graph_setup, "get_flags", return_value=flags_ctx)
        )
        stack.enter_context(
            patch.object(graph_setup, "get_model", return_value=model_ctx)
        )
        stack.enter_context(
            patch.object(graph_setup, "get_exec", return_value=exec_ctx)
        )
        stack.enter_context(
            patch.object(cuda_graph_config_mod, "get_exec", return_value=exec_ctx)
        )
        return stack

    def test_cpu_graph_rejects_unsupported_backends(self):
        model_runner = SimpleNamespace(
            device="cpu",
            is_generation=True,
            is_draft_worker=False,
            spec_algorithm=SimpleNamespace(is_speculative=lambda: False),
            _uses_cpu_graph_attention_backend=lambda: True,
        )
        with self._patch_graph_setup_context(
            prefill_backend=Backend.BREAKABLE,
            decode_backend=Backend.BREAKABLE,
        ):
            with self.assertRaisesRegex(
                ValueError, "Unsupported CPU prefill graph backend"
            ):
                graph_setup.capture_prefill_graph(
                    model_runner=model_runner,
                    eager_runner=object(),
                )
            with self.assertRaisesRegex(
                ValueError, "Unsupported CPU decode graph backend"
            ):
                graph_setup.capture_decode_graph(
                    model_runner=model_runner,
                )

    def test_cpu_graph_prefill_only_operation(self):
        model_runner = SimpleNamespace(
            device="cpu",
            is_generation=True,
            is_draft_worker=False,
            spec_algorithm=SimpleNamespace(is_speculative=lambda: False),
            _uses_cpu_graph_attention_backend=lambda: True,
            prefill_cuda_graph_runner=None,
        )
        with (
            self._patch_graph_setup_context(
                prefill_backend=Backend.FULL,
                decode_backend=Backend.DISABLED,
            ),
            patch.object(graph_setup, "CPUGraphRunner", return_value=object()),
        ):
            prefill_cap = graph_setup.capture_prefill_graph(
                model_runner=model_runner,
                eager_runner=object(),
            )
            self.assertIsNotNone(prefill_cap.runner)
            model_runner.prefill_cuda_graph_runner = prefill_cap.runner

            decode_cap = graph_setup.capture_decode_graph(
                model_runner=model_runner,
                prefill_runner=prefill_cap.runner,
            )
            # When decode is disabled, decode runner should be None
            self.assertIsNone(decode_cap.runner)

    def test_cpu_graph_backend_phase_matrix(self):
        class MockCPUGraphRunner(CPUGraphRunner):
            def __init__(self, *args, **kwargs):
                pass

        for prefill_b in (Backend.FULL, Backend.DISABLED):
            for decode_b in (Backend.FULL, Backend.DISABLED):
                model_runner = SimpleNamespace(
                    device="cpu",
                    is_generation=True,
                    is_draft_worker=False,
                    spec_algorithm=SimpleNamespace(is_speculative=lambda: False),
                    _uses_cpu_graph_attention_backend=lambda: True,
                    prefill_cuda_graph_runner=None,
                    server_args=SimpleNamespace(
                        model_impl="auto", disaggregation_mode="null"
                    ),
                    model_config=SimpleNamespace(is_encoder_decoder=False),
                )
                with (
                    self._patch_graph_setup_context(
                        prefill_backend=prefill_b,
                        decode_backend=decode_b,
                    ),
                    patch.object(graph_setup, "CPUGraphRunner", MockCPUGraphRunner),
                ):
                    p_cap = graph_setup.capture_prefill_graph(
                        model_runner=model_runner, eager_runner=object()
                    )
                    model_runner.prefill_cuda_graph_runner = p_cap.runner
                    d_cap = graph_setup.capture_decode_graph(
                        model_runner=model_runner, prefill_runner=p_cap.runner
                    )

                    if prefill_b == Backend.FULL:
                        self.assertIsInstance(p_cap.runner, MockCPUGraphRunner)
                    else:
                        self.assertIsNone(p_cap.runner)

                    if decode_b == Backend.FULL:
                        self.assertIsInstance(d_cap.runner, MockCPUGraphRunner)
                    else:
                        self.assertIsNone(d_cap.runner)

                    if prefill_b == Backend.FULL and decode_b == Backend.FULL:
                        self.assertIs(p_cap.runner, d_cap.runner)

    def test_cpu_graph_compile_backend_can_be_customized(self):
        from sglang.srt.model_executor.cpu_graph_runner import patch_model

        class ToyModel(torch.nn.Module):
            def forward(self, x):
                return x + 1.0

        model = ToyModel()
        dummy_tp = SimpleNamespace(ca_comm=None)
        inp = torch.tensor([2.0])

        for backend_name in ("inductor", "eager"):
            with envs.SGLANG_CPU_GRAPH_COMPILE_BACKEND.override(backend_name):
                with patch_model(
                    model, enable_compile=True, tp_group=dummy_tp, dynamic=False
                ) as compiled_fwd:
                    out = compiled_fwd(inp)
                    self.assertEqual(out.item(), 3.0)

    def test_cpu_prefill_graph_requires_intel_amx_and_torch_compile(self):
        eager_runner = object()
        model_runner = SimpleNamespace(
            device="cpu",
            is_draft_worker=False,
            prefill_attention_backend_str="intel_amx",
            decode_attention_backend_str="intel_amx",
            _uses_cpu_graph_attention_backend=lambda: True,
        )

        with (
            self._patch_graph_setup_context(),
            patch.object(graph_setup, "CPUGraphRunner", return_value=eager_runner),
        ):
            capture = graph_setup.capture_prefill_graph(
                model_runner=model_runner,
                eager_runner=object(),
            )

        self.assertIs(capture.runner, eager_runner)

        model_runner._uses_cpu_graph_attention_backend = lambda: False
        with (
            self._patch_graph_setup_context(),
            patch.object(graph_setup, "CPUGraphRunner", return_value=eager_runner),
        ):
            capture = graph_setup.capture_prefill_graph(
                model_runner=model_runner,
                eager_runner=eager_runner,
            )

        self.assertIsNone(capture.runner)

    def test_encoder_decoder_decode_graph_reuses_cpu_runner(self):
        cpu_graph_runner = CPUGraphRunner.__new__(CPUGraphRunner)
        model_runner = SimpleNamespace(
            device="cpu",
            is_generation=True,
            is_draft_worker=False,
            spec_algorithm=SimpleNamespace(is_speculative=lambda: False),
            _uses_cpu_graph_attention_backend=lambda: True,
            server_args=SimpleNamespace(
                model_impl="auto",
                disaggregation_mode="null",
            ),
            model_config=SimpleNamespace(is_encoder_decoder=True),
        )

        with self._patch_graph_setup_context(
            prefill_backend=Backend.DISABLED,
            decode_backend=Backend.FULL,
        ):
            capture = graph_setup.capture_decode_graph(
                model_runner=model_runner,
                prefill_runner=cpu_graph_runner,
            )

        self.assertIs(capture.runner, cpu_graph_runner)

    def test_prefill_padding_bucket_uses_ratio_and_token_limits(self):
        runner = _make_cpu_graph_runner()

        self.assertEqual(runner._get_prefill_padding_bucket(325), 390)
        self.assertEqual(runner._get_prefill_padding_bucket(324), None)
        self.assertEqual(runner._get_prefill_padding_bucket(100), 128)

        runner.disable_padding = True
        self.assertIsNone(runner._get_prefill_padding_bucket(325))

    def test_prefill_dummy_batch_splits_tokens_and_uses_kernel_dtypes(self):
        runner = _make_cpu_graph_runner()
        runner.device = torch.device("cpu")
        runner.model_runner = SimpleNamespace(
            model=SimpleNamespace(is_mrope_enabled=False),
            model_config=SimpleNamespace(model_is_mrope=False),
            spec_algorithm=object(),
        )

        with patch.object(
            cpu_graph_runner_module, "enable_num_token_non_padded", return_value=False
        ):
            batch = runner._build_prefill_dummy_forward_batch(num_tokens=7, bs=3)

        self.assertEqual(batch.batch_size, 3)
        self.assertEqual(batch.extend_num_tokens, 7)
        self.assertEqual(batch.input_ids.shape, (7,))
        self.assertEqual(batch.extend_seq_lens.tolist(), [2, 2, 3])
        self.assertEqual(batch.extend_start_loc.tolist(), [0, 2, 4])
        self.assertEqual(batch.positions.tolist(), [0, 1, 0, 1, 0, 1, 2])
        self.assertEqual(batch.extend_seq_lens.dtype, torch.int32)
        self.assertEqual(batch.extend_start_loc.dtype, torch.int32)
        self.assertIsNone(batch.num_token_non_padded)

    def test_dynamic_prefill_axes_use_configured_token_bound(self):
        runner = CPUGraphRunner.__new__(CPUGraphRunner)
        runner.prefill_max_bs = 4
        runner.dynamic_prefill_max_tokens = 1024
        forward_batch = SimpleNamespace(
            req_pool_indices=torch.zeros(2, dtype=torch.int64),
            seq_lens=torch.zeros(2, dtype=torch.int64),
            seq_lens_cpu=torch.zeros(2, dtype=torch.int64),
            extend_seq_lens=torch.zeros(2, dtype=torch.int32),
            extend_prefix_lens=torch.zeros(2, dtype=torch.int32),
            extend_start_loc=torch.zeros(2, dtype=torch.int32),
            input_ids=torch.zeros(512, dtype=torch.int64),
            positions=torch.zeros(512, dtype=torch.int64),
            out_cache_loc=torch.zeros(512, dtype=torch.int64),
            mrope_positions=None,
        )

        with patch.object(cpu_graph_runner_module, "_mark_dynamic") as mark_dynamic:
            runner._mark_dynamic_token_axis(forward_batch)

        mark_dynamic.assert_called_once_with(
            forward_batch.input_ids,
            forward_batch.positions,
            forward_batch.out_cache_loc,
            max_value=1024,
        )

        with patch.object(cpu_graph_runner_module, "_mark_dynamic") as mark_dynamic:
            runner._mark_dynamic_request_axis(forward_batch)

        mark_dynamic.assert_called_once_with(
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            forward_batch.seq_lens_cpu,
            forward_batch.extend_seq_lens,
            forward_batch.extend_prefix_lens,
            forward_batch.extend_start_loc,
            max_value=4,
        )

    def test_dynamic_decode_axes_use_request_pool_bound(self):
        runner = CPUGraphRunner.__new__(CPUGraphRunner)
        runner.dynamic_decode_max_bs = 8
        forward_batch = SimpleNamespace(
            input_ids=torch.zeros(4, dtype=torch.int64),
            positions=torch.zeros(4, dtype=torch.int64),
            mrope_positions=torch.zeros(3, 4, dtype=torch.int64),
        )

        with patch.object(
            cpu_graph_runner_module, "_mark_dynamic_axis"
        ) as mark_dynamic_axis:
            runner._mark_dynamic_decode_inputs(forward_batch)

        self.assertEqual(mark_dynamic_axis.call_count, 3)
        for call in mark_dynamic_axis.call_args_list:
            self.assertEqual(call.kwargs, {"max_value": 8})

    def test_prefill_padding_trims_full_hidden_states(self):
        runner = _make_cpu_graph_runner()
        runner.capture_num_tokens = [8]
        runner.prefill_max_num_tokens = 8
        runner.prefill_graphs = {8: object()}
        forward_batch = _make_cpu_prefill_forward_batch()
        captured_batch = []

        def run_prefill_once(compiled_fn, batch):
            del compiled_fn
            captured_batch.append(batch)
            return LogitsProcessorOutput(
                next_token_logits=torch.zeros(2, 4),
                hidden_states=torch.arange(8 * 3, dtype=torch.float32).reshape(8, 3),
            )

        with patch.object(
            CPUGraphRunner, "_run_prefill_once", side_effect=run_prefill_once
        ):
            output = runner._execute_prefill_graph(forward_batch)

        self.assertEqual(output.hidden_states.shape, (6, 3))
        self.assertEqual(captured_batch[0].input_ids.shape, (8,))
        self.assertEqual(captured_batch[0].positions.shape, (8,))
        self.assertEqual(captured_batch[0].out_cache_loc.shape, (8,))
        self.assertTrue(
            torch.equal(captured_batch[0].input_ids[:6], forward_batch.input_ids)
        )
        self.assertTrue(torch.equal(captured_batch[0].input_ids[6:], torch.zeros(2)))
        self.assertEqual(forward_batch.input_ids.shape, (6,))

    def test_dynamic_decode_graph_is_selected_for_uncaptured_batch(self):
        runner = CPUGraphRunner.__new__(CPUGraphRunner)
        runner.is_encoder_decoder = False
        runner.graphs = {2: object()}
        runner.graphs_cross = {}
        runner.disable_padding = True
        runner.max_bs = 2
        runner.enable_dynamic_graph = True
        runner.decode_dynamic_graphs = {True: object()}
        runner.capture_hidden_mode = CaptureHiddenMode.NULL

        forward_batch = SimpleNamespace(
            batch_size=3,
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )

        self.assertTrue(runner.can_run_graph(forward_batch))

    def test_encoder_decoder_without_prefill_skips_decode_rewarm(self):
        runner = CPUGraphRunner.__new__(CPUGraphRunner)
        runner.is_generation = True
        runner.enable_dynamic_graph = True
        runner.enable_torch_compile = True
        runner.is_encoder_decoder = True
        runner.capture_num_tokens = []
        runner.decode_dynamic_graphs = {}
        runner.model_runner = SimpleNamespace(token_to_kv_pool=None)

        with (
            patch.object(
                runner,
                "_compile_decode_dynamic_graph",
                side_effect=lambda skip_cross_attention: skip_cross_attention,
            ) as compile_graph,
            patch.object(runner, "_rewarm_decode_dynamic_graphs") as rewarm,
        ):
            runner._compile_decode_dynamic_graphs()

        self.assertEqual(compile_graph.call_count, 2)
        self.assertEqual(
            [call.kwargs for call in compile_graph.call_args_list],
            [
                {"skip_cross_attention": True},
                {"skip_cross_attention": False},
            ],
        )
        rewarm.assert_not_called()

    def test_dynamic_prefill_graph_is_selected_for_uncaptured_tokens(self):
        runner = _make_cpu_graph_runner()
        runner.prefill_dynamic_graph = object()
        runner.prefill_dynamic_batch_template = None
        runner.enable_torch_compile = False
        forward_batch = _make_cpu_prefill_forward_batch(num_tokens=129)
        selected = []

        def run_prefill_once(compiled_fn, batch, **kwargs):
            selected.append((compiled_fn, batch, kwargs))
            return object()

        with patch.object(runner, "_run_prefill_once", side_effect=run_prefill_once):
            runner._execute_prefill_graph(forward_batch)

        self.assertIs(selected[0][0], runner.prefill_dynamic_graph)
        self.assertIs(selected[0][1], forward_batch)
        self.assertEqual(selected[0][2], {"dynamic_token_axis": True})

    def test_prefill_padding_bucket_is_preferred_over_dynamic_fallback(self):
        runner = _make_cpu_graph_runner()
        padded_graph = object()
        dynamic_graph = object()
        runner.prefill_graphs = {256: padded_graph}
        runner.prefill_dynamic_graph = dynamic_graph
        runner.prefill_dynamic_batch_template = None
        runner.enable_torch_compile = False

        # 240 tokens can be padded to 256 (diff 16 <= 64 and <= 0.20)
        forward_batch = _make_cpu_prefill_forward_batch(num_tokens=240)
        selected = []

        def run_prefill_once(compiled_fn, batch):
            selected.append((compiled_fn, batch))
            return object()

        with patch.object(runner, "_run_prefill_once", side_effect=run_prefill_once):
            runner._execute_prefill_graph(forward_batch)

        # Should select the padded static bucket, NOT dynamic_graph
        self.assertIs(selected[0][0], padded_graph)
        self.assertEqual(selected[0][1].input_ids.shape[0], 256)

    def test_dynamic_prefill_graph_bs1_is_selected_for_uncaptured_tokens(self):
        runner = _make_cpu_graph_runner()
        runner.prefill_dynamic_graph_bs1 = object()
        runner.enable_torch_compile = False
        forward_batch = _make_cpu_prefill_forward_batch(num_tokens=129, batch_size=1)
        selected = []

        def run_prefill_once(compiled_fn, batch, **kwargs):
            selected.append((compiled_fn, batch, kwargs))
            return object()

        with patch.object(runner, "_run_prefill_once", side_effect=run_prefill_once):
            runner._execute_prefill_graph(forward_batch)

        self.assertIs(selected[0][0], runner.prefill_dynamic_graph_bs1)
        self.assertIs(selected[0][1], forward_batch)
        self.assertEqual(selected[0][2], {"dynamic_token_axis": True})

    def test_can_run_prefill_graph_bs1_with_dynamic_fallback(self):
        runner = _make_cpu_graph_runner()
        runner.prefill_dynamic_graph_bs1 = object()
        runner.prefill_graphs_bs1 = {128: object()}
        # 300 tokens cannot pad to 128/256/390 (diff 90 to 390 > 64 and 90/300=30% > 20%)
        forward_batch = _make_cpu_prefill_forward_batch(num_tokens=300, batch_size=1)
        self.assertTrue(runner._can_run_prefill_graph(forward_batch))

        # Without dynamic fallback graph, 300 tokens cannot run
        runner.prefill_dynamic_graph_bs1 = None
        self.assertFalse(runner._can_run_prefill_graph(forward_batch))

    def test_prefill_graph_rejects_tokens_exceeding_dynamic_max_tokens(self):
        runner = _make_cpu_graph_runner()
        runner.prefill_dynamic_graph = object()
        runner.dynamic_prefill_max_tokens = 512
        # 600 tokens exceeds dynamic_prefill_max_tokens (512)
        forward_batch = _make_cpu_prefill_forward_batch(num_tokens=600, batch_size=2)
        self.assertFalse(runner._can_run_prefill_graph(forward_batch))

    def test_capture_prefill_skips_multi_batch_graphs_for_single_token_or_max_bs_one(
        self,
    ):
        runner = CPUGraphRunner.__new__(CPUGraphRunner)
        runner.capture_num_tokens = [1, 128]
        runner.prefill_max_bs = 1
        runner.prefill_graphs = {}
        runner.prefill_graphs_bs1 = {}
        runner.enable_dynamic_graph = False
        runner.is_encoder_decoder = False
        runner.is_generation = True
        runner._reset_mamba_cache_if_needed = lambda: None
        runner._compile_decode_dynamic_graphs = lambda: None

        with (
            patch.object(
                cpu_graph_runner_module,
                "get_parallel",
                return_value=SimpleNamespace(tp_rank=0),
            ),
            patch.object(runner, "_compile_prefill_bucket") as mock_bucket,
            patch.object(
                runner, "_compile_prefill_bucket_bs1", return_value=object()
            ) as mock_bs1,
        ):
            runner.capture_prefill()

        mock_bucket.assert_not_called()
        self.assertEqual(mock_bs1.call_count, 2)

    def test_dynamic_prefill_multi_request_preserves_capture_hidden_mode(self):
        runner = _make_cpu_graph_runner()
        runner.capture_hidden_mode = CaptureHiddenMode.FULL
        runner.prefill_dynamic_graph = object()
        runner.prefill_dynamic_batch_template = _make_cpu_prefill_forward_batch(
            num_tokens=128, batch_size=2
        )
        runner.prefill_dynamic_batch_template.capture_hidden_mode = (
            CaptureHiddenMode.NULL
        )
        runner.dynamic_prefill_max_tokens = 1024
        runner.enable_torch_compile = False

        forward_batch = _make_cpu_prefill_forward_batch(num_tokens=300, batch_size=2)
        forward_batch.capture_hidden_mode = CaptureHiddenMode.FULL

        selected = []

        def run_prefill_once(compiled_fn, batch, **kwargs):
            selected.append((compiled_fn, batch, kwargs))
            return LogitsProcessorOutput(
                next_token_logits=torch.zeros(2, 4),
                hidden_states=torch.randn(300, 16),
            )

        with patch.object(runner, "_run_prefill_once", side_effect=run_prefill_once):
            out = runner._execute_prefill_graph(forward_batch)

        self.assertIs(selected[0][0], runner.prefill_dynamic_graph)
        self.assertEqual(selected[0][1].capture_hidden_mode, CaptureHiddenMode.FULL)
        self.assertEqual(selected[0][2], {"dynamic_token_axis": True})
        self.assertEqual(out.hidden_states.shape, (300, 16))

    def test_prefill_graph_rejects_unsupported_hidden_modes_and_norm_states(self):
        runner = _make_cpu_graph_runner()
        runner.capture_hidden_mode = CaptureHiddenMode.NULL
        runner.prefill_graphs = {128: object()}

        # 1. capture_hidden_mode exceeds runner's capture mode
        forward_batch = _make_cpu_prefill_forward_batch(num_tokens=128, batch_size=2)
        forward_batch.capture_hidden_mode = CaptureHiddenMode.FULL
        self.assertFalse(runner._can_run_prefill_graph(forward_batch))

        # 2. return_hidden_states_before_norm is True
        forward_batch2 = _make_cpu_prefill_forward_batch(num_tokens=128, batch_size=2)
        forward_batch2.return_hidden_states_before_norm = True
        self.assertFalse(runner._can_run_prefill_graph(forward_batch2))

    def test_prefill_graph_allows_logprob_with_eager_logits_tail(self):
        runner = _make_cpu_graph_runner()
        runner.prefill_graphs = {128: object()}
        forward_batch = _make_cpu_prefill_forward_batch(num_tokens=128, batch_size=2)
        forward_batch.return_logprob = True

        runner._prefill_uses_eager_logits_tail = True
        self.assertTrue(runner._can_run_prefill_graph(forward_batch))

        runner._prefill_uses_eager_logits_tail = False
        self.assertFalse(runner._can_run_prefill_graph(forward_batch))

    def test_dynamic_prefill_multi_request_preserves_return_logprob(self):
        runner = _make_cpu_graph_runner()
        runner._prefill_uses_eager_logits_tail = True
        runner.prefill_dynamic_graph = object()
        runner.prefill_dynamic_batch_template = _make_cpu_prefill_forward_batch(
            num_tokens=128, batch_size=2
        )
        runner.prefill_dynamic_batch_template.return_logprob = False
        runner.dynamic_prefill_max_tokens = 1024
        runner.enable_torch_compile = False

        forward_batch = _make_cpu_prefill_forward_batch(num_tokens=300, batch_size=2)
        forward_batch.return_logprob = True
        forward_batch.extend_seq_lens_cpu = [150, 150]
        forward_batch.extend_logprob_start_lens_cpu = [0, 0]
        forward_batch.top_logprobs_nums = [2, 2]
        forward_batch.input_candidate_selectors = [None, 3]
        forward_batch.token_ids_logprobs = [None, None]

        # 1. Assert _prepare_dynamic_prefill_batch refreshes return_logprob
        prepared = runner._prepare_dynamic_prefill_batch(forward_batch)
        self.assertTrue(prepared.return_logprob)
        self.assertEqual(prepared.extend_logprob_start_lens_cpu, [0, 0])
        self.assertEqual(prepared.top_logprobs_nums, [2, 2])
        self.assertEqual(prepared.input_candidate_selectors, [None, 3])

        # 2. Assert full _execute_prefill_graph with eager logits tail returns requested logprobs
        runner.model_runner = SimpleNamespace(
            attn_backend=_make_dummy_attn_backend(), model=SimpleNamespace()
        )

        fake_input_logprobs = torch.randn(300)

        def model_forward(input_ids, positions, fb, **kwargs):
            self.assertTrue(fb.return_logprob)
            self.assertEqual(fb.batch_size, 2)
            return LogitsProcessorOutput(
                next_token_logits=torch.zeros(2, 4),
                input_token_logprobs=fake_input_logprobs,
                hidden_states=torch.randn(300, 16),
            )

        runner.model_runner.model.forward = model_forward
        runner._prefill_forward_dispatcher = SimpleNamespace(
            active_forward=None,
            original_forward=None,
        )

        out = runner._execute_prefill_graph(forward_batch)
        self.assertIs(out.input_token_logprobs, fake_input_logprobs)
        # Assert lifecycle cleanup: heavy references on template are cleared
        self.assertIsNone(runner.prefill_dynamic_batch_template.sampling_info)
        self.assertIsNone(runner.prefill_dynamic_batch_template.spec_info)
        self.assertIsNone(runner.prefill_dynamic_batch_template.rids)
        self.assertIsNone(runner.prefill_dynamic_batch_template.token_ids_logprobs)
        self.assertIsNone(runner.prefill_dynamic_batch_template.mm_inputs)

        # 3. Assert toggling back to return_logprob=False is also preserved
        forward_batch2 = _make_cpu_prefill_forward_batch(num_tokens=300, batch_size=2)
        forward_batch2.return_logprob = False
        prepared2 = runner._prepare_dynamic_prefill_batch(forward_batch2)
        self.assertFalse(prepared2.return_logprob)

    def test_prefill_graph_token_type_ids_padding_and_dynamic(self):
        runner = _make_cpu_graph_runner()
        runner.capture_num_tokens = [128, 256]
        runner.prefill_graphs = {128: object()}
        runner.prefill_dynamic_graph = object()
        runner.prefill_dynamic_batch_template = _make_cpu_prefill_forward_batch(
            num_tokens=128, batch_size=2
        )
        runner.dynamic_prefill_max_tokens = 1024
        runner.enable_torch_compile = False

        # 1. Padded prefill: token_type_ids is padded with 0 to bucket size
        forward_batch_pad = _make_cpu_prefill_forward_batch(
            num_tokens=100, batch_size=2
        )
        forward_batch_pad.token_type_ids = torch.ones(100, dtype=torch.int64)

        captured = []

        def run_prefill_once(compiled_fn, batch):
            captured.append(batch)
            return LogitsProcessorOutput(next_token_logits=torch.zeros(2, 4))

        with patch.object(runner, "_run_prefill_once", side_effect=run_prefill_once):
            runner._execute_prefill_graph(forward_batch_pad)

        self.assertEqual(captured[0].token_type_ids.shape, (128,))
        self.assertTrue(
            torch.equal(
                captured[0].token_type_ids[:100], torch.ones(100, dtype=torch.int64)
            )
        )
        self.assertTrue(
            torch.equal(
                captured[0].token_type_ids[100:], torch.zeros(28, dtype=torch.int64)
            )
        )

        # 2. Dynamic prefill: token_type_ids is passed through as-is
        forward_batch_dyn = _make_cpu_prefill_forward_batch(
            num_tokens=300, batch_size=2
        )
        forward_batch_dyn.token_type_ids = torch.full((300,), 2, dtype=torch.int64)

        prepared_dyn = runner._prepare_dynamic_prefill_batch(forward_batch_dyn)
        self.assertEqual(prepared_dyn.token_type_ids.shape, (300,))
        self.assertTrue(
            torch.equal(prepared_dyn.token_type_ids, forward_batch_dyn.token_type_ids)
        )

        # 3. Dynamic prefill reset: None resets the template attribute
        forward_batch_none = _make_cpu_prefill_forward_batch(
            num_tokens=300, batch_size=2
        )
        forward_batch_none.token_type_ids = None

        prepared_none = runner._prepare_dynamic_prefill_batch(forward_batch_none)
        self.assertIsNone(prepared_none.token_type_ids)

    def test_prefill_graph_forwards_extend_kwargs(self):
        runner = _make_cpu_graph_runner()
        runner._prefill_uses_eager_logits_tail = False
        runner.model_runner = SimpleNamespace(
            attn_backend=_make_dummy_attn_backend(),
        )
        received_kwargs = []

        def compiled_fn(input_ids, positions, fb, **kwargs):
            del input_ids, positions, fb
            received_kwargs.append(kwargs)
            return LogitsProcessorOutput(next_token_logits=torch.zeros(2, 4))

        runner.prefill_graphs = {6: compiled_fn}
        forward_batch = _make_cpu_prefill_forward_batch(num_tokens=6, batch_size=2)

        runner.execute(forward_batch, get_embedding=True)

        self.assertEqual(received_kwargs, [{"get_embedding": True}])

    def test_mamba_cache_install_and_reset_uses_layer_router_state_part(self):
        from sglang.srt.mem_cache.kv.decl import STATE_PART
        from sglang.srt.model_executor.cpu_graph_runner import (
            _get_mamba_pool,
            _install_cpu_compile_layer_caches,
        )

        layer0_cache = object()
        conv_tensor = torch.ones(2, 4)
        temporal_tensor = torch.ones(2, 4)
        mamba_cache = SimpleNamespace(
            conv=[conv_tensor],
            temporal=[temporal_tensor],
            at_layer_idx=lambda idx: layer0_cache if idx == 0 else None,
        )
        mamba_pool = SimpleNamespace(
            num_mamba_layers=1,
            mamba_cache=mamba_cache,
        )

        class DummyLayerRouter:
            def part_view(self, part):
                if part == STATE_PART:
                    return mamba_pool
                raise KeyError(part)

        model_runner = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(
                layer_router=DummyLayerRouter(),
            ),
        )

        self.assertIs(_get_mamba_pool(model_runner), mamba_pool)
        _install_cpu_compile_layer_caches(model_runner)
        self.assertIs(mamba_pool.mamba2_layer_cache(0), layer0_cache)

        runner = _make_cpu_graph_runner()
        runner.model_runner = model_runner
        runner._reset_mamba_cache_if_needed()
        self.assertTrue(torch.all(conv_tensor == 0))
        self.assertTrue(torch.all(temporal_tensor == 0))

    def test_skip_guard_eval_config(self):
        runner = _make_cpu_graph_runner()

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_CPU_GRAPH_SKIP_GUARD_EVAL_UNSAFE", None)
            self.assertFalse(envs.SGLANG_CPU_GRAPH_SKIP_GUARD_EVAL_UNSAFE.get())

            runner.enable_torch_compile = False
            os.environ["SGLANG_CPU_GRAPH_SKIP_GUARD_EVAL_UNSAFE"] = "1"
            self.assertFalse(runner._init_skip_guard_eval())

            runner.enable_torch_compile = True
            os.environ["SGLANG_CPU_GRAPH_SKIP_GUARD_EVAL_UNSAFE"] = "0"
            self.assertFalse(runner._init_skip_guard_eval())

            os.environ["SGLANG_CPU_GRAPH_SKIP_GUARD_EVAL_UNSAFE"] = "1"
            with patch.object(cpu_graph_runner_module.logger, "warning") as warning:
                runner.is_encoder_decoder = True
                self.assertTrue(runner._init_skip_guard_eval())
                warning.assert_called_once()

            with patch.object(cpu_graph_runner_module.logger, "warning") as warning:
                runner.is_encoder_decoder = False
                self.assertTrue(runner._init_skip_guard_eval())
                warning.assert_called_once()

    def test_skip_guard_eval_context_during_decode_replay(self):
        runner = _make_cpu_graph_runner()
        runner.is_encoder_decoder = False
        runner.enable_torch_compile = True
        runner.skip_guard_eval_on_replay = True
        runner.disable_padding = False
        runner.max_bs = 2
        runner.decode_dynamic_graphs = {}
        runner.graphs_cross = {}

        executed_with_skip_guard = []

        def compiled_forward(input_ids, positions, forward_batch):
            del input_ids, positions, forward_batch
            import torch._dynamo.eval_frame as eval_frame

            executed_with_skip_guard.append(
                eval_frame._is_skip_guard_eval_unsafe_stance()
            )
            return LogitsProcessorOutput(next_token_logits=torch.zeros(2, 4))

        runner.graphs = {2: compiled_forward}
        captured_forward_batch = SimpleNamespace(
            batch_size=2,
            input_ids=torch.zeros(2, dtype=torch.int64),
            positions=torch.zeros(2, dtype=torch.int64),
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        )
        runner.prepare_replay = lambda forward_batch, skip: captured_forward_batch
        runner.model_runner = SimpleNamespace(
            attn_backend=_make_dummy_attn_backend(),
        )

        forward_batch = SimpleNamespace(
            batch_size=2,
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
            input_ids=torch.zeros(2, dtype=torch.int64),
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        )

        runner.execute(forward_batch)
        self.assertEqual(executed_with_skip_guard, [True])

        import torch._dynamo.eval_frame as eval_frame

        self.assertFalse(eval_frame._is_skip_guard_eval_unsafe_stance())

        runner.skip_guard_eval_on_replay = False
        executed_with_skip_guard.clear()
        runner.execute(forward_batch)
        self.assertEqual(executed_with_skip_guard, [False])

        captured_forward_batch.return_logprob = True
        executed_with_skip_guard.clear()
        runner.skip_guard_eval_on_replay = True
        runner.execute(forward_batch)
        self.assertEqual(executed_with_skip_guard, [True])

        dynamic_executed_with_skip_guard = []

        def dynamic_forward(input_ids, positions, forward_batch):
            del input_ids, positions, forward_batch
            dynamic_executed_with_skip_guard.append(
                eval_frame._is_skip_guard_eval_unsafe_stance()
            )
            return LogitsProcessorOutput(next_token_logits=torch.zeros(3, 4))

        runner.skip_guard_eval_on_replay = True
        runner.disable_padding = True
        runner.decode_dynamic_graphs = {True: dynamic_forward}
        dynamic_forward_batch = SimpleNamespace(
            batch_size=3,
            input_ids=torch.zeros(3, dtype=torch.int64),
            positions=torch.zeros(3, dtype=torch.int64),
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        )
        runner._prepare_dynamic_decode_batch = lambda forward_batch, skip: (
            dynamic_forward_batch
        )
        runner._mark_dynamic_decode_inputs = lambda forward_batch: None
        runner._clear_dynamic_batch_template_references = lambda forward_batch: None
        dynamic_request = SimpleNamespace(
            batch_size=3,
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
            input_ids=torch.zeros(3, dtype=torch.int64),
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        )

        runner.execute(dynamic_request)
        self.assertEqual(dynamic_executed_with_skip_guard, [False])

    def test_skip_guard_eval_encoder_decoder_separate_wrappers(self):
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)

        class EncoderDecoderBranch(torch.nn.Module):
            def forward(self, input_ids, positions, forward_batch):
                del positions, forward_batch
                if cpu_graph_runner_module.get_capture_skip_cross_attention():
                    return input_ids * 2
                return input_ids * 3

        model = EncoderDecoderBranch()
        skip_compiled = torch.compile(
            _make_compile_wrapper(model), backend="eager", dynamic=False
        )
        cross_compiled = torch.compile(
            _make_compile_wrapper(model), backend="eager", dynamic=False
        )
        input_ids = torch.tensor([1, 2], dtype=torch.float32)
        positions = torch.zeros(2, dtype=torch.int64)
        warmup_forward_batch = SimpleNamespace(
            batch_size=2,
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        )

        with cpu_graph_runner_module.capture_with_skip_cross_attention(True):
            skip_compiled(input_ids, positions, warmup_forward_batch)
        with cpu_graph_runner_module.capture_with_skip_cross_attention(False):
            cross_compiled(input_ids, positions, warmup_forward_batch)
        warmup_calls_captured = torch._dynamo.utils.counters["stats"]["calls_captured"]

        runner = _make_cpu_graph_runner()
        runner.is_encoder_decoder = True
        runner.enable_torch_compile = True
        runner.skip_guard_eval_on_replay = True
        runner.disable_padding = False
        runner.max_bs = 2
        runner.decode_dynamic_graphs = {}
        runner.graphs = {2: skip_compiled}
        runner.graphs_cross = {2: cross_compiled}
        runner.model_runner = SimpleNamespace(
            attn_backend=_make_dummy_attn_backend(),
        )

        prepared_batches = {
            True: SimpleNamespace(
                batch_size=2,
                input_ids=input_ids,
                positions=positions,
                moe_num_token_non_padded=None,
                moe_dp_real_rows=None,
            ),
            False: SimpleNamespace(
                batch_size=2,
                input_ids=input_ids,
                positions=positions,
                moe_num_token_non_padded=None,
                moe_dp_real_rows=None,
            ),
        }
        runner.prepare_replay = lambda forward_batch, skip: prepared_batches[skip]

        skip_request = SimpleNamespace(
            batch_size=2,
            encoder_lens=torch.zeros(2, dtype=torch.int64),
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
            return_logprob=False,
            input_ids=input_ids,
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        )
        cross_request = SimpleNamespace(
            batch_size=2,
            encoder_lens=torch.ones(2, dtype=torch.int64),
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
            return_logprob=False,
            input_ids=input_ids,
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        )

        skip_output = runner.execute(skip_request)
        cross_output = runner.execute(cross_request)

        self.assertTrue(torch.equal(skip_output, torch.tensor([2.0, 4.0])))
        self.assertTrue(torch.equal(cross_output, torch.tensor([3.0, 6.0])))
        self.assertEqual(
            torch._dynamo.utils.counters["stats"]["calls_captured"],
            warmup_calls_captured,
        )

    def test_skip_guard_eval_error_logging(self):
        runner = _make_cpu_graph_runner()
        runner.is_encoder_decoder = False
        runner.enable_torch_compile = True
        runner.skip_guard_eval_on_replay = True
        runner.disable_padding = False
        runner.max_bs = 2
        runner.decode_dynamic_graphs = {}
        runner.graphs_cross = {}

        def error_forward(input_ids, positions, forward_batch):
            del input_ids, positions, forward_batch
            raise RuntimeError(
                "Recompilation triggered with skip_guard_eval_unsafe stance"
            )

        runner.graphs = {2: error_forward}
        captured_forward_batch = SimpleNamespace(
            batch_size=2,
            input_ids=torch.zeros(2, dtype=torch.int64),
            positions=torch.zeros(2, dtype=torch.int64),
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        )
        runner.prepare_replay = lambda forward_batch, skip: captured_forward_batch
        runner.model_runner = SimpleNamespace(
            attn_backend=_make_dummy_attn_backend(),
        )

        forward_batch = SimpleNamespace(
            batch_size=2,
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
            input_ids=torch.zeros(2, dtype=torch.int64),
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        )

        import torch._dynamo.eval_frame as eval_frame

        with patch.object(cpu_graph_runner_module.logger, "error") as error:
            with self.assertRaisesRegex(RuntimeError, "skip_guard_eval_unsafe"):
                runner.execute(forward_batch)
            self.assertFalse(eval_frame._is_skip_guard_eval_unsafe_stance())
            error.assert_called_once()

    def test_skip_guard_eval_real_compiled_function(self):
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)

        def toy_forward(input_ids, positions, forward_batch):
            del positions, forward_batch
            return LogitsProcessorOutput(
                next_token_logits=input_ids.float().unsqueeze(-1) * 2.0
            )

        compiled_forward = torch.compile(toy_forward, backend="eager")
        warmup_input_ids = torch.tensor([1, 2], dtype=torch.int64)
        warmup_positions = torch.tensor([0, 1], dtype=torch.int64)
        captured_forward_batch = SimpleNamespace(
            batch_size=2,
            input_ids=warmup_input_ids,
            positions=warmup_positions,
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        )
        compiled_forward(
            warmup_input_ids,
            warmup_positions,
            captured_forward_batch,
        )
        warmup_calls_captured = torch._dynamo.utils.counters["stats"]["calls_captured"]

        runner = _make_cpu_graph_runner()
        runner.is_encoder_decoder = False
        runner.enable_torch_compile = True
        runner.skip_guard_eval_on_replay = True
        runner.disable_padding = False
        runner.max_bs = 2
        runner.decode_dynamic_graphs = {}
        runner.graphs = {2: compiled_forward}
        runner.graphs_cross = {}
        runner.model_runner = SimpleNamespace(
            attn_backend=_make_dummy_attn_backend(),
        )

        replay_input_ids = torch.tensor([3, 4], dtype=torch.int64)
        replay_positions = torch.tensor([2, 3], dtype=torch.int64)
        replay_forward_batch = SimpleNamespace(
            batch_size=2,
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
            input_ids=replay_input_ids,
            positions=replay_positions,
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        )

        def prepare_replay(forward_batch, skip):
            del skip
            captured_forward_batch.input_ids.copy_(forward_batch.input_ids)
            captured_forward_batch.positions.copy_(forward_batch.positions)
            return captured_forward_batch

        runner.prepare_replay = prepare_replay
        output = runner.execute(replay_forward_batch)

        self.assertTrue(
            torch.equal(output.next_token_logits, torch.tensor([[6.0], [8.0]]))
        )
        self.assertEqual(
            torch._dynamo.utils.counters["stats"]["calls_captured"],
            warmup_calls_captured,
        )

    @intel_amx_benchmark(
        extra_args=[
            "--batch-size",
            "1",
            "--mem-fraction-static",
            "0.05",
            "--enable-torch-compile",
            "--torch-compile-max-bs",
            "1",
            "--cuda-graph-bs-decode",
            "1",
            "--cuda-graph-backend-prefill",
            "full",
            "--cuda-graph-bs-prefill",
            "128",
        ],
        min_throughput=20,
    )
    def test_latency_torch_compile_cpu(self):
        return DEFAULT_SMALL_MODEL_NAME_FOR_TEST

    def test_mmlu_torch_compile_cpu(self):
        model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
        base_url = DEFAULT_URL_FOR_TEST
        # Confine to an already-set SGLANG_CPU_OMP_THREADS_BIND; otherwise
        # fall back to the original one-rank-per-numa-node default.
        tp_size = 6
        bind = get_tp_cpu_bind(tp_size)
        if bind is None:
            tp_size = len(get_cpu_ids_by_node())
        else:
            tp_size = len(bind.split("|"))
        process = popen_launch_server(
            model,
            base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--attention-backend",
                "intel_amx",
                "--mem-fraction-static",
                "0.05",
                "--disable-radix",
                "--trust-remote-code",
                "--disable-overlap-schedule",
                "--enable-torch-compile",
                "--cuda-graph-bs-decode",
                "1",
                "2",
                "--cuda-graph-backend-prefill",
                "full",
                "--cuda-graph-bs-prefill",
                "128",
                "256",
                "--tp",
                f"{tp_size}",
            ],
            env={"SGLANG_CPU_OMP_THREADS_BIND": bind if bind is not None else "all"},
        )

        try:
            args = SimpleNamespace(
                base_url=base_url,
                model=model,
                eval_name="mmlu",
                num_examples=64,
                num_threads=32,
            )

            metrics = run_sgl_eval(args)
            if is_in_ci():
                self.assertGreater(metrics["score"], 0.28)
        finally:
            kill_process_tree(process.pid)


if __name__ == "__main__":
    unittest.main()
