"""Live weights and dependent asynchronous launches for direct MLX export."""

import gc
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_mps_ci
from sglang.test.test_utils import CustomTestCase

register_mps_ci(est_time=30, suite="extra-unit-test-mps")


@unittest.skipUnless(
    torch.backends.mps.is_available() and importlib.util.find_spec("mlx") is not None,
    "Requires Torch MPS and MLX",
)
class TestCompiledGraph(CustomTestCase):
    def test_compiled_defaults_respect_explicit_phase_off_switches(self):
        from sglang.srt.arg_groups.attention_hook import (
            handle_attention_backend_compatibility,
        )
        from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config
        from sglang.srt.arg_groups.model_override_base import resolved_view
        from sglang.srt.server_args import ServerArgs

        for backend, flags, expected in (
            ("eager", {}, ("disabled", "disabled")),
            ("mlx-compiled", {}, ("full", "full")),
            (
                "mlx-compiled",
                {"disable_prefill_cuda_graph": True},
                ("disabled", "full"),
            ),
            ("mlx-compiled", {"disable_decode_cuda_graph": True}, ("full", "disabled")),
            (
                "mlx-compiled",
                {"cuda_graph_backend_decode": "disabled"},
                ("full", "disabled"),
            ),
            ("mlx-compiled", {"disable_cuda_graph": True}, ("disabled", "disabled")),
            (
                "mlx-compiled",
                {"cuda_graph_config": {"decode": {"backend": "disabled"}}},
                ("full", "disabled"),
            ),
        ):
            with self.subTest(backend=backend, flags=flags):
                args = ServerArgs(
                    model_path="dummy",
                    device="mps",
                    attention_backend="torch_native",
                    mps_execution_backend=backend,
                    disable_overlap_schedule=True,
                    **flags,
                )
                args._model_config = MagicMock(is_encoder_decoder=False)
                parse_cuda_graph_config(args)
                handle_attention_backend_compatibility(args)
                config = resolved_view(args).cuda_graph_config
                self.assertEqual(
                    (config.prefill.backend, config.decode.backend), expected
                )

    def test_eager_does_not_load_the_compiled_allocator(self):
        from sglang.srt.platforms.mps import MpsSRTPlatform
        from sglang.srt.runtime_context import get_context

        with (
            get_context().override_server_args(
                device="mps", mps_execution_backend="eager"
            ),
            patch.dict(
                "sys.modules", {"sglang.srt.hardware_backend.mps.allocator": None}
            ),
        ):
            self.assertIsNone(MpsSRTPlatform().get_paged_allocator_cls())

    def test_explicit_pending_kv_matches_exported_mlx_without_committing(self):
        from sglang.kernels.ops.attention.mlx.radix_attention import radix_decode
        from sglang.kernels.ops.attention.mlx.radix_attention_export import (
            radix_decode as reference,
        )
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        class Model(torch.nn.Module):
            def forward(self, q, k, v, pool, table, rows, lengths, tk, tv):
                return reference(
                    q,
                    k,
                    v,
                    pool,
                    pool,
                    table,
                    rows,
                    lengths,
                    0.125,
                    tail_k=tk,
                    tail_v=tv,
                )

        q = torch.zeros(1, 4, 64, device="mps")
        k = torch.ones(1, 2, 64, device="mps")
        pool = torch.full((16, 2, 64), float("nan"), device="mps")
        table = torch.full((1, 16), -1, device="mps", dtype=torch.int32)
        inputs = (
            q,
            k,
            k * 3,
            pool,
            table,
            torch.tensor([0], device="mps"),
            torch.tensor([2], device="mps"),
            k,
            k * 5,
        )
        model = Model()
        graph = CompiledMlxGraph(
            model=model, example_inputs=inputs, attention=radix_decode
        )
        self.addCleanup(graph.close)
        torch.mps.synchronize()
        arrays = graph.bind(inputs)
        for lookahead in (False, True):
            with self.subTest(lookahead=lookahead):
                tails = (
                    tuple((array * 2)[None] for array in arrays[-2:])
                    if lookahead
                    else None
                )
                expected_inputs = (
                    (*inputs[:-2], *(tensor * 2 for tensor in inputs[-2:]))
                    if lookahead
                    else inputs
                )
                actual = mlx_to_torch(graph.launch(arrays, tails=tails)[0])
                torch.testing.assert_close(
                    actual, model(*expected_inputs), rtol=0, atol=0
                )
        self.assertTrue(torch.isnan(pool).all().item())
        self.assertTrue((table == -1).all().item())

    def _runner_fixture(self, *, prefill=False, tokens=1):
        from sglang.srt.hardware_backend.mps.compiled_runner import CompiledMlxRunner
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(vocab_size=17)
                self.embed = torch.nn.Embedding(17, 64, device="mps")
                self.layers = torch.nn.ModuleList([RadixAttention(1, 64, 0.125, 1, 0)])

            def forward(self, input_ids, positions, forward_batch):
                hidden = self.embed(input_ids) + positions[:, None]
                hidden = self.layers[0](hidden, hidden, hidden, forward_batch)
                if forward_batch.forward_mode.is_extend():
                    hidden = hidden[-1:]
                return LogitsProcessorOutput(next_token_logits=hidden[:, :17])

        pools = tuple(torch.randn(16, 1, 64, device="mps") for _ in range(2))
        table = torch.arange(1, 9, device="mps", dtype=torch.int32)[None, :]

        def commit(layer, locations, keys, values):
            pools[0][locations] = keys
            pools[1][locations] = values

        runner = object.__new__(CompiledMlxRunner)
        runner.model_runner = SimpleNamespace(
            model=Model().eval(),
            model_config=SimpleNamespace(context_len=8),
            req_to_token_pool=SimpleNamespace(req_to_token=table),
            token_to_kv_pool=SimpleNamespace(
                page_size=1,
                get_kv_buffer=lambda _: pools,
                get_key_buffer=lambda _: pools[0],
                set_kv_buffer=commit,
            ),
        )
        runner._prefill = prefill
        runner._unsupported_reason = runner._region = None
        runner._layers = ()
        runner._max_batch_size = 1
        runner._graphs = {}
        runner._unsupported_batches = {}
        runner._pool_identity = runner._model_structure = None
        runner._weight_sources = ()
        runner._fallback_reasons = set()
        runner.execution_count = 0
        runner.compile_seconds = 0.0
        runner._init_backend()
        runner._refresh_region()
        self.addCleanup(lambda: [graph.close() for graph in runner._graphs.values()])
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND if prefill else ForwardMode.DECODE,
            batch_size=1,
            input_ids=torch.ones(tokens, device="mps", dtype=torch.int64),
            positions=torch.arange(tokens, device="mps"),
            req_pool_indices=torch.tensor([0], device="mps"),
            seq_lens=torch.tensor([tokens], device="mps"),
            seq_lens_sum=tokens,
            global_num_token_non_padded_cpu=tokens,
            out_cache_loc=torch.arange(1, tokens + 1, device="mps"),
            extend_num_tokens=tokens if prefill else None,
            extend_seq_lens=torch.tensor([tokens], device="mps") if prefill else None,
            extend_seq_lens_cpu=[tokens] if prefill else None,
            extend_prefix_lens=torch.tensor([0], device="mps") if prefill else None,
            extend_prefix_lens_cpu=[0] if prefill else None,
            extend_start_loc=torch.tensor([0], device="mps") if prefill else None,
        )
        return runner, batch, pools

    def test_prelaunch_export_trace_and_eval_failures_fall_back_without_kv_writes(self):
        """A bad specialization must fail admission without changing live KV."""
        import mlx.core as mx

        from sglang.srt.runtime_context import get_context

        def lazy_failure(*args, **kwargs):
            def trace(*flat):
                raise RuntimeError("unsupported test MLX trace")

            return trace

        for boundary, failure in (
            (
                "export",
                patch(
                    "torch.export.export",
                    side_effect=RuntimeError("unsupported export"),
                ),
            ),
            (
                "non-dynamic export",
                patch(
                    "torch.export.export",
                    side_effect=torch._dynamo.exc.UserError(
                        torch._dynamo.exc.UserErrorType.INVALID_INPUT,
                        "unsupported non-dynamic export",
                    ),
                ),
            ),
            ("lazy trace", patch.object(mx, "compile", side_effect=lazy_failure)),
            (
                "compile construction",
                patch.object(
                    mx, "compile", side_effect=RuntimeError("unsupported compiler")
                ),
            ),
            (
                "evaluation",
                patch.object(mx, "eval", side_effect=RuntimeError("unsupported eval")),
            ),
            (
                "lookahead evaluation",
                patch.object(
                    mx,
                    "eval",
                    side_effect=[None, RuntimeError("unsupported tail eval")],
                ),
            ),
        ):
            with (
                self.subTest(boundary=boundary),
                get_context().override_server_args(device="mps"),
            ):
                runner, batch, pools = self._runner_fixture()
                before = tuple(pool.clone() for pool in pools)
                with failure:
                    self.assertFalse(runner.can_run_graph(batch))
                self.assertIn(1, runner._unsupported_batches)
                self.assertFalse(runner._graphs)
                self.assertFalse(runner.can_run_graph(batch))
                self.assertEqual(runner.execution_count, 0)
                for actual, expected in zip(pools, before):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_admission_evaluates_dummy_inference_without_committing_kv(self):
        import mlx.core as mx

        from sglang.srt.runtime_context import get_context

        with get_context().override_server_args(device="mps"):
            runner, batch, pools = self._runner_fixture()
            before = tuple(pool.clone() for pool in pools)
            with patch.object(
                mx, "async_eval", side_effect=AssertionError("async dummy submission")
            ):
                self.assertTrue(runner.can_run_graph(batch))
            for actual, expected in zip(pools, before):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            with patch.object(
                mx, "eval", side_effect=AssertionError("repeated warmup")
            ):
                self.assertTrue(runner.can_run_graph(batch))
            self.assertEqual(runner.execution_count, 0)
            actual = runner.execute(batch)
            self.assertEqual(runner.execution_count, 1)
            self.assertTrue(torch.isfinite(actual.next_token_logits).all().item())
            expected_key = (
                runner.model_runner.model.embed(batch.input_ids)
                + batch.positions[:, None]
            )
            torch.testing.assert_close(pools[0][1], expected_key)

    def test_new_dynamic_prefill_shape_is_prepared_before_admission(self):
        """A warmed prefill length cannot hide a new length's trace or eval error."""
        import mlx.core as mx

        from sglang.srt.runtime_context import get_context

        def fail_trace(*args, **kwargs):
            def trace(*flat):
                raise RuntimeError("unsupported new length")

            return trace

        for boundary, failure in (
            ("trace", patch.object(mx, "compile", side_effect=fail_trace)),
            (
                "evaluation",
                patch.object(
                    mx, "eval", side_effect=RuntimeError("unsupported new length")
                ),
            ),
        ):
            with (
                self.subTest(boundary=boundary),
                get_context().override_server_args(device="mps"),
            ):
                runner, batch, pools = self._runner_fixture(prefill=True, tokens=3)
                self.assertTrue(runner.can_run_graph(batch))
                before = tuple(pool.clone() for pool in pools)
                batch.input_ids = torch.ones(5, device="mps", dtype=torch.int64)
                batch.positions = torch.arange(5, device="mps")
                batch.out_cache_loc = torch.arange(1, 6, device="mps")
                batch.seq_lens.fill_(5)
                batch.seq_lens_sum = batch.extend_num_tokens = 5
                batch.global_num_token_non_padded_cpu = 5
                batch.extend_seq_lens.fill_(5)
                batch.extend_seq_lens_cpu = [5]
                with failure:
                    self.assertFalse(runner.can_run_graph(batch))
                self.assertIn(5, runner._unsupported_batches)
                self.assertNotIn(3, runner._unsupported_batches)
                self.assertFalse(runner._graphs)
                for actual, expected in zip(pools, before):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_preparation_is_read_only_and_execution_errors_are_not_retried(self):
        """Successful preparation cannot commit KV or hide a later execution error."""
        from sglang.srt.runtime_context import get_context

        with get_context().override_server_args(device="mps"):
            runner, batch, pools = self._runner_fixture()
            before = tuple(pool.clone() for pool in pools)
            self.assertTrue(runner.can_run_graph(batch))
            for actual, expected in zip(pools, before):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            graph = runner._graph(batch)
            with patch.object(
                graph, "launch", side_effect=RuntimeError("execution failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "execution failed"):
                    runner.execute(batch)
            self.assertNotIn(1, runner._unsupported_batches)
            self.assertEqual(runner.execution_count, 0)

    def test_dynamic_views_refresh_after_resizing_the_same_torch_objects(self):
        """Reusing storage must not reuse a stale token-dimension view."""
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        class Model(torch.nn.Module):
            def forward(self, ids, positions, requests, lengths, locations):
                return ids + positions + locations

        storage = torch.arange(16, device="mps")
        inputs = (
            storage[:3],
            storage[:3],
            torch.tensor([0], device="mps"),
            torch.tensor([3], device="mps"),
            storage[:3],
        )
        graph = CompiledMlxGraph(
            model=Model(), example_inputs=inputs, dynamic_tokens=True
        )
        self.addCleanup(graph.close)
        for tokens in (3, 5, 2, 4):
            for index in (0, 1, 4):
                inputs[index].resize_(tokens)
            inputs[3].fill_(tokens)
            torch.mps.synchronize()
            actual = mlx_to_torch(graph.launch(graph.bind(inputs))[0])
            torch.testing.assert_close(actual, Model()(*inputs), rtol=0, atol=0)

    def test_phase_limits_fall_back_before_preparing_an_over_limit_shape(self):
        """Resolved phase limits must bound graph work, not just eager dispatch."""
        from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config
        from sglang.srt.arg_groups.overrides import resolution_result
        from sglang.srt.runtime_context import get_context
        from sglang.srt.server_args import ServerArgs

        for prefill, limit, field in (
            (False, 1, "cuda_graph_max_bs_decode"),
            (True, 3, "cuda_graph_max_seq_len_prefill"),
            (True, 3, "cuda_graph_max_bs_prefill"),
        ):
            for use_json in (False, True):
                phase = "prefill" if prefill else "decode"
                key = "max_seq_len" if "seq_len" in field else "max_bs"
                fields = (
                    {"cuda_graph_config": {phase: {key: limit}}}
                    if use_json
                    else {field: limit}
                )
                args = ServerArgs(
                    model_path="dummy",
                    cuda_graph_backend_decode="full",
                    cuda_graph_backend_prefill="full",
                    **fields,
                )
                parse_cuda_graph_config(args)
                with (
                    self.subTest(phase=phase, field=field, json=use_json),
                    get_context().override_server_args(
                        device="mps",
                        cuda_graph_config=resolution_result(args, "cuda_graph_config"),
                    ),
                ):
                    runner, batch, _ = self._runner_fixture(
                        prefill=prefill, tokens=limit if prefill else 1
                    )
                    runner._max_batch_size = 4
                    self.assertTrue(runner.can_run_graph(batch))
                    if prefill:
                        batch.input_ids = torch.ones(4, device="mps", dtype=torch.int64)
                        batch.positions = torch.arange(4, device="mps")
                        batch.out_cache_loc = torch.arange(1, 5, device="mps")
                        batch.seq_lens.fill_(4)
                        batch.seq_lens_sum = batch.extend_num_tokens = 4
                        batch.global_num_token_non_padded_cpu = 4
                        batch.extend_seq_lens.fill_(4)
                        batch.extend_seq_lens_cpu = [4]
                    else:
                        batch.batch_size = 2
                        for name in (
                            "input_ids",
                            "positions",
                            "out_cache_loc",
                            "req_pool_indices",
                            "seq_lens",
                        ):
                            setattr(batch, name, getattr(batch, name).repeat(2))
                    with patch.object(
                        runner,
                        "_prepare_graph",
                        side_effect=AssertionError("prepared an over-limit batch"),
                    ):
                        self.assertFalse(runner.can_run_graph(batch))
                    self.assertEqual(runner.execution_count, 0)

    def test_cpu_fp64_binding_does_not_silently_downcast(self):
        """The graph's CPU branch must preserve values below fp32 resolution."""
        import mlx.core as mx

        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return x * 2

        inputs = (torch.tensor([1 + 2**-40], dtype=torch.float64),)
        graph = CompiledMlxGraph(model=Model(), example_inputs=inputs)
        self.addCleanup(graph.close)
        with mx.stream(mx.cpu):
            output = graph.launch(graph.bind(inputs))[0]
            actual = mlx_to_torch(output, device="cpu")
        torch.testing.assert_close(actual, Model()(*inputs), rtol=0, atol=0)

    def test_dynamic_shape_specialization_is_an_eager_fallback(self):
        """Length-specific branches must not abort dynamic-prefill initialization."""
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.hardware_backend.mps.compiled_region import UnsupportedMlxRegion

        class Model(torch.nn.Module):
            def forward(self, ids, positions, requests, lengths, locations):
                return ids + (1 if ids.numel() > 8 else 0)

        inputs = (
            torch.arange(8, device="mps"),
            torch.arange(8, device="mps"),
            torch.tensor([0], device="mps"),
            torch.tensor([8], device="mps"),
            torch.arange(8, device="mps"),
        )
        with self.assertRaisesRegex(UnsupportedMlxRegion, "dynamic MLX export"):
            CompiledMlxGraph(model=Model(), example_inputs=inputs, dynamic_tokens=True)

    def test_prefill_export_preserves_last_logits_and_private_kv(self):
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.hardware_backend.mps.compiled_region import (
            UnsupportedMlxRegion,
            discover_decode_region,
            static_metadata_matches,
        )
        from sglang.srt.hardware_backend.mps.compiled_runner import (
            _causal_sdpa,
            _DecodeModule,
        )
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_executor.forward_mode import (
            CaptureHiddenMode,
            ForwardMode,
        )
        from sglang.srt.runtime_context import get_context
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(vocab_size=17)
                self.embed = torch.nn.Embedding(17, 64, device="mps")
                self.layers = torch.nn.ModuleList([RadixAttention(1, 64, 0.125, 1, 0)])
                self.lm_head = torch.nn.Linear(64, 17, device="mps")
                self.processor = LogitsProcessor(self.config)
                self.mutate = False

            def forward(self, input_ids, positions, forward_batch):
                if self.mutate:
                    forward_batch.extend_prefix_lens_cpu[0] = 1
                hidden = self.embed(input_ids) + positions[:, None]
                hidden = self.layers[0](hidden, hidden, hidden, forward_batch)
                return self.processor(input_ids, hidden, self.lm_head, forward_batch)

        with get_context().override_server_args(device="mps", enable_fp32_lm_head=True):
            model = Model().eval()
            wrapper = _DecodeModule(
                model=model,
                req_pool=SimpleNamespace(),
                kv_pool=SimpleNamespace(page_size=1),
                region=discover_decode_region(model),
                prefill=True,
            )
            inputs = (
                torch.tensor([1, 2, 3], device="mps"),
                torch.arange(3, device="mps"),
                torch.tensor([1], device="mps"),
                torch.tensor([3], device="mps"),
                torch.tensor([5, 6, 7], device="mps"),
            )
            lowerings = {
                torch.ops.aten.scaled_dot_product_attention.default: _causal_sdpa
            }
            with forward_context(ForwardContext(attn_backend=wrapper.attention)):
                graph = CompiledMlxGraph(
                    model=wrapper,
                    example_inputs=inputs,
                    custom_lowerings=lowerings,
                    dynamic_tokens=True,
                )
                self.addCleanup(graph.close)
                exported_reads = wrapper.static_reads.copy()
                for ids in (
                    [1, 2, 3],
                    [4, 5],
                    [1, 2, 3, 4, 5],
                    [1, 2, 3, 4],
                    [1, 2, 3, 4, 5, 6],
                    [4, 5, 6],
                    [1] * 137,
                    [2] * 73,
                ):
                    current = (
                        torch.tensor(ids, device="mps"),
                        torch.arange(len(ids), device="mps"),
                        inputs[2],
                        torch.tensor([len(ids)], device="mps"),
                        torch.arange(5, 5 + len(ids), device="mps"),
                    )
                    wrapper.static_reads.clear()
                    expected = wrapper(*current)
                    self.assertNotIn(
                        "extend_logprob_start_lens_cpu", wrapper.static_reads
                    )
                    batch = ForwardBatch(
                        forward_mode=ForwardMode.EXTEND,
                        batch_size=1,
                        input_ids=current[0],
                        req_pool_indices=current[2],
                        seq_lens=current[3],
                        out_cache_loc=current[4],
                        seq_lens_sum=len(ids),
                        capture_hidden_mode=CaptureHiddenMode.NULL,
                        global_num_token_non_padded_cpu=len(ids),
                        extend_num_tokens=len(ids),
                        extend_seq_lens=current[3],
                        extend_seq_lens_cpu=[len(ids)],
                        extend_prefix_lens_cpu=[0],
                        extend_logprob_start_lens_cpu=[len(ids)],
                    )
                    self.assertTrue(static_metadata_matches(batch, exported_reads))
                    batch.return_logprob = True
                    self.assertFalse(static_metadata_matches(batch, exported_reads))
                    batch.return_logprob = False
                    batch.is_prefill_only = True
                    self.assertFalse(static_metadata_matches(batch, exported_reads))
                    torch.mps.synchronize()
                    actual = graph.launch(graph.bind(current))
                    for lhs, rhs in zip(actual, expected):
                        torch.testing.assert_close(
                            mlx_to_torch(lhs), rhs, rtol=0.02, atol=0.02
                        )
                    self.assertLessEqual(len(graph.compiled), 4)
                for candidate in (
                    (inputs[0], inputs[1][:-1], *inputs[2:]),
                    (inputs[0].float(), *inputs[1:]),
                    (torch.arange(6, device="mps")[::2], *inputs[1:]),
                ):
                    with self.assertRaises(ValueError):
                        graph.bind(candidate)
                model.mutate = True
                with self.assertRaisesRegex(
                    UnsupportedMlxRegion, "mutate batch metadata"
                ):
                    CompiledMlxGraph(
                        model=wrapper, example_inputs=inputs, custom_lowerings=lowerings
                    )

    def test_prefill_long_admission_and_authoritative_kv_mapping(self):
        from sglang.srt.hardware_backend.mps.compiled_runner import (
            CompiledMlxRunner,
            _plain_prefill,
        )
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode

        capacity = 33024
        table = torch.zeros(2, capacity, device="mps", dtype=torch.int32)
        keys = torch.zeros(capacity + 1, 1, 64, device="mps")
        runner = object.__new__(CompiledMlxRunner)
        runner._prefill = True
        runner._layers = (SimpleNamespace(layer_id=0),)
        runner.model_runner = SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(vocab_size=17)),
            model_config=SimpleNamespace(context_len=capacity),
            req_to_token_pool=SimpleNamespace(req_to_token=table),
            token_to_kv_pool=SimpleNamespace(
                page_size=1, get_key_buffer=lambda _: keys
            ),
        )
        for tokens in (16384, 32768):
            with self.subTest(tokens=tokens):
                locations = torch.arange(1, tokens + 1, device="mps")
                table[1, :tokens] = locations.to(torch.int32)
                batch = ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=1,
                    input_ids=torch.ones(tokens, device="mps", dtype=torch.int64),
                    positions=torch.arange(tokens, device="mps"),
                    req_pool_indices=torch.tensor([1], device="mps"),
                    seq_lens=torch.tensor([tokens], device="mps"),
                    seq_lens_sum=tokens,
                    out_cache_loc=locations,
                    extend_num_tokens=tokens,
                    extend_seq_lens=torch.tensor([tokens], device="mps"),
                    extend_seq_lens_cpu=[tokens],
                    extend_prefix_lens=torch.tensor([0], device="mps"),
                    extend_prefix_lens_cpu=[0],
                    extend_start_loc=torch.tensor([0], device="mps"),
                )
                self.assertTrue(_plain_prefill(batch))
                runner._validate_prefill_metadata(batch)
                table[1, tokens - 1] = 1
                with self.assertRaisesRegex(ValueError, "KV mapping"):
                    runner._validate_prefill_metadata(batch)
                batch.extend_prefix_lens_cpu = [1]
                self.assertFalse(_plain_prefill(batch))
                batch.extend_prefix_lens_cpu = [0]
                batch.batch_size = 2
                self.assertFalse(_plain_prefill(batch))

    def test_radix_lowering_preserves_page_size_and_rejects_broken_pages(self):
        from sglang.kernels.ops.attention.mlx.radix_attention import radix_decode
        from sglang.kernels.ops.attention.mlx.radix_attention_export import (
            radix_decode as reference,
        )
        from sglang.kernels.ops.attention.mlx.radix_attention_export import (
            validate_page_slots,
        )
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        class Attention(torch.nn.Module):
            def forward(self, q, k, v, pool, table, rows, lengths):
                return reference(
                    q, k, v, pool, pool, table, rows, lengths, 0.125, page_size=16
                )

        def lower(*args, page_size, tails):
            return radix_decode(*args, page_size=page_size, tails=tails)

        inputs = (
            torch.ones((1, 4, 64), device="mps"),
            torch.ones((1, 2, 64), device="mps"),
            torch.full((1, 2, 64), 3.0, device="mps"),
            torch.ones((64, 2, 64), device="mps"),
            torch.cat((torch.arange(32, 48), torch.arange(16, 32)))
            .to(device="mps", dtype=torch.int32)
            .unsqueeze(0),
            torch.tensor([0], device="mps"),
            torch.tensor([17], device="mps"),
        )
        model = Attention()
        expected = model(*inputs)
        graph = CompiledMlxGraph(model=model, example_inputs=inputs, attention=lower)
        self.addCleanup(graph.close)
        actual = mlx_to_torch(graph.launch(graph.bind(inputs))[0])
        torch.testing.assert_close(actual, expected)
        slots = inputs[4][0].cpu()
        for index, value in ((0, 33), (15, 16), (16, 17)):
            broken = slots.clone()
            broken[index] = value
            with (
                self.subTest(index=index),
                self.assertRaisesRegex(ValueError, "aligned, contiguous"),
            ):
                validate_page_slots(broken, 16)

    def test_rms_fusions_preserve_cast_boundaries(self):
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        class Norm(torch.nn.Module):
            def __init__(self, weighted, cast_before_weight):
                super().__init__()
                self.weight = (
                    torch.nn.Parameter(
                        torch.randn(128, device="mps", dtype=torch.bfloat16)
                    )
                    if weighted
                    else None
                )
                self.cast_before_weight = cast_before_weight

            def forward(self, value):
                x = value.float()
                normalized = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
                if self.weight is None:
                    return normalized.to(value.dtype)
                if self.cast_before_weight:
                    normalized = normalized.to(value.dtype)
                return (normalized * self.weight).to(value.dtype)

        cases = [
            (dtype, False, False)
            for dtype in (torch.float32, torch.float16, torch.bfloat16)
        ] + [(torch.bfloat16, True, cast) for cast in (False, True)]
        for dtype, weighted, cast_before_weight in cases:
            with self.subTest(
                dtype=dtype, weighted=weighted, cast_before_weight=cast_before_weight
            ):
                inputs = (torch.randn(3, 128, device="mps", dtype=dtype),)
                model = Norm(weighted, cast_before_weight)
                graph = CompiledMlxGraph(model=model, example_inputs=inputs)
                self.addCleanup(graph.close)
                if weighted:
                    self.assertEqual(
                        len(graph.weighted_norms), int(not cast_before_weight)
                    )
                else:
                    self.assertEqual(len(graph.norms), 1)
                torch.mps.synchronize()
                actual = mlx_to_torch(graph.launch(graph.bind(inputs))[0])
                torch.testing.assert_close(actual, model(*inputs))

    def test_whole_forward_preserves_logits_and_checks_attention_and_metadata(self):
        from sglang.kernels.ops.attention.mlx.radix_attention import radix_decode
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.hardware_backend.mps.compiled_region import (
            UnsupportedMlxRegion,
            discover_decode_region,
            static_metadata_matches,
        )
        from sglang.srt.hardware_backend.mps.compiled_runner import _DecodeModule
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_executor.forward_mode import (
            CaptureHiddenMode,
            ForwardMode,
        )
        from sglang.srt.runtime_context import get_context
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(vocab_size=17)
                self.embed = torch.nn.Embedding(
                    17, 64, device="mps", dtype=torch.bfloat16
                )
                self.layers = torch.nn.ModuleList(
                    [RadixAttention(1, 64, 0.125, 1, i) for i in range(2)]
                )
                self.lm_head = torch.nn.Linear(
                    64, 17, device="mps", dtype=torch.bfloat16
                )
                self.logits_processor = LogitsProcessor(self.config, logit_scale=1.75)
                self.repeat_attention = False
                self.read_sum = False
                self.mutate_metadata = False

            def forward(self, input_ids, forward_batch, positions):
                if self.mutate_metadata:
                    forward_batch.return_logprob = True
                hidden = self.embed(input_ids) + positions[:, None].to(torch.bfloat16)
                if self.read_sum:
                    hidden = hidden + forward_batch.seq_lens_sum
                for layer in self.layers:
                    hidden = layer(hidden, hidden, hidden, forward_batch)
                if self.repeat_attention:
                    hidden = self.layers[-1](hidden, hidden, hidden, forward_batch)
                return self.logits_processor(
                    input_ids, hidden, self.lm_head, forward_batch
                )

        with get_context().override_server_args(
            device="mps", tp_size=1, pp_size=1, enable_fp32_lm_head=True
        ):
            model = Model().eval()
            pools = tuple(
                torch.zeros(8, 1, 64, device="mps", dtype=torch.bfloat16)
                for _ in range(4)
            )
            table = torch.tensor([[1, 2, 3, 4]], device="mps", dtype=torch.int32)
            wrapper = _DecodeModule(
                model=model,
                req_pool=SimpleNamespace(req_to_token=table),
                kv_pool=SimpleNamespace(
                    get_kv_buffer=lambda i: pools[2 * i : 2 * i + 2],
                    page_size=1,
                ),
                region=discover_decode_region(model),
            )
            inputs = tuple(
                torch.tensor([value], device="mps", dtype=torch.int64)
                for value in (3, 0, 0, 1, 1)
            )
            with forward_context(ForwardContext(attn_backend=wrapper.attention)):
                graph = CompiledMlxGraph(
                    model=wrapper, example_inputs=inputs, attention=radix_decode
                )
                self.addCleanup(graph.close)
                batch = ForwardBatch(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=1,
                    input_ids=inputs[0],
                    req_pool_indices=inputs[2],
                    seq_lens=inputs[3],
                    out_cache_loc=inputs[4],
                    capture_hidden_mode=CaptureHiddenMode.NULL,
                    seq_lens_sum=1,
                    global_num_token_non_padded_cpu=1,
                    return_logprob=True,
                    top_logprobs_nums=[5],
                    token_ids_logprobs=[None],
                    extend_input_logprob_token_ids_gpu=torch.empty(0, device="mps"),
                )
                self.assertTrue(static_metadata_matches(batch, wrapper.static_reads))
                for token, position in ((3, 0), (4, 1)):
                    current = (
                        torch.full_like(inputs[0], token),
                        torch.full_like(inputs[1], position),
                        *inputs[2:],
                    )
                    expected = wrapper(*current)[0]
                    torch.mps.synchronize()
                    actual = mlx_to_torch(graph.launch(graph.bind(current))[0])
                    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
                model.repeat_attention = True
                with self.assertRaisesRegex(UnsupportedMlxRegion, "invocation order"):
                    CompiledMlxGraph(
                        model=wrapper, example_inputs=inputs, attention=radix_decode
                    )
                model.repeat_attention = False
                model.read_sum = True
                wrapper(*inputs)
                model.mutate_metadata = True
                with self.assertRaisesRegex(
                    UnsupportedMlxRegion, "mutate batch metadata"
                ):
                    CompiledMlxGraph(
                        model=wrapper, example_inputs=inputs, attention=radix_decode
                    )
            batch = ForwardBatch(
                forward_mode=ForwardMode.DECODE,
                batch_size=1,
                input_ids=inputs[0],
                req_pool_indices=inputs[2],
                seq_lens=inputs[3],
                out_cache_loc=inputs[4],
                seq_lens_sum=1,
            )
            self.assertIn("seq_lens_sum", wrapper.static_reads)
            self.assertFalse(static_metadata_matches(batch, wrapper.static_reads))

    def test_silu_does_not_round_sigmoid_before_multiplication(self):
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        inputs = (torch.linspace(-8, 8, 4096, device="mps", dtype=torch.bfloat16),)
        model = torch.nn.SiLU()
        graph = CompiledMlxGraph(model=model, example_inputs=inputs)
        self.addCleanup(graph.close)
        torch.mps.synchronize()
        actual = mlx_to_torch(graph.launch(graph.bind(inputs))[0])
        torch.testing.assert_close(actual, model(*inputs), rtol=0, atol=0)

    def test_structural_admission_rejects_ambiguous_or_reused_state(self):
        from sglang.srt.hardware_backend.mps.compiled_region import (
            UnsupportedMlxRegion,
            discover_decode_region,
        )
        from sglang.srt.layers.radix_attention import RadixAttention

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer = torch.nn.ModuleDict(
                    {
                        "blocks": torch.nn.ModuleList(
                            [
                                RadixAttention(
                                    num_heads=2,
                                    head_dim=64,
                                    scaling=0.125,
                                    num_kv_heads=1,
                                    layer_id=i,
                                )
                                for i in range(2)
                            ]
                        )
                    }
                )

            def forward(self, input_ids, forward_batch, position_ids):
                return input_ids

        model = Model()
        region = discover_decode_region(model)
        self.assertEqual(region.position_arg, "position_ids")
        self.assertEqual(tuple(x.layer_id for x in region.layers), (0, 1))
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.hardware_backend.mps.compiled_runner import CompiledMlxRunner

        runner = object.__new__(CompiledMlxRunner)
        runner.model_runner = SimpleNamespace(model=model)
        runner._model_structure = None
        runner._graphs = {}
        runner._unsupported_batches = {}
        runner._pending = None
        runner._refresh_region()
        graph = CompiledMlxGraph(
            model=torch.nn.Linear(4, 4, device="mps"),
            example_inputs=(torch.ones(1, 4, device="mps"),),
        )
        self.addCleanup(graph.close)
        runner._graphs[1] = graph
        added = torch.nn.Linear(4, 4, device="mps")
        model.transformer["blocks"][0].extra = added
        runner._refresh_region()
        self.assertTrue(graph.closed)
        self.assertFalse(runner._graphs)
        self.assertIn((added, "weight", True), runner._weight_sources)
        model.transformer["blocks"][1].layer_id = 0
        with self.assertRaisesRegex(UnsupportedMlxRegion, "unique"):
            discover_decode_region(model)
        model = Model()
        model.other = Model().transformer
        with self.assertRaisesRegex(UnsupportedMlxRegion, "one decoder stack"):
            discover_decode_region(model)
        model = Model()
        model.transformer["blocks"][1] = model.transformer["blocks"][0]
        with self.assertRaisesRegex(UnsupportedMlxRegion, "unique"):
            discover_decode_region(model)

        class UnknownArgument(Model):
            def forward(self, input_ids, positions, forward_batch, secret_state):
                return input_ids

        with self.assertRaisesRegex(UnsupportedMlxRegion, "secret_state"):
            discover_decode_region(UnknownArgument())

    def test_dense_activation_and_layernorm_lowerings_match_torch(self):
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        class Model(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.norm = torch.nn.LayerNorm(64, device="mps", dtype=dtype)

            def forward(self, x):
                original = x
                x = self.norm(x)
                return (
                    torch.nn.functional.gelu(x),
                    torch.nn.functional.gelu(x, approximate="tanh"),
                    torch.relu(x),
                    torch.tanh(x),
                    *torch.native_layer_norm(
                        original, (64,), self.norm.weight, self.norm.bias, self.norm.eps
                    ),
                )

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model = Model(dtype).eval()
                inputs = (torch.randn(3, 64, device="mps", dtype=dtype),)
                graph = CompiledMlxGraph(model=model, example_inputs=inputs)
                self.addCleanup(graph.close)
                torch.mps.synchronize()
                outputs = graph.launch(graph.bind(inputs))
                for actual, expected in zip(outputs, model(*inputs)):
                    torch.testing.assert_close(mlx_to_torch(actual), expected)

    def test_shared_sdpa_lowering_extends_compiled_regions(self):
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        class Model(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v)

        model = Model().eval()
        inputs = tuple(torch.randn(2, 4, 8, 32, device="mps") for _ in range(3))
        graph = CompiledMlxGraph(model=model, example_inputs=inputs)
        self.addCleanup(graph.close)
        torch.mps.synchronize()
        actual = mlx_to_torch(graph.launch(graph.bind(inputs))[0])
        torch.testing.assert_close(actual, model(*inputs))

    def test_custom_metal_lowering_survives_export_and_dependent_compile(self):
        import mlx.core as mx

        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        @torch.library.custom_op(
            "sglang_test_compiled::square_plus_one", mutates_args=()
        )
        def custom(x: torch.Tensor) -> torch.Tensor:
            return x.square() + 1

        @custom.register_fake
        def fake(x):
            return torch.empty_like(x)

        class Model(torch.nn.Module):
            def forward(self, x):
                return custom(x) * 0.5

        kernel = mx.fast.metal_kernel(
            name="test_compiled_square_plus_one",
            input_names=["x"],
            output_names=["out"],
            source="uint i = thread_position_in_grid.x; out[i] = x[i] * x[i] + 1;",
        )

        def lower(x):
            return kernel(
                inputs=[x],
                grid=(x.size, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[x.shape],
                output_dtypes=[x.dtype],
            )[0]

        model = Model().eval()
        inputs = (torch.randn(2, 32, device="mps"),)
        with self.assertRaisesRegex(ValueError, "no MLX lowering"):
            CompiledMlxGraph(model=model, example_inputs=inputs)
        torch.mps.synchronize()
        graph = CompiledMlxGraph(
            model=model,
            example_inputs=inputs,
            custom_lowerings={
                torch.ops.sglang_test_compiled.square_plus_one.default: lower
            },
        )
        self.addCleanup(graph.close)
        arrays = graph.bind(inputs)
        first = graph.launch(arrays)
        second = graph.launch(first)
        torch.testing.assert_close(mlx_to_torch(second[0]), model(model(*inputs)))

    def test_host_alias_retains_offset_storage_and_live_updates(self):
        from sglang.srt.hardware_backend.mps.compiled_graph import host_alias

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                source = torch.arange(24, dtype=dtype, device="mps").reshape(6, 4)
                view = source[2:5]
                torch.mps.synchronize()
                alias = host_alias(view)
                source.add_(7)
                torch.mps.synchronize()
                torch.testing.assert_close(alias, view.cpu())
                expected = alias.clone()
                del source, view
                gc.collect()
                torch.testing.assert_close(alias, expected)

    def test_async_requires_compiled_local_mps_execution(self):
        from sglang.srt.server_args import ServerArgs

        self.assertEqual(ServerArgs(model_path="dummy").mps_execution_backend, "eager")
        for option in (
            {"enable_hierarchical_cache": True},
            {"enable_lmcache": True},
            {"enable_session_radix_cache": True},
            {"disable_overlap_schedule": False},
        ):
            with (
                self.subTest(option=option),
                self.assertRaisesRegex(ValueError, "local"),
            ):
                ServerArgs(
                    model_path="dummy",
                    device="mps",
                    mps_execution_backend="mlx-compiled",
                    **{"disable_overlap_schedule": True, **option},
                ).resolve_once()
        with self.assertRaisesRegex(ValueError, "speculative"):
            ServerArgs(
                model_path="dummy",
                device="mps",
                mps_execution_backend="mlx-compiled",
                disable_overlap_schedule=True,
                speculative_algorithm="EAGLE",
            ).resolve_once()
        with self.assertRaisesRegex(ValueError, "standard Torch MPS"):
            ServerArgs(
                model_path="dummy",
                device="cpu",
                mps_execution_backend="mlx-compiled",
            ).resolve_once()

    def test_mutation_and_changed_attribute_metadata_fail_closed(self):
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph

        class Mutating(torch.nn.Module):
            def forward(self, x):
                return x.add_(1)

        with self.assertRaisesRegex(ValueError, "mutate"):
            CompiledMlxGraph(
                model=Mutating(), example_inputs=(torch.ones(4, device="mps"),)
            )
        model = torch.nn.Linear(4, 4, device="mps").eval()
        inputs = (torch.ones(1, 4, device="mps"),)
        graph = CompiledMlxGraph(model=model, example_inputs=inputs)
        graph.bind(inputs)
        weight = model.weight
        for replacement in (
            weight.T,
            weight.to(torch.float16),
            weight.cpu(),
            torch.ones(8, 4, device="mps"),
        ):
            model.weight = torch.nn.Parameter(replacement)
            with self.subTest(signature=(replacement.shape, replacement.stride())):
                with self.assertRaisesRegex(ValueError, "attribute metadata"):
                    graph.bind(inputs)
        model.weight = weight
        with self.assertRaisesRegex(ValueError, "input shape, dtype, stride"):
            graph.bind((torch.ones(1, 8, device="mps")[:, ::2],))
        graph.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            graph.bind(inputs)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            graph.launch(())

    def test_enqueue_precedes_current_wait_and_stale_results_are_discarded(self):
        """Only unmodified greedy sampling may enqueue read-only lookahead."""
        import mlx.core as mx

        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.hardware_backend.mps.compiled_runner import (
            CompiledMlxRunner,
            _batch_inputs,
        )
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.runtime_context import get_context
        from sglang.srt.sampling.sampling_batch_info import (
            SamplingBatchInfo,
            SamplingFacts,
        )

        self.enterContext(get_context().override_server_args(device="mps"))

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(4, 4, device="mps")

            def forward(self, ids, positions, requests, lengths, locations):
                logits = self.embedding(ids)
                kv = logits.reshape(1, -1, 1, 4)
                return logits, kv, kv

        model = Decoder().eval()
        table = torch.zeros(4, 32, device="mps", dtype=torch.int32)
        table[1, 1] = 5
        batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=1,
            input_ids=torch.tensor([1], device="mps"),
            positions=torch.tensor([1], device="mps"),
            req_pool_indices=torch.tensor([1], device="mps"),
            seq_lens=torch.tensor([2], device="mps"),
            seq_lens_sum=2,
            out_cache_loc=torch.tensor([5], device="mps"),
        )
        batch.sampling_info = SamplingBatchInfo.greedy(bs=1, vocab_size=4, device="mps")
        graph = CompiledMlxGraph(model=model, example_inputs=_batch_inputs(batch))
        self.addCleanup(graph.close)
        runner = object.__new__(CompiledMlxRunner)
        runner._prefill = False
        runner.model_runner = SimpleNamespace(
            model=model,
            model_config=SimpleNamespace(context_len=32),
            req_to_token_pool=SimpleNamespace(
                req_to_token=table, req_generation=torch.zeros(4, dtype=torch.int64)
            ),
        )
        runner._max_batch_size = 4
        runner._unsupported_reason = None
        runner._unsupported_batches = {}
        runner._model_structure = (
            model,
            tuple(
                (module, tuple(module._modules.items())) for module in model.modules()
            ),
        )
        runner._weight_sources = ((model.embedding, "weight", True),)
        model.static_reads = {}
        runner._fallback_reasons = set()
        runner._layers = ()
        runner._async = False
        runner._pending = None
        runner.execution_count = runner.prefetch_count = 0
        runner.prefetch_hits = runner.prefetch_discards = 0
        runner.prefetch_discard_reasons = {}
        events = []
        launch, evaluate = graph.launch, mx.eval

        torch.mps.synchronize()
        synchronous = graph.launch(graph.bind(_batch_inputs(batch)))
        runner._prefetch(
            graph=graph,
            arrays=graph.bind(_batch_inputs(batch)),
            outputs=synchronous,
            batch=batch,
            metadata=runner._metadata(batch),
            weights=runner._weights(),
        )
        self.assertIsNone(runner._pending)
        from sglang.srt.runtime_context import get_context

        with get_context().override_server_args(disable_overlap_schedule=False):
            with self.assertRaisesRegex(RuntimeError, "normal scheduler"):
                runner.enable_lookahead()
            self.assertFalse(runner._async)
        with get_context().override_server_args(disable_overlap_schedule=True):
            runner.enable_lookahead()

        for sampling_options in (
            {"all_greedy": False},
            {"grammar": True},
            {"logit_bias": True},
            {"penalties": True},
            {"custom_logit_processor": True},
            {"watermark": True},
        ):
            with self.subTest(sampling_options=tuple(sampling_options)):
                batch.sampling_info = SamplingBatchInfo(
                    vocab_size=4,
                    device="mps",
                    facts=SamplingFacts(**{"all_greedy": True, **sampling_options}),
                )
                runner._prefetch(
                    graph=graph,
                    arrays=graph.bind(_batch_inputs(batch)),
                    outputs=synchronous,
                    batch=batch,
                    metadata=runner._metadata(batch),
                    weights=runner._weights(),
                )
                self.assertIsNone(runner._pending)
                self.assertEqual(runner.prefetch_count, 0)
        batch.sampling_info = SamplingBatchInfo.greedy(bs=1, vocab_size=4, device="mps")

        def record_launch(*args, **kwargs):
            events.append("launch")
            return launch(*args, **kwargs)

        def record_wait(*args, **kwargs):
            events.append("wait")
            return evaluate(*args, **kwargs)

        with (
            patch.object(runner, "_graph", return_value=graph),
            patch.object(
                runner,
                "_validate_metadata",
                side_effect=lambda _: torch.mps.synchronize(),
            ),
            patch.object(graph, "launch", side_effect=record_launch),
            patch.object(mx, "eval", side_effect=record_wait),
        ):
            result = runner.execute(batch)
        self.assertEqual(events[:3], ["launch", "launch", "wait"])
        torch.testing.assert_close(
            result.next_token_logits, model.embedding(batch.input_ids)
        )
        runner.drain()
        pending = runner._pending
        runner.model_runner.model_config.context_len = 2
        runner._pending = None
        count = runner.prefetch_count
        runner._prefetch(
            graph=graph,
            arrays=graph.bind(_batch_inputs(batch)),
            outputs=pending.outputs,
            batch=batch,
            metadata=runner._metadata(batch),
            weights=runner._weights(),
        )
        self.assertIsNone(runner._pending)
        self.assertEqual(runner.prefetch_count, count)
        runner.model_runner.model_config.context_len = 32
        runner._pending = pending
        batch.input_ids = torch.tensor(pending.tokens.tolist(), device="mps")
        batch.positions = batch.positions + 1
        batch.seq_lens = batch.seq_lens + 1
        torch.mps.synchronize()
        metadata, weights = runner._metadata(batch), runner._weights()
        self.assertIs(
            runner._consume(
                graph=graph, batch=batch, metadata=metadata, weights=weights
            ),
            pending.outputs,
        )
        self.assertEqual(runner.prefetch_hits, 1)
        for changed in ("generation", "length", "weights", "tokens", "prefix_slot"):
            with self.subTest(changed=changed):
                runner._pending = pending
                candidate, stamp = metadata, weights
                if changed == "generation":
                    candidate = (*metadata[:3], (1,))
                elif changed == "length":
                    candidate = (metadata[0], (4,), *metadata[2:])
                elif changed == "weights":
                    original = model.embedding.weight.detach().clone()
                    with torch.no_grad():
                        model.embedding.weight.add_(1)
                    stamp = runner._weights()
                    with torch.no_grad():
                        model.embedding.weight.copy_(original)
                elif changed == "tokens":
                    batch.input_ids = (batch.input_ids + 1) % 4
                else:
                    table[1, 1] = 6
                torch.mps.synchronize()
                self.assertIsNone(
                    runner._consume(
                        graph=graph, batch=batch, metadata=candidate, weights=stamp
                    )
                )
                batch.input_ids = torch.tensor(pending.tokens.tolist(), device="mps")
        self.assertEqual(runner.prefetch_discards, 5)
        self.assertEqual(
            runner.prefetch_discard_reasons,
            {"metadata": 2, "weights": 1, "tokens": 1, "cache_mapping": 1},
        )
        runner._pending = pending
        batch.forward_mode = ForwardMode.EXTEND
        self.assertFalse(runner.can_run_graph(batch))
        self.assertIsNone(runner._pending)

    def test_embedding_unbounded_slice_and_live_nonpersistent_buffer(self):
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        class Embedding(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(16, 8, device="mps")
                self.register_buffer(
                    "offset", torch.ones(8, device="mps"), persistent=False
                )

            def forward(self, ids):
                result = torch.ops.aten.alias.default(self.embedding(ids)[:, :])
                return result + self.offset

        model = Embedding().eval()
        inputs = (torch.tensor([1, 3], device="mps"),)
        with torch.no_grad():
            graph = CompiledMlxGraph(model=model, example_inputs=inputs)
            for replacement in (False, True):
                if replacement:
                    model.offset = torch.full((8,), 3.0, device="mps")
                torch.mps.synchronize()
                actual = graph.launch(graph.bind(inputs))
                torch.testing.assert_close(mlx_to_torch(actual[0]), model(*inputs))
            graph.close()

    def test_aliased_module_bindings_follow_submodule_replacement(self):
        """Exported alias paths must survive enumeration and subtree replacement."""
        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        class Branch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4, device="mps")
                self.register_buffer(
                    "offset", torch.randn(4, device="mps"), persistent=False
                )

            def forward(self, x):
                return self.linear(x) + self.offset

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.left = Branch()
                self.right = self.left

            def forward(self, x):
                return self.right(x)

        model = Model().eval()
        inputs = (torch.randn(2, 4, device="mps"),)
        with torch.no_grad():
            graph = CompiledMlxGraph(model=model, example_inputs=inputs)
            self.addCleanup(graph.close)
            for replace in (False, True):
                with self.subTest(replace=replace):
                    if replace:
                        model.right = Branch()
                    torch.mps.synchronize()
                    output = graph.launch(graph.bind(inputs))
                    actual, expected = mlx_to_torch(output[0]), model(*inputs)

                    def failure_details(message):
                        import platform
                        import subprocess
                        from copy import deepcopy
                        from importlib.metadata import version

                        cpu = (
                            deepcopy(model)
                            .cpu()
                            .double()(*[x.cpu().double() for x in inputs])
                        )
                        linear = model.right.linear
                        without_bias = torch.nn.functional.linear(
                            inputs[0], linear.weight, None
                        )
                        explicit_bias = without_bias + linear.bias + model.right.offset
                        components = {
                            "input": inputs[0].cpu().tolist(),
                            "weight": linear.weight.cpu().tolist(),
                            "bias": linear.bias.cpu().tolist(),
                            "offset": model.right.offset.cpu().tolist(),
                            "mps_linear": linear(inputs[0]).cpu().tolist(),
                            "mps_no_bias": without_bias.cpu().tolist(),
                            "mps_explicit_bias_and_offset": explicit_bias.cpu().tolist(),
                            "eager_minus_cpu": (expected.cpu().double() - cpu).tolist(),
                        }
                        return (
                            f"{message}\nreplace={replace}, hardware={platform.platform()}, "
                            f"chip={subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()}, "
                            f"torch={torch.__version__}, torch_git={torch.version.git_version}, "
                            f"mlx={version('mlx')}\nactual={actual.cpu().tolist()}\n"
                            f"eager={expected.cpu().tolist()}\ncpu_fp64={cpu.tolist()}\n"
                            f"components={components}\n"
                            f"bindings={[(i, str(view.torch_tensor.dtype), tuple(view.torch_tensor.shape), tuple(view.torch_tensor.stride()), view.torch_tensor.storage_offset()) for i, view in graph.views.items()]}"
                        )

                    torch.testing.assert_close(actual, expected, msg=failure_details)

    def test_compiled_live_weights_and_dependent_launch(self):
        import mlx.core as mx

        from sglang.srt.hardware_backend.mps.compiled_graph import CompiledMlxGraph
        from sglang.srt.utils.tensor_bridge import mlx_to_torch

        model = (
            torch.nn.Sequential(
                torch.nn.Linear(32, 32), torch.nn.SiLU(), torch.nn.Linear(32, 32)
            )
            .to("mps")
            .eval()
        )
        inputs = (torch.randn(2, 32, device="mps"),)
        with torch.no_grad():
            graph = CompiledMlxGraph(model=model, example_inputs=inputs)
            torch.mps.synchronize()
            flat = graph.bind(inputs)
            first = graph.launch(flat)
            following = list(flat)
            user_index = next(
                i
                for i, (kind, _) in enumerate(graph.bindings)
                if kind.name == "USER_INPUT"
            )
            following[user_index] = first[0]
            second = graph.launch(tuple(following))
            # Both dependent calls were submitted before any host materialization.
            mx.eval(*second)
            torch.testing.assert_close(
                mlx_to_torch(second[0]), model(model(*inputs)), atol=1e-5, rtol=1e-4
            )
            model[0].weight.add_(0.1)
            torch.mps.synchronize()
            updated = graph.launch(graph.bind(inputs))
            torch.testing.assert_close(
                mlx_to_torch(updated[0]), model(*inputs), atol=1e-5, rtol=1e-4
            )
            model[0].weight = torch.nn.Parameter(model[0].weight * 0.5)
            torch.mps.synchronize()
            replaced = graph.launch(graph.bind(inputs))
            exported = mlx_to_torch(replaced[0])
            expected = model(*inputs).clone()
            graph.close()
            torch.testing.assert_close(exported, expected, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
