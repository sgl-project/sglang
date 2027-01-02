"""Manual SM120/SM121 checks for the opt-in cuTile NVFP4 adapter.

Run this file in an installed SGLang GPU development environment. Set
SGLANG_TEST_MINIMAX_LAYER30_DIR to a directory containing config.json,
model.safetensors.index.json and the shards holding layer-30 experts 0-31
to enable real-weight checks. SGLANG_TEST_CUTILE_LARGE_BATCH=1 additionally
enables the full 128-expert checkpoint case and workspace measurements; the
checkpoint directory must then contain all layer-30 expert shards.

These are layer correctness tests, not a full-model quality evaluation.
Latency measurements belong in benchmark/kernels/flashinfer_cutile/.
No model server or downloads are started.
"""

import gc
import json
import unittest
import weakref

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_schedule,
    reset_context,
)
from sglang.test.kernels.flashinfer_cutile_nvfp4 import (
    _activation_reference,
    _direct_dispatch,
    _direct_flashinfer,
    _dispatch,
    _load_checkpoint_layer,
    _packed_synthetic_layer,
    _peer_dispatch,
    _reference,
    _reference_token_indices,
    _relative_l2,
    _select_dispatch_rows,
    _slice_layer_for_tp,
    _synthetic_layer,
    _weight_storage_inventory,
)
from sglang.test.test_utils import CustomTestCase


class TestFlashInferCuTileNvfp4(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires an SM120/SM121 GPU")
        if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
            raise unittest.SkipTest("cuTile NVFP4 is restricted to SM120/SM121")
        from sglang.srt.layers.moe.moe_runner import flashinfer_cutile

        cls.adapter = flashinfer_cutile

    def setUp(self):
        super().setUp()
        torch.manual_seed(17)
        reset_context()
        self.addCleanup(reset_context)
        self.enterContext(
            get_context().override_server_args(
                max_prefill_tokens=512, disable_cuda_graph=True
            )
        )
        self.enterContext(get_exec().graph.override(cuda_graph_config=None))
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.FLASHINFER_CUTILE,
                a2a_backend=MoeA2ABackend.NONE,
            )
        )

    def _run_case(
        self,
        layer,
        tokens,
        *,
        dispatch=None,
        capacity=None,
        expect_clamp=False,
        reference_tokens=None,
        compare_unchunked=False,
    ):
        capacity = max(512, tokens) if capacity is None else capacity
        self.enterContext(get_schedule().override(max_prefill_tokens=capacity))
        dispatch = _dispatch(layer, tokens) if dispatch is None else dispatch
        x = dispatch.hidden_states
        ids = dispatch.topk_output.topk_ids
        weights = dispatch.topk_output.topk_weights
        factor = layer.moe_runner_config.routed_scaling_factor
        factor = 1.0 if factor is None else factor
        reference_indices = _reference_token_indices(
            tokens, tokens if reference_tokens is None else reference_tokens
        )
        selected = _select_dispatch_rows(dispatch, reference_indices)
        reference, stats = _reference(
            layer,
            selected.hidden_states,
            selected.topk_output.topk_ids,
            selected.topk_output.topk_weights,
            return_stats=True,
        )
        reference = reference * factor
        bf16_reference = (
            _reference(
                layer,
                selected.hidden_states,
                selected.topk_output.topk_ids,
                selected.topk_output.topk_weights,
                quantize_activations=False,
            )
            * factor
        )
        if expect_clamp:
            self.assertGreater(stats["clamped_fraction"], 0.01)
        # Use identical per-call shapes for the bit-exact integration oracle.
        # The unchunked oracle below is a separate, cross-shape comparison.
        chunk_size = min(capacity, 8192)
        direct, direct_weights = _direct_flashinfer(layer, capacity=chunk_size)
        unsplit = (
            _direct_flashinfer(layer, capacity=max(capacity, tokens))
            if compare_unchunked
            else None
        )
        prepared = self.adapter.prepare_flashinfer_cutile_nvfp4_weights(
            layer, layer.moe_runner_config
        )
        runner = self.adapter.FlashInferCuTileRunnerCore(layer.moe_runner_config)

        def run():
            return runner.run_from_dispatch(
                dispatch, prepared, layer.moe_runner_config
            ).hidden_states

        def direct_run():
            result = _direct_dispatch(
                direct, direct_weights, dispatch, chunk_size=chunk_size
            )
            return result if factor == 1.0 else result * factor

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            expected = direct_run().clone()
            actual = run().clone()
            self.assertTrue(torch.isfinite(actual).all().item())
            # Same kernel through two entry points must be bit-identical.
            self.assertTrue(
                torch.equal(actual.view(torch.int16), expected.view(torch.int16))
            )
            sampled_actual = actual[reference_indices].float()
            relative = (sampled_actual - reference).norm() / reference.norm().clamp_min(
                1e-8
            )
            bf16_relative = (
                sampled_actual - bf16_reference
            ).norm() / bf16_reference.norm().clamp_min(1e-8)
            unchunked_relative = None
            if unsplit is not None:
                unchunked = _direct_dispatch(*unsplit, dispatch) * factor
                unchunked_relative = (
                    (actual.float() - unchunked.float()).norm()
                    / unchunked.float().norm().clamp_min(1e-8)
                ).item()
                self.assertLess(unchunked_relative, 0.05)
            # Predeclared integration bound, separate from W4A4-vs-W4A16 loss.
            # Do not loosen it to accommodate a failing GPU run without first
            # investigating the numerical reference and reporting both errors.
            self.assertLess(relative.item(), 0.05)
            for repeat in range(20):
                with self.subTest(repeat=repeat):
                    self.assertTrue(
                        torch.equal(actual.view(torch.int16), run().view(torch.int16))
                    )
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = run()
            graph.replay()
            self.assertTrue(
                torch.equal(captured.view(torch.int16), actual.view(torch.int16))
            )
            # Mutate storage, not Python tensor references: a graph must read
            # fresh activations AND routes on replay, including changed padding.
            for replay in range(4):
                replacement = _dispatch(layer, tokens, input_std=0.5 + replay * 0.25)
                replacement.topk_output.topk_ids.add_(replay + 1).remainder_(
                    layer.num_experts
                )
                replacement.topk_output.topk_ids[::3, -1] = -1
                x.copy_(replacement.hidden_states)
                ids.copy_(replacement.topk_output.topk_ids)
                weights.copy_(replacement.topk_output.topk_weights * (replay + 1) / 4)
                # Replay activates the padded tail. A repeated prefix slice must differ.
                if tokens > chunk_size:
                    weights[-1].mul_(0.5)
                eager_changed = run().clone()
                direct_changed = direct_run().clone()
                graph.replay()
                torch.testing.assert_close(captured, eager_changed, rtol=0, atol=0)
                self.assertTrue(
                    torch.equal(
                        captured.view(torch.int16), direct_changed.view(torch.int16)
                    )
                )
            stream.synchronize()
            # Captured workspaces stay alive until graph destruction; no
            # reset_context or cache eviction is performed while this is live.
            del graph
        torch.cuda.current_stream().wait_stream(stream)
        print(
            json.dumps(
                {
                    "tokens": tokens,
                    "experts": layer.num_experts,
                    "relative_l2_nvfp4_reference": relative.item(),
                    "relative_l2_bf16_reference": bf16_relative.item(),
                    "clamped_fraction": stats["clamped_fraction"],
                    "repeatability_calls": 20,
                    "changed_input_graph_replays": 4,
                    "reference_indices": reference_indices,
                    "direct_chunked_bit_identity": True,
                    "relative_l2_unchunked": unchunked_relative,
                    "chunk_size": chunk_size,
                },
                sort_keys=True,
            )
        )
        return actual

    def test_large_geometry_skewed_routes_and_swap_negative_control(self):
        for seed in (0, 1):
            layer = _packed_synthetic_layer(seed)
            for skewed in (False, True):
                with self.subTest(seed=seed, skewed=skewed):
                    dispatch = _peer_dispatch(layer, 412, seed=seed, skewed=skewed)
                    x, routes = dispatch.hidden_states, dispatch.topk_output
                    normal = _reference(layer, x, routes.topk_ids, routes.topk_weights)
                    wrong = _reference(
                        layer,
                        x,
                        routes.topk_ids,
                        routes.topk_weights,
                        swap_gate_up=True,
                    )
                    diagnostic = _reference(
                        layer,
                        x,
                        routes.topk_ids,
                        routes.topk_weights,
                        reference_mode="peer-diagnostic",
                    )
                    if skewed:
                        self.assertEqual(torch.unique(routes.topk_ids).numel(), 4)
                    actual = self._run_case(layer, 412, dispatch=dispatch)
                    good_error = _relative_l2(actual, normal)
                    bad_error = _relative_l2(actual, wrong)
                    self.assertLess(good_error, 0.05)
                    self.assertGreater(bad_error, 5 * good_error)
                    print(
                        json.dumps(
                            dict(
                                test="skew_and_swap",
                                seed=seed,
                                skewed=skewed,
                                experts=16,
                                empty_experts=12 if skewed else 0,
                                reference_l2=good_error,
                                swapped_l2=bad_error,
                                peer_diagnostic_l2=_relative_l2(actual, diagnostic),
                                swap_ratio_limit=5,
                            ),
                            sort_keys=True,
                        )
                    )

    def test_large_geometry_unclamped_negative_control(self):
        layer = _packed_synthetic_layer(0)
        dispatch = _peer_dispatch(layer, 412, seed=0, input_std=32)
        x, routes = dispatch.hidden_states, dispatch.topk_output
        reference, stats = _reference(
            layer, x, routes.topk_ids, routes.topk_weights, return_stats=True
        )
        wrong = _reference(
            layer, x, routes.topk_ids, routes.topk_weights, apply_clamp=False
        )
        self.assertGreater(stats["clamped_fraction"], 0.01)
        self.assertGreater(_relative_l2(wrong, reference), 0.2)
        actual = self._run_case(layer, 412, dispatch=dispatch, expect_clamp=True)
        self.assertLess(_relative_l2(actual, reference), 0.05)
        self.assertGreater(_relative_l2(actual, wrong), 0.2)
        print(
            json.dumps(
                dict(
                    test="unclamped_negative_control",
                    input_std=32,
                    **stats,
                    reference_l2=_relative_l2(actual, reference),
                    unclamped_l2=_relative_l2(actual, wrong),
                    unclamped_reference_l2=_relative_l2(wrong, reference),
                ),
                sort_keys=True,
            )
        )

    def test_padding_preserves_real_rows_across_batch_shapes(self):
        layer = _packed_synthetic_layer(0)
        cfg = layer.moe_runner_config
        prepared = self.adapter.prepare_flashinfer_cutile_nvfp4_weights(layer, cfg)
        runner = self.adapter.FlashInferCuTileRunnerCore(cfg)
        dispatch = _peer_dispatch(layer, 64, seed=0)
        small = _select_dispatch_rows(dispatch, list(range(48)))
        expected = runner.run_from_dispatch(small, prepared, cfg).hidden_states.clone()
        dispatch.topk_output.topk_ids[48:] = -1
        actual = runner.run_from_dispatch(dispatch, prepared, cfg).hidden_states.clone()
        self.assertLess(_relative_l2(actual[:48], expected), 0.01)
        self.assertEqual(torch.count_nonzero(actual[48:]).item(), 0)
        dispatch.topk_output.topk_ids[0, -1] = -1
        partial = runner.run_from_dispatch(
            dispatch, prepared, cfg
        ).hidden_states.clone()
        dispatch.topk_output.topk_ids[0, -1] = 0
        dispatch.topk_output.topk_weights[0, -1] = 0
        neutral = runner.run_from_dispatch(dispatch, prepared, cfg).hidden_states
        self.assertTrue(
            torch.equal(partial.view(torch.int16), neutral.view(torch.int16))
        )
        print(
            json.dumps(
                dict(
                    test="padding_cross_batch",
                    real_rows=48,
                    padded_rows=16,
                    relative_l2=_relative_l2(actual[:48], expected),
                )
            )
        )

    @unittest.skipUnless(
        envs.SGLANG_TEST_CUTILE_LARGE_BATCH.get(),
        "enable large-batch tests for workspace invariants",
    )
    def test_warm_workspace_is_stable_and_bounded(self):
        layer = _packed_synthetic_layer(0)
        cfg = layer.moe_runner_config
        self.enterContext(get_schedule().override(max_prefill_tokens=16384))
        prepared = self.adapter.prepare_flashinfer_cutile_nvfp4_weights(layer, cfg)
        runner = self.adapter.FlashInferCuTileRunnerCore(cfg)
        large = _peer_dispatch(layer, 8193, seed=0)
        dispatches = {
            n: _select_dispatch_rows(large, list(range(n))) for n in (8192, 8193)
        }
        # Warm both sizes first. All inputs/weights live before the baseline.
        for dispatch in dispatches.values():
            result = runner.run_from_dispatch(dispatch, prepared, cfg).hidden_states
            del result
        torch.cuda.synchronize()
        gc.collect()
        held = torch.cuda.memory_allocated()
        peaks = {}
        for tokens, dispatch in dispatches.items():
            peaks[tokens] = []
            for repeat in range(3):
                torch.cuda.reset_peak_memory_stats()
                result = runner.run_from_dispatch(dispatch, prepared, cfg).hidden_states
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()
                live = torch.cuda.memory_allocated()
                del result
                torch.cuda.synchronize()
                self.assertEqual(torch.cuda.memory_allocated(), held)
                peaks[tokens].append(peak)
                print(
                    json.dumps(
                        dict(
                            test="warm_workspace",
                            tokens=tokens,
                            repeat=repeat,
                            held_bytes=held,
                            output_live_allocated_bytes=live,
                            output_released_allocated_bytes=torch.cuda.memory_allocated(),
                            peak_bytes=peak,
                            reserved_bytes=torch.cuda.memory_reserved(),
                        ),
                        sort_keys=True,
                    )
                )
        self.assertLess(
            max(peaks[8193]), max(peaks[8192]) + 3 * 8193 * cfg.hidden_size * 2
        )

    def test_same_geometry_layers_share_one_execution(self):
        one, two = _synthetic_layer(), _synthetic_layer()
        first = self.adapter.FlashInferCuTileRunnerCore(one.moe_runner_config)
        second = self.adapter.FlashInferCuTileRunnerCore(two.moe_runner_config)
        weights = [
            self.adapter.prepare_flashinfer_cutile_nvfp4_weights(x, x.moe_runner_config)
            for x in (one, two)
        ]
        inputs = _dispatch(one, 64)
        first.run_from_dispatch(inputs, weights[0], one.moe_runner_config)
        first_owner = first._get_execution(inputs.hidden_states.device)
        second.run_from_dispatch(inputs, weights[1], two.moe_runner_config)
        second_owner = second._get_execution(inputs.hidden_states.device)
        self.assertIs(first_owner, second_owner)
        self.assertIsNot(weights[0].weight_pack, weights[1].weight_pack)
        print(
            json.dumps(
                dict(
                    test="multi_layer_owner",
                    layers=2,
                    execution_owner_ids=[id(first_owner), id(second_owner)],
                )
            )
        )

    @unittest.skipUnless(
        envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get(),
        "checkpoint required for production weight ownership audit",
    )
    def test_real_prepared_weight_storage_has_no_retained_source_copy(self):
        from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4MoE

        for experts in (32, 128):
            if experts == 128 and not envs.SGLANG_TEST_CUTILE_LARGE_BATCH.get():
                continue
            layer = _load_checkpoint_layer(
                envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get(), experts=experts
            )
            names = (
                "w13_weight_packed",
                "w2_weight_packed",
                "w13_weight_scale",
                "w2_weight_scale",
            )
            source = {
                name: dict(
                    ref=weakref.ref(getattr(layer, name)),
                    ptr=getattr(layer, name).untyped_storage().data_ptr(),
                    bytes=getattr(layer, name).untyped_storage().nbytes(),
                )
                for name in names
            }
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            scheme = MiniMaxM3Nvfp4MoE()
            scheme.create_moe_runner(layer, layer.moe_runner_config)
            scheme.process_weights_after_loading(layer)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            gc.collect()
            inventory = _weight_storage_inventory(scheme.cutile_quant_info.weight_pack)
            self.assertTrue(inventory["tensors"])
            owned = {t["storage_ptr"] for t in inventory["tensors"]}
            for name, original in source.items():
                self.assertIsNone(getattr(layer, name))
                # A source tensor may be the very tensor used by the prepared
                # view (not a duplicate); all other source objects must die.
                if original["ref"]() is not None:
                    self.assertIn(original["ptr"], owned)
            packed = {
                t["storage_ptr"]
                for t in inventory["tensors"]
                if t["dtype"] == "torch.uint8"
            }
            self.assertEqual(len(packed), 2)
            print(
                json.dumps(
                    dict(
                        test="production_weight_storage",
                        experts=experts,
                        **inventory,
                        source_large_storage_bytes=sum(
                            x["bytes"] for x in source.values()
                        ),
                        allocated_before=before,
                        allocated_after=torch.cuda.memory_allocated(),
                        preparation_peak_bytes=peak,
                        reserved_bytes=torch.cuda.memory_reserved(),
                        source_objects_alive={
                            n: x["ref"]() is not None for n, x in source.items()
                        },
                    ),
                    sort_keys=True,
                )
            )
            del layer, scheme
            gc.collect()

    def test_activation_reference_midpoints(self):
        # +/-6 anchors each 16-value block to the chosen E4M3 scale. Explicit
        # expected values distinguish midpoint ties from either neighbor;
        # they do not call FlashInfer or the quantizer under test.
        midpoints = torch.tensor(
            [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
            device="cuda",
            dtype=torch.bfloat16,
        )
        anchor = torch.tensor([6.0], device="cuda", dtype=torch.bfloat16)
        lower = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda", dtype=torch.float32
        )
        upper = torch.tensor(
            [0.5, 1, 1.5, 2, 3, 4, 6, 6], device="cuda", dtype=torch.float32
        )
        for block_scale in (0.5, 1.0, 2.0):
            for offset, expected_magnitudes in (
                (-0.0625, lower),
                (0.0, lower),
                (0.0625, upper),
            ):
                with self.subTest(block_scale=block_scale, offset=offset):
                    positive = torch.cat((midpoints + offset, anchor))
                    values = torch.cat((positive, -positive))[None] * block_scale
                    expected = (
                        torch.cat((expected_magnitudes, -expected_magnitudes))[None]
                        * block_scale
                    )
                    torch.testing.assert_close(
                        _activation_reference(values), expected, rtol=0, atol=0
                    )
        zeros = torch.zeros(2, 32, device="cuda", dtype=torch.bfloat16)
        torch.testing.assert_close(
            _activation_reference(zeros), zeros.float(), rtol=0, atol=0
        )

    def test_synthetic_eager_graph_and_repeatability(self):
        for tokens in (1, 64, 129):
            with self.subTest(tokens=tokens):
                self._run_case(_synthetic_layer(), tokens)

    @unittest.skipUnless(
        envs.SGLANG_TEST_CUTILE_LARGE_BATCH.get(),
        "set SGLANG_TEST_CUTILE_LARGE_BATCH=1 for chunk-boundary Graph checks",
    )
    def test_chunk_boundaries_eager_graph_and_padding(self):
        for tokens in (4097, 8191, 8192, 8193, 16384, 16385):
            capacity = 4096 if tokens == 4097 else 16384
            with self.subTest(tokens=tokens, capacity=capacity):
                layer = _synthetic_layer(distinct_gate_up_scales=True)
                layer.moe_runner_config.routed_scaling_factor = 1.75
                dispatch = _dispatch(layer, tokens)
                ids = dispatch.topk_output.topk_ids.long()
                for index in (0, 8191, 8192, 16383, 16384):
                    if index < tokens:
                        ids[index, -1] = -1
                ids[-1] = -1
                # Strided rows exercise per-chunk normalization, including tail.
                dispatch = dispatch._replace(
                    hidden_states=dispatch.hidden_states.repeat_interleave(2, dim=1)[
                        :, ::2
                    ],
                    topk_output=dispatch.topk_output._replace(
                        topk_ids=ids.repeat_interleave(2, dim=1)[:, ::2],
                        topk_weights=dispatch.topk_output.topk_weights.bfloat16(),
                    ),
                )
                actual = self._run_case(
                    layer,
                    tokens,
                    dispatch=dispatch,
                    capacity=capacity,
                    reference_tokens=64,
                    compare_unchunked=True,
                )
                self.assertEqual(torch.count_nonzero(actual[-1]).item(), 0)

    @unittest.skipUnless(
        envs.SGLANG_TEST_CUTILE_LARGE_BATCH.get(),
        "set SGLANG_TEST_CUTILE_LARGE_BATCH=1 for cold-tail capture rejection",
    )
    def test_chunked_capture_requires_tail_warmup(self):
        layer = _synthetic_layer()
        cfg = layer.moe_runner_config
        prepared = self.adapter.prepare_flashinfer_cutile_nvfp4_weights(layer, cfg)
        runner = self.adapter.FlashInferCuTileRunnerCore(cfg)
        self.enterContext(get_schedule().override(max_prefill_tokens=16384))
        full = _dispatch(layer, 8193)
        main = full._replace(
            hidden_states=full.hidden_states[:8192],
            topk_output=full.topk_output._replace(
                topk_ids=full.topk_output.topk_ids[:8192],
                topk_weights=full.topk_output.topk_weights[:8192],
            ),
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            runner.run_from_dispatch(main, prepared, cfg)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            try:
                # Main block is warm, but no 1-token call has run on this stream.
                # Rejection must precede any work from the main block.
                with self.assertRaisesRegex(RuntimeError, "warmup"):
                    with torch.cuda.graph(graph, stream=stream):
                        runner.run_from_dispatch(full, prepared, cfg)
            finally:
                graph.reset()
            expected = runner.run_from_dispatch(
                full, prepared, cfg
            ).hidden_states.clone()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph, stream=stream):
                    actual = runner.run_from_dispatch(full, prepared, cfg).hidden_states
                graph.replay()
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )
                stream.synchronize()
            finally:
                graph.reset()
        torch.cuda.current_stream().wait_stream(stream)

    def test_distinct_gate_up_global_and_block_scales(self):
        layer = _synthetic_layer(distinct_gate_up_scales=True)
        globals13 = layer.w13_weight_global_scale
        self.assertTrue((globals13[:, 0] != globals13[:, 1]).all().item())
        self._run_case(layer, 64)

    def test_clamp_is_exercised(self):
        layer = _synthetic_layer()
        self._run_case(
            layer, 64, dispatch=_dispatch(layer, 64, input_std=4.0), expect_clamp=True
        )

    def test_partial_and_all_padding_routes(self):
        for all_padding in (False, True):
            with self.subTest(all_padding=all_padding):
                layer = _synthetic_layer()
                dispatch = _dispatch(layer, 64)
                ids = dispatch.topk_output.topk_ids
                if all_padding:
                    ids.fill_(-1)
                else:
                    ids[:, -1] = -1
                    ids[0].fill_(-1)
                # Int64 IDs and BF16 weights additionally exercise the casts.
                dispatch = dispatch._replace(
                    topk_output=dispatch.topk_output._replace(
                        topk_ids=ids.long(),
                        topk_weights=dispatch.topk_output.topk_weights.bfloat16(),
                    )
                )
                actual = self._run_case(layer, 64, dispatch=dispatch)
                if all_padding:
                    self.assertEqual(torch.count_nonzero(actual).item(), 0)
                else:
                    self.assertEqual(torch.count_nonzero(actual[0]).item(), 0)

    def test_scheme_loading_and_apply_use_cutile(self):
        from sglang.srt.layers.quantization import minimax_m3_nvfp4

        layer = _synthetic_layer()
        dispatch = _dispatch(layer, 8)
        reference_runner = self.adapter.FlashInferCuTileRunnerCore(
            layer.moe_runner_config
        )
        reference_weights = self.adapter.prepare_flashinfer_cutile_nvfp4_weights(
            layer, layer.moe_runner_config
        )
        expected = reference_runner.run_from_dispatch(
            dispatch, reference_weights, layer.moe_runner_config
        ).hidden_states.clone()
        # A factor on the runner contract belongs after the MoE call. Applying
        # it to quantized inputs or twice would change this exact result.
        layer.moe_runner_config.routed_scaling_factor = 1.75
        expected = expected * 1.75
        scheme = minimax_m3_nvfp4.MiniMaxM3Nvfp4MoE()
        scheme.create_moe_runner(layer, layer.moe_runner_config)
        scheme.process_weights_after_loading(layer)
        actual = scheme.apply_weights(layer, dispatch).hidden_states
        self.assertTrue(scheme.use_flashinfer_cutile)
        self.assertFalse(scheme.use_marlin)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_routed_scaling_factor_two_is_applied_once(self):
        layer = _synthetic_layer()
        layer.moe_runner_config.routed_scaling_factor = 2.0
        self._run_case(layer, 64)

    def test_two_streams_keep_execution_workspaces_separate(self):
        """Interleaved warmed calls must keep each stream's scratch space separate."""
        layer = _synthetic_layer()
        cfg = layer.moe_runner_config
        prepared = self.adapter.prepare_flashinfer_cutile_nvfp4_weights(layer, cfg)
        runner = self.adapter.FlashInferCuTileRunnerCore(cfg)
        inputs = [_dispatch(layer, 64, input_std=std) for std in (0.5, 1.0)]
        expected = [
            runner.run_from_dispatch(item, prepared, cfg).hidden_states.clone()
            for item in inputs
        ]
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        executions = []
        # Compile and initialize each stream before the interleaved submissions:
        # cold-start work could otherwise serialize the only calls being checked.
        for stream, dispatch in zip(streams, inputs):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    runner.run_from_dispatch(dispatch, prepared, cfg)
                executions.append(runner._get_execution(prepared.device))
        torch.cuda.synchronize()
        self.assertIsNot(executions[0], executions[1])

        actual = []
        # Submit both streams in every round without synchronizing between calls.
        # This exercises isolation under interleaved submissions; scheduling on
        # the device may still serialize them, so it does not prove GPU overlap.
        for _ in range(20):
            for stream_index, (stream, dispatch) in enumerate(zip(streams, inputs)):
                with torch.cuda.stream(stream):
                    output = runner.run_from_dispatch(dispatch, prepared, cfg)
                    # Retain independent storage for every call until validation;
                    # later workspace reuse must not overwrite an earlier result.
                    actual.append((stream_index, output.hidden_states.clone()))
        torch.cuda.synchronize()
        for stream_index, observed in actual:
            torch.testing.assert_close(observed, expected[stream_index], rtol=0, atol=0)

    def test_context_reset_rebuilds_execution_and_warmup_state(self):
        """Keep a runner alive while replacing its resource-owning context."""
        layer = _synthetic_layer()
        cfg = layer.moe_runner_config
        prepared = self.adapter.prepare_flashinfer_cutile_nvfp4_weights(layer, cfg)
        runner = self.adapter.FlashInferCuTileRunnerCore(cfg)
        dispatch = _dispatch(layer, 64)
        expected = runner.run_from_dispatch(
            dispatch, prepared, cfg
        ).hidden_states.clone()
        old_execution = runner._get_execution(prepared.device)
        self.assertIn(64, old_execution.warmed_token_counts)
        torch.cuda.synchronize()
        # No live CUDA graph exists here. A reset with a live graph would be an
        # invalid resource-lifetime experiment because the graph owns pointers.
        reset_context()
        with (
            get_context().override_server_args(
                max_prefill_tokens=512, disable_cuda_graph=True
            ),
            get_exec().graph.override(cuda_graph_config=None),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.FLASHINFER_CUTILE,
                a2a_backend=MoeA2ABackend.NONE,
            ),
        ):
            new_execution = runner._get_execution(prepared.device)
            self.assertIsNot(old_execution, new_execution)
            self.assertNotIn(64, new_execution.warmed_token_counts)
            actual = runner.run_from_dispatch(dispatch, prepared, cfg).hidden_states
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertIn(64, new_execution.warmed_token_counts)

    def test_context_reset_releases_execution_after_graph_destruction(self):
        """A live runner must not retain an execution after its context is reset."""
        layer = _synthetic_layer()
        cfg = layer.moe_runner_config
        prepared = self.adapter.prepare_flashinfer_cutile_nvfp4_weights(layer, cfg)
        runner = self.adapter.FlashInferCuTileRunnerCore(cfg)
        dispatch = _dispatch(layer, 64)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(stream):
                expected = runner.run_from_dispatch(
                    dispatch, prepared, cfg
                ).hidden_states.clone()
                old_execution = runner._get_execution(prepared.device)
                execution_ref = weakref.ref(old_execution)
                stream.synchronize()
                with torch.cuda.graph(graph, stream=stream):
                    captured = runner.run_from_dispatch(
                        dispatch, prepared, cfg
                    ).hidden_states
                graph.replay()
                torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        finally:
            # Even a failed comparison must not leave a live graph pointing into
            # executions that test cleanup will release through reset_context().
            torch.cuda.synchronize()
            graph.reset()

        del graph, captured, expected, old_execution
        gc.collect()
        # The context still owns the execution after graph destruction.
        self.assertIsNotNone(execution_ref())
        reset_context()
        gc.collect()
        torch.cuda.synchronize()
        # Keep runner alive to detect an accidental runner-local strong cache.
        # Assert owner reclamation, not reserved bytes: the CUDA allocator may
        # retain freed blocks, and unrelated JIT caches have separate lifetimes.
        self.assertIsNone(execution_ref())

    def test_tp_weight_slices_match_unsharded_layer(self):
        """Check TP slice arithmetic on one GPU; distributed all-reduce is separate."""
        self._check_tp_weight_slices(_synthetic_layer(intermediate_size=256), 64)

    def _check_tp_weight_slices(self, full, tokens, *, input_std=1.0):
        self.enterContext(get_schedule().override(max_prefill_tokens=max(512, tokens)))
        dispatch = _dispatch(full, tokens, input_std=input_std)
        cfg = full.moe_runner_config
        full_runner = self.adapter.FlashInferCuTileRunnerCore(cfg)
        full_weights = self.adapter.prepare_flashinfer_cutile_nvfp4_weights(full, cfg)
        expected = full_runner.run_from_dispatch(
            dispatch, full_weights, cfg
        ).hidden_states.clone()
        results = []
        for rank in range(2):
            part = _slice_layer_for_tp(full, tp_rank=rank, tp_size=2)
            part_cfg = part.moe_runner_config
            runner = self.adapter.FlashInferCuTileRunnerCore(part_cfg)
            weights = self.adapter.prepare_flashinfer_cutile_nvfp4_weights(
                part, part_cfg
            )
            results.append(
                runner.run_from_dispatch(dispatch, weights, part_cfg)
                .hidden_states.float()
                .clone()
            )
        combined = torch.stack(results).sum(dim=0)
        relative = (combined - expected.float()).norm() / expected.float().norm()
        self.assertLess(relative.item(), 0.02)
        print(
            json.dumps(
                {
                    "test": "tp2_partition_sum_vs_tp1",
                    "tokens": tokens,
                    "experts": full.num_experts,
                    "relative_l2": relative.item(),
                    "relative_l2_limit": 0.02,
                    "distributed_nccl": False,
                },
                sort_keys=True,
            )
        )

    @unittest.skipUnless(
        envs.SGLANG_TEST_CUTILE_LARGE_BATCH.get(),
        "set SGLANG_TEST_CUTILE_LARGE_BATCH=1 for workspace boundary measurements",
    )
    def test_workspace_bucket_boundary(self):
        # Match the issue's local TP2 geometry; this is a single-device layer test.
        layer = _synthetic_layer(
            experts=16, hidden_size=6144, intermediate_size=1536, top_k=4
        )
        cfg = layer.moe_runner_config
        prepared = self.adapter.prepare_flashinfer_cutile_nvfp4_weights(layer, cfg)
        # The scheduler accepts 16384; each FlashInfer call is bounded to 8192.
        self.enterContext(get_schedule().override(max_prefill_tokens=16384))
        self.assertEqual(self.adapter._get_max_num_tokens(), 16384)
        # Retain one runtime context and runner across every bucket/stream.
        # Resetting the context per step would hide cumulative allocations.
        runner = self.adapter.FlashInferCuTileRunnerCore(cfg)
        dispatch = _dispatch(layer, 8193)
        # Inputs are allocated once, so differences below include accumulated
        # workspaces and temporaries rather than different-sized input tensors.
        streams = (torch.cuda.current_stream(), torch.cuda.Stream())
        torch.cuda.synchronize()
        initial_allocated = torch.cuda.memory_allocated()
        initial_reserved = torch.cuda.memory_reserved()
        for stream_index, stream in enumerate(streams):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for step, tokens in enumerate((8192, 8193, 8192)):
                    with self.subTest(stream=stream_index, step=step, tokens=tokens):
                        current = dispatch._replace(
                            hidden_states=dispatch.hidden_states[:tokens],
                            topk_output=dispatch.topk_output._replace(
                                topk_ids=dispatch.topk_output.topk_ids[:tokens],
                                topk_weights=dispatch.topk_output.topk_weights[:tokens],
                            ),
                        )
                        torch.cuda.synchronize()
                        allocated_before = torch.cuda.memory_allocated()
                        reserved_before = torch.cuda.memory_reserved()
                        torch.cuda.reset_peak_memory_stats()
                        output = runner.run_from_dispatch(
                            current, prepared, cfg
                        ).hidden_states
                        torch.cuda.synchronize()
                        allocated_after = torch.cuda.memory_allocated()
                        reserved_after = torch.cuda.memory_reserved()
                        peak_allocated = torch.cuda.max_memory_allocated()
                        peak_reserved = torch.cuda.max_memory_reserved()
                        self.assertEqual(output.shape, (tokens, cfg.hidden_size))
                        # Numerical checks live in the other cases: allocating
                        # a finite-check tensor here would pollute the next
                        # step's reserved-memory baseline.
                        print(
                            json.dumps(
                                {
                                    "stream": stream_index,
                                    "step": step,
                                    "tokens": tokens,
                                    "capacity": 16384,
                                    "flashinfer_call_ceiling": 8192,
                                    "allocated_mib": allocated_after / 2**20,
                                    "reserved_mib": reserved_after / 2**20,
                                    "step_allocated_delta_mib": (
                                        allocated_after - allocated_before
                                    )
                                    / 2**20,
                                    "step_reserved_delta_mib": (
                                        reserved_after - reserved_before
                                    )
                                    / 2**20,
                                    "cumulative_allocated_delta_mib": (
                                        allocated_after - initial_allocated
                                    )
                                    / 2**20,
                                    "cumulative_reserved_delta_mib": (
                                        reserved_after - initial_reserved
                                    )
                                    / 2**20,
                                    "peak_allocated_mib": peak_allocated / 2**20,
                                    "peak_reserved_mib": peak_reserved / 2**20,
                                    "step_peak_allocated_delta_mib": (
                                        peak_allocated - allocated_before
                                    )
                                    / 2**20,
                                },
                                sort_keys=True,
                            )
                        )
                        del output
            torch.cuda.current_stream().wait_stream(stream)
        # Do not empty the allocator or evict executions between steps: both
        # bucket and stream allocations must remain visible in this experiment.

    @unittest.skipUnless(
        envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get(),
        "set SGLANG_TEST_MINIMAX_LAYER30_DIR to test checkpoint weights",
    )
    def test_real_layer30_checkpoint(self):
        """The issue's first 32 experts with synthetic routing, not full service."""
        layer = _load_checkpoint_layer(envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get())
        for tokens in (1, 64, 412):
            with self.subTest(tokens=tokens):
                self._run_case(
                    layer, tokens, dispatch=_dispatch(layer, tokens, input_std=0.5)
                )

    @unittest.skipUnless(
        envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get()
        and envs.SGLANG_TEST_CUTILE_LARGE_BATCH.get(),
        "set checkpoint directory and SGLANG_TEST_CUTILE_LARGE_BATCH=1 for 128 experts",
    )
    def test_real_layer30_full_expert_count(self):
        layer = _load_checkpoint_layer(
            envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get(), experts=128
        )
        self._run_case(layer, 64, dispatch=_dispatch(layer, 64, input_std=0.5))

    @unittest.skipUnless(
        envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get()
        and envs.SGLANG_TEST_CUTILE_LARGE_BATCH.get(),
        "set checkpoint directory and large-batch flag for real chunk checks",
    )
    def test_real_layer30_chunk_boundaries(self):
        for experts in (32, 128):
            layer = _load_checkpoint_layer(
                envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get(), experts=experts
            )
            for tokens in (8191, 8192, 8193, 16384, 16385):
                with self.subTest(experts=experts, tokens=tokens):
                    self._run_case(
                        layer,
                        tokens,
                        capacity=32768,
                        dispatch=_dispatch(layer, tokens, input_std=0.5),
                        reference_tokens=64,
                        compare_unchunked=True,
                    )

    @unittest.skipUnless(
        envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get()
        and envs.SGLANG_TEST_CUTILE_LARGE_BATCH.get(),
        "set checkpoint directory and large-batch flag for real TP slice comparison",
    )
    def test_real_layer30_tp2_partition_sum_vs_tp1(self):
        # This isolates partition arithmetic; torchrun exercises actual NCCL.
        layer = _load_checkpoint_layer(envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get())
        for tokens in (64, 8193):
            with self.subTest(tokens=tokens):
                self._check_tp_weight_slices(layer, tokens, input_std=0.5)

    @unittest.skipUnless(
        envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get(),
        "set checkpoint directory for real-weight clamp coverage",
    )
    def test_real_layer30_clamp(self):
        layer = _load_checkpoint_layer(envs.SGLANG_TEST_MINIMAX_LAYER30_DIR.get())
        self._run_case(
            layer, 64, dispatch=_dispatch(layer, 64, input_std=4.0), expect_clamp=True
        )


if __name__ == "__main__":
    unittest.main()
