"""Native MTP uses resolved config and the embedded block's target topology."""

import argparse
import json
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqInput,
    EndWeightUpdateReqInput,
    PluginWeightUpdateReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromTensorReqInput,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.models.qwen3_next import Qwen3NextForCausalLM
from sglang.srt.runtime_context import get_flags, get_model, get_parallel, get_spec
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.srt.speculative.native_mtp_worker import (
    NativeMTPDraftWorker,
    NativeMTPModelRunner,
    NativeMTPWeightView,
    NativeMTPWorkerV2,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _group(width=1, rank=0):
    group = GroupCoordinator.__new__(GroupCoordinator)
    group.world_size = width
    group.rank_in_group = rank
    group.rank = rank
    group.ranks = list(range(width))
    return group


class TestNativeMTPConfig(CustomTestCase):
    def test_cli_aliases_publish_spec_and_model_override_without_changing_input(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        for flag in ("--enable-native-mtp", "--enable_native_mtp"):
            with self.subTest(flag=flag):
                parsed = parser.parse_args(["--model-path", "dummy", flag])
                self.assertTrue(parsed.enable_native_mtp)

        raw_override = '{"rope_theta":123,"enable_native_mtp":false}'
        with published_topology(
            enable_native_mtp=True,
            speculative_algorithm="EAGLE",
            json_model_override_args=raw_override,
        ) as server_args:
            self.assertTrue(get_spec().enable_native_mtp)
            self.assertEqual(server_args.json_model_override_args, raw_override)
            expected = {"rope_theta": 123, "enable_native_mtp": True}
            self.assertEqual(json.loads(get_model().json_model_override_args), expected)
            self.assertEqual(
                json.loads(resolution_result(server_args, "json_model_override_args")),
                expected,
            )

    def test_invalid_native_mtp_inputs_fail_before_model_loading(self):
        cases = (
            ({"speculative_draft_model_path": "draft"}, "do not set"),
            ({"json_model_override_args": "{"}, "valid JSON"),
            ({"json_model_override_args": "[]"}, "JSON object"),
            ({"json_model_override_args": "null"}, "JSON object"),
        )
        for fields, error in cases:
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, error):
                ServerArgs(
                    model_path="dummy",
                    enable_native_mtp=True,
                    speculative_algorithm="NEXTN",
                    **fields,
                ).resolve_once()

    def test_incompatible_native_mtp_options_fail_before_model_loading(self):
        cases = (
            ({"speculative_algorithm": None}, "requires --speculative-algorithm"),
            ({"speculative_algorithm": "EAGLE3"}, "requires --speculative-algorithm"),
            ({"speculative_algorithm": "NGRAM"}, "requires --speculative-algorithm"),
            ({"speculative_adaptive": True}, "captures draft CUDA graphs"),
            ({"enable_multi_layer_eagle": True}, "multi-layer-eagle"),
            ({"speculative_draft_kv_cache_dtype": "fp8_e4m3"}, "draft-kv-cache-dtype"),
            (
                {"speculative_draft_model_quantization": "unquant"},
                "draft-model-quantization",
            ),
        )
        for overrides, error in cases:
            fields = {"speculative_algorithm": "NEXTN", **overrides}
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, error):
                ServerArgs(
                    model_path="dummy", enable_native_mtp=True, **fields
                ).resolve_once()

    def test_worker_selection_keeps_regular_eagle_default(self):
        for enabled, expected in ((False, EAGLEWorkerV2), (True, NativeMTPWorkerV2)):
            with self.subTest(enabled=enabled):
                server_args = ServerArgs(model_path="dummy", enable_native_mtp=enabled)
                self.assertIs(
                    SpeculativeAlgorithm.EAGLE.create_worker(server_args), expected
                )

    def test_unsupported_model_is_rejected(self):
        server_args = ServerArgs(
            model_path="dummy", enable_native_mtp=True, speculative_algorithm="NEXTN"
        )
        server_args.resolve_once()
        config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["OtherModel"])
        )
        with (
            patch(
                "sglang.srt.arg_groups.speculative_hook.model_config_of",
                return_value=config,
            ),
            self.assertRaisesRegex(ValueError, "only Qwen3NextForCausalLM"),
        ):
            handle_speculative_decoding(server_args)


class TestNativeMTPInitialization(CustomTestCase):
    def test_mtp_block_uses_and_restores_draft_moe_context(self):
        observed = []

        class FakeMTPBlock:
            def __init__(self, config, quant_config, prefix):
                moe = get_flags().moe
                observed.append((moe.in_speculative_scope, moe.runner_backend))

            def set_embed_and_head(self, embed, head):
                pass

        with published_topology(
            speculative_algorithm="EAGLE",
            moe_runner_backend="triton",
            speculative_moe_runner_backend="triton",
        ):
            initialize_moe_config()
            moe = get_flags().moe
            target_backend, draft_backend = (
                moe.runner_backend,
                moe.speculative_runner_backend,
            )
            with patch("sglang.srt.models.qwen3_next.Qwen3NextMTPBlock", FakeMTPBlock):
                for quantized in (False, True):
                    with self.subTest(quantized=quantized):
                        method = object() if quantized else UnquantizedEmbeddingMethod()
                        target = SimpleNamespace(
                            model=SimpleNamespace(
                                embed_tokens=SimpleNamespace(
                                    weight=object(), quant_method=method
                                )
                            ),
                            lm_head=SimpleNamespace(
                                weight=object(), quant_method=method
                            ),
                        )
                        Qwen3NextForCausalLM.maybe_enable_native_mtp(
                            target, SimpleNamespace(enable_native_mtp=True), None, ""
                        )
                        self.assertEqual(
                            bool(getattr(target, "_derived_weight_cache_error", None)),
                            quantized,
                        )
            self.assertEqual(observed, [(True, draft_backend)] * 2)
            self.assertFalse(moe.in_speculative_scope)
            self.assertEqual(moe.runner_backend, target_backend)

    def test_different_draft_moe_backend_is_rejected(self):
        with published_topology(
            speculative_algorithm="EAGLE",
            moe_runner_backend="triton",
            speculative_moe_runner_backend="flashinfer_trtllm",
        ):
            initialize_moe_config()
            with self.assertRaisesRegex(ValueError, "same target and draft MoE"):
                Qwen3NextForCausalLM.maybe_enable_native_mtp(
                    SimpleNamespace(), SimpleNamespace(enable_native_mtp=True), None, ""
                )

    def test_partial_weight_loads_preserve_startup_mtp_detection(self):
        model = Qwen3NextForCausalLM.__new__(Qwen3NextForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(num_experts=0)
        model.enable_shared_expert_fusion = False
        model.num_fused_shared_experts = 0
        model.mtp = torch.nn.Module()
        model.mtp.fc = torch.nn.Linear(2, 1, bias=False)
        model.target = torch.nn.Linear(2, 1, bias=False)
        model._native_mtp_weights_loaded = False

        model.load_weights([("target.weight", torch.ones(1, 2))])
        self.assertFalse(model._native_mtp_weights_loaded)
        model.load_weights([("mtp.fc.weight", torch.full((1, 2), 2.0))])
        self.assertTrue(model._native_mtp_weights_loaded)
        model.load_weights([("target.weight", torch.full((1, 2), 3.0))])
        self.assertTrue(model._native_mtp_weights_loaded)
        torch.testing.assert_close(model.target.weight, torch.full((1, 2), 3.0))
        torch.testing.assert_close(model.mtp.fc.weight, torch.full((1, 2), 2.0))

    def test_missing_mtp_checkpoint_weights_fail_draft_initialization(self):
        worker = NativeMTPDraftWorker.__new__(NativeMTPDraftWorker)
        worker.target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model=SimpleNamespace(mtp=object(), _native_mtp_weights_loaded=False)
            )
        )
        with self.assertRaisesRegex(ValueError, "checkpoint weights"):
            worker._build_draft_runner()

    def _target_runner(self):
        config = Qwen3NextConfig(num_hidden_layers=1, full_attention_interval=1)
        mtp = SimpleNamespace(model=SimpleNamespace(config=config))
        return SimpleNamespace(
            model=SimpleNamespace(mtp=mtp, _native_mtp_weights_loaded=True),
            model_config=SimpleNamespace(
                num_hidden_layers=48,
                num_attention_layers=12,
                num_nextn_predict_layers=None,
                swa_attention_layer_ids=None,
                full_attention_layer_ids=None,
            ),
            device="cpu",
            gpu_id=0,
            dtype=torch.float32,
            use_mla_backend=False,
            attention_chunk_size=None,
            page_size=1,
            sliding_window_size=None,
            is_hybrid_swa=False,
            is_hybrid_swa_compress=False,
            kv_cache_dtype=torch.float32,
            kv_cache_dtype_str="auto",
            pre_model_load_memory=1.0,
            spec_aux_config=None,
            forward_stream=None,
            memory_pool_config=None,
            req_to_token_pool=object(),
            sampling_params_pool=object(),
            token_to_kv_pool_allocator=object(),
        )

    def test_runner_uses_live_groups_and_resolved_config_without_parallel_state(self):
        with published_topology(
            device="cpu",
            enable_native_mtp=True,
            speculative_algorithm="EAGLE",
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            speculative_eagle_topk=1,
            speculative_draft_attention_backend="triton",
            max_running_requests=4,
            tp_size=4,
            attn_dp_size=2,
        ) as server_args:
            target = self._target_runner()
            tp_group, pp_group = _group(4), _group()
            with (
                patch.object(parallel_state, "_SELF_PP", pp_group),
                get_parallel().override(tp_group=tp_group, pp_group=pp_group),
                get_spec().override(speculative_draft_attention_backend="fa3"),
            ):
                orchestrator = NativeMTPWorkerV2(
                    server_args, 0, 0, SimpleNamespace(model_runner=target)
                )
                worker = orchestrator._draft_worker
                self.assertIsInstance(worker, NativeMTPDraftWorker)
                runner = worker.draft_runner
                self.assertIs(runner.tp_group, tp_group)
                self.assertIs(runner.pp_group, pp_group)
                self.assertIsNone(worker.parallel_layout.tp_group)
                self.assertEqual(worker.parallel_layout.attn_tp_size, 2)
                self.assertEqual(runner.prefill_attention_backend_str, "fa3")
                self.assertEqual(runner.layer_info.num_effective_layers, 1)
                self.assertEqual(target.model_config.num_hidden_layers, 48)
                self.assertIs(runner.sampling_params_pool, target.sampling_params_pool)
                self.assertNotIn("ps", vars(runner))

    def test_pool_handoff_sets_runner_owned_state(self):
        runner = NativeMTPModelRunner.__new__(NativeMTPModelRunner)
        runner._target_runner = SimpleNamespace(sampling_params_pool=object())
        pools = dict(
            memory_pool_config=object(),
            req_to_token_pool=object(),
            token_to_kv_pool_allocator=object(),
            sampling_params_pool=object(),
        )
        observed = []

        def allocate(bound_runner, config, *, draft_parallel_layout):
            observed.append(
                (bound_runner.sampling_params_pool, draft_parallel_layout, config)
            )

        layout = object()
        with patch(
            "sglang.srt.model_executor.model_runner.ModelRunner.alloc_memory_pool",
            new=allocate,
        ):
            runner.alloc_memory_pool(**pools, draft_parallel_layout=layout)
        self.assertIs(runner.req_to_token_pool, pools["req_to_token_pool"])
        self.assertEqual(
            observed,
            [(pools["sampling_params_pool"], layout, pools["memory_pool_config"])],
        )
        self.assertIsNot(
            runner.sampling_params_pool, runner._target_runner.sampling_params_pool
        )

    def test_non_last_pp_stage_does_not_construct_draft(self):
        with published_topology(speculative_algorithm="EAGLE", pp_size=2):
            with get_parallel().override(pp_group=_group(2, 0)):
                worker = NativeMTPWorkerV2(
                    ServerArgs(model_path="dummy"), 0, 0, object()
                )
                self.assertIsNone(worker._draft_worker)
                self.assertIsNone(worker.draft_parallel_layout)


class TestNativeMTPWeightUpdates(CustomTestCase):
    def _model(self):
        model = Qwen3NextForCausalLM.__new__(Qwen3NextForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(num_experts=0)
        model.enable_shared_expert_fusion = False
        model.num_fused_shared_experts = 0
        model._native_mtp_weights_loaded = True
        model.model = torch.nn.Module()
        model.model.base = torch.nn.Linear(2, 1, bias=False)
        model.model.embed_tokens = torch.nn.Linear(2, 1, bias=False)
        model.lm_head = torch.nn.Linear(2, 1, bias=False)
        model.mtp = torch.nn.Module()
        model.mtp.fc = torch.nn.Linear(2, 1, bias=False)
        model.mtp.model = torch.nn.Module()
        model.mtp.model.embed_tokens = torch.nn.Linear(2, 1, bias=False)
        model.mtp.model.embed_tokens.weight = model.model.embed_tokens.weight
        model.mtp.lm_head = torch.nn.Linear(2, 1, bias=False)
        model.mtp.lm_head.weight = model.lm_head.weight
        for param in model.parameters():
            torch.nn.init.zeros_(param)
        return model

    def _manager(self, model):
        target = SimpleNamespace(model=model, device="cpu")
        target.weight_updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=SimpleNamespace(),
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: target,
        )
        tp_worker = SimpleNamespace(
            model_runner=target,
            weight_update_runners=lambda: [("target", target)],
            deserialize_own_rank=lambda payloads: payloads,
        )
        worker = NativeMTPWorkerV2.__new__(NativeMTPWorkerV2)
        worker._target_worker = tp_worker
        worker._draft_worker = object()
        return SchedulerWeightUpdaterManager(
            tp_worker=tp_worker,
            draft_worker=worker,
            memory_saver_adapter=None,
            flush_cache=lambda **kwargs: True,
            is_fully_idle=lambda **kwargs: True,
            scheduler=SimpleNamespace(
                wait_for_launched_forward=lambda: None,
                record_weight_version_change=lambda **kwargs: None,
            ),
        )

    def test_selectors_update_each_shared_model_once_and_isolate_roles(self):
        """The native draft must not load a bucket into the target a second time."""
        weights = [
            ("model.base.weight", torch.ones(1, 2)),
            ("mtp.fc.weight", torch.full((1, 2), 2.0)),
            ("model.embed_tokens.weight", torch.full((1, 2), 3.0)),
            ("lm_head.weight", torch.full((1, 2), 4.0)),
        ]
        with published_topology(device="cpu", speculative_algorithm="EAGLE"):
            with (
                get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)),
                patch(
                    "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                    side_effect=lambda value: [value],
                ),
                patch.object(
                    WeightUpdater,
                    "receive_weights_from_distributed",
                    return_value=weights,
                ),
            ):
                for selector in ("all", "target", "draft"):
                    with self.subTest(selector=selector):
                        model = self._model()
                        manager = self._manager(model)
                        with patch.object(
                            model, "load_weights", wraps=model.load_weights
                        ) as load:
                            self.assertTrue(
                                manager.begin_weight_update(
                                    BeginWeightUpdateReqInput(selector=selector)
                                ).success
                            )
                            request = UpdateWeightsFromDistributedReqInput(
                                names=[], dtypes=[], shapes=[], selector=selector
                            )
                            self.assertTrue(
                                manager.update_weights_from_distributed(request).success
                            )
                            self.assertTrue(
                                manager.end_weight_update(
                                    EndWeightUpdateReqInput()
                                ).success
                            )
                            self.assertEqual(load.call_count, 1)
                        torch.testing.assert_close(
                            model.model.base.weight,
                            torch.full((1, 2), 0.0 if selector == "draft" else 1.0),
                        )
                        torch.testing.assert_close(
                            model.mtp.fc.weight,
                            torch.full((1, 2), 0.0 if selector == "target" else 2.0),
                        )
                        torch.testing.assert_close(
                            model.model.embed_tokens.weight, torch.full((1, 2), 3.0)
                        )
                        torch.testing.assert_close(
                            model.lm_head.weight, torch.full((1, 2), 4.0)
                        )

    def test_role_view_limits_quantization_processing_and_shared_aliases(self):
        class Method(QuantizeMethodBase):
            def __init__(self, label, events):
                self.label, self.events = label, events

            def apply(self, layer, *args, **kwargs):
                raise NotImplementedError

            def restore_weights_before_loading(self, layer):
                self.events.append(("restore", self.label))

            def process_weights_after_loading(self, layer):
                self.events.append(("process", self.label))

        from sglang.srt.model_loader.loader import DefaultModelLoader

        model = self._model()
        events = []
        model.model.base.quant_method = Method("target", events)
        model.mtp.fc.quant_method = Method("draft", events)
        model.model.embed_tokens.quant_method = Method("shared", events)
        model.mtp.model.embed_tokens.quant_method = Method("alias", events)
        for role in ("target", "draft"):
            view = NativeMTPWeightView(model, role)
            self.assertEqual(list(view.named_modules(memo={view})), [])
            events.clear()
            DefaultModelLoader.restore_weights_before_loading(view, torch.device("cpu"))
            DefaultModelLoader.postprocess_weights(view, torch.device("cpu"))
            self.assertCountEqual(
                events,
                [
                    ("restore", role),
                    ("process", role),
                    ("restore", "shared"),
                    ("process", "shared"),
                ],
            )
        NativeMTPWeightView(model, "draft").load_weights(
            [
                ("mtp.embed_tokens.weight", torch.ones(1, 2)),
                ("mtp.shared_head.head.weight", torch.full((1, 2), 2.0)),
            ]
        )
        torch.testing.assert_close(model.model.embed_tokens.weight, torch.ones(1, 2))
        torch.testing.assert_close(model.lm_head.weight, torch.full((1, 2), 2.0))

    def test_quantized_shared_weights_reject_updates_for_every_role(self):
        with published_topology(device="cpu", speculative_algorithm="EAGLE"):
            with (
                get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)),
                patch(
                    "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
                    return_value=False,
                ),
            ):
                model = self._model()
                model._derived_weight_cache_error = "quantized shared weights"
                manager = self._manager(model)
                for selector in ("all", "target", "draft"):
                    with self.subTest(selector=selector):
                        result = manager.begin_weight_update(
                            BeginWeightUpdateReqInput(selector=selector)
                        )
                        self.assertFalse(result.success)
                        self.assertIn("quantized shared weights", result.message)
                        self.assertIsNone(manager._session)

    def test_selective_session_rejects_mismatched_selector_and_bypass_formats(self):
        with published_topology(device="cpu", speculative_algorithm="EAGLE"):
            with (
                get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)),
                patch(
                    "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
                ),
            ):
                manager = self._manager(self._model())
                self.assertTrue(
                    manager.begin_weight_update(
                        BeginWeightUpdateReqInput(selector="draft")
                    ).success
                )
                mismatch = manager.update_weights_from_distributed(
                    UpdateWeightsFromDistributedReqInput(
                        names=[], dtypes=[], shapes=[], selector="all"
                    )
                )
                self.assertFalse(mismatch.success)
                direct = manager.update_weights_from_tensor(
                    UpdateWeightsFromTensorReqInput(
                        serialized_named_tensors=[],
                        selector="draft",
                        load_format="direct",
                    )
                )
                self.assertFalse(direct.success)
                plugin = manager.plugin_weight_update(
                    PluginWeightUpdateReqInput(handler="test", selector="draft")
                )
                self.assertFalse(plugin.success)

    def test_flattened_tensor_update_filters_before_loading(self):
        bucket = FlattenedTensorBucket(
            [
                ("model.base.weight", torch.ones(1, 2)),
                ("mtp.fc.weight", torch.full((1, 2), 2.0)),
            ]
        )
        with published_topology(device="cpu", speculative_algorithm="EAGLE"):
            with (
                get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)),
                patch(
                    "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
                ),
            ):
                model = self._model()
                manager = self._manager(model)
                manager.tp_worker.deserialize_own_rank = lambda _: {
                    "flattened_tensor": bucket.get_flattened_tensor(),
                    "metadata": bucket.get_metadata(),
                }
                self.assertTrue(
                    manager.begin_weight_update(
                        BeginWeightUpdateReqInput(selector="draft")
                    ).success
                )
                result = manager.update_weights_from_tensor(
                    UpdateWeightsFromTensorReqInput(
                        serialized_named_tensors=[],
                        selector="draft",
                        load_format="flattened_bucket",
                    )
                )
                self.assertTrue(result.success)
                torch.testing.assert_close(model.model.base.weight, torch.zeros(1, 2))
                torch.testing.assert_close(model.mtp.fc.weight, torch.full((1, 2), 2.0))

    def test_disk_update_loads_embedded_weights_once(self):
        with published_topology(device="cpu", speculative_algorithm="EAGLE"):
            with (
                get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)),
                patch.object(
                    WeightUpdater, "update_weights_from_disk", return_value=(True, "ok")
                ) as update,
            ):
                manager = self._manager(self._model())
                result = manager.update_weights_from_disk(
                    UpdateWeightFromDiskReqInput(model_path="checkpoint")
                )
                self.assertTrue(result.success)
                self.assertEqual(update.call_count, 1)


class TestNativeMTPForwardContext(CustomTestCase):
    def test_draft_forward_preserves_step_backend_and_batch_bindings(self):
        """Draft decode must use its step's pre-planned KV metadata."""

        class Backend:
            def __init__(self, planned):
                self.planned = planned

            def init_forward_metadata(self, batch):
                self.planned = True

        class Model:
            def __call__(self, *args, **kwargs):
                ctx = get_forward_context()
                return (
                    ctx.attn_backend,
                    ctx.attn_backend.planned,
                    ctx.moe_num_token_non_padded()
                    if ctx.moe_num_token_non_padded
                    else None,
                    ctx.moe_dp_real_rows() if ctx.moe_dp_real_rows else None,
                )

        runner = NativeMTPModelRunner.__new__(NativeMTPModelRunner)
        runner._target_runner = SimpleNamespace()
        runner.forward_pass_id = 0
        runner.model = Model()
        runner.attn_backend = Backend(planned=False)
        runner.draft_attn_backend = None
        batch = SimpleNamespace(
            input_ids=object(),
            positions=object(),
            input_embeds=None,
            global_num_tokens_cpu=None,
            moe_num_token_non_padded=lambda: 7,
            moe_dp_real_rows=lambda: 5,
        )

        for use_step_backend, metadata_ready in (
            (True, True),
            (True, False),
            (False, False),
        ):
            with self.subTest(step=use_step_backend, metadata_ready=metadata_ready):
                step_backend = Backend(planned=metadata_ready)
                expected_backend = (
                    step_backend if use_step_backend else runner.attn_backend
                )
                runner.attn_backend.planned = False
                batch.needs_forward_metadata_init = lambda: not metadata_ready
                ctx = (
                    forward_context(ForwardContext(attn_backend=step_backend))
                    if use_step_backend
                    else nullcontext()
                )
                with (
                    patch(
                        "sglang.srt.model_executor.model_runner.ModelRunner._prepare_eager_forward_batch"
                    ),
                    ctx,
                ):
                    result = runner.forward(batch)
                    self.assertEqual(
                        result.logits_output, (expected_backend, True, 7, 5)
                    )
                    if use_step_backend:
                        self.assertIs(get_forward_context().attn_backend, step_backend)
                self.assertFalse(has_forward_context())


if __name__ == "__main__":
    unittest.main()
