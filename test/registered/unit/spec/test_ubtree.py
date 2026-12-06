# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The DeepSpec Authors
# See python/sglang/srt/speculative/ubtree_components/LICENSE.

"""UBTree configuration, selector, and tree topology contracts."""

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from msgspec.structs import replace

from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.ubtree_components.config import (
    MAX_KDA_VERIFY_WIDTH,
    MAX_TREE_TRITON_NUMEL,
    parse_ubtree_config,
    resolve_verify_width,
    validate_runtime_config,
)
from sglang.srt.speculative.ubtree_components.selector import UBTreeSelector
from sglang.srt.speculative.ubtree_components.validation import validate_ubtree_request
from sglang.srt.speculative.ubtree_components.vocab import vocab_parallel_topk
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestUBTreeKernelCompatibility(CustomTestCase):
    def test_shared_kernels_preserve_legacy_positional_arguments(self):
        from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update,
        )
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

        # These are the upstream positional call contracts. Supplying the tail
        # positionally must still bind to padding / ReplaySSM, not tree options.
        contracts = (
            (
                causal_conv1d_update,
                "x conv_state weight bias activation cache_seqlens conv_state_indices "
                "num_accept_tokens intermediate_conv_window intermediate_state_indices "
                "retrieve_next_token retrieve_next_sibling retrieve_parent_token "
                "pad_slot_id metadata validate_data",
                {"direct_parent": True, "save_tree_raw_only": True},
            ),
            (
                fused_sigmoid_gating_delta_rule_update,
                "A_log a dt_bias softplus_beta softplus_threshold q k v b "
                "initial_state_source initial_state_indices scale use_qk_l2norm_in_kernel "
                "cu_seqlens is_kda lower_bound disable_state_update "
                "intermediate_states_buffer intermediate_state_indices cache_steps "
                "retrieve_parent_token cache_ring replayssm_rawv replayssm_rawk "
                "replayssm_g replayssm_beta ring_indices match_cutedsl_decode "
                "round_beta_to_input_dtype u_states_buffer k_states_buffer "
                "g_states_buffer",
                {"tree_depths": object(), "force_factorized_tree": True},
            ),
        )
        for function, names, tree_args in contracts:
            with self.subTest(function=function.__name__):
                names = names.split()
                values = [object() for _ in names]
                signature = inspect.signature(function)
                bound = signature.bind(*values, **tree_args)
                for name, value in zip(names, values):
                    self.assertIs(bound.arguments[name], value)
                for name, value in tree_args.items():
                    self.assertIs(bound.arguments[name], value)
                positional = [
                    name
                    for name, parameter in signature.parameters.items()
                    if parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
                ]
                self.assertEqual(positional, names)
                with self.assertRaises(TypeError):
                    signature.bind(*values, object())


def _config():
    return SimpleNamespace(
        vocab_size=17,
        hidden_size=8,
        block_size=5,
        ubtree_config={
            "rank": 4,
            "candidate_k": 3,
            "tree_budget": 5,
            "tree_supertree_width": 3,
            "factorizer_hidden_width": 6,
            "target_embedding_dim": 8,
            "depth_condition_count": 4,
            "objective": "kl",
            "adds_unary_logits": True,
            "token_factorizer": "target_embedding_mlp",
            "hidden_projection_type": "shared",
            "tree_depth_bonus": 0.0,
        },
    )


def _run_ubtree_hook(
    *, target_vocab_size=17, target_context_len=2048, locked=(), **overrides
):
    from sglang.srt.arg_groups import speculative_hook
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.model_executor.cuda_graph_config import (
        CudaGraphConfig,
        PhaseConfig,
    )
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(
        model_path="dummy",
        device="cuda",
        attention_backend="fa3",
        page_size=1,
        speculative_algorithm="UBTREE",
        speculative_draft_model_path="draft",
        speculative_draft_attention_backend="fa3",
        **overrides,
    )
    args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["BailingMoeV3ForCausalLM"]),
        vocab_size=target_vocab_size,
        context_len=target_context_len,
    )
    graph = CudaGraphConfig(
        decode=PhaseConfig(backend="full", bs=[1, 2, 4]),
        prefill=PhaseConfig(backend="breakable"),
    )
    declare_resolution(args, "test", cuda_graph_config=graph)
    args._cuda_graph_config_locked = set(locked)
    with (
        patch.object(speculative_hook.current_platform, "is_cuda", return_value=True),
        patch("sglang.srt.hf_transformers.get_config", return_value=_config()),
    ):
        speculative_hook._handle_ubtree(args)
    return args


class TestUBTreeComponents(CustomTestCase):
    def test_config_separates_draft_width_from_verify_width(self):
        config = parse_ubtree_config(_config())
        assert config.block_size == 5
        assert config.verify_node_count == 6

    def test_selector_cache_can_be_materialized_through_parallel_embedding_api(self):
        class FakeParallelEmbedding(torch.nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = torch.nn.Parameter(weight)

            def forward(self, tokens):
                return torch.nn.functional.embedding(tokens, self.weight)

        torch.manual_seed(11)
        direct = UBTreeSelector(_config())
        parallel = UBTreeSelector(_config())
        parallel.load_state_dict(direct.state_dict())
        embedding = torch.randn(17, 8)
        direct.materialize_cache(embedding)
        parallel.materialize_cache_from_embedding(
            FakeParallelEmbedding(embedding.clone()),
            device=torch.device("cpu"),
            chunk_size=5,
        )
        tokens = torch.arange(17)
        torch.testing.assert_close(
            direct.tied_token_factorizer.factors(tokens, role="predecessor"),
            parallel.tied_token_factorizer.factors(tokens, role="predecessor"),
        )
        torch.testing.assert_close(
            direct.tied_token_factorizer.factors(tokens, role="successor"),
            parallel.tied_token_factorizer.factors(tokens, role="successor"),
        )

    def test_selector_cache_gathers_factorized_vocab_shards(self):
        torch.manual_seed(19)
        direct = UBTreeSelector(_config())
        parallel = UBTreeSelector(_config())
        parallel.load_state_dict(direct.state_dict())
        embedding = torch.randn(18, 8)
        direct.materialize_cache(embedding[:17])

        pred_mlp = parallel.tied_token_factorizer.predecessor_mlp
        succ_mlp = parallel.tied_token_factorizer.successor_mlp
        remote_pred = pred_mlp(embedding[9:]).detach()
        remote_succ = succ_mlp(embedding[9:]).detach()

        class FakeGroup:
            world_size = 2
            calls = 0

            def all_gather_into_tensor(self, output, local):
                remote = remote_pred if self.calls == 0 else remote_succ
                self.calls += 1
                output.copy_(torch.cat([local, remote]))

        sharded_embedding = SimpleNamespace(
            weight=torch.nn.Parameter(embedding[:9].clone()),
            shard_indices=SimpleNamespace(num_org_elements_padded=9),
        )
        parallel.materialize_cache_from_vocab_parallel_embedding(
            sharded_embedding,
            tp_group=FakeGroup(),
            chunk_size=4,
        )
        tokens = torch.arange(17)
        torch.testing.assert_close(
            direct.tied_token_factorizer.factors(tokens, role="predecessor"),
            parallel.tied_token_factorizer.factors(tokens, role="predecessor"),
        )
        torch.testing.assert_close(
            direct.tied_token_factorizer.factors(tokens, role="successor"),
            parallel.tied_token_factorizer.factors(tokens, role="successor"),
        )

    def test_vocab_parallel_topk_merges_tensor_parallel_shards(self):
        hidden = torch.tensor([[1.0, 0.5], [-0.25, 2.0]])
        full_weight = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.5, 0.5],
                [-1.0, 0.0],
                [0.0, -1.0],
                [2.0, 1.0],
                [1.0, 2.0],
                [-2.0, 1.0],
            ]
        )
        expected_values, expected_ids = torch.nn.functional.linear(
            hidden, full_weight
        ).topk(3, dim=-1)

        local_weight = full_weight[4:]
        remote_values, remote_ids = torch.nn.functional.linear(
            hidden, full_weight[:4]
        ).topk(3, dim=-1)

        class FakeGroup:
            world_size = 2

            def all_gather_into_tensor(self, output, local):
                remote = remote_values if output.dtype.is_floating_point else remote_ids
                output.copy_(torch.cat([remote.reshape(-1), local]))

        head = torch.nn.Linear(2, 4, bias=False)
        head.weight = torch.nn.Parameter(local_weight, requires_grad=False)
        head.shard_indices = SimpleNamespace(
            num_org_elements=4,
            org_vocab_start_index=4,
        )
        values, ids = vocab_parallel_topk(
            hidden,
            head,
            k=3,
            vocab_size=8,
            tp_group=FakeGroup(),
        )
        torch.testing.assert_close(values, expected_values)
        assert torch.equal(ids, expected_ids)


class TestUBTreeRuntimeConfig(CustomTestCase):
    def test_verify_width_is_fixed_and_within_checkpoint(self):
        config = replace(parse_ubtree_config(_config()), tree_budget=64)
        self.assertEqual(resolve_verify_width(config, None), 65)
        for width in (5, 49, 65):
            with self.subTest(width=width):
                self.assertEqual(resolve_verify_width(config, width), width)
        self.assertEqual(
            resolve_verify_width(replace(config, tree_budget=39), None), 40
        )
        for block_size in (8, 16, 32):
            with self.subTest(block_size=block_size):
                self.assertEqual(
                    resolve_verify_width(
                        replace(config, block_size=block_size, tree_budget=96), None
                    ),
                    97,
                )
        for width in (4, 66, 16.5, True):
            with self.subTest(width=width), self.assertRaises(ValueError):
                resolve_verify_width(config, width)
        with self.assertRaises(ValueError):
            resolve_verify_width(replace(config, tree_budget=31), 49)
        with self.assertRaises(ValueError):
            resolve_verify_width(replace(config, block_size=50, tree_budget=31), None)
        large = replace(config, tree_budget=MAX_KDA_VERIFY_WIDTH)
        self.assertEqual(
            resolve_verify_width(large, MAX_KDA_VERIFY_WIDTH), MAX_KDA_VERIFY_WIDTH
        )
        for bad_width in (None, MAX_KDA_VERIFY_WIDTH + 1):
            with (
                self.subTest(bad_width=bad_width),
                self.assertRaisesRegex(ValueError, str(MAX_KDA_VERIFY_WIDTH)),
            ):
                resolve_verify_width(large, bad_width)

    def test_startup_rejects_draft_for_another_target_or_block_contract(self):
        with self.assertRaisesRegex(ValueError, "dflash_contract"):
            parse_ubtree_config(
                SimpleNamespace(**vars(_config()), dflash_contract="other")
            )
        for bonus in (float("-inf"), float("inf"), float("nan"), False):
            with (
                self.subTest(bonus=bonus),
                self.assertRaisesRegex(ValueError, "tree_depth_bonus"),
            ):
                bad = _config()
                bad.ubtree_config = dict(bad.ubtree_config, tree_depth_bonus=bonus)
                parse_ubtree_config(bad)
        for field, value in (
            ("candidate_k", 17.5),
            ("tree_budget", 5.5),
            ("rank", True),
        ):
            with (
                self.subTest(field=field, value=value),
                self.assertRaisesRegex(ValueError, field),
            ):
                bad = _config()
                bad.ubtree_config = dict(bad.ubtree_config, **{field: value})
                parse_ubtree_config(bad)
        bad_vocab_float = _config()
        bad_vocab_float.vocab_size = 17.5
        with self.assertRaisesRegex(ValueError, "vocab_size"):
            parse_ubtree_config(bad_vocab_float)
        exact_vocab = _config()
        exact_vocab.ubtree_config = dict(exact_vocab.ubtree_config, candidate_k=17)
        self.assertEqual(parse_ubtree_config(exact_vocab).candidate_k, 17)
        bad_vocab = _config()
        bad_vocab.ubtree_config = dict(bad_vocab.ubtree_config, candidate_k=18)
        with self.assertRaisesRegex(ValueError, "candidate_k"):
            parse_ubtree_config(bad_vocab)
        for bad_unary in ("false", "true", 1, False, None):
            with (
                self.subTest(adds_unary_logits=bad_unary),
                self.assertRaisesRegex(ValueError, "KL selector"),
            ):
                bad = _config()
                bad.ubtree_config = dict(bad.ubtree_config, adds_unary_logits=bad_unary)
                parse_ubtree_config(bad)
        with self.assertRaisesRegex(ValueError, "vocab_size 17 must match"):
            _run_ubtree_hook(target_vocab_size=18)
        with (
            patch.dict(
                "os.environ",
                {
                    "SGLANG_IS_IN_CI": "0",
                    "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "0",
                },
            ),
            self.assertRaisesRegex(ValueError, "--context-length 2048"),
        ):
            _run_ubtree_hook(target_context_len=4096)
        with patch.dict(
            "os.environ",
            {
                "SGLANG_IS_IN_CI": "1",
                "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "0",
            },
        ):
            _run_ubtree_hook(target_context_len=4096)
        for bad_kwargs in (
            {"speculative_num_steps": 9},
            {"speculative_eagle_topk": 4},
            {"enable_mixed_chunk": True},
        ):
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                _run_ubtree_hook(**bad_kwargs)
        from sglang.srt.speculative.ubtree_components.tree import build_ubtree_batch

        for block_size, width, budget, pattern in (
            (1026, 1024, 16, "Triton tensor limit"),
            (1025, 1024, MAX_TREE_TRITON_NUMEL, "tree_budget"),
        ):
            bad_limit = _config()
            bad_limit.block_size = block_size
            bad_limit.vocab_size = 2048
            bad_limit.ubtree_config = dict(
                bad_limit.ubtree_config,
                candidate_k=1025,
                tree_supertree_width=width,
                depth_condition_count=block_size - 1,
                tree_budget=budget,
            )
            with self.assertRaisesRegex(ValueError, pattern):
                parse_ubtree_config(bad_limit)
        with self.assertRaisesRegex(ValueError, "Triton tensor limit"):
            build_ubtree_batch(
                anchor_tokens=torch.zeros((1,), dtype=torch.long),
                candidate_ids=torch.zeros((1, 1, 1), dtype=torch.long).expand(
                    1, 1025, 1024
                ),
                edge_log_probs=torch.zeros((1, 1, 1, 1)).expand(1, 1025, 1024, 1024),
                budget=16,
                supertree_width=1024,
            )
        with self.assertRaisesRegex(ValueError, "budget \\+ 1"):
            build_ubtree_batch(
                anchor_tokens=torch.zeros((1,), dtype=torch.long),
                candidate_ids=torch.zeros((1, 1, 1), dtype=torch.long).expand(
                    1, 1024, 1024
                ),
                edge_log_probs=torch.zeros((1, 1, 1, 1)).expand(1, 1024, 1024, 1024),
                budget=MAX_TREE_TRITON_NUMEL,
                supertree_width=1024,
            )

    def test_hook_fills_single_valued_graph_settings(self):
        from sglang.srt.arg_groups.overrides import resolution_result

        args = _run_ubtree_hook()
        graph = resolution_result(args, "cuda_graph_config")
        self.assertEqual((graph.prefill.backend, graph.decode.bs), ("disabled", [1]))
        self.assertTrue(resolution_result(args, "disable_cuda_graph_padding"))
        self.assertEqual(
            resolution_result(args, "linear_attn_verify_backend"), "triton"
        )
        flashinfer_decode = _run_ubtree_hook(linear_attn_decode_backend="flashinfer")
        self.assertEqual(
            resolution_result(flashinfer_decode, "linear_attn_verify_backend"), "triton"
        )
        with self.assertRaisesRegex(ValueError, "linear-attn-verify-backend"):
            _run_ubtree_hook(linear_attn_verify_backend="flashinfer")
        for locked in (("prefill", "backend"), ("decode", "bs"), ("decode", "max_bs")):
            with self.subTest(locked=locked), self.assertRaises(ValueError):
                _run_ubtree_hook(locked=[locked])

    def test_builtin_identity_and_capabilities_preserve_plugin_protocol(self):
        from sglang.srt.managers.overlap_utils import decide_needs_confidence_relay
        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative import spec_registry
        from sglang.srt.speculative.spec_registry import CustomSpecAlgo

        algo = SpeculativeAlgorithm.from_string("ubtree")
        self.assertIs(algo, SpeculativeAlgorithm.UBTREE)
        self.assertFalse(algo.is_dflash())
        self.assertTrue(algo.is_dflash_family())
        self.assertFalse(algo.supports_mixed_chunk())
        self.assertFalse(algo.supports_sampling_barrier())
        self.assertFalse(algo.supports_ragged_verify())
        self.assertFalse(algo.supports_prefill_shared_read_done())

        class _RaggedPluginSpec(CustomSpecAlgo):
            def supports_ragged_verify(self) -> bool:
                return True

        plugin_name = "TEST_UBTREE_RAGGED_PLUGIN"
        try:
            SpeculativeAlgorithm.register(
                plugin_name,
                supports_overlap=True,
                spec_class=_RaggedPluginSpec,
            )(lambda _args: object)
            for mode in ("compact", "cap-accept"):
                with patch.dict("os.environ", {"SGLANG_RAGGED_VERIFY_MODE": mode}):
                    for name, expected in (
                        ("DFLASH", True),
                        ("DSPARK", True),
                        ("UBTREE", False),
                        (plugin_name, False),
                    ):
                        with (
                            self.subTest(mode=mode, algorithm=name),
                            get_context().override_server_args(
                                speculative_algorithm=name
                            ),
                        ):
                            self.assertEqual(decide_needs_confidence_relay(), expected)
        finally:
            spec_registry._REGISTRY.pop(plugin_name, None)

    def test_invalid_runtime_shapes_are_rejected(self):
        cfg = SimpleNamespace(
            device="cuda",
            pp_size=1,
            dp_size=1,
            max_running_requests=1,
            disaggregation_mode="null",
            enable_pd_role_switch=False,
            linear_attn_verify_backend=None,
            enable_strict_thinking=False,
            speculative_draft_window_size=None,
            speculative_draft_sink_size=None,
            speculative_use_rejection_sampling=False,
            speculative_use_block_verification=False,
            speculative_adaptive=False,
            page_size=1,
            speculative_draft_attention_backend="fa3",
            disable_cuda_graph=False,
            disable_cuda_graph_padding=True,
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(backend="full", bs=[1]),
                prefill=SimpleNamespace(backend="disabled"),
            ),
        )
        validate_runtime_config(cfg, ("fa3",))
        legacy_disabled = SimpleNamespace(**(vars(cfg) | {"disable_cuda_graph": True}))
        validate_runtime_config(legacy_disabled, ("fa3",))
        with self.assertRaises(ValueError):
            validate_runtime_config(
                SimpleNamespace(
                    **(vars(legacy_disabled) | {"disable_cuda_graph_padding": False})
                ),
                ("fa3",),
            )
        with self.assertRaises(ValueError):
            validate_runtime_config(cfg, ("flashinfer",))
        for field, value in [
            ("device", "cpu"),
            ("speculative_draft_attention_backend", "flashinfer"),
            ("pp_size", 2),
            ("dp_size", 2),
            ("max_running_requests", 2),
            ("disaggregation_mode", "decode"),
            ("enable_pd_role_switch", True),
            ("linear_attn_verify_backend", "helion"),
            ("enable_strict_thinking", True),
            ("page_size", 16),
            ("speculative_adaptive", True),
            ("speculative_use_rejection_sampling", True),
            ("speculative_draft_window_size", 32),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_runtime_config(
                    SimpleNamespace(**(vars(cfg) | {field: value})), ("fa3",)
                )
        for backend in ("triton", "nv_cutedsl"):
            validate_runtime_config(
                SimpleNamespace(
                    **(vars(cfg) | {"linear_attn_verify_backend": backend})
                ),
                ("fa3",),
            )
        with (
            patch.dict("os.environ", {"SGLANG_SIMULATE_ACC_LEN": "3"}),
            self.assertRaisesRegex(ValueError, "SGLANG_SIMULATE_ACC_LEN"),
        ):
            validate_runtime_config(cfg, ("fa3",))
        from sglang.srt.mem_cache.kv.memory.views import MHAKVView, MLAKVView
        from sglang.srt.mem_cache.memory_pool import (
            MHATokenToKVPool,
            MHATokenToKVPoolMXFP8,
            PageMajorMHATokenToKVPool,
        )
        from sglang.srt.mem_cache.page_interleave_pool import (
            PageInterleaveMHATokenToKVPool,
        )
        from sglang.srt.speculative.ubtree_worker_v2 import _supports_prefix_valid_kv

        draft_layers = [
            SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(layer_id=0)))
        ]
        for cls, expected in (
            (MHAKVView, True),
            (MHATokenToKVPool, True),
            (MLAKVView, False),
            (PageMajorMHATokenToKVPool, False),
            (MHATokenToKVPoolMXFP8, False),
            (PageInterleaveMHATokenToKVPool, False),
        ):
            view = cls.__new__(cls)
            pool = SimpleNamespace(
                layer_router=SimpleNamespace(
                    layer=lambda _lid, v=view: SimpleNamespace(view=v)
                )
            )
            with self.subTest(view_cls=cls.__name__):
                self.assertEqual(
                    _supports_prefix_valid_kv(pool, draft_layers), expected
                )


class TestUBTreeRequestValidation(CustomTestCase):
    @staticmethod
    def _request(**overrides):
        fields = dict(
            sampling_params=SamplingParams(temperature=0),
            custom_logit_processor=None,
            return_hidden_states=False,
            return_sampling_mask=False,
            return_logprob=False,
            grammar=None,
        )
        return SimpleNamespace(**(fields | overrides))

    def test_requests_without_custom_processor_are_allowed(self):
        for processor in (None, ""):
            with self.subTest(processor=processor):
                req = self._request(custom_logit_processor=processor)
                self.assertIsNone(validate_ubtree_request(req))

    def test_custom_processors_are_rejected_without_deserialization(self):
        req = self._request(custom_logit_processor='{"callable": "invalid-hex"}')
        self.assertEqual(
            validate_ubtree_request(req),
            "UBTREE does not support custom_logit_processor.",
        )

    def test_unsupported_outputs_are_still_rejected(self):
        for field in ("return_hidden_states", "return_sampling_mask"):
            with self.subTest(field=field):
                req = self._request(
                    return_hidden_states=field == "return_hidden_states",
                    return_sampling_mask=field == "return_sampling_mask",
                )
                self.assertIn(field, validate_ubtree_request(req))

    def test_greedy_normalization_and_unsupported_sampling_options(self):
        for params in ({"temperature": 0}, {"temperature": 0.8, "top_k": 1}):
            req = self._request(sampling_params=SamplingParams(**params))
            self.assertIsNone(validate_ubtree_request(req))
        for params, message in [
            ({"temperature": 0.8, "top_k": 10, "sampling_seed": 7}, "sampling_seed"),
            ({"json_schema": '{"type":"object"}'}, "grammar"),
            ({"regex": "[a-z]+"}, "grammar"),
            ({"ebnf": 'root ::= "hello"'}, "grammar"),
            ({"frequency_penalty": 0.1}, "penalties"),
            ({"presence_penalty": 0.1}, "penalties"),
            ({"repetition_penalty": 1.1}, "penalties"),
            ({"min_new_tokens": 1}, "min_new_tokens"),
            ({"logit_bias": {1: 1.0}}, "logit_bias"),
        ]:
            with self.subTest(params=params):
                req = self._request(
                    sampling_params=SamplingParams(**({"temperature": 0} | params))
                )
                self.assertIn(message, validate_ubtree_request(req))
        self.assertIn(
            "return_logprob",
            validate_ubtree_request(self._request(return_logprob=True)),
        )
        self.assertIn(
            "grammar", validate_ubtree_request(self._request(grammar=object()))
        )

    def test_flashinfer_sampling_admission_and_unsupported_backends(self):
        exec_cfg = SimpleNamespace(
            kernel=SimpleNamespace(sampling_backend="flashinfer"),
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
        )
        with patch(
            "sglang.srt.speculative.ubtree_components.validation.get_exec",
            return_value=exec_cfg,
        ):
            for params in (
                {"temperature": 1.0, "top_k": 20, "top_p": 0.95},
                {"temperature": 0.7, "top_k": -1, "min_p": 0.05},
            ):
                with self.subTest(params=params):
                    req = self._request(sampling_params=SamplingParams(**params))
                    self.assertIsNone(validate_ubtree_request(req))
            req = self._request(sampling_params=SamplingParams(temperature=1.0))
            exec_cfg.kernel.sampling_backend = "pytorch"
            self.assertIn("flashinfer", validate_ubtree_request(req))
            exec_cfg.deterministic.enable_deterministic_inference = True
            self.assertIn("deterministic", validate_ubtree_request(req))

        from sglang.srt.sampling.sampling_batch_info import SamplingFacts
        from sglang.srt.speculative.ubtree_worker_v2 import UBTreeWorkerV2

        base_info = SimpleNamespace(
            facts=SamplingFacts(all_greedy=True),
            sampling_seed=None,
        )
        self.assertTrue(
            UBTreeWorkerV2._can_fold_verify_epilogue(
                SimpleNamespace(sampling_info=base_info, has_grammar=False)
            )
        )
        self.assertTrue(
            UBTreeWorkerV2._can_fold_verify_epilogue(
                SimpleNamespace(
                    sampling_info=SimpleNamespace(
                        facts=SamplingFacts(all_greedy=True, sanitize=True),
                        sampling_seed=None,
                    ),
                    has_grammar=False,
                )
            )
        )
        for bad_batch in (
            SimpleNamespace(sampling_info=base_info, has_grammar=True),
            SimpleNamespace(
                sampling_info=SimpleNamespace(
                    facts=SamplingFacts(all_greedy=True, watermark=True),
                    sampling_seed=None,
                ),
                has_grammar=False,
            ),
            SimpleNamespace(
                sampling_info=SimpleNamespace(
                    facts=SamplingFacts(all_greedy=True, logit_bias=True),
                    sampling_seed=None,
                ),
                has_grammar=False,
            ),
        ):
            self.assertFalse(UBTreeWorkerV2._can_fold_verify_epilogue(bad_batch))


class TestUBTreeLoading(CustomTestCase):
    @staticmethod
    def _model(config):
        from sglang.srt.models.ubtree import Qwen3UBTreeModel

        # Exercise the actual inherited loader with a small selector, without
        # constructing distributed attention or downloading a checkpoint.
        model = Qwen3UBTreeModel.__new__(Qwen3UBTreeModel)
        torch.nn.Module.__init__(model)
        model.projector_type = "linear"
        model.layers = torch.nn.ModuleList()
        model.ubtree_selector = UBTreeSelector(config)
        model._ubtree_selector_loaded = False
        return model

    def test_initial_load_requires_every_selector_parameter(self):
        config = _config()
        source = self._model(config)
        weights = [(name, torch.ones_like(p)) for name, p in source.named_parameters()]
        missing = weights[0][0]
        model = self._model(config)
        with self.assertRaisesRegex(ValueError, missing):
            model.load_weights(
                (name, value) for name, value in weights if name != missing
            )
        self.assertFalse(model._ubtree_selector_loaded)
        for prefix in ("", "model."):
            model = self._model(config)
            model.load_weights((prefix + name, value) for name, value in weights)
            for name, p in model.named_parameters():
                torch.testing.assert_close(p, torch.ones_like(p))
            # A successful initial load must not turn subsequent partial
            # updates into a false missing-checkpoint error.
            name, value = weights[0]
            model.load_weights([(name, value * 2)])
            torch.testing.assert_close(dict(model.named_parameters())[name], value * 2)

    def test_quantized_head_is_rejected_before_matmul(self):
        quantized_head = torch.nn.Linear(8, 17, bias=False)
        quantized_head.weight = torch.nn.Parameter(
            torch.ones((17, 8), dtype=torch.int8), requires_grad=False
        )
        with patch("torch.nn.functional.linear") as linear:
            with self.assertRaisesRegex(ValueError, "dense FP16/BF16/FP32"):
                vocab_parallel_topk(
                    torch.ones(1, 8),
                    quantized_head,
                    k=3,
                    vocab_size=17,
                )
            linear.assert_not_called()

    def test_bound_selector_rejects_target_and_draft_weight_updates(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            WeightUpdater,
        )
        from sglang.srt.runtime_context import get_context

        selector = UBTreeSelector(_config())
        embedding = torch.nn.Embedding(17, 8)
        selector.bind_target_embedding(embedding, device="cpu")
        for model in (selector, embedding):
            original = {
                name: p.detach().clone() for name, p in model.named_parameters()
            }
            updater = WeightUpdater(
                tp_rank=0,
                device="cpu",
                gpu_id=0,
                model_config=None,
                custom_weight_loaders={},
                get_model=lambda: model,
                update_model_fields=lambda **kwargs: None,
                recapture_cuda_graph=lambda: None,
                get_model_runner=lambda: None,
            )
            updates = [
                (name, torch.zeros_like(p)) for name, p in model.named_parameters()
            ]
            with get_context().override_server_args(weight_cache_mode="off"):
                results = [
                    updater.update_weights_from_disk("unused", "auto"),
                    updater.update_weights_from_tensor(updates, load_format="direct"),
                    updater.update_weights_from_tensor(
                        {}, load_format="flattened_bucket"
                    ),
                    updater.load_weights_from_distributed(updates),
                    updater.update_weights_from_ipc(None),
                ]
            for success, message in results:
                self.assertFalse(success)
                self.assertIn("UBTREE", message)
            for name, p in model.named_parameters():
                torch.testing.assert_close(p, original[name])


if __name__ == "__main__":
    unittest.main()
