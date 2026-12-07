"""Unit tests for the model-override machinery: whitelist metadata, registry,
gate, publish wiring, and the per-arch golden diffs for migrated families."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import dataclasses
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import torch
from transformers import PretrainedConfig

from sglang.srt.arg_groups import model_override_base as base_module
from sglang.srt.arg_groups.arg_utils import A, Arg, resolvable_fields
from sglang.srt.arg_groups.model_override_base import register_model_override
from sglang.srt.arg_groups.model_overrides import beam as beam_module
from sglang.srt.arg_groups.model_overrides import gemma4 as gemma4_module
from sglang.srt.arg_groups.model_overrides import qwen3_vl as qwen3_vl_module
from sglang.srt.arg_groups.overrides import (
    _attention_backend_default,
    collect_model_override_declarations,
    resolution_result,
    validate_declarations,
)
from sglang.srt.configs.minicpm import MiniCPMHybridConfig
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import (
    get_context,
    get_server_args,
    override_platform,
    reset_context,
)
from sglang.test.test_utils import CustomTestCase


@dataclasses.dataclass
class _FakeArgs:
    plain: A[int, "help text only"] = 0
    resolved_by_model: A[str, Arg(help="x", resolvable=True)] = "auto"
    also_resolved: A[Optional[int], Arg(help="y", resolvable=True)] = None
    metadata_but_not_overridable: A[bool, Arg(help="z")] = False


class TestBoundaryParallelismResolution(CustomTestCase):
    def config(self, **options):
        return SimpleNamespace(
            **dict(
                dict(
                    model_path="dummy",
                    attn_cp_size=1,
                    enable_prefill_cp=False,
                    enable_attn_tp_input_scattered=False,
                    moe_dp_size=1,
                    cp_strategy=None,
                    cp_kv_layout=None,
                    enable_unified_memory=False,
                    tp_size=4,
                    dp_size=1,
                    attn_dp_size=1,
                    dcp_size=1,
                    enable_aiter_allreduce_fusion=False,
                ),
                **options,
            )
        )

    def test_input_scattered_is_resolved_only_for_forwards_without_the_scope(self):
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.parallel_hook import handle_context_parallelism

        for model_type in (
            "nemotron_h",
            "nemotron_h_puzzle",
            "longcat_flash",
            "deepseek_v3",
        ):
            with self.subTest(model_type=model_type):
                cfg = self.config(enable_attn_tp_input_scattered=True)
                model = SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=["TestModel"]),
                    hf_text_config=SimpleNamespace(model_type=model_type),
                )
                with (
                    patch("sglang.srt.arg_groups.parallel_hook.run_hook"),
                    patch(
                        "sglang.srt.arg_groups.parallel_hook.model_config_of",
                        return_value=model,
                    ),
                    patch("sglang.srt.layers.cp.base.init_cp_strategy"),
                ):
                    handle_context_parallelism(cfg)
                self.assertTrue(cfg.enable_attn_tp_input_scattered)
                self.assertEqual(
                    resolving_view(cfg).enable_attn_tp_input_scattered,
                    model_type == "deepseek_v3",
                )


class TestV4BoundaryReduction(CustomTestCase):
    def test_auto_preserves_v4_defaults_without_changing_other_families(self):
        from sglang.srt.arg_groups.boundary_reduction import model_boundary_reduction

        for fixed_rs in (False, True):
            v4_default = "rs+rsv" if fixed_rs else "rsv"
            cases = [
                (SimpleNamespace(model_type="deepseek_v4"), v4_default),
                (SimpleNamespace(model_type="deepseek_v41"), v4_default),
                (
                    SimpleNamespace(
                        text_config=SimpleNamespace(model_type="deepseek_v41")
                    ),
                    v4_default,
                ),
                (SimpleNamespace(model_type="qwen3"), "ar"),
                (SimpleNamespace(model_type="deepseek_v3"), "rs+rsv"),
            ]
            with envs.SGLANG_DP_USE_REDUCE_SCATTER.override(fixed_rs):
                for config, expected in cases:
                    with self.subTest(fixed_rs=fixed_rs, config=config):
                        self.assertEqual(model_boundary_reduction(config), expected)

    def test_explicit_policy_and_independent_draft_defaults(self):
        from sglang.srt.arg_groups import boundary_reduction as reduction

        view = SimpleNamespace(
            model_path="target",
            speculative_draft_model_path="draft",
            speculative_algorithm="STANDALONE",
            decrypted_draft_config_file=None,
            trust_remote_code=False,
            speculative_draft_model_revision=None,
            json_model_override_args="{}",
            boundary_reduction="auto",
        )
        for fixed_rs in (False, True):
            v4_default = "rs+rsv" if fixed_rs else "rsv"
            for target_type, draft_type, defaults in (
                ("deepseek_v4", "qwen3", (v4_default, "ar")),
                ("qwen3", "deepseek_v41", ("ar", v4_default)),
            ):
                with (
                    envs.SGLANG_DP_USE_REDUCE_SCATTER.override(fixed_rs),
                    patch.object(
                        reduction,
                        "model_config_of",
                        return_value=SimpleNamespace(
                            hf_config=SimpleNamespace(model_type=target_type)
                        ),
                    ),
                    patch(
                        "sglang.srt.hf_transformers.get_config",
                        return_value=SimpleNamespace(model_type=draft_type),
                    ),
                ):
                    for requested in ("auto", "ar", "rs", "rsv", "rs+rsv"):
                        view.boundary_reduction = requested
                        with self.subTest(
                            fixed_rs=fixed_rs, target=target_type, requested=requested
                        ):
                            resolved = reduction.resolve_boundary_reduction(view)
                            self.assertEqual(
                                (
                                    resolved["boundary_reduction"],
                                    resolved["speculative_boundary_reduction"],
                                ),
                                defaults
                                if requested == "auto"
                                else (requested, requested),
                            )
                    view.boundary_reduction = "auto"
                    view.speculative_draft_model_path = view.model_path
                    resolved = reduction.resolve_boundary_reduction(view)
                    self.assertEqual(
                        resolved["speculative_boundary_reduction"], defaults[0]
                    )
                    view.speculative_draft_model_path = "draft"


class TestModelOverridableWhitelist(CustomTestCase):
    def test_whitelist_derivation_from_annotated_metadata(self):
        self.assertEqual(
            resolvable_fields(_FakeArgs),
            frozenset({"resolved_by_model", "also_resolved"}),
        )

    def test_server_args_whitelist_is_exactly_the_migrated_fields(self):
        # Fields are whitelisted one family at a time by the migration
        # sweeps. This pin makes accidental tagging visible — extend it in
        # the same commit that tags a new field.
        from sglang.srt.server_args import ServerArgs

        self.assertEqual(
            resolvable_fields(ServerArgs),
            frozenset(
                {
                    "dtype",
                    "enable_tf32_matmul",
                    "enable_multi_layer_eagle",
                    "swa_full_tokens_ratio",
                    "disable_hybrid_swa_memory",
                    "sampling_backend",
                    "attention_backend",
                    "prefill_kv_cache_dequant_dtype",
                    "page_size",
                    "max_prefill_tokens",
                    "moe_runner_backend",
                    "quantization",
                    "dp_size",
                    "attn_dp_size",
                    "enable_attn_tp_input_scattered",
                    "disable_attn_tp_gather",
                    "enable_dp_lm_head",
                    "enable_tp_lm_head_all_to_all",
                    "moe_a2a_backend",
                    "ep_size",
                    "moe_dense_tp_size",
                    "attn_cp_size",
                    "dcp_comm_backend",
                    "dcp_replicate_q_proj",
                    "enable_cp_tp_group_sharing",
                    "disable_overlap_schedule",
                    "num_continuous_decode_steps",
                    "disable_radix_cache",
                    "uses_mamba_radix_cache",
                    "decode_state_free_radix_default",
                    "mamba_radix_cache_strategy",
                    "mamba_full_memory_ratio",
                    "ple_offload_embedding",
                    "speculative_moe_runner_backend",
                    "speculative_moe_a2a_backend",
                    "disable_shared_experts_fusion",
                    "kv_cache_dtype",
                    "reasoning_parser",
                    "tool_call_parser",
                    "dsa_prefill_backend",
                    "dsa_decode_backend",
                    "dsv4_attn_backend",
                    "enable_decoder_swa_bounded_replay",
                    "dsa_topk_backend",
                    "enable_dsa_fused_indexer",
                    "enable_fused_qk_norm_rope",
                    "prefill_attention_backend",
                    "decode_attention_backend",
                    "flashinfer_allreduce_fusion_backend",
                    "fp8_gemm_runner_backend",
                    "fp4_gemm_runner_backend",
                    "disable_custom_all_reduce",
                    "enable_p2p_check",
                    "boundary_reduction",
                    "speculative_boundary_reduction",
                    "enable_aiter_allreduce_fusion",
                    "disable_aiter_allreduce_fusion_in_prefill",
                    "disable_aiter_allreduce_fusion_in_decode",
                    "enable_symm_mem",
                    "speculative_attention_mode",
                    "speculative_draft_attention_backend",
                    "speculative_draft_kv_cache_dtype",
                    "speculative_draft_model_quantization",
                    "speculative_dspark_lm_head_dtype",
                    "speculative_dflash_draft_kv_ring",
                    "aux_hidden_state_capture",
                    "watermark_context_window",
                    "watermark_default_enabled",
                    "watermark_enforce_all",
                    "watermark_key",
                    "watermark_key_b",
                    "watermark_max_probability",
                    "watermark_mixing_probability",
                    "watermark_keys",
                    "watermark_ngram_len",
                    "watermark_num_candidates",
                    "watermark_context_history_size",
                    "watermark_skip_first_ngram_calls",
                    "prefill_decode_interval",
                    "radix_eviction_policy",
                    "mm_preprocess_cache_size_mb",
                    "mm_feature_transport",
                    "mm_enable_dp_encoder",
                    "enable_flashmla_prefill_token_packing",
                    "hicache_host_memory_mode",
                    "hicache_size",
                }
            ),
        )


class _IsolatedRegistry(CustomTestCase):
    """Run each test against empty registries (they are process-global)."""

    def setUp(self):
        super().setUp()
        # The registries live in `model_override_base`; that is the one address
        # to isolate, because the registrars and the collector both use it.
        self._patches = [
            patch.dict(base_module.MODEL_OVERRIDES, clear=True),
            patch.dict(base_module._MODEL_OVERRIDE_FNS, clear=True),
            patch.object(base_module, "_PREDICATE_OVERRIDE_FNS", []),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        super().tearDown()


class TestNemotronLabsDiffusionDefaults(CustomTestCase):
    def test_default_does_not_change_ar(self):
        args = SimpleNamespace(
            dllm_algorithm=None,
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
        )
        with override_platform(is_cuda=True, is_hip=False, is_sail=False):
            declarations = collect_model_override_declarations(
                "NemotronLabsDiffusionModel", args, None
            )
        self.assertEqual(declarations, [])


class TestModelOverrideRegistry(_IsolatedRegistry):
    def test_const_then_callables_in_registration_order(self):
        base_module.MODEL_OVERRIDES["FakeForCausalLM"] = {"a": 1}

        @register_model_override("FakeForCausalLM")
        def _first(server_args, hf_config):
            return {"b": server_args.base + 1}

        @register_model_override("FakeForCausalLM")
        def _second(server_args, hf_config):
            return {"a": 3}

        declarations = collect_model_override_declarations(
            "FakeForCausalLM", SimpleNamespace(base=10), hf_config=None
        )
        self.assertEqual(
            declarations,
            [
                ("MODEL_OVERRIDES['FakeForCausalLM']", {"a": 1}),
                (_first.__qualname__, {"b": 11}),
                (_second.__qualname__, {"a": 3}),
            ],
        )

    def test_unknown_architecture_yields_nothing(self):
        self.assertEqual(
            collect_model_override_declarations("NoSuchArch", None, None), []
        )

    def test_empty_declarations_are_dropped(self):
        @register_model_override("FakeForCausalLM")
        def _nothing_applies(server_args, hf_config):
            return {}

        self.assertEqual(
            collect_model_override_declarations("FakeForCausalLM", None, None), []
        )

    def test_non_dict_return_is_rejected(self):
        @register_model_override("FakeForCausalLM")
        def _bad(server_args, hf_config):
            return None

        with self.assertRaises(TypeError):
            collect_model_override_declarations("FakeForCausalLM", None, None)

    def test_predicate_keyed_provider(self):
        from sglang.srt.arg_groups.model_override_base import (
            register_model_override_predicate,
        )

        @register_model_override("FakeStep9ForCausalLM")
        def _exact(server_args, hf_config):
            return {"a": 1}

        @register_model_override_predicate(lambda arch: "Step9" in arch)
        def _by_predicate(server_args, hf_config):
            return {"b": 2}

        # matching arch: exact-keyed first, then predicate-keyed
        self.assertEqual(
            collect_model_override_declarations("FakeStep9ForCausalLM", None, None),
            [(_exact.__qualname__, {"a": 1}), (_by_predicate.__qualname__, {"b": 2})],
        )
        # non-matching arch: predicate does not fire
        self.assertEqual(
            collect_model_override_declarations("OtherForCausalLM", None, None), []
        )


class TestResolvedViewAndPasses(CustomTestCase):
    """Pipeline skeleton: read-only view semantics + transition invocation."""

    def test_view_forwards_reads_and_rejects_writes(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView

        live = SimpleNamespace(a=1, method=lambda: "m")
        view = ResolvedView(live)
        self.assertEqual(view.a, 1)
        self.assertEqual(view.method(), "m")  # method forwarding
        live.a = 2
        self.assertEqual(view.a, 2)  # live, not a snapshot
        with self.assertRaises(AttributeError):
            view.a = 3

    def test_view_overlay_wins(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView

        view = ResolvedView(SimpleNamespace(a=1, b=2), overlay={"a": 10})
        self.assertEqual(view.a, 10)
        self.assertEqual(view.b, 2)

    def test_run_pass_appends_stash_and_stays_pristine(self):
        from sglang.srt.arg_groups.overrides import run_post_process_pass

        live = SimpleNamespace(x=None, _resolved_overrides=[])

        def _fill_x(view):
            return {"x": "filled"} if view.x is None else {}

        run_post_process_pass(live, _fill_x)
        self.assertIsNone(live.x)  # never applied in place
        self.assertEqual(
            live._resolved_overrides, [(_fill_x.__qualname__, {"x": "filled"})]
        )
        # the next invocation sees the declared value through the overlay
        run_post_process_pass(live, _fill_x)
        self.assertEqual(len(live._resolved_overrides), 1)

    def test_run_pass_rejects_non_dict(self):
        from sglang.srt.arg_groups.overrides import run_post_process_pass

        with self.assertRaises(TypeError):
            run_post_process_pass(
                SimpleNamespace(_resolved_overrides=[]), lambda view: None
            )


class _IsolatedPublish(CustomTestCase):
    """Publishing writes the process-global context; save/restore around it."""

    def setUp(self):
        super().setUp()
        self._saved_server_args = get_context()._server_args

    def tearDown(self):
        reset_context()
        if self._saved_server_args is not None:
            get_context()._server_args = self._saved_server_args
        super().tearDown()


class TestPublishInstallsSlot(_IsolatedPublish):
    """Publish wiring: set_server_args installs the already-resolved object
    into the context-owned slot (no transformation at publish time)."""

    def test_dummy_fixture_publishes_the_object_it_resolved(self):
        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )

        sa = ServerArgs(model_path="dummy")  # construction resolves nothing
        self.assertFalse(hasattr(sa, "_resolved_overrides"))
        set_global_server_args_for_scheduler(sa)
        self.assertIs(get_server_args(), sa)
        # Publishing is what resolved it; the handlers ahead of the dummy
        # short-circuit still declare. What they decided is the projection --
        # the fields keep what the caller passed.
        from sglang.srt.arg_groups.overrides import resolution_result

        self.assertTrue(sa._resolved_overrides, "publishing declared nothing")
        for source, declared in sa._resolved_overrides:
            for field, value in declared.items():
                self.assertEqual(
                    resolution_result(sa, field), value, f"{source}: {field}"
                )


class TestGoldenModelOverrides(_IsolatedPublish):
    """Per-arch golden diff for migrated families: the declarative path must
    reproduce the legacy imperative writes byte-identically in the resolution
    result; the publish round-trip returns the same object.

    `_resolved` is how the assertions read it. A model-specific override only
    declares -- it does not write the field -- so the record keeps what the
    caller passed and the projection carries the override.
    """

    def _resolved(self, server_args, field):
        from sglang.srt.arg_groups.overrides import resolution_result

        return resolution_result(server_args, field)

    def _leaf(self, field):
        """The published value of `field`, whichever bag owns it.

        The publish round-trip is checked on the bags: the record the process
        publishes is the raw input, and the leaf is what every reader reads.
        """
        from sglang.srt.runtime_context import get_context

        return get_context().config_leaf(field)

    _MINI_CONFIG = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "vocab_size": 512,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "torch_dtype": "bfloat16",
        # MLA shape fields (required by the MistralLarge3/Pixtral arch
        # family; inert extras for non-MLA control arches).
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 8,
        "v_head_dim": 16,
    }

    @staticmethod
    def _minicpm_overrides(
        architecture,
        *,
        sparse_attention=False,
        lightning_attention=False,
        attention_backend=None,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        disaggregation_mode="null",
        attn_dp_size=1,
        enable_hierarchical_cache=False,
        enable_unified_memory=False,
    ):
        args = SimpleNamespace(
            attention_backend=attention_backend,
            prefill_attention_backend=prefill_attention_backend,
            decode_attention_backend=decode_attention_backend,
            disaggregation_mode=disaggregation_mode,
            attn_dp_size=attn_dp_size,
            ep_join_mode=None,
            enable_hierarchical_cache=enable_hierarchical_cache,
            enable_unified_memory=enable_unified_memory,
        )
        mixer_types = []
        if sparse_attention:
            mixer_types.append("minicpm4")
        if lightning_attention:
            mixer_types.append("lightning-attn")
        if not mixer_types:
            mixer_types.append("minicpm4")
        declarations = collect_model_override_declarations(
            architecture,
            args,
            hf_config=MiniCPMHybridConfig(
                num_hidden_layers=len(mixer_types),
                num_attention_heads=1,
                num_key_value_heads=1,
                mixer_types=mixer_types,
                sparse_config={} if sparse_attention else None,
            ),
        )
        return {
            field: value
            for _, declaration in declarations
            for field, value in declaration.items()
        }

    def _construct(self, arch, model_type, config_extra=None, **server_kwargs):
        from sglang.srt.server_args import ServerArgs

        # Golden resolution must be host-independent: accelerator-less CI
        # runners resolve only the base platform, where get_device() raises.
        server_kwargs.setdefault("device", "cuda")
        config = dict(self._MINI_CONFIG, architectures=[arch], model_type=model_type)
        config.update(config_extra or {})
        config_dir = tempfile.mkdtemp(prefix="golden_override_")
        self.addCleanup(shutil.rmtree, config_dir, ignore_errors=True)
        with open(os.path.join(config_dir, "config.json"), "w") as f:
            json.dump(config, f)
        server_args = ServerArgs(model_path=config_dir, **server_kwargs)
        server_args.resolve_once()
        return server_args

    def _publish(self, server_args):
        from sglang.srt.server_args import (
            set_global_server_args_for_scheduler,
        )

        set_global_server_args_for_scheduler(server_args)
        return get_server_args()

    def test_explicit_extra_buffer_without_mamba_state_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "needs mamba state"):
            self._construct(
                "LlamaForCausalLM", "llama", mamba_radix_cache_strategy="extra_buffer"
            )

    def test_explicit_extra_buffer_is_harmless_with_radix_cache_disabled(self):
        sa = self._construct(
            "LlamaForCausalLM",
            "llama",
            mamba_radix_cache_strategy="extra_buffer",
            disable_radix_cache=True,
        )
        self.assertFalse(self._resolved(sa, "uses_mamba_radix_cache"))

    def test_explicit_extra_buffer_accepts_predicate_registered_mamba_state(self):
        from transformers import LlamaConfig

        from sglang.srt.configs import linear_attn_model_registry as registry

        spec = registry.LinearAttnModelSpec(
            config_class=LlamaConfig,
            backend_class_name="pkg.mod.Backend",
            config_predicate=lambda cfg: getattr(cfg, "linear_attn", False),
            support_mamba_cache_extra_buffer=True,
        )
        with (
            patch.object(registry, "_LINEAR_ATTN_MODEL_REGISTRY", [spec]),
            override_platform(is_cuda=True),
        ):
            sa = self._construct(
                "LlamaForCausalLM",
                "llama",
                config_extra={"linear_attn": True},
                mamba_radix_cache_strategy="extra_buffer",
            )
        self.assertTrue(self._resolved(sa, "uses_mamba_radix_cache"))

    # ---- Command-A-Plus (Cohere2Moe) MoE runner gate ----

    _NVFP4_QUANT = {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "config_groups": {"group_0": {"targets": ["Linear"]}},
    }
    _FP8_QUANT = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "config_groups": {"group_0": {"format": "float-quantized"}},
    }

    def test_inkling2_mxfp8_kv_on_sm90(self):
        """MXFP8 KV on SM90 reads scales interleaved per 128-token page, so a bare
        launch defaults the page size to 128, and rejects compact ragged verify;
        BF16 on SM90, Blackwell FA4 and an explicit page size keep theirs."""
        from sglang.srt.arg_groups.model_overrides.inkling import _inkling_overrides

        def page_size(sm=90, kv_cache_dtype="mxfp8", page_size=None, spec=None):
            hf = SimpleNamespace(architectures=["Inkling2ForConditionalGeneration"])
            args = SimpleNamespace(
                tool_call_parser="inkling2",
                reasoning_parser="inkling",
                tp_size=1,
                moe_dp_size=1,
                ep_size=1,
                attn_dp_size=1,
                moe_a2a_backend="none",
                kv_cache_dtype=kv_cache_dtype,
                page_size=page_size,
                speculative_algorithm=spec,
                swa_full_tokens_ratio=0.1,
                mamba_full_memory_ratio=0.1,
                mamba_radix_cache_strategy="extra_buffer",
                disable_radix_cache=False,
                attention_backend="fa4",
                prefill_attention_backend=None,
                decode_attention_backend=None,
            )
            with override_platform(
                is_cuda=True, device_sm=sm, is_sm90=sm == 90, is_sm120=False
            ):
                return _inkling_overrides(args, hf).get("page_size", page_size)

        self.assertEqual(page_size(), 128)
        self.assertIsNone(page_size(kv_cache_dtype="auto"))
        self.assertIsNone(page_size(sm=100))
        self.assertEqual(page_size(page_size=256), 256)
        # The MXFP8 verify kernel gives every request the same draft count.
        self.assertEqual(page_size(spec="DSPARK"), 128)
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
            self.assertRaisesRegex(ValueError, "SGLANG_RAGGED_VERIFY_MODE"),
        ):
            page_size(spec="DSPARK")

    def _nemotron_h_args(self, *, quantized_layers):
        hf_config = SimpleNamespace(
            architectures=["NemotronHForCausalLM"],
            mlp_hidden_act="relu2",
            quantization_config={
                "quant_algo": "MIXED_PRECISION",
                "quant_method": "modelopt_mixed",
                "quantized_layers": quantized_layers,
            },
        )
        model_config = SimpleNamespace(
            quantization="modelopt_mixed", hf_config=hf_config
        )
        return (
            SimpleNamespace(
                quantization="modelopt_fp4",
                moe_runner_backend="auto",
                moe_a2a_backend="none",
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                speculative_algorithm=None,
                speculative_eagle_topk=None,
                speculative_draft_attention_backend=None,
                page_size=None,
                mamba_radix_cache_strategy="auto",
                enable_eplb=False,
                ep_num_redundant_experts=0,
                init_expert_location="trivial",
                _model_config=model_config,
            ),
            hf_config,
        )

    def _nemotron_h_omni_args(self, architecture, quant_algo, quantized_layers=None):
        quantization_config = {"quant_algo": quant_algo}
        if quantized_layers is not None:
            quantization_config["quantized_layers"] = quantized_layers
        outer_config = SimpleNamespace(
            architectures=[architecture],
            quantization_config=quantization_config,
        )
        model_config = SimpleNamespace(
            quantization="modelopt",
            hf_config=outer_config,
            hf_text_config=SimpleNamespace(mlp_hidden_act="relu2"),
        )
        server_args = SimpleNamespace(
            quantization=None,
            moe_runner_backend="auto",
            moe_a2a_backend="none",
            attention_backend=None,
            enable_eplb=False,
            ep_num_redundant_experts=0,
            init_expert_location="trivial",
            _model_config=model_config,
        )
        return server_args, outer_config

    def test_nemotron_h_modelopt_fp8_keeps_auto_moe_on_xpu(self):
        hf_config = SimpleNamespace(
            architectures=["NemotronHForCausalLM"],
            mlp_hidden_act="relu2",
        )
        model_config = SimpleNamespace(
            quantization="modelopt_fp8",
            hf_config=hf_config,
            hf_text_config=hf_config,
        )
        server_args = SimpleNamespace(
            quantization=None,
            moe_runner_backend="auto",
            moe_a2a_backend="none",
            attention_backend=None,
            enable_eplb=False,
            ep_num_redundant_experts=0,
            init_expert_location="trivial",
            _model_config=model_config,
        )

        # flashinfer_cutlass is CUDA-only; XPU keeps the auto MoE runner.
        with override_platform(
            is_xpu=True,
            is_cuda=False,
            is_hip=False,
            is_sm100=False,
            is_blackwell=False,
        ):
            self.assertEqual(
                collect_model_override_declarations(
                    "NemotronHForCausalLM",
                    server_args,
                    hf_config,
                ),
                [("_nemotron_h_overrides", {"quantization": "modelopt_fp8"})],
            )

    # The mini config's two layers: one sliding-window layer, one full layer.
    _SWA_MIX = {
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 64,
    }

    def test_deterministic_inference_forces_pytorch_sampling(self):
        sa = self._construct(
            "LlamaForCausalLM", "llama", enable_deterministic_inference=True
        )
        # two pass writers chain: default fill, then the deterministic force --
        # last writer wins. The end state lives in the stash, which is what the
        # projection reads and the bags are built from; the field still holds
        # what the caller passed.
        self.assertEqual(resolution_result(sa, "sampling_backend"), "pytorch")
        flags = self._publish(sa)
        self.assertEqual(self._leaf("sampling_backend"), "pytorch")
        # the deterministic attention fill declared a compatible backend and
        # the compatibility default-fill then had nothing to do
        deterministic_fills = [
            decl["attention_backend"]
            for source, decl in sa._resolved_overrides
            if source == "_deterministic_attention_backend"
        ]
        self.assertEqual(len(deterministic_fills), 1)
        self.assertEqual(
            resolution_result(sa, "attention_backend"), deterministic_fills[0]
        )
        self.assertEqual(self._leaf("attention_backend"), deterministic_fills[0])

    def test_deterministic_inference_disables_mixed_chunk(self):
        """A mixed batch runs decode tokens through the extend kernels, so deterministic
        mode must not put prefill and decode tokens in one batch."""
        sa = self._construct(
            "LlamaForCausalLM",
            "llama",
            enable_deterministic_inference=True,
            enable_mixed_chunk=True,
        )
        self.assertFalse(resolution_result(sa, "enable_mixed_chunk"))
        self.assertTrue(
            resolution_result(
                self._construct("LlamaForCausalLM", "llama", enable_mixed_chunk=True),
                "enable_mixed_chunk",
            )
        )

    def test_deterministic_incompatible_backend_raises(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_attention_backend

        view = ResolvedView(
            SimpleNamespace(
                enable_deterministic_inference=True,
                attention_backend="flashmla",
                prefill_attention_backend=None,
                decode_attention_backend=None,
            )
        )
        with self.assertRaises(ValueError):
            _deterministic_attention_backend(view)

    def test_deterministic_incompatible_phase_backend_raises(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_attention_backend

        # A per-phase backend overrides --attention-backend for its phase, so a
        # non-deterministic one must be refused even when the main backend is fine.
        for field in ("prefill_attention_backend", "decode_attention_backend"):
            with (
                self.subTest(field=field),
                patch(
                    "sglang.srt.arg_groups.overrides.is_gfx95_supported",
                    return_value=False,
                ),
            ):
                phases = {
                    "prefill_attention_backend": None,
                    "decode_attention_backend": None,
                    field: "aiter",
                }
                view = ResolvedView(
                    SimpleNamespace(
                        enable_deterministic_inference=True,
                        attention_backend="triton",
                        **phases,
                    )
                )
                with self.assertRaisesRegex(ValueError, field.replace("_", "-")):
                    _deterministic_attention_backend(view)

    def test_nemotron_diffusion_preserves_split_attention_backends(self):
        """Phase backends must survive resolution unless denoising would ignore them."""
        for sm100, global_backend, prefill, decode, expected_global in (
            (True, None, None, None, "flashinfer"),
            (True, "fa4", None, None, "fa4"),
            (True, None, "fa4", None, "flashinfer"),
            (True, None, None, "fa4", None),
            (True, "fa4", None, "flashinfer", None),
            (True, "flashinfer", "fa4", None, "flashinfer"),
            (False, None, "fa4", None, "flashinfer"),
            (False, None, None, "fa4", None),
        ):
            with (
                self.subTest(
                    sm100=sm100,
                    global_backend=global_backend,
                    prefill=prefill,
                    decode=decode,
                ),
                override_platform(
                    is_cuda=True,
                    is_hip=False,
                    is_sail=False,
                    is_sm100=sm100,
                    device_sm=100 if sm100 else 90,
                ),
                patch(
                    "sglang.srt.dllm.algorithm.nemotron_fast_diffuser.get_device_sm",
                    return_value=100 if sm100 else 90,
                ),
            ):
                construct = lambda: self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend=global_backend,
                    prefill_attention_backend=prefill,
                    decode_attention_backend=decode,
                )
                if expected_global is None:
                    with self.assertRaisesRegex(ValueError, "prefill attention"):
                        construct()
                    continue
                args = construct()
                self.assertEqual(
                    self._resolved(args, "attention_backend"), expected_global
                )
                self.assertEqual(
                    self._resolved(args, "prefill_attention_backend"), prefill
                )
                self.assertEqual(
                    self._resolved(args, "decode_attention_backend"), decode
                )
        for facts, backend, err in (
            ({"is_cuda": False, "is_hip": True, "is_sail": False}, None, "NVIDIA CUDA"),
            ({"is_cuda": False, "is_hip": False, "is_sail": True}, None, "NVIDIA CUDA"),
            ({"is_cuda": True, "is_hip": False, "is_sail": True}, None, "NVIDIA CUDA"),
            (
                {
                    "is_cuda": True,
                    "is_hip": False,
                    "is_sail": False,
                    "is_sm100": False,
                    "device_sm": 80,
                },
                "fa4",
                "Hopper",
            ),
        ):
            with (
                self.subTest(facts=facts, backend=backend),
                override_platform(**facts),
                patch(
                    "sglang.srt.dllm.algorithm.nemotron_fast_diffuser.get_device_sm",
                    return_value=facts.get("device_sm", 90),
                ),
                self.assertRaisesRegex(ValueError, err),
            ):
                self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend=backend,
                )
        with override_platform(
            is_cuda=True, is_hip=False, is_sail=False, is_sm100=False, device_sm=80
        ):
            args = self._construct(
                "NemotronLabsDiffusionModel",
                "nemotron_labs_diffusion",
                config_extra={"head_dim": 16},
                dllm_algorithm="NemotronFastDiffuser",
            )
            self.assertEqual(self._resolved(args, "attention_backend"), "flashinfer")
        for caps, base_gpu_id, tp_size, dp_size, gpu_id_step, allowed in (
            ((80, 90), 0, 1, 1, 1, False),
            ((80, 90), 1, 1, 1, 1, True),
            ((90, 80), 0, 1, 1, 1, True),
            ((90, 80), 1, 1, 1, 1, False),
            ((90, 80), 0, 2, 1, 1, False),
            ((80, 90, 90), 1, 2, 1, 1, True),
            ((80, 90, 90), 1, 1, 2, 1, True),
            ((90, 90, 80), 1, 1, 2, 1, False),
            ((80, 90, 80, 90), 1, 1, 2, 2, True),
            ((90, 90, 90, 80), 1, 1, 2, 2, False),
        ):
            fake_nvml = SimpleNamespace(
                nvmlInit=lambda: None,
                nvmlShutdown=lambda: None,
                nvmlDeviceGetHandleByIndex=lambda idx: idx,
                nvmlDeviceGetCudaComputeCapability=lambda h, c=caps: (
                    c[h] // 10,
                    c[h] % 10,
                ),
            )
            with (
                self.subTest(
                    caps=caps,
                    base_gpu_id=base_gpu_id,
                    tp_size=tp_size,
                    dp_size=dp_size,
                    gpu_id_step=gpu_id_step,
                ),
                override_platform(
                    is_cuda=True, is_hip=False, is_sail=False, is_sm100=False
                ),
                patch.dict("sys.modules", {"pynvml": fake_nvml}),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_initialized", return_value=False),
                patch("torch.cuda.device_count", return_value=len(caps)),
                patch("torch.cuda._get_nvml_device_index", side_effect=lambda i: i),
            ):
                build = lambda: self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend="fa4",
                    base_gpu_id=base_gpu_id,
                    tp_size=tp_size,
                    dp_size=dp_size,
                    gpu_id_step=gpu_id_step,
                )
                if allowed:
                    args = build()
                    self.assertEqual(self._resolved(args, "attention_backend"), "fa4")
                else:
                    with self.assertRaisesRegex(ValueError, "Hopper"):
                        build()
        for caps, allowed in (
            ((80, 90), False),
            ((90, 80), True),
        ):
            with (
                self.subTest(initialized_singleton_caps=caps),
                override_platform(
                    is_cuda=True, is_hip=False, is_sail=False, is_sm100=False
                ),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_initialized", return_value=True),
                patch(
                    "torch.cuda.get_device_capability",
                    side_effect=lambda dev=None, c=caps: (
                        c[1 if dev is None else dev] // 10,
                        c[1 if dev is None else dev] % 10,
                    ),
                ),
            ):
                build_singleton = lambda: self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend="fa4",
                )
                if allowed:
                    args = build_singleton()
                    self.assertEqual(self._resolved(args, "attention_backend"), "fa4")
                else:
                    with self.assertRaisesRegex(ValueError, "Hopper"):
                        build_singleton()
        from sglang.srt.utils.device import get_device_capability, get_device_sm

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_initialized", return_value=True),
            patch(
                "torch.cuda.get_device_capability",
                side_effect=lambda dev=None: (12, 0) if dev in (None, 1) else (9, 0),
            ),
        ):
            self.assertEqual(get_device_sm(), 120)
            self.assertEqual(get_device_sm(0), 90)
            self.assertEqual(get_device_sm(1), 120)
            self.assertEqual(get_device_capability(), (12, 0))
            self.assertEqual(get_device_capability(0), (9, 0))
            self.assertEqual(get_device_capability(1), (12, 0))
        from sglang.srt.dllm.algorithm.nemotron_fast_diffuser import (
            NemotronFastDiffuser,
        )
        from sglang.srt.managers.tp_worker import TpModelWorker

        for driver_caps, worker_gpu, dev_count, worker_caps, allowed in (
            ((80, 90), 1, 2, (80, 90), True),
            ((90, 80), 1, 2, (90, 80), False),
            ((90, 80), 0, 2, (90, 80), True),
            ((80, 90), 1, 1, (90,), True),
            ((90, 80), 1, 1, (80,), False),
        ):
            ray_args = None
            with (
                self.subTest(
                    ray_driver_caps=driver_caps,
                    worker_gpu=worker_gpu,
                    dev_count=dev_count,
                ),
                override_platform(
                    is_cuda=True, is_hip=False, is_sail=False, is_sm100=False
                ),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_initialized", return_value=True),
                patch(
                    "torch.cuda.get_device_capability",
                    side_effect=lambda dev=None, c=driver_caps: (
                        c[0 if dev is None else dev] // 10,
                        c[0 if dev is None else dev] % 10,
                    ),
                ),
            ):
                ray_args = self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend="fa4",
                    use_ray=True,
                )
                self.assertEqual(self._resolved(ray_args, "attention_backend"), "fa4")
            if ray_args is None:
                continue
            with (
                self.subTest(
                    ray_worker_gpu=worker_gpu,
                    worker_caps=worker_caps,
                    allowed=allowed,
                ),
                override_platform(
                    is_cuda=True, is_hip=False, is_sail=False, is_sm100=False
                ),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_initialized", return_value=True),
                patch("torch.cuda.device_count", return_value=dev_count),
                patch(
                    "torch.cuda.get_device_capability",
                    side_effect=lambda dev=None, c=worker_caps: (
                        c[0 if dev is None else dev] // 10,
                        c[0 if dev is None else dev] % 10,
                    ),
                ),
            ):
                if allowed:
                    NemotronFastDiffuser.validate_worker_device(ray_args, worker_gpu)
                else:
                    with self.assertRaisesRegex(ValueError, "Hopper"):
                        NemotronFastDiffuser.validate_worker_device(
                            ray_args, worker_gpu
                        )
                    runner_called = []

                    def _fail_if_runner_reached():
                        runner_called.append(True)
                        raise RuntimeError("reached_model_runner")

                    with (
                        patch(
                            "sglang.srt.managers.tp_worker.get_exec",
                            return_value=SimpleNamespace(
                                dllm=SimpleNamespace(
                                    dllm_algorithm="NemotronFastDiffuser"
                                )
                            ),
                        ),
                        patch.object(TpModelWorker, "_init_model_config"),
                        patch.object(
                            TpModelWorker,
                            "_init_model_runner",
                            side_effect=_fail_if_runner_reached,
                        ),
                        self.assertRaisesRegex(ValueError, "Hopper"),
                    ):
                        TpModelWorker(ray_args, gpu_id=worker_gpu, nccl_port=0)
                    self.assertEqual(runner_called, [])
        for req_backend, req_prefill, expected_backend, expected_prefill in (
            (None, None, "flashinfer", None),
            (None, "fa4", "flashinfer", "fa4"),
            ("flashinfer", None, "flashinfer", None),
            ("fa4", None, "fa4", None),
        ):
            cpu_ray_args = None
            with (
                self.subTest(
                    cpu_ray_driver_backend=req_backend,
                    cpu_ray_driver_prefill=req_prefill,
                ),
                override_platform(
                    is_cuda=False, is_hip=False, is_sail=False, is_sm100=False
                ),
            ):
                cpu_ray_args = self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend=req_backend,
                    prefill_attention_backend=req_prefill,
                    device="cuda",
                    use_ray=True,
                )
                self.assertEqual(
                    self._resolved(cpu_ray_args, "attention_backend"),
                    expected_backend,
                )
                self.assertEqual(
                    self._resolved(cpu_ray_args, "prefill_attention_backend"),
                    expected_prefill,
                )
            if cpu_ray_args is None:
                continue
            for bad_facts in (
                {"is_cuda": False, "is_hip": False, "is_sail": False},
                {"is_cuda": False, "is_hip": True, "is_sail": False},
                {"is_cuda": True, "is_hip": False, "is_sail": True},
            ):
                with (
                    self.subTest(
                        worker_non_cuda=bad_facts,
                        worker_backend=expected_backend,
                    ),
                    override_platform(**bad_facts),
                    self.assertRaisesRegex(ValueError, "NVIDIA CUDA"),
                ):
                    NemotronFastDiffuser.validate_worker_device(cpu_ray_args, 0)
        for bad_driver in (
            {"is_cuda": False, "is_hip": False, "is_sail": False, "use_ray": False},
            {"is_cuda": False, "is_hip": True, "is_sail": False, "use_ray": True},
            {"is_cuda": True, "is_hip": False, "is_sail": True, "use_ray": True},
        ):
            with (
                self.subTest(bad_ray_driver=bad_driver),
                override_platform(
                    is_cuda=bad_driver["is_cuda"],
                    is_hip=bad_driver["is_hip"],
                    is_sail=bad_driver["is_sail"],
                ),
                self.assertRaisesRegex(ValueError, "NVIDIA CUDA"),
            ):
                self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    device="cuda",
                    use_ray=bad_driver["use_ray"],
                )
        import importlib.util
        import json
        import sys
        import tempfile
        import types

        from sglang.srt.entrypoints.engine import Engine

        ray_stubs = {}
        if importlib.util.find_spec("ray") is None:
            fake_ray = types.ModuleType("ray")
            fake_ray.remote = lambda obj: obj
            fake_util = types.ModuleType("ray.util")
            fake_pg = types.ModuleType("ray.util.placement_group")
            fake_pg.PlacementGroup = object
            fake_sched = types.ModuleType("ray.util.scheduling_strategies")
            fake_sched.PlacementGroupSchedulingStrategy = object
            ray_stubs = {
                "ray": fake_ray,
                "ray.util": fake_util,
                "ray.util.placement_group": fake_pg,
                "ray.util.scheduling_strategies": fake_sched,
            }

        with tempfile.TemporaryDirectory() as tmp_model_dir:
            with open(f"{tmp_model_dir}/config.json", "w") as f:
                json.dump(
                    {
                        "architectures": ["NemotronLabsDiffusionModel"],
                        "model_type": "nemotron_labs_diffusion",
                        "head_dim": 16,
                        "hidden_size": 32,
                        "num_attention_heads": 2,
                        "num_hidden_layers": 1,
                        "vocab_size": 128,
                    },
                    f,
                )
            captured_ray_args = []
            with (
                self.subTest(ray_engine_default_use_ray=True),
                patch.dict(sys.modules, ray_stubs),
                override_platform(
                    is_cuda=False, is_hip=False, is_sail=False, is_sm100=False
                ),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_initialized", return_value=True),
                patch("torch.cuda.get_device_capability", return_value=(8, 0)),
                patch.object(
                    Engine,
                    "__init__",
                    lambda _self, server_args: captured_ray_args.append(server_args),
                ),
            ):
                from sglang.srt.ray.engine import RayEngine

                RayEngine(
                    model_path=tmp_model_dir,
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend="fa4",
                    device="cuda",
                )
                RayEngine(
                    model_path=tmp_model_dir,
                    device="cuda",
                    nnodes=2,
                    pp_size=2,
                )
            if ray_stubs:
                for mod_name in list(sys.modules):
                    if mod_name == "sglang.srt.ray" or mod_name.startswith(
                        "sglang.srt.ray."
                    ):
                        sys.modules.pop(mod_name, None)
            self.assertEqual(len(captured_ray_args), 2)
            self.assertTrue(captured_ray_args[0].use_ray)
            self.assertEqual(
                self._resolved(captured_ray_args[0], "attention_backend"), "fa4"
            )
            self.assertFalse(captured_ray_args[1].use_ray)
        from sglang.srt.layers.attention.attention_registry import (
            create_flashattention_v4_backend,
        )

        # Stub the whole module; importing the real one loads sgl_kernel,
        # which fails on CPU-only runners.
        fake_fa_module = types.ModuleType(
            "sglang.srt.layers.attention.flashattention_backend"
        )
        fake_fa_module.FlashAttentionBackend = lambda runner, fa_impl_ver=None: (
            "fa",
            fa_impl_ver,
        )
        with (
            self.subTest(fa4_null_architectures=True),
            patch.dict(
                sys.modules,
                {"sglang.srt.layers.attention.flashattention_backend": fake_fa_module},
            ),
        ):
            runner = SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=None)
                )
            )
            self.assertEqual(create_flashattention_v4_backend(runner), ("fa", 4))

    def test_attention_backend_leaf_materializes_end_state(self):
        # The default-fill pass declares the platform-selected backend; the
        # leaf must equal the last declared value while the server_args field
        # stays pristine (dual-apply retired).
        sa = self._construct("LlamaForCausalLM", "llama")
        declared_values = [
            d["attention_backend"]
            for _s, d in sa._resolved_overrides
            if "attention_backend" in d
        ]
        self.assertTrue(declared_values)  # default fill declared
        self.assertEqual(
            self._resolved(sa, "attention_backend"), declared_values[-1]
        )  # materialized
        self.assertEqual(
            (self._publish(sa), self._leaf("attention_backend"))[1], declared_values[-1]
        )

    def test_a_pass_after_resolution_declares_without_writing(self):
        from sglang.srt.arg_groups.overrides import run_post_process_pass

        sa = self._construct("LlamaForCausalLM", "llama")
        raw_before = sa.attention_backend

        def _force_triton(view):
            return {"attention_backend": "triton"}

        run_post_process_pass(sa, _force_triton)

        self.assertEqual("triton", self._resolved(sa, "attention_backend"))
        self.assertEqual(
            (self._publish(sa), self._leaf("attention_backend"))[1], "triton"
        )
        self.assertEqual(
            raw_before,
            sa.attention_backend,
            "the pass wrote the field, so the record stopped answering with the "
            "operator's input",
        )

    def test_a_pass_that_declares_nothing_runs_on_the_published_record(self):
        """A validation slot has to survive a rebuild on the same record.

        `Engine.shutdown()` leaves the launch published, and `Engine(server_args=sa)`
        with the same instance calls `check_server_args()` again before
        republishing. `_hisparse_validation` reaches the pass runner from there
        and returns nothing, so refusing on identity alone would fail the
        second launch.
        """
        from sglang.srt.arg_groups.overrides import run_post_process_pass
        from sglang.srt.runtime_context import publish, reset_context

        sa = self._construct("LlamaForCausalLM", "llama")
        self.addCleanup(reset_context)
        publish(sa, role="scheduler")

        def _declares_nothing(view):
            return {}

        run_post_process_pass(sa, _declares_nothing)  # must not raise

        def _declares_something(view):
            return {"attention_backend": "triton"}

        with self.assertRaisesRegex(ValueError, r"on the published config"):
            run_post_process_pass(sa, _declares_something)

    def test_attention_backend_user_choice_declares_nothing_extra(self):
        sa = self._construct("LlamaForCausalLM", "llama", attention_backend="triton")
        self.assertEqual(self._resolved(sa, "attention_backend"), "triton")
        self.assertEqual(
            (self._publish(sa), self._leaf("attention_backend"))[1], "triton"
        )

    def test_mamba_radix_cache_resolution_reads_registry_specs(self):
        """A spec registered by config predicate (archs=[]) drives the leaves
        exactly like an arch-registered one, and the spec's
        `support_mamba_cache_extra_buffer` gates the extra_buffer strategy."""
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _mamba_radix_cache_resolution,
            supports_mamba_cache_extra_buffer,
        )
        from sglang.srt.configs import linear_attn_model_registry as registry

        class _PredicateConfig:
            def __init__(self, linear_attn):
                self.architectures = ["PredicateHybridForCausalLM"]
                self.linear_attn = linear_attn

        class _ArchConfig:
            architectures = ["ArchHybridForCausalLM"]

        def _view(hf, **kw):
            defaults = dict(
                disable_radix_cache=False,
                mamba_radix_cache_strategy="auto",
                disable_overlap_schedule=False,
                page_size=None,
                linear_attn_backend="triton",
                linear_attn_prefill_backend=None,
            )
            defaults.update(kw)
            return ResolvedView(
                SimpleNamespace(_model_config=SimpleNamespace(hf_config=hf), **defaults)
            )

        by_predicate = registry.LinearAttnModelSpec(
            config_class=_PredicateConfig,
            backend_class_name="pkg.mod.Backend",
            config_predicate=lambda cfg: cfg.linear_attn,
            support_mamba_cache_extra_buffer=True,
        )
        by_arch = registry.LinearAttnModelSpec(
            config_class=_ArchConfig,
            backend_class_name="pkg.mod.Backend",
            arch_names=["ArchHybridForCausalLM"],
        )
        with patch.object(registry, "_LINEAR_ATTN_MODEL_REGISTRY", []):
            registry.register_linear_attn_model(by_predicate)
            registry.register_linear_attn_model(by_arch)

            # predicate hit: the leaf is declared and the spec opts into
            # extra_buffer on the triton linear-attn backend only
            self.assertEqual(
                _mamba_radix_cache_resolution(_view(_PredicateConfig(True))),
                {
                    "uses_mamba_radix_cache": True,
                    "mamba_radix_cache_strategy": "extra_buffer",
                },
            )
            self.assertEqual(
                _mamba_radix_cache_resolution(
                    _view(_PredicateConfig(True), linear_attn_backend="fla")
                ),
                {
                    "uses_mamba_radix_cache": True,
                    "mamba_radix_cache_strategy": "no_buffer",
                    "disable_overlap_schedule": True,
                },
            )
            self.assertTrue(
                supports_mamba_cache_extra_buffer(
                    SimpleNamespace(linear_attn_backend="triton"),
                    _PredicateConfig(True),
                )
            )
            # predicate miss: not a hybrid model at all
            self.assertEqual(
                _mamba_radix_cache_resolution(_view(_PredicateConfig(False))), {}
            )
            self.assertFalse(
                supports_mamba_cache_extra_buffer(
                    SimpleNamespace(linear_attn_backend="triton"),
                    _PredicateConfig(False),
                )
            )
            # arch-registered spec without the opt-in: unchanged, no_buffer
            self.assertEqual(
                _mamba_radix_cache_resolution(_view(_ArchConfig())),
                {
                    "uses_mamba_radix_cache": True,
                    "mamba_radix_cache_strategy": "no_buffer",
                    "disable_overlap_schedule": True,
                },
            )
            self.assertFalse(
                supports_mamba_cache_extra_buffer(
                    SimpleNamespace(linear_attn_backend="triton"), _ArchConfig()
                )
            )
            # hard-coded archs do not need a spec
            self.assertEqual(
                _mamba_radix_cache_resolution(
                    _view(SimpleNamespace(architectures=["Qwen3NextForCausalLM"]))
                )["mamba_radix_cache_strategy"],
                "extra_buffer",
            )


class TestDeclarationValidation(CustomTestCase):
    def test_declarations_never_mutate_server_args(self):
        args = _FakeArgs()
        declarations = [("src", {"resolved_by_model": "dsv4", "also_resolved": 7})]
        validate_declarations(args, declarations)
        # validation is a pure whitelist check: the fields stay untouched
        self.assertEqual(args.resolved_by_model, _FakeArgs.resolved_by_model)
        self.assertEqual(args.also_resolved, _FakeArgs.also_resolved)

    def test_validation_rejects_unknown_fields(self):
        args = _FakeArgs()
        with self.assertRaises(ValueError):
            validate_declarations(args, [("src", {"nope": 1})])


class TestQwen3VLHopperServingOverrides(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(envs.SGLANG_VLM_CACHE_SIZE_MB.clear)
        self.addCleanup(envs.SGLANG_MM_FEATURE_CACHE_MB.clear)
        envs.SGLANG_VLM_CACHE_SIZE_MB.clear()
        envs.SGLANG_MM_FEATURE_CACHE_MB.clear()

    @staticmethod
    def _args(**overrides):
        from sglang.srt.server_args import ServerArgs

        values = {
            "mm_preprocess_cache_size_mb": None,
            "mm_feature_transport": None,
            "max_running_requests": 400,
            "radix_eviction_policy": "lru",
            "prefill_decode_interval": None,
            "attention_backend": None,
            "decode_attention_backend": None,
        }
        values.update(overrides)
        return ServerArgs(model_path="dummy", **values)

    @patch.object(
        qwen3_vl_module,
        "large_hopper_qwen3_vl_model_type",
        return_value="qwen3_vl",
    )
    def test_profiled_defaults_are_valid_model_overrides(self, _mock_model_type):
        server_args = self._args()
        updates = qwen3_vl_module._qwen3vl_hopper_serving_overrides(server_args, None)

        self.assertEqual(
            updates,
            {
                "mm_preprocess_cache_size_mb": 0,
                "mm_feature_transport": "cuda_ipc",
                "radix_eviction_policy": "priority",
                "prefill_decode_interval": 22,
                "decode_attention_backend": "flashinfer",
            },
        )
        validate_declarations(
            server_args,
            [("_qwen3vl_hopper_serving_overrides", updates)],
        )
        self.assertEqual(envs.SGLANG_VLM_CACHE_SIZE_MB.get(), 0)
        self.assertEqual(envs.SGLANG_MM_FEATURE_CACHE_MB.get(), 3 * 1024)


def _sm100_head_dim_model_config(head_dim, v_head_dim=None, *, swa_head_dim=None):
    v_head_dim = head_dim if v_head_dim is None else v_head_dim
    swa_head_dim = head_dim if swa_head_dim is None else swa_head_dim
    return SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        swa_head_dim=swa_head_dim,
        swa_v_head_dim=swa_head_dim,
        has_asymmetric_kv=head_dim != v_head_dim,
        has_attention_sinks=False,
    )


class TestSm100DefaultAttnBackendHeadDims(CustomTestCase):
    """SM100 default MHA backend leaves trtllm_mha when trtllm-gen has no kernel for the head dims."""

    def _default(self, model_config):
        server_args = SimpleNamespace(
            speculative_algorithm=None, speculative_eagle_topk=None
        )
        with override_platform(
            is_sail=False,
            is_hopper_with_cuda_12_3=False,
            is_sm100=True,
            is_hip=False,
            has_flashinfer=True,
        ):
            return base_module.get_default_attn_backend(
                server_args, use_mla_backend=False, model_config=model_config
            )

    def test_trtllm_gen_head_dims_keep_trtllm_mha(self):
        for head_dim in (64, 128, 256, 512):
            with self.subTest(head_dim=head_dim):
                self.assertEqual(
                    self._default(_sm100_head_dim_model_config(head_dim)), "trtllm_mha"
                )

    def test_other_head_dims_fall_back_to_fa4(self):
        cases = {
            "32 (bge-small, MiniLM)": 32,
            "80 (Phi-2; trtllm-gen has context but no decode kernels)": 80,
            "96 (Phi-3-mini)": 96,
            "112": 112,
        }
        for label, head_dim in cases.items():
            with self.subTest(label):
                self.assertEqual(
                    self._default(_sm100_head_dim_model_config(head_dim)), "fa4"
                )

    def test_head_dims_neither_serves_fall_back_to_triton(self):
        # fa4 on SM100 takes 8..128 in steps of 8 (plus 192/128 and 256/256).
        cases = {"above 128": 160, "not a multiple of 8": 76}
        for label, head_dim in cases.items():
            with self.subTest(label):
                self.assertEqual(
                    self._default(_sm100_head_dim_model_config(head_dim)), "triton"
                )

    def test_swa_layer_head_dims_are_checked_and_logged(self):
        with self.assertLogs(base_module.logger.name, level="INFO") as logs:
            backend = self._default(_sm100_head_dim_model_config(128, swa_head_dim=96))
        self.assertEqual(backend, "fa4")
        self.assertIn("(96, 96); using fa4", "\n".join(logs.output))

    def test_asymmetric_kv_still_uses_fa4(self):
        self.assertEqual(self._default(_sm100_head_dim_model_config(192, 128)), "fa4")


class TestNemotronDecisionStartup(CustomTestCase):
    def test_prefill_defaults_preserve_limits_and_other_architectures(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_decision import (
            apply_nemotron_decision_prefill_defaults,
        )
        from sglang.srt.server_args import ServerArgs

        for architecture, supplied, context, sidecar_limit, expected in (
            ("NemotronForDecision", None, 262144, 131072, 131072),
            ("NemotronForDecision", 65536, 262144, 131072, 65536),
            ("NemotronForDecision", None, 8192, 131072, 8192),
            ("NemotronForDecision", None, 262144, 4096, 4096),
            ("Ministral3ForCausalLM", None, 262144, 131072, 16384),
            ("Ministral3ForCausalLM", 4096, 262144, 131072, 4096),
        ):
            with self.subTest(
                architecture=architecture,
                supplied=supplied,
                context=context,
                sidecar_limit=sidecar_limit,
            ):
                args = ServerArgs(
                    model_path="dummy",
                    max_prefill_tokens=supplied,
                    chunked_prefill_size=2048,
                )
                args._model_config = SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=[architecture]),
                    context_len=context,
                    nemotron_decision_config={"max_input_tokens": sidecar_limit},
                )
                with patch(
                    "sglang.srt.arg_groups.model_overrides.nemotron_decision.get_device_memory_capacity",
                    return_value=80 * 1024,
                ):
                    apply_nemotron_decision_prefill_defaults(args, args._model_config)
                self.assertEqual(
                    resolution_result(args, "max_prefill_tokens"), expected
                )
                self.assertIs(args.max_prefill_tokens, supplied)
                self.assertEqual(
                    resolution_result(args, "chunked_prefill_size"),
                    -1 if architecture == "NemotronForDecision" else 2048,
                )

    def test_small_gpu_prefill_budget_preserves_explicit_settings(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_decision import (
            apply_nemotron_decision_prefill_defaults,
        )
        from sglang.srt.server_args import ServerArgs

        for memory, supplied, expected in (
            (48 * 1024, None, 16384),
            (60 * 1024 - 1, None, 16384),
            (60 * 1024, None, 131072),
            (None, None, 16384),
            (48 * 1024, 8192, 8192),
        ):
            with self.subTest(memory=memory, supplied=supplied):
                args = ServerArgs(model_path="dummy", max_prefill_tokens=supplied)
                config = SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=["NemotronForDecision"]),
                    context_len=262144,
                    nemotron_decision_config={"max_input_tokens": 131072},
                )
                with patch(
                    "sglang.srt.arg_groups.model_overrides.nemotron_decision.get_device_memory_capacity",
                    return_value=memory,
                ):
                    apply_nemotron_decision_prefill_defaults(args, config)
                self.assertEqual(
                    resolution_result(args, "max_prefill_tokens"), expected
                )

    def test_default_memory_budget_can_hold_a_full_read(self):
        import torch

        from sglang.srt.arg_groups.memory_hook import handle_gpu_memory_settings
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            CudaGraphConfig,
            PhaseConfig,
        )
        from sglang.srt.server_args import ServerArgs

        for memory_gib, architecture, supplied in (
            (48, "NemotronForDecision", None),
            (48, "NemotronForDecision", 32768),
            (64, "NemotronForDecision", None),
            (64, "Ministral3ForCausalLM", None),
        ):
            with self.subTest(
                memory_gib=memory_gib,
                architecture=architecture,
                supplied=supplied,
            ):
                args = ServerArgs(
                    model_path="dummy",
                    device="cuda",
                    max_prefill_tokens=supplied,
                    cuda_graph_config=CudaGraphConfig(
                        decode=PhaseConfig(backend=Backend.DISABLED, max_bs=1, bs=[1]),
                        prefill=PhaseConfig(
                            backend=Backend.BREAKABLE, max_bs=8192, bs=[8192]
                        ),
                    ),
                )
                args._model_config = SimpleNamespace(
                    hf_config=PretrainedConfig(
                        architectures=[architecture],
                        hidden_size=4096,
                        intermediate_size=14336,
                    ),
                    dtype=torch.bfloat16,
                    attention_arch=AttentionArch.MHA,
                    is_multimodal=False,
                    context_len=262144,
                    nemotron_decision_config={"max_input_tokens": 131072},
                )
                with patch(
                    "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                    return_value=memory_gib * 1024,
                ):
                    handle_gpu_memory_settings(args)
                fraction = resolution_result(args, "mem_fraction_static")
                if memory_gib < 60:
                    self.assertEqual(fraction, 0.851 if supplied == 32768 else 0.862)
                    self.assertEqual(
                        resolution_result(args, "max_prefill_tokens"),
                        supplied or 16384,
                    )
                elif architecture == "Ministral3ForCausalLM":
                    self.assertEqual(fraction, 0.803)
                else:
                    self.assertEqual(
                        resolution_result(args, "max_prefill_tokens"), 131072
                    )
                    # Published BF16 tensor storage and one 128K KV pool.
                    static_bytes = memory_gib * 1024**3 * fraction
                    self.assertGreater(static_bytes, 16979144720 + 17 * 1024**3)
                    # Measured eager activations need about 15 GiB before overhead.
                    self.assertGreater(
                        memory_gib * 1024**3 - static_bytes, 20 * 1024**3
                    )

    def test_explicit_memory_fraction_limits_only_default_prefill(self):
        from pathlib import Path

        from transformers import Ministral3Config

        from sglang.srt.server_args import ServerArgs

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_config = dict(
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=64,
                max_position_embeddings=262144,
                is_causal=False,
                sliding_window=None,
                mask_token_id=100,
                dtype="bfloat16",
            )
            Ministral3Config(
                architectures=["NemotronForDecision"], **base_config
            ).save_pretrained(root)
            (root / "decision.json").write_text(
                json.dumps(
                    dict(
                        labels={
                            kind: ["A", "B"] for kind in ("choice", "score", "noul")
                        },
                        max_questions=512,
                        max_input_tokens=131072,
                        max_candidates_per_read=2,
                    )
                )
            )
            (root / "decision_template.jinja").write_text(
                "{{ decision_content }}<SPECIAL_100>"
            )
            for fraction, supplied, expected in (
                (None, None, 131072),
                (0.88, None, 16384),
                (0.88, 8192, 8192),
                (0.88, 131072, 131072),
            ):
                with (
                    self.subTest(fraction=fraction, supplied=supplied),
                    override_platform(
                        is_cuda=True,
                        is_hip=False,
                        is_sm90=True,
                        is_hopper_with_cuda_12_3=True,
                    ),
                    patch(
                        "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                        return_value=80 * 1024,
                    ),
                    patch(
                        "sglang.srt.arg_groups.model_overrides.nemotron_decision.get_device_memory_capacity",
                        return_value=80 * 1024,
                    ),
                ):
                    args = ServerArgs(
                        model_path=directory,
                        device="cuda",
                        mem_fraction_static=fraction,
                        max_prefill_tokens=supplied,
                    )
                    args.resolve_once()
                    if fraction is not None:
                        self.assertEqual(
                            resolution_result(args, "mem_fraction_static"), fraction
                        )
                    self.assertEqual(
                        resolution_result(args, "max_prefill_tokens"), expected
                    )
                    self.assertEqual(
                        resolution_result(args, "chunked_prefill_size"), -1
                    )
                    self.assertEqual(
                        sum(
                            source == "nemotron_decision_prefill_defaults"
                            for source, _ in args._resolved_overrides
                        ),
                        1,
                    )

            fallback_root = root / "fallback"
            fallback_root.mkdir()
            shutil.copy(root / "decision.json", fallback_root / "decision.json")
            shutil.copy(
                root / "decision_template.jinja",
                fallback_root / "decision_template.jinja",
            )
            Ministral3Config(
                architectures=["UnregisteredDecisionWrapper", "NemotronForDecision"],
                **{**base_config, "is_causal": True},
            ).save_pretrained(fallback_root)
            with (
                override_platform(
                    is_cuda=True,
                    is_hip=False,
                    is_sm90=True,
                    is_hopper_with_cuda_12_3=True,
                ),
                patch(
                    "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                    return_value=80 * 1024,
                ),
                self.assertRaisesRegex(ValueError, "bidirectional attention"),
            ):
                ServerArgs(model_path=str(fallback_root), device="cuda").resolve_once()

    def test_rocm_is_rejected_before_causal_attention_can_run(self):
        config = SimpleNamespace(is_causal=False, sliding_window=None)
        args = SimpleNamespace(
            dllm_algorithm=None,
            speculative_algorithm=None,
            enable_prefill_cp=False,
            attn_cp_size=1,
            dcp_size=1,
        )
        for is_hip in (False, True):
            with patch(
                "sglang.srt.arg_groups.model_overrides.nemotron_decision.get_platform",
                return_value=SimpleNamespace(is_hip=is_hip),
            ):
                if is_hip:
                    with self.assertRaisesRegex(ValueError, "not supported on ROCm"):
                        collect_model_override_declarations(
                            "NemotronForDecision", args, config
                        )
                else:
                    self.assertEqual(
                        collect_model_override_declarations(
                            "NemotronForDecision", args, config
                        ),
                        [],
                    )
                self.assertEqual(
                    collect_model_override_declarations(
                        "Ministral3ForCausalLM", args, config
                    ),
                    [],
                )

    def test_registered_guard_rejects_packing_without_implementation(self):
        config = SimpleNamespace(
            is_causal=False,
            sliding_window=None,
            state_end_token_id=101,
            decision_attention_layout="state_sees_own_question",
        )
        args = SimpleNamespace(
            dllm_algorithm=None,
            speculative_algorithm=None,
            enable_prefill_cp=False,
            attn_cp_size=1,
            dcp_size=1,
        )
        self.assertEqual(
            collect_model_override_declarations("NemotronForDecision", args, config), []
        )
        config.decision_attention_layout = "state_sees_no_questions"
        with self.assertRaisesRegex(
            ValueError, "requires shared-state packing support"
        ):
            collect_model_override_declarations("NemotronForDecision", args, config)
        self.assertEqual(
            collect_model_override_declarations("Ministral3ForCausalLM", args, config),
            [],
        )

    def test_registered_guard_rejects_generation_modes(self):
        config = SimpleNamespace(is_causal=False, sliding_window=None)
        args = SimpleNamespace(
            dllm_algorithm=None,
            speculative_algorithm=None,
            enable_prefill_cp=False,
            attn_cp_size=1,
            dcp_size=1,
        )
        self.assertEqual(
            collect_model_override_declarations("NemotronForDecision", args, config), []
        )
        for field, value in (
            ("dllm_algorithm", "LowConfidence"),
            ("speculative_algorithm", "EAGLE"),
        ):
            with self.subTest(field=field):
                invalid = SimpleNamespace(**{**vars(args), field: value})
                with self.assertRaisesRegex(ValueError, "one bidirectional read"):
                    collect_model_override_declarations(
                        "NemotronForDecision", invalid, config
                    )
                self.assertEqual(
                    collect_model_override_declarations(
                        "Ministral3ForCausalLM", invalid, config
                    ),
                    [],
                )

    def test_registered_guard_rejects_context_and_decode_context_parallelism(self):
        config = SimpleNamespace(is_causal=False, sliding_window=None)
        base = dict(
            dllm_algorithm=None,
            speculative_algorithm=None,
            tp_size=1,
            enable_prefill_cp=False,
            attn_cp_size=1,
            dcp_size=1,
        )
        with override_platform(is_cuda=True, is_hip=False):
            for overrides in (
                dict(enable_prefill_cp=False, attn_cp_size=1, dcp_size=1),
                dict(enable_prefill_cp=True, attn_cp_size=1, dcp_size=1),
                dict(tp_size=2, enable_prefill_cp=False, attn_cp_size=1, dcp_size=1),
            ):
                with self.subTest(allowed=overrides):
                    allowed = SimpleNamespace(**{**base, **overrides})
                    self.assertEqual(
                        collect_model_override_declarations(
                            "NemotronForDecision", allowed, config
                        ),
                        [],
                    )
            for overrides in (
                dict(tp_size=2, enable_prefill_cp=True, attn_cp_size=2, dcp_size=1),
                dict(tp_size=2, enable_prefill_cp=False, attn_cp_size=2, dcp_size=1),
                dict(tp_size=2, enable_prefill_cp=False, attn_cp_size=1, dcp_size=2),
            ):
                with self.subTest(rejected=overrides):
                    invalid = SimpleNamespace(**{**base, **overrides})
                    with self.assertRaisesRegex(
                        ValueError, "context parallelism or decode context parallelism"
                    ):
                        collect_model_override_declarations(
                            "NemotronForDecision", invalid, config
                        )
                    self.assertEqual(
                        collect_model_override_declarations(
                            "Ministral3ForCausalLM", invalid, config
                        ),
                        [],
                    )

    def test_resolve_once_rejects_context_and_decode_context_parallelism(self):
        from pathlib import Path

        from transformers import Ministral3Config

        from sglang.srt.arg_groups.overrides import declare_resolution
        from sglang.srt.layers.cp.base import is_cp_enabled
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            CudaGraphConfig,
            PhaseConfig,
        )
        from sglang.srt.server_args import ServerArgs

        self.addCleanup(reset_context)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Ministral3Config(
                architectures=["NemotronForDecision"],
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                max_position_embeddings=262144,
                is_causal=False,
                sliding_window=None,
                mask_token_id=100,
                dtype="bfloat16",
            ).save_pretrained(root)
            (root / "decision.json").write_text(
                json.dumps(
                    dict(
                        labels={
                            kind: ["A", "B"] for kind in ("choice", "score", "noul")
                        },
                        max_questions=512,
                        max_input_tokens=131072,
                        max_candidates_per_read=2,
                    )
                )
            )
            (root / "decision_template.jinja").write_text(
                "{{ decision_content }}<SPECIAL_100>"
            )

            def _make_args(**options):
                return ServerArgs(
                    model_path=directory,
                    device="cuda",
                    mem_fraction_static=0.5,
                    attention_backend="fa3",
                    cuda_graph_config=CudaGraphConfig(
                        decode=PhaseConfig(backend=Backend.DISABLED),
                        prefill=PhaseConfig(backend=Backend.DISABLED),
                    ),
                    **options,
                )

            platform = dict(
                is_cuda=True,
                is_hip=False,
                is_sm90=True,
                is_hopper_with_cuda_12_3=True,
            )

            rejected_cases = (
                (
                    "active_prefill_cp",
                    dict(
                        tp_size=2,
                        attn_cp_size=2,
                        enable_prefill_cp=True,
                        cp_strategy="zigzag",
                    ),
                    None,
                ),
                (
                    "inactive_attn_cp",
                    dict(tp_size=2, attn_cp_size=2, enable_prefill_cp=False),
                    None,
                ),
                (
                    "standalone_dcp",
                    dict(tp_size=2, dcp_size=2, enable_prefill_cp=False),
                    None,
                ),
                (
                    "declared_attn_cp",
                    dict(tp_size=2, attn_cp_size=1, enable_prefill_cp=False),
                    dict(attn_cp_size=2),
                ),
                (
                    "declared_dcp",
                    dict(tp_size=2, dcp_size=1, enable_prefill_cp=False),
                    dict(dcp_size=2),
                ),
            )
            for name, options, declared in rejected_cases:
                with self.subTest(rejected=name), override_platform(**platform):
                    reset_context()
                    args = _make_args(**options)
                    if declared is not None:
                        declare_resolution(args, "test_launcher", **declared)
                    with self.assertRaisesRegex(
                        ValueError, "context parallelism or decode context parallelism"
                    ):
                        args.resolve_once()

            accepted_cases = (
                ("tp2", dict(tp_size=2, dcp_size=1, attn_cp_size=1)),
                ("tp2_pp2", dict(tp_size=2, pp_size=2, dcp_size=1, attn_cp_size=1)),
                (
                    "prefill_cp_size1",
                    dict(
                        enable_prefill_cp=True,
                        attn_cp_size=1,
                        dcp_size=1,
                        cp_strategy="zigzag",
                    ),
                ),
            )
            for name, options in accepted_cases:
                with self.subTest(accepted=name), override_platform(**platform):
                    reset_context()
                    args = _make_args(**options)
                    args.resolve_once()
                    self.assertEqual(
                        resolution_result(args, "chunked_prefill_size"), -1
                    )
                    self.assertTrue(resolution_result(args, "disable_radix_cache"))
                    self.assertFalse(is_cp_enabled())


class TestNemotron35RerankerPlatformOverride(CustomTestCase):
    def test_rocm_guard_is_registered_and_scoped_to_the_supported_layout(self):
        """Reject ROCm instead of silently returning causal reranker scores."""
        from transformers import Mistral3Config

        config = Mistral3Config(
            architectures=["Mistral3ForSequenceClassification"],
            text_config={
                "model_type": "ministral3",
                "is_causal": False,
                "pooling": "avg",
            },
            vision_config={"model_type": "pixtral"},
            is_causal=False,
            pooling="avg",
            num_labels=1,
        )
        args = SimpleNamespace()
        architecture = "Mistral3ForSequenceClassification"
        with override_platform(is_cuda=True, is_hip=False):
            self.assertEqual(
                collect_model_override_declarations(architecture, args, config), []
            )
        with override_platform(is_cuda=False, is_hip=True):
            with self.assertRaisesRegex(ValueError, "not supported on ROCm"):
                collect_model_override_declarations(architecture, args, config)
            config.pooling = "last"
            self.assertEqual(
                collect_model_override_declarations(architecture, args, config), []
            )


class TestDefaultAttentionBackendOnXpu(CustomTestCase):
    """XPU MHA defaults to intel_xpu only where the kernels serve the config.

    The MHA chain had no is_xpu branch, so an XPU server that named no backend
    fell through to triton and every accuracy run omitting --attention-backend
    measured triton on Intel hardware. Defaulting to intel_xpu unconditionally
    then crashed on configs triton serves, so each case below pins one kernel
    limit that must keep the default on triton.
    """

    # Unnamed facts fall through to the real device, so every case pins the
    # whole chain ahead of the is_xpu branch.
    XPU = dict(
        is_sail=False,
        is_hopper_with_cuda_12_3=False,
        is_sm100=False,
        is_hip=False,
        is_mlu=False,
        is_xpu=True,
        has_flashinfer=False,
    )

    @staticmethod
    def _model_config(
        head_dim=128,
        v_head_dim=None,
        *,
        q_heads=32,
        per_layer_q_heads=None,
        kv_heads=8,
        swa_q_heads=None,
        swa_kv_heads=None,
        sinks=False,
        dtype=torch.bfloat16,
        hf_quant_config=None,
        compression_config=None,
        text_config=None,
        attn_temperature_len=None,
        attn_logit_softcapping=None,
        architecture="LlamaForCausalLM",
        is_multimodal=False,
        model_path="sglang-test/not-a-real-repo",
    ):
        v_head_dim = head_dim if v_head_dim is None else v_head_dim
        # resolve_checkpoint_quant_spec reads the HF config itself, and only sees
        # a key that is actually absent as absent, so unset keys stay off.
        hf_config_fields = {"architectures": [architecture]}
        for key, value in (
            ("quantization_config", hf_quant_config),
            ("compression_config", compression_config),
            ("text_config", text_config),
            ("attn_temperature_len", attn_temperature_len),
            ("attn_logit_softcapping", attn_logit_softcapping),
            ("swa_num_attention_heads", swa_q_heads),
        ):
            if value is not None:
                hf_config_fields[key] = value
        hf_config = PretrainedConfig(**hf_config_fields)
        total_q_heads = max(per_layer_q_heads) if per_layer_q_heads else q_heads
        return SimpleNamespace(
            hf_config=hf_config,
            # Non-multimodal checkpoints share one config object, as ModelConfig
            # does; the SWA Q-head count is read off this one.
            hf_text_config=hf_config,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            swa_head_dim=head_dim,
            swa_v_head_dim=v_head_dim,
            has_asymmetric_kv=head_dim != v_head_dim,
            has_attention_sinks=sinks,
            is_multimodal=is_multimodal,
            dtype=dtype,
            hf_quant_config={} if hf_quant_config is None else hf_quant_config,
            # The standalone-hf_quant_config.json probe reads these; the default
            # is a repo id that is neither a local path nor in the HF cache.
            model_path=model_path,
            revision=None,
            # Sharding math as ModelConfig does it, so a guard reading the wrong
            # parallel width lands on a different head count.
            get_num_attention_heads=lambda tp: max(1, q_heads // tp),
            get_max_num_attention_heads=lambda: total_q_heads,
            get_num_kv_heads=lambda tp: max(1, kv_heads // tp),
            # get_swa_num_kv_heads falls back to the full count when the
            # checkpoint declares no swa_num_key_value_heads.
            get_swa_num_kv_heads=lambda tp: max(
                1, (kv_heads if swa_kv_heads is None else swa_kv_heads) // tp
            ),
        )

    @staticmethod
    def _graph_config(decode=Backend.DISABLED, prefill=Backend.DISABLED):
        return CudaGraphConfig(
            decode=PhaseConfig(backend=decode), prefill=PhaseConfig(backend=prefill)
        )

    def _default(
        self,
        *,
        use_mla=False,
        spec_algorithm=None,
        kv_cache_dtype="auto",
        page_size=None,
        uses_mamba_radix_cache=False,
        mamba_radix_cache_strategy="auto",
        tp_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        cuda_graph_config=None,
        enable_unified_memory=False,
        enable_page_major_kv_layout=False,
        model_config=None,
        **facts,
    ):
        server_args = SimpleNamespace(
            speculative_algorithm=spec_algorithm,
            speculative_eagle_topk=None,
            kv_cache_dtype=kv_cache_dtype,
            tp_size=tp_size,
            attn_dp_size=attn_dp_size,
            attn_cp_size=attn_cp_size,
            page_size=page_size,
            uses_mamba_radix_cache=uses_mamba_radix_cache,
            mamba_radix_cache_strategy=mamba_radix_cache_strategy,
            enable_unified_memory=enable_unified_memory,
            enable_page_major_kv_layout=enable_page_major_kv_layout,
            # XPU keeps both phases off unless asked; handle_xpu_backends has
            # resolved them by the time this pass runs.
            cuda_graph_config=(
                self._graph_config() if cuda_graph_config is None else cuda_graph_config
            ),
        )
        with override_platform(**{**self.XPU, **facts}):
            return base_module.get_default_attn_backend(
                server_args,
                use_mla_backend=use_mla,
                model_config=model_config or self._model_config(),
            )

    def test_xpu_mha_selects_intel_xpu(self):
        self.assertEqual(self._default(), "intel_xpu")

    def test_xpu_mla_keeps_triton(self):
        # sgl_kernel's mla_decode has no page_size 1 path.
        self.assertEqual(self._default(use_mla=True), "triton")

    def test_xpu_spec_decode_keeps_triton(self):
        # intel_xpu moves page_size to 128, which eagle topk > 1 rejects, and
        # topk is only resolved after this pass.
        self.assertEqual(self._default(spec_algorithm="EAGLE"), "triton")

    def test_quantized_kv_cache_keeps_triton(self):
        # forward_extend hardcodes k_descale/v_descale to None, so the kernel
        # raises "fp8 KV cache prefill requires k_descale and v_descale".
        for dtype in ("fp8_e4m3", "fp8_e5m2", "mxfp8", "nvfp4", "int8"):
            with self.subTest(dtype):
                self.assertEqual(self._default(kv_cache_dtype=dtype), "triton")

    def test_checkpoint_fp8_kv_cache_under_auto_keeps_triton(self):
        # --kv-cache-dtype auto still resolves to an fp8 pool when the
        # checkpoint asks for one, which configure_kv_cache_dtype reads off
        # kv_cache_quant_algo (or a compressed-tensors kv_cache_scheme).
        quant_configs = {
            "modelopt flat": {"quant_method": "modelopt", "kv_cache_quant_algo": "FP8"},
            "modelopt lowercase": {"kv_cache_quant_algo": "fp8"},
            "modelopt nested": {"quantization": {"kv_cache_quant_algo": "FP8"}},
            "compressed-tensors scheme": {
                "kv_cache_scheme": {
                    "type": "float",
                    "num_bits": 8,
                    "strategy": "tensor",
                }
            },
        }
        for name, hf_quant_config in quant_configs.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(
                        model_config=self._model_config(hf_quant_config=hf_quant_config)
                    ),
                    "triton",
                )

    def test_standalone_hf_quant_config_fp8_kv_keeps_triton(self):
        # ModelConfig reads hf_quant_config.json and keeps only the quant
        # method, so a checkpoint declaring FP8 KV nowhere else leaves
        # hf_quant_config empty while get_quant_config still resolves an fp8
        # pool from that file at load time.
        cases = {
            "nested quantization block": {
                "producer": {"name": "modelopt"},
                "quantization": {"quant_algo": "FP8", "kv_cache_quant_algo": "FP8"},
            },
            "flat": {"quant_algo": "FP8", "kv_cache_quant_algo": "FP8"},
        }
        for name, payload in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as model_dir:
                with open(os.path.join(model_dir, "hf_quant_config.json"), "w") as f:
                    json.dump(payload, f)
                self.assertEqual(
                    self._default(
                        model_config=self._model_config(model_path=model_dir)
                    ),
                    "triton",
                )
        # The same directory without the file stays eligible, so the probe is
        # reading the file rather than rejecting every local path.
        with tempfile.TemporaryDirectory() as model_dir:
            self.assertEqual(
                self._default(model_config=self._model_config(model_path=model_dir)),
                "intel_xpu",
            )
        # Weight-only FP8 in that file leaves the KV pool alone.
        with tempfile.TemporaryDirectory() as model_dir:
            with open(os.path.join(model_dir, "hf_quant_config.json"), "w") as f:
                json.dump({"quantization": {"quant_algo": "FP8"}}, f)
            self.assertEqual(
                self._default(model_config=self._model_config(model_path=model_dir)),
                "intel_xpu",
            )

    def test_unquantized_kv_cache_under_auto_stays_eligible(self):
        # Weight-only quantization leaves the KV pool in the compute dtype.
        for name, hf_quant_config in {
            "no quant config": {},
            "weight-only fp8": {"quant_method": "fp8"},
            "kv_cache_quant_algo auto": {"kv_cache_quant_algo": "auto"},
        }.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(
                        model_config=self._model_config(hf_quant_config=hf_quant_config)
                    ),
                    "intel_xpu",
                )

    def test_bf16_kv_cache_matching_model_dtype_stays_eligible(self):
        # An explicit bf16 pool on a bf16 model is the compute dtype, so the
        # decode cast is a no-op and layer.k_scale stays None.
        self.assertEqual(
            self._default(
                kv_cache_dtype="bf16",
                model_config=self._model_config(dtype=torch.bfloat16),
            ),
            "intel_xpu",
        )
        self.assertEqual(
            self._default(
                kv_cache_dtype="bfloat16",
                model_config=self._model_config(dtype=torch.bfloat16),
            ),
            "intel_xpu",
        )
        # A bf16 pool under a fp16 model is a real dtype conversion.
        self.assertEqual(
            self._default(
                kv_cache_dtype="bf16",
                model_config=self._model_config(dtype=torch.float16),
            ),
            "triton",
        )

    def test_paged_head_dim_set_matches_the_kernel_dispatch(self):
        # Copied from sgl-kernel-xpu v0.6.0: FMHA_PREFILL_PAGED_HEAD_DIMS in
        # src/FMHAPrefillXe20.cmake and FMHA_DECODE_PAGED_HEAD_DIMS in
        # src/FMHADecodeXe20.cmake generate this set, and the paged-prefill
        # TORCH_CHECK in src/sycl/flash_attentionXe20.cpp repeats it.
        self.assertEqual(
            base_module._INTEL_XPU_PAGED_ATTENTION_HEAD_SIZES,
            (64, 80, 96, 128, 192, 256, 512),
        )

    def test_head_dim_outside_the_kernel_set_keeps_triton(self):
        for head_dim in base_module._INTEL_XPU_PAGED_ATTENTION_HEAD_SIZES:
            with self.subTest(f"served {head_dim}"):
                self.assertEqual(
                    self._default(model_config=self._model_config(head_dim)),
                    "intel_xpu",
                )
        # The paged-prefill dispatch raises "Unsupported head size" for these.
        for head_dim in (32, 112, 160):
            with self.subTest(f"unserved {head_dim}"):
                self.assertEqual(
                    self._default(model_config=self._model_config(head_dim)), "triton"
                )

    def test_wide_gqa_keeps_triton(self):
        # The decode dispatch accepts q_group_size 1..16.
        limit = base_module._INTEL_XPU_MAX_Q_GROUP_SIZE
        self.assertEqual(
            self._default(model_config=self._model_config(q_heads=limit, kv_heads=1)),
            "intel_xpu",
        )
        self.assertEqual(
            self._default(
                model_config=self._model_config(q_heads=limit * 2, kv_heads=1)
            ),
            "triton",
        )

    def test_asymmetric_kv_keeps_triton(self):
        # SplitDecodeKernelRunner::initialize sizes V/O from params.d, not
        # params.dv, so (192, 128) writes out of bounds instead of raising.
        self.assertEqual(
            self._default(model_config=self._model_config(192, 128)), "triton"
        )

    def test_attention_sinks_outside_head_dim_64_keep_triton(self):
        # The generated decode kernels assert head_size == 64 for sinks.
        self.assertEqual(
            self._default(model_config=self._model_config(64, sinks=True)), "intel_xpu"
        )
        for head_dim in (128, 256):
            with self.subTest(head_dim):
                self.assertEqual(
                    self._default(
                        model_config=self._model_config(head_dim, sinks=True)
                    ),
                    "triton",
                )

    def test_hybrid_mamba_no_buffer_keeps_triton(self):
        # no_buffer resolves before this pass and makes
        # _intel_xpu_page_constraint force page_size 1, which the XPU graph
        # path rejects; extra_buffer pages normally and stays eligible.
        self.assertEqual(
            self._default(
                uses_mamba_radix_cache=True, mamba_radix_cache_strategy="no_buffer"
            ),
            "triton",
        )
        self.assertEqual(
            self._default(
                uses_mamba_radix_cache=True, mamba_radix_cache_strategy="extra_buffer"
            ),
            "intel_xpu",
        )
        # An explicit page size is never rewritten to 1, so it stays eligible.
        self.assertEqual(
            self._default(
                page_size=128,
                uses_mamba_radix_cache=True,
                mamba_radix_cache_strategy="no_buffer",
            ),
            "intel_xpu",
        )

    def test_compressed_tensors_fp8_kv_under_auto_keeps_triton(self):
        # resolve_checkpoint_quant_spec also reads compression_config and a
        # multimodal text_config, so FP8 KV declared in either still reaches
        # configure_kv_cache_dtype and prefill raises "fp8 KV cache requires
        # k_descale and v_descale".
        kv_cache_scheme = {
            "type": "float",
            "num_bits": 8,
            "strategy": "tensor",
            "symmetric": True,
            "dynamic": False,
        }
        refused = {
            "compression_config": dict(
                compression_config={
                    "quant_method": "compressed-tensors",
                    "format": "naive-quantized",
                    "kv_cache_scheme": kv_cache_scheme,
                }
            ),
            "text_config.quantization_config": dict(
                text_config={
                    "quantization_config": {
                        "quant_method": "compressed-tensors",
                        "kv_cache_scheme": kv_cache_scheme,
                    }
                }
            ),
        }
        for name, fields in refused.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(model_config=self._model_config(**fields)), "triton"
                )
        # Weight-only compressed-tensors declares no kv_cache_scheme, so
        # configure_kv_cache_dtype leaves the pool in the compute dtype.
        self.assertEqual(
            self._default(
                model_config=self._model_config(
                    compression_config={
                        "quant_method": "compressed-tensors",
                        "format": "naive-quantized",
                        "config_groups": {
                            "group_0": {
                                "weights": {"type": "int", "num_bits": 8},
                                "targets": ["Linear"],
                            }
                        },
                    }
                )
            ),
            "intel_xpu",
        )

    def test_explicit_page_size_1_with_graph_capture_keeps_triton(self):
        # _check_page_size_1_graph_compat raises at startup unless every phase
        # has graphs off: the MHA page_size 1 path compacts the page table and
        # reads seqlens.max().item(), neither of which a graph records.
        capturing = {
            "decode full": self._graph_config(decode=Backend.FULL),
            "decode breakable": self._graph_config(decode=Backend.BREAKABLE),
            "prefill full": self._graph_config(prefill=Backend.FULL),
        }
        for name, graph_config in capturing.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(page_size=1, cuda_graph_config=graph_config), "triton"
                )
        # Both phases off is the XPU default, where page_size 1 does start.
        self.assertEqual(self._default(page_size=1), "intel_xpu")
        # Only page_size 1 takes that path, so a paged size stays eligible with
        # capture on.
        for page_size in (None, 128):
            with self.subTest(f"page_size {page_size} with decode full"):
                self.assertEqual(
                    self._default(
                        page_size=page_size,
                        cuda_graph_config=self._graph_config(decode=Backend.FULL),
                    ),
                    "intel_xpu",
                )

    def test_max_per_layer_gqa_group_keeps_triton(self):
        # get_num_attention_heads returns the scalar num_attention_heads, so a
        # model whose num_attention_heads_per_layer has a wider layer (Laguna:
        # [16, 32] over 1 KV head) passed a GQA group of 32 to a decode
        # dispatch built for 16.
        limit = base_module._INTEL_XPU_MAX_Q_GROUP_SIZE
        self.assertEqual(
            self._default(
                model_config=self._model_config(
                    per_layer_q_heads=[limit, limit], kv_heads=1
                )
            ),
            "intel_xpu",
        )
        self.assertEqual(
            self._default(
                model_config=self._model_config(
                    per_layer_q_heads=[limit, limit * 2], kv_heads=1
                )
            ),
            "triton",
        )

    def test_gqa_group_uses_attention_tp_size(self):
        # Attention shards over tp_size // attn_dp_size // attn_cp_size, so tp 2
        # with attn_dp 2 leaves attention un-sharded at 32 q heads over 1 KV head.
        wide = dict(q_heads=32, kv_heads=1)
        for name, parallel in {
            "attention DP": dict(tp_size=2, attn_dp_size=2),
            "attention CP": dict(tp_size=2, attn_cp_size=2),
        }.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(model_config=self._model_config(**wide), **parallel),
                    "triton",
                )
        # Plain TP really does shard the heads, so the same model fits.
        self.assertEqual(
            self._default(model_config=self._model_config(**wide), tp_size=2),
            "intel_xpu",
        )

    def test_grok_xai_temperature_scaling_keeps_triton(self):
        # grok.py copies attn_temperature_len into
        # RadixAttention.xai_temperature_len, which the triton kernels apply to
        # the query; the XPU kernels take no such parameter and would drop the
        # scaling silently instead of failing.
        self.assertEqual(
            self._default(model_config=self._model_config(attn_temperature_len=1024)),
            "triton",
        )
        # The disabled sentinel and an absent key both mean no scaling.
        self.assertEqual(
            self._default(model_config=self._model_config(attn_temperature_len=-1)),
            "intel_xpu",
        )
        self.assertEqual(self._default(), "intel_xpu")

    def test_attention_sinks_with_page_size_1_keep_triton(self):
        # page_size 1 routes through mha_fwd_nopage, which takes no sink pointer:
        # "No-page attention does not support sink logits".
        self.assertEqual(
            self._default(page_size=1, model_config=self._model_config(64, sinks=True)),
            "triton",
        )
        # The paged sizes keep the sink-capable paged kernel, and an unset page
        # size resolves to 128 later rather than to 1.
        for page_size in (None, 64, 128):
            with self.subTest(f"page_size {page_size}"):
                self.assertEqual(
                    self._default(
                        page_size=page_size,
                        model_config=self._model_config(64, sinks=True),
                    ),
                    "intel_xpu",
                )
        # Without sinks, page_size 1 with graphs off stays eligible.
        self.assertEqual(self._default(page_size=1), "intel_xpu")

    def test_page_major_kv_layout_keeps_triton(self):
        # handle_page_major_kv_layout allows only triton/fa3/fa4/flashinfer/
        # trtllm_mha for MHA and asserts on anything else, and it derives
        # enable_page_major_kv_layout from enable_unified_memory in a hook that
        # runs after this pass, so both flags have to be read here.
        for name, flags in {
            "unified memory implies page-major": dict(enable_unified_memory=True),
            "page-major asked for directly": dict(enable_page_major_kv_layout=True),
            "both": dict(enable_unified_memory=True, enable_page_major_kv_layout=True),
        }.items():
            with self.subTest(name):
                self.assertEqual(self._default(**flags), "triton")
        # Neither flag leaves an otherwise eligible model on intel_xpu.
        self.assertEqual(self._default(), "intel_xpu")

    def test_swa_gqa_group_counts_toward_the_limit(self):
        # A hybrid-SWA checkpoint's sliding layers can carry their own head
        # counts and reach the same decode dispatch as the full-attention ones.
        limit = base_module._INTEL_XPU_MAX_Q_GROUP_SIZE
        cases = {
            "full 16, swa 16": (dict(q_heads=limit, kv_heads=1), "intel_xpu"),
            "full 32, swa 32": (dict(q_heads=limit * 2, kv_heads=1), "triton"),
            # Sliding layers keep fewer KV heads than the full layers.
            "full 8, swa 32": (
                dict(q_heads=limit * 2, kv_heads=4, swa_kv_heads=1),
                "triton",
            ),
            # Sliding layers keep more KV heads, so the full ratio decides.
            "full 32, swa 8": (
                dict(q_heads=limit * 2, kv_heads=1, swa_kv_heads=4),
                "triton",
            ),
            # Sliding layers carry their own wider Q-head count.
            "full 16, swa 32 via swa_num_attention_heads": (
                dict(q_heads=limit, kv_heads=1, swa_q_heads=limit * 2),
                "triton",
            ),
            "full 16, swa 16 via swa_num_attention_heads": (
                dict(q_heads=limit, kv_heads=1, swa_q_heads=limit),
                "intel_xpu",
            ),
        }
        for name, (fields, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(model_config=self._model_config(**fields)), expected
                )

    def test_unreadable_head_metadata_keeps_triton(self):
        # A config that reports a non-integer head count cannot be judged, so
        # the default must refuse rather than divide by it.
        model_config = self._model_config()
        model_config.get_swa_num_kv_heads = lambda _tp: None
        self.assertEqual(self._default(model_config=model_config), "triton")

    def test_logit_soft_cap_outside_head_dim_128_256_keeps_triton(self):
        # torch.ops.sgl_kernel.fwd raises "logit soft-cap is only compiled for
        # head_dim 128 and 256", on the paged and no-page kernels alike.
        for head_dim in base_module._INTEL_XPU_PAGED_ATTENTION_HEAD_SIZES:
            expected = (
                "intel_xpu"
                if head_dim in base_module._INTEL_XPU_SOFT_CAP_HEAD_SIZES
                else "triton"
            )
            with self.subTest(f"head_dim {head_dim}"):
                self.assertEqual(
                    self._default(
                        model_config=self._model_config(
                            head_dim,
                            architecture="Gemma2ForCausalLM",
                            attn_logit_softcapping=50.0,
                        )
                    ),
                    expected,
                )

    def test_models_without_logit_soft_cap_stay_eligible(self):
        # The soft-cap clause must not cost every small-head model its default,
        # so an absent or zero cap leaves the unused kernel path out of it.
        cases = {
            "absent": dict(),
            "disabled with 0.0": dict(attn_logit_softcapping=0.0),
            "disabled with 0": dict(attn_logit_softcapping=0),
        }
        for name, fields in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(model_config=self._model_config(64, **fields)),
                    "intel_xpu",
                )
        # grok.py is the exception: it caps at 30.0 when the key is absent, so
        # absence cannot be read as "no cap" for that architecture.
        self.assertEqual(
            self._default(
                model_config=self._model_config(64, architecture="Grok1ForCausalLM")
            ),
            "triton",
        )

    def test_bidirectional_image_blocks_with_page_size_1_keep_triton(self):
        # prepare_attn_masks hands the backend bidirectional_block_ids, and
        # flash_attn_with_kvcache gathers page_size 1 into the no-page varlen
        # kernel, which carries no block mask: "bidirectional_block_ids
        # (bidirectional-block mask) requires page_size > 1".
        for architecture in sorted(base_module._BIDIRECTIONAL_IMAGE_BLOCK_ARCHS):
            with self.subTest(architecture):
                self.assertEqual(
                    self._default(
                        page_size=1,
                        model_config=self._model_config(
                            architecture=architecture, is_multimodal=True
                        ),
                    ),
                    "triton",
                )

    def test_bidirectional_image_blocks_stay_eligible_on_paged_sizes(self):
        # Only page_size 1 loses the mask, so the paged sizes keep the default,
        # and an unset page size resolves to 128 later rather than to 1.
        for page_size in (None, 64, 128):
            with self.subTest(f"page_size {page_size}"):
                self.assertEqual(
                    self._default(
                        page_size=page_size,
                        model_config=self._model_config(
                            architecture="Gemma3ForConditionalGeneration",
                            is_multimodal=True,
                        ),
                    ),
                    "intel_xpu",
                )

    def test_text_only_gemma3_keeps_page_size_1(self):
        # prepare_attn_masks sets the block ids only for an image batch, and
        # Gemma3ForConditionalGeneration is multimodal-disabled unless the server
        # passes --enable-multimodal, so a text-only run never loses the mask.
        self.assertEqual(
            self._default(
                page_size=1,
                model_config=self._model_config(
                    architecture="Gemma3ForConditionalGeneration"
                ),
            ),
            "intel_xpu",
        )

    def test_other_multimodal_models_keep_page_size_1(self):
        # A multimodal checkpoint whose attention never builds the block mask is
        # unaffected; only the archs implementing prepare_attn_masks are.
        self.assertEqual(
            self._default(
                page_size=1,
                model_config=self._model_config(
                    architecture="Qwen2VLForConditionalGeneration", is_multimodal=True
                ),
            ),
            "intel_xpu",
        )

    def test_local_checkpoint_file_path_stays_eligible(self):
        # try_to_load_from_cache validates its first argument as a repo id and
        # raises HFValidationError on a path, so a local single-file checkpoint
        # such as .gguf must not reach it.
        with tempfile.TemporaryDirectory() as model_dir:
            gguf = os.path.join(model_dir, "model.gguf")
            with open(gguf, "wb") as f:
                f.write(b"GGUF")
            self.assertEqual(
                self._default(model_config=self._model_config(model_path=gguf)),
                "intel_xpu",
            )

    def test_gemma4_takes_triton_before_this_pass(self):
        # _gemma4_overrides declares triton for every Gemma 4 arch on XPU, so
        # they never reach the bidirectional-block check.
        for architecture in (
            "Gemma4ForConditionalGeneration",
            "Gemma4ForCausalLM",
            "Gemma4UnifiedForConditionalGeneration",
            "DiffusionGemmaForBlockDiffusion",
        ):
            with self.subTest(architecture):
                self.assertNotIn(
                    architecture, base_module._BIDIRECTIONAL_IMAGE_BLOCK_ARCHS
                )
                self.assertEqual(
                    gemma4_module._gemma4_default_attention_backend(
                        architecture == "DiffusionGemmaForBlockDiffusion"
                    ),
                    "triton",
                )

    def test_deterministic_inference_applies_the_same_guard(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_attention_backend

        # This pass fills the backend before _attention_backend_default runs, so
        # an unserved config would otherwise reach the kernel through it.
        cases = {
            "served": (self._model_config(), "auto", False, "intel_xpu"),
            "soft cap at head_dim 64": (
                self._model_config(
                    64, architecture="Gemma2ForCausalLM", attn_logit_softcapping=50.0
                ),
                "auto",
                False,
                "triton",
            ),
            "fp8 kv cache": (self._model_config(), "fp8_e4m3", False, "triton"),
            "mla": (self._model_config(), "auto", True, "triton"),
        }
        for name, (model_config, kv_cache_dtype, use_mla, expected) in cases.items():
            view = ResolvedView(
                SimpleNamespace(
                    enable_deterministic_inference=True,
                    attention_backend=None,
                    prefill_attention_backend=None,
                    decode_attention_backend=None,
                    speculative_algorithm=None,
                    model_path=model_config.model_path,
                    kv_cache_dtype=kv_cache_dtype,
                    tp_size=1,
                    attn_dp_size=1,
                    attn_cp_size=1,
                    page_size=None,
                    uses_mamba_radix_cache=False,
                    mamba_radix_cache_strategy="auto",
                    enable_unified_memory=False,
                    enable_page_major_kv_layout=False,
                    cuda_graph_config=self._graph_config(),
                )
            )
            with (
                self.subTest(name),
                override_platform(**self.XPU),
                patch(
                    "sglang.srt.arg_groups.overrides.model_config_of",
                    return_value=model_config,
                ),
                patch(
                    "sglang.srt.arg_groups.overrides.use_mla_backend",
                    return_value=use_mla,
                ),
            ):
                self.assertEqual(
                    _deterministic_attention_backend(view),
                    {"attention_backend": expected},
                )

    def test_explicit_backend_is_not_overridden(self):
        # The eligibility guard only picks a default; an explicit intel_xpu
        # still reaches the kernel even for a config the guard would skip.
        view = SimpleNamespace(
            attention_backend="intel_xpu",
            prefill_attention_backend=None,
            decode_attention_backend=None,
        )
        self.assertEqual(_attention_backend_default(view), {})

    def test_other_vendors_unchanged(self):
        cases = {
            "amd": (dict(is_xpu=False, is_hip=True), "aiter"),
            "hopper": (dict(is_xpu=False, is_hopper_with_cuda_12_3=True), "fa3"),
            "cuda with flashinfer": (
                dict(is_xpu=False, has_flashinfer=True),
                "flashinfer",
            ),
            "cuda without flashinfer": (dict(is_xpu=False), "triton"),
        }
        for label, (facts, expected) in cases.items():
            with self.subTest(label):
                self.assertEqual(self._default(**facts), expected)

    def test_unsupported_config_is_ignored_off_xpu(self):
        # The guard must not touch another vendor's selection.
        unserved = self._model_config(32)
        self.assertEqual(
            self._default(
                is_xpu=False,
                is_hip=True,
                kv_cache_dtype="fp8_e4m3",
                model_config=unserved,
            ),
            "aiter",
        )


class TestBeamMoeRunnerDefaults(CustomTestCase):
    @staticmethod
    def _overrides(
        *,
        moe_runner_backend="auto",
        moe_a2a_backend="none",
        kv_cache_dtype="auto",
        enable_deterministic_inference=False,
        rl_on_policy_target=None,
        **platform,
    ):
        args = SimpleNamespace(
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            kv_cache_dtype=kv_cache_dtype,
            enable_deterministic_inference=enable_deterministic_inference,
            rl_on_policy_target=rl_on_policy_target,
            quantization=None,
            moe_runner_backend=moe_runner_backend,
            moe_a2a_backend=moe_a2a_backend,
        )
        hf_config = SimpleNamespace(
            quantization_config={"quant_method": "modelopt", "quant_algo": "NVFP4"}
        )
        facts = {"is_sm90": False, "is_sm100": False, "is_sm120": False}
        facts.update(platform)
        with override_platform(**facts):
            return beam_module._beam_overrides(args, hf_config)

    def test_nvfp4_runner_follows_the_architecture(self):
        from sglang.srt.models.beam import get_beam_supported_moe_runners

        for platform, runner in (
            ({"is_sm100": True}, "flashinfer_trtllm"),
            ({"is_sm120": True}, "flashinfer_cutlass"),
        ):
            with self.subTest(platform=platform):
                overrides = self._overrides(**platform)
                self.assertEqual(overrides["moe_runner_backend"], runner)
                self.assertEqual(overrides["attention_backend"], "trtllm_mha")
                with override_platform(is_sm120=platform.get("is_sm120", False)):
                    self.assertIn(runner, get_beam_supported_moe_runners("nvfp4"))

    def test_nvfp4_runner_is_left_alone_elsewhere_or_when_explicit(self):
        self.assertNotIn("moe_runner_backend", self._overrides(is_sm90=True))
        self.assertNotIn(
            "moe_runner_backend",
            self._overrides(is_sm120=True, moe_runner_backend="triton"),
        )
        self.assertNotIn(
            "moe_runner_backend",
            self._overrides(is_sm100=True, moe_a2a_backend="flashinfer_megamoe"),
        )

    def test_sm120_fp8_kv_cache_prefills_on_flashinfer(self):
        overrides = self._overrides(is_sm120=True, kv_cache_dtype="fp8_e4m3")
        self.assertNotIn("attention_backend", overrides)
        self.assertEqual(overrides["prefill_attention_backend"], "flashinfer")
        self.assertEqual(overrides["decode_attention_backend"], "trtllm_mha")
        # Only SM120's FMHA-v2 prefill rejects an FP8 KV cache.
        overrides = self._overrides(is_sm100=True, kv_cache_dtype="fp8_e4m3")
        self.assertEqual(overrides["attention_backend"], "trtllm_mha")

    def test_deterministic_inference_leaves_attention_to_its_resolver(self):
        # --rl-on-policy-target enables deterministic inference after model
        # overrides run, so Beam must treat it the same way.
        for platform in ({"is_sm90": True}, {"is_sm100": True}, {"is_sm120": True}):
            for flag in (
                {"enable_deterministic_inference": True},
                {"rl_on_policy_target": "fsdp"},
            ):
                with self.subTest(platform=platform, flag=flag):
                    overrides = self._overrides(
                        kv_cache_dtype="fp8_e4m3", **flag, **platform
                    )
                    for field in (
                        "attention_backend",
                        "prefill_attention_backend",
                        "decode_attention_backend",
                    ):
                        self.assertNotIn(field, overrides)

    def test_sm120_nvfp4_kv_cache_points_to_fp8(self):
        with self.assertRaisesRegex(ValueError, "--kv-cache-dtype fp8_e4m3"):
            self._overrides(is_sm120=True, kv_cache_dtype="nvfp4")
        # SM100 reads an NVFP4 KV cache natively in trtllm_mha.
        overrides = self._overrides(is_sm100=True, kv_cache_dtype="nvfp4")
        self.assertEqual(overrides["attention_backend"], "trtllm_mha")


if __name__ == "__main__":
    unittest.main()
