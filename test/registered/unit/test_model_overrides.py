"""Unit tests for the model-override machinery: whitelist metadata, registry,
gate, publish wiring, and the per-arch golden diffs for migrated families."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import contextlib
import dataclasses
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

from transformers import PretrainedConfig

from sglang.srt.arg_groups import model_override_base as base_module
from sglang.srt.arg_groups.arg_utils import A, Arg, resolvable_fields
from sglang.srt.arg_groups.model_override_base import (
    ResolvedView,
    register_model_override,
)
from sglang.srt.arg_groups.model_overrides import beam as beam_module
from sglang.srt.arg_groups.model_overrides import qwen3_vl as qwen3_vl_module
from sglang.srt.arg_groups.overrides import (
    _mla_backend_page_constraints,
    _moe_runner_backend_quant_constraints,
    collect_model_override_declarations,
    resolution_result,
    validate_declarations,
)
from sglang.srt.configs.minicpm import MiniCPMHybridConfig
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    get_context,
    get_server_args,
    override_platform,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase


@dataclasses.dataclass
class _FakeArgs:
    plain: A[int, "help text only"] = 0
    resolved_by_model: A[str, Arg(help="x", resolvable=True)] = "auto"
    also_resolved: A[Optional[int], Arg(help="y", resolvable=True)] = None
    metadata_but_not_overridable: A[bool, Arg(help="z")] = False


class TestTrtllmMhaDraftPageResolution(CustomTestCase):
    def test_glm53_dsa_keeps_its_logical_page_with_mha_draft(self):
        view = SimpleNamespace(
            page_size=256,
            attention_backend="dsa",
            decode_attention_backend=None,
            prefill_attention_backend=None,
            speculative_draft_attention_backend="trtllm_mha",
            _model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    architectures=["Glm5NextForConditionalGeneration"],
                    index_topk=2048,
                    index_kpool=4,
                )
            ),
        )
        self.assertEqual(_mla_backend_page_constraints(view), {})
        view._model_config.hf_config = SimpleNamespace(
            architectures=["LlamaForCausalLM"]
        )
        self.assertEqual(_mla_backend_page_constraints(view), {"page_size": 64})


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
            _allow_legacy_dspine=False,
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
                    "indexer_kv_cache_dtype",
                    "reasoning_parser",
                    "tool_call_parser",
                    "default_chat_template_kwargs",
                    "enable_strict_thinking",
                    "grammar_backend",
                    "dsa_prefill_backend",
                    "dsa_decode_backend",
                    "dsv4_attn_backend",
                    "dsv41_lora_can_fuse_wqa_wkv",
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
                    "_allow_legacy_dspine",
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
                    "shared_experts_tp_size",
                    "shortest_prefill_age_cap_s",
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


class TestInkling2DataParallelism(_IsolatedPublish):
    def _build(self, **parallel):
        from torch import nn

        from sglang.srt.models.inkling2 import Inkling2ForConditionalGeneration
        from sglang.srt.runtime_context import get_parallel
        from sglang.test.test_utils import published_topology

        config = SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=64, num_layer_steps=1),
            vision_config=SimpleNamespace(),
        )
        with (
            published_topology(device="cpu", tp_size=4, ep_size=4, **parallel),
            get_parallel().override(pp_group=SimpleNamespace(world_size=1)),
            patch("sglang.srt.models.inkling2.Inkling2CausalLLM", nn.Identity),
            patch(
                "sglang.srt.models.inkling2_vision.Inkling2VisionEncoder", nn.Identity
            ),
        ):
            return Inkling2ForConditionalGeneration(config)

    def test_plain_dp_replicas_build_the_llm(self):
        """Independent replicas used to trigger the attention-DP restriction."""
        self.assertIsNotNone(self._build(dp_size=2).llm)

    def test_attention_dp_rejected_at_model_construction(self):
        with self.assertRaisesRegex(ValueError, "attention data parallelism"):
            self._build(attn_dp_size=2)

    def test_attention_dp_encoder_builds_only_vision(self):
        model = self._build(attn_dp_size=2, encoder_only=True)
        self.assertIsNone(model.llm)
        self.assertIsNotNone(model.visual)

    def test_attention_dp_at_argument_resolution(self):
        """Reject attention DP before worker startup, even for width-one joiners."""
        from sglang.srt.arg_groups.model_overrides.inkling import _inkling_overrides

        def resolve(arch="Inkling2ForConditionalGeneration", **fields):
            args = ServerArgs(model_path="dummy", device="cpu", tp_size=4, **fields)
            with override_platform(is_cuda=False, is_hip=False, is_sm120=False):
                _inkling_overrides(args, SimpleNamespace(architectures=[arch]))

        for fields in (
            dict(attn_dp_size=2),
            dict(arch="Inkling2LoopForConditionalGeneration", attn_dp_size=2),
            dict(ep_join_mode="scale", ep_join_rank_offset=4),
            dict(ep_join_mode="recover", ep_join_rank_offset=4),
        ):
            with (
                self.subTest(**fields),
                self.assertRaisesRegex(ValueError, "attention data parallelism"),
            ):
                resolve(**fields)

        resolve(dp_size=2)
        resolve(attn_dp_size=2, encoder_only=True)
        resolve(ep_join_mode="recover", ep_join_rank_offset=4, encoder_only=True)
        resolve(arch="InklingForConditionalGeneration", attn_dp_size=2)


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
            args = ServerArgs(
                model_path="dummy",
                device="cuda",
                kv_cache_dtype=kv_cache_dtype,
                page_size=page_size,
                speculative_algorithm=spec,
                attention_backend="fa4",
            )
            with override_platform(
                is_cuda=True,
                is_hip=False,
                device_sm=sm,
                is_sm90=sm == 90,
                is_sm120=False,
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
        self._publish(sa)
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

    def test_deterministic_dsa_runs_without_the_radix_cache(self):
        """An accepted dsa setup on an absorbed-MLA model (GLM-5.3-Flash) must neither be
        refused nor keep the radix cache: an extend from a cached prefix is not yet
        verified to give a cold run's bits there."""
        from sglang.srt.arg_groups import attention_hook

        view = SimpleNamespace(
            rl_on_policy_target=None,
            enable_deterministic_inference=True,
            enable_aiter_allreduce_fusion=False,
            enable_mixed_chunk=False,
            model_path="amd/GLM-5.3-Flash-Quark-MXFP4",
            attention_backend="dsa",
            tp_size=1,
        )
        declared = {}
        hf_config = SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"])
        with (
            patch.object(attention_hook, "resolving_view", return_value=view),
            patch.object(attention_hook, "resolved_view", return_value=view),
            patch.object(attention_hook, "run_post_process_pass"),
            patch.object(
                attention_hook,
                "model_config_of",
                return_value=SimpleNamespace(hf_config=hf_config),
            ),
            patch.object(
                attention_hook,
                "declare_resolution",
                side_effect=lambda _args, _source, **fields: declared.update(fields),
            ),
        ):
            attention_hook.handle_deterministic_inference(SimpleNamespace())
        self.assertIs(declared.get("disable_radix_cache"), True)

    def test_deterministic_dsa_cuda_requires_sgl_kernel_topk_and_flashmla(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_attention_backend

        cases = [
            # (prefill, decode, topk, spec, spec_topk, accepted)
            ("flashmla_sparse", "flashmla_kv", "sgl-kernel", None, "sgl-kernel", True),
            (
                "flashmla_sparse",
                "flashmla_sparse",
                "sgl-kernel",
                None,
                "sgl-kernel",
                True,
            ),
            ("flashmla_kv", "flashmla_kv", "sgl-kernel", None, "sgl-kernel", True),
            ("flashmla_auto", "flashmla_kv", "sgl-kernel", None, "sgl-kernel", True),
            ("flashmla_sparse", "flashmla_kv", "flashinfer", None, "sgl-kernel", False),
            ("flashmla_sparse", "flashmla_kv", "torch", None, "sgl-kernel", False),
            ("trtllm", "trtllm", "sgl-kernel", None, "sgl-kernel", False),
            (
                "flashmla_sparse",
                "flashmla_kv",
                "sgl-kernel",
                "EAGLE",
                "flashinfer",
                False,
            ),
        ]
        platform = SimpleNamespace(is_cuda=True)
        for prefill, decode, topk, spec, spec_topk, accepted in cases:
            with (
                self.subTest(
                    prefill=prefill,
                    decode=decode,
                    topk=topk,
                    spec=spec,
                    spec_topk=spec_topk,
                ),
                patch(
                    "sglang.srt.arg_groups.overrides.is_gfx95_supported",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.arg_groups.overrides.get_platform",
                    return_value=platform,
                ),
            ):
                view = ResolvedView(
                    SimpleNamespace(
                        enable_deterministic_inference=True,
                        attention_backend="dsa",
                        prefill_attention_backend=None,
                        decode_attention_backend=None,
                        dsa_prefill_backend=prefill,
                        dsa_decode_backend=decode,
                        dsa_topk_backend=topk,
                        speculative_algorithm=spec,
                        speculative_dsa_topk_backend=spec_topk,
                    )
                )
                if accepted:
                    self.assertEqual(_deterministic_attention_backend(view), {})
                else:
                    with self.assertRaisesRegex(ValueError, "dsa"):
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

    def test_gpt_oss_sm120_defaults_to_fa4_only_with_a_bf16_kv_cache(self):
        """FA4 on SM120 can't read an FP8 KV cache, so gpt-oss defaults to it only
        for checkpoints where the runner resolves kv_cache_dtype "auto" to BF16."""
        import torch

        from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
        from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype

        fp8_kv_checkpoint = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "kv_cache_scheme": {"type": "float", "num_bits": 8, "dynamic": False},
        }
        for config, quant_cls in (
            ({"quant_method": "mxfp4"}, Mxfp4Config),
            (fp8_kv_checkpoint, ModelOptFp4Config),
        ):
            _, kv_dtype = configure_kv_cache_dtype(
                server_args_kv_cache_dtype="auto",
                quant_config=quant_cls.from_config(config),
                model_dtype=torch.bfloat16,
                is_draft_worker=False,
                is_dflash=False,
                speculative_draft_attention_backend="",
            )
            args = SimpleNamespace(
                dtype="auto",
                kv_cache_dtype="auto",
                moe_runner_backend="triton",
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                speculative_algorithm=None,
                speculative_draft_attention_backend=None,
                speculative_draft_kv_cache_dtype=None,
            )
            with (
                self.subTest(quant_method=config["quant_method"]),
                override_platform(is_sm100=False, is_sm90=False, is_sm120=True),
            ):
                declarations = collect_model_override_declarations(
                    "GptOssForCausalLM",
                    args,
                    hf_config=SimpleNamespace(quantization_config=config),
                )
                declared = {k: v for _, d in declarations for k, v in d.items()}
                self.assertEqual(
                    declared["attention_backend"] == "fa4", kv_dtype == torch.bfloat16
                )

    def test_gpt_oss_sm120_drafts_fa4_cannot_serve_stay_on_triton(self):
        """FA4 fails to start with a tree draft at page_size > 1 and with an FP8
        draft KV cache. Only the tree draft moves the target to Triton too."""
        for topk, draft_kv, expected in (
            (1, None, ("fa4", None)),
            (4, None, ("triton", None)),
            (1, "fp8_e4m3", ("fa4", "triton")),
        ):
            args = SimpleNamespace(
                dtype="auto",
                kv_cache_dtype="bf16",
                moe_runner_backend="triton",
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                speculative_algorithm="EAGLE3",
                speculative_eagle_topk=topk,
                speculative_draft_attention_backend=None,
                speculative_draft_kv_cache_dtype=draft_kv,
            )
            with (
                self.subTest(topk=topk, draft_kv=draft_kv),
                override_platform(is_sm100=False, is_sm90=False, is_sm120=True),
            ):
                declarations = collect_model_override_declarations(
                    "GptOssForCausalLM", args, hf_config=None
                )
                declared = {k: v for _, d in declarations for k, v in d.items()}
                self.assertEqual(
                    (
                        declared["attention_backend"],
                        declared.get("speculative_draft_attention_backend"),
                    ),
                    expected,
                )

    def test_backend_page_size_preserves_dsa_target_with_trtllm_mha_draft(self):
        from sglang.srt.arg_groups import overrides as overrides_module
        from sglang.srt.arg_groups.model_override_base import ResolvedView

        for is_dsa in (False, True):
            hf_config = SimpleNamespace(
                architectures=[
                    "DeepseekV3ForCausalLM" if is_dsa else "LlamaForCausalLM"
                ],
                index_topk=2048 if is_dsa else None,
            )
            for draft_only in (False, True):
                for page_size in (None, 64, 128, 192, 256, 65):
                    with self.subTest(
                        is_dsa=is_dsa, draft_only=draft_only, page_size=page_size
                    ):
                        view = ResolvedView(
                            SimpleNamespace(
                                _model_config=SimpleNamespace(hf_config=hf_config),
                                page_size=page_size,
                                attention_backend=None if draft_only else "trtllm_mha",
                                prefill_attention_backend=None,
                                decode_attention_backend=None,
                                speculative_draft_attention_backend=(
                                    "trtllm_mha" if draft_only else None
                                ),
                            )
                        )
                        preserve = page_size in (16, 32, 64, 128) or (
                            is_dsa and page_size is not None and page_size % 64 == 0
                        )
                        expected = page_size if preserve else 64
                        with patch.object(overrides_module.logger, "warning") as warn:
                            self.assertEqual(
                                overrides_module._backend_snapped_page_size(view),
                                expected,
                            )
                            warn.assert_not_called()
                            self.assertEqual(
                                overrides_module._mla_backend_page_constraints(view),
                                {}
                                if expected == page_size
                                else {"page_size": expected},
                            )
                            self.assertEqual(warn.call_count, 0 if preserve else 1)

    def test_mamba_radix_cache_resolution_flashmla_paging(self):
        from sglang.srt import platforms
        from sglang.srt.arg_groups import overrides as overrides_module
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _mamba_radix_cache_resolution,
            supports_mamba_cache_extra_buffer,
        )
        from sglang.srt.platforms.interface import SRTPlatform

        self.enterContext(
            patch.object(
                overrides_module,
                "get_platform",
                return_value=SimpleNamespace(is_xpu=False, is_hip=False),
            )
        )
        self.enterContext(patch.object(platforms, "current_platform", SRTPlatform()))
        kimi_k3 = SimpleNamespace(
            architectures=["KimiK3ForConditionalGeneration"],
            linear_attn_config={"kda_layers": [0]},
        )

        def _view(**kw):
            defaults = dict(
                disable_radix_cache=False,
                mamba_radix_cache_strategy="auto",
                disable_overlap_schedule=True,
                page_size=1,
                linear_attn_backend="flashkda",
                linear_attn_prefill_backend=None,
                attention_backend=None,
                decode_attention_backend="flashmla",
                prefill_attention_backend=None,
                speculative_draft_attention_backend=None,
            )
            defaults.update(kw)
            return ResolvedView(
                SimpleNamespace(
                    _model_config=SimpleNamespace(hf_config=kimi_k3), **defaults
                )
            )

        # FlashMLA decode means the cache is paged even though this pass still
        # sees page_size 1; FlashKDA is not an extra-buffer backend on the base
        # platform, so the strategy still resolves to no_buffer.
        self.assertFalse(
            supports_mamba_cache_extra_buffer(
                SimpleNamespace(linear_attn_backend="flashkda"), kimi_k3
            )
        )
        self.assertEqual(
            _mamba_radix_cache_resolution(_view())["mamba_radix_cache_strategy"],
            "no_buffer",
        )
        self.assertEqual(
            _mamba_radix_cache_resolution(_view(linear_attn_backend="triton"))[
                "mamba_radix_cache_strategy"
            ],
            "extra_buffer",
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
                attention_backend=None,
                decode_attention_backend=None,
                prefill_attention_backend=None,
                speculative_draft_attention_backend=None,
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

    def test_hyv4_parallelism_guards(self):
        from sglang.srt.arg_groups.model_overrides.deepseek_v2 import (
            _reject_unsupported_hyv4_parallelism,
        )
        from sglang.srt.model_executor.cuda_graph_config import (
            CudaGraphConfig,
            PhaseConfig,
        )
        from sglang.srt.server_args import ServerArgs

        def check(
            *,
            arch="HYV4VLForConditionalGeneration",
            prefill=Backend.DISABLED,
            **options,
        ):
            args = ServerArgs(
                model_path="dummy",
                cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig(backend=prefill)),
                **options,
            )
            _reject_unsupported_hyv4_parallelism(args, arch)

        cp = dict(enable_prefill_cp=True, cp_strategy="interleave")
        check(**cp)
        with self.assertRaisesRegex(ValueError, "architecture"):
            check(**cp, arch="HYV4ForCausalLM")
        with self.assertRaisesRegex(ValueError, "speculative"):
            check(**cp, speculative_algorithm="DFLY")
        check(dcp_size=2)
        with self.assertRaisesRegex(ValueError, "prefill CUDA graph"):
            check(dcp_size=2, prefill=Backend.BREAKABLE)
        with self.assertRaisesRegex(ValueError, "attention DP"):
            check(dcp_size=2, attn_dp_size=2)
        mtp = dict(pp_size=2, speculative_algorithm="NEXTN")
        with envs.SGLANG_ENABLE_PP_SPEC.override(False):
            with self.assertRaisesRegex(ValueError, "SGLANG_ENABLE_PP_SPEC"):
                check(**mtp)
        with envs.SGLANG_ENABLE_PP_SPEC.override(True):
            check(**mtp)
            with self.assertRaisesRegex(ValueError, "PD-prefill"):
                check(**mtp, disaggregation_mode="prefill")

    def test_hyv4_dfly_graph_modes(self):
        from sglang.srt.configs.hy_v4_dfly import hyv4_dfly_cuda_graph_conflicts

        self.assertEqual(
            hyv4_dfly_cuda_graph_conflicts(
                decode_backend=Backend.FULL, prefill_backend=Backend.BREAKABLE
            ),
            [],
        )
        conflicts = hyv4_dfly_cuda_graph_conflicts(
            decode_backend=Backend.BREAKABLE, prefill_backend=Backend.FULL
        )
        self.assertEqual(len(conflicts), 2)
        self.assertIn("decode", conflicts[0])
        self.assertIn("prefill", conflicts[1])

    def test_qwen4_defaults_fp4_kv_cache_on_blackwell(self):
        from sglang.srt.arg_groups.model_overrides.qwen4_exp import (
            _qwen4_exp_overrides,
        )

        def kv_overrides(
            source_model_type="qwen4_moe",
            blackwell=True,
            profile=object(),
            quantization_config=None,
            **kw,
        ):
            fields = dict(
                disaggregation_mode="null",
                disaggregation_transfer_backend="mooncake",
                pp_size=1,
                enable_unified_memory=False,
                ple_offload_embedding=False,
                enable_layernorm_sp=False,
                moe_dense_tp_size=None,
                attention_backend="triton",
                qsa_indexer_dtype=None,
                kv_cache_dtype="auto",
                attn_cp_size=1,
                enable_megakernel=False,
                enable_hierarchical_cache=False,
                enable_lmcache=False,
                prefill_only_disable_kv_cache=False,
                dcp_size=1,
                speculative_algorithm=None,
                speculative_draft_kv_cache_dtype=None,
                speculative_draft_model_path=None,
            )
            fields.update(kw)
            hf_config = SimpleNamespace(
                quantization_config=quantization_config,
                text_config=SimpleNamespace(
                    source_model_type=source_model_type, num_experts=None
                ),
            )
            with (
                override_platform(is_cuda=True, is_blackwell=blackwell, is_sm100=False),
                patch(
                    "sglang.srt.layers.attention.qsa.config.parse_qsa_profile",
                    return_value=profile,
                ),
            ):
                return _qwen4_exp_overrides(SimpleNamespace(**fields), hf_config)

        def kv_dtype(*args, **kw):
            return kv_overrides(*args, **kw).get("kv_cache_dtype")

        self.assertEqual(kv_dtype(), "fp4_e4m3_block16")
        self.assertEqual(kv_dtype("qwen4"), "fp4_e4m3_block16")
        self.assertIsNone(kv_dtype(None))
        self.assertIsNone(kv_dtype(blackwell=False))
        self.assertIsNone(kv_dtype(kv_cache_dtype="bfloat16"))
        self.assertEqual(kv_dtype(speculative_algorithm="NEXTN"), "fp4_e4m3_block16")
        self.assertEqual(
            kv_dtype(speculative_draft_kv_cache_dtype="auto"), "fp4_e4m3_block16"
        )
        self.assertEqual(
            kv_dtype(speculative_draft_kv_cache_dtype="fp4_e4m3_block16"),
            "fp4_e4m3_block16",
        )
        self.assertIsNone(kv_dtype(profile=None))
        self.assertIsNone(kv_dtype(quantization_config={"kv_cache_quant_algo": "FP8"}))
        self.assertIsNone(
            kv_dtype(
                quantization_config={"quantization": {"kv_cache_quant_algo": "FP8"}}
            )
        )
        self.assertIsNone(kv_dtype(speculative_draft_kv_cache_dtype="bfloat16"))

        def dflash_overrides(dmtp, **kw):
            draft = SimpleNamespace(dflash_config={"mtp_t1_residual": dmtp})
            with patch(
                "sglang.srt.arg_groups.speculative_hook._load_draft_hf_config",
                return_value=draft,
            ):
                return kv_overrides(
                    speculative_algorithm="DFLASH",
                    speculative_draft_model_path="draft",
                    **kw,
                )

        for draft_kv in (None, "auto", "bf16"):
            with self.subTest(draft_kv=draft_kv):
                out = dflash_overrides(False, speculative_draft_kv_cache_dtype=draft_kv)
                self.assertEqual(out.get("kv_cache_dtype"), "fp4_e4m3_block16")
                self.assertEqual(
                    out.get("speculative_draft_kv_cache_dtype"),
                    None if draft_kv == "bf16" else "bf16",
                )
        out = dflash_overrides(False, kv_cache_dtype="bfloat16")
        self.assertNotIn("speculative_draft_kv_cache_dtype", out)
        with self.assertRaisesRegex(ValueError, "DFLASH drafts do not support"):
            dflash_overrides(False, speculative_draft_kv_cache_dtype="fp4_e4m3_block16")
        self.assertIsNone(dflash_overrides(True).get("kv_cache_dtype"))
        with self.assertRaisesRegex(ValueError, "does not support DMTP"):
            dflash_overrides(True, kv_cache_dtype="fp4_e4m3_block16")

        for feature in (
            dict(attn_cp_size=2),
            dict(enable_megakernel=True),
            dict(disaggregation_mode="prefill"),
            dict(enable_hierarchical_cache=True),
            dict(enable_lmcache=True),
            dict(prefill_only_disable_kv_cache=True),
            dict(dcp_size=2),
        ):
            with self.subTest(**feature):
                self.assertIsNone(kv_dtype(**feature))
        with self.assertRaisesRegex(ValueError, "requires a Blackwell GPU"):
            kv_dtype(blackwell=False, kv_cache_dtype="fp4_e4m3_block16")

    def test_dsa_family_detection_and_backend_guards(self):
        mistral = SimpleNamespace(
            architectures=["MistralLarge4ForCausalLM"],
            index_topk=2048,
            nope_layer_flags=[True],
        )
        configs = (
            (mistral, "NoPE, SSMax or KV-sharing", {"attention_backend": "fa3"}),
            (
                SimpleNamespace(
                    architectures=["PixtralForConditionalGeneration"],
                    text_config=mistral,
                ),
                "NoPE, SSMax or KV-sharing",
                {"attention_backend": "fa3"},
            ),
            (
                SimpleNamespace(
                    architectures=["HYV4FlashForConditionalGeneration"], index_topk=2048
                ),
                "Hy4-Flash does not support speculative decoding",
                {"speculative_algorithm": "DSPARK"},
            ),
        )
        with override_platform(is_npu=False, is_xpu=False, is_hip=False):
            for config, error, invalid in configs:
                arch = config.architectures[0]
                with self.subTest(arch=arch):
                    declarations = collect_model_override_declarations(
                        arch, ServerArgs(model_path="dummy"), config
                    )
                    self.assertIn(
                        (
                            "_deepseek_family_overrides",
                            {"attention_backend": "dsa", "page_size": 64},
                        ),
                        declarations,
                    )
                    with self.assertRaisesRegex(ValueError, error):
                        collect_model_override_declarations(
                            arch, ServerArgs(model_path="dummy", **invalid), config
                        )

    def test_deterministic_bf16_moe_runner_selection_and_guards(self):
        """Under --enable-deterministic-inference on SM100/103/107, unquantized
        BF16 MoE models resolve auto -> flashinfer_batch_invariant (and disable
        shared-expert fusion), falling back to triton when opted out or on
        unsupported archs/configs."""
        from sglang.srt.environ import envs

        moe_extra = {"num_experts": 16, "num_experts_per_tok": 2}
        with (
            override_platform(
                is_cuda=True,
                is_hip=False,
                is_sail=False,
                is_sm100=True,
                device_sm=100,
                has_flashinfer=True,
            ),
            patch(
                "sglang.srt.batch_invariant_ops.flashinfer_support.has_flashinfer_bi_moe_bf16",
                return_value=True,
            ),
            patch(
                "sglang.srt.batch_invariant_ops.flashinfer_support.has_flashinfer_bi_moe_quant",
                return_value=True,
            ),
            patch(
                "sglang.srt.batch_invariant_ops.flashinfer_support.flashinfer_bi_moe_bf16_sm_supported",
                side_effect=lambda sm: sm in (100, 103, 107),
            ),
        ):
            # Model override sets flashinfer_trtllm on SM100 by default; under
            # deterministic inference it resolves to flashinfer_batch_invariant.
            default = self._construct(
                "Qwen3MoeForCausalLM", "qwen3_moe", config_extra=moe_extra
            )
            det = self._construct(
                "Qwen3MoeForCausalLM",
                "qwen3_moe",
                config_extra=moe_extra,
                enable_deterministic_inference=True,
            )
            self.assertEqual(
                self._resolved(default, "moe_runner_backend"), "flashinfer_trtllm"
            )
            self.assertEqual(
                self._resolved(det, "moe_runner_backend"), "flashinfer_batch_invariant"
            )
            self.assertTrue(self._resolved(det, "disable_shared_experts_fusion"))

            # Models without an SM100 trtllm override (e.g. Mixtral) also select
            # flashinfer_batch_invariant under deterministic inference.
            mixtral_det = self._construct(
                "MixtralForCausalLM",
                "mixtral",
                config_extra={"num_local_experts": 8, "num_experts_per_tok": 2},
                enable_deterministic_inference=True,
            )
            self.assertEqual(
                self._resolved(mixtral_det, "moe_runner_backend"),
                "flashinfer_batch_invariant",
            )

            # Dense models keep moe_runner_backend untouched ("auto").
            dense_det = self._construct(
                "Qwen3ForCausalLM",
                "qwen3",
                enable_deterministic_inference=True,
            )
            self.assertEqual(self._resolved(dense_det, "moe_runner_backend"), "auto")

            # Attention-only LoRA still allows flashinfer_batch_invariant on MoE,
            # while MoE-targeted LoRA falls back off it.
            attn_lora = self._construct(
                "Qwen3MoeForCausalLM",
                "qwen3_moe",
                config_extra=moe_extra,
                enable_deterministic_inference=True,
                enable_lora=True,
                max_lora_rank=8,
                lora_target_modules=["q_proj", "v_proj"],
            )
            self.assertEqual(
                self._resolved(attn_lora, "moe_runner_backend"),
                "flashinfer_batch_invariant",
            )
            moe_lora = self._construct(
                "Qwen3MoeForCausalLM",
                "qwen3_moe",
                config_extra=moe_extra,
                enable_deterministic_inference=True,
                enable_lora=True,
                max_lora_rank=8,
                lora_backend="triton",
                lora_target_modules=["gate_proj", "down_proj"],
            )
            self.assertEqual(self._resolved(moe_lora, "moe_runner_backend"), "triton")

            # Opt-out env var restores the triton fallback.
            with envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.override(False):
                opted_out = self._construct(
                    "Qwen3MoeForCausalLM",
                    "qwen3_moe",
                    config_extra=moe_extra,
                    enable_deterministic_inference=True,
                )
                self.assertEqual(
                    self._resolved(opted_out, "moe_runner_backend"), "triton"
                )

            # --rl-on-policy-target keeps auto on triton for trainer bitwise
            # parity, while still honoring an explicit flashinfer_batch_invariant.
            rl_auto = self._construct(
                "Qwen3MoeForCausalLM",
                "qwen3_moe",
                config_extra=moe_extra,
                rl_on_policy_target="fsdp",
            )
            self.assertEqual(self._resolved(rl_auto, "moe_runner_backend"), "triton")
            rl_explicit = self._construct(
                "Qwen3MoeForCausalLM",
                "qwen3_moe",
                config_extra=moe_extra,
                rl_on_policy_target="fsdp",
                moe_runner_backend="flashinfer_batch_invariant",
            )
            self.assertEqual(
                self._resolved(rl_explicit, "moe_runner_backend"),
                "flashinfer_batch_invariant",
            )

            # Unsupported SM10x sub-arch (e.g. SM101) falls back to triton.
            with override_platform(device_sm=101):
                sm101 = self._construct(
                    "Qwen3MoeForCausalLM",
                    "qwen3_moe",
                    config_extra=moe_extra,
                    enable_deterministic_inference=True,
                )
                self.assertEqual(self._resolved(sm101, "moe_runner_backend"), "triton")

            # Under auto, 128x128 block FP8, MXFP8, and ModelOpt NVFP4 resolve to
            # flashinfer_batch_invariant; static per-tensor FP8 / modelopt_fp8
            # stay on deterministic Triton; MXFP4 keeps its configured runner;
            # and all supported modes accept explicit flashinfer_batch_invariant.
            mimo_fp8_extra = {
                **moe_extra,
                "hybrid_layer_pattern": [1, 1],
                "quantization_config": {
                    "quant_method": "fp8",
                    "weight_block_size": [128, 128],
                },
            }
            mimo_fp8_det = self._construct(
                "MiMoV2ForCausalLM",
                "qwen3_moe",
                config_extra=mimo_fp8_extra,
                enable_deterministic_inference=True,
            )
            self.assertEqual(
                self._resolved(mimo_fp8_det, "moe_runner_backend"),
                "flashinfer_batch_invariant",
            )
            # Mixed FP8 + MXFP4-expert checkpoint (is_fp4_experts=True) stays on
            # flashinfer_mxfp4 under auto and rejects explicit BI.
            mimo_mixed_fp4_extra = {
                **moe_extra,
                "hybrid_layer_pattern": [1, 1],
                "quantization_config": {
                    "quant_method": "fp8",
                    "store_dtype": "mxfp4",
                },
            }
            mimo_mixed_det = self._construct(
                "MiMoV2ForCausalLM",
                "qwen3_moe",
                config_extra=mimo_mixed_fp4_extra,
                enable_deterministic_inference=True,
            )
            self.assertEqual(
                self._resolved(mimo_mixed_det, "moe_runner_backend"),
                "flashinfer_mxfp4",
            )
            with self.assertRaisesRegex(ValueError, "MXFP4-packed routed experts"):
                self._construct(
                    "MiMoV2ForCausalLM",
                    "qwen3_moe",
                    config_extra=mimo_mixed_fp4_extra,
                    enable_deterministic_inference=True,
                    moe_runner_backend="flashinfer_batch_invariant",
                )

            for quant_name in ("mxfp8", "modelopt_fp4"):
                q_det = self._construct(
                    "Qwen3MoeForCausalLM",
                    "qwen3_moe",
                    config_extra=moe_extra,
                    quantization=quant_name,
                    enable_deterministic_inference=True,
                )
                self.assertEqual(
                    self._resolved(q_det, "moe_runner_backend"),
                    "flashinfer_batch_invariant",
                    quant_name,
                )
            # 128x128 block FP8 whose TP shard splits 128-wide blocks (e.g.
            # moe_intermediate_size=1536 at tp_size=8 -> shard=192) stays on
            # Triton under auto, while 128-aligned tp_size=4 (shard=384) uses BI.
            blk_fp8_1536 = {
                **moe_extra,
                "moe_intermediate_size": 1536,
                "quantization_config": {
                    "quant_method": "fp8",
                    "weight_block_size": [128, 128],
                },
            }
            tp4_aligned = self._construct(
                "Qwen3MoeForCausalLM",
                "qwen3_moe",
                config_extra=blk_fp8_1536,
                tp_size=4,
                enable_deterministic_inference=True,
            )
            self.assertEqual(
                self._resolved(tp4_aligned, "moe_runner_backend"),
                "flashinfer_batch_invariant",
            )
            tp8_unaligned = self._construct(
                "Qwen3MoeForCausalLM",
                "qwen3_moe",
                config_extra=blk_fp8_1536,
                tp_size=8,
                enable_deterministic_inference=True,
            )
            self.assertEqual(
                self._resolved(tp8_unaligned, "moe_runner_backend"), "triton"
            )
            glm4_tp8_unaligned = self._construct(
                "Glm4MoeForCausalLM",
                "qwen3_moe",
                config_extra=blk_fp8_1536,
                tp_size=8,
                enable_deterministic_inference=True,
            )
            self.assertNotEqual(
                self._resolved(glm4_tp8_unaligned, "moe_runner_backend"),
                "flashinfer_batch_invariant",
            )

            # Per-tensor static FP8 and modelopt_fp8 resolve auto -> triton, and
            # accept explicit flashinfer_batch_invariant.
            pt_fp8_extra = {
                **moe_extra,
                "quantization_config": {
                    "quant_method": "fp8",
                    "activation_scheme": "static",
                },
            }
            pt_fp8_auto = self._construct(
                "Qwen3MoeForCausalLM",
                "qwen3_moe",
                config_extra=pt_fp8_extra,
                enable_deterministic_inference=True,
            )
            self.assertEqual(
                self._resolved(pt_fp8_auto, "moe_runner_backend"), "triton"
            )
            modelopt_fp8_auto = self._construct(
                "Qwen3MoeForCausalLM",
                "qwen3_moe",
                config_extra=moe_extra,
                quantization="modelopt_fp8",
                enable_deterministic_inference=True,
            )
            self.assertEqual(
                self._resolved(modelopt_fp8_auto, "moe_runner_backend"), "auto"
            )
            from sglang.srt.layers.quantization import QUANTIZATION_METHODS
            from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config

            with patch.dict(QUANTIZATION_METHODS, {"mxfp4": Mxfp4Config}):
                for quant_name in ("modelopt_fp8", "mxfp4"):
                    q_exp = self._construct(
                        "Qwen3MoeForCausalLM",
                        "qwen3_moe",
                        config_extra=moe_extra,
                        quantization=quant_name,
                        enable_deterministic_inference=True,
                        moe_runner_backend="flashinfer_batch_invariant",
                    )
                    self.assertEqual(
                        self._resolved(q_exp, "moe_runner_backend"),
                        "flashinfer_batch_invariant",
                        quant_name,
                    )
            # Fused compressed-tensors mxfp4-pack-quantized (e.g. Kimi-K3) delegates
            # to Mxfp4MoEMethod, so explicit flashinfer_batch_invariant is accepted.
            ct_mxfp4_extra = {
                **moe_extra,
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "mxfp4-pack-quantized",
                    "config_groups": {
                        "group_0": {
                            "format": "mxfp4-pack-quantized",
                            "targets": ["Linear"],
                            "weights": {"num_bits": 4, "type": "float"},
                        }
                    },
                },
            }
            ct_mxfp4_exp = self._construct(
                "Qwen3MoeForCausalLM",
                "qwen3_moe",
                config_extra=ct_mxfp4_extra,
                enable_deterministic_inference=True,
                moe_runner_backend="flashinfer_batch_invariant",
            )
            self.assertEqual(
                self._resolved(ct_mxfp4_exp, "moe_runner_backend"),
                "flashinfer_batch_invariant",
            )
            fp8_fp16 = self._construct(
                "Qwen3MoeForCausalLM",
                "qwen3_moe",
                config_extra=moe_extra,
                dtype="float16",
                quantization="mxfp8",
                enable_deterministic_inference=True,
            )
            self.assertNotEqual(
                self._resolved(fp8_fp16, "moe_runner_backend"),
                "flashinfer_batch_invariant",
            )
            with patch(
                "sglang.srt.batch_invariant_ops.flashinfer_support.has_flashinfer_bi_moe_quant",
                return_value=False,
            ):
                mxfp8_077 = self._construct(
                    "Qwen3MoeForCausalLM",
                    "qwen3_moe",
                    config_extra=moe_extra,
                    quantization="mxfp8",
                    enable_deterministic_inference=True,
                )
                self.assertEqual(
                    self._resolved(mxfp8_077, "moe_runner_backend"), "flashinfer_trtllm"
                )
            ct_fp8_extra = {**moe_extra, "quantization_config": self._FP8_QUANT}
            with self.assertRaisesRegex(ValueError, "supports quantization in"):
                self._construct(
                    "Qwen3MoeForCausalLM",
                    "qwen3_moe",
                    config_extra=ct_fp8_extra,
                    enable_deterministic_inference=True,
                    moe_runner_backend="flashinfer_batch_invariant",
                )

            # Explicit flashinfer_trtllm with deterministic BF16 MoE raises.
            with self.assertRaisesRegex(ValueError, "batch-size dependent"):
                self._construct(
                    "Qwen3MoeForCausalLM",
                    "qwen3_moe",
                    config_extra=moe_extra,
                    enable_deterministic_inference=True,
                    moe_runner_backend="flashinfer_trtllm",
                )

            # Inkling bypasses FusedMoE.forward for unquantized BF16 experts and
            # reads w13_weight directly in checkpoint order, so auto stays off BI
            # and explicit flashinfer_batch_invariant is rejected.
            inkling_extra = {**moe_extra, "local_layer_ids": [0]}
            inkling_det = self._construct(
                "InklingForConditionalGeneration",
                "qwen3_moe",
                config_extra=inkling_extra,
                enable_deterministic_inference=True,
            )
            self.assertEqual(self._resolved(inkling_det, "moe_runner_backend"), "auto")
            with self.assertRaisesRegex(
                ValueError,
                "does not support architecture 'InklingForConditionalGeneration'",
            ):
                self._construct(
                    "InklingForConditionalGeneration",
                    "qwen3_moe",
                    config_extra=inkling_extra,
                    enable_deterministic_inference=True,
                    moe_runner_backend="flashinfer_batch_invariant",
                )

            # Explicit flashinfer_batch_invariant rejects invalid combinations.
            for bad_kwargs, err in (
                (
                    {"enable_deterministic_inference": False},
                    "requires --enable-deterministic-inference",
                ),
                (
                    {
                        "enable_deterministic_inference": True,
                        "tp_size": 2,
                        "ep_size": 2,
                    },
                    "expert parallelism",
                ),
                (
                    {
                        "enable_deterministic_inference": True,
                        "quantization": "awq",
                    },
                    "supports quantization in",
                ),
                (
                    {
                        "enable_deterministic_inference": True,
                        "enable_lora": True,
                        "max_lora_rank": 8,
                        "lora_backend": "triton",
                        "lora_target_modules": ["gate_proj", "down_proj"],
                    },
                    "LoRA targeting MoE expert modules",
                ),
            ):
                with self.subTest(bad_kwargs=bad_kwargs):
                    with self.assertRaisesRegex(ValueError, err):
                        self._construct(
                            "Qwen3MoeForCausalLM",
                            "qwen3_moe",
                            config_extra=moe_extra,
                            moe_runner_backend="flashinfer_batch_invariant",
                            **bad_kwargs,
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

    @patch.object(
        qwen3_vl_module,
        "large_hopper_qwen3_vl_model_type",
        return_value="qwen3_vl",
    )
    def test_only_the_gpu_embedding_cache_gives_up_cuda_ipc(self, _mock_model_type):
        """The preprocess cache holds host copies, so turning it on keeps the
        GPU feature transport; the GPU embedding cache still turns it off."""
        updates = qwen3_vl_module._qwen3vl_hopper_serving_overrides(
            self._args(mm_preprocess_cache_size_mb=4096), None
        )
        self.assertEqual(updates["mm_feature_transport"], "cuda_ipc")
        self.assertEqual(envs.SGLANG_MM_FEATURE_CACHE_MB.get(), 3 * 1024)

        envs.SGLANG_MM_FEATURE_CACHE_MB.clear()
        envs.SGLANG_VLM_CACHE_SIZE_MB.set(1024)
        updates = qwen3_vl_module._qwen3vl_hopper_serving_overrides(
            self._args(mm_preprocess_cache_size_mb=4096), None
        )
        self.assertNotIn("mm_feature_transport", updates)
        self.assertFalse(envs.SGLANG_MM_FEATURE_CACHE_MB.is_set())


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


class TestUnlimitedOCRAscendOverrides(CustomTestCase):
    def test_npu_declarations_pass_publish_gate_without_mutating_inputs(self):
        from sglang.srt.arg_groups.model_overrides import unlimited_ocr
        from sglang.srt.server_args import ServerArgs

        args = ServerArgs(model_path="dummy")
        hf_config = SimpleNamespace(architectures=["UnlimitedOCRForCausalLM"])
        for is_npu in (False, True):
            with (
                self.subTest(is_npu=is_npu),
                patch.object(
                    unlimited_ocr,
                    "get_platform",
                    return_value=SimpleNamespace(is_npu=is_npu),
                ),
            ):
                declarations = collect_model_override_declarations(
                    "UnlimitedOCRForCausalLM", args, hf_config
                )
                # Returning a computed graph config here previously rejected
                # every startup before the model could load its weights.
                validate_declarations(args, declarations)
                updates = dict(
                    field
                    for _, declaration in declarations
                    for field in declaration.items()
                )
                self.assertEqual(updates, {})
        self.assertFalse(args.disable_hybrid_swa_memory)
        self.assertFalse(args.disable_radix_cache)


class TestStep5Overrides(CustomTestCase):
    def _overrides(self, **options):
        from sglang.srt.arg_groups.model_overrides.step5 import _step5_overrides

        args = SimpleNamespace(
            **{
                "kv_cache_dtype": "auto",
                "speculative_algorithm": None,
                "speculative_eagle_topk": None,
                "speculative_num_steps": None,
                "speculative_num_draft_tokens": None,
                "enable_hierarchical_cache": False,
                "disaggregation_mode": "null",
                "pp_size": 1,
                "attn_dp_size": 1,
                "moe_a2a_backend": "none",
                "enable_eplb": False,
                "tp_size": 4,
                "moe_dense_tp_size": None,
                "cuda_graph_config": SimpleNamespace(
                    prefill=SimpleNamespace(backend="breakable")
                ),
                "language_model_only": True,
                "page_size": None,
                "boundary_reduction": "auto",
                "attention_backend": None,
                "prefill_attention_backend": None,
                "decode_attention_backend": None,
                "moe_runner_backend": "auto",
                **options,
            }
        )
        text_config = SimpleNamespace(num_nextn_predict_layers=3)
        hf_config = SimpleNamespace(
            architectures=["Step5ForConditionalGeneration"],
            get_text_config=lambda: text_config,
        )
        with override_platform(is_cuda=True, device_sm=100, is_sm100=True):
            return _step5_overrides(args, hf_config)

    def test_triton_on_both_phase_flags_is_accepted(self):
        overrides = self._overrides(
            prefill_attention_backend="triton", decode_attention_backend="triton"
        )
        self.assertEqual(overrides["attention_backend"], "triton")

    def test_non_triton_phase_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "triton"):
            self._overrides(attention_backend="triton", decode_attention_backend="fa4")

    def test_fp8_kv_cache_is_accepted(self):
        self._overrides(kv_cache_dtype="fp8_e4m3")
        self._overrides(
            kv_cache_dtype="fp8_e4m3", speculative_draft_kv_cache_dtype="fp8_e4m3"
        )
        with self.assertRaisesRegex(ValueError, "--kv-cache-dtype"):
            self._overrides(kv_cache_dtype="fp8_e5m2")
        with self.assertRaisesRegex(ValueError, "--quantization-param-path"):
            self._overrides(
                kv_cache_dtype="fp8_e4m3", quantization_param_path="/tmp/scales.json"
            )
        for draft_kv in ("bf16", "auto"):
            with self.assertRaisesRegex(
                ValueError, "--speculative-draft-kv-cache-dtype"
            ):
                self._overrides(
                    kv_cache_dtype="fp8_e4m3",
                    speculative_draft_kv_cache_dtype=draft_kv,
                )

    def test_eplb_is_rejected_at_startup(self):
        with self.assertRaisesRegex(ValueError, "--enable-eplb"):
            self._overrides(enable_eplb=True)

    def test_dense_tp_narrower_than_tp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "--moe-dense-tp-size"):
            self._overrides(moe_dense_tp_size=1)
        self._overrides(moe_dense_tp_size=4)

    def test_full_prefill_graph_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "--cuda-graph-backend-prefill"):
            self._overrides(
                cuda_graph_config=SimpleNamespace(
                    prefill=SimpleNamespace(backend="full")
                )
            )

    def test_eagle_turns_on_multi_layer_mtp(self):
        for algorithm in ("EAGLE", "eagle", "nextn"):
            with self.subTest(algorithm=algorithm):
                overrides = self._overrides(
                    speculative_algorithm=algorithm,
                    speculative_eagle_topk=1,
                    speculative_num_steps=3,
                    speculative_num_draft_tokens=4,
                )
                self.assertTrue(overrides["enable_multi_layer_eagle"])
        self.assertNotIn("enable_multi_layer_eagle", self._overrides())

    def test_mtp_rejects_unsupported_draft_shapes(self):
        for options in (
            dict(speculative_num_steps=2),
            dict(speculative_eagle_topk=1),
            dict(
                speculative_eagle_topk=2,
                speculative_num_steps=3,
                speculative_num_draft_tokens=4,
            ),
            dict(
                speculative_eagle_topk=1,
                speculative_num_steps=4,
                speculative_num_draft_tokens=5,
            ),
            dict(
                speculative_eagle_topk=1,
                speculative_num_steps=3,
                speculative_num_draft_tokens=8,
            ),
        ):
            with self.subTest(**options), self.assertRaises(ValueError):
                self._overrides(speculative_algorithm="EAGLE", **options)
        with self.assertRaisesRegex(ValueError, "EAGLE"):
            self._overrides(speculative_algorithm="NGRAM")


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

        from sglang.srt.arg_groups.memory_hook import (
            handle_gpu_memory_settings,
            handle_mem_fraction_static,
        )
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
                args._raw_input = {"mem_fraction_static": None}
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
                    handle_mem_fraction_static(args)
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

    def _write_decision_files(self, root):
        (root / "decision.json").write_text(
            json.dumps(
                dict(
                    labels={kind: ["A", "B"] for kind in ("choice", "score", "noul")},
                    max_questions=512,
                    max_input_tokens=131072,
                    max_candidates_per_read=2,
                )
            )
        )
        (root / "decision_template.jinja").write_text(
            "{{ decision_content }}<SPECIAL_100>"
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
            self._write_decision_files(root)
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

    def _decision_inputs(self):
        config = SimpleNamespace(is_causal=False, sliding_window=None)
        args = SimpleNamespace(
            dllm_algorithm=None,
            speculative_algorithm=None,
            enable_prefill_cp=False,
            attn_cp_size=1,
            dcp_size=1,
        )
        return config, args

    def _decision_overrides(self, args, config):
        return collect_model_override_declarations("NemotronForDecision", args, config)

    def test_registered_guard_accepts_both_supported_attention_layouts(self):
        config = SimpleNamespace(
            is_causal=False,
            sliding_window=None,
            state_end_token_id=101,
            decision_attention_layout="state_sees_own_question",
        )
        for device, is_cuda, flashinfer in (
            ("cuda", True, True),
            ("cuda", True, False),
            ("xpu", False, True),
            ("cpu", True, True),
        ):
            args = SimpleNamespace(
                device=device,
                dllm_algorithm=None,
                speculative_algorithm=None,
                attn_cp_size=1,
                dcp_size=1,
            )
            with (
                self.subTest(device=device, is_cuda=is_cuda, flashinfer=flashinfer),
                override_platform(is_cuda=is_cuda, is_hip=False),
                patch(
                    "sglang.srt.configs.nemotron_decision.is_flashinfer_available",
                    return_value=flashinfer,
                ),
            ):
                config.decision_attention_layout = "state_sees_own_question"
                self.assertFalse(self._decision_overrides(args, config))
                config.decision_attention_layout = "state_sees_no_questions"
                if device == "cuda" and flashinfer:
                    self.assertFalse(self._decision_overrides(args, config))
                else:
                    with self.assertRaisesRegex(
                        ValueError, "require CUDA and FlashInfer"
                    ):
                        self._decision_overrides(args, config)
                self.assertFalse(
                    collect_model_override_declarations(
                        "Ministral3ForCausalLM", args, config
                    )
                )

    def test_registered_guard_rejects_generation_modes(self):
        config, args = self._decision_inputs()
        self.assertEqual(self._decision_overrides(args, config), [])
        for field, value in (
            ("dllm_algorithm", "LowConfidence"),
            ("speculative_algorithm", "EAGLE"),
        ):
            with self.subTest(field=field):
                invalid = SimpleNamespace(**{**vars(args), field: value})
                with self.assertRaisesRegex(ValueError, "one bidirectional read"):
                    self._decision_overrides(invalid, config)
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
                        self._decision_overrides(allowed, config),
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
                        self._decision_overrides(invalid, config)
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
            self._write_decision_files(root)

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


class TestDeepseekV4HybridNvfp4MoeRunner(CustomTestCase):
    def _overrides(self, arch, *, hybrid=True, moe_runner_backend="auto"):
        from sglang.srt.arg_groups.model_overrides.deepseek_v4 import (
            _deepseek_v4_overrides,
        )

        server_args = SimpleNamespace(
            device="cpu" if arch == "cpu" else "cuda",
            swa_full_tokens_ratio=0.5,
            mm_enable_dp_encoder=None,
            moe_a2a_backend="none",
            moe_runner_backend=moe_runner_backend,
            _model_config=SimpleNamespace(
                is_fp4_experts=True,
                nvfp4_moe_meta={"group_size": 16} if hybrid else None,
            ),
        )
        hf_config = SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
        with (
            envs.SGLANG_DSV4_FP4_DEQUANT.override(False),
            override_platform(
                is_cuda=arch != "hip",
                is_hip=arch == "hip",
                is_sm90=arch == "sm90",
                is_sm100=arch in ("sm100", "sm103"),
                is_sm110=arch == "sm110",
                is_sm120=arch in ("sm120", "sm121"),
            ),
        ):
            return _deepseek_v4_overrides(server_args, hf_config)

    def test_hybrid_runner_follows_the_architecture(self):
        for arch, runner in (
            ("sm90", "flashinfer_cutlass"),
            ("sm100", "flashinfer_trtllm_routed"),
            ("sm103", "flashinfer_trtllm_routed"),
            ("sm110", "flashinfer_cutlass"),
            ("sm120", "flashinfer_cutlass"),
            ("sm121", "flashinfer_cutlass"),
            ("hip", "flashinfer_trtllm_routed"),
            ("cpu", "flashinfer_trtllm_routed"),
        ):
            with self.subTest(arch=arch):
                self.assertEqual(self._overrides(arch)["moe_runner_backend"], runner)

    def test_sm90_mxfp4_keeps_its_own_runner(self):
        overrides = self._overrides("sm90", hybrid=False)
        self.assertEqual(overrides["moe_runner_backend"], "flashinfer_mxfp4")

    def test_explicit_backend_is_respected(self):
        for arch in ("sm90", "sm120"):
            with self.subTest(arch=arch):
                overrides = self._overrides(arch, moe_runner_backend="marlin")
                self.assertNotIn("moe_runner_backend", overrides)


class TestErgoServingBundle(CustomTestCase):
    def test_defaults_and_explicit_overrides(self):
        from sglang.srt.server_args import ServerArgs

        cases = [(True, None, None, True), (False, None, None, False)]
        cases += [(True, "none", None, False), (True, "outlines", None, False)]
        cases += [(True, "none", True, True), (True, None, False, False)]
        target = "sglang.srt.arg_groups.model_overrides.ergo.get_tokenizer"
        ks = "reasoning_parser tool_call_parser default_chat_template_kwargs "
        ks += "grammar_backend enable_strict_thinking moe_runner_backend "
        ks += "moe_a2a_backend speculative_draft_kv_cache_dtype"
        for control, gb, strict, expected_strict in cases:
            ex = strict is not None
            tok = SimpleNamespace(control_protocol=object() if control else None)
            with (
                self.subTest(c=control, g=gb, s=strict),
                patch(target, return_value=tok),
            ):
                dkv = "fp8_e4m3" if ex else None
                kw = {"enable_strict_thinking": strict} if ex else {}
                kw |= {"ep_size": 4, "speculative_algorithm": "DSPARK"}
                kw |= {"grammar_backend": gb, "speculative_draft_kv_cache_dtype": dkv}
                sa = ServerArgs(model_path="dummy", **kw)
                sa.resolve_once()
                decls = collect_model_override_declarations("ErgoForCausalLM", sa, None)
                validate_declarations(sa, decls)
                sa._resolved_overrides.extend(decls)
                vals = ["ergo", "ergo", {"thinking": True}, gb or "xgrammar"]
                vals += [expected_strict, "deep_gemm", "deepep_v2", dkv or "bf16"]
                self.assertEqual([resolution_result(sa, k) for k in ks.split()], vals)

    def test_nvfp4_uses_flashinfer_with_all_reduce_ep(self):
        for name in ("layers.1.feed_forward.experts", "layers.1.experts"):
            with self.subTest(expert_path=name):
                self._assert_nvfp4_backend(name)

    def _assert_nvfp4_backend(self, expert_path):
        hf_config = SimpleNamespace(
            quantization_config={
                "quant_method": "modelopt_mixed",
                "quantized_layers": {
                    expert_path: {"quant_algo": "NVFP4"},
                    "layers.1.attention.qkv_proj": {"quant_algo": "FP8"},
                },
            },
        )
        sa = ServerArgs(model_path="dummy", ep_size=4, skip_tokenizer_init=True)
        sa.resolve_once()
        with override_platform(is_sm100=True):
            decls = collect_model_override_declarations(
                "ErgoForCausalLM", sa, hf_config
            )
        validate_declarations(sa, decls)
        sa._resolved_overrides.extend(decls)
        self.assertEqual(
            resolution_result(sa, "moe_runner_backend"), "flashinfer_trtllm"
        )
        self.assertEqual(resolution_result(sa, "moe_a2a_backend"), "none")


# Re-homed from test_mxfp8_moe_runner_backend.py, a ROCm-side file that
# #53964 removed from the tree as a 90-line deletion. The gate under test lives in arg_groups/overrides.py
# alongside the passes this file already covers.


@contextlib.contextmanager
def _platform(*, is_hip: bool, is_gfx95: bool = False, arch: str = "none"):
    """gfx95 is read straight from utils.device, not through the platform
    probes, so it is patched where overrides.py imported it.

    Every case pins the Blackwell probes rather than letting them answer from
    the runner's machine: `override_platform` only replaces the facts it is
    given, so an unpinned case would resolve flashinfer_trtllm on a CPU runner
    and be refused on a consumer-Blackwell host.
    """
    facts = {"is_hip": is_hip, "is_npu": False, "is_cuda": not is_hip}
    facts.update(_ARCHES[arch])
    with override_platform(**facts):
        with patch(
            "sglang.srt.arg_groups.overrides.is_gfx95_supported",
            return_value=is_gfx95,
        ):
            yield


# The platform answers this pass reads. device_sm is major*10+minor, the same
# number nvidia-smi prints as a compute capability (12.0 -> 120). "none" is any
# device outside the Blackwell families, which is what ROCm answers too.
_ARCHES = {
    "none": dict(is_sm100=False, is_sm110=False, is_sm120=False, device_sm=0),
    "sm90": dict(is_sm100=False, is_sm110=False, is_sm120=False, device_sm=90),
    "sm100": dict(is_sm100=True, is_sm110=False, is_sm120=False, device_sm=100),
    "sm103": dict(is_sm100=True, is_sm110=False, is_sm120=False, device_sm=103),
    "sm107": dict(is_sm100=True, is_sm110=False, is_sm120=False, device_sm=107),
    "sm110": dict(is_sm100=False, is_sm110=True, is_sm120=False, device_sm=110),
    "sm120": dict(is_sm100=False, is_sm110=False, is_sm120=True, device_sm=120),
    "sm121": dict(is_sm100=False, is_sm110=False, is_sm120=True, device_sm=121),
}


def _resolve(
    backend: str,
    quantization: str = "mxfp8",
    *,
    experts: int = 256,
    text_config: Optional[dict] = None,
) -> str:
    """Run the pass and return the backend it resolves to. The pass declares
    only what it changes, so an empty declaration means the request survived.

    moe_a2a_backend is "none" throughout: the pass reads it to pick the default
    (flashinfer_megamoe a2a forces a matching runner), and that interaction is
    out of scope here.

    The device gate asks `has_routed_experts` about the checkpoint, so the fixture
    supplies the configuration a resolved record carries. `experts=0` is a dense
    checkpoint; `text_config` replaces the text config outright for the families
    that declare experts another way.
    """
    if text_config is None:
        text_config = {} if experts == 0 else {"num_experts": experts}
    if isinstance(text_config, dict):
        text_config = SimpleNamespace(**text_config)
    hf_text_config = text_config
    view = ResolvedView(
        SimpleNamespace(
            moe_runner_backend=backend,
            quantization=quantization,
            moe_a2a_backend="none",
            _model_config=SimpleNamespace(
                hf_text_config=hf_text_config, hf_config=hf_text_config
            ),
        )
    )
    declared = _moe_runner_backend_quant_constraints(view)
    return declared.get("moe_runner_backend", backend)


class TestMxfp8TrtllmDeviceConstraint(CustomTestCase):
    """flashinfer's trtllm-gen MoE dispatches no cubin on consumer Blackwell, so on
    SM110/SM120/SM121 the mxfp8 default must be refused at startup rather than
    resolving to a backend that fails mid-forward."""

    _REFUSAL = "for lack of a runnable cubin"

    def test_refused_on_devices_without_trtllm_moe_cubins(self):
        for arch in ("sm110", "sm120", "sm121"):
            for backend in ("auto", "flashinfer_trtllm", "flashinfer_trtllm_routed"):
                with self.subTest(arch=arch, backend=backend):
                    with _platform(is_hip=False, arch=arch):
                        with self.assertRaisesRegex(ValueError, self._REFUSAL):
                            _resolve(backend)

    def test_a_dense_checkpoint_is_not_refused_for_a_runner_it_never_builds(self):
        # The pass resolves the MoE runner for every mxfp8 launch, so a dense
        # checkpoint reaches the same `auto` -> flashinfer_trtllm answer on
        # consumer Blackwell. Nothing instantiates a FusedMoE layer there, so the
        # missing cubin cannot be hit and the launch must keep its current
        # answer. `num_experts` is the spelling Qwen3 and the other
        # `getattr(config, "num_experts")` families leave absent on a dense config.
        for arch in ("sm110", "sm120", "sm121"):
            with self.subTest(arch=arch):
                with _platform(is_hip=False, arch=arch):
                    self.assertEqual(_resolve("auto", experts=0), "flashinfer_trtllm")
                    self.assertEqual(
                        _resolve("flashinfer_trtllm", experts=0), "flashinfer_trtllm"
                    )

    def test_the_shared_predicate_decides_the_families_that_spell_it_differently(self):
        # The gate delegates to `has_routed_experts`, the check LoRA MoE routing
        # already needed. Some dense checkpoints still declare an expert count, and
        # some routed ones spell the field a name a three-field probe never sees.
        cases = (
            ("num_experts only", {"num_experts": 8}, True),
            ("deepseek spelling", {"n_routed_experts": 256}, True),
            ("mixtral spelling", {"num_local_experts": 8}, True),
            ("step3.5 spelling", {"moe_num_experts": 48}, True),
            # ERNIE 4.5 VL spells the same field as a per-tower list, so a probe
            # that only accepts an int reads it as a dense config.
            ("ernie45 vl list spelling", {"moe_num_experts": [64, 8]}, True),
            # Round five: one expert is not automatically dense. Only HunYuan's own
            # model code calls a count of one dense, so the bar moves by family --
            # every other family still builds `FusedMoE` and must stay refused.
            ("single expert still builds (qwen3 shape)", {"num_experts": 1}, True),
            ("ernie45 vl [1, 1] still builds", {"moe_num_experts": [1, 1]}, True),
            (
                "dense hunyuan [1, 1]",
                {
                    "architectures": ["HunYuanDenseV1ForCausalLM"],
                    "num_experts": [1, 1],
                },
                False,
            ),
            (
                "moe hunyuan [4, 4]",
                {"architectures": ["HunYuanMoEV1ForCausalLM"], "num_experts": [4, 4]},
                True,
            ),
            # Round six: Bailing does the same thing HunYuan does -- both
            # bailing_moe_linear.py and bailing_moe_v3.py take
            # `if self.expert_num == 1` to a dense BailingMLP.
            (
                "bailing v2.5 single expert is dense",
                {"architectures": ["BailingMoeV2_5ForCausalLM"], "num_experts": 1},
                False,
            ),
            (
                "bailing v3 single expert is dense",
                {"architectures": ["BailingMoeV3ForCausalLM"], "num_experts": 1},
                False,
            ),
            (
                "bailing v3 real expert count still refused",
                {"architectures": ["BailingMoeV3ForCausalLM"], "num_experts": 128},
                True,
            ),
            # Round seven: bailing_moe.py has no `expert_num == 1` branch, so these
            # two build FusedMoE at one expert and must NOT share the exemption.
            (
                "bailing v1 single expert still builds",
                {"architectures": ["BailingMoeForCausalLM"], "num_experts": 1},
                True,
            ),
            (
                "bailing v2 single expert still builds",
                {"architectures": ["BailingMoeV2ForCausalLM"], "num_experts": 1},
                True,
            ),
            # The arches that only *import* the v3 layer inherit the dense branch:
            # bailing_mm_v3.py takes BailingMoeV3ForCausalLM and
            # bailing_moe_nextn.py takes BailingMoELinearDecoderLayer itself.
            (
                "bailing v3 vl inherits dense branch",
                {
                    "architectures": ["BailingMoeV3VLForConditionalGeneration"],
                    "num_experts": 1,
                },
                False,
            ),
            (
                "bailing nextn inherits dense branch",
                {
                    "architectures": ["BailingMoeForCausalLMNextN"],
                    "num_experts": 1,
                },
                False,
            ),
            ("all-zero expert list", {"moe_num_experts": [0, 0]}, False),
            (
                "ernie45 vl with use_moe false",
                {"moe_num_experts": [8, 2], "use_moe": False},
                False,
            ),
            ("gemma4 without the moe block", {"model_type": "gemma4"}, False),
            (
                "gemma4 with the moe block",
                {"model_type": "gemma4", "enable_moe_block": True},
                True,
            ),
        )
        for label, cfg, refused in cases:
            with self.subTest(case=label):
                with _platform(is_hip=False, arch="sm120"):
                    if refused:
                        with self.assertRaisesRegex(ValueError, self._REFUSAL):
                            _resolve("auto", text_config=cfg)
                    else:
                        self.assertEqual(
                            _resolve("auto", text_config=cfg), "flashinfer_trtllm"
                        )

    def test_dense_nemotron_h_is_not_refused_although_its_config_carries_a_count(self):
        # The real config defaults `n_routed_experts` to 8 even when no layer block
        # is `moe`, which is exactly the shape a field probe gets wrong.
        from sglang.srt.configs.nemotron_h import NemotronHConfig

        dense = NemotronHConfig(layers_block_type=["mamba", "mlp", "attention"] * 2)
        routed = NemotronHConfig(
            layers_block_type=["mamba", "mlp", "attention", "moe"] * 2
        )
        self.assertEqual(dense.n_routed_experts, 8)
        self.assertNotIn("moe", dense.layers_block_type)
        self.assertIn("moe", routed.layers_block_type)
        for name, cfg, refused in (
            ("dense", dense, False),
            ("routed", routed, True),
        ):
            with self.subTest(nemotron=name):
                with _platform(is_hip=False, arch="sm120"):
                    if refused:
                        with self.assertRaisesRegex(ValueError, self._REFUSAL):
                            _resolve("auto", text_config=cfg)
                    else:
                        self.assertEqual(
                            _resolve("auto", text_config=cfg), "flashinfer_trtllm"
                        )

    def test_accepted_on_the_sm100_family(self):
        for arch in ("sm100", "sm103", "sm107"):
            with self.subTest(arch=arch):
                with _platform(is_hip=False, arch=arch):
                    self.assertEqual(_resolve("auto"), "flashinfer_trtllm")
                    self.assertEqual(
                        _resolve("flashinfer_trtllm_routed"),
                        "flashinfer_trtllm_routed",
                    )

    def test_names_outside_the_choices_are_refused_after_the_override(self):
        # The device check reads the backend this pass resolved to, not the name the
        # request carried, so an off-list name takes the existing device-free warning
        # first and lands in the same refusal rather than being warned into a runner
        # that has no cubins on the device. flashinfer_cutlass is the name worth
        # pinning: it is what this pass resolves modelopt_fp4 to on SM120, but it is
        # not in MXFP8_MOE_RUNNER_BACKEND_CHOICES, so for mxfp8 it is off-list too.
        for arch in ("sm110", "sm120", "sm121"):
            for backend in ("triton", "marlin", "flashinfer_cutlass"):
                with self.subTest(arch=arch, backend=backend):
                    with _platform(is_hip=False, arch=arch):
                        with self.assertRaisesRegex(ValueError, self._REFUSAL):
                            _resolve(backend)

        # Off consumer Blackwell the override keeps answering as it did.
        for backend in ("triton", "marlin", "flashinfer_cutlass"):
            with self.subTest(arch="sm90", backend=backend):
                with _platform(is_hip=False, arch="sm90"):
                    self.assertEqual(_resolve(backend), "flashinfer_trtllm")

    def test_accepted_where_the_default_is_not_trtllm(self):
        # Hopper answers the same question the way it did before: this arm has no
        # trtllm-device check, so only a request naming a trtllm backend is in
        # range, and neither is refused on a device this pass never defaults to
        # trtllm for.
        for backend in ("auto", "flashinfer_trtllm", "cutlass", "deep_gemm"):
            with self.subTest(arch="sm90", backend=backend):
                with _platform(is_hip=False, arch="sm90"):
                    _resolve(backend)

    def test_non_trtllm_backends_keep_working_on_consumer_blackwell(self):
        # The gate fires on the resolved backend, not on the device: asking for a
        # runner that is not trtllm-gen must stay untouched on SM120. The names come
        # from the same list this pass consults, because it moves: #60094 dropped
        # "cutlass" from it and added two entries, and a hard-coded pair drifted the
        # day that landed.
        from sglang.srt.arg_groups.choices import MXFP8_MOE_RUNNER_BACKEND_CHOICES

        others = [
            name
            for name in MXFP8_MOE_RUNNER_BACKEND_CHOICES
            if not name.startswith("flashinfer_trtllm")
        ]
        self.assertTrue(others)
        for backend in others:
            with self.subTest(backend=backend):
                with _platform(is_hip=False, arch="sm120"):
                    self.assertEqual(_resolve(backend), backend)

    def test_a_dropped_choice_redirects_into_the_refused_runner(self):
        # What #60094 made worse: "cutlass" is no longer in the MXFP8 choices, so an
        # explicit request for it is not rejected as a bad name -- the pass overrides
        # it to the mxfp8 default, which on CUDA is flashinfer_trtllm. On consumer
        # Blackwell that lands the run on a runner with no cubin, so this gate turns a
        # silent redirect into a startup refusal naming what was asked for.
        with _platform(is_hip=False, arch="sm120"):
            with self.assertRaises(ValueError) as ctx:
                _resolve("cutlass")
        self.assertIn("flashinfer_trtllm", str(ctx.exception))

    def test_megamoe_default_is_untouched_on_consumer_blackwell(self):
        # moe_a2a_backend == flashinfer_megamoe selects a different default
        # entirely, and that path stays accepted on SM120.
        view = ResolvedView(
            SimpleNamespace(
                moe_runner_backend="auto",
                quantization="mxfp8",
                moe_a2a_backend="flashinfer_megamoe",
            )
        )
        with _platform(is_hip=False, arch="sm120"):
            self.assertEqual(
                _moe_runner_backend_quant_constraints(view),
                {"moe_runner_backend": "flashinfer_megamoe"},
            )

    def test_rocm_is_untouched(self):
        # gfx95 resolves to triton and non-gfx95 ROCm still lands on
        # flashinfer_trtllm, which this gate must not touch: it keys on the CUDA
        # Blackwell probes, and ROCm answers neither.
        with _platform(is_hip=True, is_gfx95=True):
            self.assertEqual(_resolve("auto"), "triton")
        with _platform(is_hip=True, is_gfx95=False):
            self.assertEqual(_resolve("auto"), "flashinfer_trtllm")

    def test_other_quantizations_are_untouched(self):
        with _platform(is_hip=False, arch="sm120"):
            self.assertEqual(
                _resolve("flashinfer_trtllm", quantization="fp8"), "flashinfer_trtllm"
            )


class TestJinaOCRDtypeGuard(CustomTestCase):
    def test_dtype_and_parallelism(self):
        from sglang.srt.configs.deepseek_ocr import DeepseekVLV2Config

        arch = "JinaOCRForCausalLM"
        config = DeepseekVLV2Config(
            architectures=[arch], language_config={"torch_dtype": "bfloat16"}
        )

        def declare(**kwargs):
            args = ServerArgs(model_path="dummy", tp_size=2, **kwargs)
            args.resolve_once()
            collect_model_override_declarations(arch, args, config)

        declare(dtype="auto")
        declare(dtype="bfloat16", dp_size=2)
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            declare(dtype="float16")
        with patch("torch.cuda.get_device_capability", return_value=(7, 5)):
            with self.assertRaisesRegex(ValueError, "sm80"):
                declare(device="cuda")
        with self.assertRaisesRegex(ValueError, "DP attention"):
            declare(attn_dp_size=2)


if __name__ == "__main__":
    unittest.main()
