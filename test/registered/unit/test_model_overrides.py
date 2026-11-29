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
from unittest.mock import Mock, patch

from transformers import PretrainedConfig

from sglang.srt.arg_groups import model_override_base as base_module
from sglang.srt.arg_groups import overrides as overrides_module
from sglang.srt.arg_groups.arg_utils import A, Arg, resolvable_fields
from sglang.srt.arg_groups.model_override_base import register_model_override
from sglang.srt.arg_groups.model_overrides import gemma4 as gemma4_module
from sglang.srt.arg_groups.model_overrides import minicpm as minicpm_module
from sglang.srt.arg_groups.model_overrides import qwen3_5 as qwen3_5_module
from sglang.srt.arg_groups.model_overrides import qwen3_vl as qwen3_vl_module
from sglang.srt.arg_groups.overrides import (
    collect_model_override_declarations,
    resolution_result,
    validate_declarations,
)
from sglang.srt.configs.minicpm import MiniCPMHybridConfig
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_server_args,
    override_platform,
    reset_context,
)
from sglang.srt.server_args import _declared_default
from sglang.srt.utils.device import is_confidential_compute
from sglang.test.test_utils import CustomTestCase


@contextlib.contextmanager
def _confidential_compute(enabled: bool):
    # is_confidential_compute is lru_cached, so clear it on both edges.
    is_confidential_compute.cache_clear()
    try:
        with envs.SGLANG_FORCE_CONFIDENTIAL_COMPUTE.override(enabled):
            yield
    finally:
        is_confidential_compute.cache_clear()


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

    def test_context_parallel_model_support(self):
        from sglang.srt.arg_groups.parallel_hook import handle_context_parallelism

        cases = (
            ("nemotron_h", 2, False, "Nemotron-H.*--attn-cp-size"),
            ("nemotron_h_puzzle", 2, True, "Nemotron-H.*--attn-cp-size"),
            ("longcat_flash", 2, True, "LongCat-Flash.*--enable-prefill-cp"),
            ("nemotron_h", 1, False, None),
            ("longcat_flash", 1, True, None),
            ("longcat_flash", 2, False, None),
            ("deepseek_v3", 2, True, None),
        )
        for model_type, cp_size, prefill, error in cases:
            with self.subTest(model_type=model_type, cp_size=cp_size, prefill=prefill):
                cfg = self.config(
                    attn_cp_size=cp_size,
                    enable_prefill_cp=prefill,
                    cp_strategy="interleave" if prefill else None,
                )
                hf_config = PretrainedConfig(
                    architectures=["TestModel"], model_type=model_type
                )
                model = SimpleNamespace(
                    hf_config=hf_config,
                    hf_text_config=hf_config,
                    linear_attn_registry_result=None,
                )
                with (
                    patch("sglang.srt.arg_groups.parallel_hook.run_hook"),
                    patch(
                        "sglang.srt.arg_groups.parallel_hook.model_config_of",
                        return_value=model,
                    ),
                    patch("sglang.srt.layers.cp.base.init_cp_strategy") as init_cp,
                ):
                    if error is not None:
                        with self.assertRaisesRegex(ValueError, error):
                            handle_context_parallelism(cfg)
                        init_cp.assert_not_called()
                    else:
                        handle_context_parallelism(cfg)
                        init_cp.assert_called_once_with(
                            enable_prefill_cp=prefill,
                            cp_size=cp_size,
                            cp_strategy=cfg.cp_strategy,
                            cp_kv_layout=None,
                        )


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
                }
            ),
        )


class TestBoundaryReductionDefaults(CustomTestCase):
    def test_defaults_wrappers_and_explicit_policies_reach_runtime(self):
        from unittest.mock import patch

        from sglang.srt.arg_groups.boundary_reduction import resolve_boundary_reduction
        from sglang.srt.arg_groups.overrides import run_post_process_pass
        from sglang.srt.runtime_context import (
            get_exec,
            get_spec,
            publish,
            reset_context,
        )
        from sglang.srt.server_args import ServerArgs

        cases = [
            (SimpleNamespace(architectures=[architecture]), default)
            for architecture, default in (
                ("Qwen3ForCausalLM", "ar"),
                ("Qwen3Model", "ar"),
                ("KimiK3ForConditionalGeneration", "ar"),
                ("KimiK3LinearForCausalLM", "ar"),
                ("MossVLForConditionalGeneration", "ar"),
                ("Qwen4ExpForConditionalGeneration", "ar"),
                ("Qwen4ExpForCausalLMMTP", "ar"),
                ("BailingMoELinearForCausalLM", "rsv"),
                ("BailingMoeV2_5ForCausalLM", "rsv"),
                ("LongcatFlashForCausalLM", "rsv"),
                ("LongcatFlashForCausalLMNextN", "rsv"),
                ("Step3VLForConditionalGeneration", "rsv"),
                ("MiMoV2ForCausalLM", "rs+rsv"),
                ("Qwen3MoeForCausalLM", "rs+rsv"),
                ("OtherModel", "rs+rsv"),
            )
        ]
        for key in ("text_config", "llm_config"):
            for backbone, expected in (("qwen3", "ar"), ("qwen3_moe", "rs+rsv")):
                cases.append(
                    (
                        SimpleNamespace(**{key: SimpleNamespace(model_type=backbone)}),
                        expected,
                    )
                )
        cases.append(
            (
                SimpleNamespace(
                    get_text_config=lambda: SimpleNamespace(model_type="qwen3")
                ),
                "ar",
            )
        )
        for config, default in cases:
            for requested in ("auto", "ar", "rs", "rsv", "rs+rsv"):
                with self.subTest(config=config, requested=requested):
                    reset_context()
                    try:
                        args = ServerArgs(
                            model_path="local-model", boundary_reduction=requested
                        )
                        args._model_config = SimpleNamespace(hf_config=config)
                        with patch(
                            "sglang.srt.arg_groups.pipeline.run_resolution_pipeline",
                            side_effect=lambda record: run_post_process_pass(
                                record, resolve_boundary_reduction
                            ),
                        ):
                            publish(args, role="test")
                        expected = default if requested == "auto" else requested
                        self.assertEqual(get_exec().comm.boundary_reduction, expected)
                        self.assertEqual(
                            get_spec().speculative_boundary_reduction, expected
                        )
                        self.assertEqual(args.boundary_reduction, requested)
                    finally:
                        reset_context()

    def test_independent_draft_and_mtp_resolution(self):
        from unittest.mock import patch

        from sglang.srt.arg_groups.boundary_reduction import resolve_boundary_reduction
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.overrides import run_post_process_pass
        from sglang.srt.server_args import ServerArgs

        for same_model in (False, True):
            for requested in ("auto", "ar", "rs", "rsv", "rs+rsv"):
                args = ServerArgs(
                    model_path="target",
                    boundary_reduction=requested,
                    speculative_algorithm="EAGLE",
                    speculative_draft_model_path="target" if same_model else "draft",
                )
                args._model_config = SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=["MiMoV2ForCausalLM"])
                )
                with patch(
                    "sglang.srt.hf_transformers.get_config",
                    return_value=SimpleNamespace(model_type="qwen3"),
                ) as load:
                    run_post_process_pass(args, resolve_boundary_reduction)
                resolved = resolving_view(args)
                self.assertEqual(
                    resolved.boundary_reduction,
                    "rs+rsv" if requested == "auto" else requested,
                )
                self.assertEqual(
                    resolved.speculative_boundary_reduction,
                    ("rs+rsv" if same_model else "ar")
                    if requested == "auto"
                    else requested,
                )
                self.assertEqual(
                    load.call_count, int(requested == "auto" and not same_model)
                )


class TestDSparkCheckpointConfig(CustomTestCase):
    def test_sample_from_anchor_is_read_from_checkpoint_config(self):
        from sglang.srt.speculative.dspark_components.dspark_config import (
            get_dspark_sample_from_anchor,
        )

        config = SimpleNamespace(
            architectures=["UnrelatedDSparkModel"], sample_from_anchor=False
        )
        self.assertFalse(get_dspark_sample_from_anchor(config))
        self.assertTrue(get_dspark_sample_from_anchor(SimpleNamespace()))


def _hf(quant_method=None, **kw):
    """An hf config that states its own quantization.

    `get_quantization_config(hf_config)` just reads
    `hf_config.quantization_config["quant_method"]`, so a test says what the
    checkpoint is by handing over a config that says it -- rather than stubbing
    the reader in one module and hoping that is the module doing the reading.
    """
    if quant_method is not None:
        kw["quantization_config"] = {"quant_method": quant_method}
    return SimpleNamespace(**kw)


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

    def test_minicpm_disables_radix_cache_only_for_hybrid_layers(self):
        for architecture in ("MiniCPMForCausalLM", "MiniCPMSALAForCausalLM"):
            with self.subTest(architecture=architecture):
                self.assertNotIn(
                    "disable_radix_cache",
                    self._minicpm_overrides(architecture),
                )
                self.assertTrue(
                    self._minicpm_overrides(architecture, sparse_attention=True)[
                        "disable_radix_cache"
                    ]
                )
                self.assertTrue(
                    self._minicpm_overrides(architecture, lightning_attention=True)[
                        "disable_radix_cache"
                    ]
                )

    def test_minicpm_rejects_dp_attention(self):
        for architecture in ("MiniCPMForCausalLM", "MiniCPMSALAForCausalLM"):
            with self.subTest(architecture=architecture):
                with self.assertRaisesRegex(
                    ValueError,
                    "MiniCPM does not support DP attention",
                ):
                    self._minicpm_overrides(
                        architecture,
                        attn_dp_size=2,
                    )

    def test_minicpm_rejects_hierarchical_cache_for_hybrid_models(self):
        for capability in ("sparse_attention", "lightning_attention"):
            with self.subTest(capability=capability):
                with self.assertRaisesRegex(
                    ValueError,
                    "MiniCPM SALA does not support hierarchical cache",
                ):
                    self._minicpm_overrides(
                        "MiniCPMSALAForCausalLM",
                        enable_hierarchical_cache=True,
                        **{capability: True},
                    )

    def test_sparse_minicpm_defaults_to_sparse_attention_backend(self):
        with override_platform(is_blackwell=False):
            for architecture in ("MiniCPMForCausalLM", "MiniCPMSALAForCausalLM"):
                with self.subTest(architecture=architecture):
                    self.assertEqual(
                        self._minicpm_overrides(
                            architecture,
                            sparse_attention=True,
                        )["attention_backend"],
                        "minicpm_flashattn",
                    )

    def test_minicpm_overrides_use_config_capabilities(self):
        args = SimpleNamespace(
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            disaggregation_mode="null",
            attn_dp_size=1,
            ep_join_mode=None,
            enable_hierarchical_cache=False,
            enable_unified_memory=False,
        )
        config = SimpleNamespace(
            has_minicpm_sparse_attention=True,
            has_lightning_layers=False,
        )

        with override_platform(is_blackwell=False):
            overrides = minicpm_module._minicpm_sala_overrides(args, config)

        self.assertTrue(overrides["disable_radix_cache"])
        self.assertEqual(overrides["attention_backend"], "minicpm_flashattn")

    def test_sparse_minicpm_defaults_to_flashinfer_on_blackwell(self):
        with override_platform(is_blackwell=True):
            self.assertEqual(
                self._minicpm_overrides(
                    "MiniCPMSALAForCausalLM",
                    sparse_attention=True,
                )["attention_backend"],
                "minicpm_flashinfer",
            )

    def test_minicpm_preserves_explicit_attention_backend(self):
        overrides = self._minicpm_overrides(
            "MiniCPMSALAForCausalLM",
            sparse_attention=True,
            attention_backend="fa3",
        )
        self.assertNotIn("attention_backend", overrides)

    def test_sparse_minicpm_rejects_pd_disaggregation(self):
        for disaggregation_mode in ("prefill", "decode"):
            with self.subTest(disaggregation_mode=disaggregation_mode):
                with self.assertRaisesRegex(
                    ValueError,
                    "MiniCPM sparse attention does not support PD disaggregation",
                ):
                    self._minicpm_overrides(
                        "MiniCPMSALAForCausalLM",
                        sparse_attention=True,
                        disaggregation_mode=disaggregation_mode,
                    )
        for backend_field in (
            "prefill_attention_backend",
            "decode_attention_backend",
        ):
            with self.subTest(backend_field=backend_field):
                with self.assertRaisesRegex(
                    ValueError,
                    "MiniCPM sparse attention does not support PD disaggregation",
                ):
                    self._minicpm_overrides(
                        "MiniCPMSALAForCausalLM",
                        sparse_attention=True,
                        disaggregation_mode="decode",
                        **{backend_field: "minicpm_flashattn"},
                    )

    def test_minicpm_force_dense_uses_stock_attention_backend(self):
        with envs.SGLANG_MINICPM_FORCE_DENSE.override(True):
            self.assertNotIn(
                "attention_backend",
                self._minicpm_overrides(
                    "MiniCPMSALAForCausalLM",
                    sparse_attention=True,
                ),
            )
            self.assertEqual(
                self._minicpm_overrides(
                    "MiniCPMSALAForCausalLM",
                    sparse_attention=True,
                    attention_backend="minicpm_flashinfer",
                )["attention_backend"],
                "flashinfer",
            )
            with override_platform(is_blackwell=True):
                self.assertEqual(
                    self._minicpm_overrides(
                        "MiniCPMSALAForCausalLM",
                        sparse_attention=True,
                        attention_backend="minicpm_flashattn",
                    )["attention_backend"],
                    "fa4",
                )
            with override_platform(is_blackwell=False):
                split_overrides = self._minicpm_overrides(
                    "MiniCPMSALAForCausalLM",
                    sparse_attention=True,
                    prefill_attention_backend="minicpm_flashattn",
                    decode_attention_backend="minicpm_flashattn",
                )
                self.assertEqual(split_overrides["prefill_attention_backend"], "fa3")
                self.assertEqual(split_overrides["decode_attention_backend"], "fa3")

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

    def test_sm100_leaves_awq_gptq_quantization_to_the_loader(self):
        # ModelConfig converts awq/gptq checkpoints to awq_marlin/gptq_marlin only
        # when --quantization is unset or names a Marlin method; CUDA registers no
        # plain gptq method.
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.layers.quantization.awq import AWQMarlinConfig
        from sglang.srt.layers.quantization.gptq import GPTQMarlinConfig

        checkpoints = {
            "gptq": {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "sym": True,
                "desc_act": False,
            },
            "awq": {
                "quant_method": "awq",
                "bits": 4,
                "group_size": 128,
                "zero_point": True,
                "version": "gemm",
            },
        }
        arches = (
            ("Qwen3MoeForCausalLM", "qwen3_moe"),
            ("Glm4MoeForCausalLM", "glm4_moe"),
            ("DeepseekV3ForCausalLM", "deepseek_v3"),
        )
        for arch, model_type in arches:
            for method, quant_cfg in checkpoints.items():
                with self.subTest(arch=arch, method=method):
                    # Marlin support is probed on the device; answer as a GPU would.
                    with (
                        override_platform(is_sm100=True, is_blackwell=True),
                        patch.object(
                            AWQMarlinConfig,
                            "is_awq_marlin_compatible",
                            side_effect=lambda cfg: cfg["quant_method"] == "awq",
                        ),
                        patch.object(
                            GPTQMarlinConfig,
                            "is_gptq_marlin_compatible",
                            side_effect=lambda cfg: cfg["quant_method"] == "gptq",
                        ),
                    ):
                        sa = self._construct(
                            arch,
                            model_type,
                            config_extra={"quantization_config": quant_cfg},
                        )
                        self.assertIsNone(self._resolved(sa, "quantization"))
                        self.assertEqual(
                            ModelConfig.from_server_args(sa).quantization,
                            f"{method}_marlin",
                        )

    def test_minimax_m3_leaves_awq_gptq_quantization_to_the_loader(self):
        from sglang.srt.arg_groups.model_overrides.minimax_m3 import (
            _minimax_m3_overrides,
        )

        for method in ("awq", "gptq"):
            with (
                self.subTest(method=method),
                override_platform(is_cuda=True, is_hip=False, is_sm100=False),
            ):
                overrides = _minimax_m3_overrides(
                    SimpleNamespace(
                        quantization=None,
                        _quantization_explicitly_unset=False,
                        attention_backend=None,
                        moe_runner_backend="auto",
                        moe_a2a_backend="none",
                        kv_cache_dtype="auto",
                        page_size=None,
                        ep_size=1,
                    ),
                    SimpleNamespace(
                        architectures=["MiniMaxM3SparseForCausalLM"],
                        quantization_config={"quant_method": method},
                    ),
                )
                self.assertNotIn("quantization", overrides)

    def test_mistral_large3_forces_bfloat16(self):
        sa = self._construct("MistralLarge3ForCausalLM", "mistral")
        self.assertEqual(
            self._resolved(sa, "dtype"), "bfloat16"
        )  # materialized at end of resolution
        self.assertIn(
            ("MODEL_OVERRIDES['MistralLarge3ForCausalLM']", {"dtype": "bfloat16"}),
            sa._resolved_overrides,
        )
        self.assertEqual((self._publish(sa), self._leaf("dtype"))[1], "bfloat16")

    def test_user_requested_dtype_is_still_overridden(self):
        # Legacy fidelity: the arch branch overwrote dtype unconditionally,
        # so the declaration must too. The request survives on the record; the
        # projection carries the override.
        sa = self._construct("MistralLarge3ForCausalLM", "mistral", dtype="float16")
        self.assertEqual(self._resolved(sa, "dtype"), "bfloat16")
        self.assertEqual((self._publish(sa), self._leaf("dtype"))[1], "bfloat16")

    def test_control_arch_keeps_pristine_dtype(self):
        sa = self._construct("LlamaForCausalLM", "llama")
        self.assertEqual(self._resolved(sa, "dtype"), "auto")
        self.assertIsNone(self._resolved(sa, "ple_offload_embedding"))
        declared = {f for _s, d in sa._resolved_overrides for f in d}
        self.assertNotIn("dtype", declared)  # no arch declaration for Llama
        # publish still projects the whitelisted leaf with the pristine
        # value: readers only ever read flags.
        self.assertEqual((self._publish(sa), self._leaf("dtype"))[1], "auto")

    def test_qwen4_pd_support_and_remaining_limits(self):
        qwen4 = ("Qwen4ExpForConditionalGeneration", "qwen4_exp")
        with override_platform(is_cuda=True):
            for mode in ("prefill", "decode"):
                with self.subTest(mode=mode):
                    self._construct(*qwen4, disaggregation_mode=mode)

            with self.assertRaisesRegex(ValueError, "enable-unified-memory"):
                self._construct(*qwen4, enable_unified_memory=True)
            with self.assertRaisesRegex(ValueError, "MORI requires --pp-size 1"):
                self._construct(
                    *qwen4,
                    disaggregation_mode="prefill",
                    disaggregation_transfer_backend="mori",
                    pp_size=2,
                )

    def test_qwen4_ple_file_requires_offload(self):
        qwen4 = ("Qwen4ExpForConditionalGeneration", "qwen4_exp")
        with override_platform(is_cuda=True):
            sa = self._construct(
                *qwen4,
                ple_offload_embedding=True,
                ple_offload_backend="file",
                ple_offload_dir="/tmp/ple",
            )
            self.assertEqual(self._resolved(sa, "ple_offload_backend"), "file")
            self.assertEqual(self._resolved(sa, "ple_offload_dir"), "/tmp/ple")
            with self.assertRaisesRegex(ValueError, "requires --ple-offload-embedding"):
                self._construct(
                    *qwen4, ple_offload_embedding=False, ple_offload_backend="file"
                )

    def test_qwen4_ple_offload_default(self):
        qwen4 = ("Qwen4ExpForConditionalGeneration", "qwen4_exp")
        with override_platform(is_cuda=True):
            for kwargs, expected in (
                ({}, True),
                ({"dtype": "float16"}, False),
                ({"ple_offload_embedding": False}, False),
                ({"ple_offload_embedding": False, "cpu_offload_gb": 1}, False),
            ):
                with self.subTest(kwargs=kwargs):
                    self.assertEqual(
                        self._resolved(
                            self._construct(*qwen4, **kwargs),
                            "ple_offload_embedding",
                        ),
                        expected,
                    )
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                self._construct(*qwen4, cpu_offload_gb=1)
        with override_platform(is_cuda=False, is_hip=True):
            self.assertFalse(
                self._resolved(self._construct(*qwen4), "ple_offload_embedding")
            )

    def test_qwen4_fp8_indexer_dtype_platform_gate(self):
        """fp8_e4m3 needs CUDA SM90/SM100 and a compressed QSA indexer. The bf16
        spellings never consult the platform."""
        qwen4 = ("Qwen4ExpForConditionalGeneration", "qwen4_exp")
        compressed = {
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
        }
        with override_platform(is_cuda=True, is_sm100=True):
            sa = self._construct(
                *qwen4, config_extra=compressed, qsa_indexer_dtype="fp8_e4m3"
            )
            self.assertEqual(self._resolved(sa, "qsa_indexer_dtype"), "fp8_e4m3")
            # No compressed indexer fields: no QSA profile, nothing to store in fp8.
            with self.assertRaisesRegex(ValueError, "compressed QSA indexer"):
                self._construct(*qwen4, qsa_indexer_dtype="fp8_e4m3")
        with override_platform(
            is_cuda=False, is_hip=True, is_sm90=False, is_sm100=False
        ):
            with self.assertRaisesRegex(ValueError, "SM90/SM100"):
                self._construct(
                    *qwen4, config_extra=compressed, qsa_indexer_dtype="fp8_e4m3"
                )
            for name in ("auto", "bfloat16"):
                sa = self._construct(
                    *qwen4, config_extra=compressed, qsa_indexer_dtype=name
                )
                self.assertEqual(self._resolved(sa, "qsa_indexer_dtype"), name)

    def test_nemotron3_embedding_rejects_rocm(self):
        """The ROCm default attention backend ignores ENCODER_ONLY layers, so
        Nemotron-3-Embed must fail at startup there, not return causal embeddings."""
        # The checkpoint is a bare Ministral3Model; ModelConfig renames it.
        nemotron3 = ("Ministral3Model", "ministral3")
        embedding_fields = {"is_causal": False, "pooling": "avg"}
        with override_platform(is_cuda=True):
            self._construct(*nemotron3, config_extra=embedding_fields)
        with override_platform(is_cuda=False, is_hip=True):
            with self.assertRaisesRegex(ValueError, "not supported on ROCm"):
                self._construct(*nemotron3, config_extra=embedding_fields)
            # Generative Ministral3 checkpoints are unaffected.
            self._construct(*nemotron3)

    def test_minimax_m2_enables_tf32_matmul(self):
        sa = self._construct("MiniMaxM2ForCausalLM", "llama")
        self.assertTrue(self._resolved(sa, "enable_tf32_matmul"))
        self.assertIn(
            ("_minimax_m2_overrides", {"enable_tf32_matmul": True}),
            sa._resolved_overrides,
        )
        flags = self._publish(sa)
        self.assertTrue(self._leaf("enable_tf32_matmul"))
        self.assertFalse(self._leaf("enable_multi_layer_eagle"))  # the pristine value

    def test_minimax_m2_sm10x_nvfp4_uses_routed_trtllm(self):
        """MiniMax-M2 NVFP4 auto must avoid the unsupported plain TRT-LLM path."""
        # Every module that asks: the attention handler validates what the
        # override family picks, and each holds its own import.
        with override_platform(is_sm100=True), override_platform(is_sm100=True):
            explicit = self._construct(
                "MiniMaxM2ForCausalLM",
                "llama",
                quantization="modelopt_fp4",
                moe_runner_backend="flashinfer_cutlass",
            )
            non_nvfp4 = self._construct(
                "MiniMaxM2ForCausalLM", "llama", quantization="fp8"
            )
            nvfp4 = self._construct(
                "MiniMaxM2ForCausalLM", "llama", quantization="modelopt_fp4"
            )

        self.assertEqual(
            self._resolved(explicit, "moe_runner_backend"), "flashinfer_cutlass"
        )
        self.assertEqual(self._resolved(non_nvfp4, "moe_runner_backend"), "auto")
        self.assertEqual(
            self._resolved(nvfp4, "moe_runner_backend"), "flashinfer_trtllm_routed"
        )
        self.assertTrue(self._resolved(nvfp4, "disable_shared_experts_fusion"))
        self.assertIn(
            (
                "_minimax_m2_overrides",
                {
                    "enable_tf32_matmul": True,
                    "moe_runner_backend": "flashinfer_trtllm_routed",
                },
            ),
            nvfp4._resolved_overrides,
        )
        self.assertIn(
            ("_moe_runner_fusion_disable", {"disable_shared_experts_fusion": True}),
            nvfp4._resolved_overrides,
        )

        # Thor (SM110) and other architectures keep the existing auto behavior.
        with (
            override_platform(is_sm100=False),
            override_platform(is_sm120=False),
        ):
            non_sm10x = self._construct(
                "MiniMaxM2ForCausalLM", "llama", quantization="modelopt_fp4"
            )
        self.assertEqual(self._resolved(non_sm10x, "moe_runner_backend"), "auto")

        self._publish(nvfp4)
        self.assertEqual(get_exec().moe.moe_runner_backend, "flashinfer_trtllm_routed")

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

    def test_cohere2_moe_runner_gate(self):
        """FP8 must stay on auto. flashinfer_trtllm rejects its quant info at
        the first forward, so a wrong answer here crashes mid-serving."""
        with override_platform(is_sm100=True):
            nvfp4 = self._construct(
                "Cohere2MoeForCausalLM",
                "cohere2_moe",
                config_extra={"quantization_config": self._NVFP4_QUANT},
            )
            fp8 = self._construct(
                "Cohere2MoeForCausalLM",
                "cohere2_moe",
                config_extra={"quantization_config": self._FP8_QUANT},
            )
            bf16 = self._construct("Cohere2MoeForCausalLM", "cohere2_moe")
            explicit = self._construct(
                "Cohere2MoeForCausalLM",
                "cohere2_moe",
                config_extra={"quantization_config": self._NVFP4_QUANT},
                moe_runner_backend="triton",
            )

        b = "moe_runner_backend"
        self.assertEqual(self._resolved(nvfp4, b), "flashinfer_trtllm")
        self.assertEqual(self._resolved(bf16, b), "flashinfer_trtllm")
        self.assertEqual(self._resolved(fp8, b), "auto")
        self.assertEqual(self._resolved(explicit, b), "triton")
        self.assertIn(
            (
                "_cohere2_moe_runner_overrides",
                {"moe_runner_backend": "flashinfer_trtllm"},
            ),
            nvfp4._resolved_overrides,
        )

        # Non-SM10X keeps the existing auto behavior.
        with override_platform(is_sm100=False):
            non_sm10x = self._construct(
                "Cohere2MoeForCausalLM",
                "cohere2_moe",
                config_extra={"quantization_config": self._NVFP4_QUANT},
            )
        self.assertEqual(self._resolved(non_sm10x, b), "auto")

        self._publish(nvfp4)
        self.assertEqual(get_exec().moe.moe_runner_backend, "flashinfer_trtllm")

        # The vision wrapper carries a text_config that holds no
        # quantization_config of its own, so the format is read at the top level.
        from sglang.srt.arg_groups.model_overrides.cohere2_moe import (
            _is_nvfp4_pack_quantized,
        )

        self.assertTrue(
            _is_nvfp4_pack_quantized(
                SimpleNamespace(
                    text_config=SimpleNamespace(),
                    quantization_config=self._NVFP4_QUANT,
                )
            )
        )

    def test_cohere2_moe_runner_gate_fails_closed(self):
        """A quantized checkpoint we cannot positively read as NVFP4 stays on
        auto. Treating an unreadable config as BF16 would force the runner."""
        from sglang.srt.arg_groups.model_overrides.cohere2_moe import (
            _cohere2_moe_runner_overrides,
        )

        def _args(quantization):
            # A fixture-supplied `_model_config` is what `model_config_of`
            # hands back, so this needs no checkpoint on disk.
            return SimpleNamespace(
                moe_runner_backend="auto",
                _model_config=SimpleNamespace(quantization=quantization),
            )

        with override_platform(is_sm100=True):
            # quantization_config the walk cannot read (an object, or absent
            # because it lives in a standalone hf_quant_config.json).
            for hf_config in (
                SimpleNamespace(quantization_config=object()),
                SimpleNamespace(),
            ):
                self.assertEqual(
                    _cohere2_moe_runner_overrides(
                        _args("compressed-tensors"), hf_config
                    ),
                    {},
                )

            # Genuinely unquantized -> trtllm-gen.
            self.assertEqual(
                _cohere2_moe_runner_overrides(_args(None), SimpleNamespace()),
                {"moe_runner_backend": "flashinfer_trtllm"},
            )

    def test_inkling2_megamoe_default(self):
        """Quantized Inkling2 experts with EP on SM100 / SM103 / SM107 default to
        MegaMoE; an explicit backend, BF16 experts, SM90 and TP1 keep theirs."""
        from sglang.srt.arg_groups.model_overrides.inkling import _inkling_overrides

        def backend(
            sm=100,
            tp=4,
            a2a="none",
            quantization="inkling2",
            intermediate=2304,
            arch="Inkling2ForConditionalGeneration",
        ):
            text = SimpleNamespace(hidden_size=4608, intermediate_size=intermediate)
            hf = SimpleNamespace(
                architectures=[arch],
                get_text_config=lambda: text,
            )
            args = SimpleNamespace(
                tool_call_parser="inkling2",
                reasoning_parser="inkling",
                tp_size=tp,
                moe_dp_size=1,
                ep_size=tp,
                attn_dp_size=1,
                moe_a2a_backend=a2a,
                encoder_only=False,
                enable_two_batch_overlap=False,
                enable_single_batch_overlap=False,
                swa_full_tokens_ratio=0.1,
                mamba_full_memory_ratio=0.1,
                mamba_radix_cache_strategy="extra_buffer",
                disable_radix_cache=False,
                attention_backend="fa4",
                prefill_attention_backend=None,
                decode_attention_backend=None,
                _model_config=SimpleNamespace(quantization=quantization),
            )
            with override_platform(is_cuda=True, device_sm=sm, is_sm120=False):
                out = _inkling_overrides(args, hf)
            return out.get("moe_a2a_backend", a2a), out.get("disable_attn_tp_gather")

        self.assertEqual(backend(), ("megamoe", True))
        self.assertEqual(backend(sm=103), ("megamoe", True))
        self.assertEqual(backend(sm=107), ("megamoe", True))
        self.assertEqual(backend(sm=90), ("none", None))
        self.assertEqual(backend(tp=1), ("none", None))
        self.assertEqual(backend(quantization=None), ("none", None))
        self.assertEqual(backend(a2a="deepep"), ("deepep", None))
        # Inkling2Experts pads 1152 to 1280 for NVFP4 MegaMoE.
        self.assertEqual(backend(intermediate=1152)[0], "megamoe")
        loop = "Inkling2LoopForConditionalGeneration"
        self.assertEqual(backend(arch=loop), ("megamoe", True))

    def test_mimo_v2_declarations(self):
        # Callable-level golden: MiMoV2 archs are hybrid (config-shape heavy),
        # so the declaration is pinned directly for both provider inputs.
        from sglang.srt.arg_groups.model_overrides.mimo_v2 import _mimo_v2_overrides

        def _args(**kw):
            defaults = dict(speculative_algorithm=None, moe_runner_backend="auto")
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        # Non-SM100: the MoE pin must not fire, so hf_config is never inspected.
        with override_platform(is_sm100=False):
            self.assertEqual(
                _mimo_v2_overrides(_args(speculative_algorithm="EAGLE"), None),
                {"enable_multi_layer_eagle": True},
            )
            self.assertEqual(_mimo_v2_overrides(_args(), None), {})

    def test_mimo_v2_sm100_defaults(self):
        from sglang.srt.arg_groups.model_overrides.mimo_v2 import _mimo_v2_overrides

        def _args(**kw):
            defaults = dict(
                speculative_algorithm=None,
                moe_runner_backend="auto",
                moe_a2a_backend="none",
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                _model_config=SimpleNamespace(is_fp4_experts=False),
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        with override_platform(is_sm100=True):
            self.assertEqual(
                _mimo_v2_overrides(_args(), _hf("fp8")),
                {"attention_backend": "fa4", "moe_runner_backend": "flashinfer_trtllm"},
            )
            # An all-to-all backend chooses its own runner (deepep_v2 accepts
            # only deep_gemm), so the FP8 pin must not fire.
            self.assertEqual(
                _mimo_v2_overrides(_args(moe_a2a_backend="deepep_v2"), _hf("fp8")),
                {"attention_backend": "fa4"},
            )
            # An explicit user choice is never overwritten.
            self.assertEqual(
                _mimo_v2_overrides(_args(moe_runner_backend="triton"), _hf("fp8")),
                {"attention_backend": "fa4"},
            )
            # FP4 checkpoints run through flashinfer_mxfp4, so they must not be
            # pinned to flashinfer_trtllm.
            self.assertEqual(
                _mimo_v2_overrides(_args(), _hf("mxfp4")),
                {"attention_backend": "fa4"},
            )
            for field in (
                "attention_backend",
                "prefill_attention_backend",
                "decode_attention_backend",
            ):
                self.assertEqual(
                    _mimo_v2_overrides(
                        _args(moe_runner_backend="triton", **{field: "triton"}),
                        _hf("fp8"),
                    ),
                    {},
                )

    def test_mimo_v2_sm100_mixed_mxfp4_selects_native_runner(self):
        for architecture in ("MiMoV2ForCausalLM", "MiMoV2FlashForCausalLM"):
            for a2a_backend in ("none", "deepep"):
                for runner in ("auto", "deep_gemm", "flashinfer_mxfp4"):
                    with (
                        self.subTest(
                            architecture=architecture, a2a=a2a_backend, runner=runner
                        ),
                        override_platform(is_sm100=True),
                    ):
                        args = SimpleNamespace(
                            speculative_algorithm=None,
                            moe_runner_backend=runner,
                            moe_a2a_backend=a2a_backend,
                            _model_config=SimpleNamespace(is_fp4_experts=True),
                            attention_backend=None,
                            prefill_attention_backend=None,
                            decode_attention_backend=None,
                        )
                        expected = {"attention_backend": "fa4"}
                        if runner == "auto" and a2a_backend == "none":
                            expected["moe_runner_backend"] = "flashinfer_mxfp4"
                        self.assertEqual(
                            collect_model_override_declarations(
                                architecture, args, _hf("fp8")
                            ),
                            [("_mimo_v2_overrides", expected)],
                        )

    def test_kimi_k3_flashinfer_mxfp4_rejects_situ_without_trtllm_gen(self):
        """An explicit flashinfer_mxfp4 on SM90/SM120 ran K3's SiTU experts as SwiGLU."""
        from sglang.srt.arg_groups.model_overrides.kimi_k3 import (
            _kimi_k3_moe_runner_overrides,
        )

        def _k3_hf(hidden_act, flat=False):
            qc = {"config_groups": {"group_0": {"format": "mxfp4-pack-quantized"}}}
            text_config = SimpleNamespace(hidden_act=hidden_act, quantization_config=qc)
            return text_config if flat else SimpleNamespace(text_config=text_config)

        def _run(runner, hf_config, **platform):
            with override_platform(**platform):
                return _kimi_k3_moe_runner_overrides(
                    SimpleNamespace(moe_runner_backend=runner), hf_config
                )

        def _gpu(sm):
            return dict(
                is_cuda=True,
                is_sm90=sm == 90,
                is_sm100=sm // 10 == 10,
                is_sm120=sm // 10 == 12,
                device_sm=sm,
            )

        hopper = _gpu(90)
        for platform in (hopper, _gpu(120)):
            for flat in (False, True):
                with self.subTest(flat=flat, **platform):
                    with self.assertRaisesRegex(RuntimeError, "marlin"):
                        _run("flashinfer_mxfp4", _k3_hf("situ", flat), **platform)
        # SM110 has no flashinfer_mxfp4 kernel; Mxfp4MoEMethod reports that.
        for platform in (_gpu(100), _gpu(103), _gpu(110)):
            with self.subTest(**platform):
                self.assertEqual(
                    _run("flashinfer_mxfp4", _k3_hf("situ"), **platform), {}
                )
        self.assertEqual(_run("marlin", _k3_hf("situ"), **hopper), {})
        self.assertEqual(_run("flashinfer_mxfp4", _k3_hf("silu"), **hopper), {})
        self.assertEqual(
            _run("flashinfer_mxfp4", _k3_hf("silu", flat=True), **hopper), {}
        )

    def test_mimo_v2_family_is_registered(self):
        with override_platform(is_sm100=False):
            self.assertEqual(
                collect_model_override_declarations(
                    "MiMoV2FlashForCausalLM",
                    SimpleNamespace(
                        speculative_algorithm="EAGLE", moe_runner_backend="auto"
                    ),
                    None,
                ),
                [("_mimo_v2_overrides", {"enable_multi_layer_eagle": True})],
            )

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

    def test_nemotron_h_w4a16_moe_uses_marlin_on_sm100(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        server_args, hf_config = self._nemotron_h_args(
            quantized_layers={
                "backbone.layers.1.mixer.experts.0.up_proj": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
                "backbone.layers.1.mixer.experts.0.down_proj": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
                "backbone.layers.0.mixer.in_proj": {"quant_algo": "FP8"},
            }
        )

        with (
            override_platform(is_sm100=True),
            override_platform(is_blackwell=True),
        ):
            self.assertEqual(
                _nemotron_h_overrides(server_args, hf_config),
                {
                    "quantization": "modelopt_mixed",
                    "moe_runner_backend": "marlin",
                    "attention_backend": "trtllm_mha",
                },
            )

    def test_nemotron_h_nvfp4_moe_keeps_flashinfer_trtllm_on_sm100(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        server_args, hf_config = self._nemotron_h_args(
            quantized_layers={
                "backbone.layers.1.mixer.experts.0.up_proj": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
                "backbone.layers.1.mixer.experts.0.down_proj": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
                "backbone.layers.0.mixer.in_proj": {"quant_algo": "FP8"},
            }
        )

        with (
            override_platform(is_sm100=True),
            override_platform(is_blackwell=True),
        ):
            self.assertEqual(
                _nemotron_h_overrides(server_args, hf_config),
                {
                    "quantization": "modelopt_mixed",
                    "moe_runner_backend": "flashinfer_trtllm",
                    "attention_backend": "trtllm_mha",
                },
            )

    def test_nemotron_h_eplb_picks_routed_runner_on_sm100(self):
        """flashinfer_trtllm cannot take the EPLB remap; with redundant experts it
        fails its routing shape check at startup."""
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        for quantization in ("modelopt_fp4", "nvfp4_online"):
            with self.subTest(quantization):
                server_args, hf_config = self._nemotron_h_args(quantized_layers={})
                server_args.enable_eplb = True
                server_args.ep_num_redundant_experts = 32
                if quantization == "nvfp4_online":
                    server_args.quantization = quantization
                    server_args._model_config.quantization = quantization

                with (
                    override_platform(is_sm100=True),
                    override_platform(is_blackwell=True),
                ):
                    overrides = _nemotron_h_overrides(server_args, hf_config)

                self.assertEqual(
                    overrides["moe_runner_backend"], "flashinfer_trtllm_routed"
                )

    def test_nemotron_h_expert_remap_validation(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _validate_expert_remap,
        )

        def puzzle(*n_routed_experts):
            return SimpleNamespace(
                block_configs=[
                    {"block_type": "moe", "n_routed_experts": n}
                    for n in n_routed_experts
                ]
                + [{"block_type": "mamba"}]
            )

        def args(moe_runner_backend, moe_a2a_backend="none"):
            return SimpleNamespace(
                enable_eplb=True,
                moe_runner_backend=moe_runner_backend,
                moe_a2a_backend=moe_a2a_backend,
            )

        dense = ("NemotronHForCausalLM", SimpleNamespace())
        rejected = {
            "flashinfer_trtllm": (args("flashinfer_trtllm"), *dense),
            "cutedsl_without_a2a": (args("flashinfer_cutedsl"), *dense),
            "puzzle_mixed_expert_counts": (
                args("flashinfer_trtllm_routed"),
                "NemotronHPuzzleForCausalLM",
                puzzle(64, 128),
            ),
        }
        accepted = {
            "cutedsl_with_a2a": (
                args("flashinfer_cutedsl", "flashinfer_nvlink_one_sided"),
                *dense,
            ),
            "puzzle_equal_expert_counts": (
                args("flashinfer_trtllm_routed"),
                "NemotronHPuzzleForCausalLM",
                puzzle(64, 64),
            ),
        }
        for name, (cfg, model_arch, hf_config) in rejected.items():
            with self.subTest(name), self.assertRaises(ValueError):
                _validate_expert_remap(cfg, hf_config, model_arch)
        for name, (cfg, model_arch, hf_config) in accepted.items():
            with self.subTest(name):
                _validate_expert_remap(cfg, hf_config, model_arch)

    def test_nemotron_h_speculation_uses_arch_specific_attention_on_blackwell(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        cases = {
            True: {
                "attention_backend": "trtllm_mha",
                "page_size": 64,
                "mamba_radix_cache_strategy": "extra_buffer",
                "speculative_draft_attention_backend": "trtllm_mha",
            },
            False: {
                "attention_backend": "triton",
                "speculative_draft_attention_backend": "flashinfer",
            },
        }
        for is_sm100, expected in cases.items():
            with self.subTest(is_sm100=is_sm100):
                server_args, hf_config = self._nemotron_h_args(quantized_layers={})
                server_args.speculative_algorithm = "EAGLE"

                with (
                    override_platform(is_blackwell=True),
                    override_platform(is_sm100=is_sm100),
                ):
                    overrides = _nemotron_h_overrides(server_args, hf_config)
                    for key, value in expected.items():
                        self.assertEqual(overrides[key], value)

    def test_nemotron_h_sm100_speculative_draft_backend_matrix(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        for algorithm in ("EAGLE", "NEXTN", "DSPARK"):
            with self.subTest(algorithm=algorithm):
                server_args, hf_config = self._nemotron_h_args(quantized_layers={})
                server_args.speculative_algorithm = algorithm
                with (
                    override_platform(is_blackwell=True),
                    override_platform(is_sm100=True),
                ):
                    overrides = _nemotron_h_overrides(server_args, hf_config)
                self.assertEqual(overrides["attention_backend"], "trtllm_mha")
                self.assertEqual(
                    overrides["speculative_draft_attention_backend"],
                    "trtllm_mha",
                )

        server_args, hf_config = self._nemotron_h_args(quantized_layers={})
        server_args.speculative_algorithm = "DFLASH"
        with (
            override_platform(is_blackwell=True),
            override_platform(is_sm100=True),
        ):
            overrides = _nemotron_h_overrides(server_args, hf_config)
        self.assertEqual(overrides["attention_backend"], "trtllm_mha")
        self.assertNotIn("speculative_draft_attention_backend", overrides)

    def test_nemotron_h_sm100_speculation_preserves_explicit_cache_and_draft(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        server_args, hf_config = self._nemotron_h_args(quantized_layers={})
        server_args.speculative_algorithm = "DSPARK"
        server_args.page_size = 128
        server_args.mamba_radix_cache_strategy = "extra_buffer_lazy"
        server_args.speculative_draft_attention_backend = "flashinfer"

        with (
            override_platform(is_blackwell=True),
            override_platform(is_sm100=True),
        ):
            overrides = _nemotron_h_overrides(server_args, hf_config)

        self.assertEqual(overrides["attention_backend"], "trtllm_mha")
        self.assertNotIn("page_size", overrides)
        self.assertNotIn("mamba_radix_cache_strategy", overrides)
        self.assertNotIn("speculative_draft_attention_backend", overrides)

    def test_nemotron_h_sm100_topk_tree_falls_back_to_triton(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        server_args, hf_config = self._nemotron_h_args(quantized_layers={})
        server_args.speculative_algorithm = "EAGLE"
        server_args.speculative_eagle_topk = 4

        with (
            override_platform(is_blackwell=True),
            override_platform(is_sm100=True),
        ):
            overrides = _nemotron_h_overrides(server_args, hf_config)

        self.assertEqual(overrides["attention_backend"], "triton")
        self.assertEqual(overrides["speculative_draft_attention_backend"], "flashinfer")
        self.assertNotIn("page_size", overrides)
        self.assertNotIn("mamba_radix_cache_strategy", overrides)

    def test_nemotron_h_target_only_sm120_defers_to_generic_attention_default(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        server_args, hf_config = self._nemotron_h_args(quantized_layers={})

        with (
            override_platform(is_blackwell=True),
            override_platform(is_sm100=False),
        ):
            self.assertNotIn(
                "attention_backend", _nemotron_h_overrides(server_args, hf_config)
            )

    def test_nemotron_h_target_only_sm100_uses_trtllm_mha(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        server_args, hf_config = self._nemotron_h_args(quantized_layers={})

        with (
            override_platform(is_blackwell=True),
            override_platform(is_sm100=True),
        ):
            self.assertEqual(
                _nemotron_h_overrides(server_args, hf_config)["attention_backend"],
                "trtllm_mha",
            )

    def test_nemotron_h_explicit_split_attention_backend_wins(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        server_args, hf_config = self._nemotron_h_args(quantized_layers={})
        server_args.speculative_algorithm = "DFLASH"
        server_args.prefill_attention_backend = "triton"
        server_args.speculative_draft_attention_backend = "fa3"

        with (
            override_platform(is_blackwell=True),
            override_platform(is_sm100=True),
        ):
            overrides = _nemotron_h_overrides(server_args, hf_config)
        self.assertNotIn("attention_backend", overrides)
        self.assertNotIn("speculative_draft_attention_backend", overrides)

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

    def test_nemotron_h_omni_uses_inner_text_config(self):
        for architecture in (
            "NemotronH_Nano_Omni_Reasoning_V3",
            "NemotronH_Omni_Reasoning_V3",
        ):
            server_args, outer_config = self._nemotron_h_omni_args(
                architecture, "NVFP4"
            )
            with (
                self.subTest(architecture=architecture),
                override_platform(is_blackwell=False),
                override_platform(is_sm100=False),
                override_platform(is_cuda=True, device_capability=(12, 0)),
            ):
                self.assertEqual(
                    collect_model_override_declarations(
                        architecture,
                        server_args,
                        outer_config,
                    ),
                    [
                        (
                            "_nemotron_h_overrides",
                            {
                                "quantization": "modelopt_fp4",
                                "moe_runner_backend": "flashinfer_cutlass",
                            },
                        )
                    ],
                )

    def test_nemotron_h_bf16_keeps_auto_runner_on_rocm(self):
        # flashinfer_cutlass is CUDA-only, so BF16 NemotronH on ROCm must keep
        # the platform's auto MoE runner.
        for architecture in (
            "NemotronHForCausalLM",
            "NemotronH_Nano_Omni_Reasoning_V3",
            "NemotronH_Omni_Reasoning_V3",
        ):
            server_args, outer_config = self._nemotron_h_omni_args(architecture, None)
            server_args._model_config.quantization = None
            with (
                self.subTest(architecture=architecture),
                override_platform(is_blackwell=False),
                override_platform(is_sm100=False),
                override_platform(is_cuda=False, is_hip=True),
            ):
                self.assertEqual(
                    collect_model_override_declarations(
                        architecture,
                        server_args,
                        outer_config,
                    ),
                    [],
                )

    def test_nemotron_h_bf16_keeps_auto_runner_below_sm89(self):
        # FlashInfer builds no CUTLASS MoE for SM80/SM86, so BF16 NemotronH
        # there (e.g. A100) must keep the platform's auto MoE runner.
        for architecture in (
            "NemotronHForCausalLM",
            "NemotronH_Nano_Omni_Reasoning_V3",
            "NemotronH_Omni_Reasoning_V3",
        ):
            server_args, outer_config = self._nemotron_h_omni_args(architecture, None)
            server_args._model_config.quantization = None
            with (
                self.subTest(architecture=architecture),
                override_platform(is_blackwell=False),
                override_platform(is_sm100=False),
                override_platform(
                    is_cuda=True, is_hip=False, is_sm90=False, device_capability=(8, 0)
                ),
            ):
                self.assertEqual(
                    collect_model_override_declarations(
                        architecture,
                        server_args,
                        outer_config,
                    ),
                    [],
                )

    def test_nemotron_h_bf16_runner_on_sm90(self):
        # On Hopper, unquantized Nano Omni keeps auto (Triton), the runner it
        # had before it was registered; the other NemotronH architectures keep
        # flashinfer_cutlass.
        cutlass = [
            ("_nemotron_h_overrides", {"moe_runner_backend": "flashinfer_cutlass"})
        ]
        for architecture, expected in (
            ("NemotronH_Nano_Omni_Reasoning_V3", []),
            ("NemotronHForCausalLM", cutlass),
            ("NemotronH_Omni_Reasoning_V3", cutlass),
        ):
            server_args, outer_config = self._nemotron_h_omni_args(architecture, None)
            server_args._model_config.quantization = None
            with (
                self.subTest(architecture=architecture),
                override_platform(is_blackwell=False),
                override_platform(is_sm100=False),
                override_platform(
                    is_cuda=True, is_hip=False, is_sm90=True, device_capability=(9, 0)
                ),
            ):
                self.assertEqual(
                    collect_model_override_declarations(
                        architecture,
                        server_args,
                        outer_config,
                    ),
                    expected,
                )

    def test_nemotron_h_nano_omni_bf16_uses_cutlass_off_sm90(self):
        # Off Hopper (e.g. SM89), unquantized Nano Omni defaults to
        # flashinfer_cutlass like the other NemotronH architectures.
        server_args, outer_config = self._nemotron_h_omni_args(
            "NemotronH_Nano_Omni_Reasoning_V3", None
        )
        server_args._model_config.quantization = None
        with (
            override_platform(is_blackwell=False),
            override_platform(is_sm100=False),
            override_platform(
                is_cuda=True, is_hip=False, is_sm90=False, device_capability=(8, 9)
            ),
        ):
            self.assertEqual(
                collect_model_override_declarations(
                    "NemotronH_Nano_Omni_Reasoning_V3",
                    server_args,
                    outer_config,
                ),
                [
                    (
                        "_nemotron_h_overrides",
                        {"moe_runner_backend": "flashinfer_cutlass"},
                    )
                ],
            )

    def test_nemotron_h_nano_omni_mixed_nvfp4_pins_trtllm_on_sm100(self):
        # Nemotron 3 Nano Omni NVFP4 is a MIXED_PRECISION checkpoint with NVFP4
        # experts. Without this override its runner stayed "auto", and the
        # NVFP4 MoE method then skipped the TRT-LLM weight preparation that the
        # kernel it picks needs (sgl-project/sglang#48108).
        server_args, outer_config = self._nemotron_h_omni_args(
            "NemotronH_Nano_Omni_Reasoning_V3",
            "MIXED_PRECISION",
            quantized_layers={
                "language_model.backbone.layers.1.mixer.experts.0.up_proj": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                }
            },
        )
        with (
            override_platform(is_blackwell=False),
            override_platform(is_sm100=True),
        ):
            self.assertEqual(
                collect_model_override_declarations(
                    "NemotronH_Nano_Omni_Reasoning_V3",
                    server_args,
                    outer_config,
                ),
                [
                    (
                        "_nemotron_h_overrides",
                        {
                            "quantization": "modelopt_mixed",
                            "moe_runner_backend": "flashinfer_trtllm",
                        },
                    )
                ],
            )

    def test_nemotron_h_w4a16_moe_rejects_a2a_backend(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        server_args, hf_config = self._nemotron_h_args(
            quantized_layers={
                "backbone.layers.1.mixer.experts.0.up_proj": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                }
            }
        )
        server_args.moe_a2a_backend = "deepep"

        with self.assertRaisesRegex(ValueError, "moe-a2a-backend=none"):
            _nemotron_h_overrides(server_args, hf_config)

    def test_nemotron_h_w4a16_moe_explicit_runner(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        server_args, hf_config = self._nemotron_h_args(
            quantized_layers={
                "backbone.layers.1.mixer.experts.0.up_proj": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                }
            }
        )
        cases = [
            ("auto", "none", False, {"moe_runner_backend": "marlin"}, None),
            ("auto", "none", True, {"moe_runner_backend": "marlin"}, None),
            ("marlin", "none", False, {}, None),
            ("marlin", "none", True, {}, None),
            ("flashinfer_cutedsl", "none", True, {}, None),
            ("flashinfer_cutedsl", "none", False, None, "moe-runner-backend=marlin"),
            ("flashinfer_trtllm", "none", True, None, "moe-runner-backend=marlin"),
            ("flashinfer_cutlass", "none", True, None, "moe-runner-backend=marlin"),
            ("flashinfer_cutedsl", "deepep", True, None, "moe-a2a-backend=none"),
            (
                "flashinfer_cutedsl",
                "flashinfer_nvlink_one_sided",
                True,
                None,
                "moe-a2a-backend=none",
            ),
        ]
        for runner, a2a, w4a16_enabled, expected, error in cases:
            with (
                self.subTest(runner=runner, a2a=a2a, w4a16_enabled=w4a16_enabled),
                override_platform(is_sm100=True),
                override_platform(is_blackwell=True),
                envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.override(w4a16_enabled),
            ):
                server_args.moe_runner_backend = runner
                server_args.moe_a2a_backend = a2a
                if error is not None:
                    with self.assertRaisesRegex(ValueError, error):
                        _nemotron_h_overrides(server_args, hf_config)
                else:
                    self.assertEqual(
                        _nemotron_h_overrides(server_args, hf_config),
                        {
                            "quantization": "modelopt_mixed",
                            "attention_backend": "trtllm_mha",
                            **expected,
                        },
                    )

    def test_nemotron_h_w4a16_cutedsl_rejects_non_sm100(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        server_args, hf_config = self._nemotron_h_args(
            quantized_layers={
                "backbone.layers.1.mixer.experts.0.up_proj": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                }
            }
        )
        server_args.moe_runner_backend = "flashinfer_cutedsl"
        for is_blackwell in (False, True):
            with (
                self.subTest(is_blackwell=is_blackwell),
                override_platform(is_sm100=False, is_blackwell=is_blackwell),
                envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.override(True),
                self.assertRaisesRegex(ValueError, "SM100-family GPUs"),
            ):
                _nemotron_h_overrides(server_args, hf_config)

    def test_step3p_hierarchical_cache_golden(self):
        # SWA-hybrid arch: the mini config needs layer_types/sliding_window.
        config_extra = {
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 64,
        }
        sa = self._construct(
            "Step3p5ForCausalLM",
            "llama",
            config_extra=config_extra,
            enable_hierarchical_cache=True,
        )
        # materialized at the end of resolution
        self.assertEqual(self._resolved(sa, "swa_full_tokens_ratio"), 1.0)
        self.assertTrue(self._resolved(sa, "disable_hybrid_swa_memory"))
        flags = self._publish(sa)
        self.assertEqual(self._leaf("swa_full_tokens_ratio"), 1.0)
        self.assertTrue(self._leaf("disable_hybrid_swa_memory"))

    # The mini config's two layers: one sliding-window layer, one full layer.
    _SWA_MIX = {
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 64,
    }

    def test_gemma_keeps_hybrid_swa_memory(self):
        for architecture, model_type, backend in (
            ("Gemma2ForCausalLM", "gemma2", "fa3"),
            ("Gemma3ForCausalLM", "gemma3_text", "triton"),
            ("Gemma3ForConditionalGeneration", "gemma3", "triton"),
        ):
            with self.subTest(architecture=architecture, backend=backend):
                sa = self._construct(
                    architecture,
                    model_type,
                    config_extra=self._SWA_MIX,
                    attention_backend=backend,
                )
                self.assertFalse(self._resolved(sa, "disable_hybrid_swa_memory"))

    def test_gemma3_disables_hybrid_swa_memory_on_fa3(self):
        for architecture, model_type in (
            ("Gemma3ForCausalLM", "gemma3_text"),
            ("Gemma3ForConditionalGeneration", "gemma3"),
        ):
            for backends in (
                {"attention_backend": "fa3"},
                {
                    "prefill_attention_backend": "triton",
                    "decode_attention_backend": "fa3",
                },
            ):
                with self.subTest(architecture=architecture, backends=backends):
                    sa = self._construct(
                        architecture, model_type, config_extra=self._SWA_MIX, **backends
                    )
                    self.assertTrue(self._resolved(sa, "disable_hybrid_swa_memory"))
                    self.assertIn(
                        (
                            "_gemma2_gemma3_overrides",
                            {"disable_hybrid_swa_memory": True},
                        ),
                        sa._resolved_overrides,
                    )

    def test_gemma3n_disables_hybrid_swa_memory(self):
        for architecture in ("Gemma3nForCausalLM", "Gemma3nForConditionalGeneration"):
            with self.subTest(architecture=architecture):
                sa = self._construct(architecture, "llama", config_extra=self._SWA_MIX)
                self.assertIn(
                    ("_gemma2_gemma3_overrides", {"disable_hybrid_swa_memory": True}),
                    sa._resolved_overrides,
                )

    def test_layer_types_hybrid_swa_memory_off_on_backends_without_it(self):
        for architecture in ("Gemma3ForCausalLM", "Cohere2ForCausalLM"):
            for backends in (
                {"attention_backend": "aiter"},
                {
                    "prefill_attention_backend": "aiter",
                    "decode_attention_backend": "triton",
                },
                {"attention_backend": "wave"},
                {"attention_backend": "flex_attention"},
            ):
                with self.subTest(architecture=architecture, backends=backends):
                    sa = self._construct(
                        architecture, "llama", config_extra=self._SWA_MIX, **backends
                    )
                    self.assertTrue(self._resolved(sa, "disable_hybrid_swa_memory"))
                    self.assertIn(
                        (
                            "_hybrid_swa_memory_backend_disable",
                            {"disable_hybrid_swa_memory": True},
                        ),
                        sa._resolved_overrides,
                    )

    def test_layer_types_hybrid_swa_memory_off_on_default_aiter(self):
        # The gate has to see the default backend, which resolves after the
        # model overrides run.
        with override_platform(is_cuda=False, is_hip=True):
            sa = self._construct(
                "Gemma3ForCausalLM", "llama", config_extra=self._SWA_MIX
            )
        self.assertEqual(self._resolved(sa, "attention_backend"), "aiter")
        self.assertTrue(self._resolved(sa, "disable_hybrid_swa_memory"))

    def test_listed_hybrid_swa_models_keep_their_pool_on_aiter(self):
        sa = self._construct(
            "Gemma4ForCausalLM",
            "llama",
            config_extra=self._SWA_MIX,
            attention_backend="aiter",
        )
        self.assertFalse(self._resolved(sa, "disable_hybrid_swa_memory"))

    def test_olmo3_keeps_hybrid_swa_memory(self):
        sa = self._construct(
            "Olmo3ForCausalLM", "olmo3", config_extra={"num_hidden_layers": 4}
        )
        model_config = base_module.model_config_of(sa)
        self.assertEqual(model_config.hf_config.architectures, ["Olmo2ForCausalLM"])
        self.assertFalse(self._resolved(sa, "disable_hybrid_swa_memory"))

    def test_exaone4_keeps_hybrid_swa_memory(self):
        sa = self._construct(
            "Exaone4ForCausalLM",
            "llama",
            config_extra={"sliding_window_pattern": "LLLG", **self._SWA_MIX},
            attention_backend="fa3",
        )
        self.assertFalse(self._resolved(sa, "disable_hybrid_swa_memory"))

    def test_exaone_moe_disables_hybrid_swa_memory(self):
        # With the pattern the branch also asserts an explicit backend.
        sa = self._construct(
            "ExaoneMoEForCausalLM",
            "llama",
            config_extra={"sliding_window_pattern": "LLLG"},
            attention_backend="fa3",
        )
        self.assertTrue(self._resolved(sa, "disable_hybrid_swa_memory"))  # materialized
        self.assertTrue((self._publish(sa), self._leaf("disable_hybrid_swa_memory"))[1])

    def test_exaone_and_olmo2_default_to_fa3_only_on_sm8x_and_sm9x(self):
        """The fa3 backend is built for SM 8.x and 9.x and refuses any other
        device at construction, so the default on SM110 / SM120 / SM121 must be
        triton, as it is on a platform that is not CUDA."""
        from sglang.srt.arg_groups.model_overrides.exaone import _exaone_overrides
        from sglang.srt.arg_groups.model_overrides.olmo2 import _olmo2_overrides

        exaone_config = SimpleNamespace(
            sliding_window_pattern="LLLG", architectures=["Exaone4ForCausalLM"]
        )
        args = SimpleNamespace(attention_backend=None)
        cases = (
            (True, 80, "fa3"),
            (True, 89, "fa3"),
            (True, 90, "fa3"),
            (True, 100, "trtllm_mha"),
            (True, 103, "trtllm_mha"),
            (True, 110, "triton"),
            (True, 120, "triton"),
            (True, 121, "triton"),
            # gfx950 reports capability (9, 5) through torch.cuda.
            (False, 95, "triton"),
        )
        for is_cuda, device_sm, expected in cases:
            with (
                self.subTest(is_cuda=is_cuda, device_sm=device_sm),
                override_platform(
                    is_cuda=is_cuda,
                    is_sm100=is_cuda and device_sm // 10 == 10,
                    device_sm=device_sm,
                ),
            ):
                self.assertEqual(
                    _exaone_overrides(args, exaone_config),
                    {"attention_backend": expected},
                )
                self.assertEqual(
                    _olmo2_overrides(args, None), {"attention_backend": expected}
                )

    def test_exaone_without_pattern_declares_nothing(self):
        from sglang.srt.arg_groups.model_overrides.exaone import _exaone_overrides

        self.assertEqual(
            _exaone_overrides(None, SimpleNamespace(sliding_window_pattern=None)),
            {},
        )

    def test_gpt_oss_mxfp4_forces_bfloat16(self):
        from sglang.srt.layers.quantization import QUANTIZATION_METHODS
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config

        # Registration is platform-gated (CUDA / CPU engine / MXFP-HIP), so a
        # plain CPU runner would otherwise reject the mxfp4 ModelConfig.
        with patch.dict(QUANTIZATION_METHODS, {"mxfp4": Mxfp4Config}):
            sa = self._construct(
                "GptOssForCausalLM",
                "llama",
                config_extra={"quantization_config": {"quant_method": "mxfp4"}},
            )
            self.assertEqual(self._resolved(sa, "dtype"), "bfloat16")
            self.assertEqual((self._publish(sa), self._leaf("dtype"))[1], "bfloat16")

    def test_gpt_oss_without_mxfp4_keeps_pristine_dtype(self):
        sa = self._construct("GptOssForCausalLM", "llama")
        self.assertEqual(self._resolved(sa, "dtype"), "auto")
        self.assertEqual((self._publish(sa), self._leaf("dtype"))[1], "auto")

    def test_gpt_oss_xpu_dtype_validation_reads_pristine(self):
        from sglang.srt.arg_groups.model_overrides.gpt_oss import _gpt_oss_overrides

        with override_platform(is_xpu=True):
            with self.assertRaises(NotImplementedError):
                _gpt_oss_overrides(
                    SimpleNamespace(
                        dtype="float16",
                        attention_backend="triton",
                        prefill_attention_backend=None,
                        decode_attention_backend=None,
                    ),
                    SimpleNamespace(architectures=["GptOssForCausalLM"]),
                )

    def test_sampling_backend_default_pass(self):
        from sglang.srt.utils.device import is_flashinfer_available

        sa = self._construct("LlamaForCausalLM", "llama")
        expected = "flashinfer" if is_flashinfer_available() else "pytorch"
        self.assertEqual(
            self._resolved(sa, "sampling_backend"), expected
        )  # materialized
        self.assertIn(
            ("_sampling_backend_default", {"sampling_backend": expected}),
            sa._resolved_overrides,
        )
        self.assertEqual(
            (self._publish(sa), self._leaf("sampling_backend"))[1], expected
        )

    def test_sampling_backend_user_choice_survives(self):
        sa = self._construct("LlamaForCausalLM", "llama", sampling_backend="pytorch")
        self.assertEqual(self._resolved(sa, "sampling_backend"), "pytorch")
        # the pass declared nothing; publish materializes the pristine choice
        self.assertEqual(
            (self._publish(sa), self._leaf("sampling_backend"))[1], "pytorch"
        )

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

    def test_deterministic_aiter_decode_only_on_gfx950_without_mla(self):
        """AITER decode attention is batch-invariant only for non-MLA models on gfx950,
        and its speculative verify path is not."""
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_attention_backend

        cases = [
            # (gfx950, MLA model, prefill backend, speculative algorithm, accepted)
            (True, False, "triton", None, True),
            (False, False, "triton", None, False),
            (True, True, "triton", None, False),
            (True, False, "aiter", None, True),
            (True, False, "triton", "EAGLE", False),
        ]
        for gfx950, mla, prefill, spec, accepted in cases:
            with (
                self.subTest(gfx950=gfx950, mla=mla, prefill=prefill, spec=spec),
                patch(
                    "sglang.srt.arg_groups.overrides.is_gfx95_supported",
                    return_value=gfx950,
                ),
                patch(
                    "sglang.srt.arg_groups.overrides.use_mla_backend", return_value=mla
                ),
            ):
                view = ResolvedView(
                    SimpleNamespace(
                        enable_deterministic_inference=True,
                        attention_backend="triton",
                        prefill_attention_backend=prefill,
                        decode_attention_backend="aiter",
                        speculative_algorithm=spec,
                        kv_cache_dtype="auto",
                    )
                )
                if accepted:
                    self.assertEqual(_deterministic_attention_backend(view), {})
                else:
                    with self.assertRaises(ValueError):
                        _deterministic_attention_backend(view)

    def test_deterministic_aiter_prefill_only_on_gfx950_without_mla(self):
        """AITER prefill attention is accepted in deterministic mode only on gfx950,
        for non-MLA models, without speculative decoding and with a bf16 KV cache."""
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_attention_backend

        cases = [
            # (gfx950, MLA model, speculative algorithm, KV cache dtype, accepted)
            (True, False, None, "auto", True),
            (True, False, None, "bf16", True),
            (False, False, None, "auto", False),
            (True, True, None, "auto", False),
            (True, False, "EAGLE", "auto", False),
            (True, False, None, "fp8_e4m3", False),
        ]
        for gfx950, mla, spec, kv_dtype, accepted in cases:
            with (
                self.subTest(gfx950=gfx950, mla=mla, spec=spec, kv_dtype=kv_dtype),
                patch(
                    "sglang.srt.arg_groups.overrides.is_gfx95_supported",
                    return_value=gfx950,
                ),
                patch(
                    "sglang.srt.arg_groups.overrides.use_mla_backend", return_value=mla
                ),
            ):
                view = ResolvedView(
                    SimpleNamespace(
                        enable_deterministic_inference=True,
                        attention_backend="triton",
                        prefill_attention_backend="aiter",
                        decode_attention_backend="triton",
                        speculative_algorithm=spec,
                        kv_cache_dtype=kv_dtype,
                    )
                )
                if accepted:
                    self.assertEqual(_deterministic_attention_backend(view), {})
                else:
                    with self.assertRaisesRegex(ValueError, "aiter prefill"):
                        _deterministic_attention_backend(view)

    def test_deterministic_aiter_prefill_page_size(self):
        """Deterministic AITER prefill puts prompt splits on its 128-row query tile:
        page size becomes 128 unless it is already a multiple, and a chunked-prefill
        size that is not a multiple of 128 is refused."""
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _deterministic_aiter_prefill_page_size,
        )

        def view(det=True, prefill="aiter", page_size=1, chunk=8192):
            return ResolvedView(
                SimpleNamespace(
                    enable_deterministic_inference=det,
                    prefill_attention_backend=prefill,
                    page_size=page_size,
                    chunked_prefill_size=chunk,
                )
            )

        self.assertEqual(
            _deterministic_aiter_prefill_page_size(view()), {"page_size": 128}
        )
        self.assertEqual(
            _deterministic_aiter_prefill_page_size(view(page_size=None)),
            {"page_size": 128},
        )
        for page_size in (128, 256):
            self.assertEqual(
                _deterministic_aiter_prefill_page_size(view(page_size=page_size)), {}
            )
        for chunk in (None, -1):
            self.assertEqual(
                _deterministic_aiter_prefill_page_size(view(chunk=chunk)),
                {"page_size": 128},
            )
        with self.assertRaisesRegex(ValueError, "chunked-prefill-size"):
            _deterministic_aiter_prefill_page_size(view(chunk=1000))
        # Unchanged without deterministic mode or with another prefill backend.
        self.assertEqual(_deterministic_aiter_prefill_page_size(view(det=False)), {})
        self.assertEqual(
            _deterministic_aiter_prefill_page_size(view(prefill="triton")), {}
        )

    def test_deterministic_compatible_phase_backends_are_accepted(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_attention_backend

        view = ResolvedView(
            SimpleNamespace(
                enable_deterministic_inference=True,
                attention_backend="triton",
                prefill_attention_backend="triton",
                decode_attention_backend="fa3",
            )
        )
        self.assertEqual(_deterministic_attention_backend(view), {})

    def test_deterministic_ascend_is_left_alone(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_sampling_backend

        view = ResolvedView(
            SimpleNamespace(
                enable_deterministic_inference=True, sampling_backend="ascend"
            )
        )
        self.assertEqual(_deterministic_sampling_backend(view), {})

    def test_deterministic_rocm_rccl_check(self):
        """Deterministic ROCm TP above 2 must not fall back to RCCL; CUDA (which
        disables the custom all-reduce itself) and TP2 (one summation order) are allowed."""
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_rocm_rccl_check

        # (is_hip, deterministic, tp_size, disable_custom_all_reduce, raises)
        for is_hip, det, tp, disable, raises in [
            (True, True, 4, True, True),
            (False, True, 8, True, False),
            (True, True, 2, True, False),
            (True, False, 8, True, False),
            (True, True, 8, False, False),
        ]:
            view = ResolvedView(
                SimpleNamespace(
                    enable_deterministic_inference=det,
                    tp_size=tp,
                    disable_custom_all_reduce=disable,
                )
            )
            with (
                self.subTest(is_hip=is_hip, det=det, tp=tp, disable=disable),
                override_platform(is_cuda=not is_hip, is_hip=is_hip),
            ):
                if raises:
                    self.assertRaises(ValueError, _deterministic_rocm_rccl_check, view)
                else:
                    self.assertEqual(_deterministic_rocm_rccl_check(view), {})

    def test_dllm_forces_flashinfer_with_cuda_graph(self):
        # CUDA path: cuda graph enabled by default -> dllm forces flashinfer.
        # A real dllm arch: the page pass now runs regardless of the radix
        # switch and builds DllmConfig for it.
        sa = self._construct(
            "SDARForCausalLM",
            "llama",
            dllm_algorithm="LowConfidence",
            disable_radix_cache=True,
            attention_backend="triton",
        )
        self.assertEqual(
            self._resolved(sa, "attention_backend"), "flashinfer"
        )  # materialized
        self.assertIn(
            ("_dllm_attention_backend", {"attention_backend": "flashinfer"}),
            sa._resolved_overrides,
        )
        # the deterministic fill lands on the attention_backend field
        self.assertEqual(
            (self._publish(sa), self._leaf("attention_backend"))[1], "flashinfer"
        )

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

        with (
            self.subTest(fa4_null_architectures=True),
            patch(
                "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend",
                side_effect=lambda runner, fa_impl_ver=None: ("fa", fa_impl_ver),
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

    def test_model_attention_default_precedes_mlu_fallback(self):
        """Platform defaults must not suppress Llama4's compatible Triton default."""
        with patch(
            "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
            return_value=None,
        ):
            args = self._construct("Llama4ForCausalLM", "llama", device="mlu")
        self.assertEqual(
            base_module.attention_backends_of(base_module.resolved_view(args)),
            ("triton", "triton"),
        )

    def test_attention_backend_user_choice_declares_nothing_extra(self):
        sa = self._construct("LlamaForCausalLM", "llama", attention_backend="triton")
        self.assertEqual(self._resolved(sa, "attention_backend"), "triton")
        self.assertEqual(
            (self._publish(sa), self._leaf("attention_backend"))[1], "triton"
        )

    def test_compatibility_passes_at_callable_level(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _attention_backend_default,
            _attention_backend_fa3_fp8_fallback,
            _attention_backend_platform_fallbacks,
        )

        # split-backend override wins over the default fill
        view = ResolvedView(
            SimpleNamespace(
                prefill_attention_backend="fa3",
                decode_attention_backend="fa3",
                attention_backend=None,
            )
        )
        self.assertEqual(_attention_backend_default(view), {"attention_backend": "fa3"})

        # fa3 + fp8_e5m2 falls back to triton
        view = ResolvedView(
            SimpleNamespace(attention_backend="fa3", kv_cache_dtype="fp8_e5m2")
        )
        self.assertEqual(
            _attention_backend_fa3_fp8_fallback(view),
            {"attention_backend": "triton"},
        )

        # amx fallback fires only without hardware support
        view = ResolvedView(
            SimpleNamespace(attention_backend="intel_amx", device="cpu")
        )
        with override_platform(has_amx=False):
            self.assertEqual(
                _attention_backend_platform_fallbacks(view),
                {"attention_backend": "torch_native"},
            )
        with override_platform(has_amx=True):
            self.assertEqual(_attention_backend_platform_fallbacks(view), {})

    def test_dllm_platform_paths_at_callable_level(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _dllm_attention_backend
        from sglang.srt.model_executor.cuda_graph_config import Backend

        def _view(**kw):
            defaults = dict(
                dllm_algorithm="LowConfidence",
                attention_backend=None,
                cuda_graph_config=SimpleNamespace(
                    decode=SimpleNamespace(backend=Backend.DISABLED)
                ),
            )
            defaults.update(kw)
            return ResolvedView(SimpleNamespace(**defaults))

        with override_platform(is_hip=True):
            self.assertEqual(
                _dllm_attention_backend(_view()), {"attention_backend": "triton"}
            )
            self.assertEqual(
                _dllm_attention_backend(_view(attention_backend="aiter")), {}
            )
        with override_platform(is_hip=False):
            with override_platform(is_npu=True):
                self.assertEqual(
                    _dllm_attention_backend(_view()),
                    {"attention_backend": "ascend"},
                )
            with override_platform(is_npu=False):
                # cuda graph disabled -> nothing to force
                self.assertEqual(_dllm_attention_backend(_view()), {})
                self.assertEqual(
                    _dllm_attention_backend(_view(dllm_algorithm=None)), {}
                )

    def test_page_size_default_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _page_size_default

        # user-set page_size: nothing to declare
        self.assertEqual(
            _page_size_default(ResolvedView(SimpleNamespace(page_size=64))), {}
        )
        # default fill on non-HIP/non-MUSA platforms is 1
        with override_platform(is_hip=False):
            with override_platform(is_musa=False):
                self.assertEqual(
                    _page_size_default(ResolvedView(SimpleNamespace(page_size=None))),
                    {"page_size": 1},
                )
            with override_platform(is_musa=True):
                self.assertEqual(
                    _page_size_default(ResolvedView(SimpleNamespace(page_size=None))),
                    {"page_size": 64},
                )

    def test_dllm_page_size_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _dllm_page_size

        def _view(**kw):
            defaults = dict(
                dllm_algorithm="LowConfidence", disable_radix_cache=False, page_size=1
            )
            defaults.update(kw)
            return ResolvedView(SimpleNamespace(**defaults))

        with patch(
            "sglang.srt.dllm.config.DllmConfig.from_server_args",
            return_value=SimpleNamespace(block_size=32),
        ):
            self.assertEqual(_view() and _dllm_page_size(_view()), {"page_size": 32})
            # aligned but larger than the block: the scheduler-init fallback
            # (folded into this pass) still caps the page at the block size
            self.assertEqual(_dllm_page_size(_view(page_size=64)), {"page_size": 32})
            self.assertEqual(_dllm_page_size(_view(page_size=32)), {})  # equal
            # radix disabled skips the alignment fill but keeps the cap
            self.assertEqual(_dllm_page_size(_view(disable_radix_cache=True)), {})
            self.assertEqual(
                _dllm_page_size(_view(disable_radix_cache=True, page_size=64)),
                {"page_size": 32},
            )
        self.assertEqual(_dllm_page_size(_view(dllm_algorithm=None)), {})

    def test_overlap_disable_passes(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _dllm_overlap_disable,
            _pipeline_parallel_overlap_disable,
            _sparse_head_overlap_disable,
        )

        # pipeline parallelism: declares only when pp_size > 1
        self.assertEqual(
            _pipeline_parallel_overlap_disable(
                ResolvedView(SimpleNamespace(pp_size=1))
            ),
            {},
        )
        self.assertEqual(
            _pipeline_parallel_overlap_disable(
                ResolvedView(SimpleNamespace(pp_size=2))
            ),
            {"disable_overlap_schedule": True},
        )

        # dllm: guarded on the algorithm and the current value
        def _view(**kw):
            defaults = dict(
                dllm_algorithm="LowConfidence", disable_overlap_schedule=False
            )
            defaults.update(kw)
            return ResolvedView(SimpleNamespace(**defaults))

        self.assertEqual(_dllm_overlap_disable(_view(dllm_algorithm=None)), {})
        self.assertEqual(
            _dllm_overlap_disable(_view(disable_overlap_schedule=True)), {}
        )
        self.assertEqual(
            _dllm_overlap_disable(_view()), {"disable_overlap_schedule": True}
        )

        # embeddings sparse head: keyed on the env var being set
        from sglang.srt.environ import envs

        view = ResolvedView(SimpleNamespace())
        with patch.object(
            envs.SGLANG_EMBEDDINGS_SPARSE_HEAD, "is_set", return_value=False
        ):
            self.assertEqual(_sparse_head_overlap_disable(view), {})
        with patch.object(
            envs.SGLANG_EMBEDDINGS_SPARSE_HEAD, "is_set", return_value=True
        ):
            self.assertEqual(
                _sparse_head_overlap_disable(view), {"disable_overlap_schedule": True}
            )

    def test_deepseek_v4_overrides_at_callable_level(self):
        from sglang.srt.arg_groups.model_overrides.deepseek_v4 import (
            _deepseek_v4_overrides,
        )

        hf = SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])

        def _args(**kw):
            defaults = dict(
                device="cuda",
                swa_full_tokens_ratio=_declared_default("swa_full_tokens_ratio"),
                moe_a2a_backend="none",
                moe_runner_backend="auto",
                _model_config=SimpleNamespace(is_fp4_experts=True, nvfp4_moe_meta=None),
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        with (
            envs.SGLANG_DSV4_FP4_DEQUANT.override(False),
            override_platform(is_sm100=True),
        ):
            self.assertEqual(
                _deepseek_v4_overrides(_args(), hf),
                {
                    "attention_backend": "dsv4",
                    "moe_runner_backend": "flashinfer_mxfp4",
                    "page_size": 256,
                    "swa_full_tokens_ratio": 0.1,
                },
            )
        # NPU pool geometry
        self.assertEqual(
            _deepseek_v4_overrides(_args(device="npu"), hf)["page_size"], 128
        )
        # user-set window ratio survives
        self.assertNotIn(
            "swa_full_tokens_ratio",
            _deepseek_v4_overrides(_args(swa_full_tokens_ratio=0.5), hf),
        )
        # V4.1 leaves the ratio unset (cap-mode SWA sizing).
        hf41 = SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"], model_type="deepseek_v41"
        )
        self.assertNotIn(
            "swa_full_tokens_ratio",
            _deepseek_v4_overrides(_args(fp8_gemm_runner_backend="triton"), hf41),
        )
        # An explicit user choice takes precedence over the model default.
        self.assertNotIn(
            "moe_runner_backend",
            _deepseek_v4_overrides(_args(moe_runner_backend="triton"), hf),
        )
        # FlashInfer MXFP4 only supports the standard (non-A2A) dispatcher.
        with (
            envs.SGLANG_DSV4_FP4_DEQUANT.override(False),
            override_platform(is_sm100=True),
        ):
            self.assertNotIn(
                "moe_runner_backend",
                _deepseek_v4_overrides(_args(moe_a2a_backend="deepep"), hf),
            )
        # Runtime FP4-to-FP8 dequantization must retain the generic FP8 runner.
        with (
            envs.SGLANG_DSV4_FP4_DEQUANT.override(True),
            override_platform(is_sm100=True),
        ):
            self.assertNotIn(
                "moe_runner_backend",
                _deepseek_v4_overrides(_args(), hf),
            )
        # FP8 checkpoints and non-CUDA platforms keep their platform-specific
        # auto-resolution paths.
        fp8_model_config = SimpleNamespace(is_fp4_experts=False, nvfp4_moe_meta=None)
        self.assertNotIn(
            "moe_runner_backend",
            _deepseek_v4_overrides(_args(_model_config=fp8_model_config), hf),
        )
        self.assertNotIn(
            "moe_runner_backend",
            _deepseek_v4_overrides(_args(device="npu"), hf),
        )
        with override_platform(is_hip=True):
            self.assertNotIn(
                "moe_runner_backend",
                _deepseek_v4_overrides(_args(), hf),
            )
        # Unsupported NVIDIA architectures keep the generic auto-resolution
        # path instead of selecting a FlashInfer kernel that cannot launch.
        with (
            override_platform(is_sm90=False),
            override_platform(is_sm100=False),
            override_platform(is_sm120=False),
        ):
            self.assertNotIn(
                "moe_runner_backend",
                _deepseek_v4_overrides(_args(), hf),
            )
        # SM120 uses the same model hook; no later pass is needed.
        with (
            envs.SGLANG_DSV4_FP4_DEQUANT.override(False),
            override_platform(is_sm90=False),
            override_platform(is_sm100=False),
            override_platform(is_sm120=True),
        ):
            self.assertEqual(
                _deepseek_v4_overrides(_args(), hf)["moe_runner_backend"],
                "flashinfer_mxfp4",
            )
        # nvfp4 hybrid checkpoint routes the MoE runner
        self.assertEqual(
            _deepseek_v4_overrides(
                _args(
                    _model_config=SimpleNamespace(
                        is_fp4_experts=False, nvfp4_moe_meta=object()
                    )
                ),
                hf,
            )["moe_runner_backend"],
            "flashinfer_trtllm_routed",
        )

    def test_bailing_v3_mixed_mxfp4_selects_native_runner(self):
        """Packed MXFP4 experts must not reach the FP8 Triton runner."""

        def _args(**kw):
            defaults = dict(
                device="cuda",
                moe_a2a_backend="none",
                moe_runner_backend="auto",
                _model_config=SimpleNamespace(quantization="fp8", is_fp4_experts=True),
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        with override_platform(
            is_sm90=False, is_sm100=True, is_sm120=False, is_hip=False
        ):
            for architecture in (
                "BailingMoeV3ForCausalLM",
                "BailingMoeV3VLForConditionalGeneration",
            ):
                with self.subTest(architecture=architecture):
                    declarations = collect_model_override_declarations(
                        architecture,
                        _args(),
                        SimpleNamespace(architectures=[architecture]),
                    )
                    self.assertEqual(
                        declarations,
                        [
                            (
                                "_bailing_moe_v3_overrides",
                                {"moe_runner_backend": "flashinfer_mxfp4"},
                            )
                        ],
                    )

            from sglang.srt.arg_groups.model_overrides.bailing_moe_v3 import (
                _bailing_moe_v3_overrides,
            )

            hf = SimpleNamespace(
                architectures=["BailingMoeV3VLForConditionalGeneration"]
            )
            self.assertEqual(
                _bailing_moe_v3_overrides(_args(moe_runner_backend="triton"), hf),
                {},
            )
            self.assertEqual(
                _bailing_moe_v3_overrides(_args(moe_a2a_backend="deepep"), hf),
                {},
            )
            self.assertEqual(
                _bailing_moe_v3_overrides(
                    _args(
                        _model_config=SimpleNamespace(
                            quantization="fp8", is_fp4_experts=False
                        )
                    ),
                    hf,
                ),
                {},
            )

        with override_platform(
            is_sm90=False, is_sm100=False, is_sm120=False, is_hip=False
        ):
            self.assertEqual(_bailing_moe_v3_overrides(_args(), hf), {})

    def test_nemotron_h_overrides_at_callable_level(self):
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _nemotron_h_overrides,
        )

        def _hf(quant_algo="NVFP4", *, include_quantization_config=True):
            hf = SimpleNamespace(
                architectures=["NemotronHForCausalLM"],
                mlp_hidden_act="relu2",
            )
            if include_quantization_config:
                hf.quantization_config = {"quant_algo": quant_algo}
            return hf

        def _args(mc_quant, hf, **kw):
            mc = SimpleNamespace(quantization=mc_quant, hf_config=hf)
            defaults = dict(
                quantization=None,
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
                _model_config=mc,
            )
            defaults.update(kw)
            args = SimpleNamespace(**defaults)
            return args

        hf = _hf()
        with (
            override_platform(is_sm100=True),
            override_platform(is_blackwell=True),
        ):
            # modelopt checkpoint: quant algo resolution + sm100 defaults
            self.assertEqual(
                _nemotron_h_overrides(_args("modelopt", hf), hf),
                {
                    "quantization": "modelopt_fp4",
                    "moe_runner_backend": "flashinfer_trtllm",
                    "attention_backend": "trtllm_mha",
                },
            )
            hf_mixed = _hf("MIXED_PRECISION")
            self.assertEqual(
                _nemotron_h_overrides(_args("modelopt", hf_mixed), hf_mixed)[
                    "quantization"
                ],
                "modelopt_mixed",
            )
        with (
            override_platform(is_sm100=False),
            override_platform(is_cuda=True),
            override_platform(device_capability=(9, 0)),
        ):
            # SM80-SM90 fp4: marlin
            self.assertEqual(
                _nemotron_h_overrides(_args("modelopt_fp4", hf), hf),
                {"quantization": "modelopt_fp4", "moe_runner_backend": "marlin"},
            )
            # unquantized checkpoint: cutlass fallback, no quant declared
            self.assertEqual(
                _nemotron_h_overrides(_args(None, hf), hf),
                {"moe_runner_backend": "flashinfer_cutlass"},
            )
            # non-modelopt quantized checkpoint: nothing declared
            self.assertEqual(_nemotron_h_overrides(_args("fp8", hf), hf), {})
            # user-set moe backend survives
            self.assertEqual(
                _nemotron_h_overrides(_args(None, hf, moe_runner_backend="triton"), hf),
                {},
            )

        hf_without_quant_cfg = _hf(include_quantization_config=False)
        with (
            override_platform(is_sm100=True),
            override_platform(is_blackwell=True),
        ):
            for modelopt_quantization in ("modelopt_fp8", "modelopt_fp4"):
                with self.subTest(modelopt_quantization=modelopt_quantization):
                    self.assertEqual(
                        _nemotron_h_overrides(
                            _args(modelopt_quantization, hf_without_quant_cfg),
                            hf_without_quant_cfg,
                        ),
                        {
                            "quantization": modelopt_quantization,
                            "moe_runner_backend": "flashinfer_trtllm",
                            "attention_backend": "trtllm_mha",
                        },
                    )

    def test_speculative_moe_runner_default_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _speculative_moe_runner_default

        self.assertEqual(
            _speculative_moe_runner_default(
                ResolvedView(
                    SimpleNamespace(
                        speculative_moe_runner_backend=None, moe_runner_backend="triton"
                    )
                )
            ),
            {"speculative_moe_runner_backend": "triton"},
        )
        self.assertEqual(
            _speculative_moe_runner_default(
                ResolvedView(
                    SimpleNamespace(
                        speculative_moe_runner_backend=None,
                        moe_runner_backend="flashinfer_megamoe",
                    )
                )
            ),
            {"speculative_moe_runner_backend": "flashinfer_trtllm"},
        )
        # user-set draft backend survives
        self.assertEqual(
            _speculative_moe_runner_default(
                ResolvedView(
                    SimpleNamespace(
                        speculative_moe_runner_backend="deep_gemm",
                        moe_runner_backend="auto",
                    )
                )
            ),
            {},
        )

    def test_dsa_split_backend_resolution_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _dsa_split_backend_resolution

        def _view(arch="DeepseekV32ForCausalLM", learnable_sink=False, **kw):
            hf = SimpleNamespace(architectures=[arch], learnable_sink=learnable_sink)
            defaults = dict(
                kv_cache_dtype="fp8_e4m3",
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
                enable_hisparse=False,
            )
            defaults.update(kw)
            return ResolvedView(
                SimpleNamespace(
                    _model_config=SimpleNamespace(
                        hf_config=hf, kv_lora_rank=512, qk_rope_head_dim=64
                    ),
                    **defaults,
                )
            )

        with (
            patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
            override_platform(is_npu=False),
            override_platform(is_xpu=False),
            override_platform(is_hip=False),
            patch("torch.cuda.get_device_capability", return_value=(9, 0)),
        ):
            # Hopper FP8 -> flashmla_kv both
            self.assertEqual(
                _dsa_split_backend_resolution(_view()),
                {
                    "dsa_prefill_backend": "flashmla_kv",
                    "dsa_decode_backend": "flashmla_kv",
                },
            )
            # Hopper bf16 -> flashmla_sparse / fa3
            self.assertEqual(
                _dsa_split_backend_resolution(_view(kv_cache_dtype="bfloat16")),
                {
                    "dsa_prefill_backend": "flashmla_sparse",
                    "dsa_decode_backend": "fa3",
                },
            )
            # user-set prefill survives; only decode defaulted
            self.assertEqual(
                _dsa_split_backend_resolution(_view(dsa_prefill_backend="trtllm")),
                {"dsa_decode_backend": "flashmla_kv"},
            )
            # hisparse arm takes precedence (CUDA fp8 -> flashmla_kv)
            self.assertEqual(
                _dsa_split_backend_resolution(_view(enable_hisparse=True)),
                {
                    "dsa_prefill_backend": "flashmla_kv",
                    "dsa_decode_backend": "flashmla_kv",
                },
            )
            for arch in ("HYV4ForCausalLM", "HYV4ForCausalLMNextN"):
                with self.subTest(arch=arch, backends="default"):
                    self.assertEqual(
                        _dsa_split_backend_resolution(
                            _view(arch=arch, learnable_sink=True)
                        ),
                        {
                            "dsa_prefill_backend": "flashmla_sparse",
                            "dsa_decode_backend": "flashmla_sparse",
                        },
                    )
                for field, value in (
                    ("dsa_prefill_backend", "fa3"),
                    ("dsa_decode_backend", "trtllm"),
                ):
                    with self.subTest(arch=arch, field=field, value=value):
                        with self.assertRaisesRegex(
                            ValueError, field.replace("_", "-")
                        ):
                            _dsa_split_backend_resolution(
                                _view(arch=arch, learnable_sink=True, **{field: value})
                            )
            # non-family arch declares nothing
            self.assertEqual(
                _dsa_split_backend_resolution(_view(arch="LlamaForCausalLM")), {}
            )
        with (
            patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
            override_platform(is_npu=False),
            override_platform(is_xpu=False),
            override_platform(is_hip=False),
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        ):
            self.assertEqual(
                _dsa_split_backend_resolution(_view(arch="GlmMoeDsaForCausalLM")),
                {
                    "dsa_prefill_backend": "flashinfer_sparse_mla",
                    "dsa_decode_backend": "flashinfer_sparse_mla",
                },
            )
        with (
            patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
            override_platform(is_npu=False),
            override_platform(is_xpu=False),
            override_platform(is_hip=True),
            patch("torch.cuda.get_device_capability", return_value=(9, 4)),
        ):
            # ROCm with both unset -> Triton for FP8 and BF16 KV cache.
            self.assertEqual(
                _dsa_split_backend_resolution(_view(kv_cache_dtype="bfloat16")),
                {
                    "dsa_prefill_backend": "triton",
                    "dsa_decode_backend": "triton",
                },
            )

    def test_flashinfer_allreduce_fusion_passes(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _deterministic_allreduce_fusion_disable,
            _enforce_disable_allreduce_fusion,
            _flashinfer_allreduce_fusion_auto_enable,
        )

        def _view(arch="Qwen3MoeForCausalLM", **kw):
            hf = SimpleNamespace(architectures=[arch])
            defaults = dict(
                flashinfer_allreduce_fusion_backend=None,
                tp_size=2,
                attn_dp_size=1,
                ep_join_mode=None,
                nnodes=1,
                moe_a2a_backend="none",
                enforce_disable_flashinfer_allreduce_fusion=False,
                enable_deterministic_inference=False,
            )
            defaults.update(kw)
            return ResolvedView(
                SimpleNamespace(_model_config=SimpleNamespace(hf_config=hf), **defaults)
            )

        # SM90 keeps the custom all-reduce; the fusion is opt-in there.
        with (
            _confidential_compute(False),
            override_platform(is_sm90=True),
            override_platform(is_sm100=False),
        ):
            self.assertEqual(_flashinfer_allreduce_fusion_auto_enable(_view()), {})

        with (
            _confidential_compute(False),
            override_platform(is_sm90=False),
            override_platform(is_sm100=True),
        ):
            self.assertEqual(
                _flashinfer_allreduce_fusion_auto_enable(_view()),
                {"flashinfer_allreduce_fusion_backend": "auto"},
            )
            for arch in (
                "NemotronH_Nano_Omni_Reasoning_V3",
                "NemotronH_Omni_Reasoning_V3",
            ):
                self.assertEqual(
                    _flashinfer_allreduce_fusion_auto_enable(_view(arch=arch)),
                    {"flashinfer_allreduce_fusion_backend": "auto"},
                )
            # guards: unsupported arch / tp==1 / dp attention / a2a backend
            self.assertEqual(
                _flashinfer_allreduce_fusion_auto_enable(
                    _view(arch="LlamaForCausalLM")
                ),
                {},
            )
            self.assertEqual(
                _flashinfer_allreduce_fusion_auto_enable(_view(tp_size=1)), {}
            )
            self.assertEqual(
                _flashinfer_allreduce_fusion_auto_enable(_view(attn_dp_size=2)),
                {},
            )
            self.assertEqual(
                _flashinfer_allreduce_fusion_auto_enable(
                    _view(moe_a2a_backend="deepep")
                ),
                {},
            )
            # user-set backend survives
            self.assertEqual(
                _flashinfer_allreduce_fusion_auto_enable(
                    _view(flashinfer_allreduce_fusion_backend="trtllm")
                ),
                {},
            )

        # SM100 auto-enables multi-node mnnvl, which needs NVLink multicast, so
        # Confidential Computing keeps only single-node trtllm.
        with (
            override_platform(is_sm90=False),
            override_platform(is_sm100=True),
        ):
            with _confidential_compute(False):
                self.assertEqual(
                    _flashinfer_allreduce_fusion_auto_enable(_view(nnodes=2)),
                    {"flashinfer_allreduce_fusion_backend": "auto"},
                )
            with _confidential_compute(True):
                self.assertEqual(
                    _flashinfer_allreduce_fusion_auto_enable(_view(nnodes=2)), {}
                )
                self.assertEqual(
                    _flashinfer_allreduce_fusion_auto_enable(_view()),
                    {"flashinfer_allreduce_fusion_backend": "trtllm"},
                )

        # enforce-disable wins over everything
        self.assertEqual(
            _enforce_disable_allreduce_fusion(
                _view(
                    flashinfer_allreduce_fusion_backend="auto",
                    enforce_disable_flashinfer_allreduce_fusion=True,
                )
            ),
            {"flashinfer_allreduce_fusion_backend": None},
        )
        self.assertEqual(_enforce_disable_allreduce_fusion(_view()), {})

        # deterministic inference disables an enabled fusion
        self.assertEqual(
            _deterministic_allreduce_fusion_disable(
                _view(
                    flashinfer_allreduce_fusion_backend="auto",
                    enable_deterministic_inference=True,
                )
            ),
            {"flashinfer_allreduce_fusion_backend": None},
        )
        self.assertEqual(
            _deterministic_allreduce_fusion_disable(
                _view(enable_deterministic_inference=True)
            ),
            {},
        )

    def test_cutedsl_prefill_backend_fill_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _cutedsl_prefill_backend_fill

        def _view(**kw):
            defaults = dict(
                attention_backend=None,
                decode_attention_backend="cutedsl_mla",
                prefill_attention_backend=None,
                kv_cache_dtype="auto",
            )
            defaults.update(kw)
            return ResolvedView(SimpleNamespace(**defaults))

        with override_platform(is_sm100=True):
            # decode-only cutedsl: prefill defaults to trtllm_mla
            self.assertEqual(
                _cutedsl_prefill_backend_fill(_view()),
                {"prefill_attention_backend": "trtllm_mla"},
            )
            # user-set prefill survives
            self.assertEqual(
                _cutedsl_prefill_backend_fill(_view(prefill_attention_backend="fa3")),
                {},
            )
            # cutedsl on the prefill side is rejected
            with self.assertRaises(AssertionError):
                _cutedsl_prefill_backend_fill(
                    _view(prefill_attention_backend="cutedsl_mla")
                )
            # unsupported kv dtype rejected
            with self.assertRaises(ValueError):
                _cutedsl_prefill_backend_fill(_view(kv_cache_dtype="fp8_e5m2"))
            # not a cutedsl config: nothing declared
            self.assertEqual(
                _cutedsl_prefill_backend_fill(_view(decode_attention_backend=None)),
                {},
            )
        with override_platform(is_sm100=False):
            with self.assertRaises(ValueError):
                _cutedsl_prefill_backend_fill(_view())

    def test_moss_vl_overrides_at_callable_level(self):
        from sglang.srt.arg_groups.model_overrides.moss_vl import _moss_vl_overrides

        def _args(**kw):
            defaults = dict(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
            )
            defaults.update(kw)
            ns = SimpleNamespace(**defaults)
            return ns

        # nothing set: prefill defaults to flashinfer
        self.assertEqual(
            _moss_vl_overrides(_args(), None),
            {"prefill_attention_backend": "flashinfer"},
        )
        # compatible user choice passes with no declaration
        self.assertEqual(
            _moss_vl_overrides(_args(attention_backend="flashinfer"), None), {}
        )
        # incompatible user choice rejected
        with self.assertRaises(AssertionError):
            _moss_vl_overrides(_args(attention_backend="fa3"), None)

    def test_dsa_kv_cache_dtype_default_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _dsa_kv_cache_dtype_default

        def _view(learnable_sink=False, **kw):
            hf = SimpleNamespace(
                architectures=["DeepseekV32ForCausalLM"], learnable_sink=learnable_sink
            )
            defaults = dict(
                kv_cache_dtype="auto",
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            )
            defaults.update(kw)
            return ResolvedView(
                SimpleNamespace(_model_config=SimpleNamespace(hf_config=hf), **defaults)
            )

        with (
            patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
            override_platform(is_npu=False),
            override_platform(is_xpu=False),
            override_platform(is_hip=False),
        ):
            with patch("torch.cuda.get_device_capability", return_value=(9, 0)):
                # Hopper: auto -> bfloat16
                self.assertEqual(
                    _dsa_kv_cache_dtype_default(_view()),
                    {"kv_cache_dtype": "bfloat16"},
                )
                # alias normalization
                self.assertEqual(
                    _dsa_kv_cache_dtype_default(_view(kv_cache_dtype="bf16")),
                    {"kv_cache_dtype": "bfloat16"},
                )
                # explicit value survives (no declaration)
                self.assertEqual(
                    _dsa_kv_cache_dtype_default(_view(kv_cache_dtype="fp8_e4m3")), {}
                )
                # unsupported dtype rejected
                with self.assertRaises(AssertionError):
                    _dsa_kv_cache_dtype_default(_view(kv_cache_dtype="fp8_e5m2"))
            with patch("torch.cuda.get_device_capability", return_value=(10, 0)):
                # Blackwell: auto -> fp8
                self.assertEqual(
                    _dsa_kv_cache_dtype_default(_view()),
                    {"kv_cache_dtype": "fp8_e4m3"},
                )
        # gfx950 reports capability 9.5.
        with (
            patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
            override_platform(is_npu=False),
            override_platform(is_xpu=False),
            override_platform(is_hip=True),
            patch("torch.cuda.get_device_capability", return_value=(9, 5)),
            patch(
                "sglang.srt.arg_groups.overrides.is_gfx95_supported",
                return_value=True,
            ),
            envs.SGLANG_USE_AITER.override(True),
        ):
            self.assertEqual(
                _dsa_kv_cache_dtype_default(_view()),
                {"kv_cache_dtype": "fp8_e4m3"},
            )
            for backend in ("triton", "tilelang"):
                self.assertEqual(
                    _dsa_kv_cache_dtype_default(
                        _view(dsa_prefill_backend=backend, dsa_decode_backend=backend)
                    ),
                    {"kv_cache_dtype": "fp8_e4m3"},
                )
            self.assertEqual(
                _dsa_kv_cache_dtype_default(_view(learnable_sink=True)),
                {"kv_cache_dtype": "bfloat16"},
            )
            self.assertEqual(
                _dsa_kv_cache_dtype_default(
                    _view(dsa_prefill_backend="aiter", dsa_decode_backend="aiter")
                ),
                {"kv_cache_dtype": "bfloat16"},
            )
            with envs.SGLANG_USE_AITER.override(False):
                self.assertEqual(
                    _dsa_kv_cache_dtype_default(_view()),
                    {"kv_cache_dtype": "bfloat16"},
                )
            with patch(
                "sglang.srt.arg_groups.overrides.is_gfx95_supported",
                return_value=False,
            ):
                self.assertEqual(
                    _dsa_kv_cache_dtype_default(_view()),
                    {"kv_cache_dtype": "bfloat16"},
                )

    def test_deepseek_v4_kv_cache_dtype_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deepseek_v4_kv_cache_dtype

        def _view(arch="DeepseekV4ForCausalLM", **kw):
            hf = SimpleNamespace(architectures=[arch])
            defaults = dict(kv_cache_dtype="auto", device="cuda")
            defaults.update(kw)
            return ResolvedView(
                SimpleNamespace(_model_config=SimpleNamespace(hf_config=hf), **defaults)
            )

        self.assertEqual(
            _deepseek_v4_kv_cache_dtype(_view()), {"kv_cache_dtype": "fp8_e4m3"}
        )
        # NPU pins bfloat16 regardless of the auto default
        self.assertEqual(
            _deepseek_v4_kv_cache_dtype(_view(device="npu")),
            {"kv_cache_dtype": "bfloat16"},
        )
        # explicit supported value survives
        self.assertEqual(
            _deepseek_v4_kv_cache_dtype(_view(kv_cache_dtype="bfloat16")), {}
        )
        with self.assertRaises(AssertionError):
            _deepseek_v4_kv_cache_dtype(_view(kv_cache_dtype="fp8_e5m2"))
        self.assertEqual(
            _deepseek_v4_kv_cache_dtype(_view(arch="LlamaForCausalLM")), {}
        )

    def test_deepseek_spec_moe_resolution_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deepseek_spec_moe_resolution
        from sglang.srt.environ import envs

        def _view(**kw):
            hf = SimpleNamespace(architectures=["DeepseekV3ForCausalLM"])
            defaults = dict(
                quantization="modelopt_fp4",
                speculative_algorithm="EAGLE",
                speculative_moe_runner_backend=None,
                speculative_moe_a2a_backend=None,
                ep_size=8,
            )
            defaults.update(kw)
            return ResolvedView(
                SimpleNamespace(_model_config=SimpleNamespace(hf_config=hf), **defaults)
            )

        with override_platform(is_hip=True):
            with patch.object(
                envs.SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE, "get", return_value=False
            ):
                self.assertEqual(
                    _deepseek_spec_moe_resolution(_view()),
                    {
                        "speculative_moe_runner_backend": "triton",
                        "speculative_moe_a2a_backend": "none",
                    },
                )
                # guards: quantization / algorithm / both fields user-set
                self.assertEqual(
                    _deepseek_spec_moe_resolution(_view(quantization="fp8")), {}
                )
                self.assertEqual(
                    _deepseek_spec_moe_resolution(_view(speculative_algorithm=None)),
                    {},
                )
                self.assertEqual(
                    _deepseek_spec_moe_resolution(
                        _view(
                            speculative_moe_runner_backend="flashinfer_trtllm",
                            speculative_moe_a2a_backend="none",
                        )
                    ),
                    {},
                )
            with patch.object(
                envs.SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE, "get", return_value=True
            ):
                self.assertEqual(
                    _deepseek_spec_moe_resolution(_view()),
                    {
                        "speculative_moe_runner_backend": "deep_gemm",
                        "speculative_moe_a2a_backend": "deepep",
                    },
                )
                with self.assertRaises(ValueError):
                    _deepseek_spec_moe_resolution(_view(ep_size=1))
        # the arm is HIP-only
        with override_platform(is_hip=False):
            self.assertEqual(_deepseek_spec_moe_resolution(_view()), {})

    def test_mamba_radix_cache_resolution_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _mamba_radix_cache_resolution,
            supports_mamba_cache_extra_buffer,
        )

        def _view(arch, layer_types=None, **kw):
            hf = SimpleNamespace(architectures=[arch])
            if layer_types is not None:
                hf.layer_types = layer_types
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

        # arch guard: non-mamba arch declares nothing
        self.assertEqual(_mamba_radix_cache_resolution(_view("LlamaForCausalLM")), {})
        # radix cache disabled: nothing to resolve
        self.assertEqual(
            _mamba_radix_cache_resolution(
                _view("Qwen3NextForCausalLM", disable_radix_cache=True)
            ),
            {},
        )
        # auto + overlap wanted + extra-buffer support -> extra_buffer
        self.assertEqual(
            _mamba_radix_cache_resolution(_view("Qwen3NextForCausalLM")),
            {
                "uses_mamba_radix_cache": True,
                "mamba_radix_cache_strategy": "extra_buffer",
            },
        )
        self.assertEqual(
            _mamba_radix_cache_resolution(_view("BailingMoeV3ForCausalLM")),
            {
                "uses_mamba_radix_cache": True,
                "mamba_radix_cache_strategy": "extra_buffer",
            },
        )
        # auto + no extra-buffer support (Lfm2) -> no_buffer + overlap disable
        self.assertEqual(
            _mamba_radix_cache_resolution(_view("Lfm2ForCausalLM")),
            {
                "uses_mamba_radix_cache": True,
                "mamba_radix_cache_strategy": "no_buffer",
                "disable_overlap_schedule": True,
            },
        )
        # neither overlap nor paging wanted -> no_buffer even when supported
        declared = _mamba_radix_cache_resolution(
            _view("Qwen3NextForCausalLM", disable_overlap_schedule=True, page_size=1)
        )
        self.assertEqual(declared["mamba_radix_cache_strategy"], "no_buffer")
        self.assertIs(declared["disable_overlap_schedule"], True)
        # paging alone wants the extra buffer
        self.assertEqual(
            _mamba_radix_cache_resolution(
                _view(
                    "Qwen3NextForCausalLM", disable_overlap_schedule=True, page_size=64
                )
            )["mamba_radix_cache_strategy"],
            "extra_buffer",
        )
        # user-set strategy: only the routing marker is declared
        self.assertEqual(
            _mamba_radix_cache_resolution(
                _view(
                    "Qwen3NextForCausalLM",
                    mamba_radix_cache_strategy="extra_buffer_lazy",
                )
            ),
            {"uses_mamba_radix_cache": True},
        )
        # NemotronH routes through the pass (covered by the guard union,
        # not the branch chain — its hook invokes the handler)
        for architecture in (
            "NemotronHForCausalLM",
            "NemotronH_Nano_Omni_Reasoning_V3",
            "NemotronH_Omni_Reasoning_V3",
        ):
            with self.subTest(architecture=architecture):
                self.assertEqual(
                    _mamba_radix_cache_resolution(_view(architecture)),
                    {
                        "uses_mamba_radix_cache": True,
                        "mamba_radix_cache_strategy": "extra_buffer",
                    },
                )
        # GraniteMoeHybrid is guarded on mamba layer types
        self.assertEqual(
            _mamba_radix_cache_resolution(
                _view("GraniteMoeHybridForCausalLM", layer_types=["attention"])
            ),
            {},
        )
        self.assertEqual(
            _mamba_radix_cache_resolution(
                _view("GraniteMoeHybridForCausalLM", layer_types=["mamba", "attention"])
            )["mamba_radix_cache_strategy"],
            "extra_buffer",
        )
        # extra-buffer support requires the triton linear-attn backend
        self.assertFalse(
            supports_mamba_cache_extra_buffer(
                SimpleNamespace(linear_attn_backend="fla"),
                SimpleNamespace(architectures=["Qwen3NextForCausalLM"]),
            )
        )
        self.assertTrue(
            supports_mamba_cache_extra_buffer(
                SimpleNamespace(
                    linear_attn_backend="triton",
                    linear_attn_prefill_backend="flashinfer",
                ),
                SimpleNamespace(architectures=["Qwen3_5MoeForConditionalGeneration"]),
            )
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

    def test_qwen3_5_hybrid_coupled_declaration(self):
        from sglang.srt.arg_groups.model_overrides.qwen3_5 import (
            _qwen3_5_hybrid_overrides,
        )

        def _args(default_backend, **kw):
            defaults = dict(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                mamba_radix_cache_strategy="auto",
                disable_radix_cache=False,
                speculative_algorithm=None,
            )
            defaults.update(kw)
            args = SimpleNamespace(**defaults)
            args.default_backend_for_test = default_backend
            args._model_config = SimpleNamespace(attention_arch=AttentionArch.MHA)
            return args

        with (
            override_platform(is_sm100=True),
            patch.object(
                qwen3_5_module,
                "get_default_attn_backend",
                lambda server_args, **_: server_args.default_backend_for_test,
            ),
        ):
            # radix on + no extra buffer + no spec -> page_size=1 path
            self.assertEqual(
                _qwen3_5_hybrid_overrides(_args("trtllm_mha"), None),
                {"attention_backend": "triton", "page_size": 1},
            )
            # spec decoding present -> trtllm_mha + page 64 (coupled)
            self.assertEqual(
                _qwen3_5_hybrid_overrides(
                    _args("trtllm_mha", speculative_algorithm="EAGLE"), None
                ),
                {"attention_backend": "trtllm_mha", "page_size": 64},
            )
            # user-set backend: nothing declared
            self.assertEqual(
                _qwen3_5_hybrid_overrides(
                    _args("trtllm_mha", attention_backend="fa3"), None
                ),
                {},
            )
            # the mamba pass ran before this dispatch and stashed the
            # extra-buffer strategy: the callable must see it through the
            # view (SM100 hybrid keeps trtllm_mha + page 64)
            self.assertEqual(
                _qwen3_5_hybrid_overrides(
                    _args(
                        "trtllm_mha",
                        _resolved_overrides=[
                            (
                                "_mamba_radix_cache_declarations",
                                {"mamba_radix_cache_strategy": "extra_buffer"},
                            )
                        ],
                    ),
                    None,
                ),
                {"attention_backend": "trtllm_mha", "page_size": 64},
            )
        with override_platform(is_sm100=False):
            self.assertEqual(_qwen3_5_hybrid_overrides(_args("fa3"), None), {})

    def test_qwen3vl_page_size(self):
        from sglang.srt.arg_groups.model_overrides.qwen3_vl import _qwen3vl_overrides

        with override_platform(is_hip=True):
            with patch("sglang.srt.environ.envs.SGLANG_USE_AITER_UNIFIED_ATTN") as e:
                e.get.return_value = True
                self.assertEqual(
                    _qwen3vl_overrides(SimpleNamespace(page_size=None), None),
                    {"page_size": 16},
                )
                self.assertEqual(
                    _qwen3vl_overrides(SimpleNamespace(page_size=64), None), {}
                )

    def test_moe_runner_quant_constraint_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _moe_runner_backend_quant_constraints,
        )

        def _view(**kw):
            defaults = dict(
                quantization=None,
                moe_runner_backend="auto",
                moe_a2a_backend="none",
            )
            defaults.update(kw)
            return ResolvedView(SimpleNamespace(**defaults))

        with override_platform(is_sm100=True):
            self.assertEqual(
                _moe_runner_backend_quant_constraints(
                    _view(quantization="nvfp4_online")
                ),
                {"moe_runner_backend": "flashinfer_trtllm"},
            )
            with self.assertRaises(ValueError):  # incompatible explicit backend
                _moe_runner_backend_quant_constraints(
                    _view(quantization="nvfp4_online", moe_runner_backend="triton")
                )
        self.assertEqual(
            _moe_runner_backend_quant_constraints(_view(quantization="mxfp8")),
            {"moe_runner_backend": "flashinfer_trtllm"},
        )
        # gfx950 accepts --moe-runner-backend aiter for MXFP8 only with aiter enabled
        with (
            override_platform(is_hip=True),
            patch(
                "sglang.srt.arg_groups.overrides.is_gfx95_supported",
                return_value=True,
            ),
        ):
            aiter_view = dict(quantization="mxfp8", moe_runner_backend="aiter")
            with envs.SGLANG_USE_AITER.override(True):
                self.assertEqual(
                    _moe_runner_backend_quant_constraints(_view(**aiter_view)), {}
                )
            with envs.SGLANG_USE_AITER.override(False):
                self.assertEqual(
                    _moe_runner_backend_quant_constraints(_view(**aiter_view)),
                    {"moe_runner_backend": "triton"},
                )
        with override_platform(is_sm120=True):
            self.assertEqual(
                _moe_runner_backend_quant_constraints(
                    _view(quantization="modelopt_fp4")
                ),
                {"moe_runner_backend": "flashinfer_cutlass"},
            )
        self.assertEqual(_moe_runner_backend_quant_constraints(_view()), {})

    def test_gguf_quantization_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _gguf_quantization

        with patch(
            "sglang.srt.hf_transformers.check_gguf_file",
            return_value=True,
        ):
            self.assertEqual(
                _gguf_quantization(
                    ResolvedView(
                        SimpleNamespace(load_format="auto", model_path="x.gguf")
                    )
                ),
                {"quantization": "gguf"},
            )
            self.assertEqual(
                _gguf_quantization(
                    ResolvedView(
                        SimpleNamespace(load_format="safetensors", model_path="x")
                    )
                ),
                {},
            )

    def test_m3_fp8_attn_gemm_resolution(self):
        from sglang.srt.arg_groups.model_overrides.minimax_m3 import (
            _minimax_m3_overrides,
        )
        from sglang.srt.server_args import m3_fp8_attn_gemm_enabled

        def _args(**kw):
            defaults = dict(
                attention_backend="trtllm_mha",
                kv_cache_dtype="fp8_e4m3",
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        with override_platform(is_sm100=True):
            # e4m3 + trtllm_mha + SM100: mode active
            self.assertTrue(m3_fp8_attn_gemm_enabled(_args()))
            # fa4 dense backend: mode inactive (no fp8-q GEMM path)
            self.assertFalse(m3_fp8_attn_gemm_enabled(_args(attention_backend="fa4")))
            # bf16 KV: mode inactive
            self.assertFalse(m3_fp8_attn_gemm_enabled(_args(kv_cache_dtype="auto")))
            # e5m2: mode inactive (fmha_sm100's variant lookup would silently
            # dispatch the e4m3 kernel)
            self.assertFalse(m3_fp8_attn_gemm_enabled(_args(kv_cache_dtype="fp8_e5m2")))
            # SGLANG_DISABLE_M3_FP8_ATTN_GEMM kill switch wins over an
            # otherwise-active config
            with envs.SGLANG_DISABLE_M3_FP8_ATTN_GEMM.override(True):
                self.assertFalse(m3_fp8_attn_gemm_enabled(_args()))
        with override_platform(is_sm100=False):
            # non-SM100: mode inactive
            self.assertFalse(m3_fp8_attn_gemm_enabled(_args()))

        def _m3_args(**kw):
            defaults = dict(
                quantization=None,
                _quantization_explicitly_unset=True,
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                page_size=None,
                moe_runner_backend="auto",
                kv_cache_dtype="auto",
            )
            defaults.update(kw)
            ns = SimpleNamespace(**defaults)
            return ns

        hf = SimpleNamespace()
        # `hf` carries no `quantization_config`, which is what an unquantized
        # checkpoint looks like -- no stub needed to say so.
        with override_platform(is_hip=False), override_platform(is_sm100=True):
            # fp8_e4m3 KV: SM100 backend default flips to trtllm_mha (the only
            # dense backend with the fp8-q GEMM path); page snaps to 128
            ov = _minimax_m3_overrides(_m3_args(kv_cache_dtype="fp8_e4m3"), hf)
            self.assertEqual(ov["attention_backend"], "trtllm_mha")
            self.assertEqual(ov["page_size"], 128)
            # auto KV: fa4 stays the SM100 default
            ov = _minimax_m3_overrides(_m3_args(), hf)
            self.assertEqual(ov["attention_backend"], "fa4")
            self.assertEqual(ov["page_size"], 128)
            # e5m2 KV: stays on fa4 + the widening Triton path, and warns
            with self.assertLogs(
                "sglang.srt.arg_groups.model_overrides.minimax_m3", level="WARNING"
            ) as logs:
                ov = _minimax_m3_overrides(_m3_args(kv_cache_dtype="fp8_e5m2"), hf)
            self.assertEqual(ov["attention_backend"], "fa4")
            self.assertIn("fp8_e5m2", "\n".join(logs.output))
            # explicit backend choice is never overridden
            ov = _minimax_m3_overrides(
                _m3_args(kv_cache_dtype="fp8_e4m3", attention_backend="fa4"), hf
            )
            self.assertNotIn("attention_backend", ov)
            # kill switch also reverts the SM100 backend default to fa4
            with envs.SGLANG_DISABLE_M3_FP8_ATTN_GEMM.override(True):
                ov = _minimax_m3_overrides(_m3_args(kv_cache_dtype="fp8_e4m3"), hf)
            self.assertEqual(ov["attention_backend"], "fa4")
            self.assertEqual(ov["page_size"], 128)

    def test_page_constraint_passes_at_callable_level(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _fa4_page_constraint,
            _intel_xpu_page_constraint,
            _mla_backend_page_constraints,
        )

        def _view(**kw):
            defaults = dict(
                attention_backend=None,
                decode_attention_backend=None,
                prefill_attention_backend=None,
                speculative_draft_attention_backend=None,
                page_size=1,
                # `use_mla_backend` reads the model configuration; a non-MLA
                # one keeps these assertions about the page constraints.
                _model_config=SimpleNamespace(
                    attention_arch=None, hf_config=SimpleNamespace(architectures=[])
                ),
            )
            defaults.update(kw)
            return ResolvedView(SimpleNamespace(**defaults))

        # flashmla snaps to 64 (unconditional within the backend match)
        self.assertEqual(
            _mla_backend_page_constraints(_view(attention_backend="flashmla")),
            {"page_size": 64},
        )
        # trtllm_mla with already-valid page: no declaration
        self.assertEqual(
            _mla_backend_page_constraints(
                _view(attention_backend="trtllm_mla", page_size=32)
            ),
            {},
        )
        # chained: flashmla via decode -> 64, then trtllm_mha accepts 64
        self.assertEqual(
            _mla_backend_page_constraints(
                _view(
                    decode_attention_backend="flashmla",
                    prefill_attention_backend="trtllm_mha",
                )
            ),
            {"page_size": 64},
        )
        # trtllm_mha accepts 128 (trtllm-gen dynamic tokens-per-page kernels)
        self.assertEqual(
            _mla_backend_page_constraints(
                _view(attention_backend="trtllm_mha", page_size=128)
            ),
            {},
        )
        # trtllm_mha with an unsupported page still snaps to 64
        self.assertEqual(
            _mla_backend_page_constraints(
                _view(attention_backend="trtllm_mha", page_size=256)
            ),
            {"page_size": 64},
        )
        # no matching backend: nothing declared
        self.assertEqual(_mla_backend_page_constraints(_view()), {})

        with override_platform(is_sm100=True):
            self.assertEqual(
                _fa4_page_constraint(
                    _view(
                        attention_backend="fa4",
                        speculative_eagle_topk=None,
                    )
                ),
                {"page_size": 128},
            )
            self.assertEqual(
                _fa4_page_constraint(
                    _view(
                        attention_backend="fa4",
                        speculative_eagle_topk=2,  # EAGLE topk>1 keeps default
                    )
                ),
                {},
            )

        # page_size 1 is accepted: the flat page table runs the non-paged varlen
        # kernel.
        self.assertEqual(
            _intel_xpu_page_constraint(
                _view(
                    decode_attention_backend="intel_xpu",
                )
            ),
            {},
        )
        # an unsupported page still snaps to 128
        self.assertEqual(
            _intel_xpu_page_constraint(
                _view(
                    decode_attention_backend="intel_xpu",
                    page_size=32,  # non-MLA accepts only 1, 64, 128
                )
            ),
            {"page_size": 128},
        )
        self.assertEqual(
            _intel_xpu_page_constraint(
                _view(
                    decode_attention_backend="intel_xpu",
                    _model_config=SimpleNamespace(attention_arch=AttentionArch.MLA),
                    page_size=16,  # MLA decode accepts 16
                )
            ),
            {},
        )
        # MLA does not inherit MHA's page_size 1: mla_decode has no page_size 1 path.
        self.assertEqual(
            _intel_xpu_page_constraint(
                _view(
                    decode_attention_backend="intel_xpu",
                    _model_config=SimpleNamespace(attention_arch=AttentionArch.MLA),
                    page_size=1,
                )
            ),
            {"page_size": 128},
        )

    def test_monolith_attention_families_at_callable_level(self):
        from sglang.srt.arg_groups.model_overrides.falcon_h1 import (
            _falcon_h1_jet_overrides,
        )
        from sglang.srt.arg_groups.model_overrides.gemma4 import _gemma4_overrides
        from sglang.srt.arg_groups.model_overrides.glm4_moe import _glm4_moe_overrides
        from sglang.srt.arg_groups.model_overrides.granitemoehybrid import (
            _granite_moe_hybrid_overrides,
        )
        from sglang.srt.arg_groups.model_overrides.lfm2 import _lfm2_overrides
        from sglang.srt.arg_groups.model_overrides.llama4 import _llama4_overrides
        from sglang.srt.arg_groups.model_overrides.minicpmv import (
            _minicpm_v4_6_overrides,
        )

        def _args(**kw):
            defaults = dict(
                device="cuda",
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                # keep the (now-absorbed) quant/moe blocks inert so these
                # assertions stay attention-only
                moe_runner_backend="triton",
                quantization=None,
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        with override_platform(is_sm100=True):
            self.assertEqual(
                _llama4_overrides(_args(), None), {"attention_backend": "trtllm_mha"}
            )
            self.assertEqual(_llama4_overrides(_args(device="cpu"), None), {})
            self.assertEqual(
                _llama4_overrides(_args(attention_backend="fa3"), None), {}
            )
            self.assertEqual(
                _gemma4_overrides(_args(), None), {"attention_backend": "trtllm_mha"}
            )
            self.assertEqual(
                _minicpm_v4_6_overrides(_args(), None),
                {"attention_backend": "triton"},
            )
            self.assertEqual(
                _falcon_h1_jet_overrides(_args(), None),
                {"attention_backend": "triton"},
            )
            self.assertEqual(
                _granite_moe_hybrid_overrides(
                    _args(), SimpleNamespace(layer_types=["mamba", "attention"])
                ),
                {"attention_backend": "flashinfer"},
            )
            self.assertEqual(
                _granite_moe_hybrid_overrides(
                    _args(), SimpleNamespace(layer_types=["attention"])
                ),
                {},
            )
            self.assertEqual(
                _lfm2_overrides(_args(), None), {"attention_backend": "flashinfer"}
            )
        with override_platform(is_sm100=False):
            self.assertEqual(_minicpm_v4_6_overrides(_args(), None), {})
            with override_platform(is_sm90=True):
                self.assertEqual(
                    _llama4_overrides(_args(), None), {"attention_backend": "fa3"}
                )
            self.assertEqual(
                _gemma4_overrides(_args(), None), {"attention_backend": "triton"}
            )
        # Glm4Moe: unconditional tf32 declaration + (sm100) quant/moe absorption
        with override_platform(is_sm100=False):
            self.assertEqual(
                _glm4_moe_overrides(None, None), {"enable_tf32_matmul": True}
            )
        with override_platform(is_sm100=True):
            self.assertEqual(
                _glm4_moe_overrides(
                    SimpleNamespace(
                        quantization=None,
                        _quantization_explicitly_unset=False,
                        moe_a2a_backend="none",
                        moe_runner_backend="auto",
                    ),
                    SimpleNamespace(
                        quantization_config={"quant_method": "modelopt_fp4"}
                    ),
                ),
                {
                    "quantization": "modelopt_fp4",
                    "moe_runner_backend": "flashinfer_trtllm",
                    "enable_tf32_matmul": True,
                },
            )

    def test_gemma4_uses_oot_platform_attention_backend(self):
        from sglang.srt.arg_groups.model_overrides.gemma4 import (
            _gemma4_overrides,
            gemma4_attention_backends,
        )

        def _args(**kw):
            defaults = dict(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                moe_runner_backend="triton",
                quantization=None,
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        platform = Mock(spec=SRTPlatform)
        platform.is_out_of_tree.return_value = True
        platform.get_default_attention_backend.return_value = "custom_attention"

        with patch.object(gemma4_module, "current_platform", platform):
            self.assertEqual(
                _gemma4_overrides(_args(), None),
                {"attention_backend": "custom_attention"},
            )
            self.assertEqual(
                _gemma4_overrides(_args(attention_backend="triton"), None), {}
            )
            self.assertEqual(
                _gemma4_overrides(
                    _args(prefill_attention_backend="custom_attention"), None
                ),
                {"attention_backend": "custom_attention"},
            )
            self.assertEqual(
                _gemma4_overrides(
                    _args(decode_attention_backend="custom_attention"), None
                ),
                {"attention_backend": "custom_attention"},
            )
            self.assertEqual(
                _gemma4_overrides(
                    _args(),
                    SimpleNamespace(architectures=["DiffusionGemmaForBlockDiffusion"]),
                ),
                {"attention_backend": "triton"},
            )
            self.assertIn("custom_attention", gemma4_attention_backends())
            self.assertIn("fa4", gemma4_attention_backends())

    def test_gemma4_explicit_builtin_backend_does_not_require_oot_default(self):
        from sglang.srt.arg_groups.model_overrides.gemma4 import (
            _gemma4_overrides,
            gemma4_attention_backends,
        )

        args = SimpleNamespace(
            attention_backend="triton",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            moe_runner_backend="triton",
            quantization=None,
        )
        split_args = SimpleNamespace(
            attention_backend=None,
            prefill_attention_backend="triton",
            decode_attention_backend="triton",
            moe_runner_backend="triton",
            quantization=None,
        )
        platform = Mock(spec=SRTPlatform)
        platform.is_out_of_tree.return_value = True
        platform.get_default_attention_backend.side_effect = NotImplementedError

        with patch.object(gemma4_module, "current_platform", platform):
            self.assertEqual(_gemma4_overrides(args, None), {})
            self.assertEqual(_gemma4_overrides(split_args, None), {})
            platform.get_default_attention_backend.assert_not_called()
            self.assertIn("triton", gemma4_attention_backends())
            platform.get_default_attention_backend.assert_called_once()

    def test_deepseek_moe_quant_slot_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deepseek_moe_quant_resolution

        def _view(arch="DeepseekV32ForCausalLM", quant_cfg=None, **kw):
            defaults = dict(
                quantization=None,
                _quantization_explicitly_unset=False,
                moe_a2a_backend="none",
                moe_runner_backend="auto",
                _model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(
                        architectures=[arch], quantization_config=quant_cfg
                    )
                ),
            )
            defaults.update(kw)
            return ResolvedView(SimpleNamespace(**defaults))

        with override_platform(is_sm100=True):
            with patch.object(
                overrides_module, "get_quantization_config", return_value="fp8"
            ):
                # config-declared quant: detected + moe runner
                self.assertEqual(
                    _deepseek_moe_quant_resolution(_view()),
                    {
                        "quantization": "fp8",
                        "moe_runner_backend": "flashinfer_trtllm",
                    },
                )
            # non-deepseek arch guard (end-state list execution safety)
            self.assertEqual(
                _deepseek_moe_quant_resolution(_view(arch="LlamaForCausalLM")), {}
            )
        with override_platform(is_sm100=False):
            self.assertEqual(_deepseek_moe_quant_resolution(_view()), {})

    def test_data_parallelism_and_a2a_passes(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _a2a_ep_size,
            _data_parallelism_defaults,
        )

        self.assertEqual(
            _data_parallelism_defaults(
                ResolvedView(
                    SimpleNamespace(dp_size=1, attn_dp_size=1, ep_join_mode=None)
                )
            ),
            {"enable_dp_lm_head": False},
        )
        for dp_size, attn_dp_size in ((2, 1), (1, 2)):
            with self.subTest(dp_size=dp_size, attn_dp_size=attn_dp_size):
                self.assertEqual(
                    _data_parallelism_defaults(
                        ResolvedView(
                            SimpleNamespace(
                                dp_size=dp_size,
                                attn_dp_size=attn_dp_size,
                                ep_join_mode=None,
                            )
                        )
                    ),
                    {},
                )

        self.assertEqual(
            _a2a_ep_size(
                ResolvedView(
                    SimpleNamespace(moe_a2a_backend="deepep", ep_size=1, tp_size=8)
                )
            ),
            {"ep_size": 8},
        )
        self.assertEqual(
            _a2a_ep_size(
                ResolvedView(
                    SimpleNamespace(
                        moe_a2a_backend="none",
                        speculative_moe_a2a_backend=None,
                        ep_size=1,
                        tp_size=8,
                    )
                )
            ),
            {},
        )
        self.assertEqual(
            _a2a_ep_size(
                ResolvedView(
                    SimpleNamespace(
                        moe_a2a_backend="none",
                        speculative_moe_a2a_backend="ascend_ops",
                        ep_size=1,
                        tp_size=8,
                    )
                )
            ),
            {},
        )

    def test_deepseek_family_order_safe_declarations(self):
        from sglang.srt.arg_groups.model_overrides.deepseek_v2 import (
            _deepseek_family_overrides,
        )

        def _args(**kw):
            defaults = dict(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                enable_prefill_cp=False,
                dcp_size=1,
                attn_cp_size=1,
                moe_dense_tp_size=None,
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        # DSA path on CUDA: dsa fill + page 64
        with patch(
            "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True
        ):
            with override_platform(is_npu=False):
                with override_platform(is_xpu=False):
                    with override_platform(is_hip=False):
                        self.assertEqual(
                            _deepseek_family_overrides(_args(), None),
                            {"attention_backend": "dsa", "page_size": 64},
                        )
                        for arch in ("HYV4ForCausalLM", "HYV4ForCausalLMNextN"):
                            hf_config = SimpleNamespace(architectures=[arch])
                            with self.subTest(arch=arch, prefill_cp=True):
                                with self.assertRaisesRegex(
                                    ValueError, "--enable-prefill-cp.*HYV4"
                                ):
                                    _deepseek_family_overrides(
                                        _args(enable_prefill_cp=True), hf_config
                                    )
                            with self.subTest(arch=arch, dcp_size=2):
                                with self.assertRaisesRegex(
                                    ValueError, "--dcp-size > 1.*HYV4"
                                ):
                                    _deepseek_family_overrides(
                                        _args(dcp_size=2), hf_config
                                    )
                    # HIP without the preshuffle path: page 1
                    with override_platform(is_hip=True):
                        with patch(
                            "sglang.srt.layers.attention.dsa.utils.aiter_can_use_preshuffle_paged_mqa",
                            return_value=False,
                        ):
                            self.assertEqual(
                                _deepseek_family_overrides(_args(), None),
                                {"attention_backend": "dsa", "page_size": 1},
                            )
        # DSA CP (zigzag): the coupled parallel-field declaration
        with patch(
            "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True
        ):
            with override_platform(is_npu=False):
                with override_platform(is_xpu=False):
                    with override_platform(is_hip=False):
                        result = _deepseek_family_overrides(
                            _args(
                                enable_prefill_cp=True,
                                cp_strategy="zigzag",
                                tp_size=8,
                                dp_size=1,
                                attn_dp_size=1,
                                ep_size=1,
                                moe_a2a_backend="none",
                                kv_cache_dtype="auto",
                            ),
                            None,
                        )
                        self.assertEqual(
                            result,
                            {
                                "attention_backend": "dsa",
                                "page_size": 64,
                                "moe_dense_tp_size": 1,
                                "moe_a2a_backend": "deepep",
                                "ep_size": 8,
                                "attn_cp_size": 8,
                            },
                        )
                        # Interleave keeps attention DP and the configured dense TP.
                        for attn_dp_size, dense_tp_size, cp_size, expected_cp in (
                            (1, None, 1, 8),
                            (2, 8, 1, 4),
                            (2, 1, 1, 4),
                            # An explicit CP2 leaves two attention-TP ranks
                            # within each DP group; it must not become CP4.
                            (2, 8, 2, 2),
                        ):
                            result = _deepseek_family_overrides(
                                _args(
                                    enable_prefill_cp=True,
                                    cp_strategy="interleave",
                                    tp_size=8,
                                    dp_size=1,
                                    attn_dp_size=attn_dp_size,
                                    attn_cp_size=cp_size,
                                    moe_dense_tp_size=dense_tp_size,
                                    ep_size=1,
                                    moe_a2a_backend="none",
                                    kv_cache_dtype="auto",
                                ),
                                None,
                            )
                            self.assertEqual(result["attn_cp_size"], expected_cp)
                            self.assertNotIn("moe_dense_tp_size", result)
                            self.assertNotIn("ep_size", result)
                            self.assertNotIn("moe_a2a_backend", result)
                        # --dp-size N no longer means attention DP here.
                        with self.assertRaisesRegex(ValueError, "use --attn-dp-size 2"):
                            _deepseek_family_overrides(
                                _args(
                                    enable_prefill_cp=True,
                                    cp_strategy="interleave",
                                    tp_size=8,
                                    dp_size=2,
                                    attn_dp_size=1,
                                ),
                                None,
                            )

        # MLA path on sm100: trtllm_mla fill (all three backends unset)
        with patch(
            "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=False
        ):
            with override_platform(is_sm100=True):
                self.assertEqual(
                    _deepseek_family_overrides(_args(), None),
                    {"attention_backend": "trtllm_mla"},
                )
                self.assertEqual(
                    _deepseek_family_overrides(
                        _args(decode_attention_backend="fa3"), None
                    ),
                    {},
                )
            with override_platform(is_sm100=False):
                self.assertEqual(_deepseek_family_overrides(_args(), None), {})

    def test_qwen3_moe_family_quant_absorption(self):
        from sglang.srt.arg_groups.model_overrides.qwen3_moe import (
            _qwen3_moe_family_overrides,
        )

        with override_platform(is_sm100=True):
            self.assertEqual(
                _qwen3_moe_family_overrides(
                    SimpleNamespace(
                        quantization=None,
                        _quantization_explicitly_unset=False,
                        moe_a2a_backend="none",
                        moe_runner_backend="auto",
                    ),
                    _hf("fp8", architectures=["Qwen3MoeForCausalLM"]),
                ),
                {
                    "quantization": "fp8",
                    "moe_runner_backend": "flashinfer_trtllm",
                },
            )
        with override_platform(is_sm100=False):
            self.assertEqual(_qwen3_moe_family_overrides(None, None), {})

    def test_qwen3_moe_family_covers_text_only_qwen3_5(self):
        """Text-only Qwen3.5 checkpoints (Qwen3.8-2.4T-A95B ships as
        Qwen3_5MoeForCausalLM) take the family's SM100 MoE runner rule, as their
        multimodal siblings do. Under auto, ModelOpt NVFP4 MoE weights were
        otherwise prepared for another runner than the kernel takes (#48108)."""
        args = SimpleNamespace(
            quantization="modelopt_mixed",
            _quantization_explicitly_unset=False,
            moe_a2a_backend="none",
            moe_runner_backend="auto",
        )
        for arch in ("Qwen3_5MoeForCausalLM", "Qwen3_5ForCausalLM"):
            hf_config = SimpleNamespace(
                architectures=[arch],
                quantization_config={
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {
                        "model.layers.0.mlp.experts": {"quant_algo": "NVFP4"}
                    },
                },
            )
            with self.subTest(arch=arch), override_platform(is_sm100=True):
                self.assertEqual(
                    collect_model_override_declarations(arch, args, hf_config),
                    [
                        (
                            "_qwen3_moe_family_overrides",
                            {"moe_runner_backend": "flashinfer_trtllm"},
                        )
                    ],
                )

    def test_qwen3_moe_family_mixed_precision_moe_runner(self):
        from sglang.srt.arg_groups.model_overrides.qwen3_moe import (
            _qwen3_moe_family_overrides,
        )

        def _mixed(expert_algo):
            return SimpleNamespace(
                architectures=["Qwen4ExpForConditionalGeneration"],
                quantization_config={
                    "quant_method": "modelopt_mixed",
                    "quantized_layers": {
                        "model.language_model.layers.0.mlp.experts": {
                            "quant_algo": expert_algo
                        }
                    },
                },
            )

        args = SimpleNamespace(
            quantization="modelopt_mixed",
            _quantization_explicitly_unset=False,
            moe_a2a_backend="none",
            moe_runner_backend="auto",
        )
        with override_platform(is_sm100=True):
            # W4A4 experts take trtllm-gen like modelopt_fp4; W4A16 has no
            # trtllm-gen kernel and goes to marlin.
            self.assertEqual(
                _qwen3_moe_family_overrides(args, _mixed("NVFP4")),
                {"moe_runner_backend": "flashinfer_trtllm"},
            )
            self.assertEqual(
                _qwen3_moe_family_overrides(args, _mixed("W4A16_NVFP4")),
                {"moe_runner_backend": "marlin"},
            )

    def test_qwen3_moe_family_w4a16_explicit_runner(self):
        """Keep opted-in CuTe DSL v2 W4A16 accepted and auto routed to Marlin."""
        from sglang.srt.arg_groups.model_overrides.qwen3_moe import (
            _qwen3_moe_family_overrides,
        )

        hf_config = SimpleNamespace(
            architectures=["Qwen4ExpForConditionalGeneration"],
            quantization_config={
                "quant_method": "modelopt_mixed",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.experts": {
                        "quant_algo": "W4A16_NVFP4"
                    }
                },
            },
        )
        cases = [
            ("auto", "none", False, {"moe_runner_backend": "marlin"}),
            ("auto", "none", True, {"moe_runner_backend": "marlin"}),
            ("marlin", "none", False, {}),
            ("marlin", "none", True, {}),
            ("flashinfer_cutedsl", "none", True, {}),
            ("flashinfer_cutedsl", "flashinfer_nvlink_one_sided", True, {}),
            ("flashinfer_cutedsl", "none", False, None),
            ("flashinfer_cutedsl", "flashinfer_nvlink_one_sided", False, None),
            ("flashinfer_cutedsl", "deepep", True, None),
            ("flashinfer_cutlass", "none", True, None),
            ("flashinfer_trtllm", "none", True, None),
        ]
        for runner, a2a, w4a16_enabled, expected in cases:
            with (
                self.subTest(runner=runner, a2a=a2a, w4a16=w4a16_enabled),
                override_platform(is_sm100=True),
                envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.override(w4a16_enabled),
            ):
                args = SimpleNamespace(
                    quantization=None,
                    _quantization_explicitly_unset=False,
                    moe_a2a_backend=a2a,
                    moe_runner_backend=runner,
                )
                if expected is None:
                    with self.assertRaisesRegex(ValueError, "W4A16_NVFP4"):
                        _qwen3_moe_family_overrides(args, hf_config)
                else:
                    self.assertEqual(
                        _qwen3_moe_family_overrides(args, hf_config),
                        {"quantization": "modelopt_mixed", **expected},
                    )

    def test_step3p_declarations_at_callable_level(self):
        from sglang.srt.arg_groups.overrides import _step3p_overrides

        def _args(**kw):
            defaults = dict(
                speculative_algorithm=None,
                enable_hierarchical_cache=False,
                attention_backend="triton",
                prefill_attention_backend=None,
                decode_attention_backend=None,
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        self.assertEqual(
            _step3p_overrides(_args(speculative_algorithm="EAGLE"), None),
            {"enable_multi_layer_eagle": True},
        )
        self.assertEqual(
            _step3p_overrides(_args(enable_hierarchical_cache=True), None),
            {"swa_full_tokens_ratio": 1.0, "disable_hybrid_swa_memory": True},
        )
        self.assertEqual(_step3p_overrides(_args(), None), {})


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
    def test_multinode_does_not_auto_select_cuda_ipc(self, _mock_model_type):
        updates = qwen3_vl_module._qwen3vl_hopper_serving_overrides(
            self._args(nnodes=2), None
        )

        self.assertNotIn("mm_feature_transport", updates)
        self.assertFalse(envs.SGLANG_MM_FEATURE_CACHE_MB.is_set())

    @patch.object(
        qwen3_vl_module,
        "large_hopper_qwen3_vl_model_type",
        side_effect=AssertionError("must not load model config without GPU memory"),
    )
    def test_decode_graph_expansion_skips_unknown_gpu_memory(self, _mock_model_type):
        decode_config = SimpleNamespace(max_bs=256)

        qwen3_vl_module.expand_multimodal_decode_graph_to_running_limit(
            self._args(), decode_config, gpu_mem=None
        )

        self.assertEqual(decode_config.max_bs, 256)

    @patch.object(
        qwen3_vl_module,
        "large_hopper_qwen3_vl_model_type",
        return_value="qwen3_vl",
    )
    def test_explicit_choices_are_not_replaced(self, _mock_model_type):
        envs.SGLANG_VLM_CACHE_SIZE_MB.set(512)
        envs.SGLANG_MM_FEATURE_CACHE_MB.set(2048)
        updates = qwen3_vl_module._qwen3vl_hopper_serving_overrides(
            self._args(
                mm_preprocess_cache_size_mb=256,
                mm_feature_transport="cpu",
                radix_eviction_policy="lru",
                _radix_eviction_policy_explicitly_set=True,
                prefill_decode_interval=0,
                decode_attention_backend="fa3",
            ),
            None,
        )

        self.assertEqual(updates, {})
        self.assertEqual(envs.SGLANG_VLM_CACHE_SIZE_MB.get(), 512)
        self.assertEqual(envs.SGLANG_MM_FEATURE_CACHE_MB.get(), 2048)


class TestLfm3SpeculativeDecoding(CustomTestCase):
    def test_speculative_decoding_is_rejected(self):
        from sglang.srt.arg_groups.model_overrides.lfm3 import _lfm3_overrides

        for algorithm in ("EAGLE", "EAGLE3", "NGRAM"):
            with self.subTest(algorithm=algorithm):
                args = SimpleNamespace(speculative_algorithm=algorithm)
                with self.assertRaisesRegex(ValueError, "speculative decoding"):
                    _lfm3_overrides(args, None)

    def test_dp_attention_is_rejected(self):
        from sglang.srt.arg_groups.model_overrides.lfm3 import _lfm3_overrides

        args = SimpleNamespace(speculative_algorithm=None, attn_dp_size=2)
        with self.assertRaisesRegex(ValueError, "DP attention"):
            _lfm3_overrides(args, None)

    def test_explicit_ragged_flashinfer_prefill_is_rejected(self):
        from sglang.srt.arg_groups.model_overrides.lfm3 import _lfm3_overrides

        args = SimpleNamespace(
            speculative_algorithm=None,
            attn_dp_size=1,
            attention_backend="flashinfer",
            prefill_attention_backend=None,
        )
        with envs.SGLANG_FLASHINFER_USE_PAGED.override(False):
            with self.assertRaisesRegex(ValueError, "paged prefill"):
                _lfm3_overrides(args, None)


class TestKimiK31HiSparseDsaBackends(CustomTestCase):
    @staticmethod
    def _resolve(**fields):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _dsa_split_backend_resolution

        hf = SimpleNamespace(
            architectures=["KimiK31ForConditionalGeneration"], index_topk=2048
        )
        args = dict(
            kv_cache_dtype="fp8_e4m3",
            dsa_prefill_backend=None,
            dsa_decode_backend=None,
            enable_hisparse=True,
            dcp_size=1,
        )
        args.update(fields)
        view = ResolvedView(
            SimpleNamespace(_model_config=SimpleNamespace(hf_config=hf), **args)
        )
        with (
            patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
            override_platform(is_npu=False),
            override_platform(is_xpu=False),
            override_platform(is_hip=False),
            patch("torch.cuda.get_device_capability", return_value=(10, 0)),
        ):
            return _dsa_split_backend_resolution(view)

    def test_hisparse_defaults_to_flashmla_kv(self):
        self.assertEqual(
            self._resolve(),
            {"dsa_prefill_backend": "flashmla_kv", "dsa_decode_backend": "flashmla_kv"},
        )

    def test_hisparse_rejects_trtllm(self):
        with self.assertRaisesRegex(ValueError, "HiSparse requires DSA backend"):
            self._resolve(dsa_decode_backend="trtllm")


class TestDeterministicAttentionBackendOnXpu(unittest.TestCase):
    """The deterministic fallback must not hand XPU a CUDA-only backend.

    fa3 asserts on the device's SM version, so an XPU server that only asked
    for --enable-deterministic-inference dies at launch rather than falling
    back. The explicit-backend case guards the other direction: the platform
    branch must not override a backend the user named.
    """

    @staticmethod
    def _view(attention_backend):
        return SimpleNamespace(
            enable_deterministic_inference=True,
            attention_backend=attention_backend,
            model_path="Qwen/Qwen3-4B",
        )

    def test_xpu_fallback_is_an_xpu_backend(self):
        with patch.object(
            overrides_module, "get_platform", return_value=SimpleNamespace(is_xpu=True)
        ):
            updates = overrides_module._deterministic_attention_backend(
                self._view(None)
            )
        self.assertEqual(updates, {"attention_backend": "intel_xpu"})

    def test_xpu_keeps_explicit_backend(self):
        with patch.object(
            overrides_module, "get_platform", return_value=SimpleNamespace(is_xpu=True)
        ):
            updates = overrides_module._deterministic_attention_backend(
                self._view("triton")
            )
        self.assertEqual(updates, {})


def _head_dim_model_config(
    head_dim, *, swa_head_dim=None, arch="LlamaForCausalLM", mla=False
):
    swa_head_dim = head_dim if swa_head_dim is None else swa_head_dim
    return SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[arch]),
        attention_arch=AttentionArch.MLA if mla else AttentionArch.MHA,
        head_dim=head_dim,
        v_head_dim=head_dim,
        swa_head_dim=swa_head_dim,
        swa_v_head_dim=swa_head_dim,
        has_attention_sinks=False,
    )


class TestDefaultAttnBackendFlashInferFa2HeadDims(CustomTestCase):
    """An unset backend must not resolve to flashinfer for head dims its FA2 prefill
    cannot run (not multiples of 64): they read out of bounds or give wrong results,
    and FlashInfer 0.7.5 rejects them in plan()."""

    def test_mha_default_off_hopper_and_sm100(self):
        server_args = SimpleNamespace(
            speculative_algorithm=None, speculative_eagle_topk=None
        )
        cases = {
            "supported (128)": (_head_dim_model_config(128), "flashinfer"),
            "unsupported (96, Phi-3-mini)": (_head_dim_model_config(96), "triton"),
            "unsupported SWA layers only": (
                _head_dim_model_config(128, swa_head_dim=96),
                "triton",
            ),
        }
        for label, (model_config, expected) in cases.items():
            with (
                self.subTest(label),
                override_platform(
                    is_sail=False,
                    is_hopper_with_cuda_12_3=False,
                    is_sm100=False,
                    is_hip=False,
                    has_flashinfer=True,
                ),
                patch.object(base_module, "is_mps", return_value=False),
            ):
                self.assertEqual(
                    base_module.get_default_attn_backend(
                        server_args, use_mla_backend=False, model_config=model_config
                    ),
                    expected,
                )

    def test_deterministic_default_on_sm100(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView

        cases = {
            "supported (128)": (_head_dim_model_config(128), "flashinfer"),
            "unsupported (96, Phi-3-mini)": (_head_dim_model_config(96), "triton"),
            # MLA head_dim is a placeholder; Kimi-Linear's real dims are qk 192, vo 128.
            "MLA placeholder (Kimi-Linear)": (
                _head_dim_model_config(72, arch="KimiLinearForCausalLM", mla=True),
                "flashinfer",
            ),
        }
        for label, (model_config, expected) in cases.items():
            view = ResolvedView(
                SimpleNamespace(
                    enable_deterministic_inference=True,
                    attention_backend=None,
                    prefill_attention_backend=None,
                    decode_attention_backend=None,
                    model_path="org/model",
                )
            )
            with (
                self.subTest(label),
                override_platform(is_xpu=False, is_sm100=True, is_sm120=False),
                patch.object(
                    overrides_module, "model_config_of", return_value=model_config
                ),
            ):
                self.assertEqual(
                    overrides_module._deterministic_attention_backend(view),
                    {"attention_backend": expected},
                )


class TestGlm5NextAgenticMambaPool(CustomTestCase):
    ARCH = "Glm5NextForConditionalGeneration"

    def _declared(self, supports_extra_buffer=True, **fields):
        from sglang.srt.arg_groups.model_overrides.glm5_next import (
            _glm5_next_overrides,
        )

        args = dict(
            mamba_full_memory_ratio=None,
            mamba_radix_cache_strategy="auto",
            disaggregation_mode="null",
            disable_overlap_schedule=False,
            pp_size=1,
        )
        args.update(fields)
        with patch.object(
            overrides_module,
            "supports_mamba_cache_extra_buffer",
            return_value=supports_extra_buffer,
        ):
            return _glm5_next_overrides(
                SimpleNamespace(**args), SimpleNamespace(architectures=[self.ARCH])
            )

    def test_defaults_to_agentic_pool(self):
        self.assertEqual(
            self._declared(),
            {
                "mamba_full_memory_ratio": 0.25,
                "mamba_radix_cache_strategy": "extra_buffer_lazy",
            },
        )

    def test_explicit_values_and_unsupported_lazy_keep_their_strategy(self):
        self.assertEqual(
            self._declared(mamba_full_memory_ratio=0.9),
            {"mamba_radix_cache_strategy": "extra_buffer_lazy"},
        )
        for fields in (
            dict(mamba_radix_cache_strategy="extra_buffer"),
            dict(supports_extra_buffer=False),
            dict(disaggregation_mode="prefill"),
            dict(disable_overlap_schedule=True),
            dict(pp_size=2),
        ):
            with self.subTest(**fields):
                self.assertEqual(
                    self._declared(**fields), {"mamba_full_memory_ratio": 0.25}
                )


if __name__ == "__main__":
    unittest.main()
