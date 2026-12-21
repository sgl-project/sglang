# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""CUDA-graph model defaults, disaggregation roles, and lock invariants.

python -m pytest test/registered/unit/server_args/test_inkling_disagg_cuda_graph.py -v
"""

import copy
import dataclasses
import json
import logging
import os
import pickle
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sglang.srt.arg_groups.cuda_graph_hook as cuda_graph_hook
from sglang.srt.arg_groups.cuda_graph_hook import (
    _set_cuda_graph_model_default,
    apply_inkling_prefill_cuda_graph_default,
    apply_muse_glimmer_prefill_cuda_graph_max_bs_default,
    apply_prefill_cp_cuda_graph_default,
    apply_unlimited_ocr_v2_cuda_graph_default,
    handle_cuda_graph_config,
)
from sglang.srt.arg_groups.overrides import declare_resolution, resolution_result
from sglang.srt.arg_groups.platform_hook import handle_xpu_backends
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    Phase,
    PhaseConfig,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.runtime_context import (
    get_exec,
    override_platform,
    publish,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cuda_graph_lifetime.harness import (
    required_coverage,
    server_log_evidence,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

INKLING_ARCHS = (
    "InklingForConditionalGeneration",
    "InklingForConditionalGenerationMTP",
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
)

_MINI_INKLING2_CONFIG = {
    "architectures": ["Inkling2ForConditionalGeneration"],
    "model_type": "inkling2",
    "text_config": {
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
    },
    "vision_config": {
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "text_hidden_size": 128,
    },
}


def _resolve_cuda_graph(
    *,
    arch: str,
    is_multimodal: bool = True,
    is_multimodal_breakable_cuda_graph_supported: bool = False,
    default_prefill: str = Backend.BREAKABLE,
    pre_default_hook=None,
    post_default_hook=None,
    **overrides,
) -> ServerArgs:
    args = ServerArgs(model_path="dummy", **overrides)
    args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[arch]),
        is_multimodal=is_multimodal,
        is_multimodal_breakable_cuda_graph_supported=(
            is_multimodal_breakable_cuda_graph_supported
        ),
    )
    with patch(
        "sglang.srt.model_executor.cuda_graph_config.default_prefill_backend",
        return_value=default_prefill,
    ):
        if pre_default_hook is not None:
            pre_default_hook(args)
        apply_inkling_prefill_cuda_graph_default(args)
        apply_muse_glimmer_prefill_cuda_graph_max_bs_default(args)
        apply_unlimited_ocr_v2_cuda_graph_default(args)
        if post_default_hook is not None:
            post_default_hook(args)
        handle_cuda_graph_config(args)
    return args


class TestInklingDisaggCudaGraphDefault(CustomTestCase):
    def setUp(self):
        super().setUp()
        saved_env = dict(os.environ)

        def restore_env():
            os.environ.clear()
            os.environ.update(saved_env)

        self.addCleanup(restore_env)
        self.addCleanup(reset_context)

    def test_decode_role_disables_prefill_graph(self):
        for arch in INKLING_ARCHS:
            with self.subTest(arch=arch):
                args = _resolve_cuda_graph(arch=arch, disaggregation_mode="decode")
                cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(cg.prefill.backend, Backend.DISABLED)
                self.assertNotEqual(cg.decode.backend, Backend.DISABLED)
                self.assertIsNone(resolution_result(args, "cuda_graph_backend_prefill"))
                self.assertNotIn(
                    (Phase.PREFILL, "backend"), args._cuda_graph_config_locked
                )

    def test_prefill_and_colocated_keep_full_prefill_graph_unlocked(self):
        for arch in INKLING_ARCHS:
            with self.subTest(arch=arch, disaggregation_mode="null"):
                args = _resolve_cuda_graph(arch=arch, disaggregation_mode="null")
                cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(cg.prefill.backend, Backend.FULL)
                self.assertNotEqual(cg.decode.backend, Backend.DISABLED)
                self.assertIsNone(resolution_result(args, "cuda_graph_backend_prefill"))
                self.assertNotIn(
                    (Phase.PREFILL, "backend"), args._cuda_graph_config_locked
                )
            with self.subTest(arch=arch, disaggregation_mode="prefill"):
                args = _resolve_cuda_graph(arch=arch, disaggregation_mode="prefill")
                cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(cg.prefill.backend, Backend.FULL)
                self.assertEqual(cg.decode.backend, Backend.DISABLED)
                self.assertIsNone(resolution_result(args, "cuda_graph_backend_prefill"))
                self.assertNotIn(
                    (Phase.PREFILL, "backend"), args._cuda_graph_config_locked
                )

    def test_explicit_prefill_backend_survives_decode_role(self):
        args = _resolve_cuda_graph(
            arch="Inkling2ForConditionalGeneration",
            disaggregation_mode="decode",
            cuda_graph_backend_prefill=Backend.FULL,
        )
        cg = resolution_result(args, "cuda_graph_config")
        self.assertEqual(cg.prefill.backend, Backend.FULL)
        self.assertEqual(
            resolution_result(args, "cuda_graph_backend_prefill"), Backend.FULL
        )
        self.assertIn((Phase.PREFILL, "backend"), args._cuda_graph_config_locked)

    def test_explicit_json_config_survives_decode_role(self):
        args = _resolve_cuda_graph(
            arch="Inkling2ForConditionalGeneration",
            disaggregation_mode="decode",
            cuda_graph_config={"prefill": {"backend": Backend.FULL}},
        )
        cg = resolution_result(args, "cuda_graph_config")
        self.assertEqual(cg.prefill.backend, Backend.FULL)
        self.assertIsNone(resolution_result(args, "cuda_graph_backend_prefill"))
        self.assertIn((Phase.PREFILL, "backend"), args._cuda_graph_config_locked)

    def test_explicit_json_disable_leaves_no_conflicting_convenience_field(self):
        for disaggregation_mode in ("null", "prefill", "decode"):
            with self.subTest(disaggregation_mode=disaggregation_mode):
                args = _resolve_cuda_graph(
                    arch="Inkling2ForConditionalGeneration",
                    disaggregation_mode=disaggregation_mode,
                    cuda_graph_config={"prefill": {"backend": Backend.DISABLED}},
                )
                cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(cg.prefill.backend, Backend.DISABLED)
                self.assertIsNone(resolution_result(args, "cuda_graph_backend_prefill"))
                self.assertIn(
                    (Phase.PREFILL, "backend"), args._cuda_graph_config_locked
                )

    def test_disable_prefill_cuda_graph_overrides_inkling_default(self):
        for disaggregation_mode in ("null", "prefill"):
            with self.subTest(disaggregation_mode=disaggregation_mode):
                args = _resolve_cuda_graph(
                    arch="Inkling2ForConditionalGeneration",
                    disaggregation_mode=disaggregation_mode,
                    disable_prefill_cuda_graph=True,
                )
                cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(cg.prefill.backend, Backend.DISABLED)
                self.assertIsNone(resolution_result(args, "cuda_graph_backend_prefill"))
                self.assertIn(
                    (Phase.PREFILL, "backend"), args._cuda_graph_config_locked
                )

    def test_disable_cuda_graph_disables_both_phases_for_all_roles(self):
        for disaggregation_mode in ("prefill", "decode", "null"):
            with self.subTest(disaggregation_mode=disaggregation_mode):
                args = _resolve_cuda_graph(
                    arch="Inkling2ForConditionalGeneration",
                    disaggregation_mode=disaggregation_mode,
                    disable_cuda_graph=True,
                )
                cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(cg.decode.backend, Backend.DISABLED)
                self.assertEqual(cg.prefill.backend, Backend.DISABLED)
                self.assertIsNone(resolution_result(args, "cuda_graph_backend_prefill"))

    def test_late_disable_cuda_graph_declaration_overrides_model_default(self):
        """Hooks like handle_dwdp run after model-default hooks and declare
        disable_cuda_graph=True; unlocked model defaults must yield to them
        without leaving a stale convenience field behind."""
        args = _resolve_cuda_graph(
            arch="Inkling2ForConditionalGeneration",
            disaggregation_mode="null",
            post_default_hook=lambda sa: declare_resolution(
                sa, "handle_dwdp", disable_cuda_graph=True
            ),
        )
        cg = resolution_result(args, "cuda_graph_config")
        self.assertEqual(cg.decode.backend, Backend.DISABLED)
        self.assertEqual(cg.prefill.backend, Backend.DISABLED)
        self.assertIsNone(resolution_result(args, "cuda_graph_backend_prefill"))

    def test_foundry_pins_stay_locked_against_prefill_cp_default(self):
        """Foundry's pin_server_args declares cuda_graph_backend_decode/prefill
        via declare_resolution before parse_cuda_graph_config. Those pins must
        both override Inkling's Backend.FULL model default and lock
        _cuda_graph_config_locked so apply_prefill_cp_cuda_graph_default does
        not flip prefill from disabled to breakable."""
        for arch, is_mm in (
            ("Inkling2ForConditionalGeneration", True),
            ("DeepseekV32ForCausalLM", False),
        ):
            with self.subTest(arch=arch):
                # Allow multimodal BCG in the fixture so an unlocked prefill
                # backend genuinely flips to BREAKABLE under CP BCG (verified
                # by the unlocked control below).
                args = _resolve_cuda_graph(
                    arch=arch,
                    is_multimodal=is_mm,
                    is_multimodal_breakable_cuda_graph_supported=True,
                    enable_prefill_cp=True,
                    cp_strategy="interleave",
                    pre_default_hook=lambda sa: declare_resolution(
                        sa,
                        "foundry_graph_extension",
                        cuda_graph_backend_decode=Backend.FULL,
                        cuda_graph_backend_prefill=Backend.DISABLED,
                    ),
                )
                self.assertIn((Phase.DECODE, "backend"), args._cuda_graph_config_locked)
                self.assertIn(
                    (Phase.PREFILL, "backend"), args._cuda_graph_config_locked
                )
                with patch(
                    "sglang.srt.layers.cp.bcg.supports_prefill_cp_bcg",
                    return_value=True,
                ):
                    apply_prefill_cp_cuda_graph_default(args)
                cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(cg.decode.backend, Backend.FULL)
                self.assertEqual(cg.prefill.backend, Backend.DISABLED)
                self.assertEqual(
                    resolution_result(args, "cuda_graph_backend_prefill"),
                    Backend.DISABLED,
                )

                # Control: without the Foundry lock, apply_prefill_cp_cuda_graph_default
                # flips the same fixture to Backend.BREAKABLE.
                unlocked = _resolve_cuda_graph(
                    arch=arch,
                    is_multimodal=is_mm,
                    is_multimodal_breakable_cuda_graph_supported=True,
                    enable_prefill_cp=True,
                    cp_strategy="interleave",
                )
                with patch(
                    "sglang.srt.layers.cp.bcg.supports_prefill_cp_bcg",
                    return_value=True,
                ):
                    apply_prefill_cp_cuda_graph_default(unlocked)
                self.assertEqual(
                    resolution_result(unlocked, "cuda_graph_config").prefill.backend,
                    Backend.BREAKABLE,
                )

    def test_declaration_override_beats_non_none_raw_convenience_field(self):
        """parse_cuda_graph_config must read convenience fields from
        resolving_view(server_args), not raw server_args, so a declaration
        overriding an explicit field still takes effect."""
        args = _resolve_cuda_graph(
            arch="LlamaForCausalLM",
            is_multimodal=False,
            cuda_graph_backend_prefill=Backend.BREAKABLE,
            post_default_hook=lambda sa: declare_resolution(
                sa, "plugin_override", cuda_graph_backend_prefill=Backend.DISABLED
            ),
        )
        cg = resolution_result(args, "cuda_graph_config")
        self.assertEqual(cg.prefill.backend, Backend.DISABLED)
        self.assertEqual(
            resolution_result(args, "cuda_graph_backend_prefill"), Backend.DISABLED
        )
        self.assertIn((Phase.PREFILL, "backend"), args._cuda_graph_config_locked)

    def test_unlimited_ocr_v2_json_decode_backend_enables_without_warning(self):
        for label, raw_cfg in (
            ("dict", {"decode": {"backend": Backend.FULL}}),
            (
                "CudaGraphConfig",
                CudaGraphConfig(decode=PhaseConfig(backend=Backend.FULL)),
            ),
        ):
            with self.subTest(config_kind=label):
                with self.assertNoLogs(cuda_graph_hook.logger, level=logging.WARNING):
                    args = _resolve_cuda_graph(
                        arch="UnlimitedOCRV2ForCausalLM",
                        cuda_graph_config=raw_cfg,
                    )
                cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(cg.decode.backend, Backend.FULL)
                self.assertEqual(cg.prefill.backend, Backend.DISABLED)
                self.assertIn((Phase.DECODE, "backend"), args._cuda_graph_config_locked)
                self.assertNotIn(
                    (Phase.PREFILL, "backend"), args._cuda_graph_config_locked
                )
                self.assertIsNone(resolution_result(args, "cuda_graph_backend_decode"))
                self.assertIsNone(resolution_result(args, "cuda_graph_backend_prefill"))

        with self.assertLogs(cuda_graph_hook.logger, level=logging.WARNING) as logs:
            default_args = _resolve_cuda_graph(arch="UnlimitedOCRV2ForCausalLM")
        self.assertTrue(
            any("decode CUDA graphs are opt-in" in m for m in logs.output),
            logs.output,
        )
        default_cg = resolution_result(default_args, "cuda_graph_config")
        self.assertEqual(default_cg.decode.backend, Backend.DISABLED)
        self.assertEqual(default_cg.prefill.backend, Backend.DISABLED)
        self.assertNotIn(
            (Phase.DECODE, "backend"), default_args._cuda_graph_config_locked
        )
        self.assertNotIn(
            (Phase.PREFILL, "backend"), default_args._cuda_graph_config_locked
        )

    def test_python_cuda_graph_config_object_overrides_inkling_default(self):
        """Passing a Python CudaGraphConfig(prefill=PhaseConfig(backend=...))
        must retain the caller's backend even when it matches
        default_cuda_graph_config()."""
        with patch(
            "sglang.srt.model_executor.cuda_graph_config.default_prefill_backend",
            return_value=Backend.BREAKABLE,
        ):
            self.assertEqual(
                default_cuda_graph_config().to_dict(),
                {Phase.DECODE: {}, Phase.PREFILL: {}},
            )
            breakable_cfg = CudaGraphConfig(
                prefill=PhaseConfig(backend=Backend.BREAKABLE, max_bs=None)
            )
            self.assertEqual(
                breakable_cfg.to_dict(),
                {Phase.DECODE: {}, Phase.PREFILL: {"backend": Backend.BREAKABLE}},
            )
            round_tripped = pickle.loads(pickle.dumps(breakable_cfg))
            self.assertEqual(round_tripped.to_dict(), breakable_cfg.to_dict())
            updated = with_phase(breakable_cfg, Phase.DECODE, max_bs=32)
            self.assertEqual(
                updated.to_dict(),
                {
                    Phase.DECODE: {"max_bs": 32},
                    Phase.PREFILL: {"backend": Backend.BREAKABLE},
                },
            )
            self.assertNotIn(
                "_explicit_fields", dataclasses.asdict(breakable_cfg)[Phase.PREFILL]
            )
            # In-place mutation must not silently promote untouched defaults to explicit,
            # while non-default mutations (including after deepcopy, as in memory_hook /
            # model_batch) must still appear in to_dict().
            mutated = default_cuda_graph_config()
            mutated.decode.backend = Backend.FULL
            self.assertEqual(mutated.decode._explicit_fields, frozenset())
            self.assertEqual(mutated.to_dict(), {Phase.DECODE: {}, Phase.PREFILL: {}})

            mutated_nondefault = default_cuda_graph_config()
            mutated_nondefault.decode.backend = Backend.DISABLED
            mutated_nondefault.decode.max_bs = 64
            self.assertEqual(
                mutated_nondefault.to_dict(),
                {
                    Phase.DECODE: {"backend": Backend.DISABLED, "max_bs": 64},
                    Phase.PREFILL: {},
                },
            )

            deepcopied = copy.deepcopy(default_cuda_graph_config())
            deepcopied.decode.max_bs = 32
            deepcopied.decode.bs = [1, 2, 4]
            self.assertEqual(
                deepcopied.to_dict(),
                {Phase.DECODE: {"max_bs": 32, "bs": [1, 2, 4]}, Phase.PREFILL: {}},
            )

        # Unlocked model defaults must not be tagged in _explicit_fields either.
        inkling_default = _resolve_cuda_graph(arch="Inkling2ForConditionalGeneration")
        inkling_cg = resolution_result(inkling_default, "cuda_graph_config")
        self.assertEqual(inkling_cg.prefill._explicit_fields, frozenset())

        args = _resolve_cuda_graph(
            arch="Inkling2ForConditionalGeneration",
            default_prefill=Backend.BREAKABLE,
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(backend=Backend.BREAKABLE, max_bs=None)
            ),
        )
        cg = resolution_result(args, "cuda_graph_config")
        self.assertEqual(cg.prefill.backend, Backend.BREAKABLE)
        self.assertIn((Phase.PREFILL, "backend"), args._cuda_graph_config_locked)
        self.assertNotIn((Phase.PREFILL, "max_bs"), args._cuda_graph_config_locked)

        # Off-CUDA baseline (default_prefill=DISABLED): an explicit DISABLED
        # PhaseConfig still beats Inkling's Backend.FULL model default.
        with patch(
            "sglang.srt.model_executor.cuda_graph_config.default_prefill_backend",
            return_value=Backend.DISABLED,
        ):
            disabled_cfg = CudaGraphConfig(
                prefill=PhaseConfig(backend=Backend.DISABLED)
            )
        off_cuda_args = _resolve_cuda_graph(
            arch="Inkling2ForConditionalGeneration",
            default_prefill=Backend.DISABLED,
            cuda_graph_config=disabled_cfg,
        )
        off_cuda_cg = resolution_result(off_cuda_args, "cuda_graph_config")
        self.assertEqual(off_cuda_cg.prefill.backend, Backend.DISABLED)
        self.assertIn(
            (Phase.PREFILL, "backend"), off_cuda_args._cuda_graph_config_locked
        )

    def test_set_cuda_graph_model_default_validates_keys_and_lifecycle(self):
        args = ServerArgs(model_path="dummy")
        with self.assertRaises(KeyError):
            _set_cuda_graph_model_default(args, "invalid_phase", backend=Backend.FULL)
        with self.assertRaisesRegex(ValueError, "unknown prefill key"):
            _set_cuda_graph_model_default(args, Phase.PREFILL, max_tokens=512)
        with self.assertRaisesRegex(ValueError, "unknown decode key"):
            _set_cuda_graph_model_default(args, Phase.DECODE, max_seq_len=1024)

        published = ServerArgs(model_path="dummy")
        publish(published, role="scheduler")
        with self.assertRaisesRegex(ValueError, "published ServerArgs"):
            _set_cuda_graph_model_default(
                published, Phase.PREFILL, backend=Backend.FULL
            )
        reset_context()

        parsed = _resolve_cuda_graph(arch="LlamaForCausalLM", is_multimodal=False)
        with self.assertRaisesRegex(ValueError, "already parsed"):
            _set_cuda_graph_model_default(parsed, Phase.PREFILL, backend=Backend.FULL)

        resolved = ServerArgs(model_path="dummy")
        resolved.resolve_once()
        with self.assertRaisesRegex(ValueError, "already parsed"):
            _set_cuda_graph_model_default(resolved, Phase.PREFILL, backend=Backend.FULL)

    def test_muse_glimmer_prefill_max_bs_default_stays_unlocked(self):
        from sglang.srt.arg_groups.parallel_hook import handle_data_parallelism

        for arch in (
            "MuseGlimmerForCausalLM",
            "MuseGlimmerForConditionalGeneration",
        ):
            with self.subTest(arch=arch):
                args = _resolve_cuda_graph(
                    arch=arch,
                    is_multimodal=False,
                    tp_size=4,
                    attn_dp_size=4,
                    chunked_prefill_size=1024,
                )
                cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(cg.prefill.max_bs, 512)
                self.assertNotIn(
                    (Phase.PREFILL, "max_bs"), args._cuda_graph_config_locked
                )
                self.assertIsNone(resolution_result(args, "cuda_graph_max_bs_prefill"))

                # Unlocked model default clamps down to per-DP-rank chunk size (256).
                handle_data_parallelism(args)
                clamped_cg = resolution_result(args, "cuda_graph_config")
                self.assertEqual(clamped_cg.prefill.max_bs, 256)
                self.assertEqual(clamped_cg.prefill.bs[-1], 256)

        explicit = _resolve_cuda_graph(
            arch="MuseGlimmerForCausalLM",
            is_multimodal=False,
            tp_size=4,
            attn_dp_size=4,
            chunked_prefill_size=1024,
            cuda_graph_max_bs_prefill=1024,
        )
        explicit_cg = resolution_result(explicit, "cuda_graph_config")
        self.assertEqual(explicit_cg.prefill.max_bs, 1024)
        self.assertIn((Phase.PREFILL, "max_bs"), explicit._cuda_graph_config_locked)
        self.assertEqual(resolution_result(explicit, "cuda_graph_max_bs_prefill"), 1024)
        handle_data_parallelism(explicit)
        self.assertEqual(
            resolution_result(explicit, "cuda_graph_config").prefill.max_bs, 1024
        )

    def test_inkling_unlocked_prefill_default_yields_to_xpu_opt_in_policy(self):
        args = _resolve_cuda_graph(
            arch="Inkling2ForConditionalGeneration",
            device="xpu",
        )
        handle_xpu_backends(args)
        cg = resolution_result(args, "cuda_graph_config")
        self.assertEqual(cg.decode.backend, Backend.DISABLED)
        self.assertEqual(cg.prefill.backend, Backend.DISABLED)

        explicit = _resolve_cuda_graph(
            arch="Inkling2ForConditionalGeneration",
            device="xpu",
            cuda_graph_backend_prefill=Backend.FULL,
        )
        handle_xpu_backends(explicit)
        explicit_cg = resolution_result(explicit, "cuda_graph_config")
        self.assertEqual(explicit_cg.decode.backend, Backend.DISABLED)
        self.assertEqual(explicit_cg.prefill.backend, Backend.FULL)

    def test_lifetime_harness_and_sps_profiler_read_cuda_graph_config(self):
        log_dir = tempfile.mkdtemp(prefix="cg_lifetime_log_")
        self.addCleanup(shutil.rmtree, log_dir, ignore_errors=True)

        cases = (
            (
                "inkling_decode",
                {
                    "cuda_graph_config": {
                        "decode": {"backend": "full", "bs": [1, 2]},
                        "prefill": {"backend": "disabled", "bs": [4, 8]},
                    },
                    "cuda_graph_backend_decode": None,
                    "cuda_graph_backend_prefill": None,
                    "disable_cuda_graph": False,
                    "disable_decode_cuda_graph": False,
                },
                ["DecodeCudaGraphRunner"],
            ),
            (
                "inkling_prefill",
                {
                    "cuda_graph_config": {
                        "decode": {"backend": "disabled", "bs": [1, 2]},
                        "prefill": {"backend": "full", "bs": [4, 8]},
                    },
                    "cuda_graph_backend_decode": None,
                    "cuda_graph_backend_prefill": None,
                    "disable_cuda_graph": False,
                    "disable_decode_cuda_graph": False,
                },
                ["PrefillCudaGraphRunner"],
            ),
            (
                "inkling_colocated",
                {
                    "cuda_graph_config": {
                        "decode": {"backend": "full", "bs": [1, 2]},
                        "prefill": {"backend": "full", "bs": [4, 8]},
                    },
                    "cuda_graph_backend_decode": None,
                    "cuda_graph_backend_prefill": None,
                    "disable_cuda_graph": False,
                    "disable_decode_cuda_graph": False,
                },
                ["DecodeCudaGraphRunner", "PrefillCudaGraphRunner"],
            ),
            (
                "uocr_v2_default",
                {
                    "cuda_graph_config": {
                        "decode": {"backend": "disabled", "bs": [1, 2]},
                        "prefill": {"backend": "disabled", "bs": [4, 8]},
                    },
                    "cuda_graph_backend_decode": None,
                    "cuda_graph_backend_prefill": None,
                    "disable_cuda_graph": False,
                    "disable_decode_cuda_graph": False,
                },
                [],
            ),
        )
        for name, logged_dict, expected_required in cases:
            with self.subTest(case=name):
                log_path = os.path.join(log_dir, f"{name}.log")
                with open(log_path, "w") as handle:
                    handle.write(f"[2026-12-21 12:00:00] server_args={logged_dict!r}\n")
                evidence = server_log_evidence(log_path)
                required, notes = required_coverage(evidence["resolved_args"], {}, [])
                self.assertEqual(required, expected_required, notes)

        # ServerArgs(...) repr format and legacy log fallback (no cuda_graph_config).
        repr_log = os.path.join(log_dir, "repr.log")
        with open(repr_log, "w") as handle:
            handle.write(
                "server_args=ServerArgs(cuda_graph_config=CudaGraphConfig("
                "decode=PhaseConfig(backend='disabled', bs=[1, 2]), "
                "prefill=PhaseConfig(backend='full', bs=[4, 8])), "
                "cuda_graph_backend_decode=None, cuda_graph_backend_prefill=None)\n"
            )
        repr_evidence = server_log_evidence(repr_log)
        self.assertEqual(
            required_coverage(repr_evidence["resolved_args"], {}, [])[0],
            ["PrefillCudaGraphRunner"],
        )

        legacy_log = os.path.join(log_dir, "legacy.log")
        with open(legacy_log, "w") as handle:
            handle.write(
                "server_args={'cuda_graph_backend_decode': 'disabled', "
                "'cuda_graph_backend_prefill': 'breakable', "
                "'disable_cuda_graph': False, 'disable_decode_cuda_graph': False}\n"
            )
        legacy_evidence = server_log_evidence(legacy_log)
        self.assertNotIn("cuda_graph_config", legacy_evidence["resolved_args"])
        self.assertEqual(
            required_coverage(legacy_evidence["resolved_args"], {}, [])[0],
            ["PrefillCudaGraphRunner"],
        )

        # dspark_sps_profiler rejects disabled decode graphs via cuda_graph_config
        # even when cuda_graph_backend_decode is None, and still falls back on legacy stubs.
        import sglang.benchmark.dspark_sps_profiler as dspark_sps_profiler

        for server_info in (
            {
                "speculative_algorithm": "DSPARK",
                "cuda_graph_config": {"decode": {"backend": "disabled"}},
                "cuda_graph_backend_decode": None,
                "disable_cuda_graph": False,
                "disable_decode_cuda_graph": False,
            },
            {
                "speculative_algorithm": "DSPARK",
                "cuda_graph_backend_decode": "disabled",
            },
        ):
            with patch.object(
                dspark_sps_profiler, "get_server_info", return_value=server_info
            ):
                with self.assertRaisesRegex(ValueError, "decode cuda graphs disabled"):
                    dspark_sps_profiler.fetch_server_context(
                        base_url="http://127.0.0.1:30000",
                        local_tokenizer_path=None,
                    )

    def test_resolve_once_end_to_end_pipeline_and_publish(self):
        model_dir = tempfile.mkdtemp(prefix="inkling2_disagg_cg_")
        self.addCleanup(shutil.rmtree, model_dir, ignore_errors=True)
        with open(os.path.join(model_dir, "config.json"), "w") as handle:
            json.dump(_MINI_INKLING2_CONFIG, handle)

        expected_by_mode = {
            "decode": (Backend.FULL, Backend.DISABLED),
            "prefill": (Backend.DISABLED, Backend.FULL),
            "null": (Backend.FULL, Backend.FULL),
        }
        for mode, (expected_decode, expected_prefill) in expected_by_mode.items():
            with self.subTest(disaggregation_mode=mode):
                reset_context()
                args = ServerArgs(
                    model_path=model_dir,
                    device="cuda",
                    random_seed=42,
                    disaggregation_mode=mode,
                )
                with (
                    override_platform(
                        is_cuda=True,
                        is_hip=False,
                        is_xpu=False,
                        is_npu=False,
                        is_sm90=False,
                        is_sm100=True,
                        is_sm120=False,
                        is_blackwell=True,
                        device_sm=100,
                    ),
                    patch(
                        "sglang.srt.model_executor.cuda_graph_config.default_prefill_backend",
                        return_value=Backend.BREAKABLE,
                    ),
                ):
                    args.resolve_once()

                resolved_dict = args.resolved_dict()
                self.assertIsNone(resolved_dict["cuda_graph_backend_prefill"])
                self.assertIsNone(resolved_dict["cuda_graph_backend_decode"])
                self.assertEqual(
                    resolved_dict["cuda_graph_config"]["decode"]["backend"],
                    expected_decode,
                )
                self.assertEqual(
                    resolved_dict["cuda_graph_config"]["prefill"]["backend"],
                    expected_prefill,
                )

                publish(args, role="scheduler")
                graph = get_exec().graph
                self.assertIsNone(graph.cuda_graph_backend_prefill)
                self.assertIsNone(graph.cuda_graph_backend_decode)
                self.assertEqual(
                    graph.cuda_graph_config.decode.backend, expected_decode
                )
                self.assertEqual(
                    graph.cuda_graph_config.prefill.backend, expected_prefill
                )
                reset_context()

    def test_non_inkling_arch_unaffected(self):
        args = _resolve_cuda_graph(
            arch="LlamaForCausalLM",
            is_multimodal=False,
            disaggregation_mode="prefill",
        )
        cg = resolution_result(args, "cuda_graph_config")
        self.assertEqual(cg.prefill.backend, Backend.BREAKABLE)
        self.assertEqual(cg.decode.backend, Backend.DISABLED)
        self.assertIsNone(resolution_result(args, "cuda_graph_backend_prefill"))


if __name__ == "__main__":
    unittest.main()
