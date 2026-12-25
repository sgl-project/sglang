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
"""`--enable-unified-memory` and PREFILL cuda-graph capture.

Capture is wired: the captured batch reads `out_cache_loc` out of the registry
slot, refilled before each replay from the already-rebound physical loc,
and the read tables are refilled out-of-graph from the live v2p. So BREAKABLE
(the CUDA default)  must be left alone -- an earlier gate
disabled every prefill backend outright, which cost every unified run its
prefill graph.

The FULL backend is the exception, and for a reason that is not about unified
memory: its metadata path (`_init_full_cg_prefill_metadata`) is implemented
only by the fa3/fa4 family (and only on models without linear-attention
layers) and by backends registered with `full_prefill_cuda_graph=True`.
Anything else lands in the decode-shaped
`_apply_cuda_graph_metadata`, which has no EXTEND branch.

Pinned here: FULL survives on fa3/fa4, FULL is disabled with a warning on any
other backend (Inkling declares FULL as a MODEL default, so refusing to boot
would fail on a flag the user never typed), and decode capture is never
touched.

    python -m pytest test/registered/unit/server_args/test_unified_prefill_cuda_graph_gate.py -v
"""

import unittest
from unittest.mock import patch

import msgspec

from sglang.srt.arg_groups.kv_cache_hook import handle_unified_memory_pool
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _run_handler(*, prefill_backend, attention_backends, decode_backend=Backend.FULL):
    """Run just `handle_unified_memory_pool`; return the resolved graph config."""
    sa, _ = _run_handler_on_record(
        prefill_backend=prefill_backend,
        attention_backends=attention_backends,
        decode_backend=decode_backend,
    )
    return resolution_result(sa, "cuda_graph_config")


def _run_handler_on_record(
    *, prefill_backend, attention_backends, decode_backend=Backend.FULL
):
    """The record after the handler, and the graph config it was handed."""
    sa = ServerArgs(model_path="dummy")
    cg = CudaGraphConfig(
        prefill=PhaseConfig(backend=prefill_backend),
        decode=PhaseConfig(backend=decode_backend),
    )
    for name, value in {
        "enable_unified_memory": True,
        "disaggregation_mode": "null",
        "speculative_algorithm": None,
        "speculative_eagle_topk": None,
        "enable_hierarchical_cache": False,
        "enable_lmcache": False,
        "enable_two_batch_overlap": False,
        "dcp_size": 1,
        "cuda_graph_config": cg,
        "cuda_graph_backend_prefill": prefill_backend,
    }.items():
        msgspec.Struct.__setattr__(sa, name, value)
    with patch(
        "sglang.srt.arg_groups.kv_cache_hook.attention_backends_of",
        return_value=attention_backends,
    ):
        handle_unified_memory_pool(sa)
    return sa, cg


class TestUnifiedPrefillCudaGraphGate(unittest.TestCase):
    def test_non_full_prefill_backends_are_left_enabled(self):
        """BUG REGRESSION. Unified used to disable prefill capture outright, so
        the default BREAKABLE graph silently never ran."""
        for backend in (Backend.BREAKABLE,):
            for attn in (("fa4", "fa4"), ("triton", "triton")):
                with self.subTest(prefill=backend, attn=attn):
                    cg = _run_handler(prefill_backend=backend, attention_backends=attn)
                    self.assertEqual(cg.prefill.backend, backend)
                    self.assertEqual(cg.decode.backend, Backend.FULL)

    def test_full_prefill_is_disabled_on_other_backends(self):
        """Warn and fall back rather than raise: Inkling declares FULL as a
        model default, indistinguishable at this point from a user flag."""
        for attn in (("triton", "triton"), ("flashinfer", "flashinfer")):
            with self.subTest(attn=attn):
                cg = _run_handler(prefill_backend=Backend.FULL, attention_backends=attn)
                self.assertEqual(cg.prefill.backend, Backend.DISABLED)
                self.assertEqual(cg.decode.backend, Backend.FULL)

    def test_the_fallback_is_declared_not_written_into_the_config(self):
        """The config the handler receives is what an earlier step declared, or
        the operator's own object. The FULL-to-disabled fallback must leave it
        as it was and record its own declaration."""
        sa, handed = _run_handler_on_record(
            prefill_backend=Backend.FULL, attention_backends=("triton", "triton")
        )
        self.assertEqual(handed.prefill.backend, Backend.FULL)
        self.assertEqual(
            [source for source, _ in sa._resolved_overrides],
            ["handle_unified_memory_pool"],
        )
        resolved = resolution_result(sa, "cuda_graph_config")
        self.assertEqual(resolved.prefill.backend, Backend.DISABLED)

    def test_fa3_full_prefill_falls_back_on_linear_attention_models(self):
        """BUG REGRESSION. fa3/fa4 keep FULL whatever the decode backend, but
        not on a model with linear-attention layers: no in-tree linear backend
        runs its extend inside a full prefill graph, so Qwen3.5 with fa3 prefill
        and triton decode crashed at capture instead of falling back."""
        for linear_config, expected in (
            (None, Backend.FULL),
            (object(), Backend.DISABLED),
        ):
            for attn in (("fa3", "triton"), ("fa3", "fa3"), ("fa4", "fa4")):
                with (
                    self.subTest(linear=linear_config is not None, attn=attn),
                    patch("sglang.srt.arg_groups.kv_cache_hook.model_config_of"),
                    patch(
                        "sglang.srt.arg_groups.kv_cache_hook.mambaish_config",
                        return_value=linear_config,
                    ),
                ):
                    cg = _run_handler(
                        prefill_backend=Backend.FULL, attention_backends=attn
                    )
                    self.assertEqual(cg.prefill.backend, expected)
                    self.assertEqual(cg.decode.backend, Backend.FULL)

    def test_inkling_keeps_full_on_fa3_fa4(self):
        """BUG REGRESSION. Inkling's short convs use the Mamba pool, but every
        layer runs full attention, so fa3/fa4 keep FULL. The check must not
        build its cache params, which read the unpublished `exec` namespace and
        crashed a fresh launch here."""
        from types import SimpleNamespace

        from sglang.srt.configs.inkling import InklingModelConfig

        model_config = SimpleNamespace(
            hf_config=InklingModelConfig(), is_draft_model=False
        )
        with patch(
            "sglang.srt.arg_groups.kv_cache_hook.model_config_of",
            return_value=model_config,
        ):
            cg = _run_handler(
                prefill_backend=Backend.FULL, attention_backends=("fa4", "fa4")
            )
        self.assertEqual(cg.prefill.backend, Backend.FULL)

    def test_registered_full_prefill_backend_keeps_full(self):
        """A prefill backend registered with ``full_prefill_cuda_graph=True`` (one
        defined outside SGLang) keeps FULL, whatever the decode backend; without
        it, FULL falls back."""
        from sglang.srt.layers.attention import attention_registry

        names = ("external_full_prefill", "external_unaudited")
        try:
            attention_registry.register_attention_backend(
                names[0], full_prefill_cuda_graph=True
            )(object)
            attention_registry.register_attention_backend(names[1])(object)
            for name, expected in (
                (names[0], Backend.FULL),
                (names[1], Backend.DISABLED),
            ):
                # A registered backend vouches for the model's linear layers too.
                with (
                    self.subTest(backend=name),
                    patch("sglang.srt.arg_groups.kv_cache_hook.model_config_of"),
                    patch(
                        "sglang.srt.arg_groups.kv_cache_hook.mambaish_config",
                        return_value=object(),
                    ),
                ):
                    cg = _run_handler(
                        prefill_backend=Backend.FULL,
                        attention_backends=(name, "triton"),
                    )
                    self.assertEqual(cg.prefill.backend, expected)
        finally:
            for name in names:
                attention_registry.ATTENTION_BACKENDS.pop(name, None)
                attention_registry.FULL_PREFILL_CUDA_GRAPH_BACKENDS.discard(name)

    def test_reregistering_without_flags_drops_them(self):
        """Registering a name again without the flags replaces the old factory's
        declarations, so FULL falls back for the new one."""
        from sglang.srt.layers.attention import attention_registry

        name = "external_reregistered"
        try:
            attention_registry.register_attention_backend(
                name, page_major_kv_layout=True, full_prefill_cuda_graph=True
            )(object)
            attention_registry.register_attention_backend(name)(object)
            self.assertNotIn(name, attention_registry.FULL_PREFILL_CUDA_GRAPH_BACKENDS)
            self.assertNotIn(name, attention_registry.PAGE_MAJOR_KV_LAYOUT_BACKENDS)
            cg = _run_handler(
                prefill_backend=Backend.FULL, attention_backends=(name, "triton")
            )
            self.assertEqual(cg.prefill.backend, Backend.DISABLED)
        finally:
            attention_registry.ATTENTION_BACKENDS.pop(name, None)
            attention_registry.FULL_PREFILL_CUDA_GRAPH_BACKENDS.discard(name)
            attention_registry.PAGE_MAJOR_KV_LAYOUT_BACKENDS.discard(name)


if __name__ == "__main__":
    unittest.main()
