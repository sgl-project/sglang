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
"""The unified pool's attention-backend gate (`handle_page_major_kv_layout`).

The per-layer views the unified pool exposes are all the admitted backends can
read, so the gate admits a backend only for the rows each token sub-pool holds
and the page layout `--unified-memory-page-layout` resolves for them. There is
no page-major gate at all without the unified pool. `fa3` is the resolved
default on pre-Blackwell hosts, so its absence from an entry makes
`--enable-unified-memory` fail to boot under its own default configuration.

Asymmetric K/V rows (MiMoV2: head_dim 192 != v_head_dim 128) are read only by
the backends that carry v_head_dim through to the kernel; flashinfer's
`paged_kv_t` compiles one head_dim for both K and V, and trtllm_mha refuses
unequal QK/V dims outright. `fa4` is the resolved default for such a model on
SM100, so it is kept for the same reason. MLA models are exempt: their sub-pool
keeps one latent row per layer, and real MLA configs (Kimi-Linear: head_dim 72,
v_head_dim 128) report asymmetric dims while running the unified pool today.
"""

import unittest
from types import SimpleNamespace
from typing import Optional

import msgspec

from sglang.srt.arg_groups.choices import ATTENTION_BACKEND_CHOICES
from sglang.srt.arg_groups.kv_cache_hook import (
    ASYMMETRIC_ROWS,
    DSA_ROWS,
    MHA_ROWS,
    MLA_ROWS,
    WINDOW_ROWS,
    draft_rows_refusal,
    handle_page_major_kv_layout,
    unified_kv_kinds,
    unified_page_layout,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.mem_cache.kv.layout.unit import LAYER_MAJOR, TOKEN_MAJOR
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_MHA_ALLOWED = {"triton", "fa3", "fa4", "flashinfer", "trtllm_mha"}
_MLA_ALLOWED = {"triton", "fa3", "trtllm_mla", "flashinfer", "cutedsl_mla", "flashmla"}
# Who the allow-list arms admitted, per kind of model, before one reader table
# replaced them; the table keeps these sets exactly.
ACCEPTED = {
    "mha": _MHA_ALLOWED,
    "mha_window": _MHA_ALLOWED,
    "mha_asymmetric": {"triton", "fa3", "fa4"},
    "mha_asymmetric_window": {"triton", "fa3", "fa4"},
    "mla": _MLA_ALLOWED,
    "dsa": _MLA_ALLOWED | {"dsa"},
}


def _model_config(kind: str) -> SimpleNamespace:
    mla = kind in ("mla", "dsa")
    asymmetric = kind.startswith("mha_asymmetric")
    hf_config = (
        SimpleNamespace(architectures=["DeepseekV32ForCausalLM"], index_topk=2048)
        if kind == "dsa"
        else SimpleNamespace(architectures=["DeepseekV2ForCausalLM"])
    )
    return SimpleNamespace(
        attention_arch=AttentionArch.MLA if mla else AttentionArch.MHA,
        has_asymmetric_kv=asymmetric,
        is_hybrid_swa=kind.endswith("window"),
        head_dim=192 if asymmetric else 128,
        v_head_dim=128,
        swa_head_dim=128,
        swa_v_head_dim=128,
        hf_config=hf_config,
    )


def _accepts(
    backend: Optional[str] = None,
    *,
    kind: str,
    unified: bool = True,
    **overrides,
) -> bool:
    """Run just `handle_page_major_kv_layout` against a minimal stand-in, since
    ServerArgs' real constructor pulls in a model config."""
    sa = ServerArgs(model_path="dummy")
    for name, value in {
        "enable_unified_memory": unified,
        # The unified pool sets this itself; without it the flag must be explicit
        # or the handler returns before reaching the gate.
        "enable_page_major_kv_layout": not unified,
        "attention_backend": backend,
        "prefill_attention_backend": None,
        "decode_attention_backend": None,
        "linear_attn_backend": "triton",
        "mamba_backend": "triton",
        # The DSA backends the unified pool serves sparse attention with.
        "dsa_prefill_backend": "flashmla_kv",
        "dsa_decode_backend": "flashmla_kv",
        **overrides,
    }.items():
        msgspec.Struct.__setattr__(sa, name, value)
    setattr(sa, "_model_config", _model_config(kind))
    try:
        handle_page_major_kv_layout(sa)
        return True
    except AssertionError:
        return False


class TestAcceptAndRejectSets(unittest.TestCase):
    """Runs unchanged on the commit before the reader table, where it pins
    what the allow-list arms decided."""

    def test_every_backend_is_judged_as_before(self):
        """A table entry added, dropped or moved to another kind flips a cell."""
        for kind, accepted in ACCEPTED.items():
            for backend in ATTENTION_BACKEND_CHOICES:
                with self.subTest(kind=kind, backend=backend):
                    self.assertEqual(_accepts(backend, kind=kind), backend in accepted)

    def test_split_backends_are_judged_each(self):
        """Both the prefill and the decode backend must read the rows; a gate
        that checked only the base backend lets the other phase through."""
        for kind, accepted in ACCEPTED.items():
            for backend in ATTENTION_BACKEND_CHOICES:
                for phase, other in (("prefill", "decode"), ("decode", "prefill")):
                    with self.subTest(kind=kind, backend=backend, phase=phase):
                        self.assertEqual(
                            _accepts(
                                kind=kind,
                                **{
                                    f"{phase}_attention_backend": backend,
                                    f"{other}_attention_backend": "triton",
                                },
                            ),
                            backend in accepted,
                        )

    def test_no_backend_without_unified_memory(self):
        """There is no static page-major gate, so the flag alone is rejected
        outright, Triton included."""
        for kind in ACCEPTED:
            for backend in ATTENTION_BACKEND_CHOICES:
                with self.subTest(kind=kind, backend=backend):
                    self.assertFalse(_accepts(backend, kind=kind, unified=False))

    def test_a_draft_reads_its_asymmetric_rows_with_readers_of_them(self):
        """A draft's own asymmetric K/V rows need a backend that carries
        v_head_dim; symmetric and MLA rows constrain no draft backend."""
        for backend in ATTENTION_BACKEND_CHOICES:
            for asymmetric in (False, True):
                for mla in (False, True):
                    with self.subTest(backend=backend, asymmetric=asymmetric, mla=mla):
                        refusal = draft_rows_refusal(
                            has_asymmetric_kv=asymmetric,
                            uses_mla=mla,
                            backends=(backend, None),
                        )
                        refused = (
                            asymmetric
                            and not mla
                            and backend
                            not in {
                                "triton",
                                "fa3",
                                "fa4",
                            }
                        )
                        self.assertEqual(refusal is not None, refused)
                        if refused:
                            self.assertIn(repr(backend), refusal)


class TestPageLayoutSelection(unittest.TestCase):
    """What each `--unified-memory-page-layout` choice lays a model's token
    sub-pools out as, and what the gate then admits."""

    def test_a_model_s_rows_name_the_kinds(self):
        """The kinds come from the model alone: window rows only for a
        sliding-window model, asymmetric rows for any MHA sub-pool of an
        asymmetric one, and DSA's latent rows told apart from plain ones."""
        for kind, kinds in {
            "mha": (MHA_ROWS,),
            "mha_window": (MHA_ROWS, WINDOW_ROWS),
            "mha_asymmetric": (ASYMMETRIC_ROWS,),
            "mha_asymmetric_window": (ASYMMETRIC_ROWS,),
            "mla": (MLA_ROWS,),
            "dsa": (DSA_ROWS,),
        }.items():
            with self.subTest(kind=kind):
                self.assertEqual(
                    unified_kv_kinds(
                        _model_config(kind), uses_mla=kind in ("mla", "dsa")
                    ),
                    kinds,
                )

    def test_auto_keeps_the_layouts_before_the_flag(self):
        """auto lays rows out token-major unless no backend reads them so,
        which only DSA's latent rows are; an auto that preferred a layout some
        backend reads, or the table's first one, would move one of them."""
        for kinds, layout in (
            ((MHA_ROWS,), TOKEN_MAJOR),
            ((MHA_ROWS, WINDOW_ROWS), TOKEN_MAJOR),
            ((ASYMMETRIC_ROWS,), TOKEN_MAJOR),
            ((MLA_ROWS,), TOKEN_MAJOR),
            ((DSA_ROWS,), LAYER_MAJOR),
        ):
            with self.subTest(kinds=kinds):
                self.assertEqual(unified_page_layout("auto", kinds), layout)

    def test_a_named_layout_is_taken_as_named(self):
        for mode, layout in (
            ("token-major", TOKEN_MAJOR),
            ("layer-major", LAYER_MAJOR),
        ):
            for kinds in ((MHA_ROWS, WINDOW_ROWS), (DSA_ROWS,)):
                with self.subTest(mode=mode, kinds=kinds):
                    self.assertEqual(unified_page_layout(mode, kinds), layout)

    def test_token_major_admits_what_auto_does_but_dsa(self):
        """DSA's latent rows have no token-major reader, so it stays
        layer-major: naming token-major refuses every backend for it."""
        for kind, accepted in ACCEPTED.items():
            for backend in ATTENTION_BACKEND_CHOICES:
                with self.subTest(kind=kind, backend=backend):
                    self.assertEqual(
                        _accepts(
                            backend,
                            kind=kind,
                            unified_memory_page_layout="token-major",
                        ),
                        kind != "dsa" and backend in accepted,
                    )

    def test_layer_major_pages_have_no_reader_but_dsa_s(self):
        """No backend reads MHA, window or plain MLA rows from layer-major
        pages yet; a Triton entry for them turns its cells green."""
        for kind, accepted in ACCEPTED.items():
            for backend in ATTENTION_BACKEND_CHOICES:
                with self.subTest(kind=kind, backend=backend):
                    self.assertEqual(
                        _accepts(
                            backend,
                            kind=kind,
                            unified_memory_page_layout="layer-major",
                        ),
                        kind == "dsa" and backend in accepted,
                    )

    def test_the_layout_flag_needs_unified_memory(self):
        """Without the unified pool there are no pages to lay out, so a named
        layout is refused rather than ignored; auto stays silent."""
        for mode in ("token-major", "layer-major"):
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(ValueError, "--enable-unified-memory"),
            ):
                _accepts(
                    "triton",
                    kind="mha",
                    unified=False,
                    enable_page_major_kv_layout=False,
                    unified_memory_page_layout=mode,
                )
        self.assertTrue(
            _accepts(
                "triton", kind="mha", unified=False, enable_page_major_kv_layout=False
            )
        )

    def test_layer_major_pages_refuse_what_no_reader_serves(self):
        """One-token pages, MXFP8 scale rows, a draft's rows and decode
        context parallelism have no layer-major reader or placement; each is
        refused by name, ahead of the backends, for K/V and latent rows."""
        for case, reason in (
            (dict(page_size=1), "pages of one token"),
            (dict(kv_cache_dtype="mxfp8"), "mxfp8"),
            (dict(speculative_algorithm="EAGLE"), "speculative decoding"),
            (dict(dcp_size=2), "--dcp-size"),
        ):
            for kind in ("mha", "mha_window", "mla"):
                args = dict(page_size=16, unified_memory_page_layout="layer-major")
                with (
                    self.subTest(reason=reason, kind=kind),
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    _accepts("triton", kind=kind, **{**args, **case})
        # Without them, the backends decide.
        self.assertFalse(
            _accepts(
                "fa3",
                kind="mha",
                page_size=16,
                unified_memory_page_layout="layer-major",
            )
        )


if __name__ == "__main__":
    unittest.main()
