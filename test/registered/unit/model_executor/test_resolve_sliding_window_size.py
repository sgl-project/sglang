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
"""`resolve_sliding_window_size` against the window each model's sliding layers
are built with: the Inkling MTP head, and the models that build theirs with
`sliding_window - 1`.

BUG REGRESSION. The resolver prefers a model's own
`get_attention_sliding_window_size`, and Inkling's trunk answers one less
than its extent. Its MTP head declared no such method, so the resolver fell
through to the config field: the head's backend ran one token wider than
the trunk's window layers, and a banded depth's per-step window rail read
one token further back than the swa sub-pool retains.

BUG REGRESSION. Laguna, Granite SWA and IQuest Q1 (and its MTP drafter) build
their sliding layers with `sliding_window - 1` but stated no window method, so
the runner took the raw config field. Triton decode reads keys
[pos - window, pos], so it read one key before the layer's first.

Registered on a CUDA runner, not the CPU gate: `_head` needs the real
`InklingForConditionalGenerationMTP`, whose module pulls in the flash-attn
cute interface and therefore `cutlass`, which a CPU image does not carry.

    python -m pytest test/registered/unit/model_executor/test_resolve_sliding_window_size.py -v
"""

import unittest
from types import SimpleNamespace

from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    resolve_sliding_layer_window_size,
    resolve_sliding_window_size,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="extra-a", runner_config="1-gpu-small")


def _head(*, depth, local_layer_ids=(1,), local_extent=64, window=128):
    """A stand-in for the MTP head: only what the window method reads."""
    from sglang.srt.models.inkling import InklingForConditionalGenerationMTP

    text_config = SimpleNamespace(
        mtp_local_layer_ids=list(local_layer_ids),
        mtp_local_extent=local_extent,
        sliding_window_size=window,
    )
    head = SimpleNamespace(
        draft_model_idx=depth,
        text_config=text_config,
        config=SimpleNamespace(text_config=text_config),
        sliding_layer_window_size=InklingForConditionalGenerationMTP.sliding_layer_window_size,
    )
    head.get_attention_sliding_window_size = (
        InklingForConditionalGenerationMTP.get_attention_sliding_window_size.__get__(
            head
        )
    )
    return head


class TestInklingMTPWindowConvention(CustomTestCase):
    def test_a_banded_depth_runs_one_under_its_own_extent(self):
        self.assertEqual(_head(depth=1).get_attention_sliding_window_size(), 63)

    def test_a_full_depth_runs_one_under_the_trunk_window(self):
        self.assertEqual(_head(depth=0).get_attention_sliding_window_size(), 127)

    def test_the_resolver_prefers_the_head_over_the_config_field(self):
        """The config keeps the raw extent (the swa host admission reads it);
        the runner's window must be the head's convention, not that field."""
        model_config = SimpleNamespace(
            is_hybrid_swa=True, sliding_window_size=64, attention_chunk_size=None
        )
        self.assertEqual(resolve_sliding_window_size(_head(depth=1), model_config), 63)
        self.assertEqual(
            resolve_sliding_window_size(SimpleNamespace(), model_config), 64
        )


class TestSlidingLayerWindowConvention(CustomTestCase):
    """With `sliding_window=512` the runner's window is 511, as the layers': at
    position 512 decode then starts at key 1, where the layer does, not key 0."""

    def _check(self, cls, hf_config, expected=511):
        model = object.__new__(cls)
        object.__setattr__(model, "config", hf_config)
        model_config = SimpleNamespace(
            hf_config=hf_config,
            is_hybrid_swa=True,
            sliding_window_size=hf_config.sliding_window,
            attention_chunk_size=None,
        )
        self.assertEqual(resolve_sliding_window_size(model, model_config), expected)
        self.assertEqual(resolve_sliding_layer_window_size(cls, model_config), expected)

    def test_laguna(self):
        from sglang.srt.models.laguna import LagunaForCausalLM

        self._check(LagunaForCausalLM, SimpleNamespace(sliding_window=512))
        # A schedule without a sliding window has no window to resolve.
        self._check(
            LagunaForCausalLM, SimpleNamespace(sliding_window=None), expected=None
        )

    def test_granite_swa(self):
        from sglang.srt.models.granite import GraniteSWAForCausalLM
        from sglang.srt.models.granitemoe import GraniteMoeSWAForCausalLM

        for cls, model_type in (
            (GraniteSWAForCausalLM, "granite_swa"),
            (GraniteMoeSWAForCausalLM, "granitemoe_swa"),
        ):
            with self.subTest(cls=cls.__name__):
                self._check(
                    cls, SimpleNamespace(model_type=model_type, sliding_window=512)
                )

    def test_iquest_q1(self):
        from sglang.srt.models.iquest_q1 import IQuestQ1ForCausalLM
        from sglang.srt.models.iquest_q1_mtp import IQuestQ1MTP

        for cls in (IQuestQ1ForCausalLM, IQuestQ1MTP):
            with self.subTest(cls=cls.__name__):
                self._check(cls, SimpleNamespace(sliding_window=512))


if __name__ == "__main__":
    unittest.main()
