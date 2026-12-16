"""The Mistral-Large-4 DSpark draft reloads once the target's embedding and LM head are attached."""

import unittest

from torch import nn

from sglang.srt.models.dspark_mla import _missing_draft_weights
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _missing(loaded_shards):
    draft = nn.Module()
    draft.fc = nn.Linear(4, 4, bias=False)
    # Attached from the target after the first load.
    draft.embed_tokens = nn.Embedding(8, 4)
    draft.lm_head = nn.Linear(4, 8, bias=False)
    return _missing_draft_weights(
        params=dict(draft.named_parameters()),
        modules=dict(draft.named_modules()),
        loaded_shards=loaded_shards,
    )


class TestMistralDSparkReload(CustomTestCase):
    def test_reload_skips_the_attached_target_modules(self):
        self.assertEqual(_missing({"fc.weight": {None}}), [])

    def test_a_missing_draft_weight_is_still_reported(self):
        self.assertEqual(_missing({}), ["fc.weight"])


if __name__ == "__main__":
    unittest.main()
