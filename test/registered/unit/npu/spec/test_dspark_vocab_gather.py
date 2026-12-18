"""Check the DSpark Markov head's TP vocabulary gather on NPU."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.environ import envs
from sglang.srt.models.dspark import DSparkDraftMixin, VanillaMarkov
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


@pytest.mark.parametrize(
    "npu, enabled, expected",
    [
        (True, True, False),
        (True, False, False),
        (False, True, True),
        (False, False, False),
    ],
)
def test_markov_vocab_gather_skips_nvlink_on_npu(npu, enabled, expected):
    head = VanillaMarkov(vocab_size=32, markov_rank=4)
    draft = SimpleNamespace(
        is_nemotron_35_draft=False,
        supports_vocab_parallel_draft_logits=True,
        markov_head=head,
    )
    lm_head = SimpleNamespace(tp_size=8)
    with (
        patch("sglang.srt.models.dspark.is_npu", return_value=npu),
        envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True),
        envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.override(enabled),
        patch.object(head, "configure_tp_shard") as configure,
    ):
        DSparkDraftMixin.attach_shared_modules(
            draft, embed_tokens=object(), lm_head=lm_head
        )
    configure.assert_called_once_with(lm_head=lm_head, prefer_nvlink=expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
