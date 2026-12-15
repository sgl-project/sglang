import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.speculative import dflash_verify_epilogue as ve
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

_BLOCK = 3
_BUCKET = 4
_ACCEPT_LENS = (3, 2, 3, 1)


def _fake_accept(**kw):
    kw["num_accept_tokens_out"].copy_(torch.tensor(_ACCEPT_LENS, dtype=torch.int32))
    kw["new_seq_lens_out"].copy_(kw["prefix_lens"] + kw["num_accept_tokens_out"])


def _verify_batch():
    return SimpleNamespace(
        batch_size=_BUCKET,
        seq_lens=torch.full((_BUCKET,), 10, dtype=torch.int64),
        input_ids=torch.zeros(_BUCKET * _BLOCK, dtype=torch.int64),
    )


class TestDFlashVerifyEpilogue(CustomTestCase):
    def setUp(self):
        self.epilogue = ve.DFlashVerifyEpilogue(
            max_bs=8, block_size=_BLOCK, device="cpu", logits_processor=None
        )
        patcher = patch.object(
            ve, "_compute_dflash_accept_bonus_triton_unchecked", _fake_accept
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_graph_never_captured_never_arms(self):
        """A graph restored from a persisted archive ran no capture hook, so its
        replays fill no accept the worker could read."""
        self.epilogue.begin_step(armed=True)
        self.assertFalse(self.epilogue.serves(bs=2, ran_graph=True))

    def test_read_accept_survives_next_replay(self):
        self.epilogue.captured_bs.add(_BUCKET)
        self.epilogue.begin_step(armed=True)
        out = LogitsProcessorOutput(next_token_logits=torch.zeros(_BUCKET * _BLOCK, 5))
        self.epilogue._record(out, _verify_batch())
        dsts = (
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, dtype=torch.int64),
            torch.empty(2, _BLOCK, dtype=torch.int64),
            torch.empty(2, dtype=torch.int64),
        )
        accept = self.epilogue.read_accept(2, dsts)
        self.epilogue.accept_lens.fill_(-7)
        self.epilogue.new_seq_lens.fill_(-7)
        self.assertEqual(accept.accept_lens.tolist(), [3, 2])
        self.assertEqual(accept.new_seq_lens.tolist(), [13, 12])


if __name__ == "__main__":
    unittest.main()
