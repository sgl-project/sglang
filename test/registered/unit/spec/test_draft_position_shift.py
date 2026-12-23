import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    draft_input_position_shift,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


def _runner(*, is_draft_worker=True, algo="EAGLE"):
    algorithm = SimpleNamespace(
        is_eagle=lambda: algo in ("EAGLE", "EAGLE3"),
        is_eagle3=lambda: algo == "EAGLE3",
    )
    return SimpleNamespace(is_draft_worker=is_draft_worker, spec_algorithm=algorithm)


class TestDraftInputPositionShift(unittest.TestCase):
    """The MTP draft's row t holds token t+1, so it runs at that token's own
    position -- the decode loop always did (seq_lens + 1 + step) while the draft
    extends used the unshifted row index, which left every draft-decode query one
    position too far from the keys the extends wrote."""

    def _shift(self, mode, *, is_draft_worker=True, algo="EAGLE", multi_layer=False):
        with patch(
            "sglang.srt.model_executor.forward_batch_info.get_spec",
            lambda: SimpleNamespace(enable_multi_layer_eagle=multi_layer),
        ):
            return draft_input_position_shift(
                _runner(is_draft_worker=is_draft_worker, algo=algo), mode
            )

    def test_every_draft_forward_mode_shifts(self):
        for mode in (
            ForwardMode.EXTEND,
            ForwardMode.DRAFT_EXTEND_V2,
            ForwardMode.DECODE,
        ):
            self.assertEqual(self._shift(mode), 1, mode)

    def test_target_idle_eagle3_and_multi_layer_do_not_shift(self):
        # The target's rows hold their own token; EAGLE3 and multi-layer EAGLE
        # feed the draft unshifted tokens; an idle batch has no rows.
        self.assertEqual(self._shift(ForwardMode.DECODE, is_draft_worker=False), 0)
        self.assertEqual(self._shift(ForwardMode.EXTEND, is_draft_worker=False), 0)
        self.assertEqual(self._shift(ForwardMode.IDLE), 0)
        self.assertEqual(self._shift(ForwardMode.EXTEND, algo="EAGLE3"), 0)
        self.assertEqual(self._shift(ForwardMode.EXTEND, multi_layer=True), 0)

    def test_mrope_extend_reads_the_shifted_rows_coordinates(self):
        """A shifted draft row must read its own token's three axes; inside an
        image they do not advance by (1, 1, 1), so a 1-D +1 is not equivalent."""
        prompt = torch.tensor(
            [[0, 1, 1, 1, 2], [0, 7, 8, 9, 10], [0, 3, 4, 5, 6]], dtype=torch.int64
        )
        mm_input = SimpleNamespace(
            mrope_positions=prompt, mrope_position_delta_repeated_cache=None
        )
        batch = SimpleNamespace(
            multimodal_inputs=[mm_input],
            extend_lens=[4],
            prefix_lens=[0],
            dllm_config=None,
            reqs=[SimpleNamespace(session=None, eviction_request=None)],
        )
        fb = object.__new__(ForwardBatch)
        fb.seq_lens_cpu = torch.tensor([4])
        runner = SimpleNamespace(device="cpu")
        exec_bag = SimpleNamespace(
            deterministic=SimpleNamespace(rl_on_policy_target=None)
        )

        with patch(
            "sglang.srt.model_executor.forward_batch_info.get_exec",
            lambda: exec_bag,
        ):
            fb._compute_mrope_positions_extend(runner, batch, token_shift=0)
            self.assertTrue(torch.equal(fb.mrope_positions, prompt[:, :4]))

            fb._compute_mrope_positions_extend(runner, batch, token_shift=1)
            self.assertTrue(torch.equal(fb.mrope_positions, prompt[:, 1:5]))


if __name__ == "__main__":
    unittest.main()
