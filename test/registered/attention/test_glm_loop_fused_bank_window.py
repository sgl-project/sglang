"""The one-launch current-bank window must equal
dsa_loop._current_bank_window's eager build (slots, valid rows, lengths) for
decode and target-verify batches with graph padding rows and padded tokens."""

import types
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
# backend-specific: the ROCm Triton build (wave64) is what GLM LoopLM decode runs on MI35x
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")


class TestFusedBankWindow(CustomTestCase):
    def _setup(self, bs, tpr, window, seed):
        from sglang.srt.layers.attention.dsa import dsa_loop

        g = torch.Generator(device="cuda").manual_seed(seed)
        req_to_token = torch.randint(
            1, 1 << 20, (16, 600), dtype=torch.int32, device="cuda", generator=g
        )
        indices = torch.randperm(16, device="cuda", generator=g)[:bs]
        positions = torch.randint(0, 600, (bs * tpr,), device="cuda", generator=g)
        positions[0] = 3  # short sequence: leading offsets out of range
        loc = torch.randint(1, 100, (bs * tpr,), device="cuda", generator=g)
        loc[-1] = 0  # a padded token inside the batch
        mode = ForwardMode.DECODE if tpr == 1 else ForwardMode.TARGET_VERIFY
        fb = types.SimpleNamespace(
            forward_mode=mode,
            req_pool_indices=indices,
            positions=positions,
            out_cache_loc=loc,
            spec_info=types.SimpleNamespace(draft_token_num=tpr),
            attn_cp_metadata=None,
            extend_seq_lens_cpu=None,
        )
        backend = types.SimpleNamespace(
            req_to_token_pool=types.SimpleNamespace(req_to_token=req_to_token),
            runner_ids=None,
            kv_layers=types.SimpleNamespace(plays=lambda *a: False),
            loop_window_offsets=lambda w, leading_in_range: dsa_loop.window_offsets(
                w, "cuda", leading_in_range=leading_in_range
            ),
        )
        layer = types.SimpleNamespace(
            layer_id=5, loop_window=window, loop_current_bank=None
        )
        return dsa_loop, backend, layer, fb

    def test_matches_eager(self):
        from sglang.srt.layers.attention.dsa import dsa_loop_hip

        for bs, tpr, num_rows in ((1, 1, 1), (3, 1, 4), (1, 4, 4), (2, 4, 12)):
            for window in (128, 1000):
                for leading in (False, True):
                    outs = []
                    for on in (False, True):
                        dsa_loop, backend, layer, fb = self._setup(
                            bs, tpr, window, bs * 10 + tpr
                        )
                        with (
                            nullcontext()
                            if on
                            else patch.object(
                                dsa_loop_hip,
                                "fused_current_bank_window",
                                return_value=None,
                            )
                        ):
                            outs.append(
                                dsa_loop._current_bank_window(
                                    backend,
                                    layer=layer,
                                    forward_batch=fb,
                                    num_rows=num_rows,
                                    dtype=torch.int32,
                                    leading_in_range=leading,
                                )
                            )
                    for a, b in zip(*outs):
                        torch.testing.assert_close(b, a, rtol=0, atol=0)
        self.assertIsNotNone(
            dsa_loop_hip.fused_current_bank_window(
                backend,
                layer=layer,
                forward_batch=fb,
                num_rows=num_rows,
                dtype=torch.int32,
                leading_in_range=True,
            )
        )


if __name__ == "__main__":
    unittest.main()
