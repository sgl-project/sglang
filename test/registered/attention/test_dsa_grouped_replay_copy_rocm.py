"""On ROCm the DSA replay metadata copies of
_copy_base_replay_buffers run as one try_small_copy launch; the destination
buffers must end up identical to the per-tensor copy_ fallback."""

import types
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")


def _mode(decode):
    return types.SimpleNamespace(
        is_decode_or_idle=lambda: decode, is_target_verify=lambda: not decode
    )


@unittest.skipUnless(is_gfx95_supported(), "grouped replay copy requires gfx950")
class TestDsaGroupedReplayCopy(CustomTestCase):
    def _case(self, bs, decode, real_page_table):
        g = torch.Generator(device="cuda").manual_seed(bs)
        ri = lambda *s: torch.randint(
            0, 1 << 20, s, dtype=torch.int32, device="cuda", generator=g
        )
        rows = bs if decode else bs * 4
        max_len = 7
        pre = types.SimpleNamespace(
            cache_seqlens=ri(bs),
            cu_seqlens_k=ri(bs + 1),
            page_indices=ri(rows, max_len),
            max_len=max_len,
            max_seqlen_k=max_len,
            dsa_cache_seqlens=ri(rows),
            seqlens_expanded=ri(rows),
            seqlens_expanded_size=rows,
            dsa_cu_seqlens_k=ri(rows + 1),
            real_page_table=ri(rows, 5) if real_page_table else None,
            flashmla_metadata=None,
        )
        meta = types.SimpleNamespace(
            cache_seqlens_int32=ri(bs),
            cu_seqlens_k=ri(bs + 1),
            page_table_1=ri(rows, 16),
            dsa_cache_seqlens_int32=ri(rows),
            dsa_seqlens_expanded=ri(rows),
            dsa_cu_seqlens_k=ri(rows + 8),
            real_page_table=ri(rows + 2, 9),
        )
        return pre, meta

    def test_matches_fallback(self):
        from sglang.srt.layers.attention.dsa import dsa_backend_hip
        from sglang.srt.layers.attention.dsa.dsa_metadata_manager import (
            DSAMetadataManagementMixin as M,
        )

        for bs in (1, 3):
            for decode in (True, False):
                for rpt in (True, False):
                    outs = []
                    for on in (False, True):
                        pre, meta = self._case(bs, decode, rpt)
                        with (
                            nullcontext()
                            if on
                            else patch.object(
                                dsa_backend_hip,
                                "grouped_replay_copy",
                                return_value=False,
                            )
                        ):
                            M.__new__(M)._copy_base_replay_buffers(
                                bs, meta, pre, _mode(decode)
                            )
                        outs.append(meta)
                    for k in vars(outs[0]):
                        torch.testing.assert_close(
                            getattr(outs[1], k), getattr(outs[0], k), rtol=0, atol=0
                        )
        self.assertTrue(
            dsa_backend_hip.grouped_replay_copy(
                *self._case(1, True, True)[::-1], _mode(True)
            )
        )


if __name__ == "__main__":
    unittest.main()
