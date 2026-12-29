"""Compare gfx950 grouped DSA replay copies with individual buffer copies."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")


@unittest.skipUnless(is_gfx95_supported(), "grouped replay copy requires gfx950")
class TestDsaGroupedReplayCopy(CustomTestCase):
    def _case(self, bs, decode, real_page_table):
        g = torch.Generator(device="cuda").manual_seed(bs)
        ri = lambda *s: torch.randint(
            0, 1 << 20, s, dtype=torch.int32, device="cuda", generator=g
        )
        rows = bs if decode else bs * 4
        max_len = 7
        pre = SimpleNamespace(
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
        meta = SimpleNamespace(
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
        from sglang.srt.layers.attention.dsa import (
            dsa_backend_hip,
            dsa_metadata_manager,
        )

        manager = dsa_metadata_manager.DSAMetadataManagementMixin()
        for bs in (1, 3):
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                for real_page_table in (True, False):
                    pre, actual = self._case(
                        bs, mode.is_decode_or_idle(), real_page_table
                    )
                    expected = SimpleNamespace(
                        **{
                            name: tensor.clone()
                            for name, tensor in vars(actual).items()
                        }
                    )
                    with patch.multiple(
                        dsa_metadata_manager, _is_hip=False, _is_gfx95=False
                    ):
                        manager._copy_base_replay_buffers(bs, expected, pre, mode)
                    self.assertTrue(
                        dsa_backend_hip.grouped_replay_copy(actual, pre, mode)
                    )
                    for name, tensor in vars(expected).items():
                        torch.testing.assert_close(
                            getattr(actual, name), tensor, rtol=0, atol=0
                        )


if __name__ == "__main__":
    unittest.main()
