"""MiniMaxHybridAttnBackend must expose the KV/token pools so TboAttnBackend can
wrap it for two-batch overlap. Regression test for the AttributeError that
`--enable-two-batch-overlap` raised on MiniMax-M3 ('MiniMaxHybridAttnBackend'
object has no attribute 'token_to_kv_pool')."""

import unittest
from types import SimpleNamespace

from sglang.srt.layers.attention.minimax_sparse.hybrid_backend import (
    MiniMaxHybridAttnBackend,
)
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMiniMaxHybridTboPools(unittest.TestCase):
    def _hybrid(self):
        kv_pool = object()
        req_pool = SimpleNamespace(req_to_token="rt", row_width=128)
        sparse = SimpleNamespace(
            token_to_kv_pool=kv_pool,
            req_to_token_pool=req_pool,
            skips_unused_dense_metadata=lambda: True,
        )
        dense = SimpleNamespace(runner_ids=[0])
        return (
            MiniMaxHybridAttnBackend(dense, sparse, sparse_layer_ids=[0, 1]),
            kv_pool,
            req_pool,
        )

    def test_exposes_pools_for_tbo(self):
        hb, kv_pool, req_pool = self._hybrid()
        # TboAttnBackend.__init__ reads exactly these two off its primary.
        self.assertIs(hb.token_to_kv_pool, kv_pool)
        self.assertIs(hb.req_to_token_pool, req_pool)

    def test_tbo_backend_wraps_hybrid(self):
        hb, kv_pool, req_pool = self._hybrid()
        tbo = TboAttnBackend(hb, [self._hybrid()[0] for _ in range(2)])
        self.assertIs(tbo.token_to_kv_pool, kv_pool)
        self.assertIs(tbo.req_to_token_pool, req_pool)
        self.assertIs(tbo.runner_ids, hb.runner_ids)


if __name__ == "__main__":
    unittest.main()
