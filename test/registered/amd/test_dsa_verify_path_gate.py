"""The gate of the gfx950 target-verify path (dsa_indexer_hip.verify_path_possible):
only an indexer with 32 index heads x 128, top-2048 and speculative decoding with
2 to 6 draft tokens builds the page-streamed scorer and the split top-k and holds
their workspace at init; every other indexer neither builds them nor is routed to
verify_paged_topk.  Host logic only: the builds and the allocation are mocked."""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.layers.attention.dsa import dsa_indexer_hip as H
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")

GLM = dict(n_heads=32, head_dim=128, index_topk=2048)


def _indexer(**kw):
    return SimpleNamespace(**{**GLM, **kw})


def _spec(algorithm="EAGLE", draft_tokens=5):
    return SimpleNamespace(
        speculative_algorithm=algorithm, speculative_num_draft_tokens=draft_tokens
    )


class TestVerifyPathGate(CustomTestCase):
    def _possible(self, indexer, spec, gfx95=True):
        with (
            mock.patch.object(H, "_is_gfx95", gfx95),
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("sglang.srt.runtime_context.get_spec", return_value=spec),
        ):
            return H.verify_path_possible(indexer)

    def test_served_config_takes_the_path(self):
        for n in (2, 3, 4, 5, 6):
            with self.subTest(draft_tokens=n):
                self.assertTrue(self._possible(_indexer(), _spec(draft_tokens=n)))

    def test_other_configs_do_not(self):
        cases = {
            "64 index heads (DeepSeek-V3.2)": (_indexer(n_heads=64), _spec()),
            "head dim 64": (_indexer(head_dim=64), _spec()),
            "top-1024": (_indexer(index_topk=1024), _spec()),
            "no speculative decoding": (_indexer(), _spec(algorithm=None)),
            "1 draft token": (_indexer(), _spec(draft_tokens=1)),
            "7 draft tokens": (_indexer(), _spec(draft_tokens=7)),
        }
        for what, (indexer, spec) in cases.items():
            with self.subTest(what):
                self.assertFalse(self._possible(indexer, spec))
        self.assertFalse(self._possible(_indexer(), _spec(), gfx95=False))

    def _init(self, indexer, spec):
        built, ws = mock.Mock(), mock.Mock()
        exec_bag = SimpleNamespace(kernel=SimpleNamespace(enable_dsa_fp4_indexer=False))
        with (
            mock.patch.object(H, "_is_gfx95", True),
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch("sglang.srt.runtime_context.get_spec", return_value=spec),
            mock.patch("sglang.srt.runtime_context.get_exec", return_value=exec_bag),
            mock.patch.dict(
                sys.modules,
                {
                    "sglang.srt.layers.attention.dsa.indexer_prologue_hip": (
                        SimpleNamespace(make_rocm_nope_prologue=lambda indexer: None)
                    )
                },
            ),
            mock.patch.object(H, "hist_topk_workspace", return_value=None),
            mock.patch.object(H, "_prefill_mqa_logits_fn"),
            # main's prefill filter top-k gate is not under test here
            mock.patch.object(H, "_filter_topk_supported", return_value=False),
            mock.patch(
                "sglang.kernels.ops.attention.dsa.hip_gfx950.loader."
                "verify_stream_module_or_none",
                built,
            ),
            mock.patch.object(H, "_vtopk_workspace", ws),
        ):
            H.init_indexer_hip(indexer, config=None)
        return built.call_count, ws.call_count

    def test_init_builds_and_allocates_only_where_the_path_runs(self):
        glm = _indexer()
        self.assertEqual(self._init(glm, _spec()), (1, 1))
        self.assertTrue(glm.verify_path)
        dsv32 = _indexer(n_heads=64)
        self.assertEqual(self._init(dsv32, _spec()), (0, 0))
        self.assertFalse(dsv32.verify_path)
        no_spec = _indexer()
        self.assertEqual(self._init(no_spec, _spec(algorithm=None)), (0, 0))
        self.assertFalse(no_spec.verify_path)

    def test_route_refuses_indexers_without_the_path(self):
        metadata = mock.MagicMock()
        self.assertFalse(
            H.verify_topk_route(_indexer(verify_path=False), metadata, q_offset=100)
        )

    def _route_case(self, rows=100, **over):
        """An indexer and metadata where top-k v2 would take the verify logits."""
        import torch

        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            TopkTransformMethod,
        )

        table = torch.zeros((rows, 8), dtype=torch.int32)
        am = SimpleNamespace(
            topk_v2_plan=torch.zeros(rows + 1),
            real_page_table=table,
            page_size=64,
        )
        meta = SimpleNamespace(
            attn_metadata=am,
            force_unfused_topk=False,
            topk_backend=SimpleNamespace(should_use_topk_v2=lambda: True),
            topk_transform_method=TopkTransformMethod.PAGED,
            get_seqlens_expanded=lambda: torch.zeros(rows, dtype=torch.int32),
            get_page_table_64=lambda: table,
        )
        indexer = _indexer(verify_path=True, num_init_tokens=0, num_local_tokens=0)
        for key, value in over.items():
            target, attr = key.split(".")
            setattr({"am": am, "meta": meta, "indexer": indexer}[target], attr, value)
        return indexer, meta

    def _route(self, indexer, meta, rows=100, fuse=True):
        with mock.patch.object(H.envs.SGLANG_DSA_FUSE_TOPK, "get", return_value=fuse):
            return H.verify_topk_route(indexer, meta, q_offset=rows)

    def test_route_takes_batches_top_k_v2_would_take(self):
        import torch

        self.assertTrue(self._route(*self._route_case()))
        self.assertFalse(self._route(*self._route_case(), fuse=False))
        refused = {
            "unfused top-k forced": {"meta.force_unfused_topk": True},
            "plan for another row count": {"am.topk_v2_plan": torch.zeros(51)},
            "page size 1": {"am.page_size": 1},
            "a page table other than the 64-token one": {
                "meta.get_page_table_64": lambda: torch.zeros((100, 8))
            },
            "top-k v2 off": {
                "meta.topk_backend": SimpleNamespace(should_use_topk_v2=lambda: False)
            },
            "initial tokens kept": {"indexer.num_init_tokens": 4},
        }
        for what, over in refused.items():
            with self.subTest(what):
                self.assertFalse(self._route(*self._route_case(**over)))


if __name__ == "__main__":
    unittest.main()
