"""CPU unit tests for QSA 4-row grouped verify decode dispatch and guards."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.qsa import mqa, qsa_indexer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor reporting ``is_cuda=True`` for CPU dispatch testing."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def _fake_kernel_factory(records: list, kernel_name: str):
    def factory(**kwargs):
        def launch(*args):
            records.append((kernel_name, kwargs))

        return launch

    return factory


def _clear_mqa_device_caches() -> None:
    mqa._device_capability.cache_clear()
    mqa._num_sms.cache_clear()


def _call_tilelang_decode(
    *,
    rows: int = 4,
    q_heads: int = 4,
    num_query_heads: int | None = None,
    head_dim: int = 128,
    page_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    rows_per_request: int = 4,
    capability: tuple[int, int] = (12, 0),
    num_sms: int = 110,
    is_cuda_val: bool = True,
    is_hip_val: bool = False,
    is_gfx95_val: bool = False,
    is_sail_val: bool = False,
    q_is_cuda: bool = True,
    cap_mock: mock.Mock | None = None,
):
    records = []
    q_raw = torch.zeros((rows, q_heads, head_dim), dtype=dtype)
    q = _FakeCudaTensor(q_raw) if q_is_cuda else q_raw
    k_cache = torch.zeros((4, page_size, 1, head_dim), dtype=dtype)
    page_table = torch.zeros((rows, 1), dtype=torch.int32)
    context_lens = torch.ones((rows,), dtype=torch.int32)

    _clear_mqa_device_caches()
    props = SimpleNamespace(multi_processor_count=num_sms)
    if cap_mock is None:
        cap_mock = mock.Mock(return_value=capability)

    try:
        with (
            mock.patch.object(mqa, "HAS_TILELANG", True),
            mock.patch.object(
                mqa,
                "_tilelang_qsa_mqa_decode_grouped_kernel",
                _fake_kernel_factory(records, "grouped"),
                create=True,
            ),
            mock.patch.object(
                mqa,
                "_tilelang_qsa_mqa_decode_kernel",
                _fake_kernel_factory(records, "ungrouped"),
                create=True,
            ),
            mock.patch.object(mqa, "is_cuda", lambda: is_cuda_val),
            mock.patch.object(mqa, "is_hip", lambda: is_hip_val),
            mock.patch.object(mqa, "is_gfx95_supported", lambda: is_gfx95_val),
            mock.patch.object(mqa, "is_sail", lambda: is_sail_val),
            mock.patch.object(torch.cuda, "get_device_capability", cap_mock),
            mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
        ):
            mqa.tilelang_qsa_mqa_decode(
                q,
                k_cache,
                page_table,
                context_lens,
                max_model_len=page_size,
                min_scored_len=512,
                rows_per_request=rows_per_request,
                num_query_heads=num_query_heads,
            )
    finally:
        _clear_mqa_device_caches()

    assert len(records) == 1, f"expected single kernel launch, got {records}"
    return records[0]


class TestQSAMQAGroupedDecodeDispatch(CustomTestCase):
    def setUp(self):
        super().setUp()
        _clear_mqa_device_caches()

    def tearDown(self):
        _clear_mqa_device_caches()
        super().tearDown()

    def test_tilelang_decode_arch_and_platform_gates(self):
        cases = [
            ((7, 0), True, False, True, "ungrouped"),
            ((8, 0), True, False, True, "ungrouped"),
            ((8, 6), True, False, True, "ungrouped"),
            ((8, 9), True, False, True, "grouped"),
            ((9, 0), True, False, True, "grouped"),
            # ROCm gfx950 reports (9, 5) through CUDA compat; must be excluded.
            ((9, 5), True, False, True, "ungrouped"),
            ((10, 0), True, False, True, "grouped"),
            ((10, 3), True, False, True, "grouped"),
            ((10, 7), True, False, True, "grouped"),
            ((11, 0), True, False, True, "ungrouped"),
            ((12, 0), True, False, True, "grouped"),
            ((12, 1), True, False, True, "grouped"),
            ((13, 0), True, False, True, "ungrouped"),
            ((12, 0), False, False, True, "ungrouped"),
            ((12, 0), True, True, True, "ungrouped"),
            ((12, 0), True, False, False, "ungrouped"),
        ]
        for cap, is_cuda_val, hip, q_is_cuda, expected_kernel in cases:
            with self.subTest(
                capability=cap,
                is_cuda=is_cuda_val,
                is_hip=hip,
                q_is_cuda=q_is_cuda,
            ):
                cap_mock = mock.Mock(return_value=cap)
                name, _ = _call_tilelang_decode(
                    capability=cap,
                    is_cuda_val=is_cuda_val,
                    is_hip_val=hip,
                    q_is_cuda=q_is_cuda,
                    cap_mock=cap_mock,
                )
                self.assertEqual(name, expected_kernel)
                if not is_cuda_val or hip or not q_is_cuda:
                    cap_mock.assert_not_called()

    def test_tilelang_decode_shape_and_contract_gates(self):
        cases = [
            dict(rows=4, expected="grouped"),
            dict(rows=16, expected="grouped"),
            dict(rows=64, expected="grouped"),
            dict(rows=380, expected="grouped"),
            dict(rows=512, expected="grouped"),
            dict(rows=1024, expected="grouped"),
            # Pre-padded 8-head tensor from QSAIndexer still reports num_query_heads=4.
            dict(rows=4, q_heads=8, num_query_heads=4, expected="grouped"),
            dict(rows=6, expected="ungrouped"),
            dict(rows=4, rows_per_request=1, expected="ungrouped"),
            dict(rows=4, rows_per_request=2, expected="ungrouped"),
            dict(rows=4, q_heads=8, num_query_heads=8, expected="ungrouped"),
            dict(rows=4, head_dim=64, expected="ungrouped"),
            dict(rows=4, page_size=64, expected="ungrouped"),
        ]
        for case in cases:
            expected = case.pop("expected")
            with self.subTest(case=case):
                name, _ = _call_tilelang_decode(**case)
                self.assertEqual(name, expected)

    def test_grouped_ctas_per_row_and_threads_across_sms(self):
        expected_by_target = [
            (
                (12, 0),
                110,
                {4: 256, 32: 256, 64: 128, 128: 128, 256: 32, 380: 16, 512: 16},
                256,
            ),
            (
                (12, 1),
                110,
                {4: 256, 64: 128},
                256,
            ),
            (
                (9, 0),
                132,
                {4: 256, 32: 256, 64: 128, 128: 128, 256: 32, 380: 32, 512: 16},
                128,
            ),
            (
                (10, 0),
                148,
                {4: 256, 32: 256, 64: 128, 128: 128, 256: 32, 380: 32, 512: 16},
                128,
            ),
            (
                (10, 7),
                212,
                {4: 256, 64: 256, 128: 128, 256: 128, 380: 32, 512: 32, 768: 16},
                128,
            ),
        ]
        for cap, num_sms, row_map, expected_threads in expected_by_target:
            for rows, expected_ctas in row_map.items():
                with self.subTest(capability=cap, num_sms=num_sms, rows=rows):
                    name, kwargs = _call_tilelang_decode(
                        rows=rows,
                        capability=cap,
                        num_sms=num_sms,
                        dtype=torch.bfloat16,
                    )
                    self.assertEqual(name, "grouped")
                    self.assertEqual(kwargs["ctas_per_row"], expected_ctas)
                    self.assertEqual(kwargs["threads"], expected_threads)

        for cap, num_sms, expected_ctas in [((12, 0), 110, 128), ((10, 7), 212, 256)]:
            fp8_name, fp8_kwargs = _call_tilelang_decode(
                rows=64, capability=cap, num_sms=num_sms, dtype=torch.float8_e4m3fn
            )
            self.assertEqual(fp8_name, "grouped")
            self.assertEqual(fp8_kwargs["threads"], 128)
            self.assertEqual(fp8_kwargs["ctas_per_row"], expected_ctas)
            self.assertFalse(fp8_kwargs["page_table_grid"])

    def test_gfx950_and_sail_dispatch_preserved(self):
        cap_mock = mock.Mock(return_value=(9, 5))
        name, kwargs = _call_tilelang_decode(
            rows=64,
            q_heads=16,
            num_query_heads=4,
            is_cuda_val=False,
            is_hip_val=True,
            is_gfx95_val=True,
            cap_mock=cap_mock,
        )
        self.assertEqual(name, "grouped")
        self.assertEqual(kwargs["ctas_per_row"], 32)
        self.assertEqual(kwargs["threads"], 256)
        self.assertTrue(kwargs["page_table_grid"])
        cap_mock.assert_not_called()

        # gfx950 grouped path keeps its <=380 row cap; SAIL stays ungrouped.
        over_name, _ = _call_tilelang_decode(
            rows=384,
            is_cuda_val=False,
            is_hip_val=True,
            is_gfx95_val=True,
        )
        self.assertEqual(over_name, "ungrouped")
        sail_name, _ = _call_tilelang_decode(
            rows=64,
            capability=(12, 0),
            is_sail_val=True,
        )
        self.assertEqual(sail_name, "ungrouped")

    def test_device_queries_are_cached_per_device(self):
        props_by_dev = {
            0: SimpleNamespace(multi_processor_count=110),
            1: SimpleNamespace(multi_processor_count=132),
        }
        caps_by_dev = {0: (12, 0), 1: (9, 0)}
        cap_mock = mock.Mock(side_effect=lambda idx: caps_by_dev[idx])
        props_mock = mock.Mock(side_effect=lambda idx: props_by_dev[idx])
        records = []
        q = _FakeCudaTensor(torch.zeros((4, 4, 128), dtype=torch.bfloat16))
        k_cache = torch.zeros((4, 16, 1, 128), dtype=torch.bfloat16)
        page_table = torch.zeros((4, 1), dtype=torch.int32)
        context_lens = torch.ones((4,), dtype=torch.int32)
        with (
            mock.patch.object(mqa, "HAS_TILELANG", True),
            mock.patch.object(
                mqa,
                "_tilelang_qsa_mqa_decode_grouped_kernel",
                _fake_kernel_factory(records, "grouped"),
                create=True,
            ),
            mock.patch.object(mqa, "is_cuda", lambda: True),
            mock.patch.object(mqa, "is_hip", lambda: False),
            mock.patch.object(mqa, "is_gfx95_supported", lambda: False),
            mock.patch.object(mqa, "is_sail", lambda: False),
            mock.patch.object(torch.cuda, "get_device_capability", cap_mock),
            mock.patch.object(torch.cuda, "get_device_properties", props_mock),
        ):
            for _ in range(3):
                mqa.tilelang_qsa_mqa_decode(
                    q, k_cache, page_table, context_lens, 16, rows_per_request=4
                )
            self.assertEqual(cap_mock.call_count, 1)
            self.assertEqual(props_mock.call_count, 1)

            # Distinct CUDA device indices populate distinct cache entries.
            self.assertEqual(
                mqa._grouped_decode_ctas_per_row(380, torch.device("cuda:0")), 16
            )
            self.assertEqual(
                mqa._grouped_decode_ctas_per_row(380, torch.device("cuda:1")), 32
            )
            self.assertEqual(
                mqa._device_capability(mqa._device_index(torch.device("cuda:0"))),
                (12, 0),
            )
            self.assertEqual(
                mqa._device_capability(mqa._device_index(torch.device("cuda:1"))),
                (9, 0),
            )
            self.assertEqual(cap_mock.call_count, 2)
            self.assertEqual(props_mock.call_count, 2)

            # Unindexed torch.device("cuda") resolves torch.cuda.current_device().
            with mock.patch.object(torch.cuda, "current_device", return_value=1):
                unindexed = torch.device("cuda")
                self.assertEqual(mqa._grouped_decode_ctas_per_row(380, unindexed), 32)
                self.assertEqual(mqa._decode_ctas_per_row(28, unindexed), 256)
                self.assertEqual(
                    mqa._device_capability(mqa._device_index(unindexed)), (9, 0)
                )
            self.assertEqual(cap_mock.call_count, 2)
            self.assertEqual(props_mock.call_count, 2)

    def test_verify_rows_per_request_guards_eager_and_cuda_graph_verify(self):
        fn = qsa_indexer._verify_rows_per_request
        graph_meta = SimpleNamespace(is_cuda_graph=True)
        eager_meta = SimpleNamespace(is_cuda_graph=False)
        req_pool_2 = torch.tensor([1, 2], dtype=torch.int32)

        # CUDA graph supports padded dummy rows when all structural invariants hold.
        self.assertEqual(
            fn(
                SimpleNamespace(spec_info=SimpleNamespace(draft_token_num=4)),
                graph_meta,
                6,
            ),
            4,
        )
        # Eager uniform chain verify (including DP-padded verify with aligned batch*4 rows).
        eager_chain = SimpleNamespace(
            spec_info=SimpleNamespace(draft_token_num=4, topk=1),
            extend_seq_lens=None,
            req_pool_indices=req_pool_2,
        )
        self.assertEqual(fn(eager_chain, eager_meta, 8), 4)

        # Negative guards apply before the CUDA-graph bypass and in eager mode.
        self.assertEqual(
            fn(
                SimpleNamespace(spec_info=None, req_pool_indices=req_pool_2),
                eager_meta,
                8,
            ),
            1,
        )
        self.assertEqual(
            fn(
                SimpleNamespace(spec_info=None, req_pool_indices=req_pool_2),
                graph_meta,
                8,
            ),
            1,
        )
        # NgramVerifyInput omits .topk and sets tree_topk=-1 under DecodeCudaGraphRunner.
        for meta in (eager_meta, graph_meta):
            self.assertEqual(
                fn(
                    SimpleNamespace(
                        spec_info=SimpleNamespace(draft_token_num=4, tree_topk=-1),
                        extend_seq_lens=None,
                        req_pool_indices=req_pool_2,
                    ),
                    meta,
                    8,
                ),
                1,
            )
            self.assertEqual(
                fn(
                    SimpleNamespace(
                        spec_info=SimpleNamespace(draft_token_num=4, topk=2),
                        extend_seq_lens=None,
                        req_pool_indices=req_pool_2,
                    ),
                    meta,
                    8,
                ),
                1,
            )
            self.assertEqual(
                fn(
                    SimpleNamespace(
                        spec_info=SimpleNamespace(draft_token_num=4, topk=1),
                        extend_seq_lens=torch.tensor([4, 4]),
                        req_pool_indices=req_pool_2,
                    ),
                    meta,
                    8,
                ),
                1,
            )
            self.assertEqual(
                fn(
                    SimpleNamespace(
                        spec_info=SimpleNamespace(
                            draft_token_num=4, topk=1, ragged_verify_layout=object()
                        ),
                        extend_seq_lens=None,
                        req_pool_indices=req_pool_2,
                    ),
                    meta,
                    8,
                ),
                1,
            )
            self.assertEqual(
                fn(
                    SimpleNamespace(
                        spec_info=SimpleNamespace(draft_token_num=4, topk=1),
                        extend_seq_lens=None,
                        ragged_verify_layout=object(),
                        req_pool_indices=req_pool_2,
                    ),
                    meta,
                    8,
                ),
                1,
            )
            self.assertEqual(
                fn(
                    SimpleNamespace(
                        spec_info=SimpleNamespace(draft_token_num=1, topk=1),
                        extend_seq_lens=None,
                        req_pool_indices=req_pool_2,
                    ),
                    meta,
                    2,
                ),
                1,
            )

        self.assertEqual(fn(eager_chain, eager_meta, 6), 1)
        self.assertEqual(
            fn(
                SimpleNamespace(
                    spec_info=SimpleNamespace(draft_token_num=4, topk=1),
                    extend_seq_lens=None,
                    req_pool_indices=None,
                ),
                eager_meta,
                8,
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()
