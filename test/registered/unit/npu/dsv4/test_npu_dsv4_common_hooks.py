"""Unit tests for sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

# Loaded before the NPU stubs below: importing transformers runs accelerate's
# find_spec("torch_npu") and must see a CPU-only environment.
import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

# _flatten_interval_device lazily imports the dsv4 attention backend, which
# imports NPU-only libraries at module scope; stubs are installed only where
# they are missing, so the real ones win on NPU runners.
maybe_stub_npu()

from sglang.srt.disaggregation.base.conn import StateType  # noqa: E402
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_common_hooks as h  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import DSV4OutCacheLoc  # noqa: E402


def _fake_batch(**attrs) -> Any:
    """A namespace-shaped batch; the hooks only read these invented fields."""
    return SimpleNamespace(**attrs)


class TestDSV41PPPartition(CustomTestCase):
    def test_stage_local_sources_and_disabled_candidates(self):
        cfg = SimpleNamespace(
            num_hidden_layers=4,
            vision_n_layers=0,
            compress_ratios=[1, 1, 1, 1],
            kv_source_layer_ids=[0, 2],
            index_source_layer_ids=[0, 2],
            candidate_source_layer_id=0,
            candidate_topk_blocks=0,
        )
        with patch.dict("os.environ", SGLANG_PP_LAYER_PARTITION="2,2"):
            h.validate_dsv41_pp_partition(cfg, pp_size=2, language_model_only=True)
            cfg.candidate_topk_blocks = 8
            with self.assertRaisesRegex(ValueError, "Candidate source"):
                h.validate_dsv41_pp_partition(cfg, pp_size=2, language_model_only=True)
            cfg.candidate_source_layer_id = 2
            cfg.kv_source_layer_ids = [0]
            with self.assertRaisesRegex(ValueError, "local kv_source"):
                h.validate_dsv41_pp_partition(cfg, pp_size=2, language_model_only=True)


class TestMaybeWriteExtend(CustomTestCase):
    def test_skips_when_inapplicable(self):
        cases = [
            ("none_bundle", _fake_batch(out_cache_loc_dsv4=None)),
            (
                "non_dsv4_pool",
                _fake_batch(
                    out_cache_loc_dsv4=object(), req_to_token_pool=SimpleNamespace()
                ),
            ),
        ]
        for case, batch in cases:
            with self.subTest(case=case):
                with patch.object(h, "_write_dsv4_tables") as write:
                    h.maybe_write_dsv4_extend(batch, None, None, None)
                write.assert_not_called()

    def test_writes_tables(self):
        batch = _fake_batch(
            out_cache_loc_dsv4="bundle",
            req_to_token_pool=SimpleNamespace(write_c128=MagicMock()),
        )
        with patch.object(h, "_write_dsv4_tables") as write:
            h.maybe_write_dsv4_extend(batch, "rp", "pl", "sl")
        write.assert_called_once_with(
            batch.req_to_token_pool, "rp", "pl", "sl", "bundle"
        )


class TestDsv4StatePayloads(CustomTestCase):
    def _pool(self, **overrides):
        base = dict(
            c128_page_size=1,
            req_to_c128_sidecar=torch.tensor([[1, 0, 3, 0, 5]], dtype=torch.int32),
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_c128_pages_filtered_and_empty(self):
        pool = self._pool()
        payloads = h.dsv4_state_payloads(pool, 0, seq_len=512, page_size=1)
        pages = payloads[StateType.DSV4_C128]()
        # 512 // 128 = 4 -> sidecar[0, :4] = [1,0,3,0] -> filter > 0 -> [1,3]
        self.assertEqual(pages.tolist(), [1, 3])

    def test_c128_empty_interval(self):
        pool = self._pool()
        payloads = h.dsv4_state_payloads(pool, 0, seq_len=64, page_size=1)
        pages = payloads[StateType.DSV4_C128]()
        self.assertEqual(pages.shape, (0,))


class TestPreallocKwargs(CustomTestCase):
    def test_non_dsv4_empty(self):
        self.assertEqual(
            h.dsv4_prealloc_kwargs(object(), None, 0, None, device="cpu"), {}
        )

    def test_dsv4_kwargs(self):
        allocator = SimpleNamespace(c128_attn_allocator=object())
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=3))
        out: Any = h.dsv4_prealloc_kwargs(allocator, req, 1, "pool", device="cpu")
        self.assertEqual(out["req_pool_indices"].tolist(), [3])
        self.assertEqual(out["req_to_token_pool"], "pool")


class TestUnwrapPrealloc(CustomTestCase):
    def test_none(self):
        self.assertIsNone(h.dsv4_unwrap_prealloc(None, None, None, 0, 0))

    def test_plain_tensor_passthrough(self):
        tensor = torch.zeros(2)
        self.assertIs(h.dsv4_unwrap_prealloc(tensor, None, None, 0, 0), tensor)

    def test_bundle_written(self):
        bundle = SimpleNamespace(out_full_loc=torch.arange(4))
        with patch.object(h, "write_dsv4_prealloc_tables") as write:
            out = h.dsv4_unwrap_prealloc(bundle, "pool", "req", 1, 2)
        write.assert_called_once_with("pool", "req", 1, 2, bundle)
        self.assertIs(out, bundle.out_full_loc)


class TestWritePreallocTables(CustomTestCase):
    def test_skips_when_inapplicable(self):
        cases = [
            ("none_bundle", SimpleNamespace(), None),
            ("non_dsv4_pool", SimpleNamespace(), object()),
        ]
        for case, pool, bundle in cases:
            with self.subTest(case=case):
                with patch.object(h, "_write_dsv4_tables") as write:
                    h.write_dsv4_prealloc_tables(pool, "req", 0, 0, bundle)
                write.assert_not_called()

    def test_writes(self):
        pool = SimpleNamespace(write_c128=MagicMock())
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=2))
        with patch.object(h, "_write_dsv4_tables") as write:
            h.write_dsv4_prealloc_tables(pool, req, 4, 8, "bundle")
        args = write.call_args.args
        self.assertEqual(args[1].tolist(), [2])
        self.assertEqual(args[2].tolist(), [4])
        self.assertEqual(args[3].tolist(), [8])


class TestWriteDsv4Tables(CustomTestCase):
    def test_delegates_to_write_c128(self):
        pool = SimpleNamespace(write_c128=MagicMock())
        bundle = SimpleNamespace(out_c128_loc=torch.arange(2))
        with patch.object(h, "_write_per_req_slice") as write:
            h._write_dsv4_tables(pool, "rp", "pl", "sl", bundle)
        _, kwargs = write.call_args
        self.assertEqual(kwargs["ratio"], 128)


class TestMaybeWriteDecode(CustomTestCase):
    def test_skips_when_inapplicable(self):
        cases = [
            ("none_bundle", _fake_batch(out_cache_loc_dsv4=None)),
            (
                "non_dsv4_pool",
                _fake_batch(
                    out_cache_loc_dsv4=object(), req_to_token_pool=SimpleNamespace()
                ),
            ),
        ]
        for case, batch in cases:
            with self.subTest(case=case):
                with patch.object(h, "_write_per_req_slice") as write:
                    h.maybe_write_dsv4_decode(batch, None, None, 1)
                write.assert_not_called()

    def test_writes_with_prefix(self):
        pool = SimpleNamespace(write_c128=MagicMock())
        batch = _fake_batch(
            out_cache_loc_dsv4=SimpleNamespace(out_c128_loc=torch.arange(1)),
            req_to_token_pool=pool,
        )
        seq_lens_cpu = torch.tensor([130], dtype=torch.int32)
        with patch.object(h, "_write_per_req_slice") as write:
            h.maybe_write_dsv4_decode(
                batch, torch.tensor([0]), seq_lens_cpu, token_per_req=2
            )
        args = write.call_args.args
        self.assertEqual(args[2].tolist(), [128])
        self.assertEqual(args[3].tolist(), [130])


class TestCompactC4Loc(CustomTestCase):
    def test_zero_upper(self):
        out = h._compact_c4_loc(torch.arange(4), 0)
        self.assertEqual(out.shape, (0,))

    def test_compacts_group_closing_slots(self):
        out_full = torch.tensor([3, 4, 7, 8, -1, 11])
        out = h._compact_c4_loc(out_full, 4)
        self.assertEqual(out.tolist(), [0, 1, 2, 0])


class TestMaybeBuildVerifyBundle(CustomTestCase):
    def _batch(self, **overrides) -> Any:
        batch = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(
                req_to_c128_sidecar=torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.int32),
                c128_page_size=1,
            ),
            out_cache_loc_dsv4=DSV4OutCacheLoc(
                torch.zeros(0), torch.zeros(0), None, None
            ),
            req_pool_indices_cpu=torch.tensor([0]),
            seq_lens_cpu=torch.tensor([4]),
            spec_info=None,
            out_cache_loc=torch.tensor([3, 4, 7, 8]),
            token_to_kv_pool_allocator=SimpleNamespace(
                translate_loc_from_full_to_swa=MagicMock(
                    return_value=torch.tensor([3, 4, 7, 8])
                )
            ),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([4]),
        )
        for key, value in overrides.items():
            setattr(batch, key, value)
        return batch

    def test_no_sidecar_returns_none(self):
        batch = _fake_batch(req_to_token_pool=SimpleNamespace())
        self.assertIsNone(h.maybe_build_dsv4_verify_bundle(batch, 2))

    def test_none_reserve_returns_none(self):
        batch = self._batch(out_cache_loc_dsv4=None)
        self.assertIsNone(h.maybe_build_dsv4_verify_bundle(batch, 2))

    def test_host_path(self):
        batch = self._batch()
        out = h.maybe_build_dsv4_verify_bundle(batch, 2)
        self.assertIsInstance(out, DSV4OutCacheLoc)
        assert out is not None
        self.assertTrue(torch.equal(out.out_full_loc, batch.out_cache_loc))

    def test_mirrorless_device_path(self):
        batch = self._batch(seq_lens_cpu=None)
        out = h.maybe_build_dsv4_verify_bundle(batch, 2, live_seq_lens_cpu=None)
        self.assertIsInstance(out, DSV4OutCacheLoc)
        assert out is not None
        self.assertEqual(out.out_c4_loc.numel(), 2)

    def test_ragged_verify_lens_cpu(self):
        ragged = SimpleNamespace(verify_lens_cpu=[2])
        batch = self._batch(spec_info=SimpleNamespace(ragged_verify_layout=ragged))
        out = h.maybe_build_dsv4_verify_bundle(batch, 2)
        self.assertIsInstance(out, DSV4OutCacheLoc)

    def test_ragged_verify_lens_device(self):
        ragged = SimpleNamespace(verify_lens_cpu=None, verify_lens=torch.tensor([2]))
        batch = self._batch(spec_info=SimpleNamespace(ragged_verify_layout=ragged))
        out = h.maybe_build_dsv4_verify_bundle(batch, 2)
        self.assertIsInstance(out, DSV4OutCacheLoc)


class TestFlattenIntervalDevice(CustomTestCase):
    def test_verify_lens_none(self):
        table = torch.tensor([[5, 6, 7, 8], [15, 16, 17, 18]], dtype=torch.int32)
        out = h._flatten_interval_device(
            table=table,
            page_size=1,
            req_pool_indices=torch.tensor([0]),
            live_seq_lens=torch.tensor([127]),
            verify_lens=None,
            n_draft=2,
            upper=2,
        )
        self.assertEqual(out.shape, (2,))
        self.assertEqual(out[0].item(), 5)

    def test_explicit_verify_lens(self):
        table = torch.tensor([[5, 6, 7, 8], [15, 16, 17, 18]], dtype=torch.int32)
        out = h._flatten_interval_device(
            table=table,
            page_size=1,
            req_pool_indices=torch.tensor([0]),
            live_seq_lens=torch.tensor([255]),
            verify_lens=torch.tensor([2]),
            n_draft=2,
            upper=1,
        )
        self.assertEqual(out.tolist(), [6])


class TestWritePerReq(CustomTestCase):
    def test_empty_or_none_flat_is_noop(self):
        for case, flat in [("none", None), ("empty", torch.empty(0))]:
            with self.subTest(case=case):
                write_fn = MagicMock()
                h._write_per_req(write_fn, torch.tensor([0]), flat, lambda i: (0, 1))
                write_fn.assert_not_called()

    def test_distributes(self):
        writes = {}

        def write_fn(key, values):
            writes[key] = values.tolist()

        req_pool_indices = torch.tensor([0, 1])
        flat = torch.arange(4)
        windows = [(0, 2), (0, 2)]
        h._write_per_req(write_fn, req_pool_indices, flat, lambda i: windows[i])
        self.assertEqual(list(writes.values()), [[0, 1], [2, 3]])

    def test_zero_length_skipped(self):
        calls = []
        h._write_per_req(
            lambda k, v: calls.append(k),
            torch.tensor([0, 1]),
            torch.arange(2),
            lambda i: (0, 0) if i == 0 else (0, 2),
        )
        self.assertEqual(len(calls), 1)


class TestWritePerReqSlice(CustomTestCase):
    def test_ratio_bounds(self):
        writes = {}
        h._write_per_req_slice(
            lambda k, v: writes.__setitem__(k, v.tolist()),
            torch.tensor([0]),
            torch.tensor([128]),
            torch.tensor([256]),
            torch.arange(1),
            ratio=128,
        )
        self.assertEqual(list(writes.keys()), [(0, slice(1, 2))])


if __name__ == "__main__":
    unittest.main()
