import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers import sampler as sampler_module
from sglang.srt.sampling.logit_bias import LogitBiasEntries, apply_logit_bias
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.sampling_params_pool import (
    SamplingParamsPool,
    SamplingRows,
    _can_pack_mixed_seeded,
)
from sglang.srt.sampling.watermarking.gumbel import adapter as gumbel_adapter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_ROWS = 8
VOCAB_SIZE = 8
DEVICE = "cpu"
POOL = "sglang.srt.sampling.sampling_params_pool"


def _make_pool():
    return SamplingParamsPool(num_rows=NUM_ROWS, vocab_size=VOCAB_SIZE, device=DEVICE)


def _req(
    slot,
    temperature=1.0,
    top_p=1.0,
    top_k=TOP_K_ALL,
    min_p=0.0,
    seed=None,
    filler_seed=0,
    penalty_index=None,
    watermark=None,
    logit_bias=None,
):
    return SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=slot),
        sampling_params=SimpleNamespace(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            sampling_seed=seed,
            watermark=watermark,
            logit_bias=logit_bias,
        ),
        filler_seed=filler_seed,
        penalty_index=penalty_index,
        logit_bias_entries=(
            None if logit_bias is None else LogitBiasEntries.parse(logit_bias)
        ),
    )


def _gather(pool, slots) -> SamplingRows:
    indices = torch.tensor(slots, dtype=torch.int64)
    return pool.gather(indices, indices)


def _exec(deterministic=False, watermark_algorithm=None):
    return SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic),
        features=SimpleNamespace(
            enable_watermark=watermark_algorithm is not None,
            watermark_algorithm=watermark_algorithm,
            watermark_key="0xfedcba9876543210",
            watermark_context_window=4,
            watermark_default_enabled=True,
            watermark_enforce_all=False,
        ),
    )


class _PoolTestCase(CustomTestCase):
    """Runs each test with the flags the pool reads patched, so it does not
    depend on a published (or leaked) process context."""

    def setUp(self):
        super().setUp()
        self.exec_ns = _exec()
        self.spec_ns = SimpleNamespace(speculative_algorithm=None)
        for module in (POOL, "sglang.srt.sampling.watermarking.runtime"):
            exec_patch = patch(f"{module}.get_exec", lambda: self.exec_ns)
            exec_patch.start()
            self.addCleanup(exec_patch.stop)
        spec_patch = patch(f"{POOL}.get_spec", lambda: self.spec_ns)
        spec_patch.start()
        self.addCleanup(spec_patch.stop)


class TestSamplerParams(_PoolTestCase):
    def test_write_caps_top_k_past_int32(self):
        """A top_k past int32 that skipped SamplingParams must not raise
        OverflowError in write() (that killed the scheduler)."""
        pool = _make_pool()
        pool.write([_req(3, top_k=2**31)])
        self.assertEqual(_gather(pool, [3]).top_ks.flatten().tolist(), [TOP_K_ALL])

    def test_gather_reads_each_slot_in_batch_order(self):
        pool = _make_pool()
        pool.write(
            [
                _req(5, temperature=0.7, top_p=0.9, top_k=20, min_p=0.05),
                _req(2, temperature=1.3, top_p=0.5, top_k=1, min_p=0.0),
            ]
        )

        params = _gather(pool, [2, 5])

        self.assertEqual(params.temperatures.shape, (2, 1))
        self.assertEqual(params.top_ks.dtype, torch.int32)
        torch.testing.assert_close(
            params.temperatures,
            torch.tensor([[1.3], [0.7]], dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        self.assertEqual(params.top_ps.tolist(), torch.tensor([0.5, 0.9]).tolist())
        self.assertEqual(params.top_ks.tolist(), [1, 20])
        self.assertEqual(params.min_ps.tolist(), torch.tensor([0.0, 0.05]).tolist())
        # The samplers read each field as a contiguous per-row tensor.
        for field in (params.temperatures, params.top_ps, params.top_ks, params.min_ps):
            self.assertTrue(field.is_contiguous())

    def test_padding_slot_is_greedy(self):
        """A graph's padded rows read slot 0, which drafts greedily; an unwritten
        request slot keeps the whole vocabulary."""
        table = _make_pool().table
        slots = torch.tensor([0, 1])

        self.assertEqual(table.top_ks(slots).tolist(), [1, TOP_K_ALL])
        self.assertEqual(table.temperatures(slots).tolist(), [1.0, 1.0])

    def test_rewritten_slot_reads_the_new_request(self):
        """A freed slot that a later admission reuses holds the new request's
        params, host flags included."""
        pool = _make_pool()
        pool.write([_req(3, temperature=0.5, top_p=0.8, top_k=1, min_p=0.2)])
        pool.write([_req(3, temperature=1.1)])

        params = _gather(pool, [3])

        self.assertAlmostEqual(params.temperatures.item(), 1.1, places=6)
        self.assertEqual(params.top_ks.tolist(), [TOP_K_ALL])
        self.assertFalse(params.facts.need_top_p)
        self.assertFalse(params.facts.need_min_p)
        self.assertFalse(params.facts.any_greedy)

    def test_flags_follow_the_gathered_rows(self):
        # (top_ks, all_greedy, any_greedy, need_top_k, npu eligible, max_top_k)
        cases = (
            ((), True, False, False, True, None),
            ((1,), True, True, True, True, 1),
            ((1, 1024), False, True, True, True, 1024),
            ((1, 1025), False, True, True, False, 1025),
            ((20, 50), False, False, True, True, 50),
            ((20, TOP_K_ALL), False, False, True, False, None),
            ((TOP_K_ALL, TOP_K_ALL), False, False, False, False, None),
        )
        for top_ks, all_greedy, any_greedy, need_top_k, npu, max_top_k in cases:
            with self.subTest(top_ks=top_ks):
                pool = _make_pool()
                slots = list(range(1, len(top_ks) + 1))
                pool.write([_req(s, top_k=k) for s, k in zip(slots, top_ks)])

                params = _gather(pool, slots)

                self.assertEqual(
                    (
                        params.facts.all_greedy,
                        params.facts.any_greedy,
                        params.facts.need_top_k,
                        params.facts.npu_top_k_top_p_eligible,
                        params.facts.max_top_k,
                    ),
                    (all_greedy, any_greedy, need_top_k, npu, max_top_k),
                )

    def test_flags_drop_when_the_last_row_using_them_leaves(self):
        """Each gather derives need_top_p and need_min_p from
        its own rows, so they go off once the last top-p or min-p row leaves."""
        pool = _make_pool()
        pool.write([_req(1, top_p=0.9, min_p=0.1, top_k=1), _req(2, top_k=20)])

        both = _gather(pool, [1, 2])
        self.assertTrue(both.facts.need_top_p)
        self.assertTrue(both.facts.need_min_p)

        rest = _gather(pool, [2])
        self.assertFalse(rest.facts.need_top_p)
        self.assertFalse(rest.facts.need_min_p)
        self.assertFalse(rest.facts.any_greedy)
        self.assertEqual(rest.facts.max_top_k, 20)

    def test_rows_fields_are_sampling_batch_info_fields(self):
        """set_launch_state sets the rows by name and copy_for_forward copies only
        dataclass fields, so a SamplingRows field SamplingBatchInfo does not
        declare would not reach the forward."""
        fields = {f.name for f in dataclasses.fields(SamplingBatchInfo)}
        self.assertLessEqual(set(SamplingRows._fields), fields)


class TestSeeds(_PoolTestCase):
    def test_deterministic_mode_seeds_every_row(self):
        """An explicit seed is kept and a missing one defaults to 42."""
        self.exec_ns = _exec(deterministic=True)
        pool = _make_pool()
        pool.write([_req(1, seed=123), _req(2)])

        self.assertEqual(_gather(pool, [1, 2]).sampling_seeds.tolist(), [123, 42])
        # An idle batch still seeds, with no rows.
        self.assertEqual(_gather(pool, []).sampling_seeds.tolist(), [])

    def test_seed_without_deterministic_inference(self):
        """A non-greedy request's seed applies; a greedy seed, or speculative
        decoding, leaves the batch unseeded."""
        pool = _make_pool()
        pool.write([_req(1, seed=123, top_k=50), _req(2, seed=123, top_k=1)])

        self.assertEqual(_gather(pool, [1]).sampling_seeds.tolist(), [123])
        self.assertIsNone(_gather(pool, [2]).sampling_seeds)
        self.assertIsNone(_gather(pool, []).sampling_seeds)
        self.spec_ns.speculative_algorithm = "EAGLE"
        self.assertIsNone(_gather(pool, [1]).sampling_seeds)

    def test_unseeded_row_samples_with_its_filler_seed(self):
        """An unseeded request samples with its own filler seed in every seeded
        step, wherever its row is, and unseeded once no seeded row is left."""
        pool = _make_pool()
        pool.write(
            [
                _req(1, seed=123, top_k=50),
                _req(2, filler_seed=456),
                _req(3, filler_seed=789),
            ]
        )

        self.assertEqual(_gather(pool, [1, 2]).sampling_seeds.tolist(), [123, 456])
        self.assertEqual(
            _gather(pool, [3, 2, 1]).sampling_seeds.tolist(), [789, 456, 123]
        )
        self.assertIsNone(_gather(pool, [3, 2]).sampling_seeds)

    def test_every_int64_seed_reads_back_exactly(self):
        """Seeds are kept as two int32 halves; the gather rebuilds the int64."""
        seeds = [-(2**63), -1, 0, 2**31, 2**63 - 1]
        pool = _make_pool()
        pool.write([_req(i, seed=seed, top_k=50) for i, seed in enumerate(seeds)])

        rows = _gather(pool, list(range(len(seeds))))

        self.assertEqual(rows.sampling_seeds.dtype, torch.int64)
        self.assertEqual(rows.sampling_seeds.tolist(), seeds)


class TestPenaltyIndices(_PoolTestCase):
    def test_penalty_rows_take_the_rows_with_an_index(self):
        """The gather gives PenaltyRows the penalized rows in batch order and
        their indices, from the gathered field alone."""
        pool = _make_pool()
        pool.penalty_state_pool = SimpleNamespace(kinds=[1, 0, 0, 4])
        pool.write(
            [_req(1), _req(2, penalty_index=3), _req(4), _req(5, penalty_index=0)]
        )

        step = _gather(pool, [1, 2, 4, 5]).penalties

        self.assertEqual(step.batch_size, 4)
        self.assertEqual(step.rows.tolist(), [1, 3])
        self.assertEqual(step.penalty_indices.tolist(), [3, 0])
        self.assertEqual(step.penalty_indices.dtype, torch.int64)
        self.assertEqual(step.kinds, 5)
        self.assertIsNone(_gather(pool, [1, 4]).penalties)


class TestSlotLifecycle(_PoolTestCase):
    def test_readmission_after_retraction_keeps_the_penalty_index(self):
        """A retraction frees the slot and keeps the penalty index; the
        re-admission writes both to the request's new slot."""
        pool = _make_pool()
        req = _req(1, seed=7, top_k=20, penalty_index=2)
        pool.write([req])
        req.kv.req_pool_idx = 6
        pool.write([req])
        pool.penalty_state_pool = SimpleNamespace(kinds=[0, 0, 1])

        rows = _gather(pool, [6])

        self.assertEqual(rows.penalties.penalty_indices.tolist(), [2])
        self.assertEqual(rows.sampling_seeds.tolist(), [7])
        self.assertEqual(rows.top_ks.tolist(), [20])

    def test_reused_slot_reads_only_the_new_request(self):
        """A finished request leaves its entry behind; the next admission to the
        slot overwrites every field, host copies included."""
        self.exec_ns = _exec(watermark_algorithm="synthid")
        pool = _make_pool()
        pool.write([_req(3, seed=5, top_k=50, penalty_index=1)])
        pool.write([_req(3, top_k=1, filler_seed=11)])
        pool.penalty_state_pool = SimpleNamespace(kinds=[0, 1])

        rows = _gather(pool, [3])

        self.assertIsNone(rows.penalties)
        self.assertIsNone(rows.sampling_seeds)
        self.assertIsNone(rows.watermark)
        self.assertEqual(pool.table.values[pool.table.PENALTY_INDEX, 3].item(), -1)
        self.assertEqual(pool.table.values[pool.table.WATERMARK, 3].item(), 0)


BIAS_VOCAB_SIZE = 16


def _applied_bias(rows: SamplingRows) -> torch.Tensor:
    """The gathered logit_bias added to zero logits, one row per batch row."""
    logits = torch.zeros(len(rows.top_ks), BIAS_VOCAB_SIZE)
    apply_logit_bias(logits, SimpleNamespace(logit_bias=rows.logit_bias))
    return logits


def _dense(*row_biases) -> torch.Tensor:
    expected = torch.zeros(len(row_biases), BIAS_VOCAB_SIZE)
    for row, bias in enumerate(row_biases):
        for token_id, value in bias.items():
            expected[row, int(token_id)] = value
    return expected


class TestLogitBias(_PoolTestCase):
    def test_gather_reads_each_rows_entries_in_batch_order(self):
        pool = _make_pool()
        a, c = {"1": 2.0, "15": -1.5}, {"0": -100.0, "7": 0.25, "8": 3.0}
        pool.write([_req(5, logit_bias=a), _req(2), _req(4, logit_bias=c)])

        rows = _gather(pool, [4, 2, 5])

        self.assertTrue(torch.equal(_applied_bias(rows), _dense(c, {}, a)))

    def test_compaction_keeps_every_live_run(self):
        """Admissions of one to three requests past the store's capacity compact
        and grow it; every slot still reads its latest request's entries."""
        pool = _make_pool()
        generator = torch.Generator().manual_seed(0)
        latest = [{} for _ in range(NUM_ROWS)]
        for _ in range(40):
            num_reqs = int(torch.randint(1, 4, (1,), generator=generator))
            admitted = (1 + torch.randperm(NUM_ROWS - 1, generator=generator))[
                :num_reqs
            ]
            for slot in admitted.tolist():
                num_entries = int(
                    torch.randint(0, BIAS_VOCAB_SIZE, (1,), generator=generator)
                )
                token_ids = torch.randperm(BIAS_VOCAB_SIZE, generator=generator)[
                    :num_entries
                ]
                values = torch.randn(num_entries, generator=generator)
                latest[slot] = dict(zip(map(str, token_ids.tolist()), values.tolist()))
            pool.write([_req(s, logit_bias=latest[s]) for s in admitted.tolist()])

            slots = list(range(1, NUM_ROWS))
            rows = _gather(pool, slots)
            self.assertTrue(
                torch.equal(_applied_bias(rows), _dense(*(latest[s] for s in slots)))
            )
        # Compaction drops rewritten runs, so the buffer stays within twice the
        # largest live total.
        self.assertLessEqual(
            pool.logit_bias_store.buffer.shape[1], 2 * BIAS_VOCAB_SIZE * NUM_ROWS
        )


class TestWatermarkFields(_PoolTestCase):
    def test_gumbel_rows_read_back_each_request_value(self):
        """Keys (negative ones included) are rebuilt exactly from two int32
        halves; a greedy or disabled row is no candidate."""
        self.exec_ns = _exec(watermark_algorithm="gumbel")
        disabled = SimpleNamespace(enabled=False, key=None, context_window=None)
        own_key = SimpleNamespace(enabled=True, key="0x1234", context_window=2)
        pool = _make_pool()
        pool.write(
            [
                _req(1, top_k=50),
                _req(2, top_k=50, watermark=own_key),
                _req(3, top_k=1),
                _req(4, top_k=50, watermark=disabled),
            ]
        )

        rows = _gather(pool, [4, 3, 2, 1]).watermark

        self.assertIsInstance(rows, gumbel_adapter.GumbelRows)
        default_key = 0xFEDCBA9876543210 - (1 << 64)
        self.assertEqual(rows.keys.dtype, torch.int64)
        self.assertEqual(rows.keys.tolist(), [0, default_key, 0x1234, default_key])
        self.assertEqual(rows.context_windows.dtype, torch.int32)
        self.assertEqual(rows.context_windows.tolist(), [4, 4, 2, 4])
        self.assertEqual(rows.enabled.dtype, torch.bool)
        self.assertEqual(rows.enabled.tolist(), [False, True, True, True])
        self.assertEqual(rows.candidates_host, [False, False, True, True])

        self.assertIsNone(_gather(pool, [4, 3]).watermark)


class _SplitTestTensor(torch.Tensor):
    __new__ = staticmethod(lambda cls, x: torch.Tensor._make_subclass(cls, x, False))
    is_cuda = property(lambda self: True)

    def long(self, *a, **kw):
        raise AssertionError("u_idx.long() must not run")

    def index_select(self, *a, **kw):
        if self.ndim == 1:
            raise AssertionError("min_ps.index_select() must not run")
        return super().index_select(*a, **kw)


class TestMixedSeededSplit(_PoolTestCase):
    def test_pack_gate_and_gather(self):
        ns, i32, i64 = SimpleNamespace, torch.int32, torch.int64
        # CPU pools short-circuit before reading get_exec().kernel or get_parallel().
        self.assertFalse(_can_pack_mixed_seeded(torch.device("cpu")))
        for cuda, hip, backend, tp, want in (
            (True, False, "flashinfer", 1, True),
            (False, False, "flashinfer", 1, False),
            (True, True, "flashinfer", 1, False),
            (True, False, "pytorch", 1, False),
            (True, False, "flashinfer", 2, False),
        ):
            self.exec_ns.kernel = ns(sampling_backend=backend)
            with patch.multiple(
                POOL,
                is_cuda=lambda c=cuda: c,
                is_hip=lambda h=hip: h,
                get_parallel=lambda t=tp: ns(tp_size=t),
            ):
                self.assertEqual(_can_pack_mixed_seeded(torch.device("cuda")), want)
        pool = _make_pool()
        pool.write(
            [
                _req(1, seed=7, top_k=50),
                _req(2, top_k=50),
                _req(3, seed=9, top_k=50),
                _req(4, top_k=1),
                _req(5, top_k=50, min_p=0.05),
                _req(6, seed=8),
                _req(7),
            ]
        )
        h2d, f_idx = Mock(side_effect=lambda t, d: t.to(d)), SamplingRows._fields[-3:]
        with patch.multiple(
            POOL, _can_pack_mixed_seeded=lambda _: True, async_h2d_tensor=h2d
        ):
            r = _gather(pool, [2, 1, 2, 2])  # S=1/4
            ts = [getattr(r, f) for f in f_idx]
            self.assertEqual(h2d.call_count, 1)
            self.assertEqual([x.tolist() for x in ts], [[1], [0, 2, 3], [0, 2, 3]])
            self.assertEqual([x.dtype for x in ts], [i64, i32, i64])
            self.assertIs(r.for_another_launch().unseeded_row_indices_i64, ts[2])
            h = _gather(pool, [2, 1, 2, 3])  # boundary 2*S == B
            self.assertEqual(
                [getattr(h, f).tolist() for f in f_idx], [[1, 3], [0, 2], [0, 2]]
            )
        for slots, gate, det in (
            ([1, 1, 1, 2], True, False),  # majority
            ([1, 1], True, False),  # all seeded
            ([1, 2, 4], True, False),  # any_greedy
            ([1, 2, 5], True, False),  # need_min_p
            ([6, 7], True, False),  # no top_k/top_p
            ([1, 2], True, True),  # deterministic
            ([1, 2], False, False),  # gate disabled
        ):
            self.exec_ns = _exec(deterministic=det)
            h2d.reset_mock()
            with patch.multiple(
                POOL, _can_pack_mixed_seeded=lambda _, g=gate: g, async_h2d_tensor=h2d
            ):
                r = _gather(pool, slots)
            h2d.assert_not_called()
            self.assertEqual([getattr(r, f) for f in f_idx], [None, None, None])

    def test_sampler_split_short_circuit_and_fallbacks(self):
        t, ns, i32, i64 = torch.tensor, SimpleNamespace, torch.int32, torch.int64
        probs = _SplitTestTensor(torch.softmax(torch.randn(6, 16), dim=-1))
        pos, z6 = torch.arange(6, dtype=i64), torch.zeros(6, dtype=i32)
        u32 = _SplitTestTensor(t([0, 2, 3, 5], dtype=i32))
        base = SamplingBatchInfo(
            vocab_size=16,
            device="cpu",
            top_ps=torch.full((6,), 0.9),
            top_ks=torch.full((6,), 8, dtype=i32),
            min_ps=_SplitTestTensor(torch.zeros(6)),
            sampling_seeds=torch.arange(6, dtype=i64),
            seeded_row_indices=t([1, 4], dtype=i64),
            unseeded_row_indices=u32,
            unseeded_row_indices_i64=t([0, 2, 3, 5], dtype=i64),
            facts=SamplingFacts(need_top_k=True, need_top_p=True, max_top_k=8),
        )
        self.enterContext(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
        )

        def _env(backend="flashinfer", tp=1, fi=None, pt=None):
            ex = ns(kernel=ns(sampling_backend=backend))
            kw = {"top_k_top_p_sampling_from_probs": fi} if fi else {}
            if pt:
                kw["top_k_top_p_min_p_sampling_from_probs_torch"] = pt
            return patch.multiple(
                sampler_module,
                get_exec=lambda: ex,
                get_parallel=lambda: ns(tp_size=tp),
                is_cuda=lambda: True,
                _is_hip=False,
                create=True,
                **kw,
            )

        # Unseeded Sampler.__new__(Sampler) short-circuits before enable_deterministic.
        Sampler = sampler_module.Sampler
        with _env(fi=lambda *a, **kw: z6):
            toks, cap = Sampler.__new__(Sampler)._sample_from_probs(
                probs, dataclasses.replace(base, sampling_seeds=None), pos, False
            )
        self.assertEqual((toks.shape, cap), ((6,), None))
        # Unmocked torch sampler accepts min_ps=None when need_min_p=False.
        out = sampler_module.top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(), base.top_ks, base.top_ps, None, False, None, pos, max_top_k=8
        )
        self.assertEqual((out.shape, out.dtype), ((6,), i32))
        # Split path skips min_ps.index_select and u_idx.long() and scatters cleanly.
        sampler = Sampler.__new__(Sampler)
        sampler.enable_deterministic = False
        s_mock = Mock(return_value=t([101, 104], dtype=i32))
        fi_mock = Mock(return_value=t([200, 202, 203, 205], dtype=i32))
        with _env(pt=s_mock, fi=fi_mock):
            toks, cap = sampler._sample_from_probs(probs, base, pos, False)
        sa, fk = s_mock.call_args.args, fi_mock.call_args.kwargs
        self.assertEqual((cap, sa[0].shape[0], sa[3], sa[4]), (None, 2, None, False))
        self.assertEqual(
            (fk["indices"] is u32, fk["filter_apply_order"]), (True, "joint")
        )
        self.assertIsInstance(fk["generator"], torch.Generator)
        self.assertEqual(toks.tolist(), [200, 101, 202, 203, 104, 205])
        # Fallbacks: pytorch, TP2, min_p, deterministic, missing i64.
        min_p = SamplingFacts(need_top_k=True, need_min_p=True)
        no_fi = Mock(side_effect=AssertionError("split ran"))
        for backend, tp, det, kw in (
            ("pytorch", 1, False, {}),
            ("flashinfer", 2, False, {}),
            ("flashinfer", 1, False, {"facts": min_p}),
            ("flashinfer", 1, True, {}),
            ("flashinfer", 1, False, {"unseeded_row_indices_i64": None}),
        ):
            sampler.enable_deterministic = det
            mt = Mock(return_value=z6)
            with _env(backend, tp, pt=mt, fi=no_fi):
                sampler._sample_from_probs(
                    probs,
                    dataclasses.replace(base, min_ps=torch.zeros(6), **kw),
                    pos,
                    False,
                )
            self.assertEqual((mt.call_count, mt.call_args.args[0].shape[0]), (1, 6))


if __name__ == "__main__":
    unittest.main()
