import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from sglang.srt.environ import envs
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.allocation_sizing import decode_alloc_targets
from sglang.srt.mem_cache.decode_prealloc import DecodeLoad, DecodePreallocator
from sglang.srt.mem_cache.kv.alloc.demand import window_retire_to
from sglang.srt.mem_cache.kv.storage import window_tail_len
from sglang.srt.runtime_context import get_context
from sglang.srt.utils import ceil_align
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

WINDOW = 2047
# In pages of 128 rows: what an arriving long request holds of the window, and
# the most it holds once it decodes.
TAIL, CEILING = 17 * 128, 18 * 128
# What a short request, prompt 100 and 16 new tokens, can reach with the
# speculative step's allocation ahead: it holds one page and never needs a third.
SHORT = 2 * 128


@contextmanager
def _decode_server(backup, page_size=128, draft_tokens=8, algorithm="EAGLE"):
    speculative = {}
    if draft_tokens:
        speculative = dict(
            speculative_algorithm=algorithm,
            speculative_num_steps=draft_tokens - 1,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=draft_tokens,
        )
    with (
        envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
        get_context().override_server_args(
            **speculative,
            page_size=page_size,
            disable_radix_cache=True,
            disaggregation_mode="decode",
            disaggregation_decode_retraction_backup=backup,
        ),
    ):
        yield


class _Decode:
    """A decode preallocator over a window pool of ``pool`` rows."""

    def __init__(
        self,
        pool,
        max_running,
        failed_transfers=0,
        taking=0,
        page_size=128,
        shares_prefixes=False,
    ):
        self.held, self.requests = failed_transfers * TAIL, []
        self.max_running, self.failed_transfers = max_running, failed_transfers
        # Takes of this pass, counted before they are listed.
        self.taking = taking
        self.memory = DecodePreallocator(
            None,
            SimpleNamespace(
                page_size=page_size,
                request_allocators=(),
                pools_share_memory=False,
                get_kvcache=lambda: None,
                window_pool_names=lambda: ("swa",),
                window_capacity_and_available=lambda name: (pool, pool - self.held),
                full_available_size=lambda: 1 << 30,
            ),
            512,
            bind_window_tails=True,
            tree_cache=SimpleNamespace(
                window_evictable_size=lambda name: 0,
                supports_prefix_sharing=lambda: shares_prefixes,
            ),
        )
        self.memory.storage = lambda: SimpleNamespace(
            retained_window_lengths=lambda: {"swa": WINDOW},
            window_tails=lambda seq_len, keep_insert_boundary: {
                "swa": window_tail_len(
                    seq_len, WINDOW, page_size, keep_insert_boundary=False
                )
            },
        )

    def _request(self, prompt_tokens, max_new_tokens):
        return SimpleNamespace(
            origin_input_ids=range(prompt_tokens),
            output_ids=[],
            sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
            kv=SimpleNamespace(req_pool_idx=None),
        )

    def admits(self, prompt_tokens=10_000, max_new_tokens=4096):
        req = self._request(prompt_tokens, max_new_tokens)
        load = DecodeLoad(
            active=len(self.requests) + self.taking,
            prebuilt=0,
            max_running=self.max_running,
            unreleased=self.failed_transfers,
            held=self.requests,
            running=(),
            retracted=(),
            credit=None,
            restore_tokens=0,
        )
        demand = self.memory.demand(req, 0, reserved=True)
        budget = self.memory.budget(load, clip=4096)
        return demand.window_tokens["swa"] <= budget.window_tokens["swa"]

    def admit_requests(self, prompt_tokens=10_000, max_new_tokens=4096, limit=None):
        """Admit until one waits, or ``limit`` of them; return how many."""
        admitted = 0
        while admitted != limit and self.admits(prompt_tokens, max_new_tokens):
            tail = self.memory.window_tails(prompt_tokens)["swa"]
            self.held += ceil_align(tail, self.memory.allocator.page_size)
            self.requests.append(self._request(prompt_tokens, max_new_tokens))
            admitted += 1
        return admitted


class TestDecodeWindowAdmissionWithoutBackup(unittest.TestCase):
    def test_admission_holds_back_every_window_where_a_retraction_aborts(self):
        pool = 40 * TAIL
        for backup, max_running, failed_transfers, admitted in (
            # Every admitted request can reach its ceiling.
            ("none", 64, 0, pool // CEILING),
            # Only max_running decode at once; the others keep their tail.
            ("none", 10, 0, 10 + (pool - 10 * CEILING) // TAIL),
            # A failed transfer keeps its tail until its release, in no queue.
            ("none", 64, 3, (pool - 3 * TAIL) // CEILING),
            # A retraction resumes: admission fills the pool.
            ("host_pool", 64, 0, 40),
        ):
            case = dict(backup=backup, running=max_running, failed=failed_transfers)
            with self.subTest(**case), _decode_server(backup):
                decode = _Decode(pool, max_running, failed_transfers)
                self.assertEqual(decode.admit_requests(), admitted)
                if backup == "none":
                    # A short request is priced by its own length, not the ceiling.
                    self.assertTrue(decode.admits(100, 16))

    def test_admission_does_not_wait_for_rows_that_cannot_come(self):
        with _decode_server("none"):
            # An empty pool below one ceiling still runs a request on its own.
            self.assertTrue(_Decode(TAIL, 64).admits())
            # A cache that shares prefixes locks more than the ceiling: unchanged.
            decode = _Decode(40 * TAIL, 64, shares_prefixes=True)
            self.assertEqual(decode.admit_requests(), 40)

    def test_admission_charges_each_held_request_what_it_can_reach(self):
        pool = 40 * TAIL
        with _decode_server("none"):
            # Short requests are charged what they can reach, decoding or not.
            decode = _Decode(pool, 64)
            self.assertEqual(decode.admit_requests(100, 16, limit=64), 64)
            # The long requests behind them still grow to the ceiling.
            self.assertEqual(decode.admit_requests(), (pool - 64 * SHORT) // CEILING)
            # Beyond max_running a short request keeps its page, not a long tail.
            decode = _Decode(4 * TAIL, 2)
            self.assertEqual(decode.admit_requests(100, 16), 4 * TAIL // SHORT)
            # A take of this pass, counted before it is listed, grows to the ceiling.
            decode = _Decode(pool, 64, taking=1)
            self.assertEqual(decode.admit_requests(100, 16), (pool - CEILING) // SHORT)

    def test_headroom_pages_a_speculative_step_may_take_are_charged(self):
        # DFlash extends a decoding request past its need by the headroom pages
        # on a step that allocates anyway, whatever its length. The ceiling
        # counts them; so must a held request's reach, or admission
        # under-reserves for it where a retraction aborts.
        pool, headroom = 40 * TAIL, 2 * 128
        with (
            envs.SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES.override(2),
            _decode_server("none", algorithm="DFLASH"),
        ):
            decode = _Decode(pool, 64)
            memory = decode.memory
            self.assertEqual(
                memory._decode_window_ceilings()["swa"], CEILING + headroom
            )
            self.assertEqual(
                memory._window_reach(decode._request(100, 16)), SHORT + headroom
            )
            self.assertEqual(decode.admit_requests(100, 16, limit=64), 64)
            self.assertEqual(
                decode.admit_requests(),
                (pool - 64 * (SHORT + headroom)) // (CEILING + headroom),
            )

    def test_the_ceiling_covers_what_the_capacity_check_counts(self):
        # The check precedes the step's retirement, so it counts more rows than a
        # retirement leaves. Replay one decode whose every draft is accepted.
        for page, draft_tokens in ((128, 0), (16, 8)):
            with (
                self.subTest(page=page, draft_tokens=draft_tokens),
                _decode_server("none", page, draft_tokens),
            ):
                memory = _Decode(1 << 20, 64, page_size=page).memory
                prompt, step = 3 * WINDOW, draft_tokens or 1
                kv = ReqKvInfo(req_pool_idx=0)
                kv.set_row_len(prompt)
                req = SimpleNamespace(seqlen=prompt + 1, kv=kv)
                cursor = prompt - memory.window_tails(prompt)["swa"]
                counted, in_flight = 0, 0
                for _ in range(2 * WINDOW // step):
                    _, (target,), _ = decode_alloc_targets([req], page_size=page)
                    counted = max(counted, ceil_align(target, page) - cursor)
                    if req.seqlen - 1 - WINDOW >= cursor + 128:
                        cursor = window_retire_to(
                            cursor,
                            req.seqlen - 1,
                            window=WINDOW,
                            page_size=page,
                            shares_prefixes=False,
                        )
                    kv.allocate_spec_decode(target)
                    # Under overlap a step's tokens land after the next prepare; a
                    # plain step commits its one row as it launches.
                    kv.commit_decode(in_flight if draft_tokens else 1)
                    req.seqlen += in_flight
                    in_flight = step
                self.assertLessEqual(counted, memory._decode_window_ceilings()["swa"])


if __name__ == "__main__":
    unittest.main()
