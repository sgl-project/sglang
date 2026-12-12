"""Window retirement must keep the SWA window behind the replay-trimmed match.

Matching drops the decoder-replay tail before page alignment, so a match can
end a page below the window the default retention keeps. Freeing that window
makes the first repeat fall back to an older checkpoint despite a Full-KV hit.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.mem_cache.kv.advance import retire_window_rows
from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def retire(
    length,
    window=128,
    page=256,
    replay=128,
    sharing=True,
    retain_floor=None,
    previous=0,
):
    """Retire a request at ``length - 1`` and return its new window cursor."""
    kv = SimpleNamespace(
        holds_kv=True,
        cache_protected_len=0,
        req_pool_idx=0,
        evicted=previous,
        window_dead_lo=lambda _: 0,
        get_evicted_seqlen=lambda _: previous,
    )
    kv.set_evicted_seqlen = lambda _, value: setattr(kv, "evicted", value)
    table = Mock()
    table.__getitem__ = Mock(return_value=object())
    retire_window_rows(
        SimpleNamespace(kv=kv),
        length - 1,
        window_sub_pool="swa",
        sliding_window_size=window,
        page_size=page,
        req_to_token_pool=SimpleNamespace(req_to_token=table),
        token_to_kv_pool_allocator=SimpleNamespace(),
        supports_prefix_sharing=sharing,
        retain_floor=retain_floor,
        free_segment=Mock(),
        reprefill_tail_tokens=replay,
    )
    return kv.evicted


class TestReplayRetention(unittest.TestCase):
    def test_all_page_alignments(self):
        for page, window, replay in ((256, 128, 128), (64, 128, 128), (16, 8, 8)):
            lengths = [64 * page + 2 * window + r for r in range(page)]
            if page == 256:
                # Lengths that hit the fallback on a real model.
                lengths += [32576, 32448, 269913, 1029986]
            for length in lengths:
                remainder = length % page
                with self.subTest(page=page, window=window, remainder=remainder):
                    boundary = (length - replay) // page * page
                    self.assertLessEqual(
                        retire(length, window, page, replay), boundary - window
                    )

    def test_no_replay_keeps_existing_policy(self):
        for length in range(32000, 32512):
            self.assertEqual(retire(length, replay=0), (length - 1 - 256) // 256 * 256)

    def test_retains_at_most_one_extra_page(self):
        for length in range(32000, 32512):
            extra = retire(length, replay=0) - retire(length)
            self.assertGreaterEqual(extra, 0)
            self.assertLessEqual(extra, 256)

    def test_no_prefix_sharing_ignores_replay(self):
        for replay in (0, 128):
            self.assertEqual(retire(32576, replay=replay, sharing=False), 32256)

    def test_floor_and_cursor_still_apply(self):
        self.assertEqual(retire(32576, retain_floor=30000), 29952)
        # Freed rows stay freed.
        self.assertEqual(retire(32576, previous=32256), 32256)

    def test_cp_sharded_aligns_replay_boundary_to_window_page_size(self):
        # page_size=64, cp_size=4 -> window_page_size=256; for length=1279,
        # logical match ends at 1024 and [768, 1024) must stay retained.
        with (
            patch("sglang.srt.layers.cp.base.is_cp_sharded_padded", return_value=True),
            patch(
                "sglang.srt.layers.cp.utils.get_cp_strategy",
                return_value=SimpleNamespace(cp_size=4),
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_cp_sharded_padded_cache_indices",
                side_effect=lambda x: x,
            ),
        ):
            self.assertEqual(retire(1279, window=64, page=64, replay=128), 768)

    def test_window_reprefill_tail_tokens_gated_on_prefix_sharing(self):
        cache = object.__new__(UnifiedRadixCache)
        cache.supports_prefix_sharing = lambda: False
        cache.decoder_swa_bounded_replay = True
        cache.window_slots = lambda: (0,)
        cache.components = {0: SimpleNamespace(sliding_window_size=128)}
        cache.session = SimpleNamespace(will_lend_record=lambda req: False)
        self.assertEqual(cache.window_reprefill_tail_tokens(), 0)
        cache.supports_prefix_sharing = lambda: True
        self.assertEqual(cache.window_reprefill_tail_tokens(), 128)


class TestComponentPassesReplayTail(unittest.TestCase):
    """SWAComponent's retirement calls must hand the replay tail to the storage."""

    def make(self, replay):
        component = object.__new__(SWAComponent)
        cache = Mock()
        cache.window_reprefill_tail_tokens.return_value = replay
        cache.page_size = cache.token_to_kv_pool_allocator.page_size = 64
        component.cache = cache
        component.sliding_window_size = 128
        component._window_sub_pool = "swa"
        return component, cache.kv_storage.return_value.advance

    def test_free_out_of_window_slots(self):
        for replay in (0, 128):
            component, advance = self.make(replay)
            req = Mock()
            component.free_out_of_window_slots(req, 32575, Mock())
            advance.assert_called_once()
            self.assertEqual(advance.call_args.args, (req, 32575))
            self.assertEqual(advance.call_args.kwargs["reprefill_tail_tokens"], replay)
            component.cache.window_reprefill_tail_tokens.assert_called_with(req)


if __name__ == "__main__":
    unittest.main()
