"""The load-time chunked-prefix gate must land on the published config bag.

Regression: the gate wrote the ServerArgs instance while every attention
backend reads ``get_schedule().disable_chunked_prefix_cache`` — the bag never
saw the flip, so an unsupported backend kept chunked prefix enabled.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=7, stage="nightly", runner_config="cpu-intel-ut")

import unittest

from sglang.srt.model_executor.model_runner_components.misc_utils import (
    maybe_disable_chunked_prefix_cache,
)
from sglang.srt.runtime_context import get_context, get_schedule, get_server_args
from sglang.test.test_utils import CustomTestCase


class TestChunkedPrefixCacheGate(CustomTestCase):
    def _seed(self, **fields):
        override = get_context().override_server_args(**fields)
        override.install()
        self.addCleanup(override.restore)

    def test_unsupported_backend_disables_on_the_bag(self):
        self._seed(attention_backend="triton")
        maybe_disable_chunked_prefix_cache(use_mla_backend=True, is_draft_worker=False)
        self.assertTrue(get_schedule().disable_chunked_prefix_cache)
        self.assertFalse(get_server_args().disable_chunked_prefix_cache)

    def test_draft_worker_never_writes(self):
        self._seed(attention_backend="triton")
        maybe_disable_chunked_prefix_cache(use_mla_backend=False, is_draft_worker=True)
        self.assertFalse(get_schedule().disable_chunked_prefix_cache)

    def test_republish_discards_the_gate_so_it_must_run_after_publish(self):
        # Pins the ordering contract in ModelRunner.__init__: publishing
        # rebuilds the bags from the pristine instance, so the gate runs after
        # the target-worker publish.
        self._seed(attention_backend="triton")
        sa = get_server_args()
        maybe_disable_chunked_prefix_cache(use_mla_backend=True, is_draft_worker=False)
        self.assertTrue(get_schedule().disable_chunked_prefix_cache)
        get_context().set_server_args(sa)  # what a later republish would do
        self.assertFalse(get_schedule().disable_chunked_prefix_cache)

    def test_paged_canary_preserves_cached_mla_dispatch(self):
        from types import SimpleNamespace

        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_common.attention_backend_handler import (
            handle_attention_fa3,
            handle_attention_fa4,
        )
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import (
            AttnForwardMethod,
        )

        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens_cpu=[8192],
            seq_lens_cpu=[8193],
            attn_cp_metadata=None,
        )
        for name, dispatch, capacity, expected in (
            ("fa3", handle_attention_fa3, 8193, AttnForwardMethod.MHA_ONE_SHOT),
            ("fa3", handle_attention_fa3, 8192, AttnForwardMethod.MHA_CHUNKED_KV),
            ("fa4", handle_attention_fa4, 8193, AttnForwardMethod.MHA_CHUNKED_KV),
        ):
            batch.get_max_chunk_capacity = lambda cap=capacity: cap
            for mode in ("none", "log", "raise"):
                with (
                    self.subTest(backend=name, capacity=capacity, mode=mode),
                    get_context().override_server_args(
                        prefill_attention_backend=name,
                        decode_attention_backend="flashmla",
                        page_size=64,
                        kv_canary=mode,
                    ),
                ):
                    maybe_disable_chunked_prefix_cache(
                        use_mla_backend=True, is_draft_worker=False
                    )
                    self.assertFalse(get_schedule().disable_chunked_prefix_cache)
                    attn = SimpleNamespace(
                        chunked_prefix_cache_threshold=1,
                        disable_chunked_prefix_cache=get_schedule().disable_chunked_prefix_cache,
                    )
                    self.assertEqual(dispatch(attn, batch), expected)

    def test_the_gate_survives_a_draft_build(self):
        # The draft build no longer publishes a config of its own, so the gate
        # the target resolved stays in the bags for the rest of the process.
        self._seed(attention_backend="triton")
        maybe_disable_chunked_prefix_cache(use_mla_backend=True, is_draft_worker=False)
        self.assertTrue(get_schedule().disable_chunked_prefix_cache)

        maybe_disable_chunked_prefix_cache(use_mla_backend=False, is_draft_worker=True)
        self.assertTrue(get_schedule().disable_chunked_prefix_cache)


if __name__ == "__main__":
    unittest.main()
