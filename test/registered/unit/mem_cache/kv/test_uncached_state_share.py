"""A unified pool without a radix cache sizes state for the requests it
runs, within the state share of the arena: the rest is FULL's. The state
share does not cap running requests: they are sized as for a plan without
state."""

import unittest

import msgspec
import torch
from test_declared_parts import _build

from sglang.srt.mem_cache.kv.decl import MHAGeometry, StateGeometry, kv_layer_decls
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestUncachedStateShare(CustomTestCase):
    def test_estimated_concurrency_without_a_radix_cache_leaves_full_its_share(self):
        """REGRESSION: without a radix cache the state target was the slots
        of the estimated concurrency, so sizing grew state until FULL held
        only twice the running requests: a decode node booted 539 requests on
        1815 FULL tokens and refused every longer prompt."""
        _, plan, _ = _build(state=True)
        state_bytes = plan.sub_pool("mamba").spec.entry_bytes()
        owner_bytes = plan.owner().spec.entry_bytes()
        inp = KVSizingInputs(
            budget_bytes=4096 * state_bytes,
            context_len=16,
            req_to_token_row_width=16,
            radix_cache=False,
            state_share=0.5,
            alignment=1,
        )
        sized = size_plan(plan, inp)
        state = sized.units("mamba") * state_bytes
        self.assertGreater(sized.max_running_requests, 0)
        self.assertLessEqual(state, sized.total_bytes * 0.5)
        # FULL takes the rest of the arena.
        self.assertGreater(
            sized.full_tokens * owner_bytes, (sized.total_bytes - state) * 0.9
        )
        # A concurrency the user asks for still gets its slots.
        asked = size_plan(plan, msgspec.structs.replace(inp, max_running_requests=8))
        self.assertGreaterEqual(asked.units("mamba"), 8)


class TestRunningCapWithoutStateShare(CustomTestCase):
    def test_state_does_not_lower_the_running_cap(self):
        """REGRESSION: the running cap was the state share's slots over the
        slots a request takes, so a hybrid model ran far fewer requests than
        a plan without state on the same budget."""
        _, stateless, _ = _build(state=False)
        _, stateful, _ = _build(state=True)
        state_bytes = stateful.sub_pool("mamba").spec.entry_bytes()
        for radix_cache in (True, False):
            with self.subTest(radix_cache=radix_cache):
                inp = KVSizingInputs(
                    budget_bytes=4096 * state_bytes,
                    context_len=16,
                    req_to_token_row_width=16,
                    radix_cache=radix_cache,
                    state_share=0.9 / 1.9,
                    alignment=1,
                )
                without = size_plan(stateless, inp)
                sized = size_plan(stateful, inp)
                self.assertEqual(
                    sized.max_running_requests, without.max_running_requests
                )
                # The share still sets the state target, below what the
                # running requests could take at once.
                self.assertLess(sized.units("mamba"), sized.max_running_requests)
                self.assertLessEqual(
                    sized.units("mamba") * state_bytes, sized.total_bytes * 0.9 / 1.9
                )

    def test_verify_scratch_keeps_a_full_context_prompt(self):
        """Verify scratch is priced per running request; raising concurrency
        must not shrink FULL, the longest prompt served, below the context."""
        plan = plan_kv_storage(
            kv_layer_decls(
                full_layer_ids=(0,),
                full_geometry=MHAGeometry(
                    head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
                ),
                state_layer_ids=(1,),
                state_geometry=StateGeometry(
                    conv_state_shapes=((1,),),
                    conv_dtype=torch.float32,
                    temporal_state_shape=(1024, 1024),
                    temporal_dtype=torch.float32,
                ),
            ),
            page_size=4,
            speculative_num_draft_tokens=4,
        )
        context_len = 4 << 20
        inp = KVSizingInputs(
            budget_bytes=512 * 1024 * 1024,
            context_len=context_len,
            req_to_token_row_width=1024,
            max_running_requests=48,
            state_share=0.9 / 1.9,
            alignment=4096,
        )
        sized = size_plan(plan, inp)
        self.assertGreaterEqual(sized.max_running_requests, 1)
        self.assertGreaterEqual(sized.full_tokens, context_len)
        # One more request would cost FULL a whole-context prompt.
        more = size_plan(
            plan,
            msgspec.structs.replace(
                inp,
                max_running_requests=sized.max_running_requests + 1,
                context_len=None,
            ),
        )
        self.assertGreater(more.max_running_requests, sized.max_running_requests)
        self.assertLess(more.full_tokens, context_len)


if __name__ == "__main__":
    unittest.main()
