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


def _plan_128k(*, state, draft_tokens=None):
    """One FULL layer of 128 KiB a token, page 1, and with ``state`` one 4 MiB
    state layer; ``draft_tokens`` adds per-request verify scratch."""
    full = MHAGeometry(
        head_num=32, head_dim=1024, v_head_dim=1024, kv_cache_dtype=torch.bfloat16
    )
    state_kw = {}
    if state:
        state_kw = dict(
            state_layer_ids=(1,),
            state_geometry=StateGeometry(
                conv_state_shapes=((1,),),
                conv_dtype=torch.float32,
                temporal_state_shape=(1024, 1024),
                temporal_dtype=torch.float32,
            ),
        )
    return plan_kv_storage(
        kv_layer_decls(full_layer_ids=(0,), full_geometry=full, **state_kw),
        page_size=1,
        speculative_num_draft_tokens=draft_tokens,
    )


def _inputs_128k(budget_bytes, **over):
    kw = dict(
        budget_bytes=budget_bytes,
        context_len=131072,
        req_to_token_row_width=131072,
        state_share=0.1,
        alignment=4096,
    )
    kw.update(over)
    return KVSizingInputs(**kw)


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
        """Verify scratch is priced per running request; an estimated
        concurrency must not shrink FULL, the longest prompt served, below the
        context. An explicit running limit is served as asked."""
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
            state_share=0.9 / 1.9,
            alignment=4096,
        )
        sized = size_plan(plan, inp)
        self.assertGreater(sized.max_running_requests, 1)
        self.assertGreaterEqual(sized.full_tokens, context_len)
        # One more request would cost FULL a whole-context prompt; asked for
        # explicitly, it is served.
        more = size_plan(
            plan,
            msgspec.structs.replace(
                inp, max_running_requests=sized.max_running_requests + 1
            ),
        )
        self.assertEqual(more.max_running_requests, sized.max_running_requests + 1)
        self.assertLess(more.full_tokens, context_len)

    def test_context_longer_than_full_keeps_the_running_cap(self):
        """REGRESSION: a FULL floor at what one request gets collapsed
        concurrency to 1 whenever the arena could not hold a whole context:
        each request's request-table row takes FULL bytes, so no batch above
        one kept FULL at its one-request size."""
        for state in (False, True):
            with self.subTest(state=state):
                sized = size_plan(_plan_128k(state=state), _inputs_128k(8 << 30))
                self.assertLess(sized.full_tokens, 131072)
                self.assertEqual(sized.max_running_requests, 2048)

    def test_token_limit_keeps_the_running_cap(self):
        """REGRESSION: with --max-total-tokens below the context, the arena is
        the smallest budget that gives that many FULL tokens, and a FULL floor
        at one request's share collapsed concurrency to 1 there."""
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        cap = 32768
        for state in (False, True):
            with self.subTest(state=state):
                plan = _plan_128k(state=state)
                cfg = object.__new__(KVCacheConfigurator)
                cfg._unified_plan = plan
                inp = _inputs_128k(64 << 30, max_total_tokens=cap)
                budget = cfg._unified_budget_for_full_tokens(inp, cap, None)
                sized = size_plan(
                    plan, msgspec.structs.replace(inp, budget_bytes=budget)
                )
                self.assertEqual(sized.full_tokens, cap)
                self.assertEqual(sized.max_running_requests, 2048)

    def test_verify_scratch_keeps_one_requests_full_below_the_context(self):
        """With FULL below the context, verify scratch may not take FULL below
        what one request is served when concurrency is estimated: the longest
        prompt is not traded for more requests. An explicit running limit is
        served as asked."""
        plan = _plan_128k(state=True, draft_tokens=4)
        inp = _inputs_128k(8 << 30)
        one = size_plan(plan, msgspec.structs.replace(inp, max_running_requests=1))
        self.assertLess(one.full_tokens, 131072)
        sized = size_plan(plan, inp)
        self.assertEqual(sized.max_running_requests, 1)
        self.assertEqual(sized.full_tokens, one.full_tokens)
        asked = size_plan(plan, msgspec.structs.replace(inp, max_running_requests=48))
        self.assertEqual(asked.max_running_requests, 48)
        self.assertLess(asked.full_tokens, one.full_tokens)

    def test_explicit_state_slots_with_verify_scratch_keep_one_requests_full(self):
        """REGRESSION: the prompt floor came from a plan without scratch
        whose concurrency the explicit state slots capped, a FULL out of reach
        of this plan even at one request. The floor is this plan's own
        one-request FULL, which explicit slots admit; an explicit running
        limit within them is served as asked."""
        plan = _plan_128k(state=True, draft_tokens=4)
        for slots, running in ((24, 8), (96, 32)):
            with self.subTest(slots=slots):
                inp = _inputs_128k(
                    8 << 30, req_to_token_row_width=131080, state_slots=slots
                )
                one = size_plan(
                    plan, msgspec.structs.replace(inp, max_running_requests=1)
                )
                sized = size_plan(plan, inp)
                self.assertLess(sized.full_tokens, 131072)
                self.assertEqual(sized.max_running_requests, 1)
                self.assertEqual(sized.full_tokens, one.full_tokens)
                self.assertEqual(sized.units("mamba"), slots)
                asked = size_plan(
                    plan, msgspec.structs.replace(inp, max_running_requests=running)
                )
                self.assertEqual(asked.max_running_requests, running)
                self.assertEqual(asked.units("mamba"), slots)

    def test_token_limit_solve_keeps_full_at_the_limit(self):
        """REGRESSION: the state target stepped down a slot as the request
        table grew, so FULL rose again at larger candidates and the search's
        feasibility was not monotone: with --max-total-tokens 1024 it
        rejected a candidate, accepted a larger one, and settled on 482
        requests on 968 FULL tokens, below the limit."""
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        plan = plan_kv_storage(
            kv_layer_decls(
                full_layer_ids=(0,),
                full_geometry=MHAGeometry(
                    head_num=1,
                    head_dim=256,
                    v_head_dim=256,
                    kv_cache_dtype=torch.bfloat16,
                ),
                state_layer_ids=(1,),
                state_geometry=StateGeometry(
                    conv_state_shapes=((1024,),),
                    conv_dtype=torch.float32,
                    temporal_state_shape=(256, 256),
                    temporal_dtype=torch.float32,
                ),
            ),
            page_size=1,
        )
        cap = 1024
        inp = KVSizingInputs(
            budget_bytes=8 << 30,
            context_len=1024,
            req_to_token_row_width=1025,
            state_share=0.9 / 1.9,
            max_total_tokens=cap,
        )
        cfg = object.__new__(KVCacheConfigurator)
        cfg._unified_plan = plan
        capped = msgspec.structs.replace(
            inp, budget_bytes=cfg._unified_budget_for_full_tokens(inp, cap, None)
        )
        sized = size_plan(plan, capped)
        running = sized.max_running_requests
        self.assertEqual(sized.full_tokens, cap)
        # Feasibility is judged with the share's whole bytes, so it may give
        # up at most half a state slot of tokens in requests.
        slot_tokens = (
            plan.sub_pool("mamba").spec.entry_bytes() // plan.owner().spec.entry_bytes()
        )
        self.assertGreaterEqual(running, (cap - slot_tokens) // 2)
        # Monotone: every smaller ask fits, no larger one does.
        for ask in range(1, cap // 2 + 1):
            fit = size_plan(
                plan, msgspec.structs.replace(capped, max_running_requests=ask)
            ).max_running_requests
            self.assertEqual(fit, min(ask, running), ask)

    def test_frozen_resize_keeps_the_requests_verify_scratch_was_sized_for(self):
        """REGRESSION: a resize under frozen allocations took the prompt
        floor from a plan without verify scratch under the same frozen
        allocations, which no real concurrency can reach, so only one
        request survived the resize."""
        plan = _plan_128k(state=True, draft_tokens=4)
        inp = _inputs_128k(8 << 30, max_running_requests=32)
        boot = size_plan(plan, inp)
        self.assertEqual(boot.max_running_requests, 32)
        smaller = msgspec.structs.replace(inp, budget_bytes=7 << 30)
        resized = size_plan(plan, smaller, frozen=boot)
        self.assertLess(resized.full_tokens, 131072)
        self.assertEqual(resized.max_running_requests, 32)
        self.assertEqual(
            resized.full_tokens,
            size_plan(
                plan, msgspec.structs.replace(smaller, context_len=None), frozen=boot
            ).full_tokens,
        )


if __name__ == "__main__":
    unittest.main()
