"""The scheduler's LoRA catalog. Freeing or evicting an adapter a request
still holds serves wrong weights; a request left waiting on weights that never
come back hangs; ranks that assign different ids after an eviction split the
prefix cache and the batch; all with no error."""

import unittest
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.lora.lora_catalog import LoRACatalog, lora_ids_in_use
from sglang.srt.managers.io_struct import (
    LoadLoRAAdapterReqInput,
    LoRAUpdateOutput,
    UnloadLoRAAdapterReqInput,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Ranks:
    """What the catalog runs on: the ranks' weights, the ids the request lists
    hold, aborts and control replies."""

    def __init__(self, *, max_host_loras=None, frees_by_vote=False):
        # The adapters with weights on CPU, id -> name.
        self.weights = {}
        self.in_use = set()
        self.aborted = []
        self.replies = []
        self.fail_loads = False
        self.catalog = LoRACatalog(
            lora_paths=None,
            max_host_loras=max_host_loras,
            frees_by_vote=frees_by_vote,
            load_weights=self._load_weights,
            unload_weights=self._unload_weights,
            ids_in_use=lambda: set(self.in_use),
            abort_requests=lambda lora_id, message: self.aborted.append(lora_id),
            send_output=lambda output, req: self.replies.append(
                (req.lora_name, output.success)
            ),
        )

    def _load_weights(self, req):
        if self.fail_loads:
            return LoRAUpdateOutput(success=False, error_message="disk error")
        self.weights[req.lora_id] = req.lora_name
        return LoRAUpdateOutput(success=True)

    def _unload_weights(self, req):
        self.weights.pop(req.lora_id, None)
        return LoRAUpdateOutput(success=True)

    def load(self, name, lora_id=None):
        """A load request, then the step of that iteration."""
        result = self.catalog.load(
            LoadLoRAAdapterReqInput(
                lora_name=name, lora_path=f"/{name}", lora_id=lora_id or f"{name}-1"
            )
        )
        self.catalog.step()
        return result

    def request(self, name):
        """A request naming `name` arrives and stays queued."""
        lora_id, error = self.catalog.resolve(name)
        assert error is None, error
        self.in_use.add(lora_id)
        return lora_id

    def id_of(self, name):
        return self.catalog.adapters()[name].lora_id


class TestLoRACatalogCache(CustomTestCase):
    def test_evicted_adapters_requested_together_are_all_served(self):
        """With room for one, two evicted adapters wait in turn: the second is
        read back once the first is no longer held, and neither is aborted."""
        ranks = _Ranks(max_host_loras=1)
        for name in ("a", "b", "c"):
            ranks.load(name)
        self.assertEqual(set(ranks.weights.values()), {"c"})

        a_id, b_id = ranks.request("a"), ranks.request("b")
        ranks.catalog.step()
        self.assertTrue(ranks.catalog.is_on_cpu(a_id))
        self.assertFalse(ranks.catalog.is_on_cpu(b_id))

        ranks.catalog.step()
        self.assertFalse(ranks.catalog.is_on_cpu(b_id), "a is still held")

        ranks.in_use.discard(a_id)
        ranks.catalog.step()
        self.assertTrue(ranks.catalog.is_on_cpu(b_id))
        self.assertEqual(set(ranks.weights.values()), {"b"})
        self.assertEqual(ranks.aborted, [])

    def test_eviction_assigns_the_same_new_id_on_every_rank(self):
        """Ranks fed the same loads and requests assign the evicted adapter the
        same id, and a new one: the old copy's prefix cache must not serve the
        weights read back."""
        ranks = [_Ranks(max_host_loras=1), _Ranks(max_host_loras=1)]
        for r in ranks:
            r.load("a")
            r.load("b")
        new_ids = [r.id_of("a") for r in ranks]
        self.assertEqual(new_ids[0], new_ids[1])
        self.assertNotEqual(new_ids[0], "a-1")

    def test_step_planned_before_a_request_named_its_victim_does_not_evict_it(self):
        """Under PP a step applies after the requests of its iteration; one of
        them may name the adapter the step chose to evict."""
        ranks = _Ranks(max_host_loras=1)
        ranks.load("a")
        ranks.load("b")
        waiting = ranks.request("a")
        step = ranks.catalog.plan_step()
        self.assertEqual(step.evict, [("b", "b-1")])
        ranks.request("b")
        ranks.catalog.apply_step(step)
        self.assertEqual(ranks.id_of("b"), "b-1")
        self.assertIn("b-1", ranks.weights)
        self.assertFalse(ranks.catalog.is_on_cpu(waiting), "no room yet")

    def test_failed_read_back_drops_the_weights_and_fails_its_requests(self):
        ranks = _Ranks(max_host_loras=1)
        ranks.load("a")
        ranks.load("b")
        ranks.in_use.clear()
        waiting = ranks.request("a")
        ranks.fail_loads = True
        ranks.catalog.step()
        self.assertEqual(ranks.aborted, [waiting])
        self.assertNotIn(waiting, ranks.weights)
        self.assertFalse(ranks.catalog.is_on_cpu(waiting))


class TestLoRACatalogUnload(CustomTestCase):
    def test_unload_frees_only_after_the_last_holder_leaves(self):
        ranks = _Ranks()
        ranks.load("a")
        holder = ranks.request("a")
        self.assertIsNone(
            ranks.catalog.unload(UnloadLoRAAdapterReqInput(lora_name="a"))
        )
        ranks.catalog.step()
        self.assertIn(holder, ranks.weights)
        self.assertEqual(ranks.replies, [])

        ranks.in_use.discard(holder)
        ranks.catalog.step()
        self.assertNotIn(holder, ranks.weights)
        self.assertEqual(ranks.replies, [("a", True)])

    def test_request_after_unload_fails(self):
        ranks = _Ranks()
        ranks.load("a")
        ranks.request("a")
        ranks.catalog.unload(UnloadLoRAAdapterReqInput(lora_name="a"))
        lora_id, error = ranks.catalog.resolve("a")
        self.assertIsNone(lora_id)
        self.assertIn("not loaded", error)

    def test_load_during_unload_keeps_the_retiring_copy(self):
        """The new copy takes the name; the old one is freed by its id once its
        holder leaves, and the new one stays."""
        ranks = _Ranks()
        ranks.load("a")
        holder = ranks.request("a")
        ranks.catalog.unload(UnloadLoRAAdapterReqInput(lora_name="a"))
        self.assertTrue(ranks.load("a", lora_id="a-2").success)
        self.assertEqual(ranks.id_of("a"), "a-2")

        ranks.in_use.discard(holder)
        ranks.catalog.step()
        self.assertEqual(ranks.weights, {"a-2": "a"})
        self.assertEqual(ranks.replies, [("a", True)])

    def test_attention_dp_frees_only_what_no_rank_held_at_the_vote(self):
        """A group sees only its own requests: a free waits for a vote in which
        no rank held the adapter, and an unload after that vote waits for the
        next one."""
        ranks = _Ranks(frees_by_vote=True)
        ranks.load("a")
        ranks.load("b")
        ranks.catalog.unload(UnloadLoRAAdapterReqInput(lora_name="a"))
        self.assertFalse(ranks.catalog.vote())
        ranks.catalog.take_vote(True)
        ranks.catalog.step()
        self.assertIn("a-1", ranks.weights, "another rank holds it")

        self.assertFalse(ranks.catalog.vote())
        ranks.catalog.unload(UnloadLoRAAdapterReqInput(lora_name="b"))
        ranks.catalog.take_vote(False)
        ranks.catalog.step()
        self.assertEqual(ranks.weights, {"b-1": "b"})


class TestLoRAIdsInUse(CustomTestCase):
    def test_every_list_kind_holds_but_the_finished_ones(self):
        """A list kind added later holds its requests' adapters unless it is
        added to the exclusions."""
        lists = {kind: [SimpleNamespace(lora_id=kind.name)] for kind in ListKind}
        not_holding = {"PD_SENDING", "PD_RELEASING", "PD_OFFLOADING", "DEFERRED"}
        self.assertEqual(
            lora_ids_in_use(lists, [SimpleNamespace(lora_id="launched")]),
            {kind.name for kind in ListKind} - not_holding | {"launched"},
        )


if __name__ == "__main__":
    unittest.main()
