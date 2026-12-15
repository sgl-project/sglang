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
        self.abort_messages = []
        self.replies = []
        self.fail_loads = False
        self.catalog = LoRACatalog(
            lora_paths=None,
            max_host_loras=max_host_loras,
            frees_by_vote=frees_by_vote,
            load_weights=self._load_weights,
            unload_weights=self._unload_weights,
            ids_in_use=lambda: set(self.in_use),
            abort_requests=self._abort_requests,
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

    def _abort_requests(self, lora_id, message):
        self.aborted.append(lora_id)
        self.abort_messages.append(message)
        self.in_use.discard(lora_id)

    def load(self, name, lora_id=None):
        """A load request, then the steps that follow while no request
        arrives."""
        result = self.catalog.load(
            LoadLoRAAdapterReqInput(
                lora_name=name,
                lora_path=f"/{name}",
                lora_id=lora_id or f"{name}-1",
            )
        )
        self.settle()
        return result

    def settle(self):
        """Run steps until there is nothing left to do."""
        for _ in range(10):
            step = self.catalog.plan_step()
            if step is None:
                return
            self.catalog.apply_step(step)
        raise AssertionError("the catalog keeps planning steps")

    def request(self, name):
        """A request naming `name` arrives and stays queued."""
        lora_id, error = self.catalog.resolve(name)
        assert error is None, error
        self.in_use.add(lora_id)
        return lora_id

    def id_of(self, name):
        return self.catalog.adapters()[name].lora_id


class TestLoRACatalogCache(CustomTestCase):
    def test_eviction_of_a_held_adapter_lets_its_holders_finish(self):
        """The victim's name moves to a new id at once, so new requests stop
        joining the old copy; the old copy is freed once its last holder
        leaves, and that makes room for the adapter waiting."""
        ranks = _Ranks(max_host_loras=1)
        ranks.load("a")
        ranks.load("b")
        holder = ranks.request("b")
        waiting = ranks.request("a")
        ranks.catalog.step()
        self.assertNotEqual(ranks.id_of("b"), holder)
        self.assertTrue(ranks.catalog.is_on_cpu(holder))
        new_id, _ = ranks.catalog.resolve("b")
        self.assertEqual(new_id, ranks.id_of("b"))
        self.assertFalse(ranks.catalog.is_on_cpu(new_id))

        ranks.catalog.step()
        self.assertIn(holder, ranks.weights, "its holder still runs")
        self.assertFalse(ranks.catalog.is_on_cpu(waiting), "no room yet")

        ranks.in_use.discard(holder)
        ranks.catalog.step()
        self.assertNotIn(holder, ranks.weights)
        self.assertTrue(ranks.catalog.is_on_cpu(waiting))
        self.assertEqual(ranks.aborted, [])

    def test_read_backs_follow_the_order_their_first_requests_arrived(self):
        ranks = _Ranks(max_host_loras=1)
        for name in ("a", "b", "c"):
            ranks.load(name)
        first = ranks.request("b")
        second = ranks.request("a")
        # A later request for b makes it the most recent, not the first.
        ranks.request("b")
        ranks.settle()
        self.assertTrue(ranks.catalog.is_on_cpu(first))
        self.assertFalse(ranks.catalog.is_on_cpu(second))

    def test_the_victim_is_the_least_recently_requested_adapter(self):
        ranks = _Ranks(max_host_loras=2)
        ranks.load("a")
        ranks.load("b")
        ranks.in_use.discard(ranks.request("a"))
        ranks.load("c")
        self.assertEqual(ranks.id_of("a"), "a-1")
        self.assertNotEqual(ranks.id_of("b"), "b-1")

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

    def test_request_between_planning_and_applying_an_eviction_keeps_its_copy(self):
        """Under PP a step applies after the requests of its iteration; one of
        them may name the adapter the step evicts."""
        ranks = _Ranks(max_host_loras=1)
        ranks.load("a")
        ranks.load("b")
        ranks.request("a")
        step = ranks.catalog.plan_step()
        self.assertEqual(step.evict, [("b", "b-1")])
        holder = ranks.request("b")
        ranks.catalog.apply_step(step)
        self.assertNotEqual(ranks.id_of("b"), holder)
        self.assertIn(holder, ranks.weights)
        ranks.settle()
        self.assertIn(holder, ranks.weights)

    def test_failed_read_back_drops_the_weights_and_fails_its_requests(self):
        ranks = _Ranks(max_host_loras=1)
        ranks.load("a")
        ranks.load("b")
        waiting = ranks.request("a")
        ranks.fail_loads = True
        ranks.settle()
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

    def test_unload_fails_the_requests_waiting_for_a_read_back(self):
        """The copy being discarded is not read back for them, and the unload
        is answered at once."""
        ranks = _Ranks(max_host_loras=1)
        ranks.load("a")
        ranks.load("b")
        waiting = ranks.request("a")
        self.assertIsNone(
            ranks.catalog.unload(UnloadLoRAAdapterReqInput(lora_name="a"))
        )
        ranks.settle()
        self.assertEqual(ranks.aborted, [waiting])
        self.assertIn("not loaded", ranks.abort_messages[0])
        self.assertNotIn(waiting, ranks.weights)
        self.assertEqual(ranks.replies, [("a", True)])

    def test_replacing_an_evicted_adapter_fails_the_requests_waiting_for_it(self):
        ranks = _Ranks(max_host_loras=1)
        ranks.load("a")
        ranks.load("b")
        waiting = ranks.request("a")
        self.assertTrue(ranks.load("a", lora_id="a-2").success)
        self.assertEqual(ranks.aborted, [waiting])
        self.assertNotIn(waiting, ranks.weights)
        self.assertTrue(ranks.catalog.is_on_cpu("a-2"))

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
