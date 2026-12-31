"""A load-back may be told that another writer owns the request's state slot.

A PD decode registers its recurrent state slot as the destination of the
peer's final state. A HiCache restore that reached the same slot would copy
the cached prefix checkpoint over it, with nothing ordering the two writes, so
the restore asks for the cache's copy alone.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from sglang.srt.mem_cache.unified_cache.components.base import PrepareLoadBackResult
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NODE_ID = 1
# The device node a refused load-back falls back to.
ANCHOR = 2
# The checkpoint the tree holds on the host, and the request's own slot.
NODE_HOST_SLOT, REQUEST_SLOT = 5, 99


class _KvComponent:
    """The base component's share of a load-back spec."""

    component_type = BASE_COMPONENT_TYPE

    def build_hicache_transfers(self, node, phase, **kwargs):
        return [
            PoolTransfer(
                name=PoolName.KV,
                host_indices=torch.arange(4),
                nodes_to_load=[node.id],
            )
        ]


class _MambaComponent:
    """The real Mamba transfer builder over a duck-typed component."""

    component_type = ComponentType.MAMBA

    def __init__(self):
        self._mamba_host_only_checkpoint = lambda: False

    def build_hicache_transfers(self, node, phase, **kwargs):
        return MambaComponent.build_hicache_transfers(self, node, phase, **kwargs)


def _node():
    empty = SimpleNamespace(value=None, host_value=None)
    return SimpleNamespace(
        id=NODE_ID,
        load_back_pending_id=None,
        component_data={
            BASE_COMPONENT_TYPE: empty,
            ComponentType.MAMBA: SimpleNamespace(
                value=None, host_value=torch.tensor([NODE_HOST_SLOT])
            ),
        },
    )


def _request():
    req = Req(
        rid="0",
        origin_input_text="",
        origin_input_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_new_tokens=1),
    )
    req.kv.mamba_pool_idx = torch.tensor(REQUEST_SLOT)
    return req


def _load_back_spec(req, **kwargs):
    node = _node()
    components = [_KvComponent(), _MambaComponent()]
    core = SimpleNamespace(
        node_by_id=lambda node_id: node,
        components=components,
        components_by_type={c.component_type: c for c in components},
    )
    return UnifiedTreeCore.build_load_back_spec(core, NODE_ID, req, **kwargs)


def _mamba_destinations(comp_xfers):
    return [
        int(transfer.device_indices.reshape(-1)[0])
        for transfer in comp_xfers.get(ComponentType.MAMBA, ())
        if transfer.device_indices is not None
    ]


class TestLoadBackRequestState(CustomTestCase):
    def test_the_restore_takes_the_cache_copy_and_leaves_the_request_slot(self):
        """The node's checkpoint still comes back; the request's slot, which
        the peer writes, receives nothing."""
        req = _request()

        _kv, owned = _load_back_spec(req)
        _kv, borrowed = _load_back_spec(req, load_request_state=False)

        self.assertEqual(_mamba_destinations(owned), [REQUEST_SLOT])
        self.assertEqual(_mamba_destinations(borrowed), [])
        for comp_xfers in (owned, borrowed):
            self.assertEqual(
                [
                    int(transfer.host_indices[0])
                    for transfer in comp_xfers[ComponentType.MAMBA]
                    if transfer.nodes_to_load
                ],
                [NODE_HOST_SLOT],
            )

    def test_a_refused_load_back_does_not_retarget_the_deferred_copy(self):
        """The failure path extends from the device anchor's state, which is
        another write into the slot the peer owns."""
        anchor_state = torch.tensor([7])
        component = SimpleNamespace(
            component_type=ComponentType.MAMBA,
            tree_core=SimpleNamespace(
                get_component_device_value=lambda node, ct: anchor_state
            ),
        )

        for load_request_state, expected in ((False, None), (True, anchor_state)):
            with self.subTest(load_request_state=load_request_state):
                req = _request()
                MambaComponent.finalize_load_back(
                    component,
                    req,
                    PrepareLoadBackResult(),
                    False,
                    load_request_state=load_request_state,
                )
                self.assertIs(req.kv.mamba_cow_src_index, expected)
                self.assertFalse(req.kv.mamba_needs_clear)

    def test_a_state_hit_the_peer_owns_neither_loads_nor_refuses(self):
        """A follower reaches the anchor once the first restore published its
        KV: only the host-only checkpoint is left, and that slot is the peer's.
        Asking for it loads nothing, and the refusal would fail the request."""
        asked = []

        def refuse_load_back(*args, **kwargs):
            asked.append(kwargs["load_request_state"])
            return False

        cache = SimpleNamespace(
            buffer_pipeline=None,
            linker=None,
            tree_core=SimpleNamespace(is_full_device_evicted=lambda node_id: False),
            _mamba_host_only_checkpoint=lambda: True,
            ongoing_load_back={},
            load_back=refuse_load_back,
            _anchor_lacks_mamba_state=lambda node_id: True,
        )

        for load_request_state, expected in ((False, (0, ANCHOR)), (True, None)):
            with self.subTest(load_request_state=load_request_state):
                asked.clear()
                req = _request()
                req.last_node = ANCHOR
                # The node keeps its checkpoint on the host, so the match
                # reports a state hit even with the KV back on the device.
                req.mamba_host_hit_length = 1

                out = UnifiedRadixCache.init_load_back(
                    cache,
                    InitLoadBackParams(
                        best_match_node=NODE_ID,
                        host_hit_length=0,
                        req=req,
                        load_request_state=load_request_state,
                    ),
                )

                self.assertEqual(out, expected)
                self.assertEqual(asked, [True] if load_request_state else [])
                self.assertEqual(req.load_back_refusals, int(load_request_state))

    def test_nothing_is_preallocated_for_a_slot_the_request_does_not_own(self):
        """prepare_load_back must not take a state slot for the restore."""
        component = SimpleNamespace(
            component_type=ComponentType.MAMBA,
            tree_core=SimpleNamespace(component_has_host_value_only=lambda *a: True),
        )
        req = _request()
        req.kv.mamba_pool_idx = None

        prep = MambaComponent.prepare_load_back(
            component, NODE_ID, req=req, load_request_state=False
        )

        self.assertIsNone(prep.allocated_mamba_slot)
        self.assertIsNone(req.kv.mamba_pool_idx)


if __name__ == "__main__":
    unittest.main()
