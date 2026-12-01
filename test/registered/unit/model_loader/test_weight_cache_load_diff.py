"""The weight cache serves a load-diff snapshot: the daemon describes its
loaded model (load_diff.export), and an engine builds the model on the meta
device and installs the snapshot (load_diff.install). Both run here on CPU."""

import contextlib
import json
import socket
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.eplb.expert_location import (
    ModelConfigForExpertLocation,
    compute_initial_expert_location_metadata,
    get_global_expert_location_metadata,
    set_global_expert_location_metadata,
)
from sglang.srt.eplb.expert_location_dispatch import (
    ExpertLocationDispatchInfo,
    topk_ids_logical_to_physical,
)
from sglang.srt.runtime_context import get_context, get_parallel, get_resources
from sglang.srt.weight_cache import load_diff, load_diff_format
from sglang.srt.weight_cache.daemon import WeightCacheDaemon
from sglang.srt.weight_cache.protocol import (
    PROTOCOL_VERSION,
    ProtocolVersionError,
    handshake_with_daemon,
    recv_msg,
    send_msg,
)
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(4, 4), requires_grad=False)
        self.register_buffer("table", torch.zeros(4), persistent=False)
        self.w_kc = None


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = Layer(), Layer()
        self.b.table = self.a.table  # one cached buffer under two modules

    def forward(self, x):
        return (x @ self.a.weight + self.a.table) @ self.a.w_kc + self.b.table


def load(model):
    torch.manual_seed(0)
    with torch.no_grad():
        model.a.weight.copy_(torch.randn(4, 4))
        model.a.table.copy_(torch.arange(4.0))
    model.a.w_kc = model.a.weight.t().contiguous()


def snapshot_of(model=Model, loading=load):
    """An owner's loaded model and what it publishes: (owner, manifest, storages)."""
    owner = model()
    constructed = load_diff.record_construction(owner)
    loading(owner)
    # The load being published; export reads only its role.
    storages, payload = load_diff.export(
        model=owner, constructed=constructed, spec=SimpleNamespace(role="target")
    )
    manifest = SnapshotManifest(
        version="v1",
        spec_digest="spec",
        storages={
            name: StorageMeta(nbytes=t.nbytes, device=t.device.type)
            for name, t in storages.items()
        },
        load_diff=payload,
        policy_digest=b"",
        attestation=b"",
        source={},
    )
    return owner, manifest, storages


def install(manifest, storages, model=Model):
    """A reader's install: its model built on meta, then the fetched copies."""
    with torch.device("meta"):
        reader = model()
    fetched = {name: t.clone() for name, t in storages.items()}
    return load_diff.install(skeleton=reader, manifest=manifest, storages=fetched)


class TestServeSnapshot(CustomTestCase):
    def test_engine_serves_what_the_daemon_loaded(self):
        owner, manifest, storages = snapshot_of()
        model = install(manifest, storages)
        x = torch.ones(2, 4)
        torch.testing.assert_close(model(x), owner(x))
        self.assertIs(model.b.table, model.a.table)


# Initial expert layouts (--init-expert-location) of two MoE layers of four
# experts: the logical expert in each physical slot.
LAYOUT_A = [[3, 2, 1, 0], [1, 0, 3, 2]]
LAYOUT_B = [[0, 1, 3, 2], [2, 3, 0, 1]]


class Experts(nn.Module):
    """Stands in for a model's MoE layers: row l holds, for each physical
    slot of layer l, the id of the expert whose weights are there."""

    def __init__(self):
        super().__init__()
        self.rows = nn.Parameter(torch.full((2, 4), -1.0), requires_grad=False)


def load_experts(model):
    """Place each checkpoint expert as FusedMoE.weight_loader does: in the
    slots the process's expert map gives it, and without a map in the slot of
    its own number."""
    metadata = get_global_expert_location_metadata()
    with torch.no_grad():
        for layer_id in range(2):
            for expert_id in range(4):
                slots = [expert_id]
                if metadata is not None:
                    slots = metadata.logical_to_all_physical(layer_id, expert_id)
                model.rows[layer_id, slots] = float(expert_id)


@contextlib.contextmanager
def process(layout, **settings):
    """An emulated process started with --init-expert-location ``layout`` and
    without --enable-eplb: its published config and EP rank, and no expert
    map yet. The model registry lookup of the layout's shape is patched."""
    with (
        get_context().override_server_args(
            device="cpu",
            moe_a2a_backend="none",
            init_expert_location=json.dumps({"physical_to_logical_map": layout}),
            **settings,
        ),
        get_parallel().override(moe_ep_rank=0),
        get_resources().override(expert_location_metadata=None),
        mock.patch.object(
            ModelConfigForExpertLocation,
            "from_model_config",
            return_value=ModelConfigForExpertLocation(
                num_layers=2, num_logical_experts=4
            ),
        ),
    ):
        yield


def daemon_with_layout(layout):
    """A daemon started with ``layout``: it sets its expert map, loads by it
    and snapshots its model, in the order of WeightCacheDaemon.load."""
    with process(layout):
        daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
        daemon._initialize_eplb_expert_location_metadata(None)
        return snapshot_of(model=Experts, loading=load_experts)


@contextlib.contextmanager
def engine_with_layout(layout, dispatch="dynamic"):
    """An engine started with ``layout``, up to its load: the runner set its
    expert map (ModelRunner.maybe_init_expert_location_metadata). With a
    layout the argument pipeline resolves --ep-dispatch-algorithm for a real
    model; ``dispatch`` states it here."""
    with process(layout, ep_dispatch_algorithm=dispatch):
        set_global_expert_location_metadata(
            compute_initial_expert_location_metadata(model_config=None, moe_ep_rank=0)
        )
        yield


class TestExpertMap(CustomTestCase):
    """The daemon's expert rows are in the layout of the daemon's expert map,
    which its snapshot carries (weight_cache/expert_map.py)."""

    def process_map(self):
        metadata = get_global_expert_location_metadata()
        return metadata.physical_to_logical_map_cpu.tolist()

    def runs_the_experts_asked_for(self, model):
        """Every token runs in a slot whose installed weights are those of
        the expert the router picked for it."""
        held = model.rows.data.to(torch.int64)
        for layer_id in range(2):
            logical = torch.arange(4).repeat(3, 1)
            physical = topk_ids_logical_to_physical(
                logical, ExpertLocationDispatchInfo.init_new(layer_id)
            )
            self.assertTrue(
                torch.equal(held[layer_id][physical], logical),
                (layer_id, physical.tolist()),
            )

    def test_a_daemon_without_eplb_loads_by_its_layout_and_exports_it(self):
        """An engine sets its expert map from --init-expert-location with or
        without EPLB, and dispatches by it. The daemon used to set its map
        only with --enable-eplb: without it, it loaded every expert into the
        slot of its own number, where the engine looks for another expert."""
        owner, manifest, _ = daemon_with_layout(LAYOUT_A)
        self.assertEqual(owner.rows.to(torch.int64).tolist(), LAYOUT_A)
        decoded = load_diff_format.decode_manifest(manifest.load_diff)
        self.assertEqual(decoded.expert_map.rows, LAYOUT_A)

    def test_an_engine_with_another_layout_dispatches_by_the_daemons(self):
        _, manifest, storages = daemon_with_layout(LAYOUT_A)
        cases = ((LAYOUT_B, True), (LAYOUT_A, False))
        for layout, adopts in cases:
            with self.subTest(adopts=adopts), engine_with_layout(layout):
                logs = self.assertLogs if adopts else self.assertNoLogs
                with logs("sglang.srt.weight_cache.expert_map", "WARNING"):
                    model = install(manifest, storages, model=Experts)
                self.assertEqual(self.process_map(), LAYOUT_A)
                self.runs_the_experts_asked_for(model)

    def test_an_engine_that_cannot_follow_the_daemons_layout_is_refused(self):
        # Without a dispatch algorithm its MoE layers run each token in the
        # slot of its expert's number, whatever map the process holds.
        _, manifest, storages = daemon_with_layout(LAYOUT_A)
        with engine_with_layout(LAYOUT_B, dispatch=None):
            with torch.device("meta"):
                reader = Experts()
            with self.assertRaisesRegex(
                load_diff.SnapshotError, "cannot take the owner's expert map"
            ):
                load_diff.install(
                    skeleton=reader,
                    manifest=manifest,
                    storages={name: t.clone() for name, t in storages.items()},
                )
            # Nothing was attached, and the engine keeps its own map.
            self.assertTrue(reader.rows.is_meta)
            self.assertEqual(self.process_map(), LAYOUT_B)


class TestKernelScratch(CustomTestCase):
    def test_cutlass_and_marlin_scratch_is_not_shared(self):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

        method = Fp8MoEMethod.__new__(Fp8MoEMethod)  # buffers as create_weights makes
        method.ab_strides1 = torch.full((2,), 4)
        method.workspace = torch.empty(16, dtype=torch.uint8)
        method.expert_offsets = torch.empty(3, dtype=torch.int32)
        linear = LinearBase.__new__(LinearBase)
        nn.Module.__init__(linear)
        linear.workspace = torch.zeros(4, dtype=torch.int32)  # Marlin's lock buffer
        model = nn.Module()
        model.experts = nn.Module()
        model.experts.quant_method = method
        model.linear = linear
        found = load_diff_format.walk_model(model)
        method_path = ("experts", ("a", "quant_method"))
        self.assertEqual(
            set(found.local),
            {
                method_path + (("a", "workspace"),),
                method_path + (("a", "expert_offsets"),),
                ("linear", ("a", "workspace")),
            },
        )
        self.assertIn(method_path + (("a", "ab_strides1"),), found.tensors)

    def test_the_vision_cudnn_workspace_is_declared(self):
        from sglang.srt.layers.attention.vision import (
            VisionAttention,
            VisionFlashInferAttention,
        )

        for kind in (VisionAttention, VisionFlashInferAttention):
            self.assertIn(
                "workspace_buffer", load_diff_format.process_local_fields(kind)
            )

    def test_the_fp8_moe_dispatcher_enum_needs_no_aiter_import(self):
        # FP8 MoE post-processing stores an AiterQuantType member in every
        # dispatcher's config; an engine decodes it only if the class's module
        # is imported, and the engine does not post-process.
        from sglang.srt.layers.moe.moe_runner.aiter import AiterQuantType

        self.assertEqual(AiterQuantType.__module__, "sglang.srt.layers.moe.utils")


class TestProtocolVersion(CustomTestCase):
    def test_daemon_refuses_another_version_before_serving(self):
        daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
        daemon.registry, daemon.config = None, {}
        versions = (None, 1, PROTOCOL_VERSION - 1, PROTOCOL_VERSION + 1, "2", True)
        for version in versions:
            client, server = socket.socketpair()
            with client, server:
                send_msg(client, {"type": "handshake", "protocol_version": version})
                daemon._handle_connection(server)
                reply = recv_msg(client)
            with self.subTest(version=version):
                self.assertEqual(reply["status"], "protocol_mismatch")

    def test_the_protocol_version_follows_the_load_diff_format(self):
        # The response carries load_diff bytes. An engine that reads another
        # format than its daemon writes must be refused at the handshake,
        # before anything is mapped: a change of one version needs the other.
        self.assertEqual((PROTOCOL_VERSION, load_diff_format.FORMAT_VERSION), (5, 3))

    def test_engine_refuses_a_daemon_without_the_handshake(self):
        client, server = socket.socketpair()
        with client, server:
            client.settimeout(5)
            send_msg(server, {"status": "error", "message": "Unknown request type"})
            with self.assertRaises(ProtocolVersionError):
                handshake_with_daemon(client)


if __name__ == "__main__":
    unittest.main()
