# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resident KDA includes checkpoint capacity and native slot COW/clear semantics."""

import argparse
import io
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import test_scala_runtime_selection as selection
import torch
from test_kimi_pool_binding import kda_cache_params
from test_program import CaptureHarness
from test_scala_configurator import make_configurator

from sglang.srt.arg_groups.scala_hook import (
    validate_scala_final_configuration,
    validate_scala_resident_layers,
)
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.layers.attention import hybrid_linear_attn_backend as backend_module
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.runtime_context import get_context
from sglang.srt.scala import build
from sglang.srt.scala.arena import ArenaTransferMachine
from sglang.srt.scala.engine import ScalaStats
from sglang.srt.scala.hybrid_pool import (
    ScalaHybridLinearKVPool,
    ScalaHybridReqToTokenPool,
    ScalaKimiMLATokenToKVPool,
)
from sglang.srt.scala.kimi import KIMI_LINEAR_48B_KDA_LAYER_IDS as KDA
from sglang.srt.scala.kimi import KIMI_LINEAR_48B_MLA_LAYER_IDS as MLA
from sglang.srt.scala.kimi import (
    kda_resident_layer_ids,
    mla_resident_layer_ids,
)
from sglang.srt.scala.kv_cache_configurator import ScalaKVCacheConfigurator
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class CheckpointBackend:
    """Run the backend's decode tracking against CPU state and metadata."""

    _track_pools = backend_module.MambaAttnBackendBase._track_pools
    track_mamba_state_decode = (
        backend_module.MambaAttnBackendBase.track_mamba_state_decode
    )

    def __init__(self, pool, layer_indices, destinations):
        self.state_pool = pool
        self.state_layer_indices = layer_indices
        self.enable_unified_memory = False
        self.forward_metadata = SimpleNamespace(
            mamba_track_indices=torch.tensor(destinations)
        )


def copy_layer(conv, temporal, src, mask, dst, batch_size, **kwargs):
    src, dst = src[:batch_size][mask], dst[:batch_size][mask]
    conv[dst] = conv[src]
    temporal[dst] = temporal[src]


def copy_all_layers(conv, temporal, src, mask, dst, batch_size, **kwargs):
    src, dst = src[:batch_size][mask], dst[:batch_size][mask]
    conv[:, dst] = conv[:, src]
    temporal[:, dst] = temporal[:, src]


class TestRecurrentCheckpoint(CustomTestCase):
    def _decode_checkpoints(self, *, streamed, arenas=2):
        # Global layer IDs deliberately differ from family-local ordinals.
        layer_ids = (0, 1, 2, 4, 5, 6)
        if arenas == 6:
            layer_ids += (8, 9, 10, 12, 13, 14)
        physical_layers = arenas if streamed else len(layer_ids)
        conv = torch.full((physical_layers, 5, 3, 2), -1.0)
        temporal = torch.full((physical_layers, 5, 2, 3, 4), -1.0)
        # The backend sees SGLang's native layer ordinals; a streamed layer's
        # arena is its ordinal modulo the arena count.
        layer_map = {layer: ordinal for ordinal, layer in enumerate(layer_ids)}
        pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(conv=[conv], temporal=temporal)
        )
        backend = CheckpointBackend(pool, layer_map, [3, 4])
        batch = SimpleNamespace(
            mamba_track_mask=torch.tensor([True, False]), batch_size=2
        )
        sources = torch.tensor([1, 2])
        saved = []
        with (
            patch.object(
                backend_module, "track_mamba_states_if_needed", side_effect=copy_layer
            ) as per_layer,
            patch.object(
                backend_module,
                "track_mamba_states_all_layers",
                side_effect=copy_all_layers,
            ) as all_layers,
        ):
            for ordinal, layer in enumerate(layer_ids):
                physical = layer_map[layer] % physical_layers
                if streamed:
                    # H2D replaces this arena with the next logical layer.
                    conv[physical].fill_(-1)
                    temporal[physical].fill_(-1)
                conv[physical, 1].fill_(ordinal + 10)
                temporal[physical, 1].fill_(ordinal + 20)
                backend.track_mamba_state_decode(
                    batch, conv[physical], temporal[physical], sources, layer
                )
                if streamed:
                    # D2H after CONSUMED may finish before the next consumer.
                    saved.append(
                        (conv[physical, 3].clone(), temporal[physical, 3].clone())
                    )
            if not streamed:
                saved = [(conv[i, 3], temporal[i, 3]) for i in range(len(layer_ids))]
            self.assertTrue(torch.all(conv[:, 4] == -1))
            self.assertTrue(torch.all(temporal[:, 4] == -1))
            for ordinal, (saved_conv, saved_temporal) in enumerate(saved):
                with self.subTest(layer=layer_ids[ordinal]):
                    self.assertTrue(torch.all(saved_conv == ordinal + 10))
                    self.assertTrue(torch.all(saved_temporal == ordinal + 20))
            return per_layer.call_count, all_layers.call_count

    def test_streamed_checkpoint_survives_arena_turnover(self):
        """A delayed all-layer copy leaves consumed layers' checkpoints stale."""
        self.assertEqual(self._decode_checkpoints(streamed=True), (6, 0))

    def test_resident_checkpoints_still_use_one_fused_copy(self):
        self.assertEqual(self._decode_checkpoints(streamed=False), (0, 1))

    def test_six_arena_checkpoint_survives_logical_layer_turnover(self):
        self.assertEqual(self._decode_checkpoints(streamed=True, arenas=6), (12, 0))


def request_pool(residents):
    cls = (
        HybridReqToTokenPool
        if len(residents) == len(KDA)
        else ScalaHybridReqToTokenPool
    )
    return cls(
        size=2,
        mamba_size=12,
        mamba_spec_state_size=2,
        row_width=16,
        device="cpu",
        enable_memory_saver=False,
        cache_params=kda_cache_params(),
        mamba_layer_ids=list(KDA),
        enable_mamba_extra_buffer=True,
        enable_overlap_schedule=True,
    )


class TestResidentLayers(CustomTestCase):
    def test_model_configuration_uses_global_ids_not_kda_ordinals(self):
        """The published 48B-A3B config lists one-based layers; the CLI does not."""
        # Snapshot e1df551a447157d4658b573f9a695d57658590e9/config.json.
        config = KimiLinearConfig(
            architectures=["KimiLinearForCausalLM"],
            num_hidden_layers=27,
            linear_attn_config={
                "kda_layers": [
                    1,
                    2,
                    3,
                    5,
                    6,
                    7,
                    9,
                    10,
                    11,
                    13,
                    14,
                    15,
                    17,
                    18,
                    19,
                    21,
                    22,
                    23,
                    25,
                    26,
                ],
                "full_attn_layers": [4, 8, 12, 16, 20, 24, 27],
            },
        )
        self.assertEqual(tuple(config.linear_layer_ids), KDA)
        self.assertEqual(tuple(config.full_attention_layer_ids), MLA)
        # An MLA ID is a page-arena placement, never a KDA one; the published
        # config's one-based KDA layer 1 is global ID 0.
        for layer in config.full_attention_layer_ids:
            with self.subTest(layer=layer):
                self.assertEqual(kda_resident_layer_ids([layer]), ())
                self.assertEqual(mla_resident_layer_ids([layer]), (layer,))
        self.assertEqual(kda_resident_layer_ids([0, 26]), (0,))
        self.assertEqual(mla_resident_layer_ids([0, 26]), (26,))
        with self.assertRaisesRegex(ValueError, "global"):
            mla_resident_layer_ids([27])

    def test_one_streamed_kda_never_uses_the_idle_arena(self):
        """Nineteen residents leave arena 1 idle, even over repeated captures."""
        harness = CaptureHarness((0, 2, 3, 2))
        for _ in range(2):
            log = harness.capture()
            self.assertFalse(any("state1" in entry for entry in log))
        with (
            patch.object(torch.cuda, "Stream"),
            patch.object(torch.cuda, "Event"),
            patch.object(torch.cuda, "current_stream"),
            patch.object(ArenaTransferMachine, "_submit_h2d") as submit,
        ):
            machine = ArenaTransferMachine(
                device=torch.device("cpu"),
                slot_count=4,
                consumer_order=(25, 26),
                slot_of_layer={25: 0, 26: 2},
                state_wait=Mock(),
                state_write=Mock(),
                enqueue_program=Mock(),
                copy_batch=Mock(),
            )
            machine.begin_prefill_unit({25: object(), 26: object()})
        self.assertEqual(
            [call.args for call in submit.call_args_list], [(0, 25), (2, 26)]
        )

    def test_all_resident_cannot_bypass_unsupported_replayssm(self):
        for ids in ([0], list(KDA)):
            for flags, message in (
                ({"enable_linear_replayssm": True}, "ReplaySSM"),
                ({"enable_linear_replayssm_spec": True}, "ReplaySSM"),
                ({"speculative_num_draft_tokens": 4}, "speculative KDA state"),
                ({"speculative_eagle_topk": 1}, "speculative KDA state"),
            ):
                args = selection.TestScalaServerArgsSelection._args(
                    selection.kimi_config(),
                    scala_resident_layers=ids,
                    **flags,
                )
                with (
                    self.subTest(ids=ids, flags=flags),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    validate_scala_resident_layers(args)

    def test_nineteen_residents_reserve_twenty_one_padded_pools(self):
        """The spare arena must not silently eat the MLA allocation budget."""
        from sglang.srt.runtime_context import get_schedule

        # An auto-sized pool never drops below the native charge; an explicit
        # one is charged the layers each slot holds in HBM.
        for ids, auto_layers, explicit_layers in (
            (None, 20, 2),
            (list(KDA[:10]), 20, 12),
            (list(KDA[:-1]), 21, 21),
            (list(KDA), 20, 20),
        ):
            for capacity in (12, None):
                charged_layers = auto_layers if capacity is None else explicit_layers
                with (
                    self.subTest(ids=ids, capacity=capacity),
                    get_context().override_server_args(
                        enable_scala=True,
                        scala_resident_layers=ids,
                        max_mamba_cache_size=capacity,
                        max_running_requests=None,
                        mamba_full_memory_ratio=1.0,
                        disable_radix_cache=False,
                        enable_linear_replayssm_spec=False,
                    ),
                ):
                    configurator = make_configurator(ScalaKVCacheConfigurator)
                    params = configurator.mambaish_config.mamba2_cache_params
                    per_layer = params.mamba_cache_per_req // len(KDA)
                    remaining = configurator._handle_max_mamba_cache(1.0)
                    self.assertEqual(configurator.extra_mamba_cache_bytes_per_req, 0)
                    slots = get_schedule().max_mamba_cache_size
                    expected = (slots + 1) * charged_layers * per_layer
                    self.assertAlmostEqual(remaining, 1.0 - expected / 2**30)
                    if capacity is None:
                        self.assertEqual(
                            slots, (2**29 // (charged_layers * per_layer)) - 1
                        )

    def test_cli_parsing_help_and_namespace(self):
        """The public list must survive CLI parsing and config-bag projection."""
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        base = ["--model-path", "dummy", "--enable-scala"]
        for ids in (None, [25, 1, 12], list(KDA)):
            with self.subTest(ids=ids):
                argv = base + (
                    [] if ids is None else ["--scala-resident-layers", *map(str, ids)]
                )
                args = ServerArgs.from_cli_args(parser.parse_args(argv))
                self.assertEqual(args.scala_resident_layers, ids)
        help_text = " ".join(parser.format_help().split())
        self.assertIn("KDA state (including checkpoints) or MLA KV pages", help_text)
        self.assertIn("zero-based global layer IDs", help_text)
        self.assertIn("--enable-scala --scala-resident-layers 0 3", help_text)
        self.assertNotIn(" ".join(map(str, KDA)), help_text)

        # Model-specific IDs belong in the validation error, not general help.
        args = ServerArgs.from_cli_args(
            parser.parse_args(["--model-path", "dummy", "--scala-resident-layers", "0"])
        )
        with self.assertRaisesRegex(ValueError, "requires --enable-scala") as error:
            validate_scala_resident_layers(args)
        self.assertIn(f"KDA {KDA}, MLA {MLA}", str(error.exception))
        for argv in (["--scala-resident-layers"], ["--scala-resident-layers", "x"]):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(base + argv)

    def test_checkpoint_slots_and_cow_clear_remain_native(self):
        """A cached source outside active rows must exist and survive COW/clear."""
        with get_context().override_server_args(scala_resident_layers=[0, 4, 25]):
            req = request_pool((0, 4, 25))
        pool = req.mamba_pool
        source, target = torch.tensor([10]), torch.tensor([3])
        for tensor in pool.arena_tensors_by_state:
            tensor.fill_(77)
        for layer in (0, 4, 25):
            state = req.mamba2_layer_cache(layer)
            for tensor in (*state.conv, state.temporal):
                self.assertEqual(tensor.shape[0], 13)  # 12 logical slots + pad
                tensor[source] = layer + 10
        pool.copy_from(source, target)
        pool.clear_slots(torch.tensor([4]))
        for layer in (0, 4, 25):
            state = req.mamba2_layer_cache(layer)
            for tensor in (*state.conv, state.temporal):
                self.assertTrue(torch.all(tensor[target] == layer + 10))
                self.assertTrue(torch.all(tensor[source] == layer + 10))
                self.assertTrue(torch.all(tensor[4] == 0))
        self.assertTrue(all(torch.all(t == 77) for t in pool.arena_tensors_by_state))
        self.assertTrue(all(h.buffer.shape[0] == 17 for h in pool.canonical_hosts))
        self.assertEqual(pool.get_kv_size_bytes(), 5 * 13 * (14 * 2 + 24 * 4))

    def test_partial_checkpoints_are_saved_before_arena_turnover(self):
        """Main's checkpoint gate must not fuse partial pools into an arena pair."""
        with get_context().override_server_args(scala_resident_layers=[0, 4, 25]):
            req = request_pool((0, 4, 25))
        backend = CheckpointBackend(req.mamba_pool, req.mamba_map, [10])
        batch = SimpleNamespace(mamba_track_mask=torch.tensor([True]), batch_size=1)
        with (
            patch.object(
                backend_module, "track_mamba_states_if_needed", side_effect=copy_layer
            ),
            patch.object(
                backend_module,
                "track_mamba_states_all_layers",
                side_effect=copy_all_layers,
            ) as fused,
        ):
            for layer in KDA:
                state = req.mamba2_layer_cache(layer)
                state.conv[0][1].fill_(layer + 10)
                state.temporal[1].fill_(layer + 20)
                backend.track_mamba_state_decode(
                    batch, state.conv[0], state.temporal, torch.tensor([1]), layer
                )
                # Observe immediately, before the arena can be refilled/released.
                self.assertTrue(torch.all(state.conv[0][10] == layer + 10))
                self.assertTrue(torch.all(state.temporal[10] == layer + 20))
            fused.assert_not_called()

    def test_families_bind_only_streamed_layers_and_account_resident_pool(self):
        """The all-resident endpoint has no KDA arenas, zero rows or host state."""
        for residents in ((), (0, 4, 25), KDA[:-1], KDA):
            with (
                self.subTest(residents=residents),
                get_context().override_server_args(
                    scala_resident_layers=list(residents)
                ),
            ):
                req = request_pool(residents)
                kv = ScalaHybridLinearKVPool(
                    size=8,
                    dtype=torch.bfloat16,
                    page_size=1,
                    head_num=1,
                    head_dim=1,
                    full_attention_layer_ids=list(MLA),
                    device="cpu",
                    mamba_pool=req.mamba_pool,
                    use_mla=True,
                    kv_lora_rank=4,
                    qk_rope_head_dim=2,
                    full_kv_pool_class=ScalaKimiMLATokenToKVPool,
                )
                req.state.bind_routes(kv.layer_router)
                with (
                    # CPU address/shape test; actual pin/device checks remain in
                    # TensorGeometry and are exercised by inference launches.
                    patch.object(torch.Tensor, "is_pinned", return_value=True),
                    patch.object(
                        torch.Tensor,
                        "is_cuda",
                        new_callable=PropertyMock,
                        return_value=True,
                    ),
                    patch.object(build, "_machine"),
                    patch.object(build, "ScalaEngine") as engine_cls,
                ):
                    build._build_kimi(
                        kv,
                        req,
                        kda_layer_ids=KDA,
                        mla_layer_ids=MLA,
                        resident_ids=kda_resident_layer_ids(list(residents)),
                        req_pool_type=ScalaHybridReqToTokenPool,
                    )
                families = engine_cls.call_args.kwargs["families"]
                self.assertEqual(
                    tuple(
                        layer for f in families for layer in f.layer_ids if layer in KDA
                    ),
                    tuple(layer for layer in KDA if layer not in residents),
                )
                physical = len(residents) + 2 if len(residents) < 20 else 20
                self.assertEqual(
                    req.mamba_pool.get_kv_size_bytes(),
                    physical * 13 * (14 * 2 + 24 * 4),
                )
                self.assertEqual(
                    families[-1].slot_base, 2 if len(residents) < 20 else 0
                )
                self.assertEqual(
                    engine_cls.return_value.stats.resident_state_bytes,
                    len(residents) * 13 * (14 * 2 + 24 * 4),
                )
                if len(residents) == 20:
                    self.assertIs(type(req), HybridReqToTokenPool)
                else:
                    self.assertEqual(req.mamba_pool.arena_count, 2)
                    self.assertEqual(
                        req.mamba_pool.streamed_layer_ids,
                        tuple(layer for layer in KDA if layer not in residents),
                    )
                self.assertIsNone(req.mamba_ckpt_pool)
                self.assertEqual(req.mamba_pool.size, 12)
                # Independently count unique backing storages, including unused
                # checkpoint slots; logical-layer aliases must not overcount.
                tensors = []
                for layer in KDA:
                    # Read as the backend does: by the layer's native ordinal.
                    state = req.mamba_pool.mamba2_layer_cache(req.mamba_map[layer])
                    tensors.extend((*state.conv, state.temporal))
                tensors.extend(kv.full_kv_pool.kv_buffer)
                storages = {
                    t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                    for t in tensors
                }
                self.assertEqual(
                    sum(storages.values()),
                    req.mamba_pool.get_kv_size_bytes() + kv.get_kv_size_bytes(),
                )

    def _k3_streamed_families(self, residents):
        """(kda, mla) for a 96-layer K3-shaped topology with ``residents`` MLA
        layers kept out of the streamed MLA family."""
        from sglang.srt.scala.canonical import CanonicalHostStorage
        from sglang.srt.scala.kimi import build_kimi_families

        k3_mla = tuple(range(3, 96, 4))
        k3_kda = tuple(l for l in range(96) if l not in k3_mla)
        streamed = tuple(l for l in k3_mla if l not in residents)
        kda_host = CanonicalHostStorage(
            layer_count=len(k3_kda),
            rows=4,
            row_shape=(2,),
            dtype=torch.bfloat16,
            pin_memory=False,
        )
        mla_host = (
            CanonicalHostStorage(
                layer_count=len(streamed),
                rows=8,
                row_shape=(1, 4),
                dtype=torch.bfloat16,
                pin_memory=False,
            )
            if streamed
            else None
        )
        with (
            patch.object(torch.Tensor, "is_pinned", return_value=True),
            patch.object(
                torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
            ),
        ):
            families = build_kimi_families(
                mla_arenas=[
                    torch.zeros(8, 1, 4, dtype=torch.bfloat16)
                    for _ in range(2 if streamed else 0)
                ],
                mla_host=mla_host,
                kda_arena_tensors=[
                    [torch.zeros(4, 2, dtype=torch.bfloat16) for _ in range(2)]
                ],
                kda_hosts=[kda_host],
                kda_zero_rows=[torch.zeros(1, 2, dtype=torch.bfloat16)],
                page_size=4,
                kda_layer_ids=k3_kda,
                mla_layer_ids=streamed,
            )
        return k3_kda, k3_mla, families

    def test_resident_mla_layers_have_no_family_and_are_never_gated(self):
        """A resident MLA layer owns a native arena: it is absent from every
        family and slot map (no H2D, no D2H, no state word), and the engine's
        consumer hooks return without touching the transfer machine for it,
        while a streamed MLA layer still waits on its slot."""
        from sglang.srt.scala.engine import ScalaEngine
        from sglang.srt.scala.families import check_families

        residents = (3, 47, 95)
        k3_kda, k3_mla, families = self._k3_streamed_families(residents)
        kda, mla = families
        self.assertEqual(mla.layer_ids, tuple(l for l in k3_mla if l not in residents))
        self.assertEqual(mla.slots, (2, 3))
        consumer_order = check_families(families)
        self.assertEqual(consumer_order, tuple(sorted(k3_kda + mla.layer_ids)))
        self.assertTrue(set(residents).isdisjoint(consumer_order))

        slot_of_layer = {
            layer: family.slot_of_ordinal(ordinal)
            for family in families
            for ordinal, layer in enumerate(family.layer_ids)
        }
        machine = Mock()
        machine.consumer_order = consumer_order
        machine.slot_of_layer = slot_of_layer
        machine.arena_state = torch.zeros(4, dtype=torch.uint32)
        engine = ScalaEngine(families=families, machine=machine)
        engine.stats.resident_mla_layer_ids = residents
        machine.reset_mock()
        for layer in residents:
            engine.begin_state_consumer(layer, decode=False)
            engine.end_state_consumer(layer, decode=False)
        self.assertEqual(machine.method_calls, [])
        engine.begin_state_consumer(mla.layer_ids[0], decode=False)
        machine.prefill_wait_ready.assert_called_once_with(mla.layer_ids[0])

    def test_all_resident_mla_leaves_only_the_kda_family(self):
        """Listing every MLA layer removes the MLA family altogether (KDA-only
        streaming); with nothing streamed at all the build fails closed."""
        from sglang.srt.scala.kimi import build_kimi_families

        k3_kda, k3_mla, families = self._k3_streamed_families(tuple(range(3, 96, 4)))
        self.assertEqual(tuple(f.name for f in families), ("kda",))
        self.assertEqual(families[0].slots, (0, 1))
        with self.assertRaisesRegex(ValueError, "at least one streamed"):
            build_kimi_families(
                mla_arenas=[],
                mla_host=None,
                kda_arena_tensors=[],
                kda_hosts=[],
                kda_zero_rows=[],
                page_size=4,
                kda_layer_ids=(),
                mla_layer_ids=(),
            )

    def test_build_kimi_binds_streamed_mla_only_and_accounts_resident_arenas(self):
        """The kernel-binding proof covers the streamed MLA layers; resident
        MLA arenas are reported on the stats so device_bytes still adds up."""
        residents = [3, 26]
        with get_context().override_server_args(scala_resident_layers=residents):
            req = request_pool(())
            kv = ScalaHybridLinearKVPool(
                size=8,
                dtype=torch.bfloat16,
                page_size=1,
                head_num=1,
                head_dim=1,
                full_attention_layer_ids=list(MLA),
                device="cpu",
                mamba_pool=req.mamba_pool,
                use_mla=True,
                kv_lora_rank=4,
                qk_rope_head_dim=2,
                full_kv_pool_class=ScalaKimiMLATokenToKVPool,
            )
            req.state.bind_routes(kv.layer_router)
            with (
                patch.object(torch.Tensor, "is_pinned", return_value=True),
                patch.object(
                    torch.Tensor,
                    "is_cuda",
                    new_callable=PropertyMock,
                    return_value=True,
                ),
                patch.object(build, "_machine"),
                patch.object(build, "ScalaEngine") as engine_cls,
            ):
                build._build_kimi(
                    kv,
                    req,
                    kda_layer_ids=KDA,
                    mla_layer_ids=MLA,
                    resident_ids=(),
                    req_pool_type=ScalaHybridReqToTokenPool,
                )
        families = engine_cls.call_args.kwargs["families"]
        self.assertEqual([f.name for f in families], ["kda", "mla"])
        self.assertEqual(families[1].layer_ids, (7, 11, 15, 19, 23))
        stats = engine_cls.return_value.stats
        self.assertEqual(stats.resident_mla_layer_ids, (3, 26))
        pool = kv.full_kv_pool
        self.assertEqual(stats.resident_mla_bytes, 2 * pool.kv_buffer[0].nbytes)
        self.assertEqual(pool.get_kv_size_bytes(), 4 * pool.kv_buffer[0].nbytes)
        self.assertEqual(len(pool.canonical_host.layers), 5)
        pointers = [b.data_ptr() for b in pool.kv_buffer]
        self.assertEqual(pointers.count(pointers[0]), 1)
        self.assertEqual(pointers.count(pointers[6]), 1)
        self.assertEqual(len(set(pointers[1:6])), 2)

    def test_stats_include_residents_arenas_and_control_words(self):
        """Accounting must not lose resident checkpoint capacity or count it twice."""
        stats = ScalaStats(
            resident_state_bytes=300,
            family_arena_bytes={"kda": 200, "mla": 40},
            state_bytes=16,
            resident_layer_ids=(0, 25),
        ).to_dict()
        self.assertEqual(stats["device_bytes"], 556)
        self.assertEqual(stats["arena_bytes"], 240)
        self.assertEqual(stats["resident_layer_ids"], [0, 25])

    def test_invalid_layer_ids_cannot_change_model_topology(self):
        for ids in ([0, 0], [-1], [27], [1000], [True], [1.0]):
            with self.subTest(ids=ids), self.assertRaises(ValueError) as error:
                kda_resident_layer_ids(ids)
            self.assertIn(str(tuple(ids)), str(error.exception))
            self.assertIn(str(KDA), str(error.exception))
        self.assertEqual(kda_resident_layer_ids([25, 0, 12]), (0, 12, 25))
        # One selection names both families; each selector returns its part.
        self.assertEqual(kda_resident_layer_ids([25, 3, 0]), (0, 25))
        self.assertEqual(mla_resident_layer_ids([25, 3, 0]), (3,))

    def test_startup_scope_and_default(self):
        helper = selection.TestScalaServerArgsSelection
        for config, enabled, ids, error in (
            (selection.kimi_config(), False, [0], "requires --enable-scala"),
            (selection.qwen_config(), True, [0], "only Kimi"),
            (selection.kimi_config(), True, [-1], "unique zero-based"),
            (selection.kimi_config(), True, [27], "unique zero-based"),
            (selection.kimi_config(), True, [0, 0], "unique zero-based"),
            (selection.kimi_config(num_hidden_layers=26), True, [0], "27 layers"),
            (
                SimpleNamespace(model_type="llama", architectures=["LlamaForCausalLM"]),
                True,
                [0],
                "only Kimi",
            ),
            (selection.qwen_config(), False, None, None),
            (selection.qwen_config(), True, None, None),
            (selection.kimi_config(), True, None, None),
            (selection.kimi_config(), True, [0, 4, 25], None),
            (selection.kimi_config(), True, [3, 4, 26], None),
            (selection.kimi_config(), True, list(KDA), None),
        ):
            with self.subTest(enabled=enabled, ids=ids, model=config.model_type):
                args = helper._args(
                    config,
                    enable_scala=enabled,
                    scala_resident_layers=ids,
                    disable_radix_cache=False,
                    mamba_radix_cache_strategy="extra_buffer",
                )
                if error:
                    with self.assertRaisesRegex(ValueError, error) as caught:
                        helper._handle(args)
                    self.assertIn(str(KDA), str(caught.exception))
                    with self.assertRaisesRegex(ValueError, error):
                        validate_scala_final_configuration(args)
                else:
                    helper._handle(args)
                    validate_scala_final_configuration(args)
                    self.assertEqual(args.scala_resident_layers, ids)


if __name__ == "__main__":
    unittest.main()
