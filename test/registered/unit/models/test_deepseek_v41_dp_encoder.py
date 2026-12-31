"""V4.1 image encoding under --mm-enable-dp-encoder; the tower and collective are simulated on CPU."""

import asyncio
import base64
import io
import itertools
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import PropertyMock, patch

import torch
from PIL import Image

import sglang.srt.models.deepseek_v4 as dsv4
from sglang.srt.arg_groups.model_overrides.deepseek_v4 import _deepseek_v4_overrides
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache
from sglang.srt.models.deepseek_v41_vit import Aligner
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    PACKED_PATCHES_KEY,
    image_token_types,
    prepare_image_gpu,
)
from sglang.srt.multimodal.mm_utils import (
    plan_dp_encoder_item_assignment,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    DP_ENCODER_RANK_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.multimodal.transport.cuda_vmm import CudaVmmTensorTransportProxy
from sglang.srt.multimodal.transport.receive_budget import ReceiveFeatureBudget
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.session_controller import Session
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

PATCH_DIM, VISION_DIM, HIDDEN, RATIO = 12, 4, 8, 3


class _Model:
    """Stand-in for DeepseekV4ForCausalLM: the fields image encoding reads, plus a linear tower."""

    get_image_feature = dsv4.DeepseekV4ForCausalLM.get_image_feature
    _get_image_feature_dp = dsv4.DeepseekV4ForCausalLM._get_image_feature_dp
    _encode_spans = dsv4.DeepseekV4ForCausalLM._encode_spans
    _encode_image = dsv4.DeepseekV4ForCausalLM._encode_image
    vit_graph_runner = None

    def __init__(self):
        torch.manual_seed(0)
        self.use_data_parallel = True
        self.config = NS(vision_downsample_ratio=RATIO, hidden_size=HIDDEN)
        self.aligner = Aligner(
            NS(vision_dim=VISION_DIM, vision_downsample_ratio=RATIO, dim=HIDDEN)
        )
        self.proj = torch.nn.Linear(PATCH_DIM, VISION_DIM)
        self.image_start, self.image_end, self.image_newline = torch.randn(3, HIDDEN)
        self.encoded = []

    def vision(self, patches, n_h, n_w, inputs=None):
        self.encoded.append((n_h, n_w))
        return self.proj(patches.reshape(n_h * n_w, -1)[:, :PATCH_DIM])


class _PoolSlice:
    """Tracks per-consumer acknowledgements for one simulated CUDA-IPC pool slice."""

    def __init__(self, tensor: torch.Tensor, consumer_count: int):
        self.tensor = tensor
        self.consumer_count = consumer_count
        self.reconstructed_ranks: list[int] = []
        self.acknowledged_without_copy_ranks: list[int] = []

    @property
    def total_acks(self) -> int:
        return len(self.reconstructed_ranks) + len(self.acknowledged_without_copy_ranks)

    @property
    def leaked(self) -> bool:
        return self.total_acks != self.consumer_count


class _DeferredIpcProxy(CudaIpcTensorTransportProxy):
    """Lightweight deferred proxy recording reconstruct vs acknowledge_consumption."""

    def __init__(self, pool_slice: _PoolSlice, rank: int):
        self._slice = pool_slice
        self._rank = rank
        self._consumer_acknowledged = False

    def reconstruct_on_target_device(self, rebuild_device_idx, consumer_count=1):
        assert not self._consumer_acknowledged
        self._consumer_acknowledged = True
        self._slice.reconstructed_ranks.append(self._rank)
        return self._slice.tensor.clone()

    def acknowledge_consumption(self, consumer_count=1, consumer_rank=None):
        if self._consumer_acknowledged:
            return
        self._consumer_acknowledged = True
        self._slice.acknowledged_without_copy_ranks.append(self._rank)

    def release_without_reconstruction(self, consumer_count=1):
        self.acknowledge_consumption(consumer_count)


def _deferred_item(proxy, h: int, w: int, *, identity_byte: int | None = None):
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=proxy,
        model_specific_data={
            "n_vit_h": h,
            "n_vit_w": w,
            DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: True,
        },
    )
    if identity_byte is not None:
        item.set_identity(bytes([identity_byte]) * 32)
    return item


def _items(grids):
    return [
        MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.randn(h * w, PATCH_DIM),
            model_specific_data={"n_vit_h": h, "n_vit_w": w},
        )
        for h, w in grids
    ]


def _encode(model, items, *, rank, world_size, gather, broadcast=None):
    """One rank's spans and the grids it encoded."""
    model.encoded.clear()
    parallel = NS(
        attn_tp_rank=rank,
        attn_tp_size=world_size,
        attn_tp_group=NS(all_gather=gather, broadcast=broadcast),
    )
    with patch.object(dsv4, "get_parallel", return_value=parallel):
        spans = model.get_image_feature(items)
    return spans, list(model.encoded)


def _no_gather(local, dim):
    raise AssertionError("unexpected all-gather")


def _no_broadcast(tensor, src=0):
    raise AssertionError("unexpected broadcast")


def _encode_on_every_rank(model, items_per_rank, *, world_size, transport="cpu"):
    """Run all ranks in lockstep across a shared simulated all_gather / broadcast."""
    barrier = threading.Barrier(world_size)
    state = {}
    results = [None] * world_size
    errors = []
    tls = threading.local()

    class _RankGroup:
        def __init__(self, rank):
            self._rank = rank

        def all_gather(self, local, dim=0):
            state[("ag", self._rank)] = local.clone()
            barrier.wait(timeout=5.0)
            gathered = torch.cat([state[("ag", r)] for r in range(world_size)], dim=dim)
            barrier.wait(timeout=5.0)
            return gathered

        def broadcast(self, tensor, src=0):
            if self._rank == src:
                state["bcast"] = tensor.clone()
            barrier.wait(timeout=5.0)
            if self._rank != src:
                tensor.copy_(state["bcast"])
            barrier.wait(timeout=5.0)
            return tensor

    def worker(rank):
        try:
            rank_model = _Model()
            rank_model.proj.load_state_dict(model.proj.state_dict())
            rank_model.aligner.load_state_dict(model.aligner.state_dict())
            rank_model.image_start = model.image_start.clone()
            rank_model.image_end = model.image_end.clone()
            rank_model.image_newline = model.image_newline.clone()
            tls.parallel = NS(
                attn_tp_rank=rank,
                attn_tp_size=world_size,
                attn_tp_group=_RankGroup(rank),
            )
            spans = rank_model.get_image_feature(items_per_rank[rank])
            results[rank] = (spans, list(rank_model.encoded))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            barrier.abort()

    with (
        patch.object(dsv4, "get_parallel", side_effect=lambda: tls.parallel),
        patch(
            "sglang.srt.multimodal.mm_utils.get_mm",
            return_value=NS(mm_feature_transport=transport),
        ),
    ):
        threads = [
            threading.Thread(target=worker, args=(r,)) for r in range(world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if errors:
        raise errors[0]
    return results


class TestDeepseekV41DataParallelEncoder(CustomTestCase):
    def setUp(self):
        self.model = _Model()

    def test_zero_sync_span_assembly_matches_image_token_types_bit_identically(self):
        for lh, lw in ((1, 1), (1, 17), (17, 1), (4, 5), (23, 42)):
            with self.subTest(lh=lh, lw=lw):
                features = torch.randn(lh * lw, HIDDEN, dtype=torch.bfloat16)
                img_s = self.model.image_start.to(torch.bfloat16)
                img_n = self.model.image_newline.to(torch.bfloat16)
                img_e = self.model.image_end.to(torch.bfloat16)

                types = image_token_types(lh, lw)
                expected = torch.empty((len(types), HIDDEN), dtype=torch.bfloat16)
                expected[types == 0] = img_s
                expected[types == 1] = features
                expected[types == 2] = img_n
                expected[types == 3] = img_e

                actual = dsv4._build_dsv41_image_span(
                    features, lh, lw, img_s, img_n, img_e
                )
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(
                    actual.untyped_storage().nbytes(),
                    actual.numel() * actual.element_size(),
                )

    def test_every_rank_matches_the_replicated_encoder(self):
        # Covers B > TP, B < TP (idle ranks), and grids not divisible by downsample ratio.
        for grids, idle_ranks in (
            ([(7, 10), (12, 12), (4, 5), (9, 14), (3, 3)], 0),
            ([(6, 9), (5, 4)], 2),
        ):
            with self.subTest(grids=grids):
                items = _items(grids)
                expected = self.model._encode_spans(items)
                items_per_rank = [
                    [
                        MultimodalDataItem(
                            modality=Modality.IMAGE,
                            feature=it.feature.clone(),
                            model_specific_data=dict(it.model_specific_data),
                        )
                        for it in items
                    ]
                    for _ in range(4)
                ]
                results = _encode_on_every_rank(
                    self.model, items_per_rank, world_size=4
                )
                for spans, _ in results:
                    for got, want in zip(spans, expected):
                        self.assertTrue(torch.equal(got, want))
                        # Each span owns its storage so gathered buffer is never pinned.
                        self.assertEqual(
                            got.untyped_storage().nbytes(),
                            got.numel() * got.element_size(),
                        )
                encoded = [rank_grids for _, rank_grids in results]
                self.assertEqual(
                    sorted(itertools.chain.from_iterable(encoded)), sorted(grids)
                )
                self.assertEqual(encoded.count([]), idle_ranks)

    def test_deferred_gpu_plan_and_packed_patches_parity_under_dp(self):
        v_cfg = NS(
            vision_patch_size=14,
            vision_downsample_ratio=RATIO,
            vision_max_n_token=1024,
            vision_min_pixels=196,
            vision_max_wh_ratio=None,
        )
        pixels, plan, _, _ = prepare_image_gpu(
            Image.new("RGB", (84, 56), (40, 120, 200)), v_cfg
        )
        gh, gw = plan["height"] // 14, plan["width"] // 14

        def make_batch():
            return [
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=pixels.clone(),
                    model_specific_data={
                        "n_vit_h": gh,
                        "n_vit_w": gw,
                        GPU_PLAN_KEY: dict(plan),
                    },
                ),
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=torch.randint(0, 256, (18, 3, 14, 14), dtype=torch.uint8),
                    model_specific_data={
                        "n_vit_h": 3,
                        "n_vit_w": 6,
                        PACKED_PATCHES_KEY: True,
                    },
                ),
            ]

        torch.manual_seed(7)
        ref_batch = make_batch()
        expected = self.model._encode_spans(ref_batch)
        per_rank = [
            [
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=it.feature.clone(),
                    model_specific_data=dict(it.model_specific_data),
                )
                for it in ref_batch
            ]
            for _ in range(2)
        ]
        results = _encode_on_every_rank(self.model, per_rank, world_size=2)
        for spans, _ in results:
            for got, want in zip(spans, expected):
                self.assertTrue(torch.equal(got, want))

    def test_one_image_is_encoded_on_every_rank_without_a_gather(self):
        items = _items([(8, 11)])
        expected = self.model._encode_spans(items)
        for rank in range(4):
            spans, encoded = _encode(
                self.model,
                items,
                rank=rank,
                world_size=4,
                gather=_no_gather,
                broadcast=_no_broadcast,
            )
            for got, want in zip(spans, expected):
                self.assertTrue(torch.equal(got, want))
            self.assertEqual(encoded, [(8, 11)])

    def test_attention_tp_1_encodes_locally_without_a_gather(self):
        grids = [(7, 10), (4, 5), (9, 14)]
        items = _items(grids)
        expected = self.model._encode_spans(items)
        spans, encoded = _encode(
            self.model,
            items,
            rank=0,
            world_size=1,
            gather=_no_gather,
            broadcast=_no_broadcast,
        )
        for got, want in zip(spans, expected):
            self.assertTrue(torch.equal(got, want))
        self.assertEqual(encoded, grids)

    def test_empty_items_returns_empty_list(self):
        spans, encoded = _encode(
            self.model,
            [],
            rank=0,
            world_size=2,
            gather=_no_gather,
            broadcast=_no_broadcast,
        )
        self.assertEqual(spans, [])
        self.assertEqual(encoded, [])

    def test_pre_embed_feature_move_is_skipped_for_deepseek_v4(self):
        class DeepseekV4ForCausalLM:
            def get_image_feature(self, items):
                return items

        self.assertTrue(
            mm_schedule._can_skip_pre_embed_feature_move(
                DeepseekV4ForCausalLM().get_image_feature
            )
        )

    def test_deferred_cuda_ipc_leases_released_on_non_owners_with_zero_leaks(self):
        for world_size, grids in (
            (2, [(6, 9), (6, 9)]),
            (4, [(7, 10), (4, 5)]),  # B < TP (2 idle ranks)
            (2, [(7, 10), (12, 12), (4, 5), (9, 14)]),  # B > TP
            (2, [(8, 11)]),  # B == 1 unpinned local reconstruct
        ):
            with self.subTest(world_size=world_size, n_items=len(grids)):
                base_items = _items(grids)
                expected = self.model._encode_spans(base_items)
                slices = [
                    _PoolSlice(it.feature.clone(), world_size) for it in base_items
                ]
                items_per_rank = [
                    [
                        _deferred_item(
                            _DeferredIpcProxy(slices[i], rank), grids[i][0], grids[i][1]
                        )
                        for i in range(len(grids))
                    ]
                    for rank in range(world_size)
                ]
                results = _encode_on_every_rank(
                    self.model,
                    items_per_rank,
                    world_size=world_size,
                    transport="cuda_ipc",
                )
                for spans, _ in results:
                    for got, want in zip(spans, expected):
                        self.assertTrue(torch.equal(got, want))
                for idx, sl in enumerate(slices):
                    self.assertFalse(sl.leaked, f"pool slice {idx} leaked")
                    if len(grids) > 1:
                        self.assertEqual(len(sl.reconstructed_ranks), 1)
                        self.assertEqual(
                            len(sl.acknowledged_without_copy_ranks), world_size - 1
                        )
                        owner = sl.reconstructed_ranks[0]
                        for rank in range(world_size):
                            item = items_per_rank[rank][idx]
                            self.assertEqual(
                                item.model_specific_data[DP_ENCODER_RANK_KEY], owner
                            )
                            if rank == owner:
                                self.assertIsInstance(item.feature, torch.Tensor)
                            else:
                                self.assertIsNone(item.feature)
                    else:
                        self.assertEqual(len(sl.reconstructed_ranks), world_size)
                        self.assertEqual(len(sl.acknowledged_without_copy_ranks), 0)

    def test_rank_lockstep_after_embedding_cache_eviction(self):
        """After embedding_cache evicts a pinned deferred item, both single-item and
        mixed-batch re-encodes route to the pinned owner in lockstep across ranks."""
        world_size = 2
        grids = [(6, 9), (6, 9)]
        base_items = _items(grids)
        expected = self.model._encode_spans(base_items)
        slices = [_PoolSlice(it.feature.clone(), world_size) for it in base_items]
        items_per_rank = [
            [
                _deferred_item(
                    _DeferredIpcProxy(slices[i], rank), grids[i][0], grids[i][1]
                )
                for i in range(2)
            ]
            for rank in range(world_size)
        ]

        # Step 1: initial DP encode populates a 2-entry cache on both ranks.
        first = _encode_on_every_rank(
            self.model, items_per_rank, world_size=world_size, transport="cuda_ipc"
        )
        span_bytes = expected[0].numel() * expected[0].element_size()
        caches = [
            MultiModalStaticCache(max_size=span_bytes * 2) for _ in range(world_size)
        ]
        for rank in range(world_size):
            for idx, span in enumerate(first[rank][0]):
                self.assertTrue(
                    caches[rank].set(f"img-{idx}", EmbeddingResult(embedding=span))
                )
        owner0 = items_per_rank[0][0].model_specific_data[DP_ENCODER_RANK_KEY]
        owner1 = items_per_rank[0][1].model_specific_data[DP_ENCODER_RANK_KEY]
        self.assertNotEqual(owner0, owner1)

        # Step 2: inserting img-2 evicts img-0 (LRU) identically on every rank.
        for rank in range(world_size):
            self.assertTrue(
                caches[rank].set(
                    "img-2", EmbeddingResult(embedding=torch.zeros_like(expected[0]))
                )
            )
            self.assertIsNone(caches[rank].get_single("img-0"))
            self.assertIsNotNone(caches[rank].get_single("img-1"))

        # Step 3: single-item re-encode of evicted img-0 broadcasts directly from owner0
        # without re-running multi-image pin planning or LB assignment.
        evicted_only = [[items_per_rank[r][0]] for r in range(world_size)]
        with (
            patch.object(
                dsv4,
                "plan_dp_encoder_item_assignment",
                side_effect=AssertionError(
                    "unexpected pin planning on single-item broadcast"
                ),
            ),
            patch.object(
                dsv4,
                "finalize_dp_encoder_item_pins",
                side_effect=AssertionError(
                    "unexpected pin finalizer on single-item broadcast"
                ),
            ),
        ):
            reencoded = _encode_on_every_rank(
                self.model, evicted_only, world_size=world_size, transport="cuda_ipc"
            )
        for rank in range(world_size):
            self.assertTrue(torch.equal(reencoded[rank][0][0], expected[0]))
            self.assertEqual(len(reencoded[rank][1]), 1 if rank == owner0 else 0)

        # Step 4: mixed re-encode [fresh deferred img-3, evicted pinned img-1] keeps
        # img-1 on owner1 and places img-3 on the other rank without leaking slices.
        fresh_item = _items([(9, 6)])[0]
        expected_fresh = self.model._encode_spans([fresh_item])[0]
        fresh_slice = _PoolSlice(fresh_item.feature.clone(), world_size)
        mixed_per_rank = [
            [
                _deferred_item(_DeferredIpcProxy(fresh_slice, rank), 9, 6),
                items_per_rank[rank][1],
            ]
            for rank in range(world_size)
        ]
        mixed = _encode_on_every_rank(
            self.model, mixed_per_rank, world_size=world_size, transport="cuda_ipc"
        )
        self.assertFalse(fresh_slice.leaked)
        self.assertEqual(len(fresh_slice.reconstructed_ranks), 1)
        self.assertEqual(
            len(fresh_slice.acknowledged_without_copy_ranks), world_size - 1
        )
        for rank in range(world_size):
            self.assertTrue(torch.equal(mixed[rank][0][0], expected_fresh))
            self.assertTrue(torch.equal(mixed[rank][0][1], expected[1]))

    def test_plan_dp_encoder_item_assignment_cpu_transport_early_bypass(self):
        item = _deferred_item(torch.zeros(4, PATCH_DIM), 2, 2)
        with (
            patch(
                "sglang.srt.multimodal.mm_utils.get_mm",
                return_value=NS(mm_feature_transport="cpu"),
            ),
            patch(
                "sglang.srt.multimodal.mm_utils._defers_feature_reconstruction",
                side_effect=AssertionError("unexpected proxy scan on CPU transport"),
            ),
        ):
            lb_assignment, to_pin = plan_dp_encoder_item_assignment(
                [item, item], [4, 4], 2
            )
        self.assertIsNone(to_pin)
        self.assertEqual(lb_assignment[1], [1, 1])

    def test_receive_budget_imports_deferred_vmm_pool_under_receive_consensus(self):
        def make_vmm_proxy():
            return CudaVmmTensorTransportProxy(
                fabric_handle=b"fake-handle",
                posix_socket_path=None,
                allocation_size=4096,
                data_offset=0,
                data_nbytes=64,
                control_offset=64,
                consumer_count=2,
                shape=(4, 4),
                dtype=torch.float32,
            )

        # Success path: backing VMM pool is imported at receive time while feature copy
        # stays deferred; deferred non-VMM (CUDA IPC) proxies stay untouched in the same pass.
        budget = ReceiveFeatureBudget(device_index=0, gpu_budget_bytes=1024)
        ok_proxy = make_vmm_proxy()
        ipc_slice = _PoolSlice(torch.zeros(4, 4), consumer_count=2)
        ipc_proxy = _DeferredIpcProxy(ipc_slice, rank=0)
        imported_devices = []
        ok_out = MultimodalProcessorOutput(
            input_ids=[1, 2],
            mm_items=[
                _deferred_item(ok_proxy, 2, 2, identity_byte=1),
                _deferred_item(ipc_proxy, 2, 2, identity_byte=4),
            ],
        )
        with (
            patch.object(
                ok_proxy, "_pool", side_effect=lambda dev: imported_devices.append(dev)
            ),
            patch.object(
                ok_proxy,
                "reconstruct_on_target_device",
                side_effect=AssertionError("feature copy must remain deferred"),
            ),
        ):
            mm_inputs = budget.materialize(ok_out, requires_mm_token_modalities=False)
        self.assertEqual(imported_devices, [0])
        self.assertIs(mm_inputs.mm_items[0].feature, ok_proxy)
        self.assertIs(mm_inputs.mm_items[1].feature, ipc_proxy)
        self.assertEqual(ipc_slice.total_acks, 0)
        self.assertEqual(budget.live_gpu_bytes, 0)

        # Failure path: pool import failure raises during materialize (receive-time consensus)
        # and releases remaining proxies in the request.
        bad_proxy = make_vmm_proxy()
        trailing_slice = _PoolSlice(torch.zeros(4, 4), consumer_count=1)
        trailing_proxy = _DeferredIpcProxy(trailing_slice, rank=0)
        bad_out = MultimodalProcessorOutput(
            input_ids=[1, 2],
            mm_items=[
                _deferred_item(bad_proxy, 2, 2, identity_byte=2),
                _deferred_item(trailing_proxy, 2, 2, identity_byte=3),
            ],
        )
        with (
            patch.object(
                bad_proxy, "_pool", side_effect=RuntimeError("vmm pool import failed")
            ),
            self.assertRaisesRegex(RuntimeError, "vmm pool import failed"),
        ):
            budget.materialize(bad_out, requires_mm_token_modalities=False)
        self.assertFalse(trailing_slice.leaked)


class TestDeepseekV41DpEncoderDefaultOverride(CustomTestCase):
    def _run_override(self, *, hf_config, **server_args_kwargs):
        args = ServerArgs(model_path="dummy", **server_args_kwargs)
        args._model_config = NS(
            hf_config=hf_config,
            nvfp4_moe_meta=None,
            is_fp4_experts=False,
        )
        return _deepseek_v4_overrides(args, hf_config)

    def _v41_vision_config(self, vision_n_layers=32):
        return NS(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v41",
            vision_n_layers=vision_n_layers,
        )

    def test_default_on_when_attn_tp_gt_1(self):
        out = self._run_override(hf_config=self._v41_vision_config(), tp_size=4)
        self.assertTrue(out.get("mm_enable_dp_encoder"))

        # Hybrid DP attention (tp=8, attn_dp=2 -> attn_tp=4 > 1) still enables DP encoder.
        out_hybrid = self._run_override(
            hf_config=self._v41_vision_config(), tp_size=8, attn_dp_size=2
        )
        self.assertTrue(out_hybrid.get("mm_enable_dp_encoder"))

    def test_explicit_opt_out_preserved(self):
        out = self._run_override(
            hf_config=self._v41_vision_config(),
            tp_size=4,
            mm_enable_dp_encoder=False,
        )
        self.assertNotIn("mm_enable_dp_encoder", out)

    def test_not_enabled_for_tp1_attn_tp1_text_only_or_lm_only(self):
        cases = [
            ("tp1", self._v41_vision_config(), dict(tp_size=1)),
            (
                "attn_tp1",
                self._v41_vision_config(),
                dict(tp_size=4, attn_dp_size=4),
            ),
            (
                "prefill_cp_interleave",
                self._v41_vision_config(),
                dict(tp_size=4, enable_prefill_cp=True, cp_strategy="interleave"),
            ),
            ("no_vision_layers", self._v41_vision_config(0), dict(tp_size=4)),
            (
                "v4_text_only",
                NS(architectures=["DeepseekV4ForCausalLM"], model_type="deepseek_v4"),
                dict(tp_size=4),
            ),
            (
                "language_model_only",
                self._v41_vision_config(),
                dict(tp_size=4, language_model_only=True),
            ),
            (
                "language_only",
                self._v41_vision_config(),
                dict(tp_size=4, language_only=True),
            ),
        ]
        for label, hf_config, kwargs in cases:
            with self.subTest(case=label):
                out = self._run_override(hf_config=hf_config, **kwargs)
                self.assertNotIn("mm_enable_dp_encoder", out)


class TestDeepseekV41ProcessorDeferredMarker(CustomTestCase):
    class _Tokenizer:
        def convert_ids_to_tokens(self, token_id):
            return "<|image|>"

        def convert_tokens_to_ids(self, token):
            return 99

        def encode(self, text):
            return [1, 99, 2]

        def decode(self, ids):
            return "<|image|>"

    def _make_processor(
        self,
        *,
        dp_encoder: bool,
        cache_mb: int,
        enable_streaming_session: bool = False,
    ):
        args = ServerArgs(
            model_path="dummy",
            mm_enable_dp_encoder=dp_encoder,
            mm_preprocess_cache_size_mb=cache_mb,
            image_processor_backend="pil",
            mm_process_config={},
            enable_streaming_session=enable_streaming_session,
        )
        publish(args, role="tokenizer")
        values = {
            "architectures": ["DeepseekV4ForCausalLM"],
            "model_type": "deepseek_v41",
            "image_token_id": 99,
            "vision_patch_size": 14,
            "vision_downsample_ratio": RATIO,
            "vision_max_n_token": 1024,
            "vision_min_pixels": 196,
            "vision_max_wh_ratio": None,
        }
        hf_config = NS(**values, to_dict=lambda: values)
        proc = DeepseekV41ImageProcessor(hf_config, args, self._Tokenizer(), "default")
        self.addCleanup(proc.shutdown)
        self.addCleanup(reset_context)
        return proc

    def _png_data_url(self) -> str:
        buf = io.BytesIO()
        Image.new("RGB", (56, 56), (20, 80, 160)).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def test_defer_marker_and_pad_values_follow_transport_and_dp_flag(self):
        png_url = self._png_data_url()
        orig_to = torch.Tensor.to

        def cpu_safe_to(self_t, *args, **kwargs):
            if (
                args and isinstance(args[0], torch.device) and args[0].type == "cuda"
            ) or (
                isinstance(kwargs.get("device"), torch.device)
                and kwargs["device"].type == "cuda"
            ):
                return self_t
            return orig_to(self_t, *args, **kwargs)

        for path, cache_mb in (("uncached", 0), ("cached", 16)):
            for (
                keep_on_device,
                dp_encoder,
                streaming_session,
                session_params,
                expected,
            ) in (
                (True, True, False, None, True),
                (
                    True,
                    True,
                    True,
                    None,
                    True,
                ),  # regular request on streaming server stays deferred
                (
                    True,
                    True,
                    True,
                    {"id": "sess-1"},
                    False,
                ),  # session turn stays shareable for fork
                (True, False, False, None, False),
                (False, True, False, None, False),
            ):
                with self.subTest(
                    path=path,
                    keep_on_device=keep_on_device,
                    dp_encoder=dp_encoder,
                    streaming_session=streaming_session,
                    has_session=session_params is not None,
                ):
                    proc = self._make_processor(
                        dp_encoder=dp_encoder,
                        cache_mb=cache_mb,
                        enable_streaming_session=streaming_session,
                    )
                    request_obj = GenerateReqInput(
                        input_ids=[1, 99, 2], session_params=session_params
                    )
                    # avoid real CUDA calls on CPU-only unit test hosts
                    with (
                        patch.object(
                            type(proc),
                            "keep_mm_features_on_device",
                            new_callable=PropertyMock,
                            return_value=keep_on_device,
                        ),
                        patch.object(torch.Tensor, "to", cpu_safe_to),
                    ):
                        out = asyncio.run(
                            proc.process_mm_data_async(
                                [png_url], [1, 99, 2], request_obj
                            )
                        )
                    self.assertEqual(len(out.mm_items), 1)
                    item = out.mm_items[0]
                    self.assertEqual(
                        bool(
                            item.model_specific_data.get(
                                DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY, False
                            )
                        ),
                        expected,
                    )
                    if expected:
                        # hash and pad_value must already exist before cuda_vmm/ipc wrapping
                        self.assertIsNotNone(item.hash)
                        self.assertIsNotNone(item.pad_value)
                    if streaming_session and session_params is not None:
                        # simulate GPU proxy delivery + fork after cache hit (encoder skipped)
                        sl = _PoolSlice(item.feature.clone(), consumer_count=1)
                        item.feature = _DeferredIpcProxy(sl, rank=0)
                        with patch("torch.cuda.current_device", return_value=0):
                            mm_inputs = MultimodalInputs.from_processor_output(out)
                        forked = Session._fork_media(
                            mm_inputs,
                            end=len(out.input_ids),
                            fork_len=len(out.input_ids),
                        )
                        self.assertIsNotNone(forked)
                        self.assertFalse(forked.mm_items[0].has_cuda_ipc_proxy())
                        self.assertIsInstance(forked.mm_items[0].feature, torch.Tensor)


if __name__ == "__main__":
    unittest.main()
