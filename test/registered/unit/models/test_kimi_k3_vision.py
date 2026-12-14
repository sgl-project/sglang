import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from sglang.srt.layers.attention.vision import (
    prepare_flashinfer_cudnn_vision_attention_metadata,
)
from sglang.srt.models.kimi_k3 import KimiK3ForConditionalGeneration
from sglang.srt.models.kimi_k3_vl import (
    KimiK3VisionTower,
    sdpa_varlen_attention,
)
from sglang.srt.multimodal.mm_utils import (
    run_dp_sharded_mrope_vision_model,
    run_dp_sharded_vision_model_on_items,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    DP_ENCODER_RANK_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


def test_kimi_k3_sdpa_reuses_prepared_segment_bounds():
    class SeqlensThatMustNotSync:
        def tolist(self):
            raise AssertionError("prepared segment bounds must avoid tensor.tolist()")

    q = torch.randn(4, 1, 8)
    k = torch.randn(4, 1, 8)
    v = torch.randn(4, 1, 8)
    bounds = ((0, 2), (2, 4))
    expected = sdpa_varlen_attention(q, k, v, torch.tensor([0, 2, 4]))
    actual = sdpa_varlen_attention(
        q,
        k,
        v,
        SeqlensThatMustNotSync(),
        segment_bounds=bounds,
    )

    assert torch.equal(actual, expected)


def test_kimi_k3_vision_tower_reuses_prepared_forward_metadata(monkeypatch):
    config = SimpleNamespace(
        patch_size=2,
        init_pos_emb_height=2,
        init_pos_emb_width=2,
        init_pos_emb_time=1,
        pos_emb_type="divided_fixed",
        pos_emb_interpolation_mode="bilinear",
        patch_embed_proj_bias=False,
        merge_kernel_size=(1, 1),
        merge_type="sd2_tpool",
        vt_hidden_size=8,
        vt_num_attention_heads=1,
        vt_num_hidden_layers=0,
        num_hidden_layers=0,
        vt_intermediate_size=16,
        qkv_hidden_size=8,
        norm_type="rmsnorm",
        activation_func="gelu_pytorch_tanh",
        attn_bias=False,
        linear_bias=False,
    )
    tower = KimiK3VisionTower(config).eval()
    pixel_values = torch.randn(4, 3, 2, 2)
    grid_thws = torch.tensor([[1, 2, 2]])
    grid_thw_list = ((1, 2, 2),)
    reference = tower(pixel_values, grid_thws)
    metadata = tower.prepare_forward_metadata(
        grid_thws,
        grid_thw_list=grid_thw_list,
        total_tokens=pixel_values.shape[0],
        dtype=pixel_values.dtype,
    )
    assert metadata.position_embeddings is not None

    def fail_reprepare(**_):
        raise AssertionError("forward metadata must be reused")

    def fail_position_recompute(*_args, **_kwargs):
        raise AssertionError("prepared position embeddings must be reused")

    monkeypatch.setattr(tower.encoder, "prepare_forward_metadata", fail_reprepare)
    monkeypatch.setattr(
        tower.patch_embed.pos_emb,
        "position_embeddings",
        fail_position_recompute,
    )
    actual = tower(
        pixel_values,
        grid_thws,
        grid_thw_list=grid_thw_list,
        forward_metadata=metadata,
    )

    assert len(actual) == len(reference) == 1
    torch.testing.assert_close(actual[0], reference[0], rtol=0, atol=0, equal_nan=True)


def test_flashinfer_cudnn_metadata_uses_bucketed_element_indptrs():
    metadata = prepare_flashinfer_cudnn_vision_attention_metadata(
        torch.tensor([0, 480, 1200], dtype=torch.int32),
        device=torch.device("cpu"),
        elem_per_token=1536,
    )

    expected_indptr = torch.tensor(
        [0, 480 * 1536, 1200 * 1536] + [1200 * 1536] * 6,
        dtype=torch.int32,
    )
    assert torch.equal(metadata.packed_indptrs, expected_indptr.repeat(3))
    assert metadata.sequence_lengths.flatten().tolist() == [480, 720] + [0] * 6
    assert metadata.flashinfer_max_seqlen == 4096


class _MockSharedGroup:
    def __init__(self, world_size: int):
        self.world_size = world_size
        self.barrier = threading.Barrier(world_size, timeout=5.0)
        self.gather_slots: list[torch.Tensor | None] = [None] * world_size
        self.broadcast_buf: torch.Tensor | None = None
        self.all_gather_calls = 0
        self.broadcast_calls: list[tuple[int, int]] = []
        self._lock = threading.Lock()


class _MockGroupCoordinator:
    def __init__(self, rank_in_group: int, shared: _MockSharedGroup):
        self.rank_in_group = rank_in_group
        self.world_size = shared.world_size
        self._shared = shared

    def all_gather(self, input_: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self._shared.gather_slots[self.rank_in_group] = input_.clone()
        with self._shared._lock:
            self._shared.all_gather_calls += 1
        self._shared.barrier.wait()
        gathered = torch.cat(self._shared.gather_slots, dim=dim)
        self._shared.barrier.wait()
        return gathered

    def broadcast(self, input_: torch.Tensor, src: int = 0) -> torch.Tensor:
        # GroupCoordinator.broadcast expects src to be a group-local rank.
        assert 0 <= src < self.world_size, f"Invalid local src rank ({src})"
        with self._shared._lock:
            self._shared.broadcast_calls.append((self.rank_in_group, src))
        if self.rank_in_group == src:
            self._shared.broadcast_buf = input_.clone()
        self._shared.barrier.wait()
        if self.rank_in_group != src:
            assert self._shared.broadcast_buf is not None
            input_.copy_(self._shared.broadcast_buf)
        self._shared.barrier.wait()
        return input_


class _ForbiddenGroup:
    def __init__(self, world_size: int, name: str):
        self.world_size = world_size
        self.rank_in_group = 0
        self.name = name

    def all_gather(self, *_args, **_kwargs):
        raise AssertionError(f"{self.name}.all_gather must not be called")

    def broadcast(self, *_args, **_kwargs):
        raise AssertionError(f"{self.name}.broadcast must not be called")


class _DeterministicK3VisionTower(nn.Module):
    merge_kernel_size = (2, 2)
    device = torch.device("cpu")

    def __init__(self, hidden_size: int = 8):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.hidden_size = hidden_size
        self.patch_embed = SimpleNamespace(
            proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        *,
        grid_hw: torch.Tensor,
        max_seqlen: int,
        grid_thw_list: list[list[int]],
    ) -> list[torch.Tensor]:
        assert grid_hw.shape == (len(grid_thw_list), 3)
        assert max_seqlen == max(t * h * w for t, h, w in grid_thw_list)
        merge_h, merge_w = self.merge_kernel_size
        outputs = []
        offset = 0
        for t, h, w in grid_thw_list:
            n_patches = t * h * w
            img = pixel_values[offset : offset + n_patches]
            offset += n_patches
            img = img.reshape(
                t, h // merge_h, merge_h, w // merge_w, merge_w, self.hidden_size
            )
            img = (
                img.mean(dim=0)
                .permute(0, 2, 1, 3, 4)
                .reshape(
                    (h // merge_h) * (w // merge_w),
                    merge_h * merge_w,
                    self.hidden_size,
                )
            )
            outputs.append(img)
        assert offset == pixel_values.shape[0]
        return outputs


def _parallel_topology_override(
    *,
    tp_size: int,
    attn_dp_size: int,
    attn_cp_size: int,
    attn_tp_size: int,
    tp_group,
    attn_cp_group,
    attn_tp_group,
):
    return get_parallel().override(
        tp_size=tp_size,
        tp_rank=0,
        tp_group=tp_group,
        attn_dp_size=attn_dp_size,
        attn_dp_rank=0,
        attn_cp_size=attn_cp_size,
        attn_cp_rank=0,
        attn_cp_group=attn_cp_group,
        attn_tp_size=attn_tp_size,
        attn_tp_rank=0,
        attn_tp_group=attn_tp_group,
        moe_ep_size=1,
        moe_ep_rank=0,
        moe_ep_group=None,
        moe_dp_size=1,
        moe_tp_size=tp_size,
    )


def test_kimi_k3_resolve_vision_dp_group_topologies():
    # TP2xCP2 (attn_dp=1, attn_tp=1) -> shard across tp_group.
    tp2 = _ForbiddenGroup(world_size=2, name="tp2")
    cp2 = _ForbiddenGroup(world_size=2, name="cp2")
    attn_tp1 = _ForbiddenGroup(world_size=1, name="attn_tp1")
    with _parallel_topology_override(
        tp_size=2,
        attn_dp_size=1,
        attn_cp_size=2,
        attn_tp_size=1,
        tp_group=tp2,
        attn_cp_group=cp2,
        attn_tp_group=attn_tp1,
    ):
        assert KimiK3ForConditionalGeneration._resolve_vision_dp_group() is tp2

    # TP4xCP2 (attn_dp=1, attn_tp=2) -> shard across full tp_group.
    tp4 = _ForbiddenGroup(world_size=4, name="tp4")
    attn_tp2 = _ForbiddenGroup(world_size=2, name="attn_tp2")
    with _parallel_topology_override(
        tp_size=4,
        attn_dp_size=1,
        attn_cp_size=2,
        attn_tp_size=2,
        tp_group=tp4,
        attn_cp_group=cp2,
        attn_tp_group=attn_tp2,
    ):
        assert KimiK3ForConditionalGeneration._resolve_vision_dp_group() is tp4

    # TP4xDP2xCP2 (attn_dp=2, attn_tp=1) -> shard across attn_cp_group only,
    # never tp_group, to avoid cross-DP deadlocks.
    with _parallel_topology_override(
        tp_size=4,
        attn_dp_size=2,
        attn_cp_size=2,
        attn_tp_size=1,
        tp_group=tp4,
        attn_cp_group=cp2,
        attn_tp_group=attn_tp1,
    ):
        resolved = KimiK3ForConditionalGeneration._resolve_vision_dp_group()
        assert resolved is cp2
        assert resolved is not tp4

    # TP8xDP2xCP2 (attn_dp=2, attn_tp=2) -> keep default attn_tp_group (None).
    tp8 = _ForbiddenGroup(world_size=8, name="tp8")
    with _parallel_topology_override(
        tp_size=8,
        attn_dp_size=2,
        attn_cp_size=2,
        attn_tp_size=2,
        tp_group=tp8,
        attn_cp_group=cp2,
        attn_tp_group=attn_tp2,
    ):
        assert KimiK3ForConditionalGeneration._resolve_vision_dp_group() is None

    # attn_cp=1 -> keep default attn_tp_group behavior (None).
    cp1 = _ForbiddenGroup(world_size=1, name="cp1")
    with _parallel_topology_override(
        tp_size=2,
        attn_dp_size=1,
        attn_cp_size=1,
        attn_tp_size=2,
        tp_group=tp2,
        attn_cp_group=cp1,
        attn_tp_group=attn_tp2,
    ):
        assert KimiK3ForConditionalGeneration._resolve_vision_dp_group() is None

    tp1 = _ForbiddenGroup(world_size=1, name="tp1")
    with _parallel_topology_override(
        tp_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        attn_tp_size=1,
        tp_group=tp1,
        attn_cp_group=cp1,
        attn_tp_group=attn_tp1,
    ):
        assert KimiK3ForConditionalGeneration._resolve_vision_dp_group() is None


def test_kimi_k3_vit_dp_sharding_tp2_cp2_multi_image():
    torch.manual_seed(0)
    tower = _DeterministicK3VisionTower(hidden_size=8)
    # Patch counts: [16, 16, 8, 8] -> 2 images per rank; temporal pooling on
    # image 1 makes rank output token counts uneven (6 vs 4) to exercise padding.
    grid_thw_list = [[1, 4, 4], [2, 2, 4], [1, 2, 4], [1, 4, 2]]
    per_image_features = [
        torch.randn(t * h * w, tower.hidden_size, dtype=torch.float32)
        for t, h, w in grid_thw_list
    ]

    # Single-rank reference (no sharding).
    with _parallel_topology_override(
        tp_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        attn_tp_size=1,
        tp_group=_ForbiddenGroup(1, "tp1"),
        attn_cp_group=_ForbiddenGroup(1, "cp1"),
        attn_tp_group=_ForbiddenGroup(1, "attn_tp1"),
    ):
        reference = run_dp_sharded_mrope_vision_model(
            tower,
            None,
            grid_thw_list,
            rope_type="rope_2d",
            pool_temporal_dimension=True,
            pass_grid_thw_list=True,
            load_local_pixel_values=lambda idxs: torch.cat(
                [per_image_features[i] for i in idxs], dim=0
            ),
            pixel_values_device=torch.device("cpu"),
            pixel_values_dtype=torch.float32,
        )

    shared_tp = _MockSharedGroup(world_size=2)
    rank_groups = [_MockGroupCoordinator(r, shared_tp) for r in range(2)]
    loaded_by_rank: dict[int, list[int]] = {}

    def run_rank(rank: int) -> torch.Tensor:
        def load_local(idxs: list[int]) -> torch.Tensor:
            loaded_by_rank[rank] = list(idxs)
            return torch.cat([per_image_features[i] for i in idxs], dim=0)

        return run_dp_sharded_mrope_vision_model(
            tower,
            None,
            grid_thw_list,
            rope_type="rope_2d",
            pool_temporal_dimension=True,
            pass_grid_thw_list=True,
            load_local_pixel_values=load_local,
            pixel_values_device=torch.device("cpu"),
            pixel_values_dtype=torch.float32,
            dp_group=rank_groups[rank],
        )

    # Confirm TP2xCP2 resolves to tp_group and never touches attn_tp_group.
    with _parallel_topology_override(
        tp_size=2,
        attn_dp_size=1,
        attn_cp_size=2,
        attn_tp_size=1,
        tp_group=rank_groups[0],
        attn_cp_group=_ForbiddenGroup(2, "cp2"),
        attn_tp_group=_ForbiddenGroup(1, "attn_tp1"),
    ):
        assert (
            KimiK3ForConditionalGeneration._resolve_vision_dp_group() is rank_groups[0]
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_rank, r) for r in range(2)]
            outputs = [f.result() for f in futures]

    assert len(loaded_by_rank[0]) == 2
    assert len(loaded_by_rank[1]) == 2
    assert set(loaded_by_rank[0]).isdisjoint(loaded_by_rank[1])
    assert set(loaded_by_rank[0]) | set(loaded_by_rank[1]) == {0, 1, 2, 3}
    assert shared_tp.all_gather_calls == 2
    assert shared_tp.broadcast_calls == []
    for out in outputs:
        assert torch.equal(out, reference)


def test_kimi_k3_vit_dp_sharding_tp2_cp2_single_image_broadcast():
    torch.manual_seed(1)
    tower = _DeterministicK3VisionTower(hidden_size=8)
    grid_thw_list = [[2, 4, 4]]
    image_feature = torch.randn(32, tower.hidden_size, dtype=torch.float32)

    with _parallel_topology_override(
        tp_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        attn_tp_size=1,
        tp_group=_ForbiddenGroup(1, "tp1"),
        attn_cp_group=_ForbiddenGroup(1, "cp1"),
        attn_tp_group=_ForbiddenGroup(1, "attn_tp1"),
    ):
        reference = run_dp_sharded_mrope_vision_model(
            tower,
            None,
            grid_thw_list,
            rope_type="rope_2d",
            pool_temporal_dimension=True,
            pass_grid_thw_list=True,
            load_local_pixel_values=lambda _idxs: image_feature,
            pixel_values_device=torch.device("cpu"),
            pixel_values_dtype=torch.float32,
        )

    shared_tp = _MockSharedGroup(world_size=2)
    rank_groups = [_MockGroupCoordinator(r, shared_tp) for r in range(2)]
    loaded_by_rank: dict[int, list[int]] = {0: [], 1: []}
    tower_calls_by_rank: dict[int, int] = {0: 0, 1: 0}

    def run_rank(rank: int) -> torch.Tensor:
        def load_local(idxs: list[int]) -> torch.Tensor:
            loaded_by_rank[rank].extend(idxs)
            return image_feature

        class _CountingTower(_DeterministicK3VisionTower):
            def forward(self, *args, **kwargs):
                tower_calls_by_rank[rank] += 1
                return super().forward(*args, **kwargs)

        return run_dp_sharded_mrope_vision_model(
            _CountingTower(hidden_size=8),
            None,
            grid_thw_list,
            rope_type="rope_2d",
            pool_temporal_dimension=True,
            pass_grid_thw_list=True,
            load_local_pixel_values=load_local,
            pixel_values_device=torch.device("cpu"),
            pixel_values_dtype=torch.float32,
            dp_group=rank_groups[rank],
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_rank, r) for r in range(2)]
        outputs = [f.result() for f in futures]

    assert loaded_by_rank == {0: [0], 1: []}
    assert tower_calls_by_rank == {0: 1, 1: 0}
    assert shared_tp.all_gather_calls == 0
    assert sorted(shared_tp.broadcast_calls) == [(0, 0), (1, 0)]
    for out in outputs:
        assert torch.equal(out, reference)


def test_run_dp_sharded_vision_model_on_items_pins_deferred_leases_on_dp_group():
    torch.manual_seed(2)
    tower = _DeterministicK3VisionTower(hidden_size=8)
    grid_thw_list = [[1, 4, 4], [1, 4, 4]]
    per_image_features = [
        torch.randn(16, tower.hidden_size, dtype=torch.float32) for _ in range(2)
    ]

    class _DummyDeferredProxy(CudaIpcTensorTransportProxy):
        def __init__(self, idx: int):
            self.idx = idx
            self.released = False

        def release_without_reconstruction(self):
            self.released = True

    shared_tp = _MockSharedGroup(world_size=2)
    rank_groups = [_MockGroupCoordinator(r, shared_tp) for r in range(2)]
    proxies: dict[int, list[_DummyDeferredProxy]] = {
        r: [_DummyDeferredProxy(i) for i in range(2)] for r in range(2)
    }
    rank_items: dict[int, list[SimpleNamespace]] = {
        r: [
            SimpleNamespace(
                feature=proxies[r][i],
                model_specific_data={DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: True},
            )
            for i in range(2)
        ]
        for r in range(2)
    }

    def run_rank(rank: int) -> torch.Tensor:
        return run_dp_sharded_vision_model_on_items(
            rank_items[rank],
            tower,
            grid_thw_list,
            rope_type="rope_2d",
            pool_temporal_dimension=True,
            pass_grid_thw_list=True,
            load_local_pixel_values=lambda idxs: torch.cat(
                [per_image_features[i] for i in idxs], dim=0
            ),
            pixel_values_device=torch.device("cpu"),
            pixel_values_dtype=torch.float32,
            dp_group=rank_groups[rank],
        )

    with (
        _parallel_topology_override(
            tp_size=2,
            attn_dp_size=1,
            attn_cp_size=2,
            attn_tp_size=1,
            tp_group=rank_groups[0],
            attn_cp_group=_ForbiddenGroup(2, "cp2"),
            attn_tp_group=_ForbiddenGroup(1, "attn_tp1"),
        ),
        patch(
            "sglang.srt.multimodal.mm_utils.get_mm",
            return_value=SimpleNamespace(mm_feature_transport="cuda_ipc"),
        ),
    ):
        with ThreadPoolExecutor(max_workers=2) as pool:
            outputs = [f.result() for f in [pool.submit(run_rank, r) for r in range(2)]]

    assert torch.equal(outputs[0], outputs[1])
    # Each item is pinned to a single owner rank; the non-owner rank releases its proxy.
    for img_idx in range(2):
        owner_r0 = rank_items[0][img_idx].model_specific_data[DP_ENCODER_RANK_KEY]
        owner_r1 = rank_items[1][img_idx].model_specific_data[DP_ENCODER_RANK_KEY]
        assert owner_r0 == owner_r1
        assert owner_r0 in (0, 1)
        non_owner = 1 - owner_r0
        assert rank_items[non_owner][img_idx].feature is None
        assert proxies[non_owner][img_idx].released is True
        assert rank_items[owner_r0][img_idx].feature is proxies[owner_r0][img_idx]
        assert proxies[owner_r0][img_idx].released is False


def test_kimi_k3_get_image_feature_routes_dp_group_by_topology():
    model = KimiK3ForConditionalGeneration.__new__(KimiK3ForConditionalGeneration)
    nn.Module.__init__(model)
    model.use_data_parallel = True
    model.vision_tower = _DeterministicK3VisionTower(hidden_size=8)
    model.mm_projector = nn.Identity()

    item = SimpleNamespace(
        feature=torch.randn(16, 8, dtype=torch.float32),
        model_specific_data={"image_grid_thw": torch.tensor([[1, 4, 4]])},
    )

    # TP2xCP2 -> get_image_feature passes tp_group.
    tp2 = _ForbiddenGroup(world_size=2, name="tp2")
    cp2 = _ForbiddenGroup(world_size=2, name="cp2")
    attn_tp1 = _ForbiddenGroup(world_size=1, name="attn_tp1")
    captured_dp_groups = []

    def _capture_runner(*_args, **kwargs):
        captured_dp_groups.append(kwargs.get("dp_group"))
        return torch.zeros((4, 4, 8), dtype=torch.float32)

    with (
        _parallel_topology_override(
            tp_size=2,
            attn_dp_size=1,
            attn_cp_size=2,
            attn_tp_size=1,
            tp_group=tp2,
            attn_cp_group=cp2,
            attn_tp_group=attn_tp1,
        ),
        patch(
            "sglang.srt.multimodal.mm_utils.run_dp_sharded_vision_model_on_items",
            side_effect=_capture_runner,
        ),
    ):
        model.get_image_feature([item])
    assert captured_dp_groups == [tp2]

    # TP4xDP2xCP2 -> get_image_feature passes attn_cp_group, not tp_group.
    tp4 = _ForbiddenGroup(world_size=4, name="tp4")
    captured_dp_groups.clear()
    with (
        _parallel_topology_override(
            tp_size=4,
            attn_dp_size=2,
            attn_cp_size=2,
            attn_tp_size=1,
            tp_group=tp4,
            attn_cp_group=cp2,
            attn_tp_group=attn_tp1,
        ),
        patch(
            "sglang.srt.multimodal.mm_utils.run_dp_sharded_vision_model_on_items",
            side_effect=_capture_runner,
        ),
    ):
        model.get_image_feature([item])
    assert captured_dp_groups == [cp2]

    # attn_cp=1 -> get_image_feature leaves dp_group=None and falls back to
    # parallel.attn_tp_group without touching tp_group.
    broadcast_srcs = []

    class _AttnTpBroadcastGroup:
        world_size = 2
        rank_in_group = 0

        def all_gather(self, *_args, **_kwargs):
            raise AssertionError("single image must use broadcast")

        def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
            broadcast_srcs.append(src)
            return tensor

    with (
        _parallel_topology_override(
            tp_size=2,
            attn_dp_size=1,
            attn_cp_size=1,
            attn_tp_size=2,
            tp_group=tp2,
            attn_cp_group=_ForbiddenGroup(1, "cp1"),
            attn_tp_group=_AttnTpBroadcastGroup(),
        ),
        patch(
            "sglang.srt.multimodal.mm_utils.get_mm",
            return_value=SimpleNamespace(mm_feature_transport="cpu"),
        ),
    ):
        out = model.get_image_feature([item])

    assert broadcast_srcs == [0]
    assert out.shape == (4, 4, 8)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
