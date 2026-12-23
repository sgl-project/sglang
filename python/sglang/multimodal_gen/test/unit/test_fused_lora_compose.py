# SPDX-License-Identifier: Apache-2.0
"""Fused-layer LoRA groups: stack-vs-compose decision, loader wiring, IPC resolution."""

import os
import tempfile
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTArchConfig
from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import (
    MergedColumnParallelLinearWithLoRA,
    QKVParallelLinearWithLoRA,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
    LoRAPipeline,
    _store_fused_lora_groups,
    stack_or_compose_fused_lora,
    swap_peft_swiglu_fc1_lora_b,
)
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    _resolve_lora_ipc_layer_dict_key,
)

_TP_RANK_PATCH = "sglang.multimodal_gen.runtime.layers.lora.linear.get_tp_rank"
_LOCAL_DEVICE_PATCH = (
    "sglang.multimodal_gen.runtime.layers.lora.linear.get_local_torch_device"
)

# GQA-like fused layout: unequal q/k/v sections.
OUTPUT_SIZES = [8, 2, 2]
IN_DIM = 4


def _make_ab_lists(ranks: list[int]):
    a_list, b_list = [], []
    for index, rank in enumerate(ranks):
        torch.manual_seed(100 + index * 10 + rank)
        a_list.append(torch.randn(rank, IN_DIM))
        b_list.append(torch.randn(OUTPUT_SIZES[index], rank))
    return a_list, b_list


def _make_mock_process_group() -> dist.ProcessGroup:
    # Create a mock object that mimics a ProcessGroup
    mock_process_group = MagicMock(spec=dist.ProcessGroup)

    mock_process_group.rank.return_value = 0
    mock_process_group.size.return_value = 1

    return mock_process_group


def _reference_delta(x, a_list, b_list, adapter_alpha):
    out = torch.zeros(*x.shape[:-1], sum(OUTPUT_SIZES))
    row = 0
    for a, b in zip(a_list, b_list):
        scale = 1.0 if adapter_alpha is None else adapter_alpha / a.shape[0]
        out[..., row : row + b.shape[0]] = (x @ a.T @ b.T) * scale
        row += b.shape[0]
    return out


def test_compose_unequal_sections_matches_reference():
    a_list, b_list = _make_ab_lists([2, 3, 1])
    a_2d, b_2d, fused_alpha = stack_or_compose_fused_lora(a_list, b_list, 4)
    assert a_2d.shape == (6, IN_DIM)
    assert b_2d.shape == (sum(OUTPUT_SIZES), 6)
    assert fused_alpha == 6

    x = torch.randn(5, IN_DIM)
    torch.testing.assert_close(
        x @ a_2d.T @ b_2d.T,
        _reference_delta(x, a_list, b_list, 4),
        rtol=1e-5,
        atol=1e-5,
    )


def test_fused_sections_preserve_per_layer_alpha():
    a_list, b_list = _make_ab_lists([2, 3, 1])
    alphas = [2, 6, 1]
    pending = defaultdict(dict)
    for index, (lora_a, lora_b, alpha) in enumerate(zip(a_list, b_list, alphas)):
        pending["attn.qkv.lora_A"][index] = lora_a
        pending["attn.qkv.lora_B"][index] = lora_b
        pending["attn.qkv.alpha"][index] = torch.tensor(alpha)

    adapter = {}
    _store_fused_lora_groups(adapter, pending, adapter_alpha=4, device="cpu")

    x = torch.randn(5, IN_DIM)
    actual = x @ adapter["attn.qkv.lora_A"].T @ adapter["attn.qkv.lora_B"].T
    expected = torch.cat(
        [
            (x @ lora_a.T @ lora_b.T) * (alpha / lora_a.shape[0])
            for lora_a, lora_b, alpha in zip(a_list, b_list, alphas)
        ],
        dim=-1,
    )
    assert adapter["attn.qkv.alpha"].item() == sum(a.shape[0] for a in a_list)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_stack_kept_for_equal_sections():
    torch.manual_seed(0)
    a_list = [torch.randn(2, IN_DIM) for _ in range(2)]
    b_list = [torch.randn(4, 2) for _ in range(2)]
    a, b, fused_alpha = stack_or_compose_fused_lora(a_list, b_list, 4)
    assert a.shape == (2, 2, IN_DIM)
    assert b.shape == (2, 4, 2)
    assert fused_alpha is None
    torch.testing.assert_close(a[0], a_list[0])
    torch.testing.assert_close(b[1], b_list[1])


class _FakeMergedLinear(MergedColumnParallelLinear):
    def __init__(
        self,
        output_sizes: list[int],
        in_dim: int,
        weight: torch.Tensor | None = None,
        output_partition_sizes: list[int] | None = None,
    ):

        super().__init__(
            in_dim, output_sizes, False, tp_group=_make_mock_process_group()
        )
        self.output_sizes = output_sizes
        self.output_partition_sizes = (
            output_partition_sizes
            if output_partition_sizes is not None
            else output_sizes
        )

        if weight is None:
            weight = torch.randn(sum(output_sizes), in_dim)
        self.weight = torch.nn.Parameter(weight)


def _make_layer() -> MergedColumnParallelLinear:
    torch.manual_seed(0)
    return MergedColumnParallelLinearWithLoRA(_FakeMergedLinear(OUTPUT_SIZES, IN_DIM))


def _set_composed(layer, a_list, b_list, adapter_alpha, merge_weights=False):
    a_2d, b_2d, fused_alpha = stack_or_compose_fused_lora(a_list, b_list, adapter_alpha)
    layer.lora_rank = fused_alpha
    layer.lora_alpha = fused_alpha
    layer.set_lora_weights(a_2d, b_2d, merge_weights=merge_weights)


def test_unmerged_forward_applies_composed_pair():
    layer = _make_layer()
    base_weight = layer.base_layer.weight.detach().clone()
    a_list, b_list = _make_ab_lists([2, 3, 1])
    _set_composed(layer, a_list, b_list, 4)

    assert not layer.merged
    assert not layer.disable_lora

    x = torch.randn(5, IN_DIM)
    with patch(_TP_RANK_PATCH, return_value=0):
        out, _ = layer.forward(x)
    expected = x @ base_weight.T + _reference_delta(x, a_list, b_list, 4)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def test_merge_writes_section_rows_and_unmerge_restores():
    layer = _make_layer()
    base_weight = layer.base_layer.weight.detach().clone()
    a_list, b_list = _make_ab_lists([2, 2, 2])
    with (
        patch(_TP_RANK_PATCH, return_value=0),
        patch(_LOCAL_DEVICE_PATCH, return_value=torch.device("cpu")),
    ):
        _set_composed(layer, a_list, b_list, 4, merge_weights=True)

    assert layer.merged
    merged = layer.base_layer.weight.detach().cpu()
    row = 0
    for a, b in zip(a_list, b_list):
        expected_rows = base_weight[row : row + b.shape[0]] + (4 / a.shape[0]) * (b @ a)
        torch.testing.assert_close(
            merged[row : row + b.shape[0]], expected_rows, rtol=1e-5, atol=1e-5
        )
        row += b.shape[0]

    with patch(_TP_RANK_PATCH, return_value=0):
        layer.unmerge_lora_weights()
    torch.testing.assert_close(layer.base_layer.weight.detach().cpu(), base_weight)


def test_composed_pair_shards_correctly_under_mock_tp():
    tp_size = 2
    a_list, b_list = _make_ab_lists([2, 3, 1])
    a_2d, b_2d, fused_alpha = stack_or_compose_fused_lora(a_list, b_list, 4)
    torch.manual_seed(0)
    full_weight = torch.randn(sum(OUTPUT_SIZES), IN_DIM)
    x = torch.randn(5, IN_DIM)
    expected = x @ full_weight.T + _reference_delta(x, a_list, b_list, 4)

    part_sizes = [size // tp_size for size in OUTPUT_SIZES]
    rank_outputs = []
    for tp_rank in range(tp_size):
        local_rows = []
        for index, (size, part) in enumerate(zip(OUTPUT_SIZES, part_sizes)):
            row = sum(OUTPUT_SIZES[:index]) + tp_rank * part
            local_rows.append(full_weight[row : row + part])
        layer = MergedColumnParallelLinearWithLoRA(
            _FakeMergedLinear(
                OUTPUT_SIZES,
                IN_DIM,
                weight=torch.cat(local_rows, dim=0),
                output_partition_sizes=part_sizes,
            )
        )
        layer.lora_rank = fused_alpha
        layer.lora_alpha = fused_alpha
        layer.set_lora_weights(a_2d, b_2d, merge_weights=False)
        with patch(_TP_RANK_PATCH, return_value=tp_rank):
            out, _ = layer.forward(x)
        rank_outputs.append(out)

    # All-gather equivalent: stitch each section's rank slices back together.
    stitched = []
    for index, part in enumerate(part_sizes):
        local_col = sum(part_sizes[:index])
        stitched.append(
            torch.cat(
                [out[..., local_col : local_col + part] for out in rank_outputs],
                dim=-1,
            )
        )
    torch.testing.assert_close(
        torch.cat(stitched, dim=-1), expected, rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("tp_size", [1, 2])
def test_qkv_layer_shards_fused_lora_b(tp_size):
    """QKV LoRA must accept a fused B, shard q, and replicate GQA kv heads."""
    a_list, b_list = _make_ab_lists([2, 3, 1])
    a_2d, b_2d, fused_alpha = stack_or_compose_fused_lora(a_list, b_list, 4)
    x = torch.randn(5, IN_DIM)
    delta = _reference_delta(x, a_list, b_list, 4)
    q_size = OUTPUT_SIZES[0] // tp_size
    for tp_rank in range(tp_size):
        base = _FakeMergedLinear(
            OUTPUT_SIZES,
            IN_DIM,
            weight=torch.zeros(q_size + 4, IN_DIM),
        )
        # 4 q heads, 1 kv head replicated across ranks, head_size 2: rows [8, 2, 2].
        base.total_num_heads, base.total_num_kv_heads, base.head_size = 4, 1, 2
        base.num_heads, base.num_kv_heads = 4 // tp_size, 1
        base.num_kv_head_replicas = tp_size
        layer = QKVParallelLinearWithLoRA(base)
        layer.lora_rank = fused_alpha
        layer.lora_alpha = fused_alpha
        layer.set_lora_weights(a_2d, b_2d, merge_weights=False)
        with patch(_TP_RANK_PATCH, return_value=tp_rank):
            out, _ = layer.forward(x)
        expected = torch.cat(
            (delta[..., tp_rank * q_size : (tp_rank + 1) * q_size], delta[..., 8:]),
            dim=-1,
        )
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def test_mis_sized_fused_lora_b_is_rejected():
    layer = _make_layer()
    with (
        patch(_TP_RANK_PATCH, return_value=0),
        pytest.raises(ValueError, match="fused LoRA B"),
    ):
        layer.slice_lora_b_weights(torch.zeros(sum(OUTPUT_SIZES) + 1, 2))


def _make_qkv_layer(tp_size, tp_rank, num_heads, num_kv_heads):
    return QKVParallelLinear(
        hidden_size=IN_DIM,
        head_size=2,
        total_num_heads=num_heads,
        total_num_kv_heads=num_kv_heads,
        bias=False,
        tp_group=SimpleNamespace(world_size=tp_size, rank_in_group=tp_rank),
    )


@pytest.mark.parametrize(
    "tp_size,num_heads,num_kv_heads", [(1, 4, 2), (2, 4, 2), (4, 4, 2), (2, 4, 4)]
)
def test_qkv_lora_b_is_sharded_like_the_base_weight(tp_size, num_heads, num_kv_heads):
    """A fused LoRA B must give each TP rank the rows its base weight holds,
    including a key/value head replicated across ranks; the base layer's own
    weight loader is the reference."""
    torch.manual_seed(0)
    full = torch.randn((num_heads + 2 * num_kv_heads) * 2, IN_DIM)
    for tp_rank in range(tp_size):
        base = _make_qkv_layer(tp_size, tp_rank, num_heads, num_kv_heads)
        base.weight.weight_loader(base.weight, full)
        layer = QKVParallelLinearWithLoRA(base)
        with patch(_TP_RANK_PATCH, return_value=tp_rank):
            sliced = layer.slice_lora_b_weights(full)
            if num_heads == num_kv_heads:
                # Equal sections may also arrive stacked as [3, rows, rank].
                stacked = layer.slice_lora_b_weights(full.reshape(3, -1, IN_DIM))
                assert torch.equal(stacked.reshape(-1, IN_DIM), base.weight)
        assert torch.equal(sliced, base.weight)


def test_qkv_unmerged_forward_applies_fused_lora():
    torch.manual_seed(0)
    base = _make_qkv_layer(1, 0, 4, 2)
    full = torch.randn(base.weight.shape)
    base.weight.weight_loader(base.weight, full)
    layer = QKVParallelLinearWithLoRA(base, lora_rank=3, lora_alpha=3)
    lora_a = torch.randn(3, IN_DIM)
    lora_b = torch.randn(full.shape[0], 3)
    layer.set_lora_weights(lora_a, lora_b, merge_weights=False)

    x = torch.randn(5, IN_DIM)
    with patch(_TP_RANK_PATCH, return_value=0):
        out, _ = layer.forward(x)
    torch.testing.assert_close(
        out, x @ full.T + x @ lora_a.T @ lora_b.T, rtol=1e-5, atol=1e-5
    )


def test_ipc_key_resolution_returns_fused_merge_index():
    module = torch.nn.Module()
    module.param_names_mapping = {
        r"^attn\.q\.(.*)$": (r"attn.to_qkv.\1", 0, 3),
        r"^attn\.k\.(.*)$": (r"attn.to_qkv.\1", 1, 3),
        r"^attn\.v\.(.*)$": (r"attn.to_qkv.\1", 2, 3),
        r"^proj\.(.*)$": r"out_proj.\1",
    }
    sentinel = object()
    layer_dict = {"attn.to_qkv": sentinel, "out_proj": sentinel}

    layer, key, merge_index = _resolve_lora_ipc_layer_dict_key(
        "attn.k", layer_dict, module
    )
    assert layer is sentinel
    assert key == "attn.to_qkv"
    assert merge_index == 1

    layer, key, merge_index = _resolve_lora_ipc_layer_dict_key(
        "proj", layer_dict, module
    )
    assert layer is sentinel
    assert key == "out_proj"
    assert merge_index is None

    layer, key, merge_index = _resolve_lora_ipc_layer_dict_key(
        "attn.to_qkv", layer_dict, module
    )
    assert layer is sentinel
    assert merge_index is None


class _TestLoRAPipeline(LoRAPipeline):
    def create_pipeline_stages(self, server_args):
        return None


_QKV_MAPPING = {
    r"^attn\.q\.(.*)$": (r"attn.to_qkv.\1", 0, 3),
    r"^attn\.k\.(.*)$": (r"attn.to_qkv.\1", 1, 3),
    r"^attn\.v\.(.*)$": (r"attn.to_qkv.\1", 2, 3),
    r"^mlp\.gate\.(.*)$": (r"mlp.gate_up.\1", 0, 2),
    r"^mlp\.up\.(.*)$": (r"mlp.gate_up.\1", 1, 2),
}


def _make_loader_pipeline() -> _TestLoRAPipeline:
    pipeline = object.__new__(_TestLoRAPipeline)
    pipeline.lora_adapters = defaultdict(dict)
    pipeline.loaded_adapter_paths = {}
    pipeline.loaded_adapter_files = {}
    pipeline.loaded_adapter_configs = {}
    pipeline.loaded_adapter_fingerprints = {}
    pipeline.loaded_adapter_alphas = {}
    pipeline.device = "cpu"
    pipeline.modules = {"transformer": torch.nn.Module()}
    pipeline.server_args = SimpleNamespace(
        lora_path=None,
        lora_weight_name=None,
        pipeline_config=SimpleNamespace(
            dit_config=SimpleNamespace(
                arch_config=SimpleNamespace(
                    param_names_mapping=_QKV_MAPPING,
                    lora_param_names_mapping={
                        r"^(.*\.lora_[AB])\.default$": r"\1",
                    },
                )
            )
        ),
    )
    return pipeline


def _load_adapter(pipeline, state_dict, lora_alpha=None):
    loader_mod = "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline"
    # The loader stats the adapter file, so it must exist on disk.
    with tempfile.TemporaryDirectory() as tmp:
        adapter_file = os.path.join(tmp, "adapter.safetensors")
        save_file({"placeholder": torch.zeros(1)}, adapter_file)
        with (
            patch(f"{loader_mod}.maybe_download_lora", return_value=adapter_file),
            patch(f"{loader_mod}.load_file", return_value=state_dict),
            patch(f"{loader_mod}.dist.is_initialized", return_value=False),
        ):
            pipeline.load_lora_adapter(
                "/adapter", "adapter", rank=0, lora_alpha=lora_alpha
            )


def _qkv_state_dict(rank=2):
    torch.manual_seed(3)
    state = {}
    for name, rows in (("q", 8), ("k", 2), ("v", 2)):
        state[f"attn.{name}.lora_A.default.weight"] = torch.randn(rank, IN_DIM)
        state[f"attn.{name}.lora_B.default.weight"] = torch.randn(rows, rank)
    return state


def test_loader_composes_unequal_fused_sections():
    pipeline = _make_loader_pipeline()
    _load_adapter(pipeline, _qkv_state_dict(), lora_alpha=4)

    adapter = pipeline.lora_adapters["adapter"]
    assert adapter["attn.to_qkv.lora_A"].shape == (6, IN_DIM)
    assert adapter["attn.to_qkv.lora_B"].shape == (sum(OUTPUT_SIZES), 6)
    assert adapter["attn.to_qkv.alpha"].item() == 6.0
    assert set(adapter) == {
        "attn.to_qkv.lora_A",
        "attn.to_qkv.lora_B",
        "attn.to_qkv.alpha",
    }


def test_alpha_override_reloads_fused_sections(tmp_path):
    pipeline = _make_loader_pipeline()
    adapter_file = str(tmp_path / "adapter.safetensors")
    save_file(_qkv_state_dict(), adapter_file)
    pipeline.lora_initialized = True
    for attr in (
        "cur_adapter_name",
        "cur_adapter_path",
        "cur_adapter_strength",
        "cur_adapter_config",
        "lora_layers_critic",
        "lora_layers_transformer_2",
        "is_lora_merged",
        "auto_merge_rounding_loss",
    ):
        setattr(pipeline, attr, {})
    pipeline.lora_layers = {"attn.to_qkv": _make_layer()}
    loader_mod = "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline"
    with (
        patch(f"{loader_mod}.maybe_download_lora", return_value=adapter_file),
        patch(f"{loader_mod}.dist.is_initialized", return_value=False),
        patch(f"{loader_mod}.dist.get_rank", return_value=0),
    ):
        pipeline.load_lora_adapter(adapter_file, "adapter", rank=0, lora_alpha=8)
        expected = pipeline.lora_adapters["adapter"]["attn.to_qkv.lora_B"].clone()
        pipeline.load_lora_adapter(adapter_file, "adapter", rank=0, lora_alpha=4)
        assert not torch.equal(
            pipeline.lora_adapters["adapter"]["attn.to_qkv.lora_B"], expected
        )
        # only alpha changes; the same file stays available for the reload
        with patch.object(
            pipeline, "load_lora_adapter", wraps=pipeline.load_lora_adapter
        ) as reload_adapter:
            pipeline.set_lora(
                "adapter",
                None,
                target="transformer",
                merge_mode="dynamic",
                lora_alpha=8,
            )
        reload_adapter.assert_called_once_with(adapter_file, "adapter", 0, lora_alpha=8)

    # the GQA composition bakes alpha into lora_B, so an override must reload
    torch.testing.assert_close(
        pipeline.lora_adapters["adapter"]["attn.to_qkv.lora_B"], expected
    )


def test_loader_stacks_equal_fused_sections():
    pipeline = _make_loader_pipeline()
    state_dict = {
        "mlp.gate.lora_A.weight": torch.randn(2, IN_DIM),
        "mlp.gate.lora_B.weight": torch.randn(4, 2),
        "mlp.up.lora_A.weight": torch.randn(2, IN_DIM),
        "mlp.up.lora_B.weight": torch.randn(4, 2),
    }
    _load_adapter(pipeline, state_dict)

    adapter = pipeline.lora_adapters["adapter"]
    assert adapter["mlp.gate_up.lora_A"].shape == (2, 2, IN_DIM)
    assert adapter["mlp.gate_up.lora_B"].shape == (2, 4, 2)
    assert "mlp.gate_up.alpha" not in adapter


def test_loader_drops_incomplete_fused_groups():
    pipeline = _make_loader_pipeline()
    state_dict = _qkv_state_dict()
    for key in list(state_dict):
        if ".k." in key:
            del state_dict[key]
    _load_adapter(pipeline, state_dict)

    assert pipeline.lora_adapters["adapter"] == {}


def test_apply_composed_adapter_end_to_end():
    layer = _make_layer()
    base_weight = layer.base_layer.weight.detach().clone()
    pipeline = _make_loader_pipeline()

    rank = 2
    adapter_alpha = 4
    state_dict = _qkv_state_dict(rank=rank)
    _load_adapter(pipeline, state_dict, lora_alpha=adapter_alpha)

    strength = 2.0
    with patch(
        "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline.dist.get_rank",
        return_value=0,
    ):
        applied = pipeline._apply_lora_to_layers(
            {"attn.to_qkv": layer},
            ["adapter"],
            ["/adapter"],
            rank=0,
            strengths=[strength],
            merge_weights=False,
        )

    assert applied == 1
    a_list = [
        state_dict[f"attn.{name}.lora_A.default.weight"] for name in ("q", "k", "v")
    ]
    b_list = [
        state_dict[f"attn.{name}.lora_B.default.weight"] for name in ("q", "k", "v")
    ]
    x = torch.randn(3, IN_DIM)
    with patch(_TP_RANK_PATCH, return_value=0):
        out, _ = layer.forward(x)
    expected = (
        x @ base_weight.T
        + _reference_delta(x, a_list, b_list, adapter_alpha) * strength
    )
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def test_failed_reload_keeps_previous_adapter():
    pipeline = _make_loader_pipeline()
    _load_adapter(pipeline, _qkv_state_dict(), lora_alpha=4)
    before = pipeline.lora_adapters["adapter"]
    tensors = dict(before)

    replacement = {k: v + 1 for k, v in _qkv_state_dict().items()}
    with (
        patch(
            "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline."
            "_store_fused_lora_groups",
            side_effect=RuntimeError("boom"),
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        _load_adapter(pipeline, replacement, lora_alpha=8)

    assert pipeline.lora_adapters["adapter"] is before
    assert before.keys() == tensors.keys()
    assert all(before[k] is tensors[k] for k in tensors)
    assert pipeline.loaded_adapter_alphas["adapter"] == 4


@pytest.mark.parametrize(
    ("prefix", "fused", "sections", "rows"),
    [
        ("attn", "attn.to_qkv", ("q", "k", "v"), (8, 2, 2)),
        ("mlp", "mlp.gate_up", ("gate", "up"), (4, 4)),
    ],
)
def test_loader_folds_distinct_section_alphas(prefix, fused, sections, rows):
    torch.manual_seed(5)
    alphas = (0.5, 1.0, 2.0)
    state = {}
    for name, out_rows, alpha in zip(sections, rows, alphas):
        state[f"{prefix}.{name}.lora_A.weight"] = torch.randn(2, IN_DIM)
        state[f"{prefix}.{name}.lora_B.weight"] = torch.randn(out_rows, 2)
        state[f"{prefix}.{name}.alpha"] = torch.tensor(alpha)
    pipeline = _make_loader_pipeline()
    _load_adapter(pipeline, state)

    adapter = pipeline.lora_adapters["adapter"]
    a, b = adapter[f"{fused}.lora_A"], adapter[f"{fused}.lora_B"]
    x = torch.randn(3, IN_DIM)
    scale = adapter[f"{fused}.alpha"].item() / a.shape[-2]
    if a.ndim == 3:
        delta = torch.cat([x @ a_i.T @ b_i.T for a_i, b_i in zip(a, b)], dim=-1)
    else:
        delta = x @ a.T @ b.T
    expected = torch.cat(
        [
            x
            @ state[f"{prefix}.{name}.lora_A.weight"].T
            @ state[f"{prefix}.{name}.lora_B.weight"].T
            * (alpha / 2)
            for name, alpha in zip(sections, alphas)
        ],
        dim=-1,
    )
    torch.testing.assert_close(delta * scale, expected, rtol=1e-5, atol=1e-5)


def test_kohya_lora_on_part_of_fused_qkv_keeps_other_sections(tmp_path):
    # Z-Image fuses q/k/v; a Kohya LoRA trained only on to_q must leave K and V at
    # their base weights, and the metadata alpha must not rescale the alpha that
    # the Kohya conversion already folded into A/B.
    from sglang.multimodal_gen.configs.models.dits.zimage import ZImageArchConfig

    layer = _make_layer()
    base_weight = layer.base_layer.weight.detach().clone()
    transformer = torch.nn.Module()
    transformer.layers = torch.nn.ModuleList([torch.nn.Module()])
    transformer.layers[0].attention = torch.nn.Module()
    transformer.layers[0].attention.to_qkv = layer
    transformer.lora_param_names_mapping = {}

    pipeline = _make_loader_pipeline()
    pipeline.modules = {"transformer": transformer}
    pipeline.server_args.pipeline_config.dit_config.arch_config = ZImageArchConfig()

    rank, alpha = 2, 8
    torch.manual_seed(7)
    down = torch.randn(rank, IN_DIM)
    up = torch.randn(OUTPUT_SIZES[0], rank)
    adapter_file = str(tmp_path / "kohya_zimage.safetensors")
    save_file(
        {
            "lora_unet_layers_0_attention_to_q.lora_down.weight": down,
            "lora_unet_layers_0_attention_to_q.lora_up.weight": up,
            "lora_unet_layers_0_attention_to_q.alpha": torch.tensor(float(alpha)),
        },
        adapter_file,
        metadata={"alpha": str(alpha)},
    )
    loader_mod = "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline"
    with (
        patch(f"{loader_mod}.maybe_download_lora", return_value=adapter_file),
        patch(f"{loader_mod}.dist.is_initialized", return_value=False),
        patch(f"{loader_mod}.dist.get_rank", return_value=0),
    ):
        pipeline.load_lora_adapter(adapter_file, "adapter", rank=0)
        applied = pipeline._apply_lora_to_layers(
            {"layers.0.attention.to_qkv": layer},
            ["adapter"],
            [adapter_file],
            rank=0,
            strengths=[1.0],
            merge_weights=False,
        )

    assert applied == 1
    x = torch.randn(3, IN_DIM)
    with patch(_TP_RANK_PATCH, return_value=0):
        out, _ = layer.forward(x)
    q_delta = (alpha / rank) * (x @ down.T @ up.T)
    expected = x @ base_weight.T + torch.cat(
        [q_delta, torch.zeros(3, sum(OUTPUT_SIZES[1:]))], dim=-1
    )
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def test_section_alpha_of_partial_fused_qkv_is_applied(tmp_path):
    # A V-only Z-Image PEFT LoRA whose `to_v.alpha` (8) differs from the file's
    # global alpha (4): the V update must use its own alpha, 8 / rank.
    from sglang.multimodal_gen.configs.models.dits.zimage import ZImageArchConfig

    layer = _make_layer()
    base_weight = layer.base_layer.weight.detach().clone()
    transformer = torch.nn.Module()
    transformer.layers = torch.nn.ModuleList([torch.nn.Module()])
    transformer.layers[0].attention = torch.nn.Module()
    transformer.layers[0].attention.to_qkv = layer
    transformer.lora_param_names_mapping = {}

    pipeline = _make_loader_pipeline()
    pipeline.modules = {"transformer": transformer}
    pipeline.server_args.pipeline_config.dit_config.arch_config = ZImageArchConfig()

    rank = 4
    torch.manual_seed(11)
    lora_a = torch.randn(rank, IN_DIM)
    lora_b = torch.randn(OUTPUT_SIZES[2], rank)
    adapter_file = str(tmp_path / "zimage_v_only.safetensors")
    save_file(
        {
            "layers.0.attention.to_v.lora_A.weight": lora_a,
            "layers.0.attention.to_v.lora_B.weight": lora_b,
            "layers.0.attention.to_v.alpha": torch.tensor(8.0),
        },
        adapter_file,
        metadata={"alpha": "4"},
    )
    loader_mod = "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline"
    with (
        patch(f"{loader_mod}.maybe_download_lora", return_value=adapter_file),
        patch(f"{loader_mod}.dist.is_initialized", return_value=False),
        patch(f"{loader_mod}.dist.get_rank", return_value=0),
    ):
        pipeline.load_lora_adapter(adapter_file, "adapter", rank=0)
        applied = pipeline._apply_lora_to_layers(
            {"layers.0.attention.to_qkv": layer},
            ["adapter"],
            [adapter_file],
            rank=0,
            strengths=[1.0],
            merge_weights=False,
        )

    assert applied == 1
    x = torch.randn(3, IN_DIM)
    with patch(_TP_RANK_PATCH, return_value=0):
        out, _ = layer.forward(x)
    v_delta = (8 / rank) * (x @ lora_a.T @ lora_b.T)
    expected = x @ base_weight.T + torch.cat(
        [torch.zeros(3, sum(OUTPUT_SIZES[:2])), v_delta], dim=-1
    )
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def test_flux_lora_on_q_and_v_of_fused_qkv_keeps_k(tmp_path):
    # Fused-QKV FLUX builds (FP8 / NVFP4) stack to_q/to_k/to_v into to_qkv; a
    # LoRA trained on to_q and to_v only must apply both and leave K alone.
    from sglang.multimodal_gen.configs.models.dits.flux import FluxArchConfig

    layer = _make_layer()
    base_weight = layer.base_layer.weight.detach().clone()
    transformer = torch.nn.Module()
    transformer.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
    transformer.transformer_blocks[0].attn = torch.nn.Module()
    transformer.transformer_blocks[0].attn.to_qkv = layer
    transformer.lora_param_names_mapping = {}
    layers = {"transformer_blocks.0.attn.to_qkv": layer}

    pipeline = _make_loader_pipeline()
    pipeline.modules = {"transformer": transformer}
    pipeline.lora_layers = layers
    pipeline.server_args.pipeline_config.dit_config.arch_config = FluxArchConfig()

    rank = 2
    torch.manual_seed(17)
    q_a, v_a = torch.randn(rank, IN_DIM), torch.randn(rank, IN_DIM)
    q_b = torch.randn(OUTPUT_SIZES[0], rank)
    v_b = torch.randn(OUTPUT_SIZES[2], rank)
    prefix = "transformer.transformer_blocks.0.attn"
    adapter_file = str(tmp_path / "flux_q_v.safetensors")
    save_file(
        {
            f"{prefix}.to_q.lora_A.weight": q_a,
            f"{prefix}.to_q.lora_B.weight": q_b,
            f"{prefix}.to_v.lora_A.weight": v_a,
            f"{prefix}.to_v.lora_B.weight": v_b,
        },
        adapter_file,
    )
    loader_mod = "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline"
    with (
        patch(f"{loader_mod}.maybe_download_lora", return_value=adapter_file),
        patch(f"{loader_mod}.dist.is_initialized", return_value=False),
        patch(f"{loader_mod}.dist.get_rank", return_value=0),
    ):
        pipeline.load_lora_adapter(adapter_file, "adapter", rank=0)
        applied = pipeline._apply_lora_to_layers(
            layers,
            ["adapter"],
            [adapter_file],
            rank=0,
            strengths=[1.0],
            merge_weights=False,
        )

    assert applied == 1
    x = torch.randn(3, IN_DIM)
    with patch(_TP_RANK_PATCH, return_value=0):
        out, _ = layer.forward(x)
    delta = torch.cat(
        [x @ q_a.T @ q_b.T, torch.zeros(3, OUTPUT_SIZES[1]), x @ v_a.T @ v_b.T],
        dim=-1,
    )
    torch.testing.assert_close(out, x @ base_weight.T + delta, rtol=1e-5, atol=1e-5)


class QwenImageTransformer2DModel(torch.nn.Module):
    """Stand-in whose class name selects the Qwen-Image Kohya converter."""


def test_kohya_qwen_image_lora_on_fp8_fused_qkv_keeps_q_and_v(tmp_path):
    # ModelOpt FP8 Qwen-Image fuses to_q/to_k/to_v into to_qkv; a Kohya LoRA on
    # to_q, to_v and to_out.0 must apply Q and V there and leave K alone.
    from sglang.multimodal_gen.configs.models.dits.qwenimage import (
        QwenImageArchConfig,
    )

    layer = _make_layer()
    base_weight = layer.base_layer.weight.detach().clone()
    transformer = QwenImageTransformer2DModel()
    transformer.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
    transformer.transformer_blocks[0].attn = torch.nn.Module()
    transformer.transformer_blocks[0].attn.to_qkv = layer
    transformer.lora_param_names_mapping = {}
    layers = {"transformer_blocks.0.attn.to_qkv": layer}

    pipeline = _make_loader_pipeline()
    pipeline.modules = {"transformer": transformer}
    pipeline.lora_layers = {**layers, "transformer_blocks.0.attn.to_out.0": layer}
    pipeline.server_args.pipeline_config.dit_config.arch_config = QwenImageArchConfig()

    rank, alpha = 2, 4.0
    torch.manual_seed(19)
    q_a, v_a = torch.randn(rank, IN_DIM), torch.randn(rank, IN_DIM)
    q_b = torch.randn(OUTPUT_SIZES[0], rank)
    v_b = torch.randn(OUTPUT_SIZES[2], rank)
    prefix = "lora_unet_transformer_blocks_0_attn"
    adapter = {}
    for proj, a, b in (("to_q", q_a, q_b), ("to_v", v_a, v_b)):
        adapter[f"{prefix}_{proj}.lora_down.weight"] = a
        adapter[f"{prefix}_{proj}.lora_up.weight"] = b
        adapter[f"{prefix}_{proj}.alpha"] = torch.tensor(alpha)
    adapter[f"{prefix}_to_out_0.lora_down.weight"] = torch.randn(rank, IN_DIM)
    adapter[f"{prefix}_to_out_0.lora_up.weight"] = torch.randn(IN_DIM, rank)
    adapter[f"{prefix}_to_out_0.alpha"] = torch.tensor(alpha)
    adapter_file = str(tmp_path / "qwen_kohya_q_v.safetensors")
    save_file(adapter, adapter_file)
    loader_mod = "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline"
    with (
        patch(f"{loader_mod}.maybe_download_lora", return_value=adapter_file),
        patch(f"{loader_mod}.dist.is_initialized", return_value=False),
        patch(f"{loader_mod}.dist.get_rank", return_value=0),
    ):
        pipeline.load_lora_adapter(adapter_file, "adapter", rank=0)
        applied = pipeline._apply_lora_to_layers(
            layers,
            ["adapter"],
            [adapter_file],
            rank=0,
            strengths=[1.0],
            merge_weights=False,
        )

    assert applied == 1
    x = torch.randn(3, IN_DIM)
    with patch(_TP_RANK_PATCH, return_value=0):
        out, _ = layer.forward(x)
    scale = alpha / rank
    delta = torch.cat(
        [
            scale * (x @ q_a.T @ q_b.T),
            torch.zeros(3, OUTPUT_SIZES[1]),
            scale * (x @ v_a.T @ v_b.T),
        ],
        dim=-1,
    )
    torch.testing.assert_close(out, x @ base_weight.T + delta, rtol=1e-4, atol=1e-4)


def test_qwen_image_bf16_lora_keeps_split_qkv_targets():
    from sglang.multimodal_gen.configs.models.dits.qwenimage import (
        QwenImageArchConfig,
    )
    from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
    from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
        resolve_lora_target_name,
    )

    attn = "transformer_blocks.0.attn"
    mapping = QwenImageArchConfig().param_names_mapping
    split = {
        f"{attn}.{p}.{s}"
        for p in ("to_q", "to_k", "to_v")
        for s in ("lora_A", "lora_B", "alpha")
    }
    fused = {f"{attn}.to_qkv.{s}" for s in ("lora_A", "lora_B", "alpha")}
    for targets, expected in (
        (split, (f"{attn}.to_k.lora_A", None, None)),
        (fused, (f"{attn}.to_qkv.lora_A", 1, 3)),
    ):
        fn = get_param_names_mapping(mapping, valid_target_names=targets)
        assert resolve_lora_target_name(fn, f"{attn}.to_k.lora_A", targets) == expected
    # Base weights keep their names.
    fn = get_param_names_mapping(mapping)
    assert fn(f"{attn}.to_q.weight") == (f"{attn}.to_q.weight", None, None)


def test_flux3_diffusers_lora_on_q_and_v_keeps_k(tmp_path):
    # FLUX.3 packs q/k/v; a diffusers-format LoRA trained on to_q and to_v only
    # must apply both and leave K at its base weight.
    from sglang.multimodal_gen.configs.pipeline_configs.flux3_image import (
        flux3_image_dit_config,
    )
    from sglang.multimodal_gen.runtime.models.dits.flux3_image import Flux3ImageDiT

    layer = _make_layer()
    base_weight = layer.base_layer.weight.detach().clone()
    transformer = torch.nn.Module()
    transformer.single_blocks = torch.nn.ModuleList([torch.nn.Module()])
    transformer.single_blocks[0].to_qkv = layer
    transformer.param_names_mapping = Flux3ImageDiT.param_names_mapping

    pipeline = _make_loader_pipeline()
    pipeline.modules = {"transformer": transformer}
    pipeline.server_args.pipeline_config.dit_config.arch_config = (
        flux3_image_dit_config().arch_config
    )

    rank = 2
    torch.manual_seed(13)
    q_a, v_a = torch.randn(rank, IN_DIM), torch.randn(rank, IN_DIM)
    q_b = torch.randn(OUTPUT_SIZES[0], rank)
    v_b = torch.randn(OUTPUT_SIZES[2], rank)
    prefix = "transformer.single_transformer_blocks.0.attn"
    adapter_file = str(tmp_path / "flux3_q_v.safetensors")
    save_file(
        {
            f"{prefix}.to_q.lora_A.weight": q_a,
            f"{prefix}.to_q.lora_B.weight": q_b,
            f"{prefix}.to_v.lora_A.weight": v_a,
            f"{prefix}.to_v.lora_B.weight": v_b,
        },
        adapter_file,
    )
    loader_mod = "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline"
    with (
        patch(f"{loader_mod}.maybe_download_lora", return_value=adapter_file),
        patch(f"{loader_mod}.dist.is_initialized", return_value=False),
        patch(f"{loader_mod}.dist.get_rank", return_value=0),
    ):
        pipeline.load_lora_adapter(adapter_file, "adapter", rank=0)
        applied = pipeline._apply_lora_to_layers(
            {"single_blocks.0.to_qkv": layer},
            ["adapter"],
            [adapter_file],
            rank=0,
            strengths=[1.0],
            merge_weights=False,
        )

    assert applied == 1
    x = torch.randn(3, IN_DIM)
    with patch(_TP_RANK_PATCH, return_value=0):
        out, _ = layer.forward(x)
    delta = torch.cat(
        [x @ q_a.T @ q_b.T, torch.zeros(3, OUTPUT_SIZES[1]), x @ v_a.T @ v_b.T],
        dim=-1,
    )
    torch.testing.assert_close(out, x @ base_weight.T + delta, rtol=1e-5, atol=1e-5)


def test_h3_ipc_reuses_disk_mapping_and_ffn_swap():
    module = torch.nn.Module()
    module.param_names_mapping = MiniMaxH3DiTArchConfig().param_names_mapping
    qkv, fc1 = object(), object()
    layer_dict = {
        "blocks.0.attn.qkv_proj": qkv,
        "blocks.0.mlp.fc1": fc1,
        "token_refiner.blocks.1.attn.qkv_proj": qkv,
    }
    cases = [
        ("transformer_blocks.0.attn.to_k", qkv, "blocks.0.attn.qkv_proj", 1),
        ("transformer_blocks.0.ff.net.0.proj", fc1, "blocks.0.mlp.fc1", None),
        (
            "token_refiner.refiner_blocks.1.attn.to_q",
            qkv,
            "token_refiner.blocks.1.attn.qkv_proj",
            0,
        ),
    ]
    for src, layer, key, merge_index in cases:
        assert _resolve_lora_ipc_layer_dict_key(src, layer_dict, module) == (
            layer,
            key,
            merge_index,
        )

    peft_b = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    swapped = swap_peft_swiglu_fc1_lora_b(
        "transformer_blocks.0.ff.net.0.proj.lora_B",
        "blocks.0.mlp.fc1.lora_B",
        peft_b,
    )
    torch.testing.assert_close(swapped, torch.cat([peft_b[2:], peft_b[:2]]))
    assert (
        swap_peft_swiglu_fc1_lora_b(
            "blocks.0.mlp.fc1.lora_B", "blocks.0.mlp.fc1.lora_B", swapped
        )
        is swapped
    )
