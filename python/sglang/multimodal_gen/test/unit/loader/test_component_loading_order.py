import json
import multiprocessing
from datetime import timedelta
from pathlib import Path

import pytest
import torch.distributed as dist

from sglang.multimodal_gen.runtime.managers.memory_managers.component_loading_order import (
    ComponentLoadSpec,
    component_load_risk_rank,
    infer_component_weight_size_bytes,
    order_component_load_specs,
    sync_component_load_order,
)


def _spec(
    component_name: str, index: int, component_model_path: str = "/missing"
) -> ComponentLoadSpec:
    return ComponentLoadSpec(
        module_name=component_name,
        load_module_name=component_name,
        component_model_path=component_model_path,
        transformers_or_diffusers="diffusers",
        architecture=None,
        index=index,
    )


def _write_safetensors(path, payload_size: int) -> None:
    header = {
        "weight": {
            "dtype": "F16",
            "shape": [payload_size // 2],
            "data_offsets": [0, payload_size],
        }
    }
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(
        len(header_bytes).to_bytes(8, "little") + header_bytes + b"\0" * payload_size
    )


def test_component_load_order_prioritizes_weight_heavy_components():
    specs = [
        _spec("scheduler", 0),
        _spec("tokenizer", 1),
        _spec("text_encoder", 2),
        _spec("transformer", 3),
        _spec("vae", 4),
    ]

    ordered_names = [spec.module_name for spec in order_component_load_specs(specs)]

    assert ordered_names == [
        "transformer",
        "text_encoder",
        "vae",
        "scheduler",
        "tokenizer",
    ]


def test_component_load_order_prioritizes_larger_numbered_variants():
    specs = [
        _spec("transformer", 0),
        _spec("transformer_2", 1),
        _spec("text_encoder", 2),
        _spec("text_encoder_3", 3),
        _spec("text_encoder_2", 4),
    ]

    ordered_names = [spec.module_name for spec in order_component_load_specs(specs)]

    assert ordered_names == [
        "transformer_2",
        "transformer",
        "text_encoder_3",
        "text_encoder_2",
        "text_encoder",
    ]


def test_component_load_order_uses_load_module_name_for_extra_config_alias():
    specs = [
        ComponentLoadSpec(
            module_name="condition_image_encoder",
            load_module_name="condition_image_encoder",
            component_model_path="/missing",
            transformers_or_diffusers="diffusers",
            architecture=None,
            index=0,
        ),
        ComponentLoadSpec(
            module_name="encoder_alias",
            load_module_name="text_encoder_2",
            component_model_path="/missing",
            transformers_or_diffusers="transformers",
            architecture=None,
            index=1,
        ),
    ]

    ordered_names = [spec.module_name for spec in order_component_load_specs(specs)]

    assert ordered_names == ["encoder_alias", "condition_image_encoder"]


def test_component_load_risk_rank_keeps_small_helpers_last():
    assert component_load_risk_rank("transformer") < component_load_risk_rank(
        "scheduler"
    )
    assert component_load_risk_rank("text_encoder_2") < component_load_risk_rank(
        "processor"
    )
    assert component_load_risk_rank("vae") < component_load_risk_rank("tokenizer")


def test_component_load_order_prefers_inferred_safetensors_size(tmp_path):
    small_transformer_path = tmp_path / "small_transformer"
    large_encoder_path = tmp_path / "large_encoder"
    small_transformer_path.mkdir()
    large_encoder_path.mkdir()
    _write_safetensors(small_transformer_path / "model.safetensors", 16)
    _write_safetensors(large_encoder_path / "model.safetensors", 64)

    specs = [
        _spec("transformer", 0, str(small_transformer_path)),
        _spec("text_encoder", 1, str(large_encoder_path)),
        _spec("scheduler", 2),
    ]

    ordered_names = [spec.module_name for spec in order_component_load_specs(specs)]

    assert ordered_names == ["text_encoder", "transformer", "scheduler"]
    assert infer_component_weight_size_bytes(str(large_encoder_path)) == 64


def _gloo_rank_entry(rank: int, root_str: str, worker) -> None:
    root = Path(root_str)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        result = worker(rank, root)
        (root / f"rank{rank}.json").write_text(json.dumps(result), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def _run_two_rank_gloo(worker, root: Path) -> list[dict]:
    ctx = multiprocessing.get_context("spawn")
    workers = [
        ctx.Process(target=_gloo_rank_entry, args=(rank, str(root), worker))
        for rank in range(2)
    ]
    try:
        for proc in workers:
            proc.start()
        for proc in workers:
            proc.join(30)
            assert not proc.is_alive(), "distributed component load order sync hung"
            assert proc.exitcode == 0
    finally:
        for proc in workers:
            if proc.is_alive():
                proc.kill()
            if proc.pid is not None:
                proc.join(5)
    return [
        json.loads((root / f"rank{rank}.json").read_text(encoding="utf-8"))
        for rank in range(2)
    ]


def _sync_divergent_orders_worker(rank: int, root: Path) -> dict:
    rank_dir = root / f"node_{rank}"
    sizes = (
        {"transformer": 128, "turbo_vae": 64, "text_encoder": 32, "vae": 16}
        if rank == 0
        else {"transformer": 128, "text_encoder": 32, "vae": 16}
    )
    for name, payload_size in sizes.items():
        component_dir = rank_dir / name
        component_dir.mkdir(parents=True, exist_ok=True)
        _write_safetensors(component_dir / "model.safetensors", payload_size)

    specs = [
        _spec(name, idx, str(rank_dir / name))
        for idx, name in enumerate(
            ("transformer", "text_encoder", "tokenizer", "vae", "turbo_vae")
        )
    ]
    local_ordered = order_component_load_specs(specs)
    synced = sync_component_load_order(local_ordered)
    return {
        "local_order": [spec.module_name for spec in local_ordered],
        "synced_order": [spec.module_name for spec in synced],
        "synced_paths": {
            spec.module_name: spec.component_model_path for spec in synced
        },
    }


def _sync_mismatched_sets_worker(rank: int, _root: Path) -> dict:
    names = ("transformer", "turbo_vae") if rank == 0 else ("transformer", "vae")
    specs = [_spec(name, idx) for idx, name in enumerate(names)]
    error = None
    try:
        sync_component_load_order(specs)
    except ValueError as exc:
        error = str(exc)
    return {"error": error}


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_sync_component_load_order_aligns_divergent_ranks_to_rank_zero(tmp_path):
    """Ranks with different local checkpoint layouts must load components in rank 0's exact order."""
    results = _run_two_rank_gloo(_sync_divergent_orders_worker, tmp_path)

    expected_order = ["transformer", "turbo_vae", "text_encoder", "vae", "tokenizer"]
    assert results[0]["local_order"] == expected_order
    assert results[1]["local_order"] != expected_order
    assert results[0]["synced_order"] == expected_order
    assert results[1]["synced_order"] == expected_order
    assert results[1]["synced_paths"]["turbo_vae"] == str(
        tmp_path / "node_1" / "turbo_vae"
    )


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_sync_component_load_order_raises_on_mismatched_module_sets(tmp_path):
    """Mismatched component sets across ranks must fail fast on every rank instead of hanging."""
    results = _run_two_rank_gloo(_sync_mismatched_sets_worker, tmp_path)

    assert results[0]["error"] is not None
    assert results[1]["error"] is not None
    assert "mismatch" in results[0]["error"].lower()
    assert "turbo_vae" in results[1]["error"]
    assert "vae" in results[1]["error"]
