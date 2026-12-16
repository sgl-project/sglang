"""Focused unit tests for CP/DCP/DP folding and attention-DP tp_rank layout."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.hook_bootstrap import (
    install_simulator_runtime_hooks,
)
from sglang_simulator.simulation.sglang.parallel import (
    model_parallel_layout,
    simulation_server_args,
)


def _base_server_kwargs() -> dict:
    assets = Path(__file__).parent / "assets"
    examples = Path(__file__).parent.parent / "examples"
    model_dir = next(p for p in sorted(assets.iterdir()) if p.is_dir())
    return dict(
        model_path=str(model_dir),
        tokenizer_path=str(examples / "assets" / "tokenizer"),
        load_format="dummy",
        device="cpu",
        attention_backend="torch_native",
        sampling_backend="pytorch",
        disable_prefill_cuda_graph=True,
        disable_decode_cuda_graph=True,
        disable_overlap_schedule=True,
    )


@pytest.mark.parametrize("strategy", ["zigzag", "interleave"])
def test_parallel_folds_cp_dcp_and_attn_dp(monkeypatch, strategy):
    install_simulator_runtime_hooks()
    from sglang.srt.server_args import ServerArgs

    monkeypatch.setattr(ConfigManager, "_raw_config", {})
    if sys.platform == "darwin":
        monkeypatch.setattr(
            "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
            lambda _device: 80 * 1024,
        )
    base = _base_server_kwargs()

    # Prefill CP=8 with TP=8 folds to 1 CPU process and clears CP flags.
    cp8 = simulation_server_args(
        ServerArgs(
            **base,
            tp_size=8,
            attn_cp_size=8,
            enable_prefill_cp=True,
            cp_strategy=strategy,
        )
    )
    assert cp8.tp_size == 1
    assert cp8.attn_cp_size == 1
    assert cp8.enable_prefill_cp is False
    assert cp8.cp_strategy is None
    assert cp8._simulator_parallel.tp_size == 8
    assert cp8._simulator_parallel.attn_cp_size == 8
    assert cp8._simulator_parallel.enable_prefill_cp is True
    cp8.resolve_once()

    # attn_cp=4 with TP=8 folds cleanly and preserves attn_cp_size on topology.
    cp4 = simulation_server_args(
        ServerArgs(
            **base,
            tp_size=8,
            attn_cp_size=4,
            enable_prefill_cp=True,
            cp_strategy=strategy,
        )
    )
    assert cp4.tp_size == 1
    assert cp4.attn_cp_size == 1
    assert cp4._simulator_parallel.tp_size == 8
    assert cp4._simulator_parallel.attn_cp_size == 4
    cp4.resolve_once()

    # Decode CP (dcp_size=4) folds cleanly and clears dcp_comm_backend.
    dcp4 = simulation_server_args(
        ServerArgs(
            **base,
            tp_size=8,
            dcp_size=4,
            dcp_comm_backend="a2a",
        )
    )
    assert dcp4.tp_size == 1
    assert dcp4.dcp_size == 1
    assert dcp4.dcp_comm_backend is None
    assert dcp4._simulator_parallel.tp_size == 8
    assert dcp4._simulator_parallel.dcp_size == 4
    dcp4.resolve_once()

    # Combined attn_dp=2 + attn_cp=4 with TP=8 in BLOCKING mode folds to 2 CPU
    # workers and preserves chunked_prefill_size across the second resolve_once().
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    dp_cp = simulation_server_args(
        ServerArgs(
            **base,
            tp_size=8,
            attn_dp_size=2,
            attn_cp_size=4,
            enable_prefill_cp=True,
            cp_strategy=strategy,
            chunked_prefill_size=8192,
        )
    )
    assert dp_cp.tp_size == 2
    assert dp_cp.attn_dp_size == 2
    assert dp_cp.attn_cp_size == 1
    assert dp_cp.enable_prefill_cp is False
    assert dp_cp._simulator_parallel.tp_size == 8
    assert dp_cp._simulator_parallel.attn_dp_size == 2
    assert dp_cp._simulator_parallel.attn_cp_size == 4
    dp_cp.resolve_once()
    assert dp_cp.resolved_dict()["chunked_prefill_size"] == 4096


@pytest.mark.parametrize(
    "cp, ep, lane, expected_tp, cp_ranks, ep_ranks",
    [
        (4, 8, 0, 4, [12, 13, 14, 15], list(range(8, 16))),
        (1, 2, 0, 4, [12], [8, 12]),
        (2, 2, 3, 7, [13, 15], [11, 15]),
    ],
)
def test_model_parallel_layout(cp, ep, lane, expected_tp, cp_ranks, ep_ranks):
    from sglang.srt.runtime_context import get_parallel

    topology = SimpleNamespace(
        tp_size=8,
        ep_size=ep,
        attn_dp_size=2,
        attn_cp_size=cp,
        enable_cp_tp_group_sharing=False,
        ep_join_rank_offset=0,
    )
    # Replica 1 on PP stage 1, with either a folded or a retained TP lane.
    cpu_width = 8 if lane else 2
    cpu_group = SimpleNamespace(world_size=cpu_width, ranks=list(range(cpu_width)))
    with get_parallel().override(
        pp_size=2,
        pp_rank=1,
        tp_size=cpu_width,
        tp_rank=cpu_width // 2 + lane,
        attn_dp_size=2,
        attn_dp_rank=1,
        attn_cp_size=1,
        attn_cp_rank=0,
        attn_tp_size=cpu_width // 2,
        attn_tp_rank=lane,
        tp_group=cpu_group,
        attn_tp_group=SimpleNamespace(),
        attn_cp_group=SimpleNamespace(),
        moe_ep_group=SimpleNamespace(),
        moe_tp_group=SimpleNamespace(),
    ) as parallel:
        with model_parallel_layout(SimpleNamespace(_simulator_parallel=topology)):
            assert parallel.tp_rank == expected_tp
            assert parallel.attn_tp_size == 4 // cp
            assert parallel.attn_cp_group.ranks == cp_ranks
            assert parallel.moe_ep_group.ranks == ep_ranks
            for name in ("tp", "attn_tp", "attn_cp", "moe_ep", "moe_tp"):
                group = getattr(parallel, f"{name}_group")
                assert group.world_size == getattr(parallel, f"{name}_size")
                assert group.rank_in_group == getattr(parallel, f"{name}_rank")
                assert group.ranks[group.rank_in_group] == group.rank == 8 + expected_tp
        assert parallel.tp_group is cpu_group
        assert parallel.tp_size == cpu_width
        assert parallel.attn_tp_rank == lane
        assert parallel.attn_cp_size == 1


@pytest.mark.parametrize("nodes, tp, ep, expected", [(4, 8, 8, 8), (2, 4, 4, 2)])
def test_multi_host_worker_layout(monkeypatch, nodes, tp, ep, expected):
    install_simulator_runtime_hooks()
    from sglang.srt.entrypoints.engine import _calculate_rank_ranges
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.server_args import ServerArgs

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setattr(ConfigManager, "_raw_config", {})
    workers = []
    for node in range(nodes):
        args = simulation_server_args(
            ServerArgs(
                **_base_server_kwargs(),
                tp_size=tp,
                ep_size=ep,
                attn_dp_size=2,
                nnodes=nodes,
                node_rank=node,
                dist_init_addr="127.0.0.1:50123",
            )
        )
        args.resolve_once()
        args.check_server_args()
        assert args.tp_size == expected
        with get_parallel().override(nnodes=nodes, tp_size=expected, pp_size=1):
            pp_ranks, tp_ranks, _, _ = _calculate_rank_ranges(node)
        assert pp_ranks and tp_ranks
        workers.extend(tp_ranks)
    assert workers == list(range(expected))


@pytest.mark.parametrize(
    "tp,dcp,expected",
    [
        (8, 1, 32768),
        (8, 4, 32768),
        (16, 1, 32768),
        (16, 4, 65536),
    ],
)
def test_dcp_logical_capacity(tp, dcp, expected):
    from sglang_simulator.simulation.sglang.model_runner import _folded_pool_config

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
    from sglang.srt.runtime_context import get_parallel

    # Qwen3-8B: eight KV heads, 36 layers, 128-wide BF16 K and V.
    model = SimpleNamespace(is_draft_model=False, get_total_num_kv_heads=lambda: 8)
    kvc = SimpleNamespace(
        server_args=SimpleNamespace(_simulator_parallel=SimpleNamespace(dcp_size=dcp)),
        is_hybrid_swa=False,
        loc_space_scale=1,
        sparse_kv_budget_plan=None,
    )
    kvc.logical_token_capacity = KVCacheConfigurator.logical_token_capacity.__get__(kvc)
    pool = object.__new__(DefaultPoolConfigurator)
    pool._kvc = kvc
    pool._fixed_overhead_bytes = 0
    pool._fused_sparse_kv = False
    parallel = get_parallel()

    def resolve():
        heads = ModelConfig.get_num_kv_heads(model, tp, parallel.attn_dcp_size)
        pool._cell_size = heads * 36 * 128 * 2 * 2
        assert pool._cell_size == max(1, 8 * dcp // tp) * 18 * 1024
        return pool.calculate_pool_sizes(576 * 1024**2 + 3 * pool._cell_size, 16)

    with parallel.override(attn_dcp_size=1, dcp_size=1, dcp_enabled=False):
        assert _folded_pool_config(kvc, resolve).max_total_num_tokens == expected
        assert parallel.attn_dcp_size == 1 and not parallel.dcp_enabled
