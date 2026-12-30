"""Focused unit tests for CP/DCP/DP folding and attention-DP tp_rank layout."""

import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from sglang_simulator.compat import (
    apply_simulator_server_args,
    attach_target_execution_config,
    capture_target_execution_config,
)
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.hook_bootstrap import (
    install_simulator_runtime_hooks,
)
from sglang_simulator.simulation.sglang.parallel import (
    iter_folded_parallel_layouts,
    model_parallel_layout,
    simulation_server_args,
)
from sglang_simulator.simulation.sglang.utils import resolve_scheduler_config
from sglang_simulator.spec import DataType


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


@pytest.mark.parametrize(
    "nodes, tp, ep, cp, expected",
    [(4, 8, 1, 1, 8), (4, 8, 8, 1, 8), (4, 8, 1, 4, 8), (2, 4, 4, 1, 2)],
)
def test_multi_host_worker_layout(monkeypatch, nodes, tp, ep, cp, expected):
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
                attn_cp_size=cp,
                enable_prefill_cp=cp > 1,
                cp_strategy="zigzag" if cp > 1 else None,
                nnodes=nodes,
                node_rank=node,
                dist_init_addr="127.0.0.1:50123",
            )
        )
        args.resolve_once()
        args.check_server_args()
        assert args.tp_size == expected
        assert args.attn_cp_size == 1
        if cp > 1:
            assert args._simulator_parallel.attn_cp_size == cp
        with get_parallel().override(nnodes=nodes, tp_size=expected, pp_size=1):
            pp_ranks, tp_ranks, _, _ = _calculate_rank_ranges(node)
        assert pp_ranks and tp_ranks
        workers.extend(tp_ranks)
    assert workers == list(range(expected))


@pytest.mark.parametrize("dp,policy", [(2, 0.3), (4, 1.0)])
def test_attention_dp_resolves_scheduler_options_once(monkeypatch, dp, policy):
    install_simulator_runtime_hooks()
    from sglang.srt.server_args import ServerArgs

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setattr(ConfigManager, "_raw_config", {})
    original = ServerArgs(
        **_base_server_kwargs(),
        tp_size=4,
        ep_size=4,
        attn_dp_size=dp,
        chunked_prefill_size=8192 * dp,
        schedule_conservativeness=policy,
    )
    folded = simulation_server_args(original)
    folded.resolve_once()
    resolved = folded.resolved_dict()
    assert resolved["chunked_prefill_size"] == 8192
    assert (
        resolved["schedule_conservativeness"]
        == original.resolved_dict()["schedule_conservativeness"]
    )


@pytest.mark.parametrize(
    "tp,dcp,budget_mb,rows",
    [
        (8, 1, 576, 32768),
        (8, 4, 576, 8192),
        (16, 1, 576, 32768),
        (16, 4, 576, 16384),
        (16, 4, 36, 1024),
        (16, 4, None, 1024),
    ],
)
def test_dcp_pool_sizing(monkeypatch, tp, dcp, budget_mb, rows):
    install_simulator_runtime_hooks()
    import torch

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.runtime_context import create_context, get_parallel, use_context
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    monkeypatch.setattr(ConfigManager, "_raw_config", {})
    args = simulation_server_args(
        ServerArgs(
            **_base_server_kwargs(),
            tp_size=tp,
            dcp_size=dcp,
            page_size=16,
            max_total_tokens=1027 if budget_mb is None else None,
        )
    )
    args.resolve_once()
    if budget_mb is None:
        monkeypatch.setattr(
            ConfigManager,
            "_platform_config",
            SimpleNamespace(device=SimpleNamespace(hbm_capacity_gb=None)),
        )
    else:
        # Leave a partial page after the last 16-row boundary.
        budget = budget_mb * 1024**2 + 4 * 18 * 1024
        monkeypatch.setattr(
            KVCacheConfigurator, "_profile_available_bytes", lambda *_: budget
        )
    groups = {
        f"{name}_group": SimpleNamespace()
        for name in ("tp", "attn_tp", "attn_cp", "moe_ep", "moe_tp")
    }
    with (
        use_context(create_context(args, role="scheduler")),
        get_parallel().override(pp_rank=0, attn_dp_rank=0, attn_tp_rank=0, **groups),
        model_parallel_layout(args),
    ):
        model = ModelConfig.from_server_args(args)
        kvc = KVCacheConfigurator(
            device="cpu",
            gpu_id=0,
            attn_dp_size=1,
            pp_size=1,
            pp_group=None,
            model=None,
            model_config=model,
            server_args=args,
            kv_cache_dtype=torch.bfloat16,
            model_dtype=torch.bfloat16,
            page_size=16,
            sliding_window_size=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            is_draft_worker=False,
            post_capture_kv_active=False,
            is_hybrid_swa=False,
            is_hybrid_swa_compress=False,
            use_mla_backend=False,
            layer_info=SimpleNamespace(
                num_effective_layers=36, draft_owns_its_depth=False
            ),
            forward_stream=None,
            req_to_token_pool=None,
            sampling_params_pool=None,
            token_to_kv_pool_allocator=None,
            memory_pool_config=None,
        )
        config, _ = kvc._resolve_memory_pool_config(0)
        sizes = kvc._derive_pool_sizes(config=config)
        assert sizes.max_running_requests == kvc.resolve_max_num_reqs(rows)
        assert sizes.max_total_num_tokens == rows * dcp
        assert config.max_total_num_tokens == rows
        assert get_parallel().attn_dcp_size == 1
        if dcp > 1:
            # Reusing the same physical budget must not widen it a second time.
            assert kvc._derive_pool_sizes(config=config) == sizes
            kvc.is_hybrid_swa = True
            assert kvc._derive_pool_sizes(config=config).max_total_num_tokens == rows


def _setup_folding_test(monkeypatch):
    install_simulator_runtime_hooks()
    monkeypatch.setattr(ConfigManager, "_raw_config", {})
    if sys.platform == "darwin":
        monkeypatch.setattr(
            "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
            lambda _device: 80 * 1024,
        )


def _fold_fields(launch_command=None, **overrides):
    from sglang.srt.server_args import ServerArgs

    fields = {**_base_server_kwargs(), **overrides}
    target_exec = capture_target_execution_config(fields)
    apply_simulator_server_args(fields)
    raw = ServerArgs(**fields)
    if launch_command is not None:
        raw._launch_command = launch_command
    attach_target_execution_config(raw, target_exec)
    return simulation_server_args(raw)


def test_execution_flags_preserved_across_cpu_folding_and_pickle(monkeypatch):
    from sglang_simulator.simulation.types import SchedulerConfig

    _setup_folding_test(monkeypatch)
    fake_model_cfg = SimpleNamespace(dtype="torch.bfloat16", quantization="fp8")
    launch_cmd = ["--model-path", _base_server_kwargs()["model_path"], "--tp-size", "8"]
    native_opts = {
        "attention_backend": "fa3",
        "sampling_backend": "flashinfer",
        "moe_runner_backend": "flashinfer_trtllm",
        "moe_a2a_backend": "deepep",
        "quantization": "fp8",
        "enable_eplb": True,
        "ep_num_redundant_experts": 16,
        "dcp_comm_backend": "a2a",
        "dcp_replicate_q_proj": True,
    }
    folded = _fold_fields(
        launch_command=launch_cmd,
        tp_size=8,
        ep_size=8,
        dcp_size=4,
        kv_cache_dtype="fp8_e4m3",
        disable_decode_cuda_graph=True,
        cuda_graph_backend_decode="full",
        **native_opts,
    )
    cpu_neutral = {
        "attention_backend": "torch_native",
        "sampling_backend": "pytorch",
        "moe_runner_backend": "auto",
        "moe_a2a_backend": "none",
        "enable_eplb": False,
        "ep_num_redundant_experts": 0,
        "dcp_comm_backend": None,
        "disable_decode_cuda_graph": True,
        "cuda_graph_backend_decode": None,
        "cuda_graph_config": None,
        "_launch_command": launch_cmd,
    }
    assert all(getattr(folded, k) == v for k, v in cpu_neutral.items())
    folded.resolve_once()

    # Preserved native intent survives multiprocessing.spawn pickling.
    sched = resolve_scheduler_config(pickle.loads(pickle.dumps(folded)), fake_model_cfg)
    assert (sched.data_type, sched.kv_cache_data_type) == (DataType.BF16, DataType.FP8)
    assert (sched.dcp_size, sched.decode_cuda_graph_enabled) == (4, True)
    assert all(getattr(sched, f"native_{k}") == v for k, v in native_opts.items())

    # Default CUDA graph semantics stay consistent with and without a snapshot.
    standalone = SchedulerConfig()
    default_folded = _fold_fields(
        tp_size=1, disable_prefill_cuda_graph=False, disable_decode_cuda_graph=False
    )
    default_sched = resolve_scheduler_config(default_folded, fake_model_cfg)
    assert (
        default_sched.prefill_cuda_graph_enabled,
        default_sched.decode_cuda_graph_enabled,
    ) == (standalone.prefill_cuda_graph_enabled, standalone.decode_cuda_graph_enabled)

    # --cuda-graph-config precedence, DeepEP normal disable, PP prefill default,
    # and fail-closed validation on invalid JSON backend strings.
    cg_cases = (
        (
            {"decode": {"backend": "disabled"}},
            {"cuda_graph_backend_decode": "full"},
            True,
            False,
        ),
        (
            {"prefill": {"backend": "disabled"}, "decode": {"backend": "full"}},
            {"disable_decode_cuda_graph": True},
            False,
            True,
        ),
        (
            None,
            {"tp_size": 4, "moe_a2a_backend": "deepep", "deepep_mode": "normal"},
            False,
            False,
        ),
        (None, {"pp_size": 2}, False, True),
        (None, {"pp_size": 2, "cuda_graph_backend_prefill": "breakable"}, True, True),
    )
    for cg_json, extra, exp_pre, exp_dec in cg_cases:
        kw = {
            "tp_size": 1,
            "cuda_graph_config": cg_json,
            "disable_prefill_cuda_graph": False,
            "disable_decode_cuda_graph": False,
            **extra,
        }
        cg = _fold_fields(**kw)
        assert (
            cg.cuda_graph_config,
            cg.cuda_graph_backend_decode,
            cg.disable_decode_cuda_graph,
        ) == (None, None, True)
        cg.resolve_once()
        s = resolve_scheduler_config(cg, fake_model_cfg)
        assert (s.prefill_cuda_graph_enabled, s.decode_cuda_graph_enabled) == (
            exp_pre,
            exp_dec,
        )
    with pytest.raises(ValueError, match="not allowed"):
        apply_simulator_server_args(
            {
                **_base_server_kwargs(),
                "cuda_graph_config": {"decode": {"backend": "disable"}},
            }
        )


def test_moe_validation_and_redundant_experts_meta_memory(tmp_path, monkeypatch):
    from sglang_simulator.compat import CPU_MOE_OVERRIDES
    from sglang_simulator.simulation.sglang.meta_layout import (
        build_meta_model,
        storage_bytes,
    )

    from sglang.srt import runtime_context as rc
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.utils.network import get_free_port

    _setup_folding_test(monkeypatch)
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    fake_model_cfg = SimpleNamespace(dtype="torch.bfloat16", quantization=None)

    # Valid MoE/EPLB/Waterfill/FlashInfer combos expand EP=TP & neutralize in resolved_dict().
    checked_keys = (
        "moe_a2a_backend",
        "enable_eplb",
        "ep_dispatch_algorithm",
        "enable_waterfill",
        "flashinfer_a2a_dispatch_type",
    )
    for opts, exp in (
        ({"moe_a2a_backend": "deepep"}, ("deepep", False, None)),
        ({"moe_a2a_backend": "deepep", "ep_size": 4}, ("deepep", False, None)),
        ({"enable_waterfill": True}, ("deepep", True, None)),
        (
            {
                "moe_a2a_backend": "deepep",
                "enable_eplb": True,
                "ep_dispatch_algorithm": "static",
            },
            ("deepep", False, "static"),
        ),
        (
            {
                "attn_dp_size": 2,
                "moe_a2a_backend": "flashinfer_nvlink_one_sided",
                "quantization": "mxfp8",
                "moe_runner_backend": "flashinfer_trtllm",
                "flashinfer_a2a_dispatch_type": "mxfp8",
            },
            ("flashinfer_nvlink_one_sided", False, None),
        ),
    ):
        folded = _fold_fields(tp_size=8, **opts)
        folded.resolve_once()
        folded.check_server_args()
        r = folded.resolved_dict()
        assert (folded.ep_size, folded.moe_a2a_backend) == (1, "none")
        assert all(r[k] == CPU_MOE_OVERRIDES[k] for k in checked_keys)
        s = resolve_scheduler_config(folded, fake_model_cfg)
        assert (s.ep_size, s.moe_tp_size) == (8, 1)
        assert (
            s.native_moe_a2a_backend,
            s.native_enable_waterfill,
            s.native_ep_dispatch_algorithm,
        ) == exp

    # Structural MoE/EPLB invariants fail closed before CPU override (kernel/runner
    # matrices are intentionally not duplicated as static allowlists).
    for bad in (
        {
            "tp_size": 8,
            "moe_a2a_backend": "deepep",
            "enable_eplb": True,
            "expert_distribution_recorder_mode": "per_token",
        },
        {"tp_size": 8, "moe_a2a_backend": "none", "ep_dispatch_algorithm": "static"},
        {
            "tp_size": 8,
            "moe_a2a_backend": "deepep",
            "flashinfer_a2a_dispatch_type": "mxfp8",
        },
        {"tp_size": 1, "ep_size": 1, "enable_eplb": True},
    ):
        with pytest.raises(ValueError):
            apply_simulator_server_args({**_base_server_kwargs(), **bad})

    # Redundant experts and A2A replicated shared-expert sizing are restored inside
    # model_parallel_layout() and cleaned up on exit.
    moe_dir = tmp_path / "tiny-qwen2-moe"
    moe_dir.mkdir()
    (moe_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2MoeForCausalLM"],
                "model_type": "qwen2_moe",
                "hidden_size": 256,
                "intermediate_size": 512,
                "moe_intermediate_size": 128,
                "shared_expert_intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_experts": 16,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "vocab_size": 1024,
                "max_position_embeddings": 2048,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )

    def _meta_weight_bytes(*, a2a: str, redundant: int) -> int:
        folded = _fold_fields(
            model_path=str(moe_dir),
            tp_size=4,
            ep_size=4,
            moe_a2a_backend=a2a,
            ep_num_redundant_experts=redundant,
            disable_shared_experts_fusion=True,
        )
        assert (folded.ep_num_redundant_experts, folded.moe_a2a_backend) == (0, "none")
        ctx = rc.create_context(folded, role="scheduler", ranks=rc.SpawnRanks(0))
        with rc.use_context(ctx):
            ps.init_distributed_environment(
                1, 0, f"tcp://127.0.0.1:{get_free_port()}", 0, "gloo"
            )
            try:
                ps.initialize_model_parallel(backend="gloo")
                with model_parallel_layout(folded):
                    assert (
                        rc.get_parallel().ep_size,
                        rc.get_exec().moe.ep_num_redundant_experts,
                        get_moe_a2a_backend().value,
                    ) == (4, redundant, a2a)
                    nbytes = storage_bytes(
                        build_meta_model(ModelConfig.from_server_args(folded), "cpu")
                    )
                assert rc.get_exec().moe.ep_num_redundant_experts == 0
                assert get_moe_a2a_backend().is_none()
                return nbytes
            finally:
                ps.destroy_model_parallel()
                ps.destroy_distributed_environment()

    one_expert_bytes = 3 * 256 * 128 * 2
    none_0 = _meta_weight_bytes(a2a="none", redundant=0)
    deepep_0 = _meta_weight_bytes(a2a="deepep", redundant=0)
    deepep_4 = _meta_weight_bytes(a2a="deepep", redundant=4)
    # DeepEP replicates shared_expert per rank (+3/4 of a full MLP vs TP=4 sharding).
    assert deepep_0 - none_0 == one_expert_bytes * 3 // 4
    # 16 -> 20 experts across EP=4 adds 1 local BF16 routed expert.
    assert deepep_4 - deepep_0 == one_expert_bytes


def test_iter_folded_parallel_layouts_enumerates_replica_lanes():
    from sglang.srt.runtime_context import get_parallel

    topology = SimpleNamespace(
        tp_size=8,
        ep_size=2,
        attn_dp_size=2,
        attn_cp_size=2,
        dcp_size=1,
        enable_cp_tp_group_sharing=False,
        ep_join_rank_offset=0,
    )
    server_args = SimpleNamespace(_simulator_parallel=topology)
    seen = []
    with get_parallel().override(
        pp_size=1,
        pp_rank=0,
        tp_size=2,
        tp_rank=1,
        attn_dp_size=2,
        attn_dp_rank=1,
        attn_cp_size=1,
        attn_cp_rank=0,
        attn_tp_size=1,
        attn_tp_rank=0,
        tp_group=SimpleNamespace(world_size=2, ranks=[0, 1]),
        attn_tp_group=SimpleNamespace(),
        attn_cp_group=SimpleNamespace(),
        moe_ep_group=SimpleNamespace(),
        moe_tp_group=SimpleNamespace(),
    ):
        for ctx in iter_folded_parallel_layouts(server_args):
            with ctx:
                p = get_parallel()
                seen.append((p.tp_rank, p.attn_cp_rank, p.attn_tp_rank, p.attn_tp_size))

    assert seen == [(4, 0, 0, 2), (5, 0, 1, 2), (6, 1, 0, 2), (7, 1, 1, 2)]


def test_controller_folded_cp_blocking_pacing_and_chunked_prefetch(
    monkeypatch: pytest.MonkeyPatch,
):
    from queue import Queue

    import sglang_simulator.simulation.sglang.cache_controller as cc_mod
    import torch
    from sglang_simulator.simulation.manager import StateManager
    from sglang_simulator.simulation.sglang.cache_controller import (
        C_HiCacheController,
        _complete_sidecar_prefetch,
        _intra_stage_hits_sync_groups,
    )
    from sglang_simulator.simulation.sglang.req_stats_manager import (
        request_stats_manager,
    )
    from sglang_simulator.simulation.sglang.sgl_kernel_hook import (
        install_load_utils_stub,
    )

    install_load_utils_stub()
    from sglang.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
        PoolTransferResult,
    )
    from sglang.srt.runtime_context import get_parallel

    released = []

    class _MiniController:
        page_size = 16

        def __init__(self):
            self.enable_storage = True
            self.backup_skip = True
            self.prefetch_threshold = 32
            self.prefetch_queue = Queue()
            self.prefetch_hit_queue = Queue()
            self.prefetch_buffer = None
            self.backup_queue = Queue()
            self.ack_backup_queue = Queue()
            self.prefetch_hits_sync_groups = []
            self.mem_pool_host = SimpleNamespace(size_per_token=100)
            self.storage_backend = SimpleNamespace(
                batch_set=lambda keys, vals, extra: len(keys) == len(vals),
                batch_get_v2=lambda transfers: {
                    t.name: [True] * len(t.keys or ()) for t in transfers
                },
            )

        def reset(self):
            self.prefetch_queue.queue.clear()
            self.prefetch_hit_queue.queue.clear()

        def _stop_storage_threads(self):
            for q_name in (
                "prefetch_queue",
                "backup_queue",
                "prefetch_buffer",
                "prefetch_sync_queue",
            ):
                q = getattr(self, q_name, None)
                if q is not None:
                    q.put_nowait(None)

        def terminate_prefetch(self, op):
            op._terminated_flag = True
            return op.completed_tokens, op.hash_value

        def _storage_hit_query(self, op):
            return ["h0", "h1", "h2", "h3"], op._hit_tokens

        def _sync_trailing_keys(self, transfers, hashes, hit_pages):
            pass

        def _resolve_sidecar_nonkv_derived_pool_transfers(self, _op):
            pass

        def append_host_mem_release(self, host_indices=None, extra_pools=None):
            released.append((host_indices, extra_pools))

        def get_attn_cp_rank_and_size(self):
            return 0, 1

        def _generate_storage_config(
            self, model_name=None, storage_backend_extra_config=None, **kwargs
        ):
            cp_rank, cp_size = self.get_attn_cp_rank_and_size()
            return SimpleNamespace(
                tp_rank=get_parallel().tp_rank,
                attn_cp_rank=cp_rank,
                attn_cp_size=cp_size,
            )

        def _generic_page_set(self, hash_values, host_indices, extra_info=None):
            return False

    C_HiCacheController.hook(_MiniController)
    ctrl = _MiniController()
    assert ctrl._generic_page_set(["h0", "h1"], torch.arange(32))

    monkeypatch.setattr(
        ConfigManager, "get_scheduler_config", classmethod(lambda cls: None)
    )
    with get_parallel().override(tp_rank=0):
        assert ctrl._generate_storage_config().attn_cp_size == 1

    topology = SimpleNamespace(
        tp_size=4,
        ep_size=1,
        attn_dp_size=1,
        attn_cp_size=2,
        dcp_size=1,
        enable_cp_tp_group_sharing=False,
        ep_join_rank_offset=0,
    )
    monkeypatch.setattr(
        ConfigManager,
        "get_scheduler_config",
        classmethod(
            lambda cls: SimpleNamespace(
                server_info=SimpleNamespace(_simulator_parallel=topology)
            )
        ),
    )
    groups = {
        f"{name}_group": SimpleNamespace(world_size=1, ranks=[0])
        for name in ("tp", "attn_tp", "attn_cp", "moe_ep", "moe_tp")
    }
    with get_parallel().override(
        pp_size=1,
        pp_rank=0,
        tp_size=1,
        tp_rank=0,
        attn_dp_size=1,
        attn_dp_rank=0,
        attn_cp_size=1,
        attn_cp_rank=0,
        attn_tp_size=1,
        attn_tp_rank=0,
        **groups,
    ):
        folded_cfg = ctrl._generate_storage_config()
    assert [
        (c.tp_rank, c.attn_cp_rank, c.attn_cp_size)
        for c in folded_cfg._sim_folded_configs
    ] == [(0, 0, 2), (1, 0, 2), (2, 1, 2), (3, 1, 2)]

    # Decode-side "__storage_hit_query__" probes must not create phantom RequestStats,
    # and below-threshold hits still flow through prefetch_hit_queue.
    request_stats_manager.reset()
    StateManager.reset()
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    monkeypatch.setattr(C_HiCacheController, "DISK_READ_BANDWIDTH_BYTES", 2560.0)
    StateManager.set_global_clock(0.0)
    probe_op = SimpleNamespace(
        request_id="__storage_hit_query__",
        _terminated_flag=False,
        _hit_tokens=16,
        hash_value=[],
        storage_hit_count=0,
    )
    ctrl.prefetch_queue.put(probe_op)
    ctrl.handle_prefetch_operation()
    assert ctrl.prefetch_hit_queue.get_nowait() is probe_op
    assert "__storage_hit_query__" not in request_stats_manager.stats

    # Base operations without pool_transfers, sidecar completion, and chunked release.
    ctrl.prefetch_sync_queue = Queue()
    ctrl._stop_storage_threads()
    assert (
        ctrl.prefetch_queue.empty()
        and ctrl.backup_queue.empty()
        and ctrl.prefetch_buffer.empty()
        and ctrl.prefetch_sync_queue.empty()
    )
    base_backup = SimpleNamespace(id=1)
    ctrl.backup_queue.put(None)
    ctrl.backup_queue.put(base_backup)
    ctrl.handle_backup_operation()
    assert ctrl.ack_backup_queue.get_nowait() is base_backup

    swa_transfer = PoolTransfer(
        name=PoolName.SWA,
        keys=["h0", "h1"],
        hit_policy=PoolHitPolicy.TRAILING_PAGES,
        host_indices=torch.arange(32),
    )
    sidecar_op = SimpleNamespace(
        completed_tokens=32,
        hash_value=["h0", "h1"],
        sidecar_hash_values=None,
        sidecar_hit_pages=0,
        pool_transfers=[swa_transfer],
        pool_storage_result=PoolTransferResult.empty(),
        pool_transfers_done=False,
    )
    _complete_sidecar_prefetch(ctrl, sidecar_op)
    assert sidecar_op.pool_transfers_done is True
    assert sidecar_op.pool_storage_result.extra_pool_hit_pages == {PoolName.SWA: 2}

    partial_sidecar_op = SimpleNamespace(
        completed_tokens=16,
        hash_value=["h0", "h1"],
        sidecar_hash_values=None,
        sidecar_hit_pages=0,
        pool_transfers=[swa_transfer],
        pool_storage_result=PoolTransferResult.empty(),
        pool_transfers_done=False,
    )
    assert _complete_sidecar_prefetch(ctrl, partial_sidecar_op) is None
    assert partial_sidecar_op.pool_transfers_done is False

    sidecar = [PoolTransfer(name=PoolName.SWA, host_indices=torch.arange(16))]
    chunk_op = SimpleNamespace(
        request_id="r_chunk",
        _terminated_flag=False,
        completed_tokens=0,
        host_indices=torch.arange(64),
        hash_value=["h0", "h1", "h2", "h3"],
        pool_transfers=sidecar,
        pool_transfers_done=False,
    )
    chunk_op.mark_terminate = lambda: setattr(chunk_op, "_terminated_flag", True)
    ctrl.reset()
    StateManager.set_global_clock(5.0)
    ctrl.prefetch_buffer.put(chunk_op)
    # Initial OFFLINE arrival tick (and repeated ticks without clock advance) transfers 0 tokens.
    ctrl.handle_prefetch_operation()
    assert chunk_op.completed_tokens == 0
    ctrl.handle_prefetch_operation()
    assert chunk_op.completed_tokens == 0
    StateManager.set_global_clock(6.0)
    ctrl.handle_prefetch_operation()
    assert chunk_op.completed_tokens == 16
    chunk_op.mark_terminate()
    # Terminated chunked operation retires immediately even with 0 elapsed virtual clock.
    ctrl.handle_prefetch_operation()
    assert released[-1][0].tolist() == list(range(16, 64))
    assert released[-1][1] is sidecar
    ctrl.reset()
    assert ctrl.sim_prefetch_buffer.empty() and ctrl.chunked_prefetch_operation is None

    # Logical-only KV anchor (size_per_token == 0) paces L3 prefetches by sidecar pool bytes.
    ctrl.mem_pool_host = SimpleNamespace(
        size_per_token=0,
        entry_map={
            PoolName.SWA: SimpleNamespace(host_pool=SimpleNamespace(size_per_token=100))
        },
    )
    logical_op = SimpleNamespace(
        request_id="r_logical",
        _terminated_flag=False,
        completed_tokens=0,
        host_indices=torch.arange(64),
        hash_value=["h0", "h1", "h2", "h3"],
        pool_transfers=[PoolTransfer(name=PoolName.SWA, host_indices=torch.arange(64))],
        pool_transfers_done=False,
    )
    logical_op.mark_terminate = lambda: setattr(logical_op, "_terminated_flag", True)
    StateManager.set_global_clock(10.0)
    ctrl.prefetch_buffer.put(logical_op)
    ctrl.handle_prefetch_operation()
    StateManager.set_global_clock(11.0)
    ctrl.handle_prefetch_operation()
    assert logical_op.completed_tokens == 16
    ctrl.reset()
    ctrl.mem_pool_host = SimpleNamespace(size_per_token=100)

    # BLOCKING mode paces cold-engine L3 prefetches on monotonic wall-clock deltas.
    with monkeypatch.context() as blk_mp:
        blk_mp.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
        clock_ticks = iter([10.0, 11.0, 12.5])
        blk_mp.setattr(cc_mod.time, "monotonic", lambda: next(clock_ticks))
        blk_op = SimpleNamespace(
            request_id="r_blk",
            _terminated_flag=False,
            completed_tokens=0,
            host_indices=torch.arange(32),
            hash_value=["h0", "h1"],
            pool_transfers=None,
            pool_transfers_done=True,
        )
        blk_op.mark_terminate = lambda: setattr(blk_op, "_terminated_flag", True)
        ctrl.prefetch_buffer.put(blk_op)
        ctrl.handle_prefetch_operation()
        assert blk_op.completed_tokens == 0 and ctrl.sim_last_prefetch_wall_ts == 10.0
        ctrl.handle_prefetch_operation()
        assert blk_op.completed_tokens == 16
        ctrl.handle_prefetch_operation()
        assert blk_op.completed_tokens == 32 and blk_op._terminated_flag is True
        assert ctrl.sim_last_prefetch_wall_ts is None

    # Multi-stage PP OFFLINE prefetch advances on non-zero PP stages (even when
    # current_inference_dur is 0.0), commits via ack_prefetch_queue when
    # prefetch_completion_sync_groups is active, and signals pp_prefetch_states
    # for buffer_only PP ticketed operations.
    import threading

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    monkeypatch.setattr(StateManager, "get_current_inference_dur", lambda: 0.0)
    monkeypatch.setattr(cc_mod, "is_pp_rank_zero", lambda: False)
    ctrl.ack_prefetch_queue = Queue()
    ctrl.prefetch_completion_sync_groups = [object()]
    pp_cache_op = SimpleNamespace(
        request_id="r_pp_cache",
        _terminated_flag=False,
        completed_tokens=0,
        host_indices=torch.arange(32),
        hash_value=["h0", "h1"],
        sidecar_hash_values=None,
        sidecar_hit_pages=0,
        pool_transfers=[swa_transfer],
        pool_storage_result=PoolTransferResult.empty(),
        pool_transfers_done=False,
        ack_releases_incomplete_host_indices=True,
    )
    pp_cache_op.mark_terminate = lambda: setattr(pp_cache_op, "_terminated_flag", True)
    ctrl.prefetch_buffer.put(pp_cache_op)
    ctrl.handle_prefetch_operation()
    pp_ack = ctrl.ack_prefetch_queue.get_nowait()
    assert pp_ack.completed_req is True and pp_ack.completed_tokens == 32
    assert pp_ack.pool_hits == {PoolName.SWA: 2}
    # Under multi-rank sync, operation fields remain untouched until _drain_ack_prefetch
    # commits them in lockstep, avoiding PP0 vs PP1 divergence on early termination.
    assert pp_cache_op.completed_tokens == 0
    assert pp_cache_op.pool_transfers_done is False
    assert pp_cache_op._terminated_flag is False

    # Scheduler-thread hit queries filter out the cross-PP sync group (which
    # would deadlock event_loop_pp when PP0 ingests a request ahead of PP1)
    # while preserving intra-stage TP/CP sync groups.
    import torch.distributed as dist

    tp_pg, pp_pg = object(), object()
    rank_map = {tp_pg: [0, 1], pp_pg: [0, 2]}
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda g: len(rank_map[g]))
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda g: rank_map[g])
    ctrl.pp_group = pp_pg
    ctrl.prefetch_hits_sync_groups = [tp_pg, pp_pg]
    intra_groups = _intra_stage_hits_sync_groups(ctrl)
    assert intra_groups == [tp_pg]
    assert _intra_stage_hits_sync_groups(ctrl) is intra_groups
    ctrl.pp_group = None
    ctrl.prefetch_hits_sync_groups = []
    empty_groups = _intra_stage_hits_sync_groups(ctrl)
    assert empty_groups == [] and _intra_stage_hits_sync_groups(ctrl) is empty_groups

    # OFFLINE UnifiedRadixCache prefetch timeout uses virtual global clock rather
    # than wall-clock PollTimer, while BLOCKING retains native wall-clock timing.
    from sglang_simulator.simulation.sglang.unified_radix_cache import (
        C_UnifiedRadixCacheHook,
    )

    class _MiniWaitTimer:
        def __init__(self):
            self.started_at = None

        @property
        def running(self):
            return self.started_at is not None

        def observe(self, ready: bool):
            if not ready and not self.running:
                self.started_at = 999.0

        def elapsed(self):
            return 100.0 if self.running else 0.0

    class _MiniUnifiedCache:
        page_size = 16
        prefetch_stop_policy = "timeout"
        prefetch_timeout_base = 1.0
        prefetch_timeout_per_page = 0.25

        def __init__(self):
            self._storage_prefetch_wait = {}
            self.cache_controller = None
            self.committed_tokens = None

        def check_hicache_events(self):
            return None

        def _all_reduce_storage_drain(self, vote):
            # Simulate PP0 propagating 16 salvaged tokens while PP1 pre-queued 32.
            vote[0] = 16

        def _handle_prefetch_result(self, operation):
            self.committed_tokens = operation.completed_tokens

        def _drain_storage_control_queues_impl(
            self,
            n_storage_hit=None,
            n_ack_prefetch=None,
            n_backup=None,
            n_release=None,
            extra_release_counts=None,
            log_metrics=False,
        ):
            return n_storage_hit

        def _start_storage_prefetch_wait(self, request, requested_tokens):
            if request not in self._storage_prefetch_wait:
                w = SimpleNamespace(
                    timeout_s=self.prefetch_timeout_base
                    + (requested_tokens // self.page_size)
                    * self.prefetch_timeout_per_page,
                    expired=False,
                    timer=_MiniWaitTimer(),
                )
                w.timer.observe(ready=False)
                self._storage_prefetch_wait[request] = w

        def _storage_prefetch_wait_expired(self, request):
            w = self._storage_prefetch_wait.get(request)
            return w is not None and (
                w.expired or (w.timer.running and w.timer.elapsed() > w.timeout_s)
            )

    C_UnifiedRadixCacheHook.hook(_MiniUnifiedCache)
    ucache = _MiniUnifiedCache()
    ucache.cache_controller = ctrl
    ctrl.ack_prefetch_queue.put(pp_ack)
    ucache._handle_prefetch_result(pp_cache_op)
    assert ucache.committed_tokens == 16 and pp_cache_op.completed_tokens == 16
    assert pp_ack.completed_tokens == 16 and pp_ack.pool_hits is None
    assert pp_cache_op.pool_transfers_done is False
    ctrl.ack_prefetch_queue.get_nowait()

    monkeypatch.setattr(cc_mod, "is_pp_rank_zero", lambda: True)
    hit_op = SimpleNamespace(
        request_id="r_pp_asym",
        storage_hit_count=32,
        hash_value=["h0", "h1"],
        query_pool_hit_pages={PoolName.KV: 2, PoolName.SWA: 2},
    )
    # Two-way controller._all_reduce across prefetch_completion_sync_groups clamps
    # PP0's hit count, query_pool_hit_pages, and recv_storage_hit_len when PP1 misses.
    ctrl._all_reduce = lambda tensor, _op, _groups: tensor.fill_(0)
    try:
        ctrl.prefetch_hit_queue.put(hit_op)
        assert ucache._drain_storage_control_queues_impl(n_storage_hit=1) == 1
        assert hit_op.storage_hit_count == 0 and hit_op.hash_value == []
        assert hit_op.query_pool_hit_pages == {PoolName.KV: 0, PoolName.SWA: 0}
        assert (
            request_stats_manager.get_req_stats("r_pp_asym").recv_storage_hit_len == 0
        )
        ctrl.prefetch_hit_queue.get_nowait()
    finally:
        del ctrl._all_reduce

    # Multi-stage PP delegates hit-query reduction to _sync_prefetch_hit_query
    # (preserving sparse TRAILING_PAGES checkpoints) and MIN-reduces sidecar
    # pool_hits across ranks when full KV hits on every rank.
    ucache.pp_size = 2
    sparse_op = SimpleNamespace(
        request_id="r_pp_sparse",
        storage_hit_count=48,
        all_hash_values=["h0", "h1", "h2"],
        hash_value=["h0", "h1", "h2"],
    )
    ctrl._sync_prefetch_hit_query = lambda _op, _count: 16
    ctrl._host_pool_schema = lambda _groups: [PoolName.SWA]
    ctrl._all_reduce = lambda tensor, _op, _groups: (
        tensor.__setitem__(0, 0) if tensor.numel() == 1 else None
    )
    try:
        ctrl.prefetch_hit_queue.put(sparse_op)
        assert ucache._drain_storage_control_queues_impl(n_storage_hit=1) == 1
        assert sparse_op.storage_hit_count == 16 and sparse_op.hash_value == ["h0"]
        assert (
            request_stats_manager.get_req_stats("r_pp_sparse").recv_storage_hit_len
            == 16
        )
        ctrl.prefetch_hit_queue.get_nowait()

        full_kv_op = SimpleNamespace(
            request_id="r_pp_sidecar_min",
            _terminated_flag=False,
            completed_tokens=0,
            host_indices=torch.arange(32),
            hash_value=["h0", "h1"],
            pool_storage_result=PoolTransferResult.empty(),
            pool_transfers_done=False,
        )
        full_ack = SimpleNamespace(
            operation=full_kv_op,
            completed_tokens=32,
            pool_hits={PoolName.SWA: 2},
        )
        ctrl.ack_prefetch_queue.put(full_ack)
        ucache._handle_prefetch_result(full_kv_op)
        assert full_ack.pool_hits == {PoolName.SWA: 0}
        assert full_kv_op.pool_storage_result.extra_pool_hit_pages == {PoolName.SWA: 0}
        ctrl.ack_prefetch_queue.get_nowait()

        # Asymmetric PP hybrid stage (PP0 holds only KV; PP1 holds KV + SWA) must
        # contribute _NO_POOL_VERDICT on PP0 rather than wiping PP1's SWA hits.
        ctrl._host_pool_schema = lambda _groups: [PoolName.KV, PoolName.SWA]
        seen_sidecar_votes = []

        def _asym_pp_reduce(tensor, _op, _groups):
            if tensor.numel() == 2:
                tensor[1] = -1
            else:
                seen_sidecar_votes.append(int(tensor[0].item()))
                tensor[0] = min(int(tensor[0].item()), 2)

        ctrl._all_reduce = _asym_pp_reduce
        ctrl.mem_pool_host = SimpleNamespace(
            size_per_token=100, entry_map={PoolName.KV: object()}
        )
        pp0_op = SimpleNamespace(
            request_id="r_pp_asym_stage0",
            _terminated_flag=False,
            completed_tokens=0,
            host_indices=torch.arange(32),
            hash_value=["h0", "h1"],
            pool_storage_result=PoolTransferResult.empty(),
            pool_transfers_done=True,
        )
        pp0_ack = SimpleNamespace(operation=pp0_op, completed_tokens=32, pool_hits=None)
        ctrl.ack_prefetch_queue.put(pp0_ack)
        ucache._handle_prefetch_result(pp0_op)
        assert seen_sidecar_votes == [1 << 30] and pp0_ack.pool_hits is None
        ctrl.ack_prefetch_queue.get_nowait()

        ctrl.mem_pool_host = SimpleNamespace(
            size_per_token=100,
            entry_map={PoolName.KV: object(), PoolName.SWA: object()},
        )
        pp1_op = SimpleNamespace(
            request_id="r_pp_asym_stage1",
            _terminated_flag=False,
            completed_tokens=0,
            host_indices=torch.arange(32),
            hash_value=["h0", "h1"],
            pool_storage_result=PoolTransferResult.empty(),
            pool_transfers_done=False,
        )
        pp1_ack = SimpleNamespace(
            operation=pp1_op, completed_tokens=32, pool_hits={PoolName.SWA: 2}
        )
        ctrl.ack_prefetch_queue.put(pp1_ack)
        ucache._handle_prefetch_result(pp1_op)
        assert pp1_ack.pool_hits == {PoolName.SWA: 2}
        assert pp1_op.pool_storage_result.extra_pool_hit_pages == {PoolName.SWA: 2}
        ctrl.ack_prefetch_queue.get_nowait()
        ctrl.mem_pool_host = SimpleNamespace(size_per_token=100)
    finally:
        ucache.pp_size = 1
        del ctrl._sync_prefetch_hit_query
        del ctrl._host_pool_schema
        del ctrl._all_reduce

    # assume_stored=True verifies L3 presence on transfer and fails soft on L3 clear.
    monkeypatch.setattr(cc_mod, "is_pp_rank_zero", lambda: True)
    ctrl.ack_prefetch_queue = None
    ctrl.prefetch_completion_sync_groups = []
    ctrl.storage_backend.batch_exists = lambda keys: 1
    assumed_op = SimpleNamespace(
        request_id="r_assumed",
        _terminated_flag=False,
        assume_stored=True,
        completed_tokens=0,
        host_indices=torch.arange(32),
        hash_value=["h0", "h1"],
        pool_transfers=sidecar,
        pool_transfers_done=False,
    )
    assumed_op.mark_terminate = lambda: setattr(assumed_op, "_terminated_flag", True)
    StateManager.set_global_clock(20.0)
    ctrl.prefetch_buffer.put(assumed_op)
    ctrl.handle_prefetch_operation()
    StateManager.set_global_clock(22.0)
    ctrl.handle_prefetch_operation()
    assert assumed_op.completed_tokens == 16
    assert assumed_op.pool_transfers_done is False
    assert released[-1][0].tolist() == list(range(16, 32))
    assert released[-1][1] is sidecar
    monkeypatch.setattr(cc_mod, "is_pp_rank_zero", lambda: False)
    StateManager.set_global_clock(0.0)
    ucache._start_storage_prefetch_wait("req_off", 32)
    assert ucache._storage_prefetch_wait["req_off"].timer.started_at == 0.0
    # Even though wall-clock elapsed() returns 100.0s, virtual clock is 1.4s <= 1.5s.
    StateManager.set_global_clock(1.4)
    assert ucache._storage_prefetch_wait_expired("req_off") is False
    StateManager.set_global_clock(1.6)
    assert ucache._storage_prefetch_wait_expired("req_off") is True

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    ucache._start_storage_prefetch_wait("req_blk", 32)
    assert ucache._storage_prefetch_wait["req_blk"].timer.started_at == 999.0
    assert ucache._storage_prefetch_wait_expired("req_blk") is True
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    StateManager.reset()

    from sglang_simulator.simulation.sglang.cache_controller import (
        C_HybridCacheController,
    )

    class _MiniHybridController(_MiniController):
        def is_pp_prefetch_ready(self, rid):
            st = self.pp_prefetch_states.get(rid)
            return st is not None and not st.consumed and st.ready_event.is_set()

        def take_ready_pp_prefetch(self, rid):
            st = self.pp_prefetch_states.get(rid)
            if st is None or st.consumed or not st.ready_event.is_set():
                return None
            st.consumed = True
            return st

    C_HybridCacheController.hook(_MiniHybridController)
    hctrl = _MiniHybridController()
    hctrl.prefetch_hit_queue = Queue()
    hctrl.prefetch_buffer = Queue()
    ready_ev = threading.Event()
    hctrl.pp_prefetch_state_lock = threading.Lock()
    pp_bcast_op = SimpleNamespace(
        request_id="r_pp_buf",
        _terminated_flag=False,
        is_pp_broadcast=True,
        completed_tokens=0,
        storage_hit_count=0,
        host_indices=torch.arange(32),
        hash_value=["h0", "h1"],
        pool_transfers=None,
        pool_transfers_done=True,
    )
    hctrl.pp_prefetch_states = {
        "r_pp_buf": SimpleNamespace(
            operation=pp_bcast_op,
            ready_event=ready_ev,
            release_requested=False,
            consumed=False,
        )
    }
    hctrl.prefetch_buffer.put(pp_bcast_op)
    assert hctrl.is_pp_prefetch_ready("r_pp_buf") is True
    assert ready_ev.is_set() and pp_bcast_op.storage_hit_count == 32
    assert hctrl.take_ready_pp_prefetch("r_pp_buf") is not None
    monkeypatch.setattr(cc_mod, "is_pp_rank_zero", lambda: True)

    # Missing or non-positive disk_read_bandwidth_gb fails with a clear ValueError.
    monkeypatch.setattr(C_HiCacheController, "DISK_READ_BANDWIDTH_BYTES", None)
    monkeypatch.setattr(
        ConfigManager,
        "get_platform_config",
        classmethod(lambda cls: SimpleNamespace(disk_read_bandwidth=None)),
    )
    ctrl.prefetch_queue.put(probe_op)
    with pytest.raises(ValueError, match="disk_read_bandwidth_gb"):
        ctrl.handle_prefetch_operation()
