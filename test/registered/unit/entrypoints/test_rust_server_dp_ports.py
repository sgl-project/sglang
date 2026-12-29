import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sglang.api.v1 import api_types
from sglang.srt import rust_extensions
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import (
    derive_attention_ranks,
    get_context,
    get_parallel,
)
from sglang.srt.rust_server import config as rust_config
from sglang.srt.rust_server import server as rust_server
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _scheduler_for_typed_config(load_snapshot_writer=None, tree_cache=None):
    return SimpleNamespace(
        server_args=SimpleNamespace(
            enable_return_hidden_states=True,
            return_hidden_states_mode="last",
            engine_info_bootstrap_url="http://127.0.0.1:6789",
        ),
        model_config=SimpleNamespace(
            context_len=2048,
            vocab_size=1000,
            is_multimodal=False,
            is_image_understandable_model=False,
            is_audio_understandable_model=False,
            hf_config=SimpleNamespace(model_type=None, architectures=None),
            get_default_sampling_params=lambda: {},
        ),
        get_init_info=MagicMock(
            side_effect=AssertionError("typed config must not read late init info")
        ),
        kv_events_publisher=SimpleNamespace(
            local_kv_event_sources=MagicMock(
                return_value=[{"endpoint": "tcp://127.0.0.1:5557"}]
            ),
            local_kv_event_relay=MagicMock(return_value=None),
        ),
        page_size=16,
        tree_cache=tree_cache,
        rust_server_tokenizer_path=lambda: "tokenizer",
        tokenizer=None,
        max_total_num_tokens=1024,
        max_req_len=1024,
        max_req_input_len=1018,
        load_snapshot_writer=load_snapshot_writer,
        rust_server_endpoints=[{"dp_rank": 0, "endpoint": "http://127.0.0.1:30000"}],
    )


def _reported_deployment_info(tree_cache=None) -> api_types.DeploymentInfo:
    """The DeploymentInfo this rank's listener reports, decoded by the api.v1
    contract."""
    extension = MagicMock()
    with (
        patch.object(rust_config, "compute_num_reserved_tokens", return_value=0),
        patch.object(rust_config, "_launch_server_info", return_value="{}"),
    ):
        rust_config._build_server_args(
            _scheduler_for_typed_config(tree_cache=tree_cache), extension=extension
        )
    return api_types.DeploymentInfo.from_json_value(
        json.loads(extension.ServerArgs.call_args.kwargs["deployment_info"])
    )


@pytest.mark.parametrize(
    "server_args,ranks,expected",
    [
        ({"tp_size": 4, "attn_dp_size": 4}, {"attn_dp_rank": 2, "dp_rank": None}, 2),
        ({"dp_size": 2}, {"attn_dp_rank": 0, "dp_rank": 1}, 1),
        ({}, {"attn_dp_rank": 0, "dp_rank": None}, 0),
    ],
    ids=["attention-dp", "replica-dp", "no-dp"],
)
def test_deployment_info_reports_listener_dp_rank(server_args, ranks, expected):
    """Each DP listener must advertise its own rank, matching its KV-event
    source; a per-listener orchestrator cannot otherwise tell listeners apart."""
    extension = SimpleNamespace(
        DisaggregationMode=SimpleNamespace(
            Null="null", Prefill="prefill", Decode="decode"
        ),
        PlaintextListenerRoutes=SimpleNamespace(All="all", Probe="probe"),
        ModelConfig=MagicMock(return_value="model-config"),
        DefaultSamplingParams=MagicMock(return_value="sampling-defaults"),
        RequestLogConfig=MagicMock(),
        RuntimeLoggingConfig=MagicMock(),
        ServerArgs=MagicMock(return_value="server-args"),
    )
    with (
        get_context().override_server_args(**server_args),
        get_parallel().override(**ranks),
        patch.object(rust_extensions, "load_rust_extension", return_value=extension),
        patch.object(rust_config, "compute_num_reserved_tokens", return_value=0),
        patch.object(rust_config, "_launch_server_info", return_value="{}"),
    ):
        rust_config._build_server_args(_scheduler_for_typed_config())

    deployment_info = json.loads(
        extension.ServerArgs.call_args.kwargs["deployment_info"]
    )
    assert deployment_info["dp_rank"] == expected


def _unified_tree(*, is_eagle: bool) -> UnifiedRadixCache:
    tree = object.__new__(UnifiedRadixCache)
    tree.tree_core = SimpleNamespace(is_eagle=is_eagle)
    return tree


def _radix_tree(*, is_eagle: bool) -> RadixCache:
    tree = object.__new__(RadixCache)
    tree.is_eagle = is_eagle
    return tree


@pytest.mark.parametrize(
    "tree_cache,expected",
    [
        (_unified_tree(is_eagle=False), False),
        (_unified_tree(is_eagle=True), True),
        (_radix_tree(is_eagle=True), True),
        (SimpleNamespace(), None),
    ],
    ids=["recurrent-state-tree", "unified-bigram", "radix-bigram", "unknown-backend"],
)
def test_deployment_info_reports_the_tree_key_mode(tree_cache, expected):
    """KV event consumers hash queries as the tree keys pages: a tree with
    recurrent state keeps unigram keys under EAGLE, so the speculative
    algorithm alone is not the answer; an unknown backend reports nothing."""
    assert _reported_deployment_info(tree_cache).kv_cache_bigram_keys is expected


@pytest.mark.parametrize(
    "tokenizer,expected",
    [
        (None, -1),
        (SimpleNamespace(), -1),
        (SimpleNamespace(model_max_length=4096), 4096),
        # HF's unset sentinel, int(1e30), is not a 64-bit integer.
        (SimpleNamespace(model_max_length=int(1e30)), 2048),
    ],
    ids=["no-tokenizer", "no-attribute", "configured", "unset-sentinel"],
)
def test_tokenizer_model_max_length_matches_python_tokenize(tokenizer, expected):
    assert rust_config._tokenizer_model_max_length(tokenizer, 2048) == expected


@pytest.mark.parametrize(
    "nnodes,tp_size,attn_dp_size,ep_join_mode,ranks,expected",
    [
        (2, 4, 4, None, (0, 1, 2, 3), [0, 1, 0, 1]),
        (4, 4, 2, None, (0, 2), [0, 0]),
        (2, 2, 2, "scale", (0, 1), [0, 1]),
    ],
    ids=["multiple-listeners-per-node", "dp-spans-nodes", "scale-joiner"],
)
def test_dp_leaders_reuse_node_local_ports(
    nnodes, tp_size, attn_dp_size, ep_join_mode, ranks, expected
):
    with (
        get_context().override_server_args(
            nnodes=nnodes,
            tp_size=tp_size,
            attn_dp_size=attn_dp_size,
            ep_join_mode=ep_join_mode,
            host="0.0.0.0",
            port=30000,
        ),
        patch.object(rust_extensions, "load_rust_extension") as extension,
        patch.object(rust_server, "_partition_cores", return_value=(None, None)),
        patch.object(rust_server, "_build_server_args"),
        # A mock server would report a startup failure and signal the parent.
        patch.object(rust_server.RustServer, "_watch_fatal_failure"),
        patch.object(rust_server.RustServer, "_write_request_dumps"),
    ):
        parallel = get_parallel()
        ports = []
        for dp_rank, tp_rank in enumerate(ranks):
            scheduler = SimpleNamespace(
                server_args=SimpleNamespace(),
                model_config=SimpleNamespace(is_multimodal=False, is_generation=True),
            )
            with parallel.override(
                tp_rank=tp_rank,
                attn_dp_rank=dp_rank,
                attn_tp_rank=tp_rank % parallel.attn_tp_size,
                attn_cp_rank=0,
            ):
                ports.append(rust_server.RustServer.launch(scheduler).http_port)

        calls = extension.return_value.Server.call_args_list
        assert [c.kwargs["port_offset"] for c in calls] == expected
        # P/D bootstrap must register against the same ports Rust binds.
        assert ports == [30000 + offset for offset in expected]


def test_plain_dp_replicas_bind_their_own_ports():
    # Each replica is its own TP group led by TP rank 0, so the replica index
    # must separate the ports.
    with (
        get_context().override_server_args(
            tp_size=2, dp_size=2, host="0.0.0.0", port=30000
        ),
        patch.object(rust_extensions, "load_rust_extension") as extension,
        patch.object(rust_server, "_partition_cores", return_value=(None, None)),
        patch.object(rust_server, "_build_server_args"),
        # A mock server would report a startup failure and signal the parent.
        patch.object(rust_server.RustServer, "_watch_fatal_failure"),
        patch.object(rust_server.RustServer, "_write_request_dumps"),
    ):
        scheduler = SimpleNamespace(
            server_args=SimpleNamespace(),
            model_config=SimpleNamespace(is_multimodal=False, is_generation=True),
        )
        ports = []
        for dp_rank in range(2):
            with get_parallel().override(
                tp_rank=0,
                attn_tp_rank=0,
                attn_cp_rank=0,
                attn_dp_rank=0,
                dp_rank=dp_rank,
            ):
                ports.append(rust_server.RustServer.launch(scheduler).http_port)

        calls = extension.return_value.Server.call_args_list
        assert [c.kwargs["port_offset"] for c in calls] == [0, 1]
        assert ports == [30000, 30001]


@pytest.mark.parametrize(
    "server_args,leaders",
    [
        (
            {"nnodes": 2, "node_rank": 1, "tp_size": 4, "attn_dp_size": 4},
            [(2, 2), (3, 3)],
        ),
        (
            {
                "nnodes": 4,
                "node_rank": 1,
                "tp_size": 4,
                "pp_size": 2,
                "attn_dp_size": 2,
                "attn_cp_size": 2,
            },
            [(2, 1)],
        ),
        ({"tp_size": 2, "dp_size": 2}, [(0, 0), (0, 1)]),
        ({}, [(0, 3)]),
    ],
    ids=[
        "attention-dp-second-node",
        "pp-cp-first-stage",
        "plain-dp",
        "external-dp-rank",
    ],
)
def test_node_listeners_name_every_listener_on_the_node(server_args, leaders):
    """Given every (tp_rank, dp_rank) DP leader on one node, each of their
    listeners reports the same node table, whose entry for each listener is
    the port offset it binds and the DP rank it reports itself."""
    with (
        get_context().override_server_args(
            host="0.0.0.0", port=30000, grpc_port=40000, **server_args
        ),
        patch.object(rust_extensions, "load_rust_extension") as extension,
        patch.object(rust_server, "_partition_cores", return_value=(None, None)),
        patch.object(rust_server, "_build_server_args"),
        # A mock server would report a startup failure and signal the parent.
        patch.object(rust_server.RustServer, "_watch_fatal_failure"),
        patch.object(rust_server.RustServer, "_write_request_dumps"),
    ):
        parallel = get_parallel()
        reported = []
        for tp_rank, dp_rank in leaders:
            attn_tp_rank, attn_dp_rank = derive_attention_ranks(
                tp_rank=tp_rank,
                attn_tp_size=parallel.attn_tp_size,
                attn_cp_size=parallel.attn_cp_size,
            )
            with parallel.override(
                tp_rank=tp_rank,
                dp_rank=dp_rank,
                attn_dp_rank=attn_dp_rank,
                attn_tp_rank=attn_tp_rank,
                attn_cp_rank=0,
            ):
                rust_server.RustServer.launch(
                    SimpleNamespace(
                        server_args=SimpleNamespace(),
                        model_config=SimpleNamespace(
                            is_multimodal=False, is_generation=True
                        ),
                    )
                )
                reported.append(_reported_deployment_info())
        calls = extension.return_value.Server.call_args_list

    table = [
        api_types.NodeRustListener(
            port_offset=c.kwargs["port_offset"],
            dp_rank=info.dp_rank,
            http_port=30000 + c.kwargs["port_offset"],
            grpc_port=40000 + c.kwargs["port_offset"],
        )
        for c, info in zip(calls, reported)
    ]
    assert [info.node_listeners for info in reported] == [table] * len(leaders)


@pytest.mark.parametrize(
    "server_args,listeners_by_node",
    [
        ({"tp_size": 2}, [[(0, None)]]),
        ({"tp_size": 2, "dp_size": 2}, [[(0, 0), (0, 1)]]),
        ({"tp_size": 4, "attn_dp_size": 2}, [[(0, None), (2, None)]]),
        (
            {"nnodes": 2, "tp_size": 8, "attn_dp_size": 4},
            [[(0, None), (2, None)], [(4, None), (6, None)]],
        ),
        ({"nnodes": 2, "tp_size": 4, "dp_size": 2}, [[(0, 0), (0, 1)], []]),
    ],
    ids=["plain", "dp", "attention-dp", "multi-node-attention-dp", "dp-spans-nodes"],
)
def test_node_listener_ports_match_what_each_listener_binds(
    server_args, listeners_by_node
):
    # `listeners_by_node[node]`: the (TP rank, plain-DP rank) of each
    # scheduler on that node that hosts a listener.
    with (
        patch.object(rust_extensions, "load_rust_extension"),
        patch.object(rust_server, "_partition_cores", return_value=(None, None)),
        patch.object(rust_server, "_build_server_args"),
        # A mock server would report a startup failure and signal the parent.
        patch.object(rust_server.RustServer, "_watch_fatal_failure"),
        patch.object(rust_server.RustServer, "_write_request_dumps"),
    ):
        for node_rank, listeners in enumerate(listeners_by_node):
            with get_context().override_server_args(
                **server_args, node_rank=node_rank, host="0.0.0.0", port=30000
            ):
                parallel = get_parallel()
                bound = []
                for tp_rank, dp_rank in listeners:
                    scheduler = SimpleNamespace(
                        server_args=SimpleNamespace(),
                        model_config=SimpleNamespace(
                            is_multimodal=False, is_generation=True
                        ),
                    )
                    with parallel.override(
                        tp_rank=tp_rank,
                        attn_tp_rank=tp_rank % parallel.attn_tp_size,
                        attn_cp_rank=0,
                        attn_dp_rank=tp_rank // parallel.attn_tp_size,
                        dp_rank=dp_rank,
                    ):
                        bound.append(rust_server.RustServer.launch(scheduler).http_port)
                assert rust_server.node_listener_ports() == bound
                assert bound == list(range(30000, 30000 + len(listeners)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
