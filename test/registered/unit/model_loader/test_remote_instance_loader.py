"""Unit tests for RemoteInstanceModelLoader construction - no server, no weights."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import requests
import torch
from torch import nn

import sglang.srt.connector.remote_instance as connector_mod
import sglang.srt.model_executor.model_runner_components.remote_instance_weight_transporter as transporter_mod
import sglang.srt.model_executor.model_runner_components.weight_exporter as exporter_mod
import sglang.srt.model_executor.weight_checker as wc_mod
import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.remote_instance_weight_loader_utils as u
import sglang.srt.utils.device as device_mod
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    RemoteInstanceWeightLoaderBackend,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

EXTRA_CONFIG = {"enable_multithread_load": True, "num_threads": 64}

# ServerArgs forwards the backend as a plain str, so every case covers both that
# and the enum member; the loader's comparison holds only via the str mixin.
MODELEXPRESS_BACKENDS = (
    RemoteInstanceWeightLoaderBackend.MODELEXPRESS,
    "modelexpress",
)
OTHER_BACKENDS = (
    RemoteInstanceWeightLoaderBackend.NCCL,
    "nccl",
    RemoteInstanceWeightLoaderBackend.TRANSFER_ENGINE,
    "transfer_engine",
)
ALL_BACKENDS = MODELEXPRESS_BACKENDS + OTHER_BACKENDS


def _load_config(backend, extra_config=None):
    return LoadConfig(
        load_format=LoadFormat.REMOTE_INSTANCE,
        model_loader_extra_config=extra_config or {},
        remote_instance_weight_loader_backend=backend,
    )


def _mdl(*names: str, kvqr: bool = False) -> torch.nn.Module:
    m = torch.nn.Module()
    for n in names:
        c, (*ps, k) = m, n.split(".")
        for p in ps:
            c = c._modules.setdefault(p, torch.nn.Module())
        c.register_parameter(k, torch.nn.Parameter(torch.zeros(1)))
    m.post_remote_instance_nccl_recv_tensor = (lambda *_: None) if kvqr else None
    return m


def _seed(ds: tuple[str, ...], **kw) -> dict:
    p = {"tp_size": len(ds), "dp_rank": 0, "dp_size": 1, "pp_size": 1, **kw}
    rs = [
        {"checksums": {u._KEY: d}, "parallelism_info": [{"tp_rank": r, **p}]}
        for r, d in enumerate(ds)
    ]
    return {"success": True, "ranks": rs}


class TestRemoteInstanceModelLoaderExtraConfig(CustomTestCase):
    def test_modelexpress_backend_rejects_unknown_extra_config_key(self):
        for backend in MODELEXPRESS_BACKENDS:
            with self.subTest(backend=backend):
                with self.assertRaises(ValueError):
                    loader_mod.RemoteInstanceModelLoader(
                        _load_config(backend, {"num_thread": 64})
                    )

    def test_other_backends_reject_extra_config(self):
        for backend in OTHER_BACKENDS:
            with self.subTest(backend=backend):
                with self.assertRaises(ValueError):
                    loader_mod.RemoteInstanceModelLoader(
                        _load_config(backend, EXTRA_CONFIG)
                    )

    def _precheck(self, model, resp=None, *, status=200, err=None, tp_rank=0):
        cfg = _load_config("nccl")
        cfg.remote_instance_weight_loader_seed_instance_ip = "127.0.0.1"
        cfg.remote_instance_weight_loader_seed_instance_service_port = 30000
        cfg.remote_instance_weight_loader_send_weights_group_ports = [29500]
        cfg.tp_rank = tp_rank
        ret = NS(status_code=status, json=lambda: resp)
        p1 = patch.object(u.requests, "post", side_effect=err, return_value=ret)
        k = "_init_send_group_or_abort"
        bg = Mock(side_effect=StopIteration)
        args = (model, NS(build_group=bg), NS(dtype=torch.float32), NS(gpu_id=tp_rank))
        with p1, patch.object(loader_mod, k) as init:
            try:
                ldr = loader_mod.RemoteInstanceModelLoader(cfg)
                ldr.load_model_from_remote_instance_by_nccl(*args)
            except StopIteration:
                return True
            except Exception:
                self.assertFalse(init.called or bg.called)
                raise

    def test_digest_canonicalization_cache_and_admin_auth(self):
        fn, k = u.compute_nccl_param_names_digest, u.NCCL_PARAM_NAMES_DIGEST_KEY
        plain = _mdl("w", "a.attn.qkvr.weight", "b.attn.qkvr.bias")
        lora = _mdl("base_layer.w", "a.attn.qkvr.base_layer.weight", "b.attn.qkvr.bias")
        kvqr = _mdl("w", "a.attn.kvqr.weight", "b.attn.kvqr.bias", kvqr=True)
        d0 = fn(plain)
        self.assertEqual({d0}, {fn(lora), fn(kvqr)})
        self.assertNotEqual(d0, fn(_mdl("w", "a.attn.kvqr.weight", "b.attn.kvqr.bias")))
        self.assertNotEqual(d0, fn(_mdl("w", "b.attn.qkvr.bias", "a.attn.qkvr.weight")))
        self.assertEqual(AUTH_LEVELS["/weights_checker"], AuthLevel.ADMIN_FORCE)
        self.enterContext(published_topology(api_key="u", admin_api_key="k"))
        chk = wc_mod.WeightChecker(get_model=lambda: plain)
        with patch.object(wc_mod, "compute_nccl_param_names_digest", wraps=fn) as spy:
            p = chk.handle(k, role="target")
            self.assertEqual((p, spy.call_count), (chk.handle(k, role="target"), 1))
        r0 = {"checksums": p["checksums"], "parallelism_info": [p["parallelism_info"]]}
        res = NS(status_code=200, json=lambda: {"success": True, "ranks": [r0]})
        with patch.object(u.requests, "post", return_value=res) as post:
            out = u.get_remote_instance_nccl_param_names_digest("127.0.0.1", 30000)
        self.assertEqual(out, ((d0,), None))
        self.assertEqual(post.call_args[1]["headers"], {"Authorization": "Bearer k"})
        self.assertTrue(self._precheck(kvqr, _seed((d0,))))

    def test_same_names_with_other_sizes_are_refused(self):
        """Only names were compared, so a client whose weights had other sizes went
        on to the broadcast and hung together with the seed."""
        self.enterContext(published_topology())
        fn, seed = u.compute_nccl_param_names_digest, nn.Linear(4, 8)
        self.assertTrue(self._precheck(nn.Linear(4, 8), _seed((fn(seed),))))
        for client in (nn.Linear(2, 8), nn.Linear(4, 8, dtype=torch.float16)):
            with self.assertRaisesRegex(RuntimeError, "layout mismatch"):
                self._precheck(client, _seed((fn(seed),)))

    def test_fail_closed_and_tp_sharded_guard(self):
        fn, k = u.compute_nccl_param_names_digest, u.NCCL_PARAM_NAMES_DIGEST_KEY
        vlm, skip = _mdl("llm.w", "vis.w"), _mdl("llm.w")
        d_vlm, s = fn(vlm), (fn(skip),)
        self.enterContext(published_topology())
        with self.assertRaisesRegex(RuntimeError, "upgrade seed instance"):
            self._precheck(vlm, {"message": f"Unsupported action={k!r}"}, status=400)
        ovs = ({"pp_size": 2}, {"dp_size": 2}, {"dp_rank": 1}, {"tp_rank": True})
        bads = [_seed(s, **o) for o in ovs] + [_seed((d_vlm,)), _seed(s * 2)]
        kws = [{"resp": b} for b in bads]
        for kw in [*kws, {"status": 401}, {"err": requests.ConnectionError()}]:
            with self.assertRaises(RuntimeError):
                self._precheck(skip, **kw)
        dp_ov = {"dp_size": 1, "attn_dp_size": 1, "num_dp_ranks": 2}
        for ov, pat in (({"pp_size": 2}, "pp_size=2"), (dp_ov, "dp_size=2")):
            p_ov = get_parallel().override(**ov)
            with p_ov, self.assertRaisesRegex(RuntimeError, pat):
                self._precheck(skip, _seed(s))

        tp_ms = [_mdl("experts.0.w"), _mdl("experts.4.w")]
        cds, pp1 = tuple(fn(m) for m in tp_ms), NS(world_size=1)
        mp = patch.object(loader_mod, "model_parallel_is_initialized", lambda: True)
        self.enterContext(mp)

        def tp2(r, sds):
            ps = [((sds, None), cds[0]), (None, cds[1])]
            ag = lambda x: [x if i == r else ps[i] for i in (0, 1)]
            grp = NS(world_size=2, rank_in_group=r, all_gather_object=ag)
            err = AssertionError("rank != 0 queried seed") if r else None
            top = published_topology(ranks={"world_rank": r}, tp_size=2)
            with top, get_parallel().override(tp_group=grp, pp_group=pp1):
                return self._precheck(tp_ms[r], _seed(sds), err=err, tp_rank=r)

        for r in (0, 1):
            self.assertTrue(tp2(r, cds))
            with self.assertRaisesRegex(RuntimeError, "tp_rank=1"):
                tp2(r, (cds[0], d_vlm))


def _client_group_kwargs(device_type, *, xpu):
    """The process-group kwargs the client-side connector passes on ``device_type``."""
    connector = connector_mod.RemoteInstanceConnector(
        "tcp://127.0.0.1:29500", torch.device(device_type)
    )
    with (
        patch.object(connector_mod, "is_xpu", return_value=xpu),
        patch.object(connector_mod, "is_npu", return_value=False),
        patch.object(connector_mod, "init_custom_process_group") as init_group,
        patch.object(connector_mod, "sync_new_process_group") as sync,
    ):
        ok, _ = connector.build_group(gpu_id=1, tp_rank=0, instance_ip="10.0.0.2")
    assert ok
    # Seed and client must make the same first collective, or both hang.
    sync.assert_called_once_with(init_group.return_value, connector.device_id)
    return init_group.call_args.kwargs


def _seed_group_kwargs(*, xpu):
    """The process-group kwargs the seed-side exporter passes."""
    exporter = exporter_mod.WeightExporter(
        tp_rank=0,
        tp_size=1,
        gpu_id=1,
        get_model_path=lambda: "",
        get_model=lambda: nn.Linear(2, 2),
    )
    with (
        patch.object(exporter_mod, "is_xpu", return_value=xpu),
        patch.object(exporter_mod, "is_npu", return_value=False),
        patch.object(exporter_mod, "init_custom_process_group") as init_group,
        patch.object(exporter_mod, "sync_new_process_group") as sync,
        patch.object(
            exporter_mod.torch.distributed, "is_initialized", return_value=True
        ),
        patch.object(exporter_mod.current_platform, "empty_cache"),
    ):
        ok, _ = exporter.init_weights_send_group_for_remote_instance(
            master_address="10.0.0.1",
            ports="29500",
            group_rank=0,
            world_size=2,
            group_name="send_weights_10.0.0.2",
        )
    assert ok
    sync.assert_called_once_with(
        init_group.return_value, init_group.call_args.kwargs["device_id"]
    )
    return init_group.call_args.kwargs


class TestRemoteInstanceNcclGroupDevice(CustomTestCase):
    def test_xpu_seed_and_client_build_an_xccl_group(self):
        """Seed and client must agree on the backend, or the group init hangs."""
        client = _client_group_kwargs("xpu", xpu=True)
        seed = _seed_group_kwargs(xpu=True)
        self.assertEqual((client["backend"], seed["backend"]), ("xccl", "xccl"))
        self.assertEqual(client["device_id"], torch.device("xpu", 1))
        self.assertEqual(seed["device_id"], torch.device("xpu", 1))

    def test_cuda_keeps_nccl(self):
        client = _client_group_kwargs("cuda", xpu=False)
        seed = _seed_group_kwargs(xpu=False)
        self.assertEqual((client["backend"], seed["backend"]), ("nccl", "nccl"))
        self.assertEqual(seed["device_id"], torch.device("cuda", 1))


class TestRemoteInstanceTransferEngineRegistration(CustomTestCase):
    def test_xpu_merges_weight_blocks_from_the_xpu_allocator(self):
        """XPU weights live in torch.xpu's allocator; torch.cuda's snapshot has
        none of them, so reading it leaves nothing to register."""
        buf = torch.zeros(24)
        model = nn.Module()
        model.a = nn.Parameter(buf[:16].view(4, 4))
        model.b = nn.Parameter(buf[16:])
        model.c = nn.Parameter(torch.zeros(2))
        a, b, c = (p.data_ptr() for p in (model.a, model.b, model.c))
        snapshot = [
            {
                "blocks": [
                    {"address": a, "size": 64, "state": "active_allocated"},
                    {"address": b, "size": 32, "state": "active_allocated"},
                ]
            },
            {"blocks": [{"address": c, "size": 8, "state": "active_allocated"}]},
        ]
        engine = MagicMock()
        engine.register_memory.return_value = 0
        with (
            patch.object(device_mod, "is_cuda", return_value=False),
            patch.object(device_mod, "is_hip", return_value=False),
            patch.object(device_mod, "is_npu", return_value=False),
            patch.object(device_mod, "is_xpu", return_value=True),
            patch.object(torch.xpu, "memory_snapshot", return_value=snapshot),
            patch.object(
                torch.cuda,
                "memory_snapshot",
                side_effect=AssertionError("read the CUDA allocator"),
            ),
        ):
            info = u.register_memory_region(model, engine)
        registered = [c.args for c in engine.register_memory.call_args_list]
        self.assertEqual(registered, [(a, 96), (c, 8)])
        self.assertEqual(set(info), {"a", "b", "c"})


def _publish_after_load(*, start_seed, registered_while_loading):
    """Run the post-load publish step; returns (registered now, published)."""
    with (
        patch.object(transporter_mod, "get_parallel"),
        patch.object(transporter_mod, "get_model") as get_model,
        patch.object(
            transporter_mod,
            "remote_instance_transfer_engine_enabled",
            return_value=True,
        ),
        patch.object(
            transporter_mod, "register_memory_region", return_value={"w": (1, 1, 1)}
        ) as register,
    ):
        get_model.return_value.remote_instance_weight_loader_backend = "transfer_engine"
        get_model.return_value.remote_instance_weight_loader_start_seed_via_transfer_engine = start_seed
        transporter = transporter_mod.RemoteInstanceWeightTransporter(
            get_model=lambda: MagicMock(), gpu_id=0, engine=MagicMock()
        )
        if registered_while_loading:
            transporter.weight_info = {"w": (1, 1, 1)}
        with patch.object(
            transporter_mod.RemoteInstanceWeightTransporter,
            "_register_to_engine_info_bootstrap",
        ) as publish:
            transporter.maybe_register_and_publish_weight_info()
    return register.called, publish.called


class TestRemoteInstanceTransferEnginePublish(CustomTestCase):
    def test_client_started_as_seed_publishes_its_weights(self):
        """A transfer_engine client started as a seed never published the weights
        it registered while loading, so a client of that client found no info."""
        self.assertEqual(
            _publish_after_load(start_seed=True, registered_while_loading=True),
            (False, True),
        )

    def test_only_seeds_publish(self):
        """A plain client has no bootstrap server of its own; publishing would
        overwrite the entry of the seed it forked from on the same node."""
        self.assertEqual(
            _publish_after_load(start_seed=False, registered_while_loading=True),
            (False, False),
        )
        self.assertEqual(
            _publish_after_load(start_seed=True, registered_while_loading=False),
            (True, True),
        )


def _seed_exporter(*, tp_size):
    return exporter_mod.WeightExporter(
        tp_rank=0,
        tp_size=tp_size,
        gpu_id=1,
        get_model_path=lambda: "",
        get_model=lambda: nn.Linear(2, 2),
    )


class TestRemoteInstanceSeedRejectsBadRequests(CustomTestCase):
    def test_bad_client_request_is_reported_not_raised(self):
        """A TP2 client against a TP1 seed, or a send before the group exists,
        used to raise in the seed's scheduler and take the seed down."""
        exporter = _seed_exporter(tp_size=1)
        with (
            patch.object(exporter_mod, "init_custom_process_group") as init_group,
            patch.object(
                exporter_mod.torch.distributed, "is_initialized", return_value=True
            ),
        ):
            requests = {
                "init, TP-mismatched ports": lambda: (
                    exporter.init_weights_send_group_for_remote_instance(
                        master_address="10.0.0.1",
                        ports="29500,29501",
                        group_rank=0,
                        world_size=2,
                        group_name="send_weights_10.0.0.2",
                    )
                ),
                "send, TP-mismatched ports": lambda: (
                    exporter.send_weights_to_remote_instance(
                        master_address="10.0.0.1",
                        ports="29500,29501",
                        group_name="send_weights_10.0.0.2",
                    )
                ),
                "send, group never initialized": lambda: (
                    exporter.send_weights_to_remote_instance(
                        master_address="10.0.0.1",
                        ports="29500",
                        group_name="send_weights_10.0.0.2",
                    )
                ),
            }
            for case, request in requests.items():
                with self.subTest(case=case):
                    ok, message = request()
                    self.assertFalse(ok)
                    self.assertTrue(message)
        init_group.assert_not_called()


def _trigger(post):
    with (
        patch.object(u.requests, "post", post),
        patch.object(u, "_seed_admin_headers", return_value={}),
    ):
        return u.trigger_init_weights_send_group_for_remote_instance_request(
            "10.0.0.1", 30000, [29500, 29501], "10.0.0.2"
        )


class TestRemoteInstanceClientAbortsOnSeedRejection(CustomTestCase):
    def test_trigger_reports_a_rejected_or_unreachable_seed(self):
        """The trigger ignored the seed's answer, so the client kept waiting in
        its group rendezvous after the seed had refused."""
        rejected = MagicMock(status_code=400)
        rejected.json.return_value = {"success": False, "message": "Expected 1 ports"}
        ok, message = _trigger(MagicMock(return_value=rejected))
        self.assertFalse(ok)
        self.assertIn("Expected 1 ports", message)

        ok, _ = _trigger(MagicMock(side_effect=ConnectionError("refused")))
        self.assertFalse(ok)

        ok, _ = _trigger(MagicMock(return_value=MagicMock(status_code=200)))
        self.assertTrue(ok)


def _resolved_load_format(**kwargs):
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.model_path_hook import handle_load_format
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(model_path="dummy", enable_memory_saver=True, **kwargs)
    handle_load_format(args)
    return resolving_view(args).load_format


_CLIENT = dict(
    load_format="remote_instance",
    remote_instance_weight_loader_seed_instance_ip="10.0.0.1",
    remote_instance_weight_loader_seed_instance_service_port=30000,
)


class TestRemoteInstanceMemorySaver(CustomTestCase):
    def test_transfer_engine_seed_refuses_memory_saver(self):
        """A seed asked to serve transfer_engine clients under memory saver used to
        start without that service, so every client failed later."""
        with self.assertRaisesRegex(
            ValueError, "cannot be used with --enable-memory-saver"
        ):
            _resolved_load_format(
                remote_instance_weight_loader_start_seed_via_transfer_engine=True
            )

    def test_transfer_engine_client_keeps_its_disk_fallback(self):
        """The seed refusal must not catch a client that also passes the seed flag."""
        load_format = _resolved_load_format(
            remote_instance_weight_loader_backend="transfer_engine",
            remote_instance_weight_loader_start_seed_via_transfer_engine=True,
            **_CLIENT,
        )
        self.assertEqual(load_format, "auto")


def _receive_over_xccl(*, xpu, memory_saver):
    """Run the XCCL client receive with a fake broadcast; returns the model and,
    per broadcast, (ran on the loading thread, received into a parameter)."""
    import threading

    model = nn.Linear(4, 4)
    param_ptrs = {p.data.data_ptr() for p in model.parameters()}
    calls = []

    def broadcast(tensor, src, group):
        calls.append(
            (
                threading.current_thread() is threading.main_thread(),
                tensor.data_ptr() in param_ptrs,
            )
        )
        tensor.fill_(7.0)

    loader = loader_mod.RemoteInstanceModelLoader(_load_config("nccl"))
    dist = loader_mod.torch.distributed
    with (
        published_topology(),
        patch.object(loader_mod, "is_xpu", return_value=xpu),
        patch.object(loader_mod, "get_exec") as get_exec,
        patch.object(loader_mod.torch.xpu, "set_device"),
        patch.object(dist, "broadcast", side_effect=broadcast),
        patch.object(dist.distributed_c10d, "destroy_process_group"),
        patch.object(loader_mod, "trigger_transferring_weights_request"),
        patch.object(loader_mod.current_platform, "synchronize"),
        patch.object(loader_mod.current_platform, "empty_cache"),
        patch.object(loader_mod, "post_load_weights"),
    ):
        get_exec.return_value.features.enable_memory_saver = memory_saver
        client = MagicMock()
        client.build_group.return_value = (True, "")
        loader.load_model_from_remote_instance_by_nccl(
            model,
            client,
            MagicMock(dtype=torch.float32),
            MagicMock(gpu_id=0),
        )
    return model, calls


class TestRemoteInstanceXcclMemorySaver(CustomTestCase):
    def test_xpu_memory_saver_receives_off_thread_into_staging(self):
        """Under memory saver on XPU the weights are Level Zero virtual-memory
        mappings, which oneCCL read on the CPU (SIGSEGV): the receive must leave
        the loading thread, whose allocations go to the memory-saver pool, and
        must not target a parameter directly."""
        model, calls = _receive_over_xccl(xpu=True, memory_saver=True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(set(calls), {(False, False)})
        for param in model.parameters():
            self.assertTrue(bool((param.data == 7.0).all()))

    def test_other_configs_receive_into_the_parameters(self):
        for xpu, memory_saver in ((True, False), (False, True), (False, False)):
            with self.subTest(xpu=xpu, memory_saver=memory_saver):
                _, calls = _receive_over_xccl(xpu=xpu, memory_saver=memory_saver)
                self.assertEqual(set(calls), {(True, True)})


class TestRemoteInstanceClientGroupFailure(CustomTestCase):
    def test_failed_group_build_fails_the_load_with_its_reason(self):
        """The loader ignored a failed group build and went on to broadcast,
        dying on a missing attribute instead of the reason the group failed."""
        loader = loader_mod.RemoteInstanceModelLoader(_load_config("nccl"))
        client = MagicMock()
        client.build_group.return_value = (False, "rendezvous timed out")
        dist = loader_mod.torch.distributed
        with (
            published_topology(),
            patch.object(loader_mod, "is_xpu", return_value=False),
            patch.object(loader_mod, "get_exec"),
            patch.object(dist, "broadcast") as broadcast,
            patch.object(loader_mod, "trigger_transferring_weights_request"),
            patch.object(loader_mod.current_platform, "synchronize"),
        ):
            with self.assertRaisesRegex(RuntimeError, "rendezvous timed out"):
                loader.load_model_from_remote_instance_by_nccl(
                    nn.Linear(2, 2),
                    client,
                    MagicMock(dtype=torch.float32),
                    MagicMock(gpu_id=0),
                )
        broadcast.assert_not_called()


def _send_over_xccl(*, xpu, memory_saver):
    """Run the seed's XCCL send with a fake broadcast; returns, per broadcast,
    whether it was handed a parameter's own storage."""
    model = nn.Linear(4, 4)
    param_ptrs = {p.data.data_ptr() for p in model.parameters()}
    sent = []

    def broadcast(tensor, src, group):
        sent.append(tensor.data_ptr() in param_ptrs)

    exporter = exporter_mod.WeightExporter(
        tp_rank=0,
        tp_size=1,
        gpu_id=0,
        get_model_path=lambda: "",
        get_model=lambda: model,
    )
    exporter._weights_send_group["send_weights_10.0.0.2_29500_0"] = MagicMock()
    dist = exporter_mod.torch.distributed
    with (
        patch.object(exporter_mod, "is_xpu", return_value=xpu),
        patch.object(exporter_mod, "get_exec") as get_exec,
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "broadcast", side_effect=broadcast),
        patch.object(dist.distributed_c10d, "destroy_process_group"),
        patch.object(exporter_mod.current_platform, "empty_cache"),
    ):
        get_exec.return_value.features.enable_memory_saver = memory_saver
        ok, message = exporter.send_weights_to_remote_instance(
            master_address="10.0.0.1",
            ports="29500",
            group_name="send_weights_10.0.0.2",
        )
    assert ok, message
    return sent


class TestRemoteInstanceXcclSeedMemorySaver(CustomTestCase):
    def test_xpu_memory_saver_seed_sends_from_staging(self):
        """Under memory saver on XPU a seed's weights are Level Zero
        virtual-memory mappings; oneCCL failed the SEND on them and the seed
        aborted, so the seed must never broadcast a parameter's own storage."""
        self.assertEqual(_send_over_xccl(xpu=True, memory_saver=True), [False] * 2)

    def test_other_configs_send_the_parameters(self):
        for xpu, memory_saver in ((True, False), (False, True), (False, False)):
            with self.subTest(xpu=xpu, memory_saver=memory_saver):
                sent = _send_over_xccl(xpu=xpu, memory_saver=memory_saver)
                self.assertEqual(sent, [True] * 2)


if __name__ == "__main__":
    unittest.main()
