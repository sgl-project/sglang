"""Unit tests for RemoteInstanceModelLoader construction - no server, no weights."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import requests
import torch
from torch import nn

import sglang.srt.connector.remote_instance as connector_mod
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


if __name__ == "__main__":
    unittest.main()
