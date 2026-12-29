"""Unit tests for RemoteInstanceModelLoader construction - no server, no weights."""

import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import requests
import torch

import sglang.srt.model_executor.weight_checker as wc_mod
import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.remote_instance_weight_loader_utils as u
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

    def test_receiver_weights_are_prepared_before_they_are_registered(self):
        def prepare(layer):
            layer.w.data = torch.zeros(4)

        seen = []

        class MxModelLoader:
            def __init__(self, _):
                pass

            def load_model(self, model, **_):
                seen.append(model.experts.w.numel())
                return model

        # ModelExpress post-processes the model itself, so it gets it as built.
        for backend, numel in (
            ("nccl", 4),
            ("transfer_engine", 4),
            ("modelexpress", 1),
        ):
            with self.subTest(backend=backend):
                model = _mdl("experts.w")
                model.experts.quant_method = NS(prepare_weights_on_receiver=prepare)
                seen.clear()
                self._load(backend, model, seen, MxModelLoader)
                self.assertEqual(seen, [numel])

    @staticmethod
    def _load(backend, model, seen, mx_loader):
        cfg = _load_config(backend)
        cfg.remote_instance_weight_loader_transfer_engine = object()
        cfg.remote_instance_weight_loader_seed_instance_ip = "127.0.0.1"
        cfg.remote_instance_weight_loader_send_weights_group_ports = [29500]
        cfg.tp_rank = 0
        loader = loader_mod.RemoteInstanceModelLoader(cfg)
        record = lambda m, *_: seen.append(m.experts.w.numel())
        mx = {
            name: NS(MxModelLoader=mx_loader)
            for name in (
                "modelexpress",
                "modelexpress.engines",
                "modelexpress.engines.sglang",
                "modelexpress.engines.sglang.loader",
            )
        }
        with (
            patch.dict(sys.modules, mx),
            patch.object(loader_mod, "_get_quantization_config", return_value=None),
            patch.object(loader_mod, "_initialize_model", return_value=model),
            patch.object(
                loader_mod,
                "register_memory_region",
                side_effect=record,
            ),
            patch.object(loader_mod, "create_remote_connector", MagicMock()),
            patch.object(
                loader_mod,
                "get_connector_type",
                return_value=loader_mod.ConnectorType.INSTANCE,
            ),
            patch.object(
                loader, "load_model_from_remote_instance_by_nccl", side_effect=record
            ),
            patch.object(
                loader,
                "load_model_from_remote_instance_by_transfer_engine",
                return_value=True,
            ),
        ):
            loader.load_model(
                model_config=NS(dtype=torch.float32), device_config=NS(device="cpu")
            )

    def _precheck(self, model, resp=None, *, status=200, err=None, tp_rank=0):
        cfg = _load_config("nccl")
        cfg.remote_instance_weight_loader_seed_instance_ip = "127.0.0.1"
        cfg.remote_instance_weight_loader_seed_instance_service_port = 30000
        cfg.remote_instance_weight_loader_send_weights_group_ports = [29500]
        cfg.tp_rank = tp_rank
        ret = NS(status_code=status, json=lambda: resp)
        p1 = patch.object(u.requests, "post", side_effect=err, return_value=ret)
        k = "trigger_init_weights_send_group_for_remote_instance_request"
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
        wider = _mdl("w", "a.attn.qkvr.weight", "b.attn.qkvr.bias")
        wider.w.data = torch.zeros(2)
        self.assertNotEqual(d0, fn(wider))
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


if __name__ == "__main__":
    unittest.main()
