# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for speculative decoding (MTP/EAGLE/STANDALONE) snapshots (#50943)."""

from __future__ import annotations

import os
import socket
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch
from torch import nn

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeRunnerBackend,
    has_moe_layers,
    speculative_moe_a2a_backend_context,
    speculative_moe_backend_context,
)
from sglang.srt.weight_cache import (
    config as wc_config,
    draft as wc_draft,
    snapshot_loader,
    validator,
)
from sglang.srt.weight_cache.daemon import WeightCacheDaemon
from sglang.srt.weight_cache.daemon_loader import CacheDaemonLoader, DaemonRegistry
from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.store_loader import StoreSnapshotLoader
from sglang.srt.weight_cache.transport import WeightTransport
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_CPU = DeviceConfig("cpu")


class _TinyModel(nn.Module):
    def __init__(self, fill: float = 1.0):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.proj.weight.fill_(fill)


class _DummyTransport(WeightTransport):
    zero_copy = False

    def __init__(self, payload: bytes = b"ok"):
        self._payload = payload
        self.closed = False

    def publish(self, storages, metas=None):
        return {"ok": True}

    def fetch(self, *, manifest, device):
        return {}

    def send_payload(self, sock):
        sock.sendall(self._payload)

    def close(self):
        self.closed = True


def _fake_server_args(**overrides):
    defaults = dict(
        speculative_algorithm=None,
        enable_multi_layer_eagle=False,
        pp_size=1,
        nnodes=1,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _spec(*, role: str = "target", model_class: str | None = None, **overrides):
    defaults = dict(
        checkpoint_id="/models/target",
        model_arch="Qwen3ForCausalLM",
        model_class=model_class or "sglang.srt.models.qwen3.Qwen3ForCausalLM",
        hf_config_hash="hf-hash",
        dtype="torch.bfloat16",
        role=role,
        draft_model_idx=None,
        quant_method="",
        quant_config_hash="",
        quant_files_hash="",
        weight_files="wf",
        tp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        moe_dp_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        moe_cp_size=1,
        moe_dense_tp_size=None,
        enable_dp_lm_head=False,
        pp_layer_partition=None,
        tp_rank=0,
        pp_rank=0,
        moe_dp_rank=0,
        moe_ep_rank=0,
        ep_num_redundant_experts=0,
        enable_eplb=False,
        init_expert_location="trivial",
        expert_placement="" if role == "draft" else "placement-target",
        moe_a2a_backend="none",
        moe_runner_backend="auto",
        fp4_gemm_runner_backend="auto",
        fp8_gemm_runner_backend="auto",
        bf16_gemm_backend="auto",
        flashinfer_cutedsl_swap_ab=None,
        enable_fp32_lm_head=False,
        device_capability="sm100",
        torch_version="2.6",
    )
    defaults.update(overrides)
    return LoadSpec(**defaults)


class TestSpeculativeDraftPolicy(CustomTestCase):
    def test_unsupported_reason_accepts_served_and_refuses_others(self):
        with mock.patch(
            "sglang.srt.arg_groups.model_override_base.resolving_view",
            side_effect=lambda x: x,
        ):
            for alg in (None, "EAGLE", "eagle3", "NEXTN", "STANDALONE", "NGRAM"):
                with self.subTest(served=alg):
                    self.assertIsNone(
                        wc_draft.unsupported_reason(
                            _fake_server_args(speculative_algorithm=alg)
                        )
                    )
            for alg in ("DFLASH", "DSPARK", "UNO", "FROZEN_KV_MTP"):
                with self.subTest(refused=alg):
                    self.assertIsNotNone(
                        wc_draft.unsupported_reason(
                            _fake_server_args(speculative_algorithm=alg)
                        )
                    )
            self.assertIsNotNone(
                wc_draft.unsupported_reason(
                    _fake_server_args(
                        speculative_algorithm="EAGLE", enable_multi_layer_eagle=True
                    )
                )
            )
            self.assertIsNone(
                wc_draft.unsupported_reason(
                    _fake_server_args(
                        speculative_algorithm="STANDALONE",
                        enable_multi_layer_eagle=True,
                    )
                )
            )
            self.assertIsNotNone(
                wc_draft.unsupported_reason(
                    _fake_server_args(speculative_algorithm="NEXTN", pp_size=2)
                )
            )
            self.assertIsNotNone(
                wc_draft.unsupported_reason(
                    _fake_server_args(speculative_algorithm="EAGLE3", nnodes=2)
                )
            )

    def test_has_moe_layers_matches_known_attrs(self):
        self.assertFalse(has_moe_layers(SimpleNamespace(hidden_size=64)))
        for attr in (
            "num_experts_per_tok",
            "num_experts_per_token",
            "top_k_experts",
            "moe_top_k",
            "moe_topk",
        ):
            self.assertTrue(has_moe_layers(SimpleNamespace(**{attr: 2})))

    def test_admitted_draft_classes_and_spec_unsupported_setting(self):
        for cls_name in (
            "sglang.srt.models.qwen3_5_mtp.Qwen3_5ForCausalLMMTP",
            "sglang.srt.models.deepseek_nextn.DeepseekV3ForCausalLMNextN",
            "sglang.srt.models.glm4_moe.GlmMoeDsaForCausalLMNextN",
            "sglang.srt.models.llama_eagle3.LlamaForCausalLMEagle3",
        ):
            spec = _spec(role="draft", model_class=cls_name)
            self.assertIsNone(
                snapshot_loader.snapshot_support(
                    spec, settings=snapshot_loader.SnapshotSettings()
                )
            )
            self.assertIsNotNone(
                snapshot_loader.snapshot_support(
                    spec,
                    settings=snapshot_loader.SnapshotSettings(spec_unsupported=True),
                )
            )


class TestDraftLoadSpecAndValidator(CustomTestCase):
    def test_build_load_spec_reads_active_speculative_moe_backends_and_omits_expert_map(
        self,
    ):
        hf_cfg = SimpleNamespace(
            architectures=["Qwen3_5ForCausalLMMTP"],
            to_json_string=lambda use_diff=False: '{"architectures":["Qwen3_5ForCausalLMMTP"]}',
            quantization_config=None,
        )
        draft_mc = SimpleNamespace(
            hf_config=hf_cfg,
            dtype=torch.bfloat16,
            is_draft_model=True,
            quantization=None,
            model_path="/nonexistent/draft",
            revision=None,
        )
        target_mc = SimpleNamespace(
            hf_config=hf_cfg,
            dtype=torch.bfloat16,
            is_draft_model=False,
            quantization=None,
            model_path="/nonexistent/target",
            revision=None,
        )
        parallel = SimpleNamespace(
            tp_size=1,
            pp_size=1,
            dp_size=1,
            moe_ep_size=1,
            moe_dp_size=1,
            attn_dp_size=1,
            attn_cp_size=1,
            moe_dense_tp_size=None,
            enable_dp_lm_head=False,
            tp_rank=0,
            pp_rank=0,
            moe_dp_rank=0,
            moe_ep_rank=0,
        )
        execution = SimpleNamespace(
            moe=SimpleNamespace(
                moe_runner_backend="flashinfer_trtllm",
                moe_a2a_backend="deepep",
                ep_num_redundant_experts=0,
                enable_eplb=False,
                init_expert_location="trivial",
            ),
            features=SimpleNamespace(enable_fp32_lm_head=False),
        )
        flags = SimpleNamespace(
            moe=SimpleNamespace(
                runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM,
                a2a_backend=MoeA2ABackend.DEEPEP,
                speculative_runner_backend=MoeRunnerBackend.TRITON,
                speculative_a2a_backend=MoeA2ABackend.NONE,
                disable_fp4_allgather=False,
                speculative_context=False,
            )
        )
        with (
            mock.patch.object(wc_config, "get_parallel", return_value=parallel),
            mock.patch.object(wc_config, "get_exec", return_value=execution),
            mock.patch.object(wc_config, "get_flags", return_value=flags),
            mock.patch(
                "sglang.srt.layers.moe.utils.get_flags", return_value=flags
            ),
            mock.patch.object(
                wc_config,
                "get_model",
                return_value=SimpleNamespace(
                    load_format="auto", model_loader_extra_config=None
                ),
            ),
            mock.patch.object(
                wc_config,
                "_model_class",
                return_value="sglang.srt.models.qwen3_5_mtp.Qwen3_5ForCausalLMMTP",
            ),
            mock.patch.object(
                wc_config, "_expert_placement", return_value="target-placement-hash"
            ),
            mock.patch.object(
                wc_config, "compute_env_stamp", return_value={"device_capability": "sm100", "torch_version": "2.6"}
            ),
            mock.patch.object(wc_config.dp_attention, "get_moe_cp_size", return_value=1),
            mock.patch.object(wc_config, "get_pp_layer_partition", return_value=None),
            mock.patch.object(
                wc_config, "get_fp4_gemm_runner_backend", return_value=SimpleNamespace(value="auto")
            ),
            mock.patch.object(
                wc_config, "get_fp8_gemm_runner_backend", return_value=SimpleNamespace(value="auto")
            ),
            mock.patch.object(
                wc_config, "get_bf16_gemm_backend", return_value=SimpleNamespace(value="auto")
            ),
        ):
            target_spec = wc_config.build_load_spec(
                target_mc, checkpoint_id="/target", device=torch.device("cpu")
            )
            with (
                speculative_moe_backend_context(),
                speculative_moe_a2a_backend_context(),
            ):
                draft_spec = wc_config.build_load_spec(
                    draft_mc, checkpoint_id="/draft", device=torch.device("cpu")
                )

        self.assertEqual(target_spec.role, "target")
        self.assertEqual(target_spec.moe_runner_backend, "flashinfer_trtllm")
        self.assertEqual(target_spec.moe_a2a_backend, "deepep")
        self.assertEqual(target_spec.expert_placement, "target-placement-hash")

        self.assertEqual(draft_spec.role, "draft")
        self.assertEqual(draft_spec.moe_runner_backend, "triton")
        self.assertEqual(draft_spec.moe_a2a_backend, "none")
        self.assertEqual(draft_spec.expert_placement, "")

    def test_validator_draft_ignores_process_expert_map(self):
        owner_model = _TinyModel(fill=2.0)
        owner_constructed = validator.record_construction(owner_model)
        storages = {
            "w": torch.empty(0, dtype=torch.uint8).set_(
                owner_model.proj.weight.untyped_storage()
            )
        }

        reader_model = _TinyModel(fill=2.0)
        reader_constructed = validator.record_construction(reader_model)
        reader_storages = {
            "w": torch.empty(0, dtype=torch.uint8).set_(
                reader_model.proj.weight.untyped_storage()
            )
        }

        with mock.patch.object(
            validator, "_expert_map", return_value={"map": [0, 1]}
        ):
            draft_att = validator.attest(
                model=owner_model,
                storages=storages,
                constructed=owner_constructed,
                include_expert_map=False,
            )
            target_att = validator.attest(
                model=owner_model,
                storages=storages,
                constructed=owner_constructed,
                include_expert_map=True,
            )

        # Validate with a different global expert map on the reader process.
        with mock.patch.object(validator, "_expert_map", return_value=None):
            validator.validate(
                model=reader_model,
                storages=reader_storages,
                attestation=draft_att,
                constructed=reader_constructed,
                include_expert_map=False,
            )
            with self.assertRaises(validator.ValidationError):
                validator.validate(
                    model=reader_model,
                    storages=reader_storages,
                    attestation=target_att,
                    constructed=reader_constructed,
                    include_expert_map=True,
                )


class TestDaemonServesTargetAndDraft(CustomTestCase):
    def test_daemon_socket_serves_separate_target_and_draft_entries(self):
        target_spec = _spec(role="target")
        draft_spec = _spec(
            role="draft",
            checkpoint_id="/models/draft",
            model_class="sglang.srt.models.qwen3_5_mtp.Qwen3_5ForCausalLMMTP",
        )
        target_tag = target_spec.digest()
        draft_tag = draft_spec.digest()

        target_manifest = SnapshotManifest(
            version="v-target",
            spec_digest=target_tag,
            storages={"t": StorageMeta(nbytes=16, device="cpu")},
            load_diff=b"td",
            attestation=b"ta",
            source={},
            policy_digest=snapshot_loader.SNAPSHOT_POLICY_DIGEST,
        )
        draft_manifest = SnapshotManifest(
            version="v-draft",
            spec_digest=draft_tag,
            storages={"d": StorageMeta(nbytes=8, device="cpu")},
            load_diff=b"dd",
            attestation=b"da",
            source={},
            policy_digest=snapshot_loader.SNAPSHOT_POLICY_DIGEST,
        )

        registry = DaemonRegistry()
        registry.stage(target_tag, target_manifest, _DummyTransport())
        registry.show(target_tag, "v-target")
        registry.stage(draft_tag, draft_manifest, _DummyTransport())
        registry.show(draft_tag, "v-draft")

        daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
        daemon.gpu_id = 0
        daemon.transport_name = "vmm_fd"
        daemon.registry = registry
        daemon.config = msgspec.to_builtins(target_spec)
        daemon._configs_by_role = {
            "target": msgspec.to_builtins(target_spec),
            "draft": msgspec.to_builtins(draft_spec),
        }
        daemon.packings = {"t_w": "p-target"}
        daemon._packings_by_tag = {
            target_tag: {"t_w": "p-target"},
            draft_tag: {"d_w": "p-draft"},
        }
        daemon.preloaded_weights_bytes = 1000
        daemon._preloaded_bytes_by_tag = {
            target_tag: 1000,
            draft_tag: 250,
        }

        with tempfile.TemporaryDirectory() as tmp:
            sock_path = os.path.join(tmp, "daemon.sock")
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sock_path)
            srv.listen(4)

            def serve_n(count: int):
                for _ in range(count):
                    conn, _ = srv.accept()
                    with conn:
                        daemon._handle_connection(conn)

            t = threading.Thread(target=serve_n, args=(3,), daemon=True)
            t.start()
            try:
                t_loader = CacheDaemonLoader(
                    LoadConfig(weight_cache_socket=sock_path, weight_cache_mode="client")
                )
                found_t = t_loader.lookup(
                    spec=target_spec, device_config=_CPU, shared_marker=False
                )
                self.assertIsNotNone(found_t)
                self.assertEqual(found_t.version, "v-target")
                self.assertEqual(t_loader._served["packings"], {"t_w": "p-target"})
                self.assertEqual(t_loader._served["preloaded_weights_bytes"], 1000)

                d_loader = CacheDaemonLoader(
                    LoadConfig(weight_cache_socket=sock_path, weight_cache_mode="client")
                )
                found_d = d_loader.lookup(
                    spec=draft_spec, device_config=_CPU, shared_marker=False
                )
                self.assertIsNotNone(found_d)
                self.assertEqual(found_d.version, "v-draft")
                self.assertEqual(d_loader._served["packings"], {"d_w": "p-draft"})
                self.assertEqual(d_loader._served["preloaded_weights_bytes"], 250)

                # Mismatched draft lookup reports diff against the daemon's draft config.
                wrong_draft = msgspec.structs.replace(draft_spec, dtype="torch.float16")
                with self.assertRaises(RuntimeError) as ctx:
                    d_loader.lookup(
                        spec=wrong_draft, device_config=_CPU, shared_marker=False
                    )
                self.assertIn("dtype", str(ctx.exception))
                self.assertNotIn("'role'", str(ctx.exception))
            finally:
                t.join(timeout=5)
                srv.close()


class TestStoreTargetAndDraftRoundTrip(CustomTestCase):
    def test_store_publishes_and_installs_target_and_draft_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "store")
            load_cfg = LoadConfig(
                load_format=LoadFormat.SNAPSHOT_STORE,
                model_loader_extra_config={"store": store_dir, "publish": True},
            )
            t_spec = _spec(role="target", checkpoint_id=tmp)
            d_spec = _spec(
                role="draft",
                checkpoint_id=tmp,
                model_class="sglang.srt.models.qwen3_5_mtp.Qwen3_5ForCausalLMMTP",
            )
            t_mc = SimpleNamespace(dtype=torch.float32, is_draft_model=False)
            d_mc = SimpleNamespace(dtype=torch.float32, is_draft_model=True)

            def _make_raw(fill: float):
                def _raw(self_loader, *, model_config, device_config):
                    m = _TinyModel(fill=0.0)
                    # Record construction baseline on the same instance before loading weights.
                    self_loader._constructed = (
                        __import__("weakref").ref(m),
                        self_loader._record_construction(m),
                    )
                    with torch.no_grad():
                        m.proj.weight.fill_(fill)
                    return m.eval()

                return _raw

            def _publish_one(spec, mc, fill):
                loader = StoreSnapshotLoader(load_cfg)
                with (
                    mock.patch.object(
                        snapshot_loader, "build_load_spec", return_value=spec
                    ),
                    mock.patch.object(
                        snapshot_loader,
                        "snapshot_settings",
                        return_value=snapshot_loader.SnapshotSettings(),
                    ),
                    mock.patch.object(
                        StoreSnapshotLoader, "_load_raw", _make_raw(fill)
                    ),
                ):
                    manifest = snapshot_loader.pre_load_check(
                        loader=loader,
                        model_config=mc,
                        checkpoint_id=tmp,
                        device_config=_CPU,
                        group=None,
                    )
                    self.assertIsNone(manifest)
                    model = loader.load_model(model_config=mc, device_config=_CPU)
                    transport = loader.owner_transport(model=model)
                    exported = loader.export_snapshot(model=model)
                    self.assertIsNone(exported.error)
                    return loader.publish_snapshot(
                        exported=exported, transport=transport, group=None
                    )

            t_manifest = _publish_one(t_spec, t_mc, 3.0)
            d_manifest = _publish_one(d_spec, d_mc, 7.0)
            self.assertNotEqual(t_manifest.spec_digest, d_manifest.spec_digest)

            def _read_one(spec, mc):
                loader = StoreSnapshotLoader(load_cfg)
                with (
                    mock.patch.object(
                        snapshot_loader, "build_load_spec", return_value=spec
                    ),
                    mock.patch.object(
                        snapshot_loader,
                        "snapshot_settings",
                        return_value=snapshot_loader.SnapshotSettings(),
                    ),
                    mock.patch.object(
                        StoreSnapshotLoader,
                        "_build_skeleton",
                        lambda _self, _mc: _TinyModel(fill=0.0),
                    ),
                ):
                    hit = snapshot_loader.pre_load_check(
                        loader=loader,
                        model_config=mc,
                        checkpoint_id=tmp,
                        device_config=_CPU,
                        group=None,
                    )
                    self.assertIsNotNone(hit)
                    return loader.load_model(model_config=mc, device_config=_CPU), loader

            t_loaded, t_loader = _read_one(t_spec, t_mc)
            d_loaded, d_loader = _read_one(d_spec, d_mc)
            self.assertEqual(t_loader.origin, snapshot_loader.WeightsOrigin.SNAPSHOT)
            self.assertEqual(d_loader.origin, snapshot_loader.WeightsOrigin.SNAPSHOT)
            self.assertTrue(torch.equal(t_loaded.proj.weight, torch.full((4, 4), 3.0)))
            self.assertTrue(torch.equal(d_loaded.proj.weight, torch.full((4, 4), 7.0)))


class TestHookAndWatchDedup(CustomTestCase):
    def test_model_path_hook_admits_served_and_refuses_unsupported_spec_algorithms(
        self,
    ):
        from sglang.srt.arg_groups.model_path_hook import handle_load_format

        def _cfg(**overrides):
            defaults = dict(
                load_format="auto",
                model_path="/models/target",
                model_loader_extra_config=None,
                custom_weight_loader=[],
                speculative_draft_model_path=None,
                speculative_draft_load_format=None,
                remote_instance_weight_loader_seed_instance_ip=None,
                remote_instance_weight_loader_seed_instance_service_port=None,
                remote_instance_weight_loader_send_weights_group_ports=None,
                remote_instance_weight_loader_backend="transfer_engine",
                remote_instance_weight_loader_start_seed_via_transfer_engine=False,
                weight_cache_mode="off",
                speculative_algorithm=None,
                enable_multi_layer_eagle=False,
                pp_size=1,
                nnodes=1,
                elastic_ep_backend=None,
                enable_eplb=False,
                dwdp_size=1,
                cpu_offload_gb=0,
                offload_group_size=0,
                encoder_only=False,
            )
            defaults.update(overrides)
            return SimpleNamespace(**defaults)

        with (
            mock.patch(
                "sglang.srt.arg_groups.model_path_hook.resolving_view",
                side_effect=lambda x: x,
            ),
            mock.patch(
                "sglang.srt.arg_groups.model_override_base.resolving_view",
                side_effect=lambda x: x,
            ),
            mock.patch(
                "sglang.srt.arg_groups.model_path_hook.run_post_process_pass"
            ),
            mock.patch(
                "sglang.srt.arg_groups.model_path_hook.is_mistral_native_format",
                return_value=False,
            ),
            mock.patch("sglang.srt.arg_groups.model_path_hook.declare_resolution"),
        ):
            for mode_kw in (
                {"weight_cache_mode": "client"},
                {"load_format": "snapshot_store"},
            ):
                for alg in ("NEXTN", "EAGLE", "EAGLE3", "STANDALONE", "NGRAM"):
                    with self.subTest(mode=mode_kw, admitted=alg):
                        handle_load_format(_cfg(speculative_algorithm=alg, **mode_kw))
                for bad_kw in (
                    {"speculative_algorithm": "DFLASH"},
                    {"speculative_algorithm": "DSPARK"},
                    {
                        "speculative_algorithm": "EAGLE",
                        "enable_multi_layer_eagle": True,
                    },
                    {"speculative_algorithm": "NEXTN", "pp_size": 2},
                ):
                    with self.subTest(mode=mode_kw, refused=bad_kw):
                        with self.assertRaises(ValueError):
                            handle_load_format(_cfg(**bad_kw, **mode_kw))

    def test_watch_daemon_deduplicates_same_pid_and_mode(self):
        from sglang.srt.weight_cache import daemon_loader

        started = []

        class _FakeThread:
            def __init__(self, target, name, daemon):
                self._target = target

            def start(self):
                started.append(self._target)

        with (
            mock.patch.object(daemon_loader, "_WATCHED_DAEMONS", set()),
            mock.patch.object(daemon_loader.threading, "Thread", _FakeThread),
        ):
            daemon_loader._watch_daemon(12345, fatal=False)
            daemon_loader._watch_daemon(12345, fatal=False)
            daemon_loader._watch_daemon(12345, fatal=True)
        self.assertEqual(len(started), 2)

    def test_draft_hf_config_hash_distinguishes_speculative_step_counts(self):
        hf_cfg = SimpleNamespace(
            to_json_string=lambda use_diff=False: '{"hidden_size": 64}'
        )
        with mock.patch.object(
            wc_config,
            "get_spec",
            return_value=SimpleNamespace(
                speculative_num_steps=3, speculative_num_draft_tokens=4
            ),
        ):
            h_target_a = wc_config._hf_config_hash(hf_cfg, is_draft_model=False)
            h_draft_a = wc_config._hf_config_hash(hf_cfg, is_draft_model=True)
        with mock.patch.object(
            wc_config,
            "get_spec",
            return_value=SimpleNamespace(
                speculative_num_steps=8, speculative_num_draft_tokens=9
            ),
        ):
            h_target_b = wc_config._hf_config_hash(hf_cfg, is_draft_model=False)
            h_draft_b = wc_config._hf_config_hash(hf_cfg, is_draft_model=True)
        self.assertEqual(h_target_a, h_target_b)
        self.assertNotEqual(h_draft_a, h_draft_b)

    def test_build_load_config_strips_store_keys_for_raw_draft_override(self):
        from sglang.srt.model_executor.model_runner_components import load_model_utils

        fake_model = SimpleNamespace(
            load_format="snapshot_store",
            download_dir=None,
            model_loader_extra_config={
                "store": "/tmp/snap",
                "publish": True,
                "fallback_load_format": "auto",
                "store_threads": 4,
                "store_wait_s": 10.0,
                "enable_multithread_load": True,
            },
            remote_instance_weight_loader_seed_instance_ip=None,
            remote_instance_weight_loader_seed_instance_service_port=None,
            remote_instance_weight_loader_send_weights_group_ports=None,
            remote_instance_weight_loader_backend="transfer_engine",
            modelopt_quant=None,
            modelopt_checkpoint_restore_path=None,
            modelopt_checkpoint_save_path=None,
            modelopt_export_path=None,
            quantize_and_serve=False,
            rl_quant_profile=None,
        )
        with (
            mock.patch.object(load_model_utils, "get_model", return_value=fake_model),
            mock.patch.object(load_model_utils, "modelexpress_url_of", return_value=None),
            mock.patch.object(
                load_model_utils, "modelexpress_transport_of", return_value=None
            ),
            mock.patch.object(
                load_model_utils, "publishes_to_peers", return_value=False
            ),
        ):
            raw_draft_cfg = load_model_utils.build_load_config(
                server_args=SimpleNamespace(),
                tp_rank=0,
                load_format="safetensors",
                remote_instance_weight_transporter_engine=None,
                remote_instance_weight_transporter_session_id="",
                draft_model_idx=None,
                weight_cache_mode="off",
                weight_cache_socket=None,
            )
            store_target_cfg = load_model_utils.build_load_config(
                server_args=SimpleNamespace(),
                tp_rank=0,
                load_format=None,
                remote_instance_weight_transporter_engine=None,
                remote_instance_weight_transporter_session_id="",
                draft_model_idx=None,
                weight_cache_mode="off",
                weight_cache_socket=None,
            )
        self.assertEqual(
            raw_draft_cfg.model_loader_extra_config, {"enable_multithread_load": True}
        )
        self.assertIn("store", store_target_cfg.model_loader_extra_config)

    def test_store_commits_replicated_draft_sharing_one_tag_across_ranks(self):
        from sglang.srt.weight_cache import store as wc_store

        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "store")
            load_cfg = LoadConfig(
                load_format=LoadFormat.SNAPSHOT_STORE,
                model_loader_extra_config={"store": store_dir, "publish": True},
            )
            d_spec = _spec(
                role="draft",
                checkpoint_id=tmp,
                model_class="sglang.srt.models.qwen3_5_mtp.Qwen3_5ForCausalLMMTP",
            )
            d_mc = SimpleNamespace(dtype=torch.float32, is_draft_model=True)
            fake_group = SimpleNamespace(rank_in_group=0, world_size=2)

            def _two_rank_identical_vote(*, group, ballot):
                # Both deployment ranks share the exact same narrowed draft tag.
                return [ballot, ballot]

            def _raw(self_loader, *, model_config, device_config):
                m = _TinyModel(fill=0.0)
                self_loader._constructed = (
                    __import__("weakref").ref(m),
                    self_loader._record_construction(m),
                )
                with torch.no_grad():
                    m.proj.weight.fill_(5.0)
                return m.eval()

            loader = StoreSnapshotLoader(load_cfg)
            with (
                mock.patch.object(
                    snapshot_loader, "build_load_spec", return_value=d_spec
                ),
                mock.patch.object(
                    snapshot_loader,
                    "snapshot_settings",
                    return_value=snapshot_loader.SnapshotSettings(),
                ),
                mock.patch.object(
                    snapshot_loader, "vote", side_effect=_two_rank_identical_vote
                ),
                mock.patch.object(StoreSnapshotLoader, "_load_raw", _raw),
            ):
                snapshot_loader.pre_load_check(
                    loader=loader,
                    model_config=d_mc,
                    checkpoint_id=tmp,
                    device_config=_CPU,
                    group=fake_group,
                )
                model = loader.load_model(model_config=d_mc, device_config=_CPU)
                transport = loader.owner_transport(model=model)
                exported = loader.export_snapshot(model=model)
                manifest = loader.publish_snapshot(
                    exported=exported, transport=transport, group=fake_group
                )
            commit = wc_store.committed(
                loader._store, d_spec.digest(include_rank=False)
            )
            self.assertIsNotNone(commit)
            self.assertEqual(commit.version, manifest.version)
            self.assertEqual(len(commit.manifests), 1)

    def test_draft_load_diff_skips_process_expert_map_on_moe_target(self):
        from sglang.srt.weight_cache import load_diff

        d_spec = _spec(
            role="draft",
            model_class="sglang.srt.models.qwen3_5_mtp.Qwen3_5ForCausalLMMTP",
        )
        owner = _TinyModel(fill=0.0)
        rec = load_diff.record_construction(owner)
        with torch.no_grad():
            owner.proj.weight.fill_(4.0)
        storages, payload = load_diff.export(model=owner, constructed=rec, spec=d_spec)
        manifest = SnapshotManifest(
            version="v-draft",
            spec_digest=d_spec.digest(),
            storages={
                k: StorageMeta(nbytes=t.nbytes, device="cpu")
                for k, t in storages.items()
            },
            load_diff=payload,
            attestation=b"",
            source={},
            policy_digest=snapshot_loader.SNAPSHOT_POLICY_DIGEST,
        )

        # Simulate a MoE target having populated global expert_location_metadata.
        fake_meta = SimpleNamespace(
            physical_to_logical_map=torch.tensor([[0, 1]], dtype=torch.int64)
        )
        with mock.patch(
            "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
            return_value=fake_meta,
        ):
            # Target-mode preflight rejects missing expert_map when process has one.
            with self.assertRaises(Exception):
                load_diff.preflight(skeleton=_TinyModel(fill=0.0), manifest=manifest)
            # Draft-mode preflight and install skip process expert_map cleanly.
            load_diff.preflight(
                skeleton=_TinyModel(fill=0.0),
                manifest=manifest,
                include_expert_map=False,
            )
            reader = _TinyModel(fill=0.0)
            installed = load_diff.install(
                skeleton=reader,
                manifest=manifest,
                storages=storages,
                include_expert_map=False,
            )
        self.assertTrue(torch.equal(installed.proj.weight, torch.full((4, 4), 4.0)))


if __name__ == "__main__":
    unittest.main()
