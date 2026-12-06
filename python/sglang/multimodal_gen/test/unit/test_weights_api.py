# SPDX-License-Identifier: Apache-2.0
"""A weight endpoint must report a failed scheduler handler, not crash or answer 200.

The scheduler replies `OutputBatch(error=...)` with `output=None` when a handler
raises; every weight route has to turn that reply into an error response that
carries the message.
"""

import builtins
import contextlib
import datetime
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderTiny
from fastapi import FastAPI
from fastapi.testclient import TestClient
from safetensors.torch import load_file, save_file, save_model
from torch.distributed.tensor import DeviceMesh, Shard, distribute_tensor
from transformers import GPT2Config, GPT2LMHeadModel

from sglang.multimodal_gen.configs.pipeline_configs.flux3_action import (
    Flux3ActionPipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.stablediffusion3 import (
    StableDiffusion3PipelineConfig,
    select_sd3_vae_weight_files,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training import weights_api
from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_fp8 import (
    ModelOptFp8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_fp8_step_precision import (
    apply_fp8_w8a16_linear,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
    ModelOptFp8Config as HfModelOptFp8Config,
)
from sglang.multimodal_gen.runtime.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from sglang.multimodal_gen.runtime.loader.component_loaders import (
    component_loader as cl_mod,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader import VAELoader
from sglang.multimodal_gen.runtime.managers.memory_managers import (
    layerwise_offload as lo_mod,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
    LayerwiseOffloadManager,
)
from sglang.multimodal_gen.runtime.models.encoders.gemma_4_unified import (
    Gemma4UnifiedRMSNorm,
)
from sglang.multimodal_gen.runtime.models.vaes.flux3_video_vae import (
    DistributedRunningStats,
)
from sglang.multimodal_gen.runtime.models.vlas.pi05_policy import Pi05PolicyModel
from sglang.multimodal_gen.runtime.pipelines.diffusers_pipeline import DiffusersPipeline
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.flux3_action import (
    Flux3ActionObservationEncodingStage,
    Flux3ActionTextEncodingStage,
)
from sglang.multimodal_gen.runtime.post_training import weights_updater as wu_mod
from sglang.multimodal_gen.runtime.post_training.gpu_worker_post_training_mixin import (
    GPUWorkerPostTrainingMixin,
)
from sglang.multimodal_gen.runtime.post_training.weights_updater import WeightsUpdater
from sglang.multimodal_gen.runtime.server_args import set_global_server_args
from sglang.multimodal_gen.runtime.vla.cuda_graph import (
    VLADenoiseGraphRunner,
    VLAPrefixGraphRunner,
)
from sglang.multimodal_gen.runtime.vla.pi05_quantization import (
    Pi05Fp8Linear,
    finalize_fp8_weights,
)
from sglang.multimodal_gen.runtime.vla.prefix_cache import VLAPrefixCacheManager
from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket


@pytest.mark.parametrize(
    "endpoint,body",
    [
        ("/update_weights_from_tensor", {"serialized_named_tensors": ["payload"]}),
        (
            "/update_weights_from_tensor_checker",
            {
                "target_module": "transformer",
                "expected_named_tensors_sha256": {"weight": "0" * 64},
            },
        ),
        ("/get_weights_checksum", {"module_names": ["transformer"]}),
    ],
)
def test_failed_handler_reply_is_reported_with_its_message(endpoint, body):
    async def forward(req):
        return OutputBatch(error="handler raised: out of memory")

    app = FastAPI()
    app.include_router(weights_api.router)
    with patch.object(
        weights_api, "async_scheduler_client", SimpleNamespace(forward=forward)
    ):
        response = TestClient(app).post(endpoint, json=body)

    assert response.status_code == 500
    assert "handler raised: out of memory" in response.text


class _ToyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.release_cuda_graphs_calls = 0

    def release_cuda_graphs(self):
        self.release_cuda_graphs_calls += 1


class _ToyPipeline:
    def __init__(self, init_dir, module_name="policy"):
        self.policy = _ToyPolicy()
        self.modules = {module_name: self.policy}
        self.model_path = str(init_dir)
        self.stages = []
        self.release_cuda_graphs_calls = 0

    def get_module(self, name):
        return self.modules.get(name)

    def release_cuda_graphs(self):
        self.release_cuda_graphs_calls += 1


def _gloo_dtensor_mismatch_worker(rank: int, root: str) -> None:
    top = Path(root)
    dist.init_process_group(
        "gloo",
        init_method=(top / "barrier").as_uri(),
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=5),
    )
    try:
        torch.set_num_threads(1)
        mesh = DeviceMesh("cpu", [0, 1])
        out: dict[str, object] = {"rank": rank}
        for case_name in ("match", "differing", "rank0_only", "unlink_after_manifest"):
            module = nn.Module()
            for name in ("a", "b"):
                param = nn.Parameter(
                    distribute_tensor(torch.ones(4), mesh, [Shard(0)]),
                    requires_grad=False,
                )
                module.register_parameter(name, param)
            if case_name == "differing" and rank == 1:
                module.a.to_local().fill_(2.0)
            if case_name == "rank0_only":
                case_path = top / f"rank_local_{rank}"
            elif case_name == "unlink_after_manifest":
                case_path = top / f"late_unlink_{rank}"
            else:
                case_path = top / "shared"
            dist.barrier()
            pipe = SimpleNamespace(
                model_path=str(case_path),
                modules={"policy": module},
                stages=[],
                get_module=lambda n, m=module: m if n == "policy" else None,
            )
            orig_manifest_sig = wu_mod._safetensors_manifest_signature

            def _unlink_rank0_after_manifest(files, cp=case_path):
                sig_val = orig_manifest_sig(files)
                if rank == 0:
                    (cp / "policy" / "model.safetensors").unlink()
                return sig_val

            manifest_ctx = (
                patch.object(
                    wu_mod,
                    "_safetensors_manifest_signature",
                    _unlink_rank0_after_manifest,
                )
                if case_name == "unlink_after_manifest"
                else contextlib.nullcontext()
            )
            if case_name == "match" and rank == 1:
                _asymmetric_updater = WeightsUpdater(pipe)
                assert _asymmetric_updater._module_provenance == {}
            asymmetric_cue = torch.ones(1)
            dist.all_reduce(asymmetric_cue)
            assert float(asymmetric_cue.item()) == 2.0
            with manifest_ctx:
                updater = WeightsUpdater(pipe)
                updater._ensure_initial_provenance()
            prov = updater._module_provenance.get("policy", {})
            cue = torch.ones(1)
            dist.all_reduce(cue)
            out[case_name] = {
                "complete": prov.get("complete"),
                "next_sum": float(cue.item()),
            }
        (top / f"rank{rank}.json").write_text(json.dumps(out), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_weights_updater_single_root_disk_and_rollback(tmp_path):
    init_dir = tmp_path / "init"
    good_dir = tmp_path / "good"
    bad_dir = tmp_path / "bad"
    unknown_dir = tmp_path / "unknown"
    sparse_dir = tmp_path / "sparse"
    init_dir.mkdir()
    good_dir.mkdir()
    bad_dir.mkdir()
    unknown_dir.mkdir()
    sparse_dir.mkdir()

    init_state = {"fc.weight": torch.ones(4, 4), "fc.bias": torch.full((4,), 2.0)}
    save_file(init_state, init_dir / "model.safetensors")

    good_state = {
        "fc.weight": torch.full((4, 4), 3.0),
        "fc.bias": torch.full((4,), 4.0),
    }
    save_file(good_state, good_dir / "model.safetensors")

    bad_state = {
        "fc.bias": torch.full((4,), 9.0),
        "fc.weight": torch.zeros(5, 4),
    }
    save_file(bad_state, bad_dir / "model.safetensors")
    save_file(
        {"unknown.weight": torch.zeros(4, 4)},
        unknown_dir / "model.safetensors",
    )
    save_file(
        {"fc.bias": torch.full((4,), 5.0)},
        sparse_dir / "model.safetensors",
    )

    pipeline = _ToyPipeline(init_dir)
    pipeline.policy.load_state_dict(init_state)
    updater = WeightsUpdater(pipeline)

    success, _ = updater.update_weights_from_disk(
        model_path=str(good_dir), target_modules=["transformer"]
    )
    assert not success

    success, _ = updater.update_weights_from_disk(model_path=str(bad_dir))
    assert not success
    assert torch.equal(pipeline.policy.fc.weight, init_state["fc.weight"])
    assert torch.equal(pipeline.policy.fc.bias, init_state["fc.bias"])
    assert pipeline.release_cuda_graphs_calls == 0

    success, _ = updater.update_weights_from_disk(model_path=str(good_dir))
    assert success
    assert torch.equal(pipeline.policy.fc.weight, good_state["fc.weight"])
    assert torch.equal(pipeline.policy.fc.bias, good_state["fc.bias"])
    assert pipeline.release_cuda_graphs_calls == 1

    success, _ = updater.update_weights_from_disk(model_path=str(bad_dir))
    assert not success
    assert torch.equal(pipeline.policy.fc.weight, good_state["fc.weight"])
    assert torch.equal(pipeline.policy.fc.bias, good_state["fc.bias"])

    tensor_w = torch.full((4, 4), 6.0)
    tensor_b = torch.full((4,), 7.0)
    success, _ = updater.update_weights_from_tensor(
        [("fc.weight", tensor_w), ("fc.bias", tensor_b)]
    )
    assert success
    for invalid_dir in (unknown_dir, bad_dir):
        success, _ = updater.update_weights_from_disk(model_path=str(invalid_dir))
        assert not success
        assert torch.equal(pipeline.policy.fc.weight, tensor_w)
        assert torch.equal(pipeline.policy.fc.bias, tensor_b)

    orig_load = wu_mod._load_weights_into_module

    def _corrupt_then_fail(module, weights_iter):
        with torch.inference_mode():
            module.fc.bias.fill_(99.0)
        raise OSError("simulated mid-read I/O error")

    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_corrupt_then_fail
    ):
        success, msg = updater.update_weights_from_disk(model_path=str(good_dir))
    assert not success
    assert "Automatic rollback to the pre-call live generation was unavailable" in msg
    assert torch.equal(pipeline.policy.fc.weight, tensor_w)

    eight_dir = tmp_path / "eight"
    eight_dir.mkdir()
    save_file(
        {
            "fc.weight": torch.full((4, 4), 8.0),
            "fc.bias": torch.full((4,), 8.0),
        },
        eight_dir / "model.safetensors",
    )
    assert updater.update_weights_from_disk(model_path=str(eight_dir))[0]
    assert updater.update_weights_from_disk(model_path=str(sparse_dir))[0]
    success, _ = updater.update_weights_from_disk(model_path=str(bad_dir))
    assert not success
    assert torch.equal(pipeline.policy.fc.weight, torch.full((4, 4), 8.0))
    assert torch.equal(pipeline.policy.fc.bias, torch.full((4,), 5.0))
    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_corrupt_then_fail
    ):
        success, msg = updater.update_weights_from_disk(model_path=str(good_dir))
    assert not success
    assert "Automatic rollback to the pre-call live generation was unavailable" in msg

    evict_dir = tmp_path / "evict_init"
    evict_dir.mkdir()
    save_file(init_state, evict_dir / "model.safetensors")
    evict_pipe = _ToyPipeline(evict_dir)
    evict_pipe.policy.load_state_dict(init_state)
    evict_updater = WeightsUpdater(evict_pipe)
    shutil.rmtree(evict_dir)
    success, _ = evict_updater.update_weights_from_disk(model_path=str(bad_dir))
    assert not success
    assert torch.equal(evict_pipe.policy.fc.weight, init_state["fc.weight"])
    assert torch.equal(evict_pipe.policy.fc.bias, init_state["fc.bias"])
    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_corrupt_then_fail
    ):
        success, msg = evict_updater.update_weights_from_disk(model_path=str(good_dir))
    assert not success
    assert "Automatic rollback to the pre-call live generation was unavailable" in msg

    nested_root = tmp_path / "nested"
    (nested_root / "transformer").mkdir(parents=True)
    save_file(init_state, nested_root / "transformer" / "model.safetensors")
    nested_unknown = tmp_path / "nested_unknown"
    (nested_unknown / "transformer").mkdir(parents=True)
    save_file(
        {"unknown.weight": torch.zeros(4, 4)},
        nested_unknown / "transformer" / "model.safetensors",
    )
    nested_pipe = _ToyPipeline(nested_root, module_name="transformer")
    nested_pipe.policy.load_state_dict(init_state)
    assert WeightsUpdater(nested_pipe).update_weights_from_tensor(
        [("fc.weight", tensor_w), ("fc.bias", tensor_b)]
    )[0]
    success, _ = WeightsUpdater(nested_pipe).update_weights_from_disk(
        str(nested_unknown)
    )
    assert not success
    assert torch.equal(nested_pipe.policy.fc.weight, tensor_w)
    assert torch.equal(nested_pipe.policy.fc.bias, tensor_b)

    both_dir = tmp_path / "both"
    (both_dir / "policy").mkdir(parents=True)
    save_file(init_state, both_dir / "policy" / "model.safetensors")
    save_file(
        {
            "fc.weight": torch.full((4, 4), 9.0),
            "fc.bias": torch.full((4,), 9.0),
        },
        both_dir / "model.safetensors",
    )
    both_pipe = _ToyPipeline(both_dir)
    both_pipe.policy.load_state_dict(init_state)
    both_updater = WeightsUpdater(both_pipe)

    calls = {"n": 0}

    def _fail_first_then_restore(module, weights_iter):
        calls["n"] += 1
        if calls["n"] == 1:
            with torch.inference_mode():
                module.fc.bias.fill_(99.0)
            raise OSError("simulated mid-read failure")
        return orig_load(module, weights_iter)

    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_fail_first_then_restore
    ):
        success, msg = both_updater.update_weights_from_disk(model_path=str(good_dir))
    assert not success
    assert "All modules rolled back to original weights." in msg
    assert torch.equal(both_pipe.policy.fc.weight, init_state["fc.weight"])
    assert torch.equal(both_pipe.policy.fc.bias, init_state["fc.bias"])

    valid_nested = tmp_path / "valid_nested"
    (valid_nested / "policy").mkdir(parents=True)
    (valid_nested / "model.safetensors.index.json").write_text("{broken")
    nested_state = {
        "fc.weight": torch.full((4, 4), 4.0),
        "fc.bias": torch.full((4,), 4.0),
    }
    save_file(nested_state, valid_nested / "policy" / "model.safetensors")
    success, _ = both_updater.update_weights_from_disk(model_path=str(valid_nested))
    assert success
    assert torch.equal(both_pipe.policy.fc.weight, nested_state["fc.weight"])

    for idx, bad_index_doc in enumerate(
        (
            "{broken",
            "[]",
            '{"weight_map": []}',
            '{"weight_map": null}',
            '{"weight_map": {}}',
        )
    ):
        broken_root = tmp_path / f"broken_root_{idx}"
        broken_root.mkdir()
        (broken_root / "model.safetensors.index.json").write_text(bad_index_doc)
        success, msg = both_updater.update_weights_from_disk(
            model_path=str(broken_root)
        )
        assert not success
        assert "Invalid weight files" in msg
        assert torch.equal(both_pipe.policy.fc.weight, nested_state["fc.weight"])

    for idx, bad_nested_doc in enumerate(
        ('{"weight_map": null}', '{"weight_map": {}}')
    ):
        malformed_nested = tmp_path / f"malformed_nested_{idx}"
        (malformed_nested / "policy").mkdir(parents=True)
        (malformed_nested / "policy" / "model.safetensors.index.json").write_text(
            bad_nested_doc
        )
        save_file(
            {
                "fc.weight": torch.full((4, 4), 9.0),
                "fc.bias": torch.full((4,), 9.0),
            },
            malformed_nested / "model.safetensors",
        )
        success, msg = both_updater.update_weights_from_disk(
            model_path=str(malformed_nested)
        )
        assert not success
        assert "Invalid weight files" in msg
        assert torch.equal(both_pipe.policy.fc.weight, nested_state["fc.weight"])

    lerobot_pkg = tmp_path / "lerobot_pkg"
    (lerobot_pkg / "processor").mkdir(parents=True)
    pkg_w = torch.full((4, 4), 7.0)
    pkg_b = torch.full((4,), 8.0)
    save_file({"fc.weight": pkg_w}, lerobot_pkg / "model.safetensors")
    save_file({"fc.bias": pkg_b}, lerobot_pkg / "tokens.safetensors")
    save_file(
        {"offset": torch.ones(1)}, lerobot_pkg / "processor" / "model.safetensors"
    )
    shared_proc = {"action.mean": torch.ones(4), "action.std": torch.full((4,), 2.0)}
    save_file(
        shared_proc,
        lerobot_pkg / "policy_preprocessor_step_2_normalizer_processor.safetensors",
    )
    save_file(
        {"fc.weight": torch.full((4, 4), 99.0), **shared_proc},
        lerobot_pkg / "custom_normalizer_state.safetensors",
    )
    (lerobot_pkg / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"state_file": "processor/model.safetensors"},
                    {
                        "state_file": "policy_preprocessor_step_2_normalizer_processor.safetensors"
                    },
                ]
            }
        )
    )
    (lerobot_pkg / "policy_postprocessor.json").write_text(
        json.dumps({"steps": [{"state_file": "custom_normalizer_state.safetensors"}]})
    )
    success, _ = both_updater.update_weights_from_disk(model_path=str(lerobot_pkg))
    assert success
    assert torch.equal(both_pipe.policy.fc.weight, pkg_w)
    assert torch.equal(both_pipe.policy.fc.bias, pkg_b)

    save_file(
        {"fc.weight": torch.full((4, 4), 13.0)},
        lerobot_pkg / "model-00001-of-00002.safetensors",
    )
    dup_ok, dup_msg = both_updater.update_weights_from_disk(model_path=str(lerobot_pkg))
    assert not dup_ok
    assert "Duplicate tensor names" in dup_msg
    assert torch.equal(both_pipe.policy.fc.weight, pkg_w)

    class _NormPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)
            self.norm = Gemma4UnifiedRMSNorm(4, 1e-6)

    norm_init_dir = tmp_path / "norm_init"
    norm_bad_dir = tmp_path / "norm_bad"
    norm_good_dir = tmp_path / "norm_good"
    norm_init_dir.mkdir()
    norm_bad_dir.mkdir()
    norm_good_dir.mkdir()
    norm_init_state = {
        "fc.weight": torch.ones(4, 4),
        "fc.bias": torch.ones(4),
        "norm.weight": torch.ones(4),
    }
    save_file(norm_init_state, norm_init_dir / "model.safetensors")
    save_file(
        {
            "fc.weight": torch.full((4, 4), 8.0),
            "fc.bias": torch.full((4,), 8.0),
            "norm.weight": torch.ones(5),
        },
        norm_bad_dir / "model.safetensors",
    )
    save_file(
        {
            "fc.weight": torch.full((4, 4), 2.0),
            "fc.bias": torch.full((4,), 2.0),
            "norm.weight": torch.full((4,), 2.0),
        },
        norm_good_dir / "model.safetensors",
    )
    norm_mod = _NormPolicy()
    norm_mod.load_state_dict(norm_init_state)
    norm_pipe = SimpleNamespace(
        modules={"transformer": norm_mod},
        model_path=str(norm_init_dir),
        stages=[],
    )
    norm_pipe.get_module = norm_pipe.modules.get
    norm_updater = WeightsUpdater(norm_pipe)

    bad_norm_ok, bad_norm_msg = norm_updater.update_weights_from_disk(str(norm_bad_dir))
    assert not bad_norm_ok
    assert "Live weights were preserved unchanged" in bad_norm_msg
    assert torch.equal(norm_mod.fc.weight, norm_init_state["fc.weight"])

    empty_ok, _ = norm_updater.update_weights_from_tensor([])
    assert empty_ok
    assert (
        norm_pipe._weights_updater_module_provenance["transformer"]["dirty_from_tensor"]
        is False
    )
    calls["n"] = 0
    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_fail_first_then_restore
    ):
        rec_ok, rec_msg = norm_updater.update_weights_from_disk(str(norm_good_dir))
    assert not rec_ok
    assert "All modules rolled back to original weights." in rec_msg
    assert torch.equal(norm_mod.fc.bias, norm_init_state["fc.bias"])

    multi_init = tmp_path / "multi_init"
    multi_sel = tmp_path / "multi_sel"
    multi_next = tmp_path / "multi_next"
    for d in (multi_init, multi_sel, multi_next):
        (d / "transformer").mkdir(parents=True)
        (d / "text_encoder").mkdir(parents=True)
    tx_init = {"fc.weight": torch.ones(4, 4), "fc.bias": torch.ones(4)}
    te_init = {"fc.weight": torch.ones(4, 4), "fc.bias": torch.ones(4)}
    tx_sel = {"fc.weight": torch.full((4, 4), 3.0), "fc.bias": torch.full((4,), 3.0)}
    te_wrong = {"fc.weight": torch.full((4, 4), 7.0), "fc.bias": torch.full((4,), 7.0)}
    tx_next = {"fc.weight": torch.full((4, 4), 5.0), "fc.bias": torch.full((4,), 5.0)}
    save_file(tx_init, multi_init / "transformer" / "model.safetensors")
    save_file(te_init, multi_init / "text_encoder" / "model.safetensors")
    save_file(tx_sel, multi_sel / "transformer" / "model.safetensors")
    save_file(te_wrong, multi_sel / "text_encoder" / "model.safetensors")
    save_file(tx_next, multi_next / "transformer" / "model.safetensors")
    save_file(tx_next, multi_next / "text_encoder" / "model.safetensors")

    tx_mod = _ToyPolicy()
    te_mod = _ToyPolicy()
    tx_mod.load_state_dict(tx_init)
    te_mod.load_state_dict(te_init)
    multi_pipe = SimpleNamespace(
        modules={"transformer": tx_mod, "text_encoder": te_mod},
        model_path=str(multi_init),
        stages=[],
    )
    multi_pipe.get_module = multi_pipe.modules.get

    class _DummyWorker(GPUWorkerPostTrainingMixin):
        def __init__(self, pipe):
            self.pipeline = pipe
            self.server_args = SimpleNamespace(model_path=pipe.model_path)

    worker = _DummyWorker(multi_pipe)
    sel_ok, _ = worker.update_weights_from_disk(
        str(multi_sel), target_modules=["transformer"]
    )
    assert sel_ok
    assert worker.server_args.model_path == str(multi_init)
    assert multi_pipe.model_path == str(multi_init)
    assert torch.equal(tx_mod.fc.weight, tx_sel["fc.weight"])
    assert torch.equal(te_mod.fc.weight, te_init["fc.weight"])

    def _fail_te_then_restore(module, weights_iter):
        if module is te_mod and calls["n"] == 0:
            calls["n"] += 1
            with torch.inference_mode():
                module.fc.bias.fill_(99.0)
            raise OSError("simulated text_encoder mid-read failure")
        return orig_load(module, weights_iter)

    calls["n"] = 0
    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_fail_te_then_restore
    ):
        full_fail_ok, full_fail_msg = worker.update_weights_from_disk(str(multi_next))
    assert not full_fail_ok
    assert "All modules rolled back to original weights." in full_fail_msg
    assert torch.equal(tx_mod.fc.weight, tx_sel["fc.weight"])
    assert torch.equal(te_mod.fc.weight, te_init["fc.weight"])
    assert torch.equal(te_mod.fc.bias, te_init["fc.bias"])

    rot_dir = tmp_path / "rot_dir"
    rot_dir.mkdir()
    save_file(init_state, rot_dir / "model.safetensors")
    rot_pipe = _ToyPipeline(rot_dir)
    rot_pipe.policy.load_state_dict(init_state)
    rot_updater = WeightsUpdater(rot_pipe)
    save_file(
        {"fc.weight": torch.full((4, 4), 6.0), "fc.bias": torch.full((4,), 6.0)},
        rot_dir / "model.safetensors",
    )
    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_corrupt_then_fail
    ):
        rot_ok, rot_msg = rot_updater.update_weights_from_disk(model_path=str(good_dir))
    assert not rot_ok
    assert (
        "Automatic rollback to the pre-call live generation was unavailable" in rot_msg
    )
    assert torch.equal(rot_pipe.policy.fc.weight, init_state["fc.weight"])

    class _EmbEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(1))
            grp = SimpleNamespace(world_size=1, rank_in_group=0)
            self.tokens = VocabParallelEmbedding(4, 2, padding_size=1, tp_group=grp)

    def _emb_state(val: float, vocab: int = 4):
        return {
            "gain": torch.full((1,), val),
            "tokens.weight": torch.full((vocab, 2), val),
        }

    pre_rot_dir = tmp_path / "pre_rot_dir"
    pre_rot_bad = tmp_path / "pre_rot_bad"
    pre_rot_good = tmp_path / "pre_rot_good"
    for d in (pre_rot_dir, pre_rot_bad, pre_rot_good):
        d.mkdir()
    save_file(_emb_state(7.0), pre_rot_dir / "model.safetensors")
    gen7_stats = wu_mod._compute_shard_stats([str(pre_rot_dir / "model.safetensors")])
    save_file(_emb_state(9.0, vocab=5), pre_rot_bad / "model.safetensors")
    save_file(_emb_state(4.0), pre_rot_good / "model.safetensors")

    pre_rot_mod = _EmbEncoder()
    pre_rot_mod.load_state_dict(_emb_state(7.0))
    save_file(_emb_state(1.0), pre_rot_dir / "model.safetensors.tmp")
    (pre_rot_dir / "model.safetensors.tmp").replace(pre_rot_dir / "model.safetensors")
    pre_rot_pipe = SimpleNamespace(
        modules={"transformer": pre_rot_mod},
        model_path=str(pre_rot_dir),
        stages=[],
        _external_component_paths={},
    )
    pre_rot_pipe.get_module = pre_rot_pipe.modules.get
    pre_rot_updater = WeightsUpdater(pre_rot_pipe)
    assert pre_rot_pipe._weights_updater_module_provenance == {}
    assert pre_rot_updater._can_rollback_modules(["transformer"]) is False
    assert (
        pre_rot_pipe._weights_updater_module_provenance["transformer"]["complete"]
        is False
    )
    bad_vocab_ok, bad_vocab_msg = pre_rot_updater.update_weights_from_disk(
        str(pre_rot_bad)
    )
    assert not bad_vocab_ok
    assert "Live weights were preserved unchanged" in bad_vocab_msg
    assert [pre_rot_mod.gain.item(), pre_rot_mod.tokens.weight[0, 0].item()] == [
        7.0,
        7.0,
    ]
    with patch.object(
        wu_mod,
        "_load_weights_into_module",
        side_effect=OSError("simulated mid-apply failure"),
    ):
        mid_ok, mid_msg = pre_rot_updater.update_weights_from_disk(str(pre_rot_good))
    assert not mid_ok
    assert (
        "Automatic rollback to the pre-call live generation was unavailable" in mid_msg
    )
    assert [pre_rot_mod.gain.item(), pre_rot_mod.tokens.weight[0, 0].item()] == [
        7.0,
        7.0,
    ]

    stamped_mod = _EmbEncoder()
    stamped_mod.load_state_dict(_emb_state(7.0))
    stamped_mod._sglang_weight_source = {
        "source_weights_dir": str(pre_rot_dir),
        "shard_stats": gen7_stats,
    }
    stamped_pipe = SimpleNamespace(
        modules={"transformer": stamped_mod},
        model_path=str(pre_rot_dir),
        stages=[],
    )
    stamped_pipe.get_module = stamped_pipe.modules.get
    with patch.object(
        wu_mod,
        "_load_weights_into_module",
        side_effect=OSError("simulated stamped mid-apply failure"),
    ):
        st_ok, st_msg = WeightsUpdater(stamped_pipe).update_weights_from_disk(
            str(pre_rot_good)
        )
    assert not st_ok
    assert (
        "Automatic rollback to the pre-call live generation was unavailable" in st_msg
    )
    assert [stamped_mod.gain.item(), stamped_mod.tokens.weight[0, 0].item()] == [
        7.0,
        7.0,
    ]

    ov_orig = tmp_path / "ov_orig"
    ov_alt = tmp_path / "ov_alt"
    ov_bad = tmp_path / "ov_bad"
    ov_good = tmp_path / "ov_good"
    (ov_orig / "transformer").mkdir(parents=True)
    ov_alt.mkdir()
    (ov_bad / "transformer").mkdir(parents=True)
    (ov_good / "transformer").mkdir(parents=True)
    save_file(_emb_state(1.0), ov_orig / "transformer" / "model.safetensors")
    save_file(_emb_state(7.0), ov_alt / "model.safetensors")
    save_file(_emb_state(9.0, vocab=5), ov_bad / "transformer" / "model.safetensors")
    save_file(_emb_state(4.0), ov_good / "transformer" / "model.safetensors")
    ov_mod = _EmbEncoder()
    ov_pipe = SimpleNamespace(
        modules={"transformer": ov_mod},
        model_path=str(ov_orig),
        stages=[],
        _external_component_paths={},
    )
    ov_pipe.get_module = ov_pipe.modules.get
    resolved_ov = ComposedPipelineBase._resolve_component_path(
        ov_pipe,
        SimpleNamespace(component_paths={"transformer": str(ov_alt)}),
        "transformer",
        "transformer",
    )
    ov_mod.load_state_dict(_emb_state(7.0))
    ov_updater = WeightsUpdater(ov_pipe)
    assert ov_updater._can_rollback_modules(["transformer"]) is True
    ov_prov = ov_pipe._weights_updater_module_provenance["transformer"]
    assert ov_prov["source_weights_dir"] == resolved_ov
    assert ov_prov["complete"] is True
    ov_bad_ok, _ = ov_updater.update_weights_from_disk(str(ov_bad))
    assert not ov_bad_ok
    assert [ov_mod.gain.item(), ov_mod.tokens.weight[0, 0].item()] == [7.0, 7.0]

    def _corrupt_emb_once(module, weights_iter):
        if calls["n"] == 0:
            calls["n"] += 1
            with torch.inference_mode():
                module.gain.fill_(99.0)
            raise OSError("simulated override mid-read failure")
        return orig_load(module, weights_iter)

    calls["n"] = 0
    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_corrupt_emb_once
    ):
        ov_rec_ok, ov_rec_msg = ov_updater.update_weights_from_disk(str(ov_good))
    assert not ov_rec_ok
    assert "All modules rolled back to original weights." in ov_rec_msg
    assert [ov_mod.gain.item(), ov_mod.tokens.weight[0, 0].item()] == [7.0, 7.0]

    class _StatsVae(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2, 2, bias=False)
            self.stats = DistributedRunningStats(2)
            self.register_buffer("scratch", torch.zeros(2), persistent=False)

    vae_init = tmp_path / "vae_init"
    vae_full = tmp_path / "vae_full"
    vae_partial = tmp_path / "vae_partial"
    vae_bad_buf = tmp_path / "vae_bad_buf"
    for d in (vae_init, vae_full, vae_partial, vae_bad_buf):
        d.mkdir()
    vae_init_state = {
        "proj.weight": torch.eye(2),
        "stats.running_mean": torch.zeros(2),
        "stats.running_var": torch.ones(2),
        "stats.initialized": torch.tensor(False),
    }
    vae_full_state = {
        "proj.weight": torch.full((2, 2), 4.0),
        "stats.running_mean": torch.full((2,), 3.0),
        "stats.running_var": torch.full((2,), 4.0),
        "stats.initialized": torch.tensor(True),
    }
    save_file(vae_init_state, vae_init / "model.safetensors")
    save_file(vae_full_state, vae_full / "model.safetensors")
    save_file(
        {"proj.weight": torch.full((2, 2), 2.0)}, vae_partial / "model.safetensors"
    )
    save_file(
        {
            "proj.weight": torch.full((2, 2), 9.0),
            "stats.running_mean": torch.ones(3),
        },
        vae_bad_buf / "model.safetensors",
    )
    vae_mod = _StatsVae()
    vae_mod.load_state_dict(vae_init_state)
    vae_pipe = SimpleNamespace(
        modules={"vae": vae_mod},
        model_path=str(vae_init),
        stages=[],
    )
    vae_pipe.get_module = vae_pipe.modules.get
    vae_updater = WeightsUpdater(vae_pipe)

    bad_buf_ok, _ = vae_updater.update_weights_from_disk(str(vae_bad_buf))
    assert not bad_buf_ok
    assert torch.equal(vae_mod.proj.weight, vae_init_state["proj.weight"])

    full_vae_ok, _ = vae_updater.update_weights_from_disk(str(vae_full))
    assert full_vae_ok
    assert vae_pipe._weights_updater_module_provenance["vae"]["complete"] is True
    assert bool(vae_mod.stats.initialized.item()) is True
    cold_vae = _StatsVae()
    cold_vae.load_state_dict(vae_full_state)
    probe_latents = torch.full((1, 2), 5.0)
    assert torch.equal(
        vae_mod.stats.normalize(probe_latents),
        cold_vae.stats.normalize(probe_latents),
    )

    partial_vae_ok, _ = vae_updater.update_weights_from_disk(str(vae_partial))
    assert partial_vae_ok
    assert vae_pipe._weights_updater_module_provenance["vae"]["complete"] is False

    wrapped_policy = _ToyPolicy()
    wrapped_policy.load_state_dict(init_state)
    wrapped_pipe = object.__new__(DiffusersPipeline)
    wrapped_pipe.model_path = str(init_dir)
    wrapped_pipe._stages = []
    wrapped_pipe.modules = {}
    wrapped_pipe.diffusers_pipe = SimpleNamespace(components={"policy": wrapped_policy})
    wrapped_updater = WeightsUpdater(wrapped_pipe)
    calls["n"] = 0
    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_fail_first_then_restore
    ):
        success, msg = wrapped_updater.update_weights_from_disk(
            model_path=str(good_dir)
        )
    assert not success
    assert "All modules rolled back to original weights." in msg
    assert torch.equal(wrapped_policy.fc.bias, init_state["fc.bias"])
    assert wrapped_policy.release_cuda_graphs_calls == 1

    empty_ckpt_dir = tmp_path / "empty_ckpt"
    empty_ckpt_dir.mkdir()
    save_file({}, empty_ckpt_dir / "model.safetensors")
    empty_pre_dir = tmp_path / "empty_pre_good"
    empty_pre_dir.mkdir()
    save_file(good_state, empty_pre_dir / "model.safetensors")
    empty_pipe = _ToyPipeline(empty_pre_dir)
    empty_pipe.policy.load_state_dict(good_state)
    empty_updater = WeightsUpdater(empty_pipe)
    assert empty_updater._can_rollback_modules(["policy"]) is True
    empty_disk_ok, empty_disk_msg = empty_updater.update_weights_from_disk(
        str(empty_ckpt_dir)
    )
    assert not empty_disk_ok, f"empty archive must fail: {empty_disk_msg}"
    assert torch.equal(empty_pipe.policy.fc.weight, good_state["fc.weight"])
    assert empty_updater._can_rollback_modules(["policy"]) is True

    idle_mod = nn.Module()
    idle_mod.runtime_role = "idle"
    idle_pipe = SimpleNamespace(
        modules={"policy_model": idle_mod},
        model_path=str(empty_pre_dir),
        stages=[],
        get_module=lambda n: idle_mod if n == "policy_model" else None,
    )
    idle_ok, _ = WeightsUpdater(idle_pipe).update_weights_from_disk(str(empty_ckpt_dir))
    assert idle_ok

    class _SmallVaeVariantLoader(VAELoader):
        component_names = []

        def load_customized(
            self, component_model_path, server_args, component_name, **kwargs
        ):
            cand_paths = wu_mod._list_safetensors_files(
                component_model_path, raw_candidates=True
            )
            chosen = self.select_weight_files(
                cand_paths, component_model_path, server_args, component_name, "fp16"
            )
            actual = nn.Linear(1, 1, bias=False)
            actual.load_state_dict(load_file(chosen[0]))
            return actual

    var_deployed = tmp_path / "vae_variant_deployed"
    var_cand = tmp_path / "vae_variant_cand"
    var_deployed.mkdir()
    var_cand.mkdir()
    save_file(
        {"weight": torch.full((1, 1), 1.0)},
        var_deployed / "diffusion_pytorch_model.safetensors",
    )
    save_file(
        {"weight": torch.full((1, 1), 7.0)},
        var_deployed / "diffusion_pytorch_model.fp16.safetensors",
    )
    save_file({"weight": torch.full((1, 1), 3.0)}, var_cand / "model.safetensors")
    var_args = Mock()
    var_args.component_precisions = {}
    var_args.component_weights_paths = {}
    var_args.component_quantizations = {}
    var_args.should_start_component_on_cpu.return_value = True
    var_args.should_direct_gpu_weight_load_component.return_value = False
    var_args.should_use_fsdp_for_component.return_value = False
    var_args.resolve_component_attention_backend.return_value = (None, None)
    var_args.resolve_component_backend_by_role.return_value = {}
    var_args.requested_component_attention_backend.return_value = None
    var_args.pipeline_config.select_vae_weight_files = select_sd3_vae_weight_files
    mem_ctx = (
        patch.object(
            cl_mod.current_platform, "get_available_gpu_memory", return_value=0.0
        )
        if not torch.cuda.is_available()
        else contextlib.nullcontext()
    )
    with mem_ctx:
        var_layer, _ = _SmallVaeVariantLoader().load(
            str(var_deployed),
            var_args,
            "vae",
            "diffusers",
            allow_native_fallback=False,
        )
    assert float(var_layer.weight[0, 0].item()) == 7.0
    var_source = var_layer.__dict__["_sglang_weight_source"]
    assert "shard_fingerprints" not in var_source
    var_stamp = var_source["shard_stats"]
    assert [Path(item[0]).name for item in var_stamp] == [
        "diffusion_pytorch_model.fp16.safetensors"
    ]
    var_pipe = SimpleNamespace(
        model_path=str(var_deployed),
        modules={"vae": var_layer},
        stages=[],
        get_module=lambda n: var_layer if n == "vae" else None,
    )
    var_updater = WeightsUpdater(var_pipe)
    assert var_updater._can_rollback_modules(["vae"]) is True

    def _corrupt_vae_once(module, weights_iter, **kwargs):
        if calls["n"] == 0:
            calls["n"] += 1
            with torch.inference_mode():
                module.weight.fill_(99.0)
            raise RuntimeError("simulated variant mid-apply failure")
        return orig_load(module, weights_iter, **kwargs)

    calls["n"] = 0
    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_corrupt_vae_once
    ):
        var_ok, var_msg = var_updater.update_weights_from_disk(str(var_cand))
    assert not var_ok
    assert "All modules rolled back to original weights." in var_msg
    assert float(var_layer.weight[0, 0].item()) == 7.0

    nat_dep = tmp_path / "vae_native_fallback_dep"
    nat_src = nat_dep / "vae"
    nat_cand = tmp_path / "vae_native_fallback_cand" / "vae"
    nat_src.mkdir(parents=True)
    nat_cand.mkdir(parents=True)
    tiny_vae = AutoencoderTiny(
        encoder_block_out_channels=(8,),
        decoder_block_out_channels=(8,),
        num_encoder_blocks=(1,),
        num_decoder_blocks=(1,),
    )
    with torch.no_grad():
        for p in tiny_vae.parameters():
            p.fill_(1.0)
    tiny_vae.save_pretrained(nat_src, safe_serialization=True)
    save_file(
        {k: torch.full_like(v, 7.0) for k, v in tiny_vae.state_dict().items()},
        nat_src / "diffusion_pytorch_model.fp16.safetensors",
    )
    save_file(
        {k: torch.full_like(v, 3.0) for k, v in tiny_vae.state_dict().items()},
        nat_cand / "model.safetensors",
    )
    nat_args = Mock()
    nat_args.component_precisions = {}
    nat_args.component_quantizations = {}
    nat_args.component_weights_paths = {}
    nat_args.model_paths = {}
    nat_args.trust_remote_code = False
    nat_args.revision = None
    nat_args.should_start_component_on_cpu.return_value = True
    nat_args.should_direct_gpu_weight_load_component.return_value = False
    nat_args.should_use_fsdp_for_component.return_value = False
    nat_args.resolve_component_attention_backend.return_value = (None, None)
    nat_args.resolve_component_backend_by_role.return_value = {}
    nat_args.requested_component_attention_backend.return_value = None
    nat_args.pipeline_config = StableDiffusion3PipelineConfig()
    nat_args.pipeline_config.vae_precision = "fp16"
    with mem_ctx:
        nat_vae, _ = VAELoader().load(str(nat_src), nat_args, "vae", "diffusers")
    assert type(nat_vae).__name__ == "AutoencoderTiny"
    assert all(torch.all(t == 1.0).item() for t in nat_vae.parameters())
    assert "_sglang_weight_source" not in nat_vae.__dict__
    nat_pipe = SimpleNamespace(
        modules={"vae": nat_vae},
        model_path=str(nat_dep),
        stages=[],
    )
    nat_pipe.get_module = nat_pipe.modules.get
    nat_updater = WeightsUpdater(nat_pipe)
    assert nat_updater._can_rollback_modules(["vae"]) is True

    def _corrupt_tiny_vae_once(module, weights_iter, **kwargs):
        if calls["n"] == 0:
            calls["n"] += 1
            with torch.inference_mode():
                next(module.parameters()).fill_(99.0)
            raise RuntimeError("simulated native fallback mid-apply failure")
        return orig_load(module, weights_iter, **kwargs)

    calls["n"] = 0
    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_corrupt_tiny_vae_once
    ):
        nat_ok, nat_msg = nat_updater.update_weights_from_disk(str(nat_cand.parent))
    assert not nat_ok
    assert "All modules rolled back to original weights." in nat_msg
    assert all(torch.all(t == 1.0).item() for t in nat_vae.parameters())

    cold_vae_dep = tmp_path / "vae_cold_no_variant_dep"
    cold_vae_src = cold_vae_dep / "vae"
    cold_vae_src.mkdir(parents=True)
    tiny_vae.save_pretrained(cold_vae_src, safe_serialization=True)
    cold_args = Mock()
    cold_args.component_precisions = {}
    cold_args.component_quantizations = {}
    cold_args.component_weights_paths = {}
    cold_args.model_paths = {}
    cold_args.trust_remote_code = False
    cold_args.revision = None
    cold_args.should_start_component_on_cpu.return_value = True
    cold_args.should_direct_gpu_weight_load_component.return_value = False
    cold_args.should_use_fsdp_for_component.return_value = False
    cold_args.resolve_component_attention_backend.return_value = (None, None)
    cold_args.resolve_component_backend_by_role.return_value = {}
    cold_args.requested_component_attention_backend.return_value = None
    cold_args.pipeline_config = StableDiffusion3PipelineConfig()
    orig_builtin_open = builtins.open
    safetensors_read_sizes: list[int] = []

    class _CountedSafetensorsHandle:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def read(self, n=-1):
            chunk = self._inner.read(n)
            safetensors_read_sizes.append(len(chunk))
            return chunk

        def seek(self, *s_args):
            return self._inner.seek(*s_args)

    def _counting_open(*o_args, **o_kwargs):
        fh = orig_builtin_open(*o_args, **o_kwargs)
        if o_args and str(o_args[0]).endswith(".safetensors"):
            return _CountedSafetensorsHandle(fh)
        return fh

    scandir_calls: list[str] = []
    orig_scandir = cl_mod.os.scandir

    def _counting_scandir(path="."):
        scandir_calls.append(str(path))
        return orig_scandir(path)

    with (
        mem_ctx,
        patch.object(builtins, "open", _counting_open),
        patch.object(cl_mod.os, "scandir", _counting_scandir),
    ):
        cold_vae, _ = VAELoader().load(str(cold_vae_src), cold_args, "vae", "diffusers")
    assert sum(safetensors_read_sizes) == 0
    assert "_sglang_weight_source" not in cold_vae.__dict__
    assert scandir_calls.count(str(cold_vae_src)) == 2
    cold_pipe = SimpleNamespace(
        modules={"vae": cold_vae},
        model_path=str(cold_vae_dep),
        stages=[],
    )
    cold_pipe.get_module = cold_pipe.modules.get
    cold_updater = WeightsUpdater(cold_pipe)
    assert cold_updater._can_rollback_modules(["vae"]) is True
    calls["n"] = 0
    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_corrupt_tiny_vae_once
    ):
        cold_rb_ok, cold_rb_msg = cold_updater.update_weights_from_disk(
            str(nat_cand.parent)
        )
    assert not cold_rb_ok
    assert "All modules rolled back to original weights." in cold_rb_msg
    assert all(torch.all(t == 1.0).item() for t in cold_vae.parameters())

    bin_dep = tmp_path / "vae_native_bin_plus_stray_st"
    bin_src = bin_dep / "vae"
    bin_src.mkdir(parents=True)
    tiny_vae.save_pretrained(bin_src, safe_serialization=False)
    save_file(
        {k: torch.full_like(v, 7.0) for k, v in tiny_vae.state_dict().items()},
        bin_src / "alt_snapshot.safetensors",
    )
    with mem_ctx:
        bin_vae, _ = VAELoader().load(str(bin_src), cold_args, "vae", "diffusers")
    assert all(torch.all(t == 1.0).item() for t in bin_vae.parameters())
    assert "_sglang_weight_source" not in bin_vae.__dict__
    bin_pipe = SimpleNamespace(
        modules={"vae": bin_vae},
        model_path=str(bin_dep),
        stages=[],
    )
    bin_pipe.get_module = bin_pipe.modules.get
    bin_updater = WeightsUpdater(bin_pipe)
    assert bin_updater._can_rollback_modules(["vae"]) is False
    bin_cand_dir = tmp_path / "vae_native_bin_cand" / "vae"
    bin_cand_dir.mkdir(parents=True)
    save_file(
        {k: torch.full_like(v, 3.0) for k, v in tiny_vae.state_dict().items()},
        bin_cand_dir / "model.safetensors",
    )
    calls["n"] = 0
    with patch.object(
        wu_mod, "_load_weights_into_module", side_effect=_corrupt_tiny_vae_once
    ):
        bin_ok, bin_msg = bin_updater.update_weights_from_disk(str(bin_cand_dir.parent))
    assert not bin_ok
    assert "All modules rolled back to original weights." not in bin_msg
    assert not all(torch.all(t == 7.0).item() for t in bin_vae.parameters())

    gpt_cfg = GPT2Config(n_layer=1, n_head=1, n_embd=8, n_positions=8, vocab_size=16)
    for gpt_layout in ("root", "nested"):
        gpt_live = GPT2LMHeadModel(gpt_cfg).eval()
        gpt_trained = GPT2LMHeadModel(gpt_cfg).eval()
        with torch.no_grad():
            for p in gpt_live.parameters():
                p.fill_(1.0)
            for p in gpt_trained.parameters():
                p.fill_(7.0)
        gpt_sub = "transformer" if gpt_layout == "nested" else ""
        gpt_init_d = tmp_path / f"gpt_init_{gpt_layout}" / gpt_sub
        gpt_cand_d = tmp_path / f"gpt_cand_{gpt_layout}" / gpt_sub
        gpt_init_d.mkdir(parents=True)
        gpt_cand_d.mkdir(parents=True)
        save_file(dict(gpt_live.named_parameters()), gpt_init_d / "model.safetensors")
        save_model(gpt_trained, str(gpt_cand_d / "model.safetensors"))
        gpt_init_root = gpt_init_d.parent if gpt_layout == "nested" else gpt_init_d
        gpt_cand_root = gpt_cand_d.parent if gpt_layout == "nested" else gpt_cand_d
        gpt_pipe = SimpleNamespace(
            modules={"transformer": gpt_live},
            model_path=str(gpt_init_root),
            stages=[],
        )
        gpt_pipe.get_module = gpt_pipe.modules.get
        gpt_ok, _ = WeightsUpdater(gpt_pipe).update_weights_from_disk(
            str(gpt_cand_root)
        )
        assert gpt_ok
        assert gpt_live.lm_head.weight is gpt_live.get_input_embeddings().weight
        assert float(gpt_live.get_input_embeddings().weight[0, 0].item()) == 7.0
        assert all(
            torch.equal(a, b)
            for a, b in zip(gpt_live.parameters(), gpt_trained.parameters())
        )
        assert gpt_pipe.model_path == str(gpt_cand_root)
        fresh_gpt_pipe = SimpleNamespace(
            modules={"transformer": gpt_live},
            model_path=str(gpt_cand_root),
            stages=[],
        )
        fresh_gpt_pipe.get_module = fresh_gpt_pipe.modules.get
        assert WeightsUpdater(fresh_gpt_pipe)._can_rollback_modules(["transformer"])

    retry_init = tmp_path / "retry_init"
    retry_cand = tmp_path / "retry_cand"
    retry_recover = tmp_path / "retry_recover"
    for d in (retry_init, retry_cand, retry_recover):
        (d / "first").mkdir(parents=True)
        (d / "second").mkdir(parents=True)
    save_file(
        {"weight": torch.full((1, 1), 1.0)}, retry_init / "first" / "model.safetensors"
    )
    save_file(
        {"weight": torch.full((1, 1), 9.0)}, retry_init / "second" / "model.safetensors"
    )
    save_file(
        {"weight": torch.full((1, 1), 3.0)}, retry_cand / "first" / "model.safetensors"
    )
    save_file(
        {"weight": torch.full((1, 1), 4.0)}, retry_cand / "second" / "model.safetensors"
    )
    save_file(
        {"weight": torch.full((1, 1), 5.0)},
        retry_recover / "first" / "model.safetensors",
    )
    save_file(
        {"weight": torch.full((1, 1), 4.0)},
        retry_recover / "second" / "model.safetensors",
    )
    first_mod = nn.Linear(1, 1, bias=False)
    second_mod = nn.Linear(1, 1, bias=False)
    first_mod.weight.data.fill_(1.0)
    second_mod.weight.data.fill_(2.0)
    retry_pipe = SimpleNamespace(
        model_path=str(retry_init),
        modules={"first": first_mod, "second": second_mod},
        stages=[],
    )
    retry_pipe.get_module = retry_pipe.modules.get
    retry_updater = WeightsUpdater(retry_pipe)
    assert retry_updater._can_rollback_modules(["first"]) is True
    assert retry_updater._can_rollback_modules(["second"]) is False

    def _fail_on_second(module, weights_iter, **kwargs):
        if module is second_mod:
            raise RuntimeError("Checkpoint files changed during update in second")
        return orig_load(module, weights_iter, **kwargs)

    with patch.object(wu_mod, "_load_weights_into_module", side_effect=_fail_on_second):
        r1_ok, r1_msg = retry_updater.update_weights_from_disk(str(retry_cand))
    assert not r1_ok
    assert (
        "Automatic rollback to the pre-call live generation was unavailable" in r1_msg
    )
    assert float(first_mod.weight[0, 0].item()) == 3.0
    assert retry_updater._can_rollback_modules(["first"]) is False

    with patch.object(
        wu_mod,
        "_load_weights_into_module",
        side_effect=RuntimeError("Checkpoint files changed during retry"),
    ):
        r2_ok, r2_msg = retry_updater.update_weights_from_disk(
            str(retry_cand), target_modules=["first"]
        )
    assert not r2_ok
    assert (
        "Automatic rollback to the pre-call live generation was unavailable" in r2_msg
    )
    assert float(first_mod.weight[0, 0].item()) == 3.0

    r3_ok, _ = retry_updater.update_weights_from_disk(str(retry_recover))
    assert r3_ok
    assert [
        float(first_mod.weight[0, 0].item()),
        float(second_mod.weight[0, 0].item()),
    ] == [5.0, 4.0]

    gloo_dir = tmp_path / "gloo_dtensor_cases"
    (gloo_dir / "shared" / "policy").mkdir(parents=True)
    (gloo_dir / "rank_local_0" / "policy").mkdir(parents=True)
    (gloo_dir / "rank_local_1" / "policy").mkdir(parents=True)
    (gloo_dir / "late_unlink_0" / "policy").mkdir(parents=True)
    (gloo_dir / "late_unlink_1" / "policy").mkdir(parents=True)
    for sub in ("shared", "rank_local_0", "late_unlink_0", "late_unlink_1"):
        save_file(
            {"a": torch.ones(4), "b": torch.ones(4)},
            gloo_dir / sub / "policy" / "model.safetensors",
        )
    mp.spawn(
        _gloo_dtensor_mismatch_worker,
        args=(str(gloo_dir),),
        nprocs=2,
        join=True,
    )
    rows = [
        json.loads((gloo_dir / f"rank{r}.json").read_text(encoding="utf-8"))
        for r in range(2)
    ]
    assert all(row["match"]["complete"] is True for row in rows), rows
    assert all(row["differing"]["complete"] is False for row in rows), rows
    assert all(row["rank0_only"]["complete"] is False for row in rows), rows
    assert all(row["unlink_after_manifest"]["complete"] is False for row in rows), rows
    for case_name in ("match", "differing", "rank0_only", "unlink_after_manifest"):
        assert all(row[case_name]["next_sum"] == 2.0 for row in rows), rows


def test_weights_updater_single_root_tensor_and_vla_policy(tmp_path):
    init_dir = tmp_path / "init"
    init_dir.mkdir()
    pipeline = _ToyPipeline(init_dir)
    updater = WeightsUpdater(pipeline)

    target_w = torch.full((4, 4), 5.0)
    target_b = torch.full((4,), 6.0)
    bucket = FlattenedTensorBucket(
        named_tensors=[("fc.weight", target_w), ("fc.bias", target_b)]
    )
    direct_payload = {
        "flattened_tensor": bucket.get_flattened_tensor(),
        "metadata": bucket.get_metadata(),
    }
    success, _ = updater.update_weights_from_tensor(
        named_tensors=direct_payload,
        load_format="flattened_bucket",
        target_modules=None,
    )
    assert success
    assert torch.equal(pipeline.policy.fc.weight, target_w)
    assert torch.equal(pipeline.policy.fc.bias, target_b)

    success, _ = updater.update_weights_from_tensor(
        [("fc.bias", torch.full((4,), 99.0)), ("fc.weight", torch.zeros(5, 4))]
    )
    assert not success
    assert torch.equal(pipeline.policy.fc.weight, target_w)
    assert torch.equal(pipeline.policy.fc.bias, target_b)

    vla_dir = tmp_path / "vla_disk"
    vla_dir.mkdir()
    policy_model = object.__new__(Pi05PolicyModel)
    nn.Module.__init__(policy_model)
    policy_model.config = Pi05PipelineConfig(action_dim=4)
    policy_model.runtime_role = "all"
    core = nn.Module()
    core.action_in_proj = nn.Linear(4, 4)
    policy_model.core_model = core
    policy_model.prefix_graph_runner = VLAPrefixGraphRunner(enabled=True, max_entries=2)
    policy_model.graph_runner = VLADenoiseGraphRunner(enabled=True, max_entries=2)
    policy_model.prefix_graph_runner._cache.entries["p0"] = SimpleNamespace(graph=None)
    policy_model.graph_runner._cache.entries["d0"] = SimpleNamespace(graph=None)

    prefix_cache = VLAPrefixCacheManager(max_entries=2)
    prefix_cache._cache["k0"] = "cached"
    vla_pipe = SimpleNamespace(
        modules={"policy_model": policy_model},
        model_path=str(vla_dir),
        stages=[],
        prefix_cache=prefix_cache,
    )
    vla_pipe.get_module = vla_pipe.modules.get

    disk_w = torch.full((4, 4), 7.0)
    disk_b = torch.full((4,), 8.0)
    save_file(
        {
            "model.action_in_proj.weight": disk_w,
            "model.action_in_proj.bias": disk_b,
            "paligemma_with_expert.gemma_expert.lm_head.weight": torch.ones(2, 2),
        },
        vla_dir / "model.safetensors",
    )
    vla_updater = WeightsUpdater(vla_pipe)
    success, _ = vla_updater.update_weights_from_disk(str(vla_dir))
    assert success
    assert torch.equal(policy_model.core_model.action_in_proj.weight, disk_w)
    assert torch.equal(policy_model.core_model.action_in_proj.bias, disk_b)
    assert policy_model.prefix_graph_runner.cache_info().size == 0
    assert policy_model.graph_runner.cache_info().size == 0
    assert len(prefix_cache._cache) == 0

    policy_model.prefix_graph_runner._cache.entries["p1"] = SimpleNamespace(graph=None)
    policy_model.graph_runner._cache.entries["d1"] = SimpleNamespace(graph=None)
    tensor_w = torch.full((4, 4), 3.0)
    tensor_b = torch.full((4,), 2.0)
    vla_bucket = FlattenedTensorBucket(
        named_tensors=[
            ("model.action_in_proj.weight", tensor_w),
            ("model.action_in_proj.bias", tensor_b),
        ]
    )
    vla_payload = {
        "flattened_tensor": vla_bucket.get_flattened_tensor(),
        "metadata": vla_bucket.get_metadata(),
    }
    success, _ = vla_updater.update_weights_from_tensor(
        named_tensors=vla_payload,
        load_format="flattened_bucket",
    )
    assert success
    assert torch.equal(policy_model.core_model.action_in_proj.weight, tensor_w)
    assert torch.equal(policy_model.core_model.action_in_proj.bias, tensor_b)
    assert policy_model.prefix_graph_runner.cache_info().size == 0
    assert policy_model.graph_runner.cache_info().size == 0

    success, msg = vla_updater.update_weights_from_tensor(
        [("unknown.layer.weight", torch.zeros(4, 4))]
    )
    assert not success
    assert "No matching parameters found" in msg
    assert torch.equal(policy_model.core_model.action_in_proj.weight, tensor_w)

    fp8_core = nn.Module()
    fp8_core.action_in_proj = Pi05Fp8Linear(
        32,
        32,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=ModelOptFp8Config(),
        prefix="action_in_proj",
        tensor_output=True,
        output_dtype=torch.bfloat16,
    )
    fp8_core.action_out_proj = Pi05Fp8Linear(
        32,
        64,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=ModelOptFp8Config(),
        prefix="action_out_proj",
        tensor_output=True,
        output_dtype=torch.bfloat16,
    )
    for layer in (fp8_core.action_in_proj, fp8_core.action_out_proj):
        layer.weight.data.zero_()
        layer.weight_scale.data.fill_(1.0)
        layer.input_scale.data.fill_(1.0)
    finalize_fp8_weights(fp8_core, ["action_in_proj", "action_out_proj"])

    fp8_policy = object.__new__(Pi05PolicyModel)
    nn.Module.__init__(fp8_policy)
    fp8_policy.config = Pi05PipelineConfig(action_dim=32)
    fp8_policy.runtime_role = "all"
    fp8_policy._fp8_projection_names = ["action_in_proj", "action_out_proj"]
    fp8_policy.core_model = fp8_core
    fp8_pipe = SimpleNamespace(
        modules={"policy": fp8_policy},
        model_path=str(tmp_path),
        stages=[],
    )
    fp8_pipe.get_module = fp8_pipe.modules.get
    fp8_updater = WeightsUpdater(fp8_pipe)

    sq_w = (torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32) % 13 - 6).to(
        torch.float8_e4m3fn
    )
    rect_w = (torch.arange(64 * 32, dtype=torch.float32).reshape(64, 32) % 11 - 5).to(
        torch.float8_e4m3fn
    )

    for prefix in ("", "model.", "core_model."):
        ok_bf16, msg_bf16 = fp8_updater.update_weights_from_tensor(
            [
                (
                    f"{prefix}action_out_proj.weight",
                    torch.ones(64, 32, dtype=torch.bfloat16),
                )
            ]
        )
        assert not ok_bf16
        assert "Pi0.5 FP8 requires fused E4M3 checkpoint weights" in msg_bf16

        ok_tr, msg_tr = fp8_updater.update_weights_from_tensor(
            [(f"{prefix}action_out_proj.weight", rect_w.t().contiguous())]
        )
        assert not ok_tr
        assert "Shape mismatch" in msg_tr

        ok_sc, msg_sc = fp8_updater.update_weights_from_tensor(
            [(f"{prefix}action_out_proj.weight_scale", torch.tensor(0.0))]
        )
        assert not ok_sc
        assert "Invalid per-tensor FP8" in msg_sc

        for extreme_scale in (1e40, 1e-80):
            ok_ext, msg_ext = fp8_updater.update_weights_from_tensor(
                [
                    (f"{prefix}action_in_proj.weight", sq_w),
                    (
                        f"{prefix}action_out_proj.weight_scale",
                        torch.tensor(extreme_scale, dtype=torch.float64),
                    ),
                ]
            )
            assert not ok_ext
            assert "Invalid per-tensor FP8" in msg_ext
            assert torch.all(fp8_core.action_in_proj.weight == 0)

    ok_fp8, _ = fp8_updater.update_weights_from_tensor(
        [
            ("model.action_in_proj.weight", sq_w),
            ("model.action_in_proj.weight_scale", torch.tensor(0.5)),
            ("model.action_in_proj.input_scale", torch.tensor(0.25)),
            ("core_model.action_out_proj.weight", rect_w),
            ("core_model.action_out_proj.weight_scale", torch.tensor(0.125)),
            ("core_model.action_out_proj.input_scale", torch.tensor(0.5)),
        ]
    )
    assert ok_fp8
    assert fp8_core.action_in_proj.weight.stride() == (1, 32)
    assert fp8_core.action_out_proj.weight.shape == (32, 64)
    assert fp8_core.action_out_proj.weight.stride() == (1, 32)
    assert torch.equal(fp8_core.action_in_proj.weight.t(), sq_w)
    assert torch.equal(fp8_core.action_out_proj.weight.t(), rect_w)
    x_probe = torch.randn(4, 32, dtype=torch.bfloat16)
    torch.testing.assert_close(
        apply_fp8_w8a16_linear(fp8_core.action_out_proj, x_probe, None),
        F.linear(x_probe, rect_w.to(torch.bfloat16) * 0.125),
        rtol=0,
        atol=0,
    )

    dit_fp8 = ReplicatedLinear(
        32,
        64,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=HfModelOptFp8Config(is_checkpoint_fp8_serialized=True),
        prefix="blocks.0.to_out",
    )
    dit_fp8.weight.data = torch.zeros(64, 32, dtype=torch.float8_e4m3fn).t()
    dit_fp8.weight_scale.data = torch.tensor(1.0)
    dit_fp8.input_scale.data = torch.tensor(1.0)
    dit_mod = nn.Module()
    dit_mod.to_out = dit_fp8
    dit_pipe = SimpleNamespace(
        modules={"transformer": dit_mod},
        model_path=str(tmp_path),
        stages=[],
    )
    dit_pipe.get_module = dit_pipe.modules.get
    dit_updater = WeightsUpdater(dit_pipe)
    assert not dit_updater.update_weights_from_tensor(
        [("to_out.weight", rect_w.t().contiguous())]
    )[0]
    assert dit_updater.update_weights_from_tensor(
        [
            ("to_out.weight", rect_w),
            ("to_out.weight_scale", torch.tensor(0.25)),
            ("to_out.input_scale", torch.tensor(0.5)),
        ]
    )[0]
    assert dit_fp8.weight.shape == (32, 64)
    assert dit_fp8.weight.stride() == (1, 32)
    assert torch.equal(dit_fp8.weight.t(), rect_w)

    fake_dev_mod = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_properties=lambda *_args: SimpleNamespace(warp_size=32),
        Stream=lambda: None,
        Event=lambda: None,
    )
    with (
        patch.object(torch, "get_device_module", return_value=fake_dev_mod)
        if not torch.cuda.is_available()
        else contextlib.nullcontext()
    ):
        from sglang.multimodal_gen.runtime.models.dits import qwen_image as qwen_mod

    qwen_quant = HfModelOptFp8Config(is_checkpoint_fp8_serialized=True)
    qwen_mapping = (
        qwen_mod.QwenImageTransformer2DModel.get_param_names_mapping_for_quant_config(
            qwen_quant
        )
    )
    qwen_grp = SimpleNamespace(world_size=1, rank_in_group=0)
    qwen_comp = nn.Module()
    qwen_blk = nn.Module()
    qwen_blk.attn = nn.Module()
    qwen_comp.transformer_blocks = nn.ModuleList([qwen_blk])
    qwen_comp.param_names_mapping = dict(qwen_mapping)
    qwen_qkv = MergedColumnParallelLinear(
        2,
        [2, 2, 2],
        bias=True,
        params_dtype=torch.bfloat16,
        quant_config=qwen_quant,
        prefix="transformer_blocks.0.attn.to_qkv",
        tp_group=qwen_grp,
    )
    qwen_blk.attn.to_qkv = qwen_qkv
    with torch.no_grad():
        qwen_qkv.weight.data.zero_()
        qwen_qkv.bias.data.zero_()
        qwen_qkv.weight_scale[0] = 1
        qwen_qkv.input_scale[0] = 1
        qwen_qkv.quant_method.process_weights_after_loading(qwen_qkv)
    qwen_pipe = SimpleNamespace(
        modules={"transformer": qwen_comp},
        model_path=str(tmp_path),
        stages=[],
    )
    qwen_pipe.get_module = qwen_pipe.modules.get
    qwen_updater = WeightsUpdater(qwen_pipe)
    qwen_prefix = "transformer_blocks.0.attn."
    assert qwen_updater.update_weights_from_tensor(
        [(qwen_prefix + "to_qkv.bias", torch.full((6,), 9.0, dtype=torch.bfloat16))]
    )[0]
    assert qwen_qkv.bias.tolist() == [9.0, 9.0, 9.0, 9.0, 9.0, 9.0]
    assert not qwen_updater.update_weights_from_tensor(
        [(qwen_prefix + "to_q.bias", torch.ones(3, dtype=torch.bfloat16))]
    )[0]
    assert not qwen_updater.update_weights_from_tensor(
        [
            (
                qwen_prefix + "to_q.weight",
                torch.zeros(2, 2, dtype=torch.float8_e4m3fn),
            )
        ]
    )[0]
    assert qwen_qkv.bias.tolist() == [9.0, 9.0, 9.0, 9.0, 9.0, 9.0]
    assert qwen_updater.update_weights_from_tensor(
        [
            (
                qwen_prefix + f"{part}.bias",
                torch.full((2,), float(i), dtype=torch.bfloat16),
            )
            for i, part in enumerate(("to_q", "to_k", "to_v"), 1)
        ]
    )[0]
    assert qwen_qkv.bias.tolist() == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]

    class _OffloadFp8DiT(LayerwiseOffloadableModuleMixin, nn.Module):
        layer_names = ["blocks"]

        def __init__(self):
            super().__init__()
            blk = nn.Module()
            blk.sq = ReplicatedLinear(
                2,
                2,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=HfModelOptFp8Config(is_checkpoint_fp8_serialized=True),
                prefix="blocks.0.sq",
            )
            blk.rect = ReplicatedLinear(
                2,
                3,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=HfModelOptFp8Config(is_checkpoint_fp8_serialized=True),
                prefix="blocks.0.rect",
            )
            for lyr, out_dim, in_dim in ((blk.sq, 2, 2), (blk.rect, 3, 2)):
                lyr.weight.data = torch.ones(
                    out_dim, in_dim, dtype=torch.float8_e4m3fn
                ).t()
                lyr.weight_scale = nn.Parameter(
                    torch.ones((out_dim, 1), dtype=torch.float32)
                    if lyr.quant_method.cutlass_fp8_supported
                    else torch.tensor(1.0, dtype=torch.float32),
                    requires_grad=False,
                )
                lyr.input_scale = nn.Parameter(
                    torch.tensor(1.0, dtype=torch.float32), requires_grad=False
                )
            self.blocks = nn.ModuleList([blk])

    off_dit = _OffloadFp8DiT()
    fake_plat = SimpleNamespace(
        is_mps=lambda: False,
        device_type="cpu",
        get_local_torch_device=lambda: torch.device("cpu"),
    )
    with (
        patch.object(torch, "get_device_module", return_value=fake_dev_mod),
        patch.object(lo_mod, "current_platform", fake_plat),
    ):
        mgr = LayerwiseOffloadManager(
            model=off_dit,
            layers_attr_str="blocks",
            num_layers=1,
            enabled=True,
            pin_cpu_memory=False,
            initialize=False,
        )
    mgr.device = torch.device("cpu")
    mgr._initialize_layer_weights()
    off_dit.layerwise_offload_managers = [mgr]
    off_pipe = SimpleNamespace(
        modules={"transformer": off_dit},
        model_path=str(tmp_path),
        stages=[],
    )
    off_pipe.get_module = off_pipe.modules.get
    off_updater = WeightsUpdater(off_pipe)

    sq_small = torch.tensor([[0.0, 1.0], [2.0, 3.0]]).to(torch.float8_e4m3fn)
    rect_small = torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]).to(
        torch.float8_e4m3fn
    )
    assert not off_updater.update_weights_from_tensor(
        [("blocks.0.rect.weight", rect_small.t().contiguous())]
    )[0]
    off_ok, _ = off_updater.update_weights_from_tensor(
        [
            ("blocks.0.sq.weight", sq_small),
            ("blocks.0.sq.weight_scale", torch.tensor(0.5)),
            ("blocks.0.sq.input_scale", torch.tensor(0.25)),
            ("blocks.0.rect.weight", rect_small),
            ("blocks.0.rect.weight_scale", torch.tensor(0.125)),
            ("blocks.0.rect.input_scale", torch.tensor(0.5)),
        ]
    )
    assert off_ok
    stored_cpu = dict(mgr.iter_cpu_weights())
    assert stored_cpu["blocks.0.sq.weight"].shape == (2, 2)
    assert stored_cpu["blocks.0.sq.weight"].stride() == (1, 2)
    assert torch.equal(stored_cpu["blocks.0.sq.weight"], sq_small.t())
    assert stored_cpu["blocks.0.rect.weight"].shape == (2, 3)
    assert stored_cpu["blocks.0.rect.weight"].stride() == (1, 2)
    assert torch.equal(stored_cpu["blocks.0.rect.weight"], rect_small.t())

    class _MiniTextEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def encode(self, captions):
            self.calls += len(captions)
            return [torch.ones(1, 2, 1) for _ in captions]

    class _MiniFlux3Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor([1.0]))

        def encode_context(self, ctx, ctx_ids):
            del ctx_ids
            return SimpleNamespace(value=ctx * self.scale, length=int(ctx.shape[1]))

    set_global_server_args(SimpleNamespace())
    mini_tx = _MiniFlux3Transformer()
    mini_te = _MiniTextEncoder()
    mini_vae = nn.Linear(1, 1, bias=False)
    flux_cfg = Flux3ActionPipelineConfig()
    text_stage = Flux3ActionTextEncodingStage(flux_cfg, mini_tx, mini_te)
    obs_stage = Flux3ActionObservationEncodingStage(
        flux_cfg, mini_tx, mini_vae, use_cuda_graph=True
    )
    obs_stage._graph._cache.entries["obs0"] = SimpleNamespace(graph=None)
    flux_prefix_cache = VLAPrefixCacheManager(max_entries=2)
    flux_prefix_cache._cache["p0"] = "vla_prefix"
    flux_pipe = SimpleNamespace(
        modules={"vae": mini_vae, "transformer": mini_tx, "text_encoder": mini_te},
        model_path=str(tmp_path),
        stages=[text_stage, obs_stage],
        prefix_cache=flux_prefix_cache,
    )
    flux_pipe.get_module = flux_pipe.modules.get

    ctx_init, hit_init = text_stage._contexts_for(
        ["pick cube"], torch.device("cpu"), use_cache=True
    )
    assert (float(ctx_init[0].value.detach().mean()), hit_init, mini_te.calls) == (
        1.0,
        False,
        1,
    )
    ctx_warm, hit_warm = text_stage._contexts_for(
        ["pick cube"], torch.device("cpu"), use_cache=True
    )
    assert (float(ctx_warm[0].value.detach().mean()), hit_warm, mini_te.calls) == (
        1.0,
        True,
        1,
    )

    vae_ok, _ = WeightsUpdater(flux_pipe).update_weights_from_tensor(
        [("weight", torch.full((1, 1), 2.0))], target_modules=["vae"]
    )
    assert vae_ok
    assert float(mini_vae.weight[0, 0].item()) == 2.0
    assert obs_stage._graph.cache_info().size == 0
    assert len(flux_prefix_cache._cache) == 1
    ctx_vae, hit_vae = text_stage._contexts_for(
        ["pick cube"], torch.device("cpu"), use_cache=True
    )
    assert (float(ctx_vae[0].value.detach().mean()), hit_vae, mini_te.calls) == (
        1.0,
        True,
        1,
    )

    empty_tx_ok, _ = WeightsUpdater(flux_pipe).update_weights_from_tensor(
        [], target_modules=["transformer"]
    )
    assert empty_tx_ok
    assert len(flux_prefix_cache._cache) == 1
    ctx_empty, hit_empty = text_stage._contexts_for(
        ["pick cube"], torch.device("cpu"), use_cache=True
    )
    assert (float(ctx_empty[0].value.detach().mean()), hit_empty, mini_te.calls) == (
        1.0,
        True,
        1,
    )

    flux_bucket = FlattenedTensorBucket(named_tensors=[("scale", torch.tensor([7.0]))])
    flux_ok, _ = WeightsUpdater(flux_pipe).update_weights_from_tensor(
        named_tensors={
            "flattened_tensor": flux_bucket.get_flattened_tensor(),
            "metadata": flux_bucket.get_metadata(),
        },
        load_format="flattened_bucket",
    )
    assert flux_ok
    assert len(flux_prefix_cache._cache) == 0
    ctx_after, hit_after = text_stage._contexts_for(
        ["pick cube"], torch.device("cpu"), use_cache=True
    )
    assert (float(ctx_after[0].value.detach().mean()), hit_after, mini_te.calls) == (
        7.0,
        False,
        2,
    )

    sparse_bad = torch.sparse_coo_tensor([[0]], [3.0], size=(1,))
    sparse_ok, sparse_msg = WeightsUpdater(flux_pipe).update_weights_from_tensor(
        [("scale", sparse_bad)]
    )
    assert not sparse_ok
    assert "Live weights were preserved unchanged" in sparse_msg
    assert float(mini_tx.scale.item()) == 7.0

    class _PartialTensorFailTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor([1.0]))
            self.guard = nn.Parameter(torch.tensor([1.0]))

            def _fail_loader(param, loaded_weight):
                raise RuntimeError("simulated mid-tensor copy failure")

            self.guard.weight_loader = _fail_loader

        def encode_context(self, ctx, ctx_ids):
            del ctx_ids
            return SimpleNamespace(value=ctx * self.scale, length=int(ctx.shape[1]))

    part_tx = _PartialTensorFailTransformer()
    part_stage = Flux3ActionTextEncodingStage(
        Flux3ActionPipelineConfig(), part_tx, mini_te
    )
    part_prefix_cache = VLAPrefixCacheManager(max_entries=2)
    part_prefix_cache._cache["stale_key"] = "stale_prefix"
    part_pipe = SimpleNamespace(
        modules={"transformer": part_tx, "text_encoder": mini_te},
        model_path=str(tmp_path),
        stages=[part_stage],
        prefix_cache=part_prefix_cache,
    )
    part_pipe.get_module = part_pipe.modules.get
    _, hit_part_0 = part_stage._contexts_for(
        ["stack block"], torch.device("cpu"), use_cache=True
    )
    assert hit_part_0 is False
    _, hit_part_1 = part_stage._contexts_for(
        ["stack block"], torch.device("cpu"), use_cache=True
    )
    assert hit_part_1 is True

    part_ok, part_msg = WeightsUpdater(part_pipe).update_weights_from_tensor(
        [("scale", torch.tensor([9.0])), ("guard", torch.tensor([2.0]))]
    )
    assert not part_ok
    assert "The pipeline may be partially updated" in part_msg
    assert float(part_tx.scale.item()) == 9.0
    assert (
        part_pipe._weights_updater_module_provenance["transformer"]["dirty_from_tensor"]
        is True
    )
    assert len(part_prefix_cache._cache) == 0
    ctx_part_after, hit_part_after = part_stage._contexts_for(
        ["stack block"], torch.device("cpu"), use_cache=True
    )
    assert (float(ctx_part_after[0].value.detach().mean()), hit_part_after) == (
        9.0,
        False,
    )

    lazy_dir = tmp_path / "lazy_tensor_first"
    (lazy_dir / "transformer").mkdir(parents=True)
    (lazy_dir / "vae").mkdir(parents=True)
    lazy_tx = nn.Linear(2, 2, bias=False)
    lazy_vae = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        lazy_tx.weight.fill_(1.0)
        lazy_vae.weight.fill_(2.0)
    save_file(lazy_tx.state_dict(), lazy_dir / "transformer" / "model.safetensors")
    save_file(lazy_vae.state_dict(), lazy_dir / "vae" / "model.safetensors")
    lazy_pipe = SimpleNamespace(
        modules={"transformer": lazy_tx, "vae": lazy_vae},
        model_path=str(lazy_dir),
        stages=[],
    )
    lazy_pipe.get_module = lazy_pipe.modules.get
    with patch.object(
        WeightsUpdater,
        "_seed_initial_provenance",
        side_effect=AssertionError("tensor path must not seed disk provenance"),
    ):
        lazy_updater = WeightsUpdater(lazy_pipe)
        lazy_ok, _ = lazy_updater.update_weights_from_tensor(
            {"transformer": [("weight", torch.full((2, 2), 4.0))]}
        )
    assert lazy_ok
    assert lazy_updater._can_rollback_modules(["transformer"]) is False
    assert lazy_updater._can_rollback_modules(["vae"]) is True
