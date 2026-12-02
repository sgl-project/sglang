# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Cosmos-Dreams port: artifact validation, causal frame
partitioning, action packing, interleaved mRoPE ids, K/V history, and registry
wiring."""

import copy
import hashlib
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch

from sglang.multimodal_gen.configs.models.dits.cosmos_dreams import (
    ActionNormalizerContract,
    CosmosDreamsActionContract,
    canonical_sha256,
    float32_value,
    load_cosmos_dreams_manifest,
    load_unified_normalizer,
    parse_cosmos_dreams_manifest,
    resolve_inference_profile,
)
from sglang.multimodal_gen.configs.pipeline_configs.cosmos3 import Cosmos3Config
from sglang.multimodal_gen.configs.pipeline_configs.cosmos_dreams import (
    CosmosDreamsConfig,
    CosmosDreamsRealtimeConfig,
)
from sglang.multimodal_gen.configs.sample.cosmos3 import Cosmos3SamplingParams
from sglang.multimodal_gen.configs.sample.cosmos_dreams import (
    CosmosDreamsSamplingParams,
)
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.registry import (
    _PIPELINE_REGISTRY,
    _discover_and_register_pipelines,
    _get_config_info,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits import cosmos_dreams
from sglang.multimodal_gen.runtime.models.dits.cosmos_dreams import (
    CosmosDreamsKVCache,
    build_cosmos_dreams_position_ids,
    interleave_action_vision_tokens,
    null_action_token_slices,
    split_interleaved_action_vision_tokens,
)
from sglang.multimodal_gen.runtime.models.registry import ModelRegistry
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3 import (
    Cosmos3DecodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.dreams import (
    EXTRA_TARGET_LATENT_FRAMES,
    CausalDecodeQueue,
    CosmosDreamsPrepareStage,
    CosmosDreamsRolloutStage,
    _RolloutContext,
    actions_for_frames,
    append_kv_history,
    closest_canvas,
    commit_clean_kv,
    crop_geometry_to_content,
    domains_for_frames,
    fit_image_to_canvas,
    format_dreams_prompt,
    frame_domain_ids,
    iter_ar_chunk_ranges,
    iter_clean_commit_frames,
    latent_frame_count,
    load_action_rows,
    normalize_action_rows,
    pad_action_rows,
    prepare_action_rows,
    resolve_geometry,
    run_fixed_step_sde,
    sde_step_generator,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.warmup_request_builder import (
    _lighter_valid_num_frames,
)
from sglang.multimodal_gen.test.unit.host_sync_guard import RecordOps, forbid_host_syncs
from sglang.test.test_utils import CustomTestCase

# ``transformer/config.json["cosmos3_nano_sim_bimanual"]`` of Cosmos3-Nano-Sim-Bimanual
# (checkpoint causal_8b_sf_dmd_max_4step_cam_chunk4_480p_961f@iter_000002000).
# The two SHA-256 digests are exporter-published and pin the hash
# canonicalization, so they must not be regenerated from this code.
CHECKPOINT_ARTIFACT = {
    "attention_mode": "three_way",
    "base_fps": 24.0,
    "checkpoint_hash": "9540afba2ac43d36b213a847f227b8011f5419feb670be722b518debdc22f63e",
    "checkpoint_id": "causal_8b_sf_dmd_max_4step_cam_chunk4_480p_961f@iter_000002000",
    "checkpoint_iteration": 2000,
    "chunk_size": 4,
    "conditioning": {
        "action_tokens_per_frame": 4,
        "contract_sha256": "2c75f43813f507ab5d382d5d64c41955b3871ee164c093fa098c8429cb8547db",
        "default_embodiment": "camera_pose",
        "embodiments": {
            "camera_pose": {
                "domain_id": 2,
                "layout": {
                    "delta_equation": "T_i^-1 @ T_{i+1}",
                    "fields": [
                        {
                            "name": "camera_translation",
                            "offset": 0,
                            "size": 3,
                            "unit": "meter",
                        },
                        {
                            "name": "camera_rotation",
                            "offset": 3,
                            "representation": "rot6d_columns",
                            "size": 6,
                            "unit": "dimensionless",
                        },
                    ],
                    "id": "camera_pose_backward_framewise_rot6d_v1",
                    "pose_convention": "backward_framewise",
                    "rotation_representation": "rot6d_columns",
                },
                "normalizer": {
                    "derivation": {"rotation_scale": 1.0, "translation_scale": 10.0},
                    "method": "pose_scale",
                    "schema_version": 1,
                    "training_config": {
                        "experiment": "causal_8b_sf_dmd_max_4step_cam_chunk4_480p_961f",
                        "repository_revision": "483375f79279832b52d9e5c3598345a86f7137d5",
                        "resolved_sha256": "0e7b2be45c82b13c6f1454cdafd7e75d1941a6565e3b72b15a03a99d65177f29",
                    },
                    "transform": {
                        "forward_clamp": False,
                        "offset": [0.0] * 9,
                        "scale": [0.10000000149011612] * 3 + [1.0] * 6,
                        "type": "affine",
                    },
                    "transform_sha256": "bb8102c686b4813c1cdcc82b78cb174225fa35f8bfafd07d36b81a767bb6e698",
                },
                "raw_action_dim": 9,
            }
        },
        "mode": "action",
        "model_action_dim": 64,
        "num_embodiment_domains": 32,
        "padding": {"stage": "after_normalization", "value": 0.0},
        "schema_version": 3,
        "training_config_excerpt": {
            "datasets": [
                {
                    "apply_forward_clamp": False,
                    "dataset_class": "CameraDatasetSharded",
                    "embodiment": "camera_pose",
                    "method": "pose_scale",
                    "mode": "forward_dynamics",
                    "pose_convention": "backward_framewise",
                    "rotation_format": "rot6d",
                    "rotation_scale": 1.0,
                    "translation_scale": 10.0,
                }
            ],
            "experiment": "causal_8b_sf_dmd_max_4step_cam_chunk4_480p_961f",
        },
    },
    "enable_fps_modulation": True,
    "fixed_step_sampler_config": {
        "num_train_timesteps": 1000,
        "sample_type": "sde",
        "t_list": [1.0, 0.9375, 0.8333333333333334, 0.625],
    },
    "latent_patch_size": 2,
    "schema_version": 1,
    "sink_frames": 0,
    "temporal_compression_factor": 4,
    "temporal_modality_margin": 15000,
    "text_cache_max_len": 512,
    "unified_3d_mrope_reset_spatial_ids": True,
    "vae_spatial_compression_factor": 16,
    "video_temporal_causal": True,
    "window_frames": 96,
}

MANIFEST = parse_cosmos_dreams_manifest(CHECKPOINT_ARTIFACT)
CAMERA_TRANSFORM = MANIFEST.conditioning.embodiments["camera_pose"].normalizer.transform


def _artifact() -> dict:
    return copy.deepcopy(CHECKPOINT_ARTIFACT)


AGIBOT_LAYOUT = {
    "id": "agibot_backward_framewise_rot6d_v1",
    "pose_convention": "backward_framewise",
    "rotation_representation": "rot6d_columns",
    "delta_equation": "T_i^-1 @ T_{i+1}",
    "fields": [
        {"name": "head_translation", "offset": 0, "size": 3, "unit": "meter"},
        {
            "name": "head_rotation",
            "offset": 3,
            "size": 6,
            "unit": "dimensionless",
            "representation": "rot6d_columns",
        },
        {"name": "right_translation", "offset": 9, "size": 3, "unit": "meter"},
        {
            "name": "right_rotation",
            "offset": 12,
            "size": 6,
            "unit": "dimensionless",
            "representation": "rot6d_columns",
        },
        {
            "name": "right_gripper",
            "offset": 18,
            "size": 1,
            "unit": "open_fraction",
            "closed_value": 0.0,
            "open_value": 1.0,
        },
        {"name": "left_translation", "offset": 19, "size": 3, "unit": "meter"},
        {
            "name": "left_rotation",
            "offset": 22,
            "size": 6,
            "unit": "dimensionless",
            "representation": "rot6d_columns",
        },
        {
            "name": "left_gripper",
            "offset": 28,
            "size": 1,
            "unit": "open_fraction",
            "closed_value": 0.0,
            "open_value": 1.0,
        },
    ],
}


def _two_embodiment_artifact() -> dict:
    """The camera fixture plus a synthetic 29-D AgiBot embodiment, hashes recomputed.

    Mirrors the release export (default embodiment agibotworld, domain 15, a
    quantile normalizer resolved to an unclamped affine transform).
    """
    artifact = _artifact()
    conditioning = artifact["conditioning"]
    conditioning["default_embodiment"] = "agibotworld"
    conditioning["embodiments"]["agibotworld"] = {
        "domain_id": 15,
        "raw_action_dim": 29,
        "layout": copy.deepcopy(AGIBOT_LAYOUT),
        "normalizer": {
            "schema_version": 1,
            "method": "quantile_rot",
            "derivation": {"low_key": "q01", "high_key": "q99", "range_floor": 1e-8},
            "transform": {
                "type": "affine",
                "forward_clamp": False,
                # The exporter publishes float32-exact values; the validator checks it.
                "offset": [float32_value(0.001 * i) for i in range(29)],
                "scale": [float32_value(0.01 * (i + 1)) for i in range(29)],
            },
            "transform_sha256": "0" * 64,
        },
    }
    for embodiment in conditioning["embodiments"].values():
        normalizer = embodiment["normalizer"]
        parsed = msgspec.convert(normalizer, type=ActionNormalizerContract)
        normalizer["transform_sha256"] = canonical_sha256(parsed.behavioral_payload())
    conditioning["contract_sha256"] = "0" * 64
    parsed = msgspec.convert(conditioning, type=CosmosDreamsActionContract)
    conditioning["contract_sha256"] = canonical_sha256(parsed.behavioral_payload())
    return artifact


class TestCosmosDreamsManifest(unittest.TestCase):
    def test_checkpoint_artifact_parses_with_published_hashes(self):
        self.assertEqual(MANIFEST.chunk_size, 4)
        self.assertEqual(MANIFEST.window_frames, 96)
        self.assertEqual(MANIFEST.t_list, (1.0, 0.9375, 0.8333333333333334, 0.625))
        self.assertEqual(MANIFEST.action_tokens_per_frame, 4)
        self.assertEqual(MANIFEST.max_action_dim, 64)
        self.assertEqual(MANIFEST.conditioning.embodiment_to_domain, {"camera_pose": 2})

    def test_tampered_contract_fails_hash_verification(self):
        """A stale or hand-edited normalizer/layout must not load: the published
        digests cover exactly the payload that changes model output."""
        tampered_scale = _artifact()
        embodiment = tampered_scale["conditioning"]["embodiments"]["camera_pose"]
        embodiment["normalizer"]["transform"]["scale"][3] = 0.5
        with self.assertRaises(ValueError):
            parse_cosmos_dreams_manifest(tampered_scale)

        tampered_layout = _artifact()
        embodiment = tampered_layout["conditioning"]["embodiments"]["camera_pose"]
        embodiment["layout"]["fields"][0]["unit"] = "millimeter"
        with self.assertRaises(ValueError):
            parse_cosmos_dreams_manifest(tampered_layout)

    def test_rejects_non_causal_or_incomplete_artifacts(self):
        for mutate in (
            lambda a: a.__setitem__("attention_mode", "full"),
            lambda a: a.__setitem__("video_temporal_causal", False),
            lambda a: a["fixed_step_sampler_config"].__setitem__("sample_type", "ode"),
            lambda a: a["fixed_step_sampler_config"].__setitem__(
                "t_list", [1.0, 0.5, 0.7]
            ),
            lambda a: a.pop("window_frames"),
            lambda a: a.__setitem__("unexpected_field", 1),
            lambda a: a["conditioning"].__setitem__("action_tokens_per_frame", 2),
        ):
            artifact = _artifact()
            mutate(artifact)
            with self.subTest(artifact=artifact):
                with self.assertRaises(ValueError):
                    parse_cosmos_dreams_manifest(artifact)

    def test_load_requires_artifact_block(self):
        with self.assertRaises(ValueError):
            load_cosmos_dreams_manifest({"hidden_size": 4096})

    def test_load_reads_the_exporter_envelope_only(self):
        # One envelope serves Sim-Bimanual and Sim-Transfer exports; the legacy
        # ``cosmos_dreams`` block and unnamed blocks are rejected with a re-export hint.
        manifest = load_cosmos_dreams_manifest(
            {"hidden_size": 4096, "cosmos3_nano_sim_bimanual": _artifact()}
        )
        self.assertEqual(manifest.checkpoint_iteration, 2000)
        with self.assertRaisesRegex(ValueError, "no longer supported"):
            load_cosmos_dreams_manifest({"cosmos_dreams": _artifact()})
        with self.assertRaisesRegex(ValueError, "cosmos3_nano_sim_bimanual"):
            load_cosmos_dreams_manifest({"cosmos3_nano_sim_x": _artifact()})

    def test_pre_normalized_rows_skip_the_affine_but_keep_checks(self):
        manifest = parse_cosmos_dreams_manifest(_two_embodiment_artifact())
        contract = manifest.conditioning.embodiments["agibotworld"]
        rows = (torch.arange(4 * 29, dtype=torch.float32).view(4, 29) / 50.0).tolist()
        common = dict(manifest=manifest, embodiment="agibotworld", target_frame=2)
        raw, domains = prepare_action_rows(rows, pre_normalized=False, **common)
        pre, _ = prepare_action_rows(rows, pre_normalized=True, **common)
        self.assertIsNone(domains)
        self.assertEqual(tuple(raw.shape), (4, 64))
        self.assertEqual(tuple(pre.shape), (4, 64))
        torch.testing.assert_close(pre[:, :29], torch.tensor(rows))
        torch.testing.assert_close(
            raw[:, :29],
            normalize_action_rows(torch.tensor(rows), contract.normalizer.transform),
        )
        self.assertEqual(pre[:, 29:].abs().sum().item(), 0.0)
        with self.assertRaises(ValueError):
            prepare_action_rows(
                (torch.arange(4 * 9, dtype=torch.float32).view(4, 9)).tolist(),
                pre_normalized=True,
                **common,
            )
        with self.assertRaises(ValueError):
            prepare_action_rows(rows[:2], pre_normalized=True, **common)
        with self.assertRaisesRegex(ValueError, "unified"):
            prepare_action_rows(
                rows,
                pre_normalized=True,
                domain_names=[
                    "agibotworld",
                    "camera_pose",
                    "agibotworld",
                    "agibotworld",
                ],
                **common,
            )

    def test_two_embodiment_contract_resolves_and_normalizes(self):
        manifest = parse_cosmos_dreams_manifest(_two_embodiment_artifact())
        contract = manifest.conditioning
        self.assertEqual(
            contract.embodiment_to_domain, {"agibotworld": 15, "camera_pose": 2}
        )
        self.assertEqual(contract.resolve_embodiment(None, None), "agibotworld")
        self.assertEqual(contract.resolve_embodiment(None, 15), "agibotworld")
        self.assertEqual(contract.resolve_embodiment(None, 2), "camera_pose")
        self.assertEqual(
            contract.resolve_embodiment("camera_pose", None), "camera_pose"
        )
        with self.assertRaises(ValueError):
            contract.resolve_embodiment("agibotworld", 2)
        agibot = contract.embodiments["agibotworld"]
        rows = torch.arange(2 * 29, dtype=torch.float32).view(2, 29) / 100.0
        normalized = normalize_action_rows(rows, agibot.normalizer.transform)
        expected = (
            rows - torch.tensor(agibot.normalizer.transform.offset)
        ) / torch.tensor(agibot.normalizer.transform.scale)
        torch.testing.assert_close(normalized, expected)
        self.assertEqual(pad_action_rows(normalized, 64).shape, (2, 64))
        with self.assertRaises(ValueError):
            normalize_action_rows(rows[:, :9], agibot.normalizer.transform)

    def test_resolve_embodiment_by_name_or_domain(self):
        contract = MANIFEST.conditioning
        self.assertEqual(contract.resolve_embodiment(None, None), "camera_pose")
        self.assertEqual(contract.resolve_embodiment(None, 2), "camera_pose")
        self.assertEqual(contract.resolve_embodiment("Camera_Pose", 2), "camera_pose")
        with self.assertRaises(ValueError):
            contract.resolve_embodiment(None, 15)
        with self.assertRaises(ValueError):
            contract.resolve_embodiment("camera_pose", 15)
        with self.assertRaises(ValueError):
            contract.resolve_embodiment("agibotworld", None)


class TestCosmosDreamsActions(unittest.TestCase):
    def test_pose_scale_normalizer_scales_translation_only(self):
        rows = torch.tensor([[0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
        normalized = normalize_action_rows(rows, CAMERA_TRANSFORM)
        torch.testing.assert_close(
            normalized,
            torch.tensor([[1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]),
            atol=1e-5,
            rtol=0,
        )
        padded = pad_action_rows(normalized, 64)
        self.assertEqual(tuple(padded.shape), (1, 64))
        self.assertEqual(padded[0, 9:].abs().sum().item(), 0.0)
        with self.assertRaises(ValueError):
            normalize_action_rows(torch.zeros(1, 29), CAMERA_TRANSFORM)

    def test_actions_for_frames_uses_global_row_layout(self):
        rows = (
            torch.arange(16, dtype=torch.float32)
            .view(16, 1)
            .expand(16, 64)
            .contiguous()
        )
        block, null_indexes = actions_for_frames(
            rows,
            frame_start=1,
            frame_end=5,
            action_tokens_per_frame=4,
            model_action_dim=64,
        )
        self.assertEqual(tuple(block.shape), (1, 16, 64))
        torch.testing.assert_close(
            block[0, :, 0], torch.arange(16, dtype=torch.float32)
        )
        self.assertEqual(null_indexes, ())

        block, null_indexes = actions_for_frames(
            rows,
            frame_start=0,
            frame_end=1,
            action_tokens_per_frame=4,
            model_action_dim=64,
        )
        self.assertEqual(block.abs().sum().item(), 0.0)
        self.assertEqual(null_indexes, (0,))

        with self.assertRaises(ValueError):
            actions_for_frames(
                rows,
                frame_start=5,
                frame_end=9,
                action_tokens_per_frame=4,
                model_action_dim=64,
            )

        block, null_indexes = actions_for_frames(
            None,
            frame_start=5,
            frame_end=9,
            action_tokens_per_frame=4,
            model_action_dim=64,
        )
        self.assertEqual(tuple(block.shape), (1, 16, 64))
        self.assertEqual(null_indexes, (0, 1, 2, 3))

    def test_load_action_rows_accepts_json_and_files(self):
        rows = [[0.0] * 9 for _ in range(4)]
        self.assertEqual(tuple(load_action_rows(json.dumps(rows)).shape), (4, 9))
        self.assertEqual(tuple(load_action_rows([rows]).shape), (4, 9))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "actions.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(rows, handle)
            self.assertEqual(tuple(load_action_rows(path).shape), (4, 9))
        with self.assertRaises(ValueError):
            load_action_rows([1.0, 2.0])


class TestCosmosDreamsChunking(unittest.TestCase):
    def test_chunk_ranges_follow_training_partition(self):
        self.assertEqual(list(iter_ar_chunk_ranges(0, 9, 4)), [(0, 1), (1, 5), (5, 9)])
        self.assertEqual(list(iter_ar_chunk_ranges(1, 7, 4)), [(1, 5), (5, 7)])
        self.assertEqual(list(iter_ar_chunk_ranges(0, 1, 4)), [(0, 1)])
        self.assertEqual(list(iter_ar_chunk_ranges(3, 3, 4)), [])

    def test_clean_commit_skips_globally_final_frame(self):
        self.assertEqual(
            list(iter_clean_commit_frames(5, 9, target_frame=9)),
            [(0, 5), (1, 6), (2, 7)],
        )
        self.assertEqual(
            list(iter_clean_commit_frames(1, 5, target_frame=9)),
            [(0, 1), (1, 2), (2, 3), (3, 4)],
        )
        self.assertEqual(list(iter_clean_commit_frames(0, 1, target_frame=1)), [])

    def test_latent_frame_count_and_geometry(self):
        self.assertEqual(latent_frame_count(81, 4), 21)
        self.assertEqual(latent_frame_count(17, 4), 5)
        geometry = resolve_geometry(
            height=720, width=1280, manifest=MANIFEST, max_pixels=921_600
        )
        self.assertEqual((geometry.latent_height, geometry.latent_width), (45, 80))
        self.assertEqual((geometry.grid_height, geometry.grid_width), (23, 40))
        self.assertEqual(geometry.tokens_per_frame(4), 924)
        with self.assertRaises(ValueError):
            resolve_geometry(
                height=736, width=1280, manifest=MANIFEST, max_pixels=921_600
            )
        with self.assertRaises(ValueError):
            resolve_geometry(
                height=480, width=1280, manifest=MANIFEST, max_pixels=921_600
            )

    def test_crop_geometry_to_content_drops_padded_latents(self):
        canvas = resolve_geometry(
            height=480, width=832, manifest=MANIFEST, max_pixels=921_600
        )
        # 1596x980 fitted to 832x480 keeps 782 content columns -> 48 latent columns.
        cropped = crop_geometry_to_content(
            canvas, content_size=(480, 782), manifest=MANIFEST
        )
        self.assertEqual((cropped.height, cropped.width), (480, 768))
        self.assertEqual((cropped.latent_height, cropped.latent_width), (30, 48))
        self.assertEqual((cropped.grid_height, cropped.grid_width), (15, 24))
        # Odd latent sizes stay odd; the transformer pads them to the patch grid.
        odd = crop_geometry_to_content(
            canvas, content_size=(470, 775), manifest=MANIFEST
        )
        self.assertEqual((odd.latent_height, odd.latent_width), (29, 48))
        self.assertEqual((odd.grid_height, odd.grid_width), (15, 24))
        self.assertEqual((odd.height, odd.width), (464, 768))
        self.assertEqual(
            crop_geometry_to_content(
                canvas, content_size=(480, 832), manifest=MANIFEST
            ),
            canvas,
        )
        with self.assertRaises(ValueError):
            crop_geometry_to_content(canvas, content_size=(480, 848), manifest=MANIFEST)
        with self.assertRaises(ValueError):
            crop_geometry_to_content(canvas, content_size=(0, 832), manifest=MANIFEST)


class TestCosmosDreamsPositionIds(unittest.TestCase):
    OFFSET = 10 + 15000

    def _ids(self, **overrides):
        kwargs = dict(
            frame_start=1,
            num_frames=4,
            grid_h=2,
            grid_w=3,
            text_length=10,
            temporal_modality_margin=15000,
            fps=24.0,
            base_fps=24.0,
            temporal_compression_factor=4,
            action_tokens_per_frame=4,
            null_action_frames=(),
            device=torch.device("cpu"),
        )
        kwargs.update(overrides)
        ids = build_cosmos_dreams_position_ids(**kwargs)
        tokens_per_frame = (
            kwargs["action_tokens_per_frame"] + kwargs["grid_h"] * kwargs["grid_w"]
        )
        return ids.view(3, kwargs["num_frames"], tokens_per_frame)

    def test_action_tokens_trail_their_frame_by_quarter_steps(self):
        ids = self._ids()
        for local, frame in enumerate(range(1, 5)):
            expected_action_t = (
                self.OFFSET + frame + torch.tensor([-0.75, -0.5, -0.25, 0.0])
            )
            torch.testing.assert_close(ids[0, local, :4], expected_action_t)
            torch.testing.assert_close(
                ids[0, local, 4:], torch.full((6,), float(self.OFFSET + frame))
            )
            torch.testing.assert_close(
                ids[1, local, 4:], torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
            )
            torch.testing.assert_close(
                ids[2, local, 4:], torch.tensor([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
            )
            self.assertEqual(ids[1:, local, :4].abs().sum().item(), 0.0)

    def test_null_first_frame_colocates_actions_with_vision(self):
        ids = self._ids(frame_start=0, null_action_frames=(0,))
        torch.testing.assert_close(ids[0, 0, :4], torch.full((4,), float(self.OFFSET)))
        # Later frames keep the real-action ids even when they are null too.
        torch.testing.assert_close(
            self._ids(frame_start=0, null_action_frames=(0, 1))[0, 1, :4],
            self.OFFSET + 1 + torch.tensor([-0.75, -0.5, -0.25, 0.0]),
        )

    def test_single_frame_commit_keeps_fps_modulation(self):
        """A one-frame clean commit at fps != base_fps must use the same scaled
        time as the frame had inside its denoised chunk."""
        ids = self._ids(frame_start=5, num_frames=1, fps=15.0)
        torch.testing.assert_close(ids[0, 0, 4:], torch.full((6,), self.OFFSET + 8.0))
        torch.testing.assert_close(
            ids[0, 0, :4], self.OFFSET + torch.tensor([6.8, 7.2, 7.6, 8.0])
        )

    def test_interleave_split_roundtrip_and_null_positions(self):
        action = torch.randn(1, 3, 4, 8)
        vision = torch.randn(1, 3, 6, 8)
        packed = interleave_action_vision_tokens(action, vision)
        self.assertEqual(tuple(packed.shape), (1, 30, 8))
        unpacked_action, unpacked_vision = split_interleaved_action_vision_tokens(
            packed, num_frames=3, action_tokens_per_frame=4, vision_tokens_per_frame=6
        )
        torch.testing.assert_close(unpacked_action, action)
        torch.testing.assert_close(unpacked_vision, vision)
        self.assertEqual(
            null_action_token_slices(
                (0, 2), num_frames=3, tokens_per_frame=10, action_tokens_per_frame=4
            ),
            [slice(0, 4), slice(20, 24)],
        )
        with self.assertRaises(ValueError):
            null_action_token_slices(
                (3,), num_frames=3, tokens_per_frame=10, action_tokens_per_frame=4
            )

    def test_null_action_slots_zeroed_without_uploads(self):
        attention = SimpleNamespace(
            local_num_attention_heads=1,
            local_num_key_value_heads=1,
            head_dim=2,
            to_qkv=lambda hidden: (torch.cat([hidden, hidden, hidden + 1], -1), None),
            norm_q=None,
            norm_k=None,
            attn=lambda q, k, v: q,
            to_out=lambda out: (out, None),
        )
        hidden = torch.randn(1, 20, 2)
        slices = null_action_token_slices(
            (0, 1), num_frames=2, tokens_per_frame=10, action_tokens_per_frame=4
        )
        with (
            mock.patch.object(
                cosmos_dreams, "_apply_qwen3_qk_norm_rope", lambda q, k, *_: (q, k)
            ),
            RecordOps() as ops,
        ):
            _, _, v = cosmos_dreams._joint_attention(
                attention,
                hidden,
                text_kv=(torch.zeros(1, 0, 1, 2), torch.zeros(1, 0, 1, 2)),
                history_kv=None,
                cos_sin_cache=None,
                rope_positions=None,
                null_token_slices=slices,
            )
        self.assertEqual(ops.uploads(), [])
        expected = (hidden + 1).view(1, 20, 1, 2).clone()
        expected[:, [0, 1, 2, 3, 10, 11, 12, 13]] = 0.0
        torch.testing.assert_close(v, expected, rtol=0, atol=0)


class TestCosmosDreamsSdeSeeding(unittest.TestCase):
    def test_step_seed_mixes_seed_chunk_and_step_like_the_reference(self):
        device = torch.device("cpu")
        g = sde_step_generator(seed=42, frame_start=5, step_index=2, device=device)
        self.assertEqual(g.initial_seed(), 42 + 5 * 1_000_003 + 3 * 9_176)
        # Step 0 of frame 0 must not reuse the initial chunk noise seed (``seed``).
        first = sde_step_generator(seed=42, frame_start=0, step_index=0, device=device)
        self.assertNotEqual(first.initial_seed(), 42)
        # Distinct (chunk, step) pairs never collide for the four-step schedule.
        seeds = {
            sde_step_generator(
                seed=0, frame_start=f, step_index=k, device=device
            ).initial_seed()
            for f in range(0, 200)
            for k in range(4)
        }
        self.assertEqual(len(seeds), 800)


class TestCosmosDreamsFixedStepSde(CustomTestCase):
    @staticmethod
    def _denoise(scheduler, sigmas):
        def transformer(latents, timestep, **kwargs):
            return SimpleNamespace(video=latents * (timestep / 1000))

        return run_fixed_step_sde(
            transformer,
            scheduler,
            torch.ones(1, 2, 2, 2),
            t_list=sigmas,
            seed=42,
            frame_start=5,
            dtype=torch.float32,
        )

    def test_fixed_schedules_avoid_host_reads_without_changing_latents(self):
        scheduler = FlowMatchEulerDiscreteScheduler(stochastic_sampling=True)
        for sigmas in (MANIFEST.t_list, MANIFEST.t_list[::2]):
            with self.subTest(sigmas=sigmas):
                with mock.patch.object(scheduler, "set_begin_index"):
                    expected = self._denoise(scheduler, sigmas)
                with forbid_host_syncs():
                    actual = self._denoise(scheduler, sigmas)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_duplicate_first_timestep_keeps_legacy_index_selection(self):
        scheduler = FlowMatchEulerDiscreteScheduler(stochastic_sampling=True)
        self._denoise(scheduler, MANIFEST.t_list)
        # Distinct sigmas round to the same timestep, which requires the
        # scheduler's legacy second-match rule.
        with (
            self.assertRaisesRegex(AssertionError, "aten.nonzero"),
            forbid_host_syncs(),
        ):
            self._denoise(scheduler, (1.0, 1.0 - 1e-9, 0.625))
        self.assertIsNone(scheduler.begin_index)


class TestCosmosDreamsKVHistory(unittest.TestCase):
    @staticmethod
    def _frame_kv(frame: int, layers: int = 2, tokens_per_frame: int = 2):
        value = torch.full((1, tokens_per_frame, 1, 1), float(frame))
        return [(value.clone(), value.clone()) for _ in range(layers)]

    def _rollout(self, *, sink_frames: int, window_frames: int, frames: int = 5):
        history = None
        for frame in range(frames):
            history = append_kv_history(
                history,
                self._frame_kv(frame),
                tokens_per_frame=2,
                sink_frames=sink_frames,
                window_frames=window_frames,
            )
        return history

    def test_window_keeps_latest_frames(self):
        history = self._rollout(sink_frames=0, window_frames=3)
        self.assertEqual(len(history), 2)
        for key, value in history:
            torch.testing.assert_close(
                key[0, :, 0, 0], torch.tensor([2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
            )
            torch.testing.assert_close(key, value)

    def test_sink_frames_survive_the_window(self):
        history = self._rollout(sink_frames=1, window_frames=3)
        torch.testing.assert_close(
            history[0][0][0, :, 0, 0],
            torch.tensor([0.0, 0.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]),
        )

    def test_layer_count_change_is_rejected(self):
        history = self._rollout(sink_frames=0, window_frames=3, frames=1)
        with self.assertRaises(ValueError):
            append_kv_history(
                history,
                self._frame_kv(1, layers=3),
                tokens_per_frame=2,
                sink_frames=0,
                window_frames=3,
            )


class TestCosmosDreamsKVBuffer(CustomTestCase):
    @staticmethod
    def _stage(cache, current):
        views = []
        for layer, (key, value) in enumerate(current):
            all_k, all_v = cache.attention_buffer(layer, key.shape[1])
            all_k[:, -key.shape[1] :].copy_(key)
            all_v[:, -value.shape[1] :].copy_(value)
            views.append((all_k, all_v))
        return views

    def test_noise_is_not_committed_and_compaction_preserves_joint_attention(self):
        """Persistent suffix writes must preserve sink/recent history through
        eviction. Denoise chunks may span two frames, but clean commits contain
        one frame. Shared scratch must not leak another layer's K/V.
        """
        generator = torch.Generator().manual_seed(42)
        for sinks, window in [(0, 1), (1, 3), (8, 55)]:
            with self.subTest(sinks=sinks, window=window):

                def pairs(count):
                    return [
                        tuple(
                            torch.randn(1, count, 2, 4, generator=generator)
                            for _ in range(2)
                        )
                        for _ in range(2)
                    ]

                text = pairs(7)
                cache = CosmosDreamsKVCache(
                    text,
                    tokens_per_frame=2,
                    sink_frames=sinks,
                    window_frames=window,
                    max_current_frames=2,
                )
                history = None
                for _ in range(sinks + window + 3):
                    for _ in range(4):
                        self._stage(cache, pairs(4))
                        if history is not None:
                            for actual, expected in zip(cache, history):
                                for a, b in zip(actual, expected):
                                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                    current = pairs(2)
                    actual_kv = self._stage(cache, current)
                    for layer, actual in enumerate(actual_kv):
                        expected = tuple(
                            torch.cat(
                                [text[layer][kind]]
                                + ([] if history is None else [history[layer][kind]])
                                + [current[layer][kind]],
                                dim=1,
                            )
                            for kind in range(2)
                        )
                        q = torch.randn(1, 2, 4, 4, generator=generator)

                        def attend(kv):
                            return torch.nn.functional.scaled_dot_product_attention(
                                q.transpose(1, 2),
                                kv[0].transpose(1, 2),
                                kv[1].transpose(1, 2),
                                enable_gqa=True,
                            )

                        torch.testing.assert_close(
                            attend(actual), attend(expected), rtol=0, atol=0
                        )
                    history = append_kv_history(
                        history,
                        current,
                        tokens_per_frame=2,
                        sink_frames=sinks,
                        window_frames=window,
                    )
                    updated = append_kv_history(
                        cache,
                        current,
                        tokens_per_frame=2,
                        sink_frames=sinks,
                        window_frames=window,
                    )
                    self.assertIs(updated, cache)
                    for actual, expected in zip(cache, history):
                        for a, b in zip(actual, expected):
                            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_full_history_retains_every_frame_without_compaction(self):
        """Full history must grow in-place through its request capacity without
        evicting frames or allocating sliding-compaction resources.
        """
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                text = [(torch.ones(1, 3, 2, 4, device=device),) * 2] * 2
                cache = CosmosDreamsKVCache(
                    text,
                    tokens_per_frame=2,
                    sink_frames=0,
                    window_frames=9,
                    max_current_frames=2,
                    max_history_frames=8,
                )
                pointers = [buffer.data_ptr() for buffer in cache._buffers]
                self.assertEqual(cache._scratch.numel(), 0)
                self.assertIsNone(cache._stream)
                self.assertEqual(cache._ready, [])
                history = None
                with cache:
                    for frame in range(8):
                        current = [
                            tuple(
                                torch.full(
                                    (1, 2, 2, 4),
                                    float(frame + layer * 10 + kind),
                                    device=device,
                                )
                                for kind in range(2)
                            )
                            for layer in range(2)
                        ]
                        self._stage(cache, current)
                        cache.commit(2)
                        history = append_kv_history(
                            history,
                            current,
                            tokens_per_frame=2,
                            sink_frames=0,
                            window_frames=None,
                        )
                        for actual, expected in zip(cache, history):
                            for a, b in zip(actual, expected):
                                torch.testing.assert_close(a, b, rtol=0, atol=0)
                    self.assertEqual(cache.history_tokens, 16)
                    self.assertEqual(
                        [buffer.data_ptr() for buffer in cache._buffers], pointers
                    )
                    self._stage(cache, current)
                    with self.assertRaisesRegex(
                        ValueError, "history capacity exceeded"
                    ):
                        cache.commit(2)
                    self.assertEqual(cache.history_tokens, 16)

    def test_full_history_rejects_requests_beyond_configured_limit(self):
        stage = object.__new__(CosmosDreamsRolloutStage)
        stage.profile = SimpleNamespace(history_mode="full", window_frames=2)
        batch = SimpleNamespace(extra={EXTRA_TARGET_LATENT_FRAMES: 3}, num_frames=9)
        with self.assertRaisesRegex(ValueError, "history_max_frames"):
            stage._rollout(batch)

    def test_frustum_requires_an_image_and_complete_archive(self):
        """The selected working set assumes the archive retains every past
        frame; sliding and image-free requests must fail before entering it.
        """
        stage = object.__new__(CosmosDreamsPrepareStage)
        batch = SimpleNamespace(
            sampling_params=SimpleNamespace(frustum_geometry={}), num_frames=9
        )
        for profile, has_image, message in (
            (None, True, "history_mode='full'"),
            (SimpleNamespace(history_mode="sliding"), True, "history_mode='full'"),
            (SimpleNamespace(history_mode="full"), False, "conditioning image"),
            (
                SimpleNamespace(history_mode="full", window_frames=1, sink_frames=0),
                True,
                "whole rollout",
            ),
        ):
            with self.subTest(profile=profile, has_image=has_image):
                stage.profile = profile
                with self.assertRaisesRegex(ValueError, message):
                    stage._frustum_selector(
                        batch, rows=None, target_frame=3, has_image=has_image
                    )
        batch.sampling_params.frustum_geometry = None
        self.assertIsNone(
            stage._frustum_selector(batch, rows=None, target_frame=3, has_image=False)
        )

    def test_clean_forward_commits_resident_suffix_instead_of_noise(self):
        cache = CosmosDreamsKVCache(
            [(torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1))],
            tokens_per_frame=1,
            sink_frames=0,
            window_frames=2,
            max_current_frames=2,
        )
        self._stage(
            cache, [(torch.full((1, 1, 1, 1), -1.0), torch.full((1, 1, 1, 1), -2.0))]
        )
        clean = [(torch.ones(1, 1, 1, 1), torch.full((1, 1, 1, 1), 2.0))]

        def transformer(latent, timestep, *, history_kv, **kwargs):
            views = self._stage(history_kv, clean)
            return SimpleNamespace(
                current_kv=[(k[:, -1:], v[:, -1:]) for k, v in views]
            )

        result = commit_clean_kv(
            transformer,
            torch.zeros(1, 1, 1, 1, 1),
            history=cache,
            dtype=torch.float32,
            tokens_per_frame=1,
            sink_frames=0,
            window_frames=2,
        )
        self.assertIs(result, cache)
        for actual, expected in zip(cache[0], clean[0]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "reserved capacity"):
            append_kv_history(
                cache,
                [(torch.zeros(1, 3, 1, 1),) * 2],
                tokens_per_frame=1,
                sink_frames=0,
                window_frames=2,
            )

    def test_requests_do_not_share_mutable_history_or_change_text(self):
        text = [(torch.ones(1, 3, 1, 2), torch.full((1, 3, 1, 2), 2.0))]
        options = dict(
            tokens_per_frame=1, sink_frames=1, window_frames=2, max_current_frames=2
        )
        first = CosmosDreamsKVCache(text, **options)
        clean = [(torch.full((1, 1, 1, 2), 3.0), torch.full((1, 1, 1, 2), 4.0))]
        self._stage(first, clean)
        first.commit(1)
        second = CosmosDreamsKVCache(text, **options)
        self.assertEqual(second[0][0].shape[1], 0)
        self._stage(
            second, [(torch.zeros_like(clean[0][0]), torch.zeros_like(clean[0][1]))]
        )
        for actual, expected in zip(first[0], clean[0]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            text[0][0], torch.ones_like(text[0][0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            text[0][1], torch.full_like(text[0][1], 2.0), rtol=0, atol=0
        )

    def test_frustum_reuses_selected_history_and_archives_only_clean_frames(self):
        """Selected history stays fixed through denoising, then each clean
        refresh sees the preceding clean frames. A frame absent from earlier
        working sets must still be retrievable from the complete archive.
        """
        generator = torch.Generator().manual_seed(42)

        def pairs(count):
            return [
                tuple(
                    torch.randn(1, count, 2, 4, generator=generator) for _ in range(2)
                )
                for _ in range(3)
            ]

        text = pairs(3)
        archive = CosmosDreamsKVCache(
            text,
            tokens_per_frame=2,
            sink_frames=0,
            window_frames=11,
            max_current_frames=2,
            max_history_frames=10,
        )
        working = CosmosDreamsKVCache(
            text,
            tokens_per_frame=2,
            sink_frames=0,
            window_frames=6,
            max_current_frames=2,
            max_history_frames=5,
        )
        buffers = [t.data_ptr() for t in archive._buffers + working._buffers]
        reference = None

        def assert_history(actual, expected):
            for actual_pair, expected_pair in zip(actual, expected, strict=True):
                for a, b in zip(actual_pair, expected_pair, strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

        def refresh(current, selected):
            nonlocal reference

            def transformer(latent, timestep, *, history_kv, **kwargs):
                assert_history(history_kv, selected)
                views = self._stage(history_kv, current)
                return SimpleNamespace(
                    current_kv=[(k[:, -2:], v[:, -2:]) for k, v in views]
                )

            result = commit_clean_kv(
                transformer,
                torch.zeros(1, 1, 1, 1, 1),
                history=working,
                archive=archive,
                dtype=torch.float32,
                tokens_per_frame=2,
                sink_frames=0,
                window_frames=None,
            )
            self.assertIs(result, working)
            reference = append_kv_history(
                reference,
                current,
                tokens_per_frame=2,
                sink_frames=0,
                window_frames=None,
            )
            assert_history(archive, reference)
            return [
                tuple(torch.cat([old, new], dim=1) for old, new in zip(a, b))
                for a, b in zip(selected, current)
            ]

        refresh(pairs(2), [tuple(t[:, :0] for t in pair) for pair in text])
        for ids, chunk_frames in [
            ([], 2),
            ([0, 2], 2),
            ([1, 3, 4], 2),
            ([], 1),
            ([0, 2, 7], 2),
        ]:
            with self.subTest(ids=ids, chunk_frames=chunk_frames):
                positions = torch.tensor(
                    [frame * 2 + token for frame in ids for token in range(2)],
                    dtype=torch.long,
                )
                selected = [
                    tuple(t.index_select(1, positions) for t in pair)
                    for pair in reference
                ]
                working.load_selected(archive, ids, tokens_per_frame=2)
                for _ in range(4):
                    noise = pairs(chunk_frames * 2)
                    actual = self._stage(working, noise)
                    expected = [
                        tuple(
                            torch.cat([t, h, c], dim=1)
                            for t, h, c in zip(text_pair, history_pair, current_pair)
                        )
                        for text_pair, history_pair, current_pair in zip(
                            text, selected, noise
                        )
                    ]
                    assert_history(actual, expected)
                    assert_history(archive, reference)
                for _ in range(chunk_frames):
                    selected = refresh(pairs(2), selected)
        self.assertEqual(
            buffers, [t.data_ptr() for t in archive._buffers + working._buffers]
        )
        for ids in ([2, 0], [0, 0], [-1], [10]):
            with self.subTest(invalid_ids=ids), self.assertRaises(ValueError):
                working.load_selected(archive, ids, tokens_per_frame=2)
        with self.assertRaisesRegex(ValueError, "selected history exceeds"):
            working.load_selected(archive, list(range(6)), tokens_per_frame=2)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA copy stream")
    def test_frustum_copy_orders_archive_writes_reads_and_working_set_reuse(self):
        """Delay both producer and copies so missing ready/reuse dependencies
        corrupt snapshots. Keep all comparisons off the host until completion.
        """

        def pairs(frame, device):
            return [
                tuple(
                    torch.full(
                        (1, 2, 2, 8), frame + layer * 100 + kind * 10, device=device
                    )
                    for kind in range(2)
                )
                for layer in range(3)
            ]

        text = pairs(0.0, "cuda")
        archive = CosmosDreamsKVCache(
            text,
            tokens_per_frame=2,
            sink_frames=0,
            window_frames=12,
            max_current_frames=2,
            max_history_frames=11,
        )
        working = CosmosDreamsKVCache(
            text,
            tokens_per_frame=2,
            sink_frames=0,
            window_frames=6,
            max_current_frames=2,
            max_history_frames=5,
        )
        original_copy = torch.Tensor.copy_
        selections = ([0, 2, 5], [1, 3], [], [0, 4, 5])

        def delayed_copy(dest, source, *args, **kwargs):
            if (
                dest.is_cuda
                and torch.cuda.current_stream(dest.device) == working._stream
            ):
                torch.cuda._sleep(5_000_000)
            return original_copy(dest, source, *args, **kwargs)

        snapshots = []
        with archive, working, mock.patch.object(torch.Tensor, "copy_", delayed_copy):
            for frame in range(1, 7):
                torch.cuda._sleep(1_000_000)
                self._stage(archive, pairs(float(frame), "cuda"))
                archive.commit(2)
            for ids in selections:
                working.load_selected(archive, ids, tokens_per_frame=2)
                for _ in range(4):
                    views = self._stage(working, pairs(-100.0, "cuda"))
                    # Observe the actual attention inputs, without adding a
                    # second ready wait through cache.__getitem__.
                    snapshots.append(
                        ([tuple(t.clone() for t in pair) for pair in views], ids)
                    )
                # The next copy must not overtake these preceding readers.
                torch.cuda._sleep(20_000_000)
                snapshots.append(
                    ([tuple(t.clone() for t in pair) for pair in views], ids)
                )
        for actual, ids in snapshots:
            expected = [
                tuple(
                    torch.cat(
                        [pairs(0.0, "cpu")[layer][kind]]
                        + [pairs(float(frame + 1), "cpu")[layer][kind] for frame in ids]
                        + [pairs(-100.0, "cpu")[layer][kind]],
                        dim=1,
                    )
                    for kind in range(2)
                )
                for layer in range(3)
            ]
            for actual_pair, expected_pair in zip(actual, expected):
                for a, b in zip(actual_pair, expected_pair):
                    torch.testing.assert_close(a.cpu(), b, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA compaction stream")
    def test_compaction_waits_for_clean_and_precedes_current_suffix_writes(self):
        """A delayed clean producer and delayed compaction copies must preserve
        history when the next denoise immediately overwrites the current suffix.
        Snapshots stay on the GPU until all iterations, so host checks cannot
        accidentally serialize the stream dependency being tested.
        """

        def pairs(value, count, device):
            return [
                tuple(
                    torch.full(
                        (1, count, 2, 8), value + layer * 10 + kind, device=device
                    )
                    for kind in range(2)
                )
                for layer in range(3)
            ]

        for sinks in (0, 1):
            with self.subTest(sinks=sinks):
                cache = CosmosDreamsKVCache(
                    pairs(0.0, 3, "cuda"),
                    tokens_per_frame=2,
                    sink_frames=sinks,
                    window_frames=2,
                    max_current_frames=2,
                )
                original_copy = torch.Tensor.copy_

                def delayed_copy(dest, source, *args, **kwargs):
                    if (
                        dest.is_cuda
                        and torch.cuda.current_stream(dest.device) == cache._stream
                    ):
                        torch.cuda._sleep(1_000_000)
                    return original_copy(dest, source, *args, **kwargs)

                def commit_frame(frame, reference):
                    torch.cuda._sleep(1_000_000)
                    self._stage(cache, pairs(float(frame), 2, "cuda"))
                    cache.commit(2)
                    return append_kv_history(
                        reference,
                        pairs(float(frame), 2, "cpu"),
                        tokens_per_frame=2,
                        sink_frames=sinks,
                        window_frames=2,
                    )

                reference, snapshots = None, []
                with (
                    cache,
                    mock.patch.object(torch.Tensor, "copy_", delayed_copy),
                ):
                    # Fill the sink and recent window without eviction.
                    for frame in range(1, sinks + 3):
                        reference = commit_frame(frame, reference)
                    # First eviction; the next clean forward must consume ready
                    # before it overwrites the resident suffix and records again.
                    reference = commit_frame(sinks + 3, reference)
                    reference = commit_frame(sinks + 4, reference)
                    # Reuse the events across another eviction, followed each
                    # time by four denoise writes. Checks stay on the GPU.
                    for frame in (sinks + 5, sinks + 6):
                        reference = commit_frame(frame, reference)
                        for _ in range(4):
                            self._stage(cache, pairs(-100.0, 4, "cuda"))
                        snapshots.append(
                            (
                                [tuple(t.clone() for t in cache[i]) for i in range(3)],
                                reference,
                            )
                        )
                torch.cuda.synchronize()
                for actual, expected in snapshots:
                    for actual_pair, expected_pair in zip(actual, expected):
                        for a, b in zip(actual_pair, expected_pair):
                            torch.testing.assert_close(a.cpu(), b, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA side stream")
    def test_exception_drains_side_stream_before_request_buffers_are_released(self):
        text = [(torch.zeros(1, 1, 1, 1, device="cuda"),) * 2]
        clean = [(torch.ones(1, 1, 1, 1, device="cuda"),) * 2]
        for gather in (False, True):
            with self.subTest(gather=gather):
                archive = CosmosDreamsKVCache(
                    text,
                    tokens_per_frame=1,
                    sink_frames=0,
                    window_frames=2 if gather else 1,
                    max_history_frames=1,
                    max_current_frames=1,
                )
                self._stage(archive, clean)
                archive.commit(1)
                cache = (
                    CosmosDreamsKVCache(
                        text,
                        tokens_per_frame=1,
                        sink_frames=0,
                        window_frames=2,
                        max_history_frames=1,
                        max_current_frames=1,
                    )
                    if gather
                    else archive
                )
                with self.assertRaisesRegex(RuntimeError, "request failed"):
                    with cache:
                        if gather:
                            cache.load_selected(archive, [0], tokens_per_frame=1)
                        else:
                            self._stage(cache, clean)
                            cache.commit(1)
                        with torch.cuda.stream(cache._stream):
                            torch.cuda._sleep(50_000_000)
                        raise RuntimeError("request failed")
                self.assertTrue(cache._stream.query())
                self.assertFalse(any(cache._pending))


class TestCosmosDreamsBatchedClean(CustomTestCase):
    def test_batched_history_matches_sequential_eviction(self):
        """Later layers must see frame-causal K/V, with eviction after each frame."""
        generator = torch.Generator().manual_seed(2026)

        def randn(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=generator)

        def attend(q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                enable_gqa=True,
            ).transpose(1, 2)

        weights = []
        for _ in range(3):
            qkv, output = randn(8, 16) * 0.2, randn(8, 8) * 0.2
            weights.append(
                SimpleNamespace(
                    local_num_attention_heads=2,
                    local_num_key_value_heads=1,
                    head_dim=4,
                    norm_q=None,
                    norm_k=None,
                    to_qkv=lambda x, w=qkv: (x @ w, None),
                    to_out=lambda x, w=output: (x @ w, None),
                    attn=attend,
                )
            )

        def transformer(
            latent, timestep, *, history_kv, text_kv, clean_frame_ranges, **kwargs
        ):
            # GEMM quality dispatch must see the request in both clean paths.
            self.assertIs(get_forward_context().forward_batch, context.forward_batch)
            hidden = latent.permute(0, 2, 3, 4, 1).flatten(1, 3)
            current_kv = []
            for layer, attention in enumerate(weights):
                buffer = (
                    history_kv.attention_buffer(layer, hidden.shape[1])
                    if isinstance(history_kv, CosmosDreamsKVCache)
                    else None
                )
                output, k, v = cosmos_dreams._joint_attention(
                    attention,
                    hidden,
                    text_kv=text_kv[layer],
                    history_kv=(
                        None
                        if buffer is not None or history_kv is None
                        else history_kv[layer]
                    ),
                    kv_buffer=buffer,
                    cos_sin_cache=None,
                    rope_positions=None,
                    null_token_slices=[],
                    clean_frame_ranges=clean_frame_ranges,
                )
                hidden = torch.tanh(hidden + output)
                current_kv.append((k, v))
            return SimpleNamespace(current_kv=current_kv)

        stage = object.__new__(CosmosDreamsRolloutStage)
        stage.transformer = transformer
        tokens = 3
        context = SimpleNamespace(
            forward_batch=SimpleNamespace(
                sampling_params=SimpleNamespace(quality="lossless")
            ),
            text_kv=[(randn(1, 2, 1, 4), randn(1, 2, 1, 4)) for _ in weights],
            tokens_per_frame=tokens,
            dtype=torch.float64,
            fps=30.0,
            domain_ids=torch.tensor([0]),
        )

        def seed_cache(initial, past, sink, window, capacity=None):
            cache = CosmosDreamsKVCache(
                context.text_kv,
                tokens_per_frame=tokens,
                sink_frames=sink,
                window_frames=window,
                max_current_frames=3,
                max_history_frames=capacity,
            )
            for frame in range(past):
                start = frame * tokens
                current = [
                    (key[:, start : start + tokens], value[:, start : start + tokens])
                    for key, value in initial
                ]
                TestCosmosDreamsKVBuffer._stage(cache, current)
                cache.commit(tokens)
            return cache

        # Compare the resident batch against sequential list-based refreshes.
        with mock.patch.object(
            cosmos_dreams, "_apply_qwen3_qk_norm_rope", lambda q, k, *args: (q, k)
        ):
            cases = []
            for sink, window in [(0, None), (0, 1), (1, 3), (2, 1)]:
                capacity = sink + window if window is not None else 5
                for past in sorted({1, max(1, capacity - 1), capacity}):
                    cases.extend((sink, window, past, f, None) for f in (1, 2, 3))
            # Frustum reads a fixed selection while committing to the full archive.
            # Cover empty, non-contiguous and complete selections, with archive
            # entries omitted from attention still preserved by the commit.
            cases.extend(
                (2, 20, 8, f, selected)
                for f in (1, 2, 3)
                for selected in ([], [0, 3, 7], list(range(8)))
            )
            for sink, window, past, frames, selected in cases:
                with self.subTest(
                    sink=sink,
                    window=window,
                    past=past,
                    frames=frames,
                    selected=selected,
                ):
                    stage.profile = SimpleNamespace(
                        sink_frames=sink, window_frames=window
                    )
                    initial = [
                        (
                            randn(1, past * tokens, 1, 4),
                            randn(1, past * tokens, 1, 4),
                        )
                        for _ in weights
                    ]
                    latent = randn(1, 8, frames, 1, tokens)
                    action = torch.zeros(1, frames, 1)
                    if selected is None:
                        sequential = initial
                    else:
                        positions = torch.tensor(
                            [
                                idx * tokens + offset
                                for idx in selected
                                for offset in range(tokens)
                            ],
                            dtype=torch.long,
                        )
                        sequential = [
                            (
                                key.index_select(1, positions),
                                value.index_select(1, positions),
                            )
                            for key, value in initial
                        ]
                    for frame in range(frames):
                        sequential = stage._commit_clean_chunk(
                            context,
                            sequential,
                            latent[:, :, frame : frame + 1],
                            frame_idx=past + frame,
                            action=action[:, frame : frame + 1],
                            null_indexes=(),
                        )
                    archive = None
                    if selected is not None:
                        archive = seed_cache(
                            initial, past, 0, past + frames + 1, past + frames
                        )
                        history = seed_cache(
                            [], 0, 0, len(selected) + frames + 1, len(selected) + frames
                        )
                        history.load_selected(
                            archive, selected, tokens_per_frame=tokens
                        )
                    elif window is None:
                        history = seed_cache(
                            initial, past, sink, past + frames + 1, past + frames
                        )
                    elif frames <= window:
                        history = seed_cache(initial, past, sink, window)
                    else:
                        # The rollout falls back to sequential commits for this
                        # window. Keep the original list-path batch coverage.
                        history = initial
                    committed = stage._commit_clean_chunk(
                        context,
                        history,
                        latent,
                        frame_idx=past,
                        action=action,
                        null_indexes=(),
                        archive=archive,
                    )
                    torch.testing.assert_close(
                        list(committed), sequential, rtol=1e-12, atol=1e-12
                    )
                    if archive is not None:
                        expected = [
                            (
                                torch.cat((old_k, new_k[:, -frames * tokens :]), dim=1),
                                torch.cat((old_v, new_v[:, -frames * tokens :]), dim=1),
                            )
                            for (old_k, old_v), (new_k, new_v) in zip(
                                initial, sequential
                            )
                        ]
                        torch.testing.assert_close(
                            list(archive), expected, rtol=1e-12, atol=1e-12
                        )


UNIFIED_FIELDS = [
    ("ego_pose", 0, 9),
    ("right_wrist_pose", 9, 9),
    ("right_fingertips", 18, 15),
    ("right_gripper_width_m", 33, 1),
    ("left_wrist_pose", 34, 9),
    ("left_fingertips", 43, 15),
    ("left_gripper_width_m", 58, 1),
]
UNIFIED_STATS_SHA = hashlib.sha256(
    json.dumps({"global": {"q01": [-1.0] * 59, "q99": [1.0] * 59}}).encode()
).hexdigest()


def _unified_artifact() -> dict:
    """A schema-5 (unified_v1) export: chunk 2, two-step sampler, unbounded history."""
    artifact = _artifact()
    artifact.update(
        checkpoint_id="simulation_sfdmd_bimanual_prod_64N_chunk2_v001@iter_000001000",
        checkpoint_iteration=1000,
        chunk_size=2,
        window_frames=None,
        sink_frames=0,
    )
    artifact["fixed_step_sampler_config"]["t_list"] = [1.0, 0.8333333333333334]
    conditioning = {
        "mode": "action",
        "schema_version": 5,
        "action_tokens_per_frame": 4,
        "model_action_dim": 64,
        "num_embodiment_domains": 32,
        "default_embodiment": "agibotworld",
        "embodiments": {
            "agibotworld": {"domain_id": 15, "input_action_dim": 59},
            "agibot_gear_gripper": {"domain_id": 15, "input_action_dim": 59},
            "camera_pose": {"domain_id": 2, "input_action_dim": 59},
            "hand_pose": {"domain_id": 3, "input_action_dim": 59},
        },
        "padding": {"stage": "after_normalization_and_validity_mask", "value": 0.0},
        "input_contract": {
            "action_space": "normalized_unified_v1",
            "action_dim": 59,
            "domain_routing": "scalar_or_per_action_row",
            "validity": "masked_to_zero_after_normalization_by_source",
            "runtime_normalization": False,
            "model_mode": "forward_dynamics",
        },
        "layout": {
            "id": "unified_v1",
            "pose_convention": "backward_chunk_anchored_16f",
            "rotation_representation": "rot6d_columns",
            "fields": [
                {"name": name, "offset": offset, "size": size}
                for name, offset, size in UNIFIED_FIELDS
            ],
        },
        "normalizer": {
            "method": "global_asinh_unified_v1",
            "runtime_application": False,
            "source": {
                "artifact_path": f"cosmos3_nano_sim_bimanual_action_sources/{UNIFIED_STATS_SHA}.json",
                "sha256": UNIFIED_STATS_SHA,
                "path": "projects/cosmos3/cosmos3/datasets/action/normalizers/global_asinh_v1.json",
                "repository_revision": "9368f59bb86ce27dbdc6110b327fe9a0ba154d2b",
                "pose_convention_authority": "resolved_canonical_lance_training_config",
            },
        },
        "training_config_excerpt": {
            "experiment": "simulation_sfdmd_bimanual_prod_64N_chunk2_v001",
            "loader": {"action_schema": "unified_v1", "format_prompt_as_json": False},
        },
        "contract_sha256": "0" * 64,
    }
    payload = {
        k: v for k, v in conditioning.items() if k not in ("mode", "contract_sha256")
    }
    conditioning["contract_sha256"] = canonical_sha256(payload)
    artifact["conditioning"] = conditioning
    return artifact


UNIFIED_MANIFEST = parse_cosmos_dreams_manifest(_unified_artifact())


def _write_unified_export(root: str) -> None:
    """Minimal export dir with the normalizer statistics the fixture names."""
    sources = os.path.join(root, "cosmos3_nano_sim_bimanual_action_sources")
    os.makedirs(sources, exist_ok=True)
    with open(os.path.join(sources, f"{UNIFIED_STATS_SHA}.json"), "w") as handle:
        handle.write(json.dumps({"global": {"q01": [-1.0] * 59, "q99": [1.0] * 59}}))


class TestCosmosDreamsUnifiedContract(unittest.TestCase):
    """Schema-5 exports: one normalized 59-D row layout, per-row domains,
    unbounded history and a two-step sampler must load and validate."""

    def test_unified_manifest_parses(self):
        manifest = UNIFIED_MANIFEST
        self.assertTrue(manifest.unified_actions)
        self.assertIsNone(manifest.window_frames)
        self.assertEqual(manifest.t_list, (1.0, 0.8333333333333334))
        self.assertEqual(manifest.action_input_dim("camera_pose"), 59)
        self.assertFalse(manifest.training_prompt_as_json)
        contract = manifest.action_contract
        self.assertEqual(contract.camera_domain_id, 2)
        self.assertEqual(contract.resolve_embodiment(None, None), "agibotworld")
        self.assertEqual(contract.resolve_embodiment(None, 15), "agibotworld")
        self.assertEqual(contract.resolve_embodiment("hand_pose", 3), "hand_pose")
        with self.assertRaises(ValueError):
            contract.resolve_embodiment("camera_pose", 15)
        # Two sigmas apply to every chunk; no step42 split remains to derive.
        profile = CosmosDreamsConfig().inference_profile(manifest)
        self.assertEqual(profile.frame_sigma_schedules, ((1.0, 0.8333333333333334),))
        self.assertEqual(profile.window_frames, 226)
        with self.assertRaisesRegex(ValueError, "window_frames=None"):
            resolve_inference_profile(
                manifest, history_mode="sliding", history_max_frames=901
            )

    def test_unified_contract_rejections(self):
        def broken(mutate):
            artifact = _unified_artifact()
            mutate(artifact)
            conditioning = artifact["conditioning"]
            payload = {
                k: v
                for k, v in conditioning.items()
                if k not in ("mode", "contract_sha256")
            }
            conditioning["contract_sha256"] = canonical_sha256(payload)
            return artifact

        cases = {
            "runtime normalization": lambda a: a["conditioning"]["normalizer"].update(
                runtime_application=True
            ),
            "other action space": lambda a: a["conditioning"]["input_contract"].update(
                action_space="raw"
            ),
            "framewise layout": lambda a: a["conditioning"]["layout"].update(
                pose_convention="backward_framewise"
            ),
            "layout gap": lambda a: a["conditioning"]["layout"]["fields"].pop(2),
            "narrow embodiment": lambda a: a["conditioning"]["embodiments"][
                "camera_pose"
            ].update(input_action_dim=9),
            "sinks without window": lambda a: a.update(sink_frames=1),
            "unknown schema": lambda a: a["conditioning"].update(schema_version=4),
        }
        for label, mutate in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                parse_cosmos_dreams_manifest(broken(mutate))
        tampered = _unified_artifact()
        tampered["conditioning"]["training_config_excerpt"]["experiment"] = "other"
        with self.assertRaisesRegex(ValueError, "contract_sha256"):
            parse_cosmos_dreams_manifest(tampered)

    def test_unified_rows_route_per_row_and_keep_camera_slots_clean(self):
        rows = torch.zeros(8, 59)
        rows[:, 3] = 1.0
        rows[:4, 12] = 1.0  # robot rows use wrist slots
        payload = {
            "action_space": "normalized_unified_v1",
            "action": rows.tolist(),
            "domain_names": ["agibotworld"] * 4 + ["camera_pose"] * 4,
        }
        padded, domains = prepare_action_rows(
            payload,
            manifest=UNIFIED_MANIFEST,
            embodiment="agibotworld",
            target_frame=3,
            pre_normalized=True,
        )
        self.assertEqual(tuple(padded.shape), (8, 64))
        self.assertEqual(domains.tolist(), [15] * 4 + [2] * 4)
        # Frame 0 borrows the first real row's domain; the robot chunk collapses to one id.
        self.assertEqual(
            domains_for_frames(
                domains,
                scalar_domain=15,
                frame_start=0,
                frame_end=1,
                action_tokens_per_frame=4,
            ).tolist(),
            [15],
        )
        mixed = domains_for_frames(
            domains,
            scalar_domain=15,
            frame_start=1,
            frame_end=3,
            action_tokens_per_frame=4,
        )
        self.assertEqual(tuple(mixed.shape), (1, 8))
        self.assertEqual(frame_domain_ids(mixed, 1, 4).tolist(), [[2, 2, 2, 2]])
        self.assertEqual(frame_domain_ids(torch.tensor([15]), 1, 4).tolist(), [15])
        # A single name or a uniform default-domain list means scalar routing.
        _, scalar = prepare_action_rows(
            dict(payload, domain_names=["agibotworld"]),
            manifest=UNIFIED_MANIFEST,
            embodiment="agibotworld",
            target_frame=3,
            pre_normalized=True,
        )
        self.assertIsNone(scalar)
        # Camera rows may not carry robot slots.
        with self.assertRaisesRegex(ValueError, "camera rows"):
            prepare_action_rows(
                dict(payload, domain_names=["camera_pose"] * 8),
                manifest=UNIFIED_MANIFEST,
                embodiment="agibotworld",
                target_frame=3,
                pre_normalized=True,
            )
        with self.assertRaisesRegex(ValueError, "59 slots"):
            prepare_action_rows(
                torch.zeros(8, 29).tolist(),
                manifest=UNIFIED_MANIFEST,
                embodiment="agibotworld",
                target_frame=3,
                pre_normalized=True,
            )
        with self.assertRaisesRegex(ValueError, "action_space"):
            prepare_action_rows(
                dict(payload, action_space="raw"),
                manifest=UNIFIED_MANIFEST,
                embodiment="agibotworld",
                target_frame=3,
                pre_normalized=True,
            )

    def test_per_token_projection_matches_scalar_routing(self):
        from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
            DomainAwareLinear,
        )
        from sglang.multimodal_gen.runtime.models.dits.cosmos_dreams import (
            project_actions,
        )

        torch.manual_seed(0)
        projection = DomainAwareLinear(64, 16, 32)
        with torch.no_grad():
            projection.fc.weight.normal_()
            projection.bias.weight.normal_()
        tokens = torch.randn(1, 8, 64)
        scalar = project_actions(projection, tokens, torch.tensor([15]), hidden_size=16)
        same = project_actions(
            projection, tokens, torch.tensor([[15] * 8]), hidden_size=16
        )
        torch.testing.assert_close(scalar, same)
        mixed = project_actions(
            projection, tokens, torch.tensor([[15] * 4 + [2] * 4]), hidden_size=16
        )
        camera = project_actions(
            projection, tokens[:, 4:], torch.tensor([2]), hidden_size=16
        )
        torch.testing.assert_close(mixed[:, :4], scalar[:, :4])
        torch.testing.assert_close(mixed[:, 4:], camera)
        with self.assertRaises(ValueError):
            project_actions(projection, tokens, torch.tensor([15, 2]), hidden_size=16)

    def test_unified_normalizer_identity_rows(self):
        with tempfile.TemporaryDirectory() as root:
            _write_unified_export(root)
            normalizer = load_unified_normalizer(root, UNIFIED_MANIFEST.action_contract)
        self.assertEqual(normalizer.offset, (0.0,) * 59)
        self.assertEqual(normalizer.scale, (1.0,) * 59)
        # q01=-1, q99=1: y = asinh(x) / asinh(1), so the unit value maps to 1.
        self.assertAlmostEqual(normalizer.normalize([1.0] + [0.0] * 58)[0], 1.0)
        camera = normalizer.identity_row(
            UNIFIED_MANIFEST.action_contract.layout, embodiment="camera_pose"
        )
        self.assertEqual([i for i, v in enumerate(camera) if v], [3, 7])
        robot = normalizer.identity_row(
            UNIFIED_MANIFEST.action_contract.layout, embodiment="agibotworld"
        )
        self.assertEqual([i for i, v in enumerate(robot) if v], [3, 7, 12, 16, 37, 41])
        bad = _unified_artifact()
        with (
            tempfile.TemporaryDirectory() as root,
            self.assertRaisesRegex(ValueError, "sha256"),
        ):
            _write_unified_export(root)
            path = os.path.join(
                root,
                "cosmos3_nano_sim_bimanual_action_sources",
                f"{UNIFIED_STATS_SHA}.json",
            )
            with open(path, "a") as handle:
                handle.write(" ")
            load_unified_normalizer(
                root, parse_cosmos_dreams_manifest(bad).action_contract
            )

    def test_unified_normalizer_resolves_hub_ids_through_the_snapshot(self):
        # --model-path nvidia/Cosmos3-Nano-Sim-Bimanual: the statistics file lives in
        # the cached snapshot, not under the literal id.
        requested = []

        def fake_component_path(component: str) -> str:
            requested.append(component)
            return os.path.join(root, "cosmos3_nano_sim_bimanual_action_sources")

        with tempfile.TemporaryDirectory() as root:
            _write_unified_export(root)
            with mock.patch(
                "sglang.multimodal_gen.runtime.utils.hf_diffusers_utils."
                "prepare_diffusers_component_path_for_loading",
                side_effect=fake_component_path,
            ):
                normalizer = load_unified_normalizer(
                    "nvidia/Cosmos3-Nano-Sim-Bimanual",
                    UNIFIED_MANIFEST.action_contract,
                )
        self.assertEqual(
            requested,
            [
                "nvidia/Cosmos3-Nano-Sim-Bimanual/cosmos3_nano_sim_bimanual_action_sources"
            ],
        )
        self.assertEqual(normalizer.scale, (1.0,) * 59)

    def test_unified_request_defaults_follow_the_training_loader(self):
        config = CosmosDreamsConfig()
        config.unified_actions = True
        config.prompt_json_caption = False
        params = CosmosDreamsSamplingParams(prompt="x", num_frames=9)
        params._apply_checkpoint_defaults(config)
        self.assertTrue(params.actions_pre_normalized)
        self.assertFalse(params.format_prompt_as_json)
        explicit = CosmosDreamsSamplingParams(
            prompt="x", num_frames=9, format_prompt_as_json=True
        )
        explicit._explicit_fields = {"format_prompt_as_json"}
        explicit._apply_checkpoint_defaults(config)
        self.assertTrue(explicit.format_prompt_as_json)
        rejected = CosmosDreamsSamplingParams(prompt="x", num_frames=9)
        rejected._explicit_fields = {"action_normalization"}
        with self.assertRaisesRegex(ValueError, "normalized unified_v1"):
            rejected._apply_checkpoint_defaults(config)
        native = CosmosDreamsSamplingParams(prompt="x", num_frames=9)
        native._apply_checkpoint_defaults(CosmosDreamsConfig())
        self.assertFalse(native.actions_pre_normalized)
        self.assertTrue(native.format_prompt_as_json)


class TestCosmosDreamsRuntime(unittest.TestCase):
    def test_pre_encoded_video_keeps_action_prediction(self):
        stage = object.__new__(Cosmos3DecodingStage)
        batch = SimpleNamespace(
            action_latents=torch.tensor([[[1.0, 2.0, 3.0]]]),
            data_type=DataType.VIDEO,
            extra={
                "streamed_video_output_file_paths": ["video.mp4"],
                "raw_action_dim": 2,
            },
            sampling_params=SimpleNamespace(
                action_mode="forward_dynamics", action_stats_path=None
            ),
            metrics=None,
            rollout_trajectory_data=None,
        )
        with mock.patch.object(stage, "log_info"):
            result = stage.forward(batch, server_args=None)
        self.assertEqual(result.output_file_paths, ["video.mp4"])
        torch.testing.assert_close(result.action_pred, batch.action_latents[..., :2])
        self.assertEqual(result.action_mode, "forward_dynamics")

    def test_releasing_model_memory_drops_the_denoise_graph(self):
        from sglang.multimodal_gen.runtime.managers.memory_managers.memory_occupation_controller import (
            _release_device_state,
        )

        model = cosmos_dreams.CosmosDreamsTransformer.__new__(
            cosmos_dreams.CosmosDreamsTransformer
        )
        torch.nn.Module.__init__(model)
        runner = mock.Mock()
        model.denoise_runner = runner
        _release_device_state(model)
        _release_device_state(model)
        self.assertIsNone(model.denoise_runner)
        runner.reset.assert_called_once()

    def test_scalar_domain_tensor_is_reused_across_chunks(self):
        domains = torch.tensor([2], dtype=torch.long)
        context = _RolloutContext(
            text_kv=[],
            fps=24.0,
            domain_id=2,
            domain_ids=domains,
            tokens_per_frame=8,
            latent_channels=16,
            geometry=resolve_geometry(
                height=32, width=32, manifest=MANIFEST, max_pixels=1024
            ),
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        self.assertIs(context.chunk_domain_ids(0, 1, 4), domains)
        self.assertIs(context.chunk_domain_ids(1, 5, 4), domains)
        context.row_domain_ids = torch.tensor([2, 2, 2, 2, 3, 3, 3, 3])
        torch.testing.assert_close(
            context.chunk_domain_ids(1, 3, 4), context.row_domain_ids.unsqueeze(0)
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA decode stream")
    def test_overlap_and_serial_vae_inputs_match(self):
        from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
            VaeFastPathGate,
            register_vae_fast_path_gate,
        )

        class IdentityVAE(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.zeros(1, device="cuda", dtype=dtype)
                )
                self.config = SimpleNamespace(
                    latents_mean=[-0.7571, -0.7089], latents_std=[2.8184, 1.4541]
                )
                self.gate = VaeFastPathGate()
                register_vae_fast_path_gate(self, self.gate)
                self.seen_gates = []

            def reset_causal_decode_state(self):
                self.cached_latents = None

            def causal_decode(self, latents):
                self.seen_gates.append(self.gate.enabled)
                self.cached_latents = latents.square()
                return latents

        latents = torch.linspace(-3, 3, 128, device="cuda").reshape(1, 2, 4, 4, 4)
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                vae = IdentityVAE(dtype)
                stage = object.__new__(Cosmos3DecodingStage)
                stage.vae = vae
                stage._latents_mean = stage._latents_std = None
                expected = stage._denormalize_latents(latents)
                with self.assertRaisesRegex(RuntimeError, "injected rollout failure"):
                    with CausalDecodeQueue(
                        vae, device=torch.device("cuda"), quality="lossless"
                    ) as queue:
                        queue.submit(latents[:, :, :2])
                        raise RuntimeError("injected rollout failure")
                self.assertEqual(vae.seen_gates, [True])
                self.assertFalse(vae.gate.enabled)
                self.assertIsNone(vae.cached_latents)
                self.assertTrue(queue.stream.query())
                self.assertEqual(queue.outputs, [])
                for quality, enabled in (("lossless", True), ("exact", False)):
                    vae.seen_gates.clear()
                    with CausalDecodeQueue(
                        vae, device=torch.device("cuda"), quality=quality
                    ) as queue:
                        for chunk in latents.split(2, dim=2):
                            queue.submit(chunk)
                    self.assertEqual(vae.seen_gates, [enabled, enabled])
                    self.assertFalse(vae.gate.enabled)
                    self.assertIsNone(vae.cached_latents)
                    torch.testing.assert_close(
                        queue.finish(), expected.cpu(), rtol=0, atol=0
                    )

    def test_offloaded_vae_uses_serial_decode(self):
        with mock.patch.object(ServerArgs, "__post_init__", lambda self: None):
            args = ServerArgs(model_path="unused", pipeline_config=CosmosDreamsConfig())
        stage = object.__new__(CosmosDreamsRolloutStage)
        stage.server_args = args
        stage.overlap_vae_decode = True
        for mode in ("component-offload", "snapshot-offload", "layerwise-offload"):
            with self.subTest(mode=mode):
                args.component_residency = {"vae": mode}
                self.assertIsNone(stage._decode_queue(torch.device("cuda")))
                self.assertEqual(
                    [use.component_name for use in stage.component_uses(args)],
                    ["transformer"],
                )
        args.component_residency = {"vae": "resident"}
        self.assertEqual(
            [use.component_name for use in stage.component_uses(args)],
            ["transformer", "vae"],
        )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA decode stream")
class TestCosmosDreamsEncodedDecode(CustomTestCase):
    def test_enabled_nvenc_creates_causal_decode_encoder(self):
        """The NVENC flag must reach the Bimanual decode queue at runtime."""
        vae = torch.nn.Linear(1, 1, device="cuda")
        vae.config = SimpleNamespace(latents_mean=[0], latents_std=[1])
        vae.reset_causal_decode_state = lambda: None
        stage = object.__new__(CosmosDreamsRolloutStage)
        stage.vae = vae
        stage.overlap_vae_decode = True
        stage.server_args = SimpleNamespace(
            should_start_component_on_cpu=lambda _: False
        )
        batch = SimpleNamespace(fps=24, num_frames=1, output_compression=None)
        with (
            mock.patch.dict("os.environ", {"SGLANG_USE_NVENC": "1"}),
            mock.patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages."
                "model_specific_stages.cosmos3_simulation.dreams.streamed_video_output_path",
                return_value="/tmp/bimanual.mp4",
            ),
            mock.patch(
                "sglang.multimodal_gen.runtime.postprocess.nvenc_video_encoder."
                "supports_nvenc",
                return_value=True,
            ),
        ):
            with stage._decode_queue(torch.device("cuda"), batch) as queue:
                self.assertIsNotNone(queue.encoder)
                self.assertTrue(queue.encoder._use_nvenc)
        with (
            mock.patch.dict("os.environ", {"SGLANG_USE_NVENC": "1"}),
            mock.patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages."
                "model_specific_stages.cosmos3_simulation.dreams.streamed_video_output_path",
                return_value="/tmp/bimanual.mp4",
            ),
            mock.patch(
                "sglang.multimodal_gen.runtime.postprocess.nvenc_video_encoder."
                "supports_nvenc",
                return_value=False,
            ),
        ):
            with stage._decode_queue(torch.device("cuda"), batch) as queue:
                self.assertIsNone(queue.encoder)

    def test_encoder_sees_final_gpu_frames_and_keeps_cpu_fallback(self):
        class IdentityVAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1, device="cuda"))
                self.config = SimpleNamespace(
                    latents_mean=[0, 0, 0], latents_std=[1, 1, 1]
                )

            def reset_causal_decode_state(self):
                pass

            def causal_decode(self, latents):
                return latents.clamp(-1, 1)

        class Collector:
            def __init__(self):
                self.frames = []
                self.aborted = False

            def __call__(self, frames):
                self.frames.append(frames.clone())

            def abort(self):
                self.aborted = True

        vae = IdentityVAE()
        latents = torch.linspace(-1, 1, 96, device="cuda").reshape(1, 3, 2, 4, 4)
        collector = Collector()
        with CausalDecodeQueue(
            vae, device=torch.device("cuda"), encoder=collector
        ) as queue:
            for chunk in latents.split(1, dim=2):
                queue.submit(chunk)
        torch.testing.assert_close(
            torch.cat(collector.frames, dim=2).cpu(), queue.finish(), rtol=0, atol=0
        )
        self.assertFalse(collector.aborted)

        with self.assertRaisesRegex(RuntimeError, "injected failure"):
            with CausalDecodeQueue(
                vae, device=torch.device("cuda"), encoder=collector
            ) as queue:
                queue.submit(latents[:, :, :1])
                raise RuntimeError("injected failure")
        self.assertTrue(collector.aborted)
        self.assertEqual(queue.outputs, [])


class TestCosmosDreamsInferenceProfile(unittest.TestCase):
    """Per-chunk schedules and history length are deployment settings."""

    STEP42 = [[1.0, 0.9375, 0.8333333333333334, 0.625], [1.0, 0.8333333333333334]]

    def test_defaults_apply_the_step42_budget_with_full_history(self):
        profile = CosmosDreamsConfig().inference_profile(MANIFEST)
        t_list = tuple(MANIFEST.t_list)
        self.assertEqual(
            profile.frame_sigma_schedules, (t_list, (t_list[0], t_list[2]))
        )
        self.assertEqual(profile.sigmas_for_frame(0), t_list)
        for frame in (1, 7, 500):
            self.assertEqual(profile.sigmas_for_frame(frame), (1.0, 0.8333333333333334))
        # 901 pixel frames = 226 latent frames: a whole training clip fits.
        self.assertEqual(profile.history_mode, "full")
        self.assertEqual(profile.window_frames, 226)
        self.assertEqual(profile.sink_frames, MANIFEST.sink_frames)
        self.assertEqual(profile.max_steps, 4)

    def test_auto_follows_the_training_window(self):
        """auto slides over the artifact window only when the training config recorded
        one and the artifact agrees; explicit modes still override (frustum needs full)."""
        config = CosmosDreamsConfig()
        self.assertEqual(config.history_mode, "auto")
        # Exports without a recorded window keep whole-clip history, as before.
        profile = config.inference_profile(MANIFEST, trained_window=(None, 0))
        self.assertEqual((profile.history_mode, profile.window_frames), ("full", 226))
        window, sink = MANIFEST.window_frames, MANIFEST.sink_frames
        profile = config.inference_profile(MANIFEST, trained_window=(window, sink))
        self.assertEqual(
            (profile.history_mode, profile.cache_size, profile.sink_frames),
            ("sliding", window, sink),
        )
        with self.assertRaisesRegex(ValueError, "disagrees"):
            config.inference_profile(MANIFEST, trained_window=(window, sink + 1))
        # An artifact without a window cannot have trained with one.
        with self.assertRaisesRegex(ValueError, "disagrees"):
            config.inference_profile(UNIFIED_MANIFEST, trained_window=(64, 8))
        config.update_pipeline_config({"history_mode": "full"})
        profile = config.inference_profile(MANIFEST, trained_window=(window, sink))
        self.assertEqual(profile.history_mode, "full")

    def test_artifact_schedule_on_every_chunk_is_an_explicit_override(self):
        config = CosmosDreamsConfig()
        config.update_pipeline_config(
            {"frame_sigma_schedules": [list(MANIFEST.t_list)]}
        )
        profile = config.inference_profile(MANIFEST)
        for frame in (0, 1, 9):
            self.assertEqual(profile.sigmas_for_frame(frame), tuple(MANIFEST.t_list))
        self.assertEqual(profile.max_steps, 4)

    def test_per_frame_schedules_select_by_chunk_start(self):
        config = CosmosDreamsConfig()
        # The same shape a --pipeline-config-path JSON file takes.
        config.update_pipeline_config(
            {"frame_sigma_schedules": self.STEP42, "history_mode": "sliding"}
        )
        profile = config.inference_profile(MANIFEST)
        self.assertEqual(len(profile.sigmas_for_frame(0)), 4)
        for frame in (1, 2, 3, 225):
            self.assertEqual(profile.sigmas_for_frame(frame), (1.0, 0.8333333333333334))
        self.assertEqual(profile.max_steps, 4)
        # The artifact window is the reference cache size (sinks + recent + current).
        self.assertEqual(profile.cache_size, MANIFEST.window_frames)
        self.assertEqual(
            profile.window_frames, MANIFEST.window_frames - MANIFEST.sink_frames - 1
        )
        self.assertEqual(profile.history_mode, "sliding")
        with self.assertRaises(ValueError):
            profile.sigmas_for_frame(-1)

    def test_realtime_config_shares_the_profile_fields(self):
        config = CosmosDreamsRealtimeConfig()
        config.update_pipeline_config({"history_max_frames": 33})
        self.assertEqual(config.inference_profile(MANIFEST).window_frames, 9)

    def test_rejects_malformed_schedules_and_history_settings(self):
        bad_schedules = [
            [],
            [[]],
            [[0.9, 0.5]],
            [[1.0, 0.625, 0.625]],
            [[1.0, 1.5]],
            [[1.0, 0.0]],
            [[1.0, True]],
            [[1.0, 0.7]],
            [[1.0, 0.625, 0.9375]],
            "1.0, 0.5",
        ]
        for schedules in bad_schedules:
            with self.subTest(schedules=schedules), self.assertRaises(ValueError):
                resolve_inference_profile(
                    MANIFEST, frame_sigma_schedules=schedules, history_max_frames=901
                )
        with self.assertRaisesRegex(ValueError, "history_mode"):
            resolve_inference_profile(
                MANIFEST, history_mode="window", history_max_frames=901
            )
        for frames in (0, 1, 900, True, 5.0):
            with (
                self.subTest(frames=frames),
                self.assertRaisesRegex(ValueError, "history_max_frames"),
            ):
                resolve_inference_profile(MANIFEST, history_max_frames=frames)
        with self.assertRaisesRegex(ValueError, "not in the artifact"):
            resolve_inference_profile(
                MANIFEST, frame_sigma_schedules=[[1.0, 0.7]], history_max_frames=901
            )
        # Sliding mode ignores the cap entirely.
        profile = resolve_inference_profile(
            MANIFEST, history_mode="sliding", history_max_frames=900
        )
        self.assertEqual(profile.cache_size, MANIFEST.window_frames)

    def test_deploy_cache_override_follows_the_reference_arithmetic(self):
        """kv_cache_inference_size counts sinks, recent frames and the current frame,
        like imaginaire4's finite cache: 64/8 keeps 8 sinks + 55 recent frames."""
        config = CosmosDreamsConfig()
        config.update_pipeline_config(
            {
                "history_mode": "sliding",
                "kv_cache_inference_size": 64,
                "attention_sink_size": 8,
            }
        )
        profile = config.inference_profile(UNIFIED_MANIFEST)
        self.assertEqual(
            (profile.cache_size, profile.sink_frames, profile.window_frames),
            (64, 8, 55),
        )
        self.assertEqual(
            profile.describe(),
            "sliding history, 64-frame cache = 8 sinks + 55 recent + current",
        )
        # Sinks default to the artifact's when only the cache size is overridden.
        profile = resolve_inference_profile(
            UNIFIED_MANIFEST,
            history_mode="sliding",
            history_max_frames=901,
            kv_cache_inference_size=16,
        )
        self.assertEqual((profile.sink_frames, profile.window_frames), (0, 15))
        # The full-history default is untouched by the new fields.
        profile = CosmosDreamsConfig().inference_profile(UNIFIED_MANIFEST)
        self.assertEqual((profile.history_mode, profile.cache_size), ("full", None))
        self.assertEqual(profile.describe(), "full history of 226 latent frames")

    def test_deploy_cache_override_rejections(self):
        # The unified export declares no window: sliding needs the override.
        with self.assertRaisesRegex(ValueError, "kv_cache_inference_size"):
            resolve_inference_profile(
                UNIFIED_MANIFEST, history_mode="sliding", history_max_frames=901
            )
        # Full history keeps everything; a cache there would be silently ignored.
        with self.assertRaisesRegex(ValueError, "history_mode='sliding'"):
            resolve_inference_profile(
                UNIFIED_MANIFEST, history_max_frames=901, kv_cache_inference_size=64
            )
        bad = [
            dict(attention_sink_size=8),
            dict(kv_cache_inference_size=1),
            dict(kv_cache_inference_size=True),
            dict(kv_cache_inference_size=64, attention_sink_size=63),
            dict(kv_cache_inference_size=64, attention_sink_size=-1),
            dict(kv_cache_inference_size=64, attention_sink_size=2.0),
        ]
        for overrides in bad:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                resolve_inference_profile(
                    UNIFIED_MANIFEST,
                    history_mode="sliding",
                    history_max_frames=901,
                    **overrides,
                )

    def test_sliding_commits_keep_the_reference_frames(self):
        """After every commit the archive holds exactly the frames imaginaire4's
        finite cache would read for the next frame: sinks [0, S) + the last C-S-1."""
        cache_size, sinks, tokens = 12, 3, 2
        profile = resolve_inference_profile(
            UNIFIED_MANIFEST,
            history_mode="sliding",
            history_max_frames=901,
            kv_cache_inference_size=cache_size,
            attention_sink_size=sinks,
        )
        history = None
        for frame in range(40):
            block = torch.full((1, tokens, 1, 1), float(frame))
            history = append_kv_history(
                history,
                [(block, block)],
                tokens_per_frame=tokens,
                sink_frames=profile.sink_frames,
                window_frames=profile.window_frames,
            )
            kept = history[0][0][0, ::tokens, 0, 0].tolist()
            current = frame + 1
            rolling_start = max(sinks, current - (cache_size - sinks - 1))
            expected = list(range(min(sinks, current))) + list(
                range(rolling_start, current)
            )
            self.assertEqual(
                kept, [float(index) for index in expected], msg=f"frame {frame}"
            )


class TestCosmosDreamsRegistry(unittest.TestCase):
    def test_pipeline_and_transformer_are_discoverable(self):
        _discover_and_register_pipelines()
        self.assertIn("CosmosDreamsPipeline", _PIPELINE_REGISTRY)
        # The release export declares the model-card class name.
        self.assertTrue(
            issubclass(
                _PIPELINE_REGISTRY["Cosmos3NanoSimBimanualPipeline"],
                _PIPELINE_REGISTRY["CosmosDreamsPipeline"],
            )
        )
        self.assertIn("CosmosDreamsTransformer", ModelRegistry.get_supported_archs())

    def test_release_path_resolves_to_dreams_and_nano_stays_cosmos3(self):
        """The Dreams release name contains "Cosmos3-Nano"; the longer registered
        path must win the partial match without stealing plain Nano paths."""
        for model_path in (
            "nvidia/Cosmos3-Nano-Sim-Bimanual",
            "/models/Cosmos3-Nano-Sim-Bimanual",
        ):
            with self.subTest(model_path=model_path):
                config_info = _get_config_info(model_path)
                self.assertIs(config_info.pipeline_config_cls, CosmosDreamsConfig)
                self.assertIs(
                    config_info.sampling_param_cls, CosmosDreamsSamplingParams
                )
        config_info = _get_config_info("nvidia/Cosmos3-Nano")
        self.assertIs(config_info.pipeline_config_cls, Cosmos3Config)
        self.assertIs(config_info.sampling_param_cls, Cosmos3SamplingParams)

    def test_class_name_detector_matches_dreams_checkpoints(self):
        for class_name in ("CosmosDreamsPipeline", "Cosmos3NanoSimBimanualPipeline"):
            with mock.patch(
                "sglang.multimodal_gen.registry.maybe_download_model_index",
                return_value={"_class_name": class_name},
            ):
                config_info = _get_config_info("acme/renamed-interactive-ckpt")
            self.assertIs(config_info.pipeline_config_cls, CosmosDreamsConfig)

    def test_config_swaps_transformer_and_prompt_templates(self):
        config = CosmosDreamsConfig()
        self.assertEqual(config.transformer_class_override, "CosmosDreamsTransformer")
        self.assertFalse(config.use_duration_template)
        self.assertFalse(config.supports_action_endpoint())
        self.assertIsNone(Cosmos3Config().transformer_class_override)


class TestCosmosDreamsSamplingParams(unittest.TestCase):
    def test_rejects_unsupported_request_modes(self):
        for kwargs in (
            {"video_path": "clip.mp4"},
            {"control_path": "edge.mp4"},
            {"sound_duration": 1.0},
            {"action_mode": "policy"},
            {"num_frames": 1},
            {"image_path": ["a.png", "b.png"]},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    CosmosDreamsSamplingParams(prompt="drive forward", **kwargs)
        params = CosmosDreamsSamplingParams(
            prompt="drive forward", action_mode="forward_dynamics"
        )
        self.assertEqual(params.fps, 24)
        self.assertEqual(params.num_frames, 81)
        self.assertEqual(params.supported_resolutions[0], (832, 480))
        self.assertTrue(params.format_prompt_as_json)
        self.assertFalse(params.canvas_from_image)
        self.assertEqual(CosmosDreamsConfig().canvas_tier, "480")
        params._explicit_fields = {"guidance_scale"}
        self.assertTrue(params.is_explicit("guidance_scale"))
        self.assertFalse(CosmosDreamsSamplingParams().is_explicit("guidance_scale"))

    def test_frustum_geometry_accepts_json_text_and_rejects_other_shapes(self):
        """Multipart requests deliver frustum_geometry as text; it must become the dict
        the prepare stage reads, and anything but an object is rejected up front."""
        geometry = {
            "pose_source": "agibot_unified_v1_chunk16",
            "image_size": [640, 360],
        }
        params = CosmosDreamsSamplingParams(
            prompt="x", frustum_geometry=json.dumps(geometry)
        )
        self.assertEqual(params.frustum_geometry, geometry)
        self.assertIn(
            "frustum_geometry", CosmosDreamsSamplingParams.video_request_extra_fields()
        )
        self.assertIsNone(CosmosDreamsSamplingParams(prompt="x").frustum_geometry)
        for bad in ([1, 2], "[1, 2]", "not json"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CosmosDreamsSamplingParams(prompt="x", frustum_geometry=bad)

    def test_distilled_checkpoints_never_use_cfg_parallel(self):
        deployment = CosmosDreamsConfig().get_model_deployment_config()
        self.assertFalse(deployment.auto_enable_cfg_parallel)
        self.assertFalse(deployment.supports_cfg_parallel)
        self.assertIn("dit", deployment.keep_resident_components)
        # The launcher's auto-CFG heuristic reads the default params.
        self.assertEqual(CosmosDreamsSamplingParams().guidance_scale, 1.0)

    def test_frame_rounding_never_yields_a_single_frame(self):
        config = CosmosDreamsConfig()
        self.assertEqual([config.adjust_num_frames(n) for n in (1, 2, 4)], [5, 5, 5])
        self.assertEqual(
            [config.adjust_num_frames(n) for n in (5, 9, 61, 83)], [5, 9, 61, 81]
        )
        # The server warmup's residency ladder halves frames through this contract.
        server_args = SimpleNamespace(pipeline_config=config)
        self.assertEqual(_lighter_valid_num_frames(server_args, 17), 9)
        self.assertEqual(_lighter_valid_num_frames(server_args, 9), 5)
        self.assertEqual(_lighter_valid_num_frames(server_args, 5), 5)

    def test_sequence_parallel_layouts_are_rejected_with_a_hint(self):
        # `--num-gpus 2` alone resolves to sp_degree=2 in the launcher.
        for config in (CosmosDreamsConfig(), CosmosDreamsRealtimeConfig()):
            config.validate_server_args(SimpleNamespace(sp_degree=1, num_gpus=1))
            with self.assertRaisesRegex(ValueError, "--dp-size"):
                config.validate_server_args(SimpleNamespace(sp_degree=2, num_gpus=2))


class TestCosmosDreamsPromptAndCanvas(unittest.TestCase):
    def test_prompt_matches_training_json_caption(self):
        """The checkpoint trained on ``wrap_dataset(format_prompt_as_json=True,
        append_duration_fps_timestamps=False)`` captions: framing, description,
        resolution and aspect ratio with default ``json.dumps`` separators and
        no duration/fps fields."""
        prompt = format_dreams_prompt(
            "A robot arm pushes a box", view_point="ego_view", height=480, width=832
        )
        self.assertEqual(
            prompt,
            '{"cinematography": {"framing": "This video is captured from a first-person '
            'perspective looking at the scene."}, "actions": [{"description": "A robot arm '
            'pushes a box."}], "resolution": {"H": 480, "W": 832}, "aspect_ratio": "16,9"}',
        )
        self.assertEqual(
            format_dreams_prompt("  ", view_point="ego_view", height=480, width=832), ""
        )
        structured = json.loads(
            format_dreams_prompt(
                json.dumps(
                    {
                        "cinematography": {"framing": "Custom."},
                        "actions": [{"description": "Turn left."}],
                    }
                ),
                view_point="ego_view",
                height=480,
                width=832,
            )
        )
        self.assertEqual(structured["cinematography"], {"framing": "Custom."})
        self.assertEqual(structured["resolution"], {"H": 480, "W": 832})
        self.assertEqual(structured["aspect_ratio"], "16,9")
        self.assertIn(
            '"aspect_ratio": "13,10"',
            format_dreams_prompt("x", view_point="ego_view", height=640, width=832),
        )
        with self.assertRaises(ValueError):
            format_dreams_prompt("x", view_point="drone_view", height=480, width=832)

    def test_closest_canvas_snaps_by_aspect(self):
        self.assertEqual(closest_canvas(height=360, width=640, tier="480"), (832, 480))
        self.assertEqual(closest_canvas(height=640, width=360, tier="480"), (480, 832))
        self.assertEqual(closest_canvas(height=500, width=500, tier="480"), (640, 640))
        self.assertEqual(closest_canvas(height=600, width=800, tier="480"), (736, 544))
        self.assertEqual(closest_canvas(height=800, width=600, tier="480"), (544, 736))
        with self.assertRaises(ValueError):
            closest_canvas(height=1, width=1, tier="1080p")

    def test_fit_image_to_canvas_pads_bottom_right_like_training(self):
        # Smaller frames are padded at native size, never upscaled (training
        # caps the scale at 1.0); the AgiBot clips are 640x360 in an 832x480 canvas.
        image = torch.rand(3, 360, 640)
        fitted, content = fit_image_to_canvas(
            image, target_height=480, target_width=832
        )
        self.assertEqual(tuple(fitted.shape), (3, 480, 832))
        self.assertEqual(content, (360, 640))
        torch.testing.assert_close(fitted[:, :360, :640], image)
        # Reflection padding mirrors the rows just above the content edge.
        torch.testing.assert_close(
            fitted[:, 360:480, :640], torch.flip(fitted[:, 239:359, :640], dims=[1])
        )
        # Larger frames are downscaled to fit: the camera_stone parity geometry.
        _, content = fit_image_to_canvas(
            torch.rand(3, 980, 1596), target_height=480, target_width=832
        )
        self.assertEqual(content, (480, 782))
        # A pad at least as large as the content falls back to edge replication.
        fitted, content = fit_image_to_canvas(
            torch.rand(3, 2, 2), target_height=8, target_width=20
        )
        self.assertEqual(content, (2, 2))
        torch.testing.assert_close(
            fitted[:, :2, 2:], fitted[:, :2, 1:2].expand(-1, -1, 18)
        )
        torch.testing.assert_close(
            fitted[:, 2:, :], fitted[:, 1:2, :].expand(-1, 6, -1)
        )


if __name__ == "__main__":
    unittest.main()
