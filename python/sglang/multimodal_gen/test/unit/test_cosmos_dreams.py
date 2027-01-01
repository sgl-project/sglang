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
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    spatial_parallel_decode_disabled,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits import cosmos_dreams
from sglang.multimodal_gen.runtime.models.dits.cosmos_dreams import (
    CosmosDreamsKVSlot,
    CosmosDreamsTransformer,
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
    EXTRA_DECODED_OUTPUT,
    EXTRA_STREAMED_OUTPUT_PATHS,
    EXTRA_TARGET_LATENT_FRAMES,
    EXTRA_UNSHARDED_DECODE,
    CausalDecodeQueue,
    CosmosDreamsDecodingStage,
    CosmosDreamsPrepareStage,
    CosmosDreamsRolloutStage,
    FixedStepSchedules,
    _RolloutContext,
    actions_for_frames,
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
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.kv_history import (
    SelectedKVHistory,
    new_kv_history,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.warmup.request_builder import (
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
            kv = torch.zeros(2, 1, 20, 1, 2)
            keys, values = kv
            cosmos_dreams._joint_attention(
                attention,
                hidden,
                kv_slot=CosmosDreamsKVSlot(keys, values, keys, values, kv),
                cos_sin_cache=None,
                rope_positions=None,
                null_token_slices=slices,
            )
        self.assertEqual(ops.uploads(), [])
        expected = (hidden + 1).view(1, 20, 1, 2).clone()
        expected[:, [0, 1, 2, 3, 10, 11, 12, 13]] = 0.0
        torch.testing.assert_close(values, expected, rtol=0, atol=0)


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

    def test_schedule_built_once_steps_like_one_rebuilt_for_every_chunk(self):
        device = torch.device("cpu")
        kept, rebuilt = (
            FlowMatchEulerDiscreteScheduler(stochastic_sampling=True) for _ in range(2)
        )
        schedules = FixedStepSchedules(kept)
        four_steps, two_steps = (1.0, 0.75, 0.5, 0.25), (1.0, 0.5)
        noise = torch.Generator().manual_seed(0)
        with mock.patch.object(
            kept, "set_timesteps", wraps=kept.set_timesteps
        ) as builds:
            for chunk, t_list in enumerate(
                (four_steps, two_steps, two_steps, four_steps, two_steps)
            ):
                steps = schedules.begin_chunk(t_list, device)
                rebuilt.set_shift(1.0)
                rebuilt.set_timesteps(sigmas=list(t_list), device=device)
                self.assertEqual(len(steps), len(t_list))
                ours = theirs = torch.randn(1, 2, 1, 4, 4, generator=noise)
                for (timestep, forward_timestep), reference in zip(
                    steps, rebuilt.timesteps, strict=True
                ):
                    self.assertEqual(forward_timestep.tolist(), [float(reference)])
                    velocity = torch.randn(ours.shape, generator=noise)
                    ours, theirs = (
                        scheduler.step(
                            velocity,
                            step_timestep,
                            sample,
                            generator=torch.Generator().manual_seed(chunk),
                            return_dict=False,
                        )[0]
                        for scheduler, step_timestep, sample in (
                            (kept, timestep, ours),
                            (rebuilt, reference, theirs),
                        )
                    )
                self.assertTrue(torch.equal(ours, theirs), f"chunk {chunk}")
        self.assertEqual(builds.call_count, 2)


def _text_kv(layers: int = 2, text_tokens: int = 3) -> list:
    return [
        (
            torch.full((1, text_tokens, 1, 1), -1.0),
            torch.full((1, text_tokens, 1, 1), -1.0),
        )
        for _ in range(layers)
    ]


def _commit_labelled(history, label: float, tokens: int, *, tail_tokens=None) -> list:
    slots = history.slots(tokens)
    for slot in slots:
        slot.chunk_keys.fill_(label)
        slot.chunk_values.fill_(label)
    read = slots[-1].keys[0, :, 0, 0].tolist()
    history.commit(tokens, tail_tokens=tail_tokens)
    return read


class TestCosmosDreamsFixedStepSde(CustomTestCase):
    @staticmethod
    def _denoise(scheduler, sigmas):
        def transformer(latents, timestep, **kwargs):
            return SimpleNamespace(video=latents * (timestep / 1000))

        return run_fixed_step_sde(
            transformer,
            FixedStepSchedules(scheduler),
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
    def test_empty_retrieval_stays_empty_during_clean_commit(self):
        text_kv = _text_kv(layers=1, text_tokens=2)
        archive = new_kv_history(
            text_kv,
            tokens_per_frame=1,
            sink_frames=0,
            window_frames=4,
            chunk_frames=1,
            rollout_frames=4,
        )
        _commit_labelled(archive, 0.0, 1)
        _commit_labelled(archive, 1.0, 1)
        selected = SelectedKVHistory(
            archive, text_kv, selected_tokens=2, chunk_tokens=1
        ).select([], tokens_per_frame=1)

        def write_clean_kv(latent, *, kv_slots, **kwargs):
            # Text plus the frame being refreshed: nothing was selected.
            self.assertEqual(kv_slots[0].keys.shape[1], 3)
            kv_slots[0].chunk_keys.fill_(2.0)

        commit_clean_kv(
            SimpleNamespace(write_clean_kv=write_clean_kv),
            torch.zeros(1, 1, 1, 1, 1),
            history=selected,
            dtype=torch.float32,
            tokens_per_frame=1,
            window_frames=4,
        )
        self.assertEqual(archive.committed(0)[0][0, :, 0, 0].tolist(), [0.0, 1.0, 2.0])

    def test_clean_pass_writes_every_layers_kv_and_skips_the_last_attention(self):
        calls = []

        class Layer:
            def __init__(self, index):
                self.index = index

            def __call__(self, hidden, *, kv_slot, **kwargs):
                calls.append(("layer", self.index, hidden, kv_slot, kwargs))
                return hidden + 1

            def write_kv(self, hidden, *, kv_slot, **kwargs):
                calls.append(("kv_only", self.index, hidden, kv_slot, kwargs))

        transformer = SimpleNamespace(
            gen_layers=[Layer(index) for index in range(3)],
            _prepare_chunk=lambda *args, **kwargs: (0, {}),
        )
        ranges = ((2, 2, 3),)
        CosmosDreamsTransformer.write_clean_kv(
            transformer,
            torch.zeros(1, 1, 1, 1, 1),
            text_length=2,
            kv_slots=["slot0", "slot1", "slot2"],
            frame_start=0,
            fps=30.0,
            clean_frame_ranges=ranges,
        )
        self.assertEqual(
            calls,
            [
                ("layer", 0, 0, "slot0", {"clean_frame_ranges": ranges}),
                ("layer", 1, 1, "slot1", {"clean_frame_ranges": ranges}),
                ("kv_only", 2, 2, "slot2", {}),
            ],
        )

    def test_history_matches_sink_plus_tail_through_slides_and_moves(self):
        tokens, sink_frames, window_frames = 2, 2, 5
        text_kv = _text_kv()
        history = new_kv_history(
            text_kv,
            tokens_per_frame=tokens,
            sink_frames=sink_frames,
            window_frames=window_frames,
            chunk_frames=3,
            rollout_frames=None,
        )
        kept: list[float] = []
        for frame in range(60):
            chunk_frames = 1 + frame % 3
            # Tails alternate like a transfer rollout's control and RGB commits.
            tail_frames = window_frames - frame % 2
            label = float(frame)
            read = _commit_labelled(
                history,
                label,
                chunk_frames * tokens,
                tail_tokens=tail_frames * tokens,
            )
            chunk = [label] * (chunk_frames * tokens)
            self.assertEqual(read, [-1.0] * 3 + kept + chunk, msg=f"frame {frame}")
            kept = kept + chunk
            bound = (sink_frames + tail_frames) * tokens
            if len(kept) > bound:
                kept = kept[: sink_frames * tokens] + kept[-tail_frames * tokens :]
            for layer in range(len(text_kv)):
                key, value = history.committed(layer)
                self.assertEqual(key[0, :, 0, 0].tolist(), kept)
                self.assertEqual(value[0, :, 0, 0].tolist(), kept)
        # Open-ended growth steps stay bounded by the initial history room.
        long_history = new_kv_history(
            _text_kv(layers=1, text_tokens=2),
            tokens_per_frame=1,
            sink_frames=2,
            window_frames=64,
            chunk_frames=2,
            rollout_frames=None,
        )
        for step in range(1, 21):
            chunk = 1 if step == 1 else 2
            long_history.slots(chunk)
            long_history.commit(chunk, tail_tokens=64)
        self.assertEqual(long_history._capacity, 56)

    def test_rollout_inside_its_window_gets_exactly_its_length(self):
        history = new_kv_history(
            _text_kv(),
            tokens_per_frame=2,
            sink_frames=0,
            window_frames=226,
            chunk_frames=2,
            rollout_frames=5,
        )
        for frame in range(4):
            _commit_labelled(history, float(frame), 2, tail_tokens=226 * 2)
        self.assertEqual(history.slots(2)[0].keys.shape[1], 3 + 5 * 2)
        with self.assertRaisesRegex(ValueError, "cannot take"):
            history.slots(4)

    def test_open_ended_session_needs_a_window(self):
        with self.assertRaisesRegex(ValueError, "bounded"):
            new_kv_history(
                _text_kv(),
                tokens_per_frame=2,
                sink_frames=0,
                window_frames=None,
                chunk_frames=2,
                rollout_frames=None,
            )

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

        def write_clean_kv(latent, *, kv_slots, clean_frame_ranges=None, **kwargs):
            # GEMM quality dispatch must see the request in both clean paths.
            self.assertIs(get_forward_context().forward_batch, context.forward_batch)
            hidden = latent.permute(0, 2, 3, 4, 1).flatten(1, 3)
            for attention, kv_slot in zip(weights, kv_slots, strict=True):
                output = cosmos_dreams._joint_attention(
                    attention,
                    hidden,
                    kv_slot=kv_slot,
                    cos_sin_cache=None,
                    rope_positions=None,
                    null_token_slices=[],
                    clean_frame_ranges=clean_frame_ranges,
                )
                hidden = torch.tanh(hidden + output)

        stage = object.__new__(CosmosDreamsRolloutStage)
        stage.transformer = SimpleNamespace(write_clean_kv=write_clean_kv)
        tokens = 3
        text_kv = [(randn(1, 2, 1, 4), randn(1, 2, 1, 4)) for _ in weights]
        context = SimpleNamespace(
            forward_batch=SimpleNamespace(
                sampling_params=SimpleNamespace(quality="lossless")
            ),
            text_length=2,
            tokens_per_frame=tokens,
            dtype=torch.float64,
            fps=30.0,
            domain_ids=torch.tensor([0]),
        )

        def archive(sink, window, past, frames, kv):
            history = new_kv_history(
                text_kv,
                tokens_per_frame=tokens,
                sink_frames=sink,
                window_frames=window,
                chunk_frames=frames,
                rollout_frames=past + frames,
            )
            for slot, (keys, values) in zip(
                history.slots(past * tokens), kv, strict=True
            ):
                slot.chunk_keys.copy_(keys)
                slot.chunk_values.copy_(values)
            history.commit(
                past * tokens, tail_tokens=None if window is None else window * tokens
            )
            return history

        # Only the fused CUDA norm/RoPE dependency is bypassed; the production
        # clean entry, attention slicing and K/V append all run on CPU in FP64.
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
                    kv = [
                        (
                            randn(1, past * tokens, 1, 4),
                            randn(1, past * tokens, 1, 4),
                        )
                        for _ in weights
                    ]
                    latent = randn(1, 8, frames, 1, tokens)
                    action = torch.zeros(1, frames, 1)
                    sequential, batched = (
                        archive(sink, window, past, frames, kv) for _ in range(2)
                    )
                    readers = [
                        (
                            history
                            if selected is None
                            else SelectedKVHistory(
                                history,
                                text_kv,
                                selected_tokens=8 * tokens,
                                chunk_tokens=frames * tokens,
                            ).select(selected, tokens_per_frame=tokens)
                        )
                        for history in (sequential, batched)
                    ]
                    for frame in range(frames):
                        stage._commit_clean_chunk(
                            context,
                            readers[0],
                            latent[:, :, frame : frame + 1],
                            frame_idx=past + frame,
                            action=action[:, frame : frame + 1],
                            null_indexes=(),
                        )
                    stage._commit_clean_chunk(
                        context,
                        readers[1],
                        latent,
                        frame_idx=past,
                        action=action,
                        null_indexes=(),
                    )
                    self.assertEqual(
                        batched.committed_tokens, sequential.committed_tokens
                    )
                    for layer in range(len(weights)):
                        torch.testing.assert_close(
                            batched.committed_kv(layer),
                            sequential.committed_kv(layer),
                            rtol=1e-12,
                            atol=1e-12,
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
                "sglang.multimodal_gen.runtime.loader.weights.hub."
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

    def test_the_denoise_runner_path_matches_the_layer_loop(self):
        """Running the GEN blocks through a denoise runner across two committed
        chunks matches the plain layer loop, including real breakable CUDA graph
        capture and replay when CUDA is available."""

        def build_model(device, dtype):
            generator = torch.Generator().manual_seed(0)

            def randn(*shape):
                return torch.randn(*shape, generator=generator, dtype=dtype).to(device)

            def attend(q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    enable_gqa=True,
                ).transpose(1, 2)

            layers = []
            for index in range(2):
                layer = cosmos_dreams.CosmosDreamsGenDecoderLayer.__new__(
                    cosmos_dreams.CosmosDreamsGenDecoderLayer
                )
                torch.nn.Module.__init__(layer)
                qkv, output = randn(8, 16) * 0.2, randn(8, 8) * 0.2
                layer.layer_idx = index
                layer.input_layernorm = torch.nn.Identity()
                layer.post_attention_layernorm = torch.nn.Identity()
                layer.mlp = torch.tanh
                norm_stub = SimpleNamespace(
                    weight=torch.ones(4, device=device, dtype=dtype),
                    variance_epsilon=1e-6,
                )
                layer.cross_attention = SimpleNamespace(
                    local_num_attention_heads=2,
                    local_num_key_value_heads=1,
                    head_dim=4,
                    norm_q=norm_stub,
                    norm_k=norm_stub,
                    to_qkv=lambda x, w=qkv: (x @ w, None),
                    to_out=lambda x, w=output: (x @ w, None),
                    attn=attend,
                )
                layers.append(layer)

            model = CosmosDreamsTransformer.__new__(CosmosDreamsTransformer)
            torch.nn.Module.__init__(model)
            model.gen_layers = layers
            model.norm_moe_gen = torch.nn.Identity()
            model.action_tokens_per_frame = 0
            model._patch_count = lambda latent_h, latent_w: 3
            model.proj_out = lambda hidden: (hidden, None)
            model.unpatchify = lambda video, *shape: video
            layer_kwargs = {
                "cos_sin_cache": torch.ones(1, 4, device=device, dtype=dtype),
                "rope_positions": None,
                "null_token_slices": [],
            }
            model._prepare_chunk = lambda latent, *args, **kwargs: (
                latent.permute(0, 2, 3, 4, 1).flatten(1, 3),
                layer_kwargs,
            )
            chunks = [randn(1, 8, 2, 1, 3), randn(1, 8, 2, 1, 3)]
            text_kv = [(randn(1, 2, 1, 4), randn(1, 2, 1, 4)) for _ in layers]
            return model, chunks, text_kv

        def run_two_chunks(model, chunks, text_kv, denoise_runner, *, with_ctx=False):
            from contextlib import nullcontext

            from sglang.multimodal_gen.runtime.managers.forward_context import (
                set_forward_context,
            )

            history = new_kv_history(
                text_kv,
                tokens_per_frame=3,
                sink_frames=1,
                window_frames=None,
                chunk_frames=2,
                rollout_frames=4,
            )
            videos = []
            kvs = []
            with mock.patch.object(
                cosmos_dreams, "_apply_qwen3_qk_norm_rope", lambda q, k, *args: (q, k)
            ):
                for idx, chunk in enumerate(chunks):
                    slots = history.slots(6)
                    ctx = (
                        set_forward_context(
                            current_timestep=0,
                            attn_metadata=None,
                            forward_batch=SimpleNamespace(is_warmup=(idx == 0)),
                        )
                        if with_ctx
                        else nullcontext()
                    )
                    with ctx:
                        output = model.forward(
                            chunk,
                            torch.tensor([0.5], device=chunk.device),
                            text_length=2,
                            kv_slots=slots,
                            frame_start=idx * 2,
                            fps=30.0,
                            denoise_runner=denoise_runner,
                        )
                    videos.append(output.video.clone())
                    kvs.append(torch.stack([slot.chunk_kv.clone() for slot in slots]))
                    history.commit(6)
            return videos, kvs

        model, chunks, text_kv = build_model(torch.device("cpu"), torch.float64)
        videos, kvs = run_two_chunks(model, chunks, text_kv, None)
        replayed, replayed_kvs = run_two_chunks(
            model, chunks, text_kv, lambda hidden: model.denoise_blocks(hidden)
        )
        for video, rep, kv, rep_kv in zip(videos, replayed, kvs, replayed_kvs):
            self.assertTrue(torch.equal(rep, video))
            self.assertTrue(torch.equal(rep_kv, kv))
            self.assertGreater(float(kv.abs().sum()), 0.0)
        self.assertFalse(torch.equal(videos[0], videos[1]))

        if torch.cuda.is_available():
            from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
                DiffusionBreakableCudaGraphRunner,
            )

            device = torch.device("cuda")
            cuda_model, cuda_chunks, cuda_text_kv = build_model(device, torch.float32)
            runner = DiffusionBreakableCudaGraphRunner(
                cuda_model.denoise_blocks, device
            )
            before_captures = runner.num_captures
            try:
                eager_videos, eager_kvs = run_two_chunks(
                    cuda_model, cuda_chunks, cuda_text_kv, None
                )
                graph_videos, graph_kvs = run_two_chunks(
                    cuda_model, cuda_chunks, cuda_text_kv, runner, with_ctx=True
                )
                self.assertEqual(len(runner.entries), 1)
                self.assertEqual(runner.num_captures, before_captures + 1)
            finally:
                runner.reset(disabled_reason="unit test cleanup")
            for ev, gv, ek, gk in zip(eager_videos, graph_videos, eager_kvs, graph_kvs):
                torch.testing.assert_close(gv, ev, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(gk, ek, rtol=1e-5, atol=1e-5)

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
                self.assertIsNone(
                    stage._decode_queue(torch.device("cuda"), SimpleNamespace())
                )
                self.assertEqual(
                    [use.component_name for use in stage.component_uses(args)],
                    ["transformer"],
                )
        args.component_residency = {"vae": "resident"}
        self.assertEqual(
            [use.component_name for use in stage.component_uses(args)],
            ["transformer", "vae"],
        )


class TestCosmosDreamsRolloutStreams(unittest.TestCase):
    def test_streams_are_made_once_and_reused_across_requests(self):
        """A stream made per request strands the previous request's freed memory."""
        with mock.patch.object(ServerArgs, "__post_init__", lambda self: None):
            args = ServerArgs(model_path="unused", pipeline_config=CosmosDreamsConfig())
        args.component_residency = {"vae": "resident"}
        stage = object.__new__(CosmosDreamsRolloutStage)
        stage.server_args = args
        stage.overlap_vae_decode = True
        stage.vae = None
        stage._decode_stream = None
        batch = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))
        dreams = (
            "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages."
            "cosmos3_simulation.dreams"
        )
        with (
            mock.patch(
                "torch.cuda.Stream", side_effect=lambda **kwargs: object()
            ) as make_stream,
            mock.patch(
                f"{dreams}.CausalDecodeQueue",
                side_effect=lambda vae, **kwargs: SimpleNamespace(**kwargs),
            ),
            mock.patch.object(
                CosmosDreamsRolloutStage, "_streamed_encoder", return_value=None
            ),
        ):
            first = stage._decode_queue(torch.device("cuda"), batch)
            batch.sampling_params.quality = "lossless"
            second = stage._decode_queue(torch.device("cuda"), batch)
            self.assertEqual((first.quality, second.quality), ("exact", "lossless"))
            self.assertIs(first.stream, second.stream)
            self.assertEqual(make_stream.call_count, 1)


class TestCosmosDreamsStreamedOutput(unittest.TestCase):
    def test_decoding_stage_gets_a_path_frames_or_nothing(self):
        stage = object.__new__(CosmosDreamsRolloutStage)

        def hand_over(encoder, frames="frames"):
            batch = SimpleNamespace(extra={})
            queue = SimpleNamespace(submitted=1, encoder=encoder, finish=lambda: frames)
            with mock.patch.object(CosmosDreamsRolloutStage, "log_info"):
                stage._hand_over_decode(batch, queue)
            return batch.extra

        saved = SimpleNamespace(finish=lambda: ["out.mp4"])
        failed = SimpleNamespace(finish=lambda: None)
        self.assertEqual(hand_over(saved), {EXTRA_STREAMED_OUTPUT_PATHS: ["out.mp4"]})
        self.assertEqual(hand_over(failed), {EXTRA_UNSHARDED_DECODE: True})
        self.assertEqual(hand_over(None), {EXTRA_DECODED_OUTPUT: "frames"})

        decoding = object.__new__(CosmosDreamsDecodingStage)
        batch = SimpleNamespace(
            extra={EXTRA_STREAMED_OUTPUT_PATHS: ["out.mp4"]},
            metrics=None,
            rollout_trajectory_data=None,
        )
        with mock.patch.object(Cosmos3DecodingStage, "forward") as decode:
            output = decoding.forward(batch, None)
            self.assertEqual(
                (output.output, output.output_file_paths), (None, ["out.mp4"])
            )
            decode.assert_not_called()
            batch.extra.clear()
            decoding.forward(batch, None)
            decode.assert_called_once()
        disabled = []
        with mock.patch.object(
            Cosmos3DecodingStage,
            "forward",
            side_effect=lambda *args: disabled.append(
                spatial_parallel_decode_disabled()
            ),
        ):
            for extra in ({EXTRA_UNSHARDED_DECODE: True}, {}):
                batch.extra = extra
                decoding.forward(batch, None)
        self.assertEqual(disabled, [True, False])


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
        stage._decode_stream = None
        stage.server_args = SimpleNamespace(
            should_start_component_on_cpu=lambda _: False
        )
        batch = SimpleNamespace(
            fps=24,
            num_frames=1,
            output_compression=None,
            sampling_params=SimpleNamespace(quality="exact"),
        )
        with (
            mock.patch.dict("os.environ", {"SGLANG_USE_NVENC": "1"}),
            mock.patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages."
                "model_specific_stages.cosmos3_simulation.dreams.streamed_video_output_path",
                return_value="/tmp/bimanual.mp4",
            ),
            mock.patch(
                "sglang.multimodal_gen.runtime.postprocess.video.nvenc.supports_nvenc",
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
                "sglang.multimodal_gen.runtime.postprocess.video.nvenc.supports_nvenc",
                return_value=False,
            ),
        ):
            with stage._decode_queue(torch.device("cuda"), batch) as queue:
                self.assertIsNotNone(queue.encoder)
                self.assertFalse(queue.encoder._use_nvenc)

    def test_encoder_sees_final_gpu_frames_and_aborts_on_failure(self):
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
        self.assertEqual(queue.outputs, [])
        self.assertFalse(collector.aborted)
        with CausalDecodeQueue(vae, device=torch.device("cuda")) as host_queue:
            for chunk in latents.split(1, dim=2):
                host_queue.submit(chunk)
        torch.testing.assert_close(
            torch.cat(collector.frames, dim=2).cpu(),
            host_queue.finish(),
            rtol=0,
            atol=0,
        )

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
        history = new_kv_history(
            _text_kv(),
            tokens_per_frame=tokens,
            sink_frames=profile.sink_frames,
            window_frames=profile.window_frames,
            chunk_frames=1,
            rollout_frames=40,
        )
        for frame in range(40):
            _commit_labelled(
                history,
                float(frame),
                tokens,
                tail_tokens=profile.window_frames * tokens,
            )
            kept = history.committed(0)[0][0, ::tokens, 0, 0].tolist()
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


class TestCosmosDreamsJointAttentionBackendDefault(unittest.TestCase):
    def _default(self, *, is_cuda=True, is_sm120=False, is_blackwell=False):
        with (
            mock.patch.object(
                cosmos_dreams.current_platform, "is_cuda", return_value=is_cuda
            ),
            mock.patch.object(
                cosmos_dreams.current_platform, "is_sm120", return_value=is_sm120
            ),
            mock.patch.object(
                cosmos_dreams.current_platform,
                "is_blackwell",
                return_value=is_blackwell,
            ),
        ):
            return cosmos_dreams.default_joint_attention_backend()

    def test_sm10x_keeps_the_platform_default(self):
        self.assertIsNone(self._default(is_blackwell=True))

    def test_sm12x_prefers_flashinfer_fa2(self):
        self.assertIs(self._default(is_sm120=True), AttentionBackendEnum.FLASHINFER_FA2)

    def test_other_cuda_parts_and_non_cuda_keep_the_platform_default(self):
        self.assertIsNone(self._default())
        self.assertIsNone(self._default(is_cuda=False, is_blackwell=True))

    def test_cross_attention_passes_the_default_through(self):
        with (
            mock.patch.object(
                cosmos_dreams,
                "default_joint_attention_backend",
                return_value=AttentionBackendEnum.FA,
            ),
            mock.patch.object(
                cosmos_dreams.Cosmos3CrossAttention, "__init__", return_value=None
            ) as init,
        ):
            cosmos_dreams.CosmosDreamsCrossAttention(
                hidden_size=4096,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
            )
        self.assertIs(
            init.call_args.kwargs["default_attention_backend"], AttentionBackendEnum.FA
        )


class TestCosmosDreamsSM100FastPath(unittest.TestCase):
    def test_sm100_fast_path_context_and_kv_pool_reuse(self):
        self.assertFalse(cosmos_dreams._sm100_fast_path_enabled.get())
        with cosmos_dreams.cosmos_dreams_sm100_fast_path(True):
            self.assertTrue(cosmos_dreams._sm100_fast_path_enabled.get())
        self.assertFalse(cosmos_dreams._sm100_fast_path_enabled.get())

        tf = object.__new__(cosmos_dreams.CosmosDreamsTransformer)
        tf.denoise_runner = None
        tf._kv_pool = None
        tf._denoise_graphs = {"dummy": object()}
        tf._clean_kv_graphs = {"dummy": object()}
        text_kv = [(torch.zeros((1, 16, 8, 128)), torch.zeros((1, 16, 8, 128)))]

        pool1 = tf.acquire_kv_pool(text_kv, capacity=64)
        self.assertEqual(len(pool1), 1)
        self.assertEqual(tuple(pool1[0].shape), (2, 1, 64, 8, 128))
        self.assertEqual(len(tf._denoise_graphs), 0)
        self.assertEqual(len(tf._clean_kv_graphs), 0)

        tf._denoise_graphs["keep"] = object()
        pool2 = tf.acquire_kv_pool(text_kv, capacity=48)
        self.assertIs(pool2[0], pool1[0])
        self.assertIn("keep", tf._denoise_graphs)

        pool3 = tf.acquire_kv_pool(text_kv, capacity=128)
        self.assertIsNot(pool3[0], pool1[0])
        self.assertEqual(tuple(pool3[0].shape), (2, 1, 128, 8, 128))
        self.assertEqual(len(tf._denoise_graphs), 0)

        tf.release_cuda_graphs("test cleanup")
        self.assertIsNone(tf._kv_pool)

    def test_kv_history_custom_kv_allocator_reuses_pool(self):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.kv_history import (
            new_kv_history,
        )

        text_kv = [
            (
                torch.randn((1, 4, 2, 8), dtype=torch.bfloat16),
                torch.randn((1, 4, 2, 8), dtype=torch.bfloat16),
            )
        ]
        allocated = []

        def allocator(kv, cap):
            buf = [torch.empty((2, 1, cap, 2, 8), dtype=kv[0][0].dtype) for _ in kv]
            allocated.append(buf)
            return buf

        hist = new_kv_history(
            text_kv,
            tokens_per_frame=4,
            sink_frames=0,
            window_frames=8,
            chunk_frames=2,
            rollout_frames=4,
            kv_allocator=allocator,
        )
        self.assertEqual(len(allocated), 1)
        slots = hist.slots(8)
        self.assertEqual(slots[0].keys.data_ptr(), allocated[0][0][0].data_ptr())
        self.assertTrue(torch.equal(slots[0].keys[:, :4], text_kv[0][0]))
        self.assertTrue(torch.equal(slots[0].values[:, :4], text_kv[0][1]))

    def test_causal_vae_graph_gate_exact_vs_lossless(self):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.dreams import (
            _can_use_causal_vae_graph,
        )

        fake_vae = SimpleNamespace(
            use_feature_cache=True,
            _causal_decode_initialized=True,
            _feat_map=[torch.zeros((1, 4, 2, 4, 4)), None],
            post_quant_conv=object(),
            decoder=object(),
            _conv_idx=[0],
            _should_use_spatial_parallel_decode=lambda _z: False,
        )
        lat = torch.zeros((1, 4, 2, 4, 4))
        with mock.patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages."
            "cosmos3_simulation.dreams._is_sm100_or_sm103_cuda",
            return_value=True,
        ):
            self.assertFalse(
                _can_use_causal_vae_graph(
                    fake_vae, lat, device=torch.device("cuda"), quality="exact"
                )
            )
            self.assertTrue(
                _can_use_causal_vae_graph(
                    fake_vae, lat, device=torch.device("cuda"), quality="lossless"
                )
            )
            fake_vae._feat_map = [torch.zeros((1, 4, 2, 4, 4)), "Rep"]
            self.assertFalse(
                _can_use_causal_vae_graph(
                    fake_vae, lat, device=torch.device("cuda"), quality="lossless"
                )
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_triton_qknorm_rope_scatter_kv_and_silu_mul_fp64_oracle(self):
        from sglang.kernels.ops.diffusion import (
            cosmos_dreams_qknorm_rope_scatter_kv,
            cosmos_dreams_silu_and_mul,
        )

        torch.manual_seed(0)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        seq_len, hq, hkv, head_dim = 64, 32, 8, 128
        cap, write_off = 256, 37
        eps = 1e-6

        qkv = torch.randn(
            (1, seq_len, (hq + 2 * hkv) * head_dim), device=device, dtype=dtype
        )
        wq = torch.randn((head_dim,), device=device, dtype=dtype)
        wk = torch.randn((head_dim,), device=device, dtype=dtype)
        cos_sin = torch.randn((seq_len, head_dim), device=device, dtype=torch.float32)
        pos = torch.arange(seq_len, device=device, dtype=torch.int64)
        kv_buf = torch.zeros((2, 1, cap, hkv, head_dim), device=device, dtype=dtype)
        null_mask = torch.zeros((seq_len,), device=device, dtype=torch.uint8)
        null_mask[4:12] = 1
        off_t = torch.tensor([write_off], device=device, dtype=torch.int32)

        q_out = cosmos_dreams_qknorm_rope_scatter_kv(
            qkv,
            wq,
            wk,
            cos_sin,
            pos,
            kv_buf,
            off_t,
            null_mask,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=head_dim,
            eps=eps,
        )

        # True FP64 oracle for QK-RMSNorm + NeoX RoPE + V null-masking
        qkv64 = qkv.view(1, seq_len, hq + 2 * hkv, head_dim).double()
        q64 = qkv64[:, :, :hq]
        k64 = qkv64[:, :, hq : hq + hkv]
        v64 = qkv64[:, :, hq + hkv :]
        wq64, wk64 = wq.double(), wk.double()
        cos64 = (
            cos_sin[pos, : head_dim // 2].double().view(1, seq_len, 1, head_dim // 2)
        )
        sin64 = (
            cos_sin[pos, head_dim // 2 :].double().view(1, seq_len, 1, head_dim // 2)
        )

        def _rmsnorm_neox64(x, w):
            inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
            xn = x * inv * w
            lo, hi = xn[..., : head_dim // 2], xn[..., head_dim // 2 :]
            return torch.cat([lo * cos64 - hi * sin64, hi * cos64 + lo * sin64], dim=-1)

        q_ref = _rmsnorm_neox64(q64, wq64).to(dtype)
        k_ref = _rmsnorm_neox64(k64, wk64).to(dtype)
        v_ref = v64.to(dtype).clone()
        v_ref[:, 4:12] = 0

        self.assertLess((q_out.float() - q_ref.float()).abs().max().item(), 2e-2)
        self.assertLess(
            (kv_buf[0, :, write_off : write_off + seq_len].float() - k_ref.float())
            .abs()
            .max()
            .item(),
            2e-2,
        )
        self.assertTrue(
            torch.equal(kv_buf[1, :, write_off : write_off + seq_len], v_ref)
        )
        self.assertTrue(
            torch.equal(
                kv_buf[:, :, :write_off], torch.zeros_like(kv_buf[:, :, :write_off])
            )
        )

        # SiluAndMul Triton kernel parity vs FP64 oracle
        gu = torch.randn((1, 448, 22016), device=device, dtype=dtype)
        y_tri = cosmos_dreams_silu_and_mul(gu)
        g64, u64 = gu.double().chunk(2, dim=-1)
        y_ref = (g64 * torch.sigmoid(g64) * u64).to(dtype)
        self.assertLess((y_tri.float() - y_ref.float()).abs().max().item(), 2e-2)


if __name__ == "__main__":
    unittest.main()
