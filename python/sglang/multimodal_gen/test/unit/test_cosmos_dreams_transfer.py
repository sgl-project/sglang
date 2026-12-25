# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Cosmos-Dreams-Transfer port: control-video contract
parsing, chunk-partition alignment, prompt formatting, vision-only position
ids, and registry wiring."""

import copy
import functools
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.multimodal_gen.configs.models.dits.cosmos_dreams import (
    parse_cosmos_dreams_manifest,
    resolve_transfer_history_profile,
)
from sglang.multimodal_gen.configs.models.vaes.wanvae import (
    WanVAEArchConfig,
    WanVAEConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.cosmos_dreams import (
    CosmosDreamsConfig,
    training_kv_window,
)
from sglang.multimodal_gen.configs.pipeline_configs.cosmos_dreams_transfer import (
    CosmosDreamsTransferConfig,
)
from sglang.multimodal_gen.configs.sample.cosmos_dreams_transfer import (
    CosmosDreamsTransferSamplingParams,
)
from sglang.multimodal_gen.registry import (
    _PIPELINE_REGISTRY,
    _discover_and_register_pipelines,
    _get_config_info,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos_dreams import (
    build_cosmos_dreams_position_ids,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation import (
    control_clip,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation import (
    transfer as transfer_stage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.control_clip import (
    ControlClipDecode,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.dreams import (
    tokenize_dreams_prompt,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.kv_history import (
    new_kv_history,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.transfer import (
    CONTROL_EMPHASIS_TEMPLATE,
    TRANSFER_SYSTEM_PROMPT,
    CosmosDreamsTransferDecodingStage,
    align_pixel_frames_to_chunks,
    check_direct_distortion,
    control_frames_used,
    direct_resize_control,
    encode_control_latent,
    encode_decoding_control_latent,
    format_transfer_prompt,
    normalize_control_pixels,
    read_video_fps,
    resize_center_crop_uint8,
    restore_transfer_output_size,
    select_direct_canvas,
    streams_control_encode,
    synthetic_control_frames,
    transfer_scale_ratio,
)
from sglang.multimodal_gen.runtime.warmup.request_builder import (
    _lighter_valid_num_frames,
)

# ``transformer/config.json["cosmos3_nano_sim_bimanual"]`` of Cosmos3-Nano-Sim-Transfer
# (checkpoint causal_8b_sf_dmd_transfer_4modality_480p_ga_v2_midtrain_
# causal_control_with_rgb_history_text_dropout_0@iter_000001750).
TRANSFER_ARTIFACT = {
    "attention_mode": "three_way",
    "base_fps": 24.0,
    "checkpoint_hash": "f72aa96e1b639ddc3db45caac76ff23810ffd63c47fb6bb108cd7c46f0b8f936",
    "checkpoint_id": (
        "causal_8b_sf_dmd_transfer_4modality_480p_ga_v2_midtrain_causal_control_"
        "with_rgb_history_text_dropout_0@iter_000001750"
    ),
    "checkpoint_iteration": 1750,
    "chunk_size": 4,
    "conditioning": {
        "emphasize_control_in_prompt": True,
        "hints": ["edge", "blur", "depth", "seg"],
        "mode": "control_video",
        "no_eviction": True,
        "share_vision_temporal_positions": True,
        "system_prompt_id": "cosmos3_transfer_v1",
        "transfer_control_attention_mode": "causal_control_with_rgb_history",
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

MANIFEST = parse_cosmos_dreams_manifest(TRANSFER_ARTIFACT)


def _artifact() -> dict:
    return copy.deepcopy(TRANSFER_ARTIFACT)


def _fails_if_hung(test):
    @functools.wraps(test)
    def bounded(self):
        outcome = Future()

        def run():
            try:
                outcome.set_result(test(self))
            except BaseException as exc:
                outcome.set_exception(exc)

        threading.Thread(target=run, daemon=True).start()
        outcome.result(timeout=60)

    return bounded


class _FakeTokenizer:
    eos_token_id = 7

    def __init__(self) -> None:
        self.conversations: list[list[dict[str, str]]] = []
        self.template_ids = [1, 2, 3]

    def apply_chat_template(self, conversation, tokenize, add_generation_prompt):
        self.conversations.append(conversation)
        return list(self.template_ids)

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|vision_start|>": 9}[token]


class TestCosmosDreamsTransferHistory(unittest.TestCase):
    """Sliding history must expose exactly what the reference finite-window path
    exposes: pinned sink pairs, the newest ``window - sink - 1`` control/RGB
    pairs, and the current frame's own control while its RGB is denoised."""

    @staticmethod
    def _chunk1_manifest(window_frames: int = 51, sink_frames: int = 1):
        artifact = _artifact()
        artifact.update(
            chunk_size=1, window_frames=window_frames, sink_frames=sink_frames
        )
        return parse_cosmos_dreams_manifest(artifact)

    def test_full_history_keeps_everything(self):
        profile = resolve_transfer_history_profile(MANIFEST, history_mode="full")
        self.assertIsNone(profile.window_frames)
        self.assertEqual(profile.sink_entries, 0)
        self.assertIsNone(profile.entries_after_control_commit())
        self.assertIsNone(profile.entries_after_rgb_commit())

    def test_sliding_window_arithmetic_matches_the_reference(self):
        profile = resolve_transfer_history_profile(
            self._chunk1_manifest(), history_mode="sliding"
        )
        self.assertEqual(profile.recent_pairs, 49)
        self.assertEqual(profile.sink_entries, 2)
        self.assertEqual(profile.entries_after_control_commit(), 99)
        self.assertEqual(profile.entries_after_rgb_commit(), 98)

    def test_sliding_history_needs_framewise_chunks_and_room(self):
        with self.assertRaisesRegex(ValueError, "chunk_size=1"):
            resolve_transfer_history_profile(MANIFEST, history_mode="sliding")
        with self.assertRaisesRegex(ValueError, "window_frames - sink_frames"):
            resolve_transfer_history_profile(
                self._chunk1_manifest(window_frames=2, sink_frames=1),
                history_mode="sliding",
            )
        with self.assertRaisesRegex(ValueError, "history_mode"):
            resolve_transfer_history_profile(MANIFEST, history_mode="ring")

    def test_commit_sequence_exposes_sink_recent_pairs_and_own_control(self):
        # window 3, sink 1 -> one recent pair; entries are 1-token K/V labelled
        # 2t (control of frame t) and 2t+1 (RGB of frame t).
        profile = resolve_transfer_history_profile(
            self._chunk1_manifest(window_frames=3, sink_frames=1),
            history_mode="sliding",
        )

        def labels(history):
            return history.committed(0)[0][0, :, 0, 0].tolist()

        def commit(history, label: float, keep_entries: int):
            for slot in history.slots(1):
                slot.chunk_keys.fill_(label)
                slot.chunk_values.fill_(label)
            history.commit(1, tail_tokens=keep_entries)

        text = torch.zeros(1, 2, 1, 1)
        history = new_kv_history(
            [(text, text)],
            tokens_per_frame=1,
            sink_frames=profile.sink_entries,
            window_frames=profile.entries_after_control_commit(),
            chunk_frames=1,
            rollout_frames=8,
        )
        seen_by_rgb_target = {}
        seen_by_control_seed = {}
        for frame in range(4):
            seen_by_control_seed[frame] = labels(history)
            commit(history, 2 * frame, profile.entries_after_control_commit())
            seen_by_rgb_target[frame] = labels(history)
            commit(history, 2 * frame + 1, profile.entries_after_rgb_commit())
        # Frame 3: pinned pair of frame 0, the pair of frame 2, then its own control.
        self.assertEqual(seen_by_rgb_target[3], [0.0, 1.0, 4.0, 5.0, 6.0])
        self.assertEqual(seen_by_control_seed[3], [0.0, 1.0, 4.0, 5.0])
        # Inside the window nothing is evicted.
        self.assertEqual(seen_by_rgb_target[1], [0.0, 1.0, 2.0])
        self.assertEqual(seen_by_rgb_target[2], [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_transfer_config_follows_the_training_window_by_default(self):
        config = CosmosDreamsTransferConfig()
        self.assertEqual(config.history_mode, "auto")
        # No training window recorded (chunk-4 export; its window 96 is an exporter default).
        profile = config.transfer_history_profile(MANIFEST, trained_window=(None, 0))
        self.assertEqual((profile.history_mode, profile.window_frames), ("full", None))
        # Sim-Transfer: kv_cache_inference_size 51, attention_sink_size 1 -> slide like the reference.
        manifest = self._chunk1_manifest()
        profile = config.transfer_history_profile(manifest, trained_window=(51, 1))
        self.assertEqual(
            (profile.history_mode, profile.window_frames, profile.sink_frames),
            ("sliding", 51, 1),
        )
        with self.assertRaisesRegex(ValueError, "disagrees"):
            config.transfer_history_profile(manifest, trained_window=(30, 1))
        # Explicit modes override the training config.
        config.update_pipeline_config({"history_mode": "full"})
        self.assertIsNone(
            config.transfer_history_profile(
                manifest, trained_window=(51, 1)
            ).window_frames
        )
        config.update_pipeline_config({"history_mode": "sliding"})
        self.assertEqual(
            config.transfer_history_profile(
                manifest, trained_window=(None, 0)
            ).window_frames,
            51,
        )
        with self.assertRaisesRegex(ValueError, "chunk_size=1"):
            config.transfer_history_profile(MANIFEST, trained_window=(None, 0))

    def test_training_kv_window_reads_the_root_config(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(training_kv_window(root), (None, 0))
            with open(os.path.join(root, "config.json"), "w") as f:
                json.dump(
                    {
                        "model": {
                            "config": {
                                "kv_cache_inference_size": 51,
                                "attention_sink_size": 1,
                            }
                        }
                    },
                    f,
                )
            self.assertEqual(training_kv_window(root), (51, 1))
            with open(os.path.join(root, "config.json"), "w") as f:
                json.dump({"model": {"config": {"kv_cache_inference_size": None}}}, f)
            self.assertEqual(training_kv_window(root), (None, 0))
            with open(os.path.join(root, "config.json"), "w") as f:
                json.dump({"model": {"config": {"kv_cache_inference_size": "51"}}}, f)
            with self.assertRaisesRegex(ValueError, "kv_cache_inference_size"):
                training_kv_window(root)
        self.assertEqual(training_kv_window(None), (None, 0))


class TestTransferManifest(unittest.TestCase):
    def test_transfer_defaults_describe_a_distilled_model(self):
        self.assertEqual(CosmosDreamsTransferSamplingParams().guidance_scale, 1.0)
        deployment = CosmosDreamsTransferConfig().get_model_deployment_config()
        self.assertFalse(deployment.supports_cfg_parallel)

    def test_control_video_contract_parses(self):
        self.assertEqual(MANIFEST.conditioning_mode, "control_video")
        self.assertEqual(
            MANIFEST.control_contract.hints, ("edge", "blur", "depth", "seg")
        )
        self.assertTrue(MANIFEST.control_contract.no_eviction)
        self.assertTrue(MANIFEST.control_contract.emphasize_control_in_prompt)
        self.assertEqual(MANIFEST.action_tokens_per_frame, 0)
        self.assertEqual(MANIFEST.chunk_size, 4)
        with self.assertRaises(ValueError):
            _ = MANIFEST.max_action_dim
        with self.assertRaises(ValueError):
            _ = MANIFEST.action_contract

    def test_rejects_contracts_the_runtime_cannot_honor(self):
        tamperings = {
            "unknown hint": lambda a: a["conditioning"].__setitem__(
                "hints", ["edge", "lidar"]
            ),
            "duplicate hint": lambda a: a["conditioning"].__setitem__(
                "hints", ["edge", "edge"]
            ),
            "attention mode": lambda a: a["conditioning"].__setitem__(
                "transfer_control_attention_mode", "global_control"
            ),
            "positions": lambda a: a["conditioning"].__setitem__(
                "share_vision_temporal_positions", False
            ),
            "system prompt": lambda a: a["conditioning"].__setitem__(
                "system_prompt_id", "cosmos3_video_v1"
            ),
            "finite window": lambda a: a["conditioning"].__setitem__(
                "no_eviction", False
            ),
            "unknown mode": lambda a: a["conditioning"].__setitem__("mode", "lidar"),
        }
        for name, tamper in tamperings.items():
            with self.subTest(name=name):
                artifact = _artifact()
                tamper(artifact)
                with self.assertRaises(ValueError):
                    parse_cosmos_dreams_manifest(artifact)


class TestTransferFramesAndHistory(unittest.TestCase):
    def test_alignment_to_chunk_partition(self):
        # 61 pixel frames -> 16 latents; the partition [1, 4, 4, 4] keeps 13 -> 49 frames.
        cases = {61: 49, 49: 49, 17: 17, 81: 81, 601: 593}
        for pixel_frames, expected in cases.items():
            with self.subTest(pixel_frames=pixel_frames):
                self.assertEqual(
                    align_pixel_frames_to_chunks(
                        pixel_frames, temporal_compression_factor=4, chunk_size=4
                    ),
                    expected,
                )
        with self.assertRaises(ValueError):
            align_pixel_frames_to_chunks(
                16, temporal_compression_factor=4, chunk_size=4
            )

    def test_resize_center_crop_matches_canvas(self):
        frames = torch.randint(0, 256, (3, 5, 300, 400), dtype=torch.uint8)
        out = resize_center_crop_uint8(frames, height=480, width=832)
        self.assertEqual(tuple(out.shape), (3, 5, 480, 832))
        self.assertEqual(out.dtype, torch.uint8)

    def test_missing_video_has_no_fps(self):
        self.assertIsNone(read_video_fps("/nonexistent/control.mp4"))

    def test_url_is_never_probed_for_fps(self):
        with mock.patch("imageio.v3.immeta") as immeta:
            self.assertIsNone(read_video_fps("https://example.com/control.mp4"))
        immeta.assert_not_called()

    def test_synthetic_control_matches_warmup_request(self):
        frames = synthetic_control_frames(num_frames=17, height=480, width=832)
        self.assertEqual(tuple(frames.shape), (3, 17, 480, 832))
        self.assertEqual(frames.dtype, torch.uint8)
        with self.assertRaises(ValueError):
            synthetic_control_frames(num_frames=0, height=480, width=832)

    @_fails_if_hung
    def test_control_frames_stay_readable_while_the_clip_decodes_and_grows(self):
        clip = torch.randint(0, 256, (9, 4, 6, 3), dtype=torch.uint8)
        released = threading.Semaphore(0)

        def frames(path, max_frames):
            for frame in clip.numpy()[:max_frames]:
                released.acquire()
                yield frame

        with mock.patch.object(control_clip, "iter_video_frames", frames):
            decode = ControlClipDecode("clip.mp4", max_frames=7)
            released.release(3)
            self.assertEqual(decode.wait(3), 3)
            self.assertEqual(decode.source_hw, (4, 6))
            early = decode.frames(0, 3)
            released.release(9)
            self.assertEqual(decode.wait(), 7)
            decode.close()
        expected = clip[:7].permute(3, 0, 1, 2)
        self.assertTrue(torch.equal(early, expected[:, :3]))
        self.assertTrue(torch.equal(decode.frames(0, 7), expected))

        short_clip = torch.zeros((17, 512, 512, 3), dtype=torch.uint8)

        def short_frames(path, max_frames):
            yield from short_clip.numpy()[:max_frames]

        with mock.patch.object(control_clip, "iter_video_frames", short_frames):
            short_decode = ControlClipDecode("short.mp4", max_frames=601)
            self.assertEqual(short_decode.wait(), 17)
            sliced = short_decode.frames(0, 17)
            self.assertLessEqual(sliced.untyped_storage().nbytes(), 32 << 20)
            short_decode.close()

        frame_512 = torch.full((512, 512, 3), 7, dtype=torch.uint8).numpy()

        def long_frames(path, max_frames):
            for _ in range(min(65, max_frames)):
                yield frame_512

        empty_bytes: list[int] = []
        orig_empty = control_clip.torch.empty

        def record_empty(size, *args, **kwargs):
            tensor = orig_empty(size, *args, **kwargs)
            empty_bytes.append(tensor.untyped_storage().nbytes())
            return tensor

        with (
            mock.patch.object(control_clip, "iter_video_frames", long_frames),
            mock.patch.object(control_clip.torch, "empty", side_effect=record_empty),
        ):
            long_decode = ControlClipDecode("long.mp4", max_frames=65)
            self.assertEqual(long_decode.wait(), 65)
            long_sliced = long_decode.frames(0, 65)
            self.assertEqual(long_sliced.untyped_storage().nbytes(), 65 * 512 * 512 * 3)
            self.assertEqual(empty_bytes, [])
            long_decode.close()

        tiny_clip = torch.zeros((5, 32, 32, 3), dtype=torch.uint8)

        def tiny_frames(path, max_frames):
            yield from tiny_clip.numpy()[:max_frames]

        tiny_vae = AutoencoderKLWan(
            WanVAEConfig(
                arch_config=WanVAEArchConfig(
                    base_dim=8,
                    z_dim=4,
                    dim_mult=(1, 2, 2, 2),
                    num_res_blocks=1,
                    latents_mean=(0.0,) * 4,
                    latents_std=(1.0,) * 4,
                    is_residual=True,
                    in_channels=12,
                    out_channels=12,
                    patch_size=2,
                )
            )
        ).eval()
        with mock.patch.object(control_clip, "iter_video_frames", tiny_frames):
            tiny_decode = ControlClipDecode("tiny.mp4", max_frames=601)
            try:
                _, compact = encode_decoding_control_latent(
                    tiny_vae, tiny_decode, fit=None, device=torch.device("cpu")
                )
            finally:
                tiny_decode.close()
        self.assertEqual(
            compact.untyped_storage().nbytes(), compact.numel() * compact.element_size()
        )

    @_fails_if_hung
    def test_decode_failure_reaches_the_reader(self):
        def frames(path, max_frames):
            yield torch.zeros((4, 6, 3), dtype=torch.uint8).numpy()
            raise OSError("truncated file")

        with mock.patch.object(control_clip, "iter_video_frames", frames):
            decode = ControlClipDecode("clip.mp4", max_frames=5)
            with self.assertRaisesRegex(OSError, "truncated file"):
                decode.wait(2)
            decode.close()

    @_fails_if_hung
    def test_a_url_clip_is_fetched_once_and_its_copy_lasts_until_close(self):
        url = "https://example.com/control.mp4"
        events = []

        @contextmanager
        def fetched(video):
            events.append(("fetch", video))
            yield "/staged/video.mp4"
            events.append(("release", video))

        def frames(path, max_frames):
            events.append(("decode", path))
            yield torch.zeros((4, 6, 3), dtype=torch.uint8).numpy()

        with (
            mock.patch.object(control_clip, "local_video_path", fetched),
            mock.patch.object(control_clip, "iter_video_frames", frames),
        ):
            decode = ControlClipDecode(url, max_frames=5)
            self.assertEqual(decode.wait(), 1)
            # The decode has ended and the copy is still there for the frame-rate probe.
            self.assertEqual(decode.local_path, "/staged/video.mp4")
            self.assertEqual(events, [("fetch", url), ("decode", "/staged/video.mp4")])
            decode.close()
        self.assertEqual(events[2:], [("release", url)])

    def test_the_control_encode_streams_only_with_the_vae_feature_cache(self):
        vae = SimpleNamespace(use_feature_cache=True)
        self.assertTrue(streams_control_encode(vae))
        vae.use_feature_cache = False
        self.assertFalse(streams_control_encode(vae))

    @_fails_if_hung
    def test_encode_of_a_decoding_clip_matches_the_finished_clip(self):
        torch.manual_seed(0)
        vae = AutoencoderKLWan(
            WanVAEConfig(
                arch_config=WanVAEArchConfig(
                    base_dim=8,
                    z_dim=4,
                    dim_mult=(1, 2, 2, 2),
                    num_res_blocks=1,
                    latents_mean=(0.0,) * 4,
                    latents_std=(1.0,) * 4,
                    is_residual=True,
                    in_channels=12,
                    out_channels=12,
                    patch_size=2,
                )
            )
        ).eval()
        manifest = parse_cosmos_dreams_manifest(dict(_artifact(), chunk_size=1))
        device = torch.device("cpu")
        # Eleven frames: two whole groups after the first frame, and two left over.
        clip = torch.randint(0, 256, (11, 48, 48, 3), dtype=torch.uint8)
        used = control_frames_used(11, requested_frames=601, manifest=manifest)
        self.assertEqual(used, 9)

        def decoded_frames(path, max_frames):
            yield from clip.numpy()[:max_frames]

        fits = {
            "on canvas": None,
            "resized": lambda frames: direct_resize_control(
                frames, height=32, width=32, hint="depth"
            ),
        }
        for name, fit in fits.items():
            with (
                self.subTest(name),
                mock.patch.object(control_clip, "iter_video_frames", decoded_frames),
            ):
                decode = ControlClipDecode("clip.mp4", max_frames=601)
                latent, frames = encode_decoding_control_latent(
                    vae, decode, fit=fit, device=device, float32_normalization=True
                )
                decode.close()
                whole = clip[:used].permute(3, 0, 1, 2).contiguous()
                whole = whole if fit is None else fit(whole)
                self.assertTrue(torch.equal(frames, whole))
                expected = encode_control_latent(
                    vae, whole, device=device, float32_normalization=True
                )
                self.assertTrue(torch.equal(latent, expected))

        def failing_groups():
            yield torch.zeros((1, 3, 1, 48, 48))
            raise OSError("truncated file")

        with self.assertRaisesRegex(OSError, "truncated file"), torch.no_grad():
            vae.encode_causal_groups(failing_groups())
        self.assertEqual([t for t in vae._enc_feat_map if t is not None], [])

    @_fails_if_hung
    def test_repeated_control_clip_reuses_conditioning_cache(self):
        from sglang.multimodal_gen.runtime.cache.conditioning import ConditioningCache

        class _CountingVae(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    patch_size=None, latents_mean=[0.0], latents_std=[1.0]
                )
                self.use_feature_cache = True
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.calls = 0
                self.z_dim = 1

            def clear_cache(self):
                self._enc_feat_map = []
                self._enc_conv_idx = 0

            def encoder(self, x):
                self.calls += 1
                return x[:, :1, -1:]

            def quant_conv(self, x):
                return torch.cat([x, x], dim=1)

        _CountingVae.causal_prefix_frames = staticmethod(
            AutoencoderKLWan.causal_prefix_frames
        )
        _CountingVae._fresh_feature_cache = AutoencoderKLWan._fresh_feature_cache
        _CountingVae.encode = AutoencoderKLWan.encode
        _CountingVae.encode_causal_groups = AutoencoderKLWan.encode_causal_groups
        _CountingVae._encode_causal_groups = AutoencoderKLWan._encode_causal_groups
        _CountingVae._posterior = AutoencoderKLWan._posterior

        clip = torch.arange(5 * 4 * 4 * 3, dtype=torch.uint8).reshape(5, 4, 4, 3)
        device = torch.device("cpu")
        vae = _CountingVae().eval()
        cache = ConditioningCache(64 * 1024 * 1024)

        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "control.mp4")
            replacement = os.path.join(root, "replacement.mp4")
            with open(path, "wb") as handle:
                handle.write(b"clip-v1")

            def _iter_source(source):
                def _gen(p, max_frames):
                    yield from source.numpy()[:max_frames]

                return _gen

            def run_once(fit, source=clip, clip_path=path):
                with mock.patch.object(
                    control_clip,
                    "iter_video_frames",
                    side_effect=_iter_source(source),
                ):
                    decode = ControlClipDecode(clip_path, max_frames=5)
                    try:
                        with torch.no_grad(), cache.scope():
                            return encode_decoding_control_latent(
                                vae, decode, fit=fit, device=device
                            )
                    finally:
                        decode.close()

            fit_a = functools.partial(
                direct_resize_control, height=4, width=4, hint="edge"
            )
            fit_b = functools.partial(
                direct_resize_control, height=2, width=2, hint="edge"
            )
            first_latent, first_frames = run_once(fit_a)
            self.assertEqual((vae.calls, cache.hits), (2, 0))
            second_latent, second_frames = run_once(fit_a)
            self.assertEqual((vae.calls, cache.hits), (2, 1))
            self.assertTrue(torch.equal(first_latent, second_latent))
            self.assertTrue(torch.equal(first_frames, second_frames))
            # Different fit geometry misses the cache and encodes once.
            run_once(fit_b)
            self.assertEqual((vae.calls, cache.hits), (4, 1))
            # Unused trailing frames past max_frames reuse the cached prefix entry.
            extended = torch.cat(
                [clip, torch.full((4, 4, 4, 3), 255, dtype=torch.uint8)], dim=0
            )
            long_path = os.path.join(root, "control_long.mp4")
            with open(long_path, "wb") as handle:
                handle.write(b"clip-v1-with-trailing-frames")
            suffix_latent, _ = run_once(fit_a, source=extended, clip_path=long_path)
            self.assertEqual((vae.calls, cache.hits), (4, 2))
            self.assertTrue(torch.equal(first_latent, suffix_latent))
            # Atomic file replacement after decode starts must not poison the cache.
            clip_v2 = torch.full_like(clip, 200)
            with mock.patch.object(
                control_clip,
                "iter_video_frames",
                side_effect=_iter_source(clip),
            ):
                replaced_decode = ControlClipDecode(path, max_frames=5)
                replaced_decode.wait(5)
            with open(replacement, "wb") as handle:
                handle.write(b"clip-v2")
            os.replace(replacement, path)
            try:
                with torch.no_grad(), cache.scope():
                    stale_check_latent, _ = encode_decoding_control_latent(
                        vae, replaced_decode, fit=fit_a, device=device
                    )
            finally:
                replaced_decode.close()
            self.assertEqual((vae.calls, cache.hits), (4, 3))
            self.assertTrue(torch.equal(stale_check_latent, first_latent))
            updated_latent, _ = run_once(fit_a, source=clip_v2)
            self.assertEqual((vae.calls, cache.hits), (6, 3))
            self.assertFalse(torch.equal(updated_latent, first_latent))

        # In-memory clips without a staged file still hit @cached_vae_encode.
        mem_vae = _CountingVae().eval()
        mem_cache = ConditioningCache(64 * 1024 * 1024)
        mem_frames = clip.permute(3, 0, 1, 2).contiguous()

        class _MemClip:
            def wait(self, frames=None):
                return 5 if frames is None else min(frames, 5)

            def frames(self, start, end):
                return mem_frames[:, start:end]

        with torch.no_grad(), mem_cache.scope():
            m1, _ = encode_decoding_control_latent(
                mem_vae, _MemClip(), fit=None, device=device
            )
            self.assertEqual((mem_vae.calls, mem_cache.hits), (2, 0))
            m2, _ = encode_decoding_control_latent(
                mem_vae, _MemClip(), fit=None, device=device
            )
            self.assertEqual((mem_vae.calls, mem_cache.hits), (2, 1))
            self.assertTrue(torch.equal(m1, m2))

        zero_cache = ConditioningCache(0)
        release_tail = threading.Event()
        stalled = False
        first_group_before_eof = False

        class _GatedVae(_CountingVae):
            def encoder(self, x):
                nonlocal first_group_before_eof
                if self.calls == 0:
                    first_group_before_eof = not release_tail.is_set()
                    release_tail.set()
                return super().encoder(x)

        def _gated_frames(p, max_frames):
            nonlocal stalled
            yield clip[0].numpy()
            if not release_tail.wait(timeout=1.0):
                stalled = True
            for frame in clip.numpy()[1:max_frames]:
                yield frame

        zero_vae = _GatedVae().eval()
        with (
            mock.patch.object(
                control_clip, "iter_video_frames", side_effect=_gated_frames
            ),
            mock.patch.object(
                transfer_stage,
                "_frame_digest",
                wraps=transfer_stage._frame_digest,
            ) as digest_spy,
        ):
            zero_decode = ControlClipDecode("gated.mp4", max_frames=5)
            try:
                with torch.no_grad(), zero_cache.scope():
                    zero_latent, zero_frames = encode_decoding_control_latent(
                        zero_vae, zero_decode, fit=fit_a, device=device
                    )
            finally:
                zero_decode.close()
        self.assertFalse(stalled)
        self.assertTrue(first_group_before_eof)
        digest_spy.assert_not_called()
        self.assertEqual(zero_vae.calls, 2)
        self.assertTrue(torch.equal(zero_latent, first_latent))
        self.assertTrue(torch.equal(zero_frames, first_frames))

        long_clip = (
            (torch.arange(9 * 4 * 4 * 3) % 256).to(torch.uint8).reshape(9, 4, 4, 3)
        )
        fit_sizes: list[int] = []

        def recording_fit(group):
            fit_sizes.append(int(group.shape[1]))
            return resize_center_crop_uint8(group, height=4, width=4)

        chunked_vae = _CountingVae().eval()
        chunked_cache = ConditioningCache(64 * 1024 * 1024)
        for _ in range(2):
            with mock.patch.object(
                control_clip,
                "iter_video_frames",
                side_effect=_iter_source(long_clip),
            ):
                long_decode = ControlClipDecode("long.mp4", max_frames=9)
                try:
                    with torch.no_grad(), chunked_cache.scope():
                        chunked_latent, chunked_frames = encode_decoding_control_latent(
                            chunked_vae,
                            long_decode,
                            fit=recording_fit,
                            device=device,
                        )
                finally:
                    long_decode.close()
        self.assertEqual(fit_sizes, [1, 4, 4, 1, 4, 4])
        self.assertEqual((chunked_vae.calls, chunked_cache.hits), (3, 1))
        self.assertTrue(
            torch.equal(
                chunked_frames,
                resize_center_crop_uint8(
                    long_clip.permute(3, 0, 1, 2).contiguous(), height=4, width=4
                ),
            )
        )
        self.assertEqual(tuple(chunked_latent.shape), (1, 1, 3, 4, 4))

    def test_long_prompt_is_truncated_like_training(self):
        tokenizer = _FakeTokenizer()
        tokenizer.template_ids = list(range(5000))
        ids, _ = tokenize_dreams_prompt(
            tokenizer,
            "x" * 10,
            device=torch.device("cpu"),
            system_prompt=TRANSFER_SYSTEM_PROMPT,
        )
        self.assertEqual(ids.shape[1], 4096 + 2)
        self.assertEqual(ids[0, -2:].tolist(), [7, 9])


class TestTransferPrompt(unittest.TestCase):
    def test_plain_prompt_gets_training_metadata_and_emphasis(self):
        prompt = format_transfer_prompt(
            "A red car drives through the rain.",
            hint="depth",
            fps=30,
            num_frames=61,
            height=480,
            width=832,
            emphasize_control=True,
        )
        expected = (
            "A red car drives through the rain. The video is 2.0 seconds long and is of 30 FPS. "
            "This video is of 480x832 resolution."
            + CONTROL_EMPHASIS_TEMPLATE.format(hint="depth")
        )
        self.assertEqual(prompt, expected)

    def test_plain_prompt_without_emphasis_and_empty_prompt(self):
        prompt = format_transfer_prompt(
            "A cat",
            hint="edge",
            fps=24,
            num_frames=49,
            height=480,
            width=832,
            emphasize_control=False,
        )
        self.assertEqual(
            prompt,
            "A cat. The video is 2.0 seconds long and is of 24 FPS. This video is of 480x832 resolution.",
        )
        empty = format_transfer_prompt(
            "",
            hint="edge",
            fps=24,
            num_frames=49,
            height=480,
            width=832,
            emphasize_control=False,
        )
        self.assertTrue(empty.startswith("The video is 2.0 seconds long"))

    def test_json_prompt_gets_metadata_fields(self):
        prompt = format_transfer_prompt(
            '{"actions": [{"description": "A cat sits."}]}',
            hint="seg",
            fps=30,
            num_frames=61,
            height=480,
            width=832,
            emphasize_control=False,
        )
        self.assertEqual(
            prompt,
            '{"actions": [{"description": "A cat sits."}], "duration": "2s", "fps": 30.0, '
            '"resolution": {"H": 480, "W": 832}, "aspect_ratio": "16,9"}',
        )
        with self.assertRaises(ValueError):
            format_transfer_prompt(
                "x",
                hint="edge",
                fps=0,
                num_frames=49,
                height=480,
                width=832,
                emphasize_control=False,
            )

    def test_tokenizer_uses_transfer_system_prompt(self):
        tokenizer = _FakeTokenizer()
        ids, mask = tokenize_dreams_prompt(
            tokenizer,
            "hello",
            device=torch.device("cpu"),
            system_prompt=TRANSFER_SYSTEM_PROMPT,
        )
        conversation = tokenizer.conversations[0]
        self.assertEqual(
            conversation[0], {"role": "system", "content": TRANSFER_SYSTEM_PROMPT}
        )
        self.assertEqual(conversation[1], {"role": "user", "content": "hello"})
        self.assertEqual(ids.tolist(), [[1, 2, 3, 7, 9]])
        self.assertTrue(bool(mask.all()))


class TestTransferPositionIds(unittest.TestCase):
    def test_vision_only_ids_share_frame_time_and_reset_space(self):
        ids = build_cosmos_dreams_position_ids(
            frame_start=5,
            num_frames=2,
            grid_h=2,
            grid_w=3,
            text_length=10,
            temporal_modality_margin=100,
            fps=24.0,
            base_fps=24.0,
            temporal_compression_factor=4,
            action_tokens_per_frame=0,
            null_action_frames=(),
            device=torch.device("cpu"),
        )
        self.assertEqual(tuple(ids.shape), (3, 12))
        self.assertEqual(ids[0, :6].tolist(), [115.0] * 6)
        self.assertEqual(ids[0, 6:].tolist(), [116.0] * 6)
        self.assertEqual(ids[1, :6].tolist(), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        self.assertEqual(ids[2, :6].tolist(), [0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
        with self.assertRaises(ValueError):
            build_cosmos_dreams_position_ids(
                frame_start=0,
                num_frames=1,
                grid_h=1,
                grid_w=1,
                text_length=1,
                temporal_modality_margin=0,
                fps=24.0,
                base_fps=24.0,
                temporal_compression_factor=4,
                action_tokens_per_frame=0,
                null_action_frames=(0,),
                device=torch.device("cpu"),
            )


class TestTransferRegistryAndConfig(unittest.TestCase):
    def test_pipeline_is_discoverable_and_paths_resolve(self):
        _discover_and_register_pipelines()
        self.assertIn("Cosmos3NanoSimTransferPipeline", _PIPELINE_REGISTRY)
        for model_path in (
            "nvidia/Cosmos3-Nano-Sim-Transfer",
            "/models/Cosmos3-Nano-Sim-Transfer",
            # pre-rename id of the same Hub repo
            "nvidia/Cosmos3-Nano-Sim-Depth",
            "/models/Cosmos3-Nano-Sim-Depth",
        ):
            with self.subTest(model_path=model_path):
                config_info = _get_config_info(model_path)
                self.assertIs(
                    config_info.pipeline_config_cls, CosmosDreamsTransferConfig
                )
                self.assertIs(
                    config_info.sampling_param_cls, CosmosDreamsTransferSamplingParams
                )

    def test_class_name_detectors_stay_disjoint(self):
        expectations = {
            "Cosmos3NanoSimTransferPipeline": CosmosDreamsTransferConfig,
            "CosmosDreamsPipeline": CosmosDreamsConfig,
        }
        for class_name, config_cls in expectations.items():
            with self.subTest(class_name=class_name):
                with mock.patch(
                    "sglang.multimodal_gen.registry.maybe_download_model_index",
                    return_value={"_class_name": class_name},
                ):
                    # Resolution is cached per path, so each class needs its own.
                    config_info = _get_config_info(f"acme/renamed-{class_name.lower()}")
                self.assertIs(config_info.pipeline_config_cls, config_cls)

    def test_config_flags_and_mode_check(self):
        config = CosmosDreamsTransferConfig()
        self.assertEqual(config.conditioning_mode, "control_video")
        self.assertEqual(config.transformer_class_override, "CosmosDreamsTransformer")
        self.assertTrue(config.use_system_prompt)
        self.assertEqual(config.canvas_tier, "480")
        self.assertFalse(config.supports_action_endpoint())
        with mock.patch(
            "sglang.multimodal_gen.configs.pipeline_configs.cosmos_dreams._transformer_config",
            return_value={"cosmos3_nano_sim_bimanual": _artifact()},
        ):
            with self.assertRaises(ValueError):
                CosmosDreamsConfig()._validate_checkpoint("/models/transfer")

    def test_frame_rounding_follows_the_chunk_partition(self):
        config = CosmosDreamsTransferConfig()
        self.assertEqual(
            [config.adjust_num_frames(n) for n in (1, 9, 17, 61, 65, 601)],
            [17, 17, 17, 49, 65, 593],
        )
        for count in (17, 49, 65, 593):
            self.assertEqual(
                align_pixel_frames_to_chunks(
                    count, temporal_compression_factor=4, chunk_size=4
                ),
                count,
            )
        # The warmup residency ladder cannot halve 17 frames: the next fixed
        # point below would be a single frame, which this pipeline rejects.
        server_args = SimpleNamespace(pipeline_config=config)
        self.assertEqual(_lighter_valid_num_frames(server_args, 17), 17)
        self.assertEqual(_lighter_valid_num_frames(server_args, 49), 17)

    def test_transfer_takes_no_image_so_warmup_probes_can_be_rebuilt(self):
        # The auto-residency probe rebuilds warmup params with dataclasses.replace,
        # which re-runs validation; a TI2V task type made warmup attach an image.
        self.assertFalse(CosmosDreamsTransferConfig().task_type.accepts_image_input())
        params = CosmosDreamsTransferSamplingParams(num_frames=17)
        self.assertEqual(replace(params, num_frames=9).num_frames, 9)
        params.image_path = ["/tmp/warmup.png"]  # attribute write skips validation
        with self.assertRaisesRegex(ValueError, "image_path is not supported"):
            replace(params, num_frames=9)


class TestTransferSamplingParams(unittest.TestCase):
    def test_defaults_and_control_resolution(self):
        params = CosmosDreamsTransferSamplingParams(
            prompt="a street", control_path="edge.mp4", control_hint="edge"
        )
        self.assertEqual(params.resolved_control_path, "edge.mp4")
        self.assertEqual(params.resolved_control_hint, "edge")
        self.assertEqual(params.num_frames, 601)
        self.assertEqual(params.fps, 24)
        self.assertEqual(params.supported_resolutions[0], (832, 480))
        self.assertIsNone(params.emphasize_control_in_prompt)
        self.assertFalse(params.canvas_from_control)
        self.assertFalse(params.is_explicit("fps"))
        self.assertIn(
            "emphasize_control_in_prompt",
            CosmosDreamsTransferSamplingParams.video_request_extra_fields(),
        )

    def test_rejects_unsupported_requests(self):
        base = {
            "prompt": "a street",
            "control_path": "edge.mp4",
            "control_hint": "edge",
        }
        # Default construction must work (offload planning instantiates the class);
        # the control input becomes mandatory at request validation.
        defaults = CosmosDreamsTransferSamplingParams()
        with self.assertRaises(ValueError):
            _ = defaults.resolved_control_path
        rejected = (
            {"control_path": ["a.mp4", "b.mp4"], "control_hint": ["edge", "depth"]},
            {"control_hint": None},
            {"control_hint": "lidar"},
            {"image_path": "first.png"},
            {"video_path": "source.mp4"},
            {"action_mode": "forward_dynamics"},
            {"sound_duration": 1.0},
            {"num_first_chunk_conditional_frames": 1},
            {"control_guidance": 2.0},
            {"num_frames": 1},
            {"emphasize_control_in_prompt": "yes"},
        )
        for overrides in rejected:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    CosmosDreamsTransferSamplingParams(**{**base, **overrides})


class TestTransferDirectResize(unittest.TestCase):
    """The Oct 2026 Transfer export trained on whole frames resized onto the nearest
    canvas (no reflection padding); preprocessing must follow that recipe."""

    def test_canvas_selection_minimizes_distortion_within_three_percent(self):
        cases = {
            (1080, 1920): (832, 480, 0.0256),
            (720, 1280): (832, 480, 0.0256),
            (384, 384): (640, 640, 0.0),
            (216, 384): (832, 480, 0.0256),
            (480, 640): (736, 544, 0.0147),
            (1920, 1080): (480, 832, 0.0256),
        }
        for (height, width), (canvas_w, canvas_h, distortion) in cases.items():
            with self.subTest(size=(height, width)):
                got_w, got_h, got_d = select_direct_canvas(
                    height=height, width=width, tier="480"
                )
                self.assertEqual((got_w, got_h), (canvas_w, canvas_h))
                self.assertAlmostEqual(got_d, distortion, places=3)
        with self.assertRaisesRegex(ValueError, "distorts the aspect"):
            select_direct_canvas(height=1080, width=2560, tier="480")
        with self.assertRaisesRegex(ValueError, "distorts the aspect"):
            check_direct_distortion(source_hw=(384, 384), canvas_hw=(480, 832))
        self.assertAlmostEqual(
            transfer_scale_ratio((216, 384), (480, 832)), 1.0256, places=3
        )
        with self.assertRaises(ValueError):
            select_direct_canvas(height=100, width=100, tier="360")

    def test_direct_resize_follows_modality_interpolation(self):
        labels = torch.zeros((3, 2, 8, 8), dtype=torch.uint8)
        labels[:, :, :, 4:] = 200
        labels[1, :, 2:6, :] = 77
        seg = direct_resize_control(labels, height=6, width=12, hint="seg")
        self.assertEqual(seg.dtype, torch.uint8)
        self.assertEqual(seg.shape, (3, 2, 6, 12))
        self.assertEqual(set(seg.unique().tolist()), {0, 77, 200})
        depth = direct_resize_control(labels, height=6, width=12, hint="depth")
        self.assertEqual(depth.dtype, torch.float32)
        self.assertTrue(((depth != depth.round()) & (depth > 0)).any())
        blur = direct_resize_control(labels, height=6, width=12, hint="blur")
        self.assertEqual(blur.dtype, torch.uint8)
        same = direct_resize_control(labels, height=8, width=8, hint="edge")
        self.assertTrue(torch.equal(same, labels))
        with self.assertRaises(ValueError):
            direct_resize_control(labels[0], height=6, width=12, hint="seg")

    def test_output_restore_resizes_each_panel_and_pads_odd_sizes(self):
        video = torch.rand((1, 3, 5, 480, 832 * 2))
        restored = restore_transfer_output_size(
            video, original_hw=(216, 384), model_hw=(480, 832)
        )
        self.assertEqual(restored.shape, (1, 3, 5, 216, 384 * 2))
        odd = restore_transfer_output_size(
            video[..., :832], original_hw=(215, 383), model_hw=(480, 832)
        )
        self.assertEqual(odd.shape, (1, 3, 5, 216, 384))
        torch.testing.assert_close(odd[..., 215, :], odd[..., 214, :])
        self.assertIs(
            restore_transfer_output_size(
                video, original_hw=(480, 832), model_hw=(480, 832)
            ),
            video,
        )
        with self.assertRaises(ValueError):
            restore_transfer_output_size(
                video, original_hw=(216, 384), model_hw=(480, 800)
            )

    def test_only_a_composed_display_keeps_the_mp4_until_after_the_decode(self):
        stage = CosmosDreamsTransferDecodingStage.__new__(
            CosmosDreamsTransferDecodingStage
        )
        stage.vae = SimpleNamespace(supports_decode_on_frames=True)
        stage.sound_tokenizer = None
        stage._guardrails = False

        def batch(**display):
            options = dict(show_control_condition=False, transfer_output_size="model")
            return SimpleNamespace(
                latents=torch.zeros(1, 4, 5, 6, 8),
                extra={"transfer_plan": {"total_frames": 17}},
                sampling_params=SimpleNamespace(**options | display),
                action_latents=None,
                audio_latents=None,
                use_guardrails=None,
            )

        stages = (
            "sglang.multimodal_gen.runtime.pipelines_core.stages."
            "model_specific_stages.cosmos3"
        )
        with mock.patch(
            f"{stages}.streamed_video_output_path", return_value="/tmp/transfer.mp4"
        ):
            stream = stage._encode_while_decoding(batch(), SimpleNamespace())
            self.assertEqual(stream.save_file_path, "/tmp/transfer.mp4")
            for display in (
                dict(show_control_condition=True),
                dict(transfer_output_size="original"),
            ):
                with self.subTest(display):
                    self.assertIsNone(
                        stage._encode_while_decoding(
                            batch(**display), SimpleNamespace()
                        )
                    )

    def test_uncached_streamed_save_fallback_normalizes_once(self):
        from sglang.multimodal_gen.configs.task_type import DataType
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
            cosmos3,
        )

        raw = torch.linspace(-1.0, 1.0, 1 * 3 * 5 * 24 * 24).reshape(1, 3, 5, 24, 24)
        expected = (raw * 0.5 + 0.5).clamp(0, 1).float()

        class _FailingWriter:
            def write(self, chunk):
                raise RuntimeError("encoder write failed")

            def abort(self):
                pass

        for mode, opener in (
            ("open_none", lambda *_args, **_kwargs: None),
            ("write_error", lambda *_args, **_kwargs: _FailingWriter()),
        ):
            with self.subTest(mode=mode):
                decoded = raw.clone()

                class _UncachedVae(torch.nn.Module):
                    use_feature_cache = False
                    supports_decode_on_frames = True

                    def __init__(self):
                        super().__init__()
                        self.param = torch.nn.Parameter(torch.zeros(1))
                        self.config = SimpleNamespace(scaling_factor=1.0)

                    def decode(self, z, on_frames=None):
                        if on_frames is not None:
                            on_frames(decoded)
                        return decoded

                stage = CosmosDreamsTransferDecodingStage.__new__(
                    CosmosDreamsTransferDecodingStage
                )
                stage.vae = _UncachedVae()
                stage._latents_mean = stage._latents_std = None
                stage._guardrails = False
                stage.sound_tokenizer = None
                stage.use_declared_component = lambda **_kwargs: contextmanager(
                    lambda: (yield)
                )()
                stage.log_info = stage.log_debug = lambda *_args, **_kwargs: None
                batch = SimpleNamespace(
                    latents=torch.zeros(1, 4, 2, 3, 3),
                    data_type=DataType.VIDEO,
                    action_latents=None,
                    audio_latents=None,
                    use_guardrails=False,
                    fps=24,
                    num_frames=5,
                    output_compression=None,
                    x264_preset=None,
                    extra={"transfer_plan": {"total_frames": 5}},
                    sampling_params=SimpleNamespace(
                        quality="exact",
                        show_control_condition=False,
                        show_input=False,
                        transfer_output_size="model",
                    ),
                    metrics=None,
                    rollout_trajectory_data=None,
                )
                with (
                    mock.patch.object(
                        cosmos3, "streamed_video_output_path", return_value="/tmp/t.mp4"
                    ),
                    mock.patch(
                        "sglang.multimodal_gen.runtime.postprocess.video.encoder.CudaVideoEncoder.open",
                        side_effect=opener,
                    ),
                ):
                    result = stage.forward(batch, SimpleNamespace())
                self.assertIsNone(result.output_file_paths)
                self.assertTrue(torch.equal(result.output, expected))

    def test_config_mode_and_control_sentence_default(self):
        config = CosmosDreamsTransferConfig()
        self.assertEqual(config.transfer_resize_mode, "direct_resize")
        self.assertIs(config.emphasize_control_default, False)
        config.update_pipeline_config({"transfer_resize_mode": "center_crop"})
        self.assertIsNone(config.emphasize_control_default)
        bad = CosmosDreamsTransferConfig()
        bad.update_pipeline_config({"transfer_resize_mode": "pad"})
        with self.assertRaisesRegex(ValueError, "transfer_resize_mode"):
            bad.update_config_from_dict({})

    def test_output_size_request_field(self):
        params = CosmosDreamsTransferSamplingParams(
            prompt="x",
            control_path="depth.mp4",
            control_hint="depth",
            transfer_output_size="original",
        )
        self.assertEqual(params.transfer_output_size, "original")
        self.assertIn(
            "transfer_output_size",
            CosmosDreamsTransferSamplingParams.video_request_extra_fields(),
        )
        with self.assertRaisesRegex(ValueError, "transfer_output_size"):
            CosmosDreamsTransferSamplingParams(
                prompt="x",
                control_path="depth.mp4",
                control_hint="depth",
                transfer_output_size="source",
            )
        legacy = CosmosDreamsTransferConfig()
        legacy.update_pipeline_config({"transfer_resize_mode": "center_crop"})
        with self.assertRaisesRegex(ValueError, "directly resized"):
            params._validate_with_pipeline_config(legacy)
        params._validate_with_pipeline_config(CosmosDreamsTransferConfig())

    def test_control_normalization_order_follows_the_recipe(self):
        pixels = torch.tensor([[[[100.4, 255.0]]]], dtype=torch.float32)
        direct = normalize_control_pixels(
            pixels, dtype=torch.bfloat16, float32_first=True
        )
        legacy = normalize_control_pixels(
            pixels, dtype=torch.bfloat16, float32_first=False
        )
        self.assertEqual(direct.dtype, torch.bfloat16)
        self.assertEqual(
            direct[..., 0].item(),
            (torch.tensor(100.4 / 127.5 - 1.0)).to(torch.bfloat16).item(),
        )
        self.assertEqual(
            legacy[..., 0].item(),
            (torch.tensor(100.4).to(torch.bfloat16) / 127.5 - 1.0).item(),
        )
        self.assertAlmostEqual(direct[..., 1].item(), 1.0)
        self.assertAlmostEqual(legacy[..., 1].item(), 1.0)


if __name__ == "__main__":
    unittest.main()
