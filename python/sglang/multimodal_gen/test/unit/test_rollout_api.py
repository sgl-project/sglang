"""Unit tests for the rollout generate API (serialization, io_struct, rollout_api)."""

import types
import unittest

import torch
from fastapi import HTTPException

from sglang.multimodal_gen.runtime.entrypoints.post_training.utils import (
    _maybe_deserialize,
    _maybe_serialize,
    bytes_to_tensor,
    tensor_to_bytes,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
    RolloutDebugTensors,
    RolloutDenoisingEnv,
    RolloutDitTrajectory,
    RolloutTrajectoryData,
    concat_rollout_trajectory_data,
    slice_rollout_trajectory_range,
)


class TestTensorToBytesRoundtrip(unittest.TestCase):
    def _roundtrip(self, t: torch.Tensor):
        encoded = tensor_to_bytes(t)
        self.assertIsInstance(encoded, bytes)
        decoded = bytes_to_tensor(encoded)
        self.assertTrue(
            torch.equal(t, decoded), f"Mismatch for shape={t.shape} dtype={t.dtype}"
        )

    def test_float32_1d(self):
        self._roundtrip(torch.randn(16))

    def test_float32_nd(self):
        self._roundtrip(torch.randn(2, 4, 8, 8))

    def test_float16(self):
        self._roundtrip(torch.randn(3, 5).half())

    def test_int64(self):
        self._roundtrip(torch.arange(10))

    def test_bool(self):
        self._roundtrip(torch.tensor([True, False, True]))

    def test_scalar(self):
        self._roundtrip(torch.tensor(3.14))

    def test_empty(self):
        self._roundtrip(torch.empty(0))

    def test_cuda_tensor_moves_to_cpu(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        t = torch.randn(4, device="cuda")
        encoded = tensor_to_bytes(t)
        decoded = bytes_to_tensor(encoded)
        self.assertTrue(torch.equal(t.cpu(), decoded))

    def test_non_contiguous(self):
        t = torch.randn(4, 6)[:, ::2]
        self.assertFalse(t.is_contiguous())
        self._roundtrip(t.contiguous())
        decoded = bytes_to_tensor(tensor_to_bytes(t))
        self.assertTrue(torch.equal(t.contiguous(), decoded))

    def test_grad_tensor_detaches(self):
        t = torch.randn(3, requires_grad=True)
        encoded = tensor_to_bytes(t)
        decoded = bytes_to_tensor(encoded)
        self.assertFalse(decoded.requires_grad)
        self.assertTrue(torch.equal(t.detach(), decoded))


class TestMaybeSerialize(unittest.TestCase):
    def test_tensor(self):
        t = torch.randn(2, 3)
        result = _maybe_serialize(t)
        self.assertIsInstance(result, dict)
        self.assertTrue(result["__tensor__"])
        self.assertEqual(result["shape"], [2, 3])
        self.assertEqual(result["dtype"], "torch.float32")
        decoded = bytes_to_tensor(result["data"])
        self.assertTrue(torch.equal(t, decoded))

    def test_dict_with_tensors(self):
        d = {"a": torch.tensor([1.0]), "b": "hello", "c": 42}
        result = _maybe_serialize(d)
        self.assertIsInstance(result, dict)
        self.assertTrue(result["a"]["__tensor__"])
        self.assertEqual(result["b"], "hello")
        self.assertEqual(result["c"], 42)

    def test_list_with_tensors(self):
        lst = [torch.tensor(1.0), "text", torch.tensor(2.0)]
        result = _maybe_serialize(lst)
        self.assertIsInstance(result, list)
        self.assertTrue(result[0]["__tensor__"])
        self.assertEqual(result[1], "text")
        self.assertTrue(result[2]["__tensor__"])

    def test_nested_structure(self):
        nested = {
            "level1": {"level2": [torch.tensor(1.0), {"level3": torch.tensor(2.0)}]}
        }
        result = _maybe_serialize(nested)
        self.assertTrue(result["level1"]["level2"][0]["__tensor__"])
        self.assertTrue(result["level1"]["level2"][1]["level3"]["__tensor__"])

    def test_none_passthrough(self):
        self.assertIsNone(_maybe_serialize(None))

    def test_plain_values_passthrough(self):
        self.assertEqual(_maybe_serialize(42), 42)
        self.assertEqual(_maybe_serialize("hello"), "hello")
        self.assertAlmostEqual(_maybe_serialize(3.14), 3.14)

    def test_tuple_becomes_list(self):
        result = _maybe_serialize((torch.tensor(1.0), 2))
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)


from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
    _build_response,
    _serialize_rollout_trajectory,
)


class TestSerializeRolloutTrajectory(unittest.TestCase):
    def test_none_input(self):
        log_probs, debug, env, dit_traj = _serialize_rollout_trajectory(None)
        self.assertIsNone(log_probs)
        self.assertIsNone(debug)
        self.assertIsNone(env)
        self.assertIsNone(dit_traj)

    def test_log_probs_only(self):
        rtd = RolloutTrajectoryData(
            rollout_log_probs=torch.tensor([-1.0, -2.0]),
        )
        log_probs, debug, env, dit_traj = _serialize_rollout_trajectory(rtd)
        self.assertIsNotNone(log_probs)
        self.assertTrue(log_probs["__tensor__"])
        self.assertIsNone(debug)
        self.assertIsNone(env)
        self.assertIsNone(dit_traj)

    def test_log_probs_none_in_rtd(self):
        rtd = RolloutTrajectoryData(rollout_log_probs=None)
        log_probs, debug, env, dit_traj = _serialize_rollout_trajectory(rtd)
        self.assertIsNone(log_probs)
        self.assertIsNone(debug)
        self.assertIsNone(env)
        self.assertIsNone(dit_traj)

    def test_with_debug_tensors(self):
        dt = RolloutDebugTensors(
            rollout_variance_noises=torch.randn(2, 5, 4, 8, 8),
            rollout_prev_sample_means=torch.randn(2, 5, 4, 8, 8),
            rollout_noise_std_devs=torch.randn(2, 5, 1),
            rollout_model_outputs=torch.randn(2, 5, 4, 8, 8),
        )
        rtd = RolloutTrajectoryData(
            rollout_log_probs=torch.tensor([-0.5, -0.6]),
            rollout_debug_tensors=dt,
        )
        log_probs, debug, env, dit_traj = _serialize_rollout_trajectory(rtd)
        self.assertIsNotNone(log_probs)
        self.assertIsNotNone(debug)
        self.assertIsNone(env)
        self.assertIsNone(dit_traj)
        self.assertIn("rollout_variance_noises", debug)
        self.assertIn("rollout_prev_sample_means", debug)
        self.assertIn("rollout_noise_std_devs", debug)
        self.assertIn("rollout_model_outputs", debug)
        self.assertTrue(debug["rollout_variance_noises"]["__tensor__"])

    def test_debug_tensors_with_none_fields(self):
        dt = RolloutDebugTensors(
            rollout_variance_noises=None,
            rollout_prev_sample_means=torch.randn(1, 2, 4, 4, 4),
            rollout_noise_std_devs=None,
            rollout_model_outputs=None,
        )
        rtd = RolloutTrajectoryData(
            rollout_log_probs=torch.tensor([-0.3]),
            rollout_debug_tensors=dt,
        )
        log_probs, debug, env, dit_traj = _serialize_rollout_trajectory(rtd)
        self.assertIsNotNone(debug)
        self.assertIsNone(debug["rollout_variance_noises"])
        self.assertTrue(debug["rollout_prev_sample_means"]["__tensor__"])
        self.assertIsNone(env)
        self.assertIsNone(dit_traj)

    def test_with_denoising_env(self):
        rtd = RolloutTrajectoryData(
            denoising_env=RolloutDenoisingEnv(
                image_kwargs={"encoder_hidden_states_image": [torch.randn(1, 8)]},
                pos_cond_kwargs={"encoder_hidden_states": torch.randn(1, 8)},
                neg_cond_kwargs={"encoder_hidden_states": torch.randn(1, 8)},
                guidance=torch.tensor([3.5]),
            ),
            dit_trajectory=RolloutDitTrajectory(
                latents=torch.randn(1, 5, 4, 2, 2, 2),
                timesteps=torch.tensor([1.0, 0.75, 0.5, 0.25]),
                sigmas=torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]),
            ),
        )
        _, _, env, dit_traj = _serialize_rollout_trajectory(
            rtd,
            serialized_dit_timesteps=_maybe_serialize(rtd.dit_trajectory.timesteps),
            serialized_dit_sigmas=_maybe_serialize(rtd.dit_trajectory.sigmas),
        )
        self.assertIsNotNone(env)
        self.assertIn("pos_cond_kwargs", env)
        self.assertNotIn("trajectory", env)
        self.assertIsNotNone(dit_traj)
        self.assertIn("latents", dit_traj)
        self.assertIn("timesteps", dit_traj)
        self.assertIn("sigmas", dit_traj)
        self.assertTrue(dit_traj["latents"]["__tensor__"])
        self.assertTrue(dit_traj["timesteps"]["__tensor__"])
        self.assertTrue(dit_traj["sigmas"]["__tensor__"])


class TestBuildResponse(unittest.TestCase):
    def _make_metrics(self, duration_s: float = 1.0):
        return types.SimpleNamespace(total_duration_s=duration_s)

    def test_joint_video_audio_output(self):
        frames = torch.zeros(6, 2, 2, 3, dtype=torch.uint8)
        wave = torch.randn(2, 32)
        batch = OutputBatch(
            output=[(frames.numpy(), wave.numpy())],
            rollout_trajectory_data=RolloutTrajectoryData(
                rollout_log_probs=torch.zeros(1, 2)
            ),
        )
        for rollout in (True, False):
            (response,) = _build_response("av", "prompt", 42, rollout, batch)
            torch.testing.assert_close(
                _maybe_deserialize(response.generated_output), [frames, wave]
            )
            assert (response.rollout_log_probs is not None) == rollout

    def test_minimal_output(self):
        batch = OutputBatch(
            output=torch.randn(1, 3, 1, 64, 64),
            rollout_trajectory_data=RolloutTrajectoryData(
                rollout_log_probs=torch.tensor([0.0]),
            ),
        )
        batch.metrics = self._make_metrics(2.5)
        resps = _build_response("r1", "prompt", 42, True, batch)
        self.assertEqual(len(resps), 1)
        resp = resps[0]
        self.assertEqual(resp.request_id, "r1")
        self.assertEqual(resp.prompt, "prompt")
        self.assertEqual(resp.seed, 42)
        self.assertIsNotNone(resp.generated_output)
        self.assertIsNotNone(resp.rollout_log_probs)
        lp = bytes_to_tensor(resp.rollout_log_probs["data"])
        self.assertEqual(lp.shape, ())
        self.assertAlmostEqual(resp.inference_time_s, 2.5)

    def test_full_response(self):
        batch = OutputBatch(
            output=torch.randn(1, 3, 1, 64, 64),
            rollout_trajectory_data=RolloutTrajectoryData(
                rollout_log_probs=torch.tensor([-0.5]),
            ),
            peak_memory_mb=8192.0,
        )
        batch.metrics = self._make_metrics(5.0)
        resps = _build_response("r2", "test", 99, True, batch)
        self.assertEqual(len(resps), 1)
        resp = resps[0]
        self.assertIsNotNone(resp.rollout_log_probs)
        self.assertIsNone(resp.rollout_debug_tensors)
        self.assertAlmostEqual(resp.peak_memory_mb, 8192.0)

    def test_no_metrics(self):
        batch = OutputBatch(
            output=torch.randn(1, 3, 1, 64, 64),
            rollout_trajectory_data=RolloutTrajectoryData(
                rollout_log_probs=torch.tensor([0.0]),
            ),
        )
        batch.metrics = None
        resp = _build_response("r3", "p", 1, True, batch)[0]
        self.assertIsNone(resp.inference_time_s)

    def test_zero_metrics(self):
        batch = OutputBatch(
            output=torch.randn(1, 3, 1, 64, 64),
            rollout_trajectory_data=RolloutTrajectoryData(
                rollout_log_probs=torch.tensor([0.0]),
            ),
        )
        batch.metrics = self._make_metrics(0.0)
        resp = _build_response("r4", "p", 1, True, batch)[0]
        self.assertIsNone(resp.inference_time_s)

    def test_zero_peak_memory(self):
        batch = OutputBatch(
            output=torch.randn(1, 3, 1, 64, 64),
            peak_memory_mb=0.0,
            rollout_trajectory_data=RolloutTrajectoryData(
                rollout_log_probs=torch.tensor([0.0]),
            ),
        )
        batch.metrics = None
        resp = _build_response("r6", "p", 1, True, batch)[0]
        self.assertIsNone(resp.peak_memory_mb)

    def test_batch_splits_log_probs_and_output(self):
        B, T = 2, 3
        batch = OutputBatch(
            output=torch.randn(B, 1, 8, 8),
            rollout_trajectory_data=RolloutTrajectoryData(
                rollout_log_probs=torch.randn(B, T),
            ),
        )
        batch.metrics = self._make_metrics(1.0)
        resps = _build_response("rb", "p", 0, True, batch)
        self.assertEqual(len(resps), B)
        lp0 = bytes_to_tensor(resps[0].rollout_log_probs["data"])
        lp1 = bytes_to_tensor(resps[1].rollout_log_probs["data"])
        self.assertEqual(lp0.shape, (T,))
        self.assertEqual(lp1.shape, (T,))
        g0 = bytes_to_tensor(resps[0].generated_output["data"])
        g1 = bytes_to_tensor(resps[1].generated_output["data"])
        self.assertEqual(g0.shape, (1, 8, 8))
        self.assertEqual(g1.shape, (1, 8, 8))
        self.assertFalse(torch.equal(g0, g1))

    def test_batch_conditioning_preserves_shared_rope_and_selects_metadata(self):
        # sequence length equals batch size: shape alone cannot identify batch rows
        rope = torch.arange(8).reshape(2, 4)
        cond = {
            "freqs_cis": ((rope, rope), (rope, rope)),
            "freqs_complex": (rope, rope),
            "img_shapes": [[(1, 2, 3)], [(1, 3, 2)]],
            "txt_seq_lens": [5, 7],
            "prompt_embeds": torch.arange(6).reshape(2, 3),
        }
        batch = OutputBatch(
            output=torch.randn(2, 1, 8, 8),
            rollout_trajectory_data=RolloutTrajectoryData(
                denoising_env=RolloutDenoisingEnv(pos_cond_kwargs=cond)
            ),
        )
        for i, response in enumerate(_build_response("r", "p", 0, True, batch)):
            out = _maybe_deserialize(response.denoising_env["pos_cond_kwargs"])
            torch.testing.assert_close(out["freqs_cis"][1][0], rope)
            torch.testing.assert_close(out["freqs_complex"][0], rope)
            torch.testing.assert_close(out["prompt_embeds"], cond["prompt_embeds"][i])
            self.assertEqual(out["txt_seq_lens"], [cond["txt_seq_lens"][i]])
            self.assertEqual(out["img_shapes"], [[list(cond["img_shapes"][i][0])]])

    def test_ragged_captions_round_trip_as_one_list_entry_per_output(self):
        from unittest.mock import patch

        from sglang.multimodal_gen.configs.pipeline_configs import zimage

        config = zimage.ZImagePipelineConfig()
        config.vae_config.post_init()

        def rope(ids):
            return ids, -ids

        def build_cond(seq_lens, *, sharded: bool, prepare_replay: bool):
            embeds = torch.zeros(len(seq_lens), max(seq_lens), 4)
            for row, seq_len in enumerate(seq_lens):
                embeds[row, :seq_len] = float(seq_len)
            batch = types.SimpleNamespace(
                height=208,
                width=272,
                raw_latent_shape=(len(seq_lens), 16, 1, 26, 34),
                did_sp_shard_latents=sharded,
                prompt_embeds=[embeds],
                prompt_seq_lens=[list(seq_lens)],
            )
            cond = config.prepare_pos_cond_kwargs(batch, "cpu", rope, None)
            cond["encoder_hidden_states"] = config.get_pos_prompt_embeds(batch)
            if prepare_replay:
                return config.prepare_rollout_cond_kwargs(batch, cond, rope)
            return cond

        with patch.object(zimage, "get_sp_world_size", return_value=1):
            standalone = [
                build_cond([113], sharded=False, prepare_replay=False),
                build_cond([177], sharded=False, prepare_replay=False),
            ]
            replay_cond = build_cond([113, 177], sharded=False, prepare_replay=True)

        # Verify both dynamic-batch splitting and concat_rollout_trajectory_data
        # preserve per-sample RoPE offsets (129 vs 193) across the 32-token boundary.
        for rtd in (
            RolloutTrajectoryData(
                denoising_env=RolloutDenoisingEnv(pos_cond_kwargs=replay_cond)
            ),
            concat_rollout_trajectory_data(
                [
                    RolloutTrajectoryData(
                        denoising_env=RolloutDenoisingEnv(pos_cond_kwargs=cond)
                    )
                    for cond in standalone
                ]
            ),
        ):
            batch = OutputBatch(
                output=torch.randn(2, 3, 4, 4),
                rollout_trajectory_data=rtd,
            )
            for i, (response, expected_offset) in enumerate(
                zip(_build_response("r", "p", 0, True, batch), (129, 193))
            ):
                out = _maybe_deserialize(response.denoising_env["pos_cond_kwargs"])
                expected = standalone[i]
                torch.testing.assert_close(
                    out["encoder_hidden_states"], expected["encoder_hidden_states"]
                )
                self.assertEqual(
                    out["caption_valid_lens"].item(),
                    expected["caption_valid_lens"].item(),
                )
                self.assertEqual(int(out["freqs_cis"][1][0][0, 0]), expected_offset)
                torch.testing.assert_close(
                    out["freqs_cis"][0][0], expected["freqs_cis"][0][0]
                )
                torch.testing.assert_close(
                    out["freqs_cis"][1][0], expected["freqs_cis"][1][0]
                )

        # At SP=2 the DiT keeps the shared max-length image offset (193) for both rows
        # while each HTTP response still gets its own padded caption RoPE prefix.
        with (
            patch.object(zimage, "get_sp_world_size", return_value=2),
            patch.object(zimage, "get_sp_parallel_rank", return_value=1),
        ):
            sp2_replay = build_cond([113, 177], sharded=True, prepare_replay=True)

        sp2_output = OutputBatch(
            output=torch.randn(2, 3, 4, 4),
            rollout_trajectory_data=RolloutTrajectoryData(
                denoising_env=RolloutDenoisingEnv(pos_cond_kwargs=sp2_replay)
            ),
        )
        for i, response in enumerate(_build_response("r", "p", 0, True, sp2_output)):
            out = _maybe_deserialize(response.denoising_env["pos_cond_kwargs"])
            torch.testing.assert_close(
                out["encoder_hidden_states"], standalone[i]["encoder_hidden_states"]
            )
            self.assertEqual(int(out["freqs_cis"][1][0][0, 0]), 193)
            torch.testing.assert_close(
                out["freqs_cis"][0][0], standalone[i]["freqs_cis"][0][0]
            )
            torch.testing.assert_close(
                out["freqs_cis"][1][0], standalone[1]["freqs_cis"][1][0]
            )

    def test_per_row_rope_out_of_range_raises_index_error(self):
        rope = torch.arange(8).reshape(2, 4)
        rtd = RolloutTrajectoryData(
            denoising_env=RolloutDenoisingEnv(
                pos_cond_kwargs={"freqs_cis": [((rope, rope), (rope, rope))]}
            )
        )
        batch = OutputBatch(
            output=torch.randn(2, 1, 8, 8),
            rollout_trajectory_data=rtd,
        )
        with self.assertRaises(IndexError):
            _build_response("r", "p", 0, True, batch)
        with self.assertRaises(IndexError):
            slice_rollout_trajectory_range(rtd, 1, 2)

    def test_batch_dit_timesteps_on_each_row_one_serialize(self):
        B, T, D = 2, 4, 3
        batch = OutputBatch(
            output=torch.randn(B, 1, 8, 8),
            rollout_trajectory_data=RolloutTrajectoryData(
                rollout_log_probs=torch.randn(B, T),
                dit_trajectory=RolloutDitTrajectory(
                    latents=torch.randn(B, T + 1, D),
                    timesteps=torch.linspace(1.0, 0.0, T),
                    sigmas=torch.linspace(1.0, 0.0, T + 1),
                ),
            ),
        )
        batch.metrics = self._make_metrics(1.0)
        resps = _build_response("r", "p", 0, True, batch)
        self.assertEqual(len(resps), B)
        self.assertIsNotNone(resps[0].dit_trajectory)
        self.assertIsNotNone(resps[1].dit_trajectory)
        ts0 = bytes_to_tensor(resps[0].dit_trajectory["timesteps"]["data"])
        ts1 = bytes_to_tensor(resps[1].dit_trajectory["timesteps"]["data"])
        self.assertEqual(ts0.shape, (T,))
        self.assertTrue(torch.equal(ts0, ts1))
        sg0 = bytes_to_tensor(resps[0].dit_trajectory["sigmas"]["data"])
        sg1 = bytes_to_tensor(resps[1].dit_trajectory["sigmas"]["data"])
        self.assertEqual(sg0.shape, (T + 1,))
        self.assertTrue(torch.equal(sg0, sg1))
        self.assertEqual(
            _maybe_deserialize(resps[1].dit_trajectory["latents"]).shape, (T + 1, D)
        )

    def test_rollout_false_omits_trajectory(self):
        batch = OutputBatch(
            output=torch.randn(2, 1, 8, 8),
            rollout_trajectory_data=None,
        )
        batch.metrics = self._make_metrics(1.0)
        resps = _build_response("r0", "p", 0, False, batch)
        self.assertEqual(len(resps), 2)
        self.assertIsNone(resps[0].rollout_log_probs)
        self.assertIsNone(resps[1].rollout_log_probs)
        self.assertIsNotNone(resps[0].generated_output)


class TestRolloutGenerateEndpoint(unittest.TestCase):
    def _generate(self, **request_fields):
        import asyncio
        from unittest.mock import patch

        import msgspec

        from sglang.multimodal_gen.configs.sample.sampling_params import (
            SamplingParams,
        )
        from sglang.multimodal_gen.runtime.entrypoints.post_training import (
            rollout_api,
        )
        from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
            RolloutRequest,
        )

        async def forward(pipeline_request):
            return OutputBatch(output=torch.zeros(1, 3, 1, 8, 8))

        def build_sampling_params(request_id, **kwargs):
            return SamplingParams(request_id=request_id, **kwargs)

        with (
            patch.object(rollout_api, "get_global_server_args", return_value=None),
            patch.object(rollout_api, "build_sampling_params", build_sampling_params),
            patch.object(rollout_api, "prepare_request", lambda **kwargs: None),
            patch.object(
                rollout_api,
                "async_scheduler_client",
                types.SimpleNamespace(forward=forward),
            ),
        ):
            response = asyncio.run(
                rollout_api.rollout_generate(
                    RolloutRequest(
                        prompt="x",
                        num_inference_steps=4,
                        rollout=False,
                        **request_fields,
                    )
                )
            )

        payload = msgspec.msgpack.decode(response.body)
        self.assertEqual(len(payload), 1)
        return payload[0]

    def test_request_without_seed_reports_the_seed_that_was_used(self):
        """`seed` is optional on the request; a seedless rollout must return the
        generated sample with the default seed it ran with, not fail after generation."""
        from sglang.multimodal_gen.configs.sample.sampling_params import (
            SamplingParams,
        )

        self.assertEqual(self._generate()["seed"], SamplingParams.seed)

    def test_request_seed_is_reported_next_to_a_per_sample_seed_list(self):
        """`extra_sampling_params` may carry a list of seeds, which the response's
        integer `seed` field cannot hold; the request's own seed is reported."""
        sample = self._generate(seed=7, extra_sampling_params={"seed": [3, 4]})

        self.assertEqual(sample["seed"], 7)


class TestBuildSamplingKwargs(unittest.TestCase):
    def _make_request(self, **overrides):
        from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
            RolloutRequest,
        )

        base = dict(prompt="x", num_inference_steps=4, rollout=True)
        base.update(overrides)
        return RolloutRequest(**base)

    def test_step_index_filters_forwarded(self):
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )

        kwargs = _build_sampling_kwargs(
            self._make_request(
                rollout_sde_step_indices=[0, 2],
                rollout_return_step_indices=[1, 3],
            )
        )
        self.assertEqual(kwargs["rollout_sde_step_indices"], [0, 2])
        self.assertEqual(kwargs["rollout_return_step_indices"], [1, 3])

    def test_step_index_filters_default_dropped_as_none(self):
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )

        kwargs = _build_sampling_kwargs(self._make_request())
        # None values are stripped; absence here is the correct default-path behavior.
        self.assertNotIn("rollout_sde_step_indices", kwargs)
        self.assertNotIn("rollout_return_step_indices", kwargs)

    def test_sampling_params_exposes_filters_via_req_getattr(self):
        from sglang.multimodal_gen.configs.sample.sampling_params import (
            SamplingParams,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

        sp = SamplingParams(
            prompt="x",
            num_inference_steps=4,
            rollout=True,
            rollout_sde_step_indices=[0, 2],
            rollout_return_step_indices=[1, 3],
        )
        req = Req(sampling_params=sp)
        self.assertEqual(req.rollout_sde_step_indices, [0, 2])
        self.assertEqual(req.rollout_return_step_indices, [1, 3])

    def test_extra_sampling_params_allows_sampling_knobs(self):
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )

        kwargs = _build_sampling_kwargs(
            self._make_request(
                extra_sampling_params={
                    "guidance_scale_2": 2.5,
                    "enable_teacache": True,
                }
            )
        )
        self.assertEqual(kwargs["guidance_scale_2"], 2.5)
        self.assertTrue(kwargs["enable_teacache"])

    def test_extra_sampling_params_rejects_path_and_output_control_fields(self):
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )

        # Regression test for sglang#51555: an unauthenticated client could
        # inject these through extra_sampling_params and make GPUWorker
        # create directories / overwrite arbitrary files (perf_dump_path)
        # or re-enable on-disk output (save_output + output_path).
        for field, value in [
            ("perf_dump_path", "/tmp/evil/report.json"),
            ("output_path", "/tmp/evil"),
            ("output_file_name", "evil.mp4"),
            ("save_output", True),
            ("image_path", "/etc/passwd"),
            ("video_path", "/etc/passwd"),
            ("prompt_path", "/etc/passwd"),
            ("frame_interpolation_model_path", "/tmp/evil/model.pkl"),
            ("upscaling_model_path", "/tmp/evil/model.pth"),
            ("request_id", "spoofed"),
            ("data_type", "IMAGE"),
            ("task_type", "ACTION"),
            ("no_override_protected_fields", True),
            # not a SamplingParams field at all (incl. the nested
            # diffusers_kwargs escape hatch): unknown keys are rejected too.
            ("diffusers_kwargs", {"key": "value"}),
            ("not_a_real_field", 1),
        ]:
            with self.subTest(field=field):
                with self.assertRaises(HTTPException) as ctx:
                    _build_sampling_kwargs(
                        self._make_request(extra_sampling_params={field: value})
                    )
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertIn(field, ctx.exception.detail)

    def test_extra_sampling_params_none_values_are_ignored(self):
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )

        # None means "unset" for an allowed knob: it is dropped by the
        # None filter below. A blocked field set to None is still rejected:
        # stripping it would let the downstream default (e.g. save_output
        # defaults to True in build_sampling_params) silently re-enable
        # the behaviour this endpoint forces off.
        kwargs = _build_sampling_kwargs(
            self._make_request(extra_sampling_params={"guidance_scale_2": None})
        )
        self.assertNotIn("guidance_scale_2", kwargs)
        with self.assertRaises(HTTPException) as ctx:
            _build_sampling_kwargs(
                self._make_request(extra_sampling_params={"save_output": None})
            )
        self.assertEqual(ctx.exception.status_code, 400)

    def test_extra_sampling_params_model_specific_field_needs_server_args(self):
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )

        # video_cfg_scale only exists on the LTX SamplingParams subclass. With
        # no global server args set, the allowlist falls back to the base
        # class, so it is rejected here; with a running LTX server it is
        # allowed (the subclass is resolved from the global server args).
        with self.assertRaises(HTTPException) as ctx:
            _build_sampling_kwargs(
                self._make_request(extra_sampling_params={"video_cfg_scale": 3.0})
            )
        self.assertEqual(ctx.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
