"""Unit tests for the rollout generate API (serialization, io_struct, rollout_api).

Request timing model (TestRequestStamps / TestStagesHeader):

    srv_recv .. forward .. build .. dump .. msgpack   (absolute wall-clock marks)
    -> all marks ride the x-sgld-timing response header
    stages_header: engine per-stage milliseconds -> x-sgld-stages header
"""

import json
import threading
import time
import types
import unittest
from unittest.mock import patch

import msgspec
import torch

from radix_transfer_plugins import StorageBackend
from sglang.multimodal_gen.configs.post_training.rl_rollout import (
    AUDIO_STREAM,
    PRIMARY_STREAM,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training import rollout_api
from sglang.multimodal_gen.runtime.entrypoints.post_training.output_store import (
    RolloutOutputStore,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training.request_timing import (
    MARKS,
    RequestStamps,
    stages_header,
)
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
    RolloutStreamData,
    RolloutTrajectoryData,
)


def _primary_only_trajectory(
    *, denoising_env=None, **primary_fields
) -> RolloutTrajectoryData:
    """A trajectory whose only stream is the primary one."""
    return RolloutTrajectoryData(
        denoising_env=denoising_env,
        streams={PRIMARY_STREAM: RolloutStreamData(**primary_fields)},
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
    _serialize_denoising_env,
    _serialize_stream,
)


class TestSerializeStreamAndEnv(unittest.TestCase):
    def test_log_probs_only(self):
        stream_data = RolloutStreamData(rollout_log_probs=torch.tensor([-1.0, -2.0]))
        serialized = _serialize_stream(
            stream_data, serialized_dit_timesteps=None, serialized_dit_sigmas=None
        )
        self.assertIsNotNone(serialized["rollout_log_probs"])
        self.assertTrue(serialized["rollout_log_probs"]["__tensor__"])
        self.assertIsNone(serialized["rollout_debug_tensors"])
        self.assertIsNone(serialized["dit_trajectory"])

    def test_log_probs_none(self):
        stream_data = RolloutStreamData(rollout_log_probs=None)
        serialized = _serialize_stream(
            stream_data, serialized_dit_timesteps=None, serialized_dit_sigmas=None
        )
        self.assertIsNone(serialized["rollout_log_probs"])
        self.assertIsNone(serialized["rollout_debug_tensors"])
        self.assertIsNone(serialized["dit_trajectory"])

    def test_with_debug_tensors(self):
        dt = RolloutDebugTensors(
            rollout_variance_noises=torch.randn(2, 5, 4, 8, 8),
            rollout_prev_sample_means=torch.randn(2, 5, 4, 8, 8),
            rollout_noise_std_devs=torch.randn(2, 5, 1),
            rollout_model_outputs=torch.randn(2, 5, 4, 8, 8),
        )
        stream_data = RolloutStreamData(
            rollout_log_probs=torch.tensor([-0.5, -0.6]),
            rollout_debug_tensors=dt,
        )
        serialized = _serialize_stream(
            stream_data, serialized_dit_timesteps=None, serialized_dit_sigmas=None
        )
        debug_tensors = serialized["rollout_debug_tensors"]
        self.assertIsNotNone(serialized["rollout_log_probs"])
        self.assertIsNotNone(debug_tensors)
        self.assertIsNone(serialized["dit_trajectory"])
        self.assertIn("rollout_variance_noises", debug_tensors)
        self.assertIn("rollout_prev_sample_means", debug_tensors)
        self.assertIn("rollout_noise_std_devs", debug_tensors)
        self.assertIn("rollout_model_outputs", debug_tensors)
        self.assertTrue(debug_tensors["rollout_variance_noises"]["__tensor__"])

    def test_debug_tensors_with_none_fields(self):
        dt = RolloutDebugTensors(
            rollout_variance_noises=None,
            rollout_prev_sample_means=torch.randn(1, 2, 4, 4, 4),
            rollout_noise_std_devs=None,
            rollout_model_outputs=None,
        )
        stream_data = RolloutStreamData(
            rollout_log_probs=torch.tensor([-0.3]),
            rollout_debug_tensors=dt,
        )
        serialized = _serialize_stream(
            stream_data, serialized_dit_timesteps=None, serialized_dit_sigmas=None
        )
        debug_tensors = serialized["rollout_debug_tensors"]
        self.assertIsNotNone(debug_tensors)
        self.assertIsNone(debug_tensors["rollout_variance_noises"])
        self.assertTrue(debug_tensors["rollout_prev_sample_means"]["__tensor__"])
        self.assertIsNone(serialized["dit_trajectory"])

    def test_with_denoising_env(self):
        denoising_env = RolloutDenoisingEnv(
            pos_cond_kwargs={"encoder_hidden_states": torch.randn(1, 8)},
            neg_cond_kwargs={"encoder_hidden_states": torch.randn(1, 8)},
        )
        stream_data = RolloutStreamData(
            dit_trajectory=RolloutDitTrajectory(
                latents=torch.randn(1, 5, 4, 2, 2, 2),
                timesteps=torch.tensor([1.0, 0.75, 0.5, 0.25]),
                sigmas=torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]),
            ),
        )
        env = _serialize_denoising_env(denoising_env)
        dit_trajectory = _serialize_stream(
            stream_data,
            serialized_dit_timesteps=_maybe_serialize(
                stream_data.dit_trajectory.timesteps
            ),
            serialized_dit_sigmas=_maybe_serialize(stream_data.dit_trajectory.sigmas),
        )["dit_trajectory"]
        self.assertIsNotNone(env)
        self.assertIn("pos_cond_kwargs", env)
        self.assertNotIn("trajectory", env)
        self.assertIsNotNone(dit_trajectory)
        self.assertIn("latents", dit_trajectory)
        self.assertIn("timesteps", dit_trajectory)
        self.assertIn("sigmas", dit_trajectory)
        self.assertTrue(dit_trajectory["latents"]["__tensor__"])
        self.assertTrue(dit_trajectory["timesteps"]["__tensor__"])
        self.assertTrue(dit_trajectory["sigmas"]["__tensor__"])


class TestBuildResponse(unittest.TestCase):
    def _make_metrics(self, duration_s: float = 1.0):
        return types.SimpleNamespace(total_duration_s=duration_s)

    def test_minimal_output(self):
        batch = OutputBatch(
            output=torch.randn(1, 3, 1, 64, 64),
            rollout_trajectory_data=_primary_only_trajectory(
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
            rollout_trajectory_data=_primary_only_trajectory(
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
            rollout_trajectory_data=_primary_only_trajectory(
                rollout_log_probs=torch.tensor([0.0]),
            ),
        )
        batch.metrics = None
        resp = _build_response("r3", "p", 1, True, batch)[0]
        self.assertIsNone(resp.inference_time_s)

    def test_zero_metrics(self):
        batch = OutputBatch(
            output=torch.randn(1, 3, 1, 64, 64),
            rollout_trajectory_data=_primary_only_trajectory(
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
            rollout_trajectory_data=_primary_only_trajectory(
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
            rollout_trajectory_data=_primary_only_trajectory(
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

    def test_batch_dit_timesteps_on_each_row_one_serialize(self):
        B, T, D = 2, 4, 3
        batch = OutputBatch(
            output=torch.randn(B, 1, 8, 8),
            rollout_trajectory_data=_primary_only_trajectory(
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


class TestRolloutRequestFields(unittest.TestCase):
    def test_a_key_the_request_does_not_name_is_rejected(self):
        """A dropped key runs the rollout on the default it was meant to replace."""
        from pydantic import ValidationError

        from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
            RolloutRequest,
        )

        with self.assertRaises(ValidationError) as raised:
            RolloutRequest(prompt="x", rollout_noise_levle=0.5)
        self.assertIn("rollout_noise_levle", str(raised.exception))

    def test_a_named_field_is_a_base_sampling_field_or_a_rollout_api_control(self):
        """A model's own field named on the request is a second place for it, beside extra."""
        import dataclasses

        from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
        from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
            RolloutRequest,
        )

        base_fields = {field.name for field in dataclasses.fields(SamplingParams)}
        # Read by the rollout API itself; the sampling params never see them.
        rollout_api_fields = {
            "rollout_video_dtype",
            "rollout_return_outputs_via_store",
            "extra_sampling_params",
        }
        self.assertEqual(
            set(RolloutRequest.model_fields) - base_fields, rollout_api_fields
        )


class TestBuildSamplingKwargs(unittest.TestCase):
    def _make_request(self, **overrides):
        from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
            RolloutRequest,
        )

        base = dict(prompt="x", num_inference_steps=4, rollout=True)
        base.update(overrides)
        return RolloutRequest(**base)

    def test_named_sampling_fields_reach_the_sampling_kwargs(self):
        """A field the request accepts and never forwards would be dropped with a 200."""
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )

        named = {"quality": "exact", "guidance_scale_2": 3.5, "flow_shift": 10.0}
        kwargs = _build_sampling_kwargs(self._make_request(**named))
        self.assertEqual({name: kwargs[name] for name in named}, named)
        # Unset, the key stays out and the model's own default applies.
        self.assertFalse(named.keys() & _build_sampling_kwargs(self._make_request()))

    def test_every_named_base_sampling_field_is_forwarded(self):
        """A field named on the request and missing from the builder is accepted, then dropped."""
        import dataclasses

        from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
        from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
            RolloutRequest,
        )
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )

        base_fields = {field.name for field in dataclasses.fields(SamplingParams)}
        named = base_fields & set(RolloutRequest.model_fields)
        # model_construct skips validation, so one marker shape fits every field's type.
        markers = {name: (name,) for name in named}
        kwargs = _build_sampling_kwargs(RolloutRequest.model_construct(**markers))
        self.assertEqual({name: kwargs[name] for name in named}, markers)

    def test_a_field_still_sent_through_extra_reaches_the_sampling_kwargs(self):
        """Clients written before a field was named keep sending it in extra_sampling_params."""
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )

        kwargs = _build_sampling_kwargs(
            self._make_request(extra_sampling_params={"quality": "exact"})
        )
        self.assertEqual(kwargs["quality"], "exact")

    def test_step_index_filters_forwarded(self):
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )

        kwargs = _build_sampling_kwargs(
            self._make_request(
                rollout_sde_step_indices=[0, 2],
                rollout_return_step_indices=[1, 3],
                rollout_stop_step_index=2,
            )
        )
        self.assertEqual(kwargs["rollout_sde_step_indices"], [0, 2])
        self.assertEqual(kwargs["rollout_return_step_indices"], [1, 3])
        self.assertEqual(kwargs["rollout_stop_step_index"], 2)

    def test_step_index_filters_default_dropped_as_none(self):
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )

        kwargs = _build_sampling_kwargs(self._make_request())
        # None values are stripped; absence here is the correct default-path behavior.
        self.assertNotIn("rollout_sde_step_indices", kwargs)
        self.assertNotIn("rollout_return_step_indices", kwargs)

    def test_generated_output_switch_reaches_the_pipeline_request(self):
        from sglang.multimodal_gen.configs.sample.sampling_params import (
            SamplingParams,
        )
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _build_sampling_kwargs,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

        kwargs = _build_sampling_kwargs(
            self._make_request(rollout_return_generated_output=False)
        )
        self.assertIs(kwargs["rollout_return_generated_output"], False)
        sp = SamplingParams(
            prompt="x",
            rollout=True,
            rollout_return_generated_output=kwargs["rollout_return_generated_output"],
        )
        self.assertIs(Req(sampling_params=sp).rollout_return_generated_output, False)
        self.assertIs(
            Req(
                sampling_params=SamplingParams(prompt="x")
            ).rollout_return_generated_output,
            True,
        )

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


class TestRequestStamps(unittest.TestCase):
    """The client joins these marks with its own, so what matters is that the
    header decodes, keeps wall-clock order, and stays readable when a request
    returned early with only some marks taken."""

    def _decode(self, stamps: RequestStamps) -> dict:
        header = stamps.to_header()
        self.assertEqual(header, header.encode("ascii").decode())
        return json.loads(header)

    def test_marks_decode_in_wall_clock_order(self):
        before = time.time()
        stamps = RequestStamps("req-1")
        for name in MARKS:
            stamps.mark(name)
        decoded = self._decode(stamps)
        self.assertEqual(decoded.pop("request_id"), "req-1")
        self.assertEqual(set(decoded), set(MARKS))
        values = [decoded[name] for name in MARKS]
        self.assertEqual(values, sorted(values))
        self.assertGreaterEqual(values[0], round(before, 6) - 1e-6)

    def test_span_pairs_start_and_end_marks(self):
        stamps = RequestStamps()
        with stamps.span("forward"):
            pass
        with stamps.span("dump"):
            pass
        self.assertEqual(
            set(json.loads(stamps.to_header())),
            {"forward_start", "forward_end", "dump_end"},
        )

    def test_partial_marks_only_report_what_was_taken(self):
        stamps = RequestStamps("req-3")
        stamps.mark("srv_recv")
        self.assertEqual(set(self._decode(stamps)), {"srv_recv", "request_id"})

    def test_unknown_mark_is_rejected(self):
        with self.assertRaises(AssertionError):
            RequestStamps().mark("no_such_mark")


class TestStagesHeader(unittest.TestCase):
    """The engine's own stage breakdown is the only view inside the forward the
    client waits on, so it has to survive the trip and stay absent when unset."""

    def test_stages_are_reported_in_milliseconds(self):
        metrics = types.SimpleNamespace(
            stages={"decoding": 8123.4567, "text_encoding": 91.2}
        )
        self.assertEqual(
            json.loads(stages_header(metrics)),
            {"decoding": 8123.457, "text_encoding": 91.2},
        )

    def test_no_metrics_or_no_stages_yields_no_header(self):
        self.assertEqual(stages_header(None), "")
        self.assertEqual(stages_header(types.SimpleNamespace(stages={})), "")


class _MemoryBackend(StorageBackend):
    name = "memory"
    config_type = msgspec.Struct

    def __init__(self):
        self.objects = {}

    def put_many(self, objects):
        keys = []
        for parts in objects:
            key = f"mem/{len(self.objects)}"
            self.objects[key] = {name: bytes(data) for name, data in parts.items()}
            keys.append(key)
        return keys

    def get_many(self, keys, *, parts):
        return [
            {name: memoryview(bytearray(self.objects[key][name])) for name, _ in named}
            for key, named in zip(keys, parts)
        ]

    def register(self, memory):
        pass

    def unregister(self, memory):
        pass

    def get_ranges(self, reads, *, into):
        raise NotImplementedError

    def delete_many(self, keys, *, parts):
        for key in keys:
            del self.objects[key]

    def close(self):
        pass


def _store_batch(B=2, T=2, D=4, L=5, latent_steps=(0, 1, 2)):
    K = len(latent_steps)
    batch = OutputBatch(
        output=torch.randn(B, 1, 8, 8),
        rollout_trajectory_data=_primary_only_trajectory(
            rollout_log_probs=torch.randn(B, T),
            rollout_debug_tensors=RolloutDebugTensors(
                rollout_model_outputs=torch.randn(B, T, D),
            ),
            denoising_env=RolloutDenoisingEnv(
                pos_cond_kwargs={
                    "encoder_hidden_states": [torch.randn(B, L, D)],
                    "pooled": torch.randn(L, D),
                    "img_shapes": [[1, 2, 3], [4, 5, 6]],
                    "txt_seq_lens": [7, 8],
                    "guidance": torch.tensor([1.0, 2.0]),
                },
            ),
            dit_trajectory=RolloutDitTrajectory(
                latents=torch.randn(B, K, D),
                timesteps=torch.linspace(1.0, 0.0, T),
                sigmas=torch.linspace(1.0, 0.0, T + 1),
                latent_step_indices=torch.tensor(latent_steps),
            ),
        ),
    )
    batch.metrics = types.SimpleNamespace(total_duration_s=1.0)
    return batch


def _store_batch_with_audio(D=3, latent_steps=(0, 2)):
    batch = _store_batch()
    streams = batch.rollout_trajectory_data.streams
    B, T = streams[PRIMARY_STREAM].rollout_log_probs.shape
    batch.audio = torch.randn(B, 8)
    batch.audio_sample_rate = 24000
    streams[AUDIO_STREAM] = RolloutStreamData(
        rollout_log_probs=torch.randn(B, T),
        rollout_debug_tensors=RolloutDebugTensors(
            rollout_model_outputs=torch.randn(B, T, D),
        ),
        dit_trajectory=RolloutDitTrajectory(
            latents=torch.randn(B, len(latent_steps), D),
            timesteps=torch.linspace(1.0, 0.0, T),
            sigmas=torch.linspace(1.0, 0.0, T + 1),
            latent_step_indices=torch.tensor(latent_steps),
        ),
    )
    return batch


def _assert_same_tensors(test, inline, via_store, stored):
    """Every marker in ``via_store`` resolves to the tensor ``inline`` carries there."""
    if isinstance(via_store, dict) and "__store__" in via_store:
        tensor = stored[via_store["__store__"]]
        test.assertTrue(torch.equal(_maybe_deserialize(inline), tensor))
    elif isinstance(via_store, list) and "__tensor__" in inline:
        rows = _maybe_deserialize(inline)
        test.assertEqual(len(rows), len(via_store))
        for row, marker in zip(rows, via_store):
            test.assertTrue(torch.equal(row, stored[marker["__store__"]]))
    elif isinstance(via_store, dict):
        test.assertEqual(set(inline), set(via_store))
        for key in via_store:
            _assert_same_tensors(test, inline[key], via_store[key], stored)
    elif isinstance(via_store, list):
        test.assertEqual(len(inline), len(via_store))
        for a, b in zip(inline, via_store):
            _assert_same_tensors(test, a, b, stored)
    else:
        test.assertEqual(inline, via_store)


class TestBuildResponseViaStore(unittest.TestCase):
    def test_batched_tensors_are_stored_one_field_per_sample_and_step(self):
        batch = _store_batch()
        rtd = batch.rollout_trajectory_data
        stored = {}
        resps = _build_response("r", "p", 0, True, batch, stored=stored)
        self.assertEqual(
            set(stored),
            {
                *(f"dit_trajectory.latents.{b}.{k}" for b in (0, 1) for k in (0, 1, 2)),
                *(
                    f"rollout_debug_tensors.rollout_model_outputs.{b}.{t}"
                    for b in (0, 1)
                    for t in (0, 1)
                ),
                "denoising_env.pos_cond_kwargs.encoder_hidden_states.0.0",
                "denoising_env.pos_cond_kwargs.encoder_hidden_states.0.1",
                "denoising_env.pos_cond_kwargs.pooled",
                "denoising_env.pos_cond_kwargs.guidance.0",
                "denoising_env.pos_cond_kwargs.guidance.1",
                "generated_output.0",
                "generated_output.1",
            },
        )
        self.assertTrue(
            torch.equal(
                stored["dit_trajectory.latents.1.2"],
                rtd.streams[PRIMARY_STREAM].dit_trajectory.latents[1, 2],
            )
        )
        self.assertTrue(torch.equal(stored["generated_output.1"], batch.output[1]))
        self.assertIs(
            stored["denoising_env.pos_cond_kwargs.pooled"],
            rtd.denoising_env.pos_cond_kwargs["pooled"],
        )
        for row, resp in enumerate(resps):
            self.assertEqual(
                resp.generated_output, {"__store__": f"generated_output.{row}"}
            )
            self.assertEqual(
                resp.dit_trajectory["latents"],
                [{"__store__": f"dit_trajectory.latents.{row}.{k}"} for k in (0, 1, 2)],
            )
            self.assertEqual(
                resp.rollout_debug_tensors["rollout_model_outputs"],
                [
                    {
                        "__store__": f"rollout_debug_tensors.rollout_model_outputs.{row}.{t}"
                    }
                    for t in (0, 1)
                ],
            )
            cond = resp.denoising_env["pos_cond_kwargs"]
            self.assertEqual(
                cond["encoder_hidden_states"],
                [
                    {
                        "__store__": f"denoising_env.pos_cond_kwargs.encoder_hidden_states.0.{row}"
                    }
                ],
            )
            self.assertEqual(
                cond["pooled"], {"__store__": "denoising_env.pos_cond_kwargs.pooled"}
            )
            self.assertEqual(cond["img_shapes"], [[[1, 2, 3], [4, 5, 6]][row]])
            self.assertEqual(cond["txt_seq_lens"], [7, 8])
            self.assertEqual(
                cond["guidance"],
                {"__store__": f"denoising_env.pos_cond_kwargs.guidance.{row}"},
            )
            self.assertIsNone(resp.rollout_debug_tensors["rollout_variance_noises"])
            self.assertIsNone(resp.output_store_ref)

    def test_windowed_latents_are_named_by_their_original_step(self):
        batch = _store_batch(latent_steps=(2, 3, 7))
        latents = batch.rollout_trajectory_data.streams[
            PRIMARY_STREAM
        ].dit_trajectory.latents
        stored = {}
        resps = _build_response("r", "p", 0, True, batch, stored=stored)
        for row, resp in enumerate(resps):
            self.assertEqual(
                resp.dit_trajectory["latents"],
                [{"__store__": f"dit_trajectory.latents.{row}.{s}"} for s in (2, 3, 7)],
            )
            for position, step in enumerate((2, 3, 7)):
                self.assertTrue(
                    torch.equal(
                        stored[f"dit_trajectory.latents.{row}.{step}"],
                        latents[row, position],
                    )
                )

    def test_small_tensors_stay_inline(self):
        batch = _store_batch(T=2)
        resps = _build_response("r", "p", 0, True, batch, stored={})
        for row, resp in enumerate(resps):
            self.assertEqual(
                bytes_to_tensor(resp.rollout_log_probs["data"]).shape, (2,)
            )
            self.assertEqual(
                bytes_to_tensor(resp.dit_trajectory["timesteps"]["data"]).shape, (2,)
            )
            self.assertEqual(
                bytes_to_tensor(
                    resp.dit_trajectory["latent_step_indices"]["data"]
                ).tolist(),
                [0, 1, 2],
            )

    def test_audio_stream_is_stored_under_its_own_prefix(self):
        """An extra stream adds its own store fields and leaves the primary layout unchanged."""
        primary_only = {}
        _build_response("r", "p", 0, True, _store_batch(), stored=primary_only)
        stored = {}
        _build_response("r", "p", 0, True, _store_batch_with_audio(), stored=stored)
        self.assertEqual(
            set(stored) - set(primary_only),
            {
                *(
                    f"extra_streams.audio.dit_trajectory.latents.{b}.{k}"
                    for b in (0, 1)
                    for k in (0, 2)
                ),
                *(
                    f"extra_streams.audio.rollout_debug_tensors.rollout_model_outputs.{b}.{t}"
                    for b in (0, 1)
                    for t in (0, 1)
                ),
                "extra_streams.audio.generated_output.0",
                "extra_streams.audio.generated_output.1",
            },
        )
        self.assertTrue(set(primary_only) <= set(stored))

    def test_markers_resolve_to_the_inline_tensors(self):
        batch = _store_batch_with_audio()
        fields = (
            "generated_output",
            "rollout_debug_tensors",
            "denoising_env",
            "dit_trajectory",
            "extra_streams",
        )
        for video_dtype in (None, "uint8"):
            stored = {}
            inline = _build_response("r", "p", 0, True, batch, video_dtype=video_dtype)
            via_store = _build_response(
                "r", "p", 0, True, batch, video_dtype=video_dtype, stored=stored
            )
            for a, b in zip(inline, via_store):
                for field in fields:
                    _assert_same_tensors(
                        self, getattr(a, field), getattr(b, field), stored
                    )

    def test_numpy_output_is_stored_as_the_tensor_the_inline_path_sends(self):
        batch = _store_batch()
        batch.output = batch.output.numpy()
        stored = {}
        inline = _build_response("r", "p", 0, True, batch)
        via_store = _build_response("r", "p", 0, True, batch, stored=stored)
        for a, b in zip(inline, via_store):
            _assert_same_tensors(self, a.generated_output, b.generated_output, stored)

    def test_skipped_decode_stores_no_output(self):
        """A request that skipped the decode has no output; storing one would fail on None."""
        batch = _store_batch()
        num_outputs = batch.output.shape[0]
        batch.output = None
        stored = {}
        resps = _build_response(
            "r", "p", 0, True, batch, stored=stored, num_outputs=num_outputs
        )
        self.assertEqual([resp.generated_output for resp in resps], [None] * len(resps))
        self.assertFalse(any(key.startswith("generated_output.") for key in stored))

    def test_skipped_decode_keeps_only_the_rollout_of_an_extra_stream(self):
        batch = _store_batch_with_audio()
        num_outputs = batch.output.shape[0]
        batch.output = batch.audio = batch.audio_sample_rate = None
        for resp in _build_response("r", "p", 0, True, batch, num_outputs=num_outputs):
            audio = resp.extra_streams["audio"]
            self.assertIsNone(audio["generated_output"])
            self.assertNotIn("sample_rate", audio)
            self.assertIsNotNone(audio["rollout_log_probs"])
        del batch.rollout_trajectory_data.streams[AUDIO_STREAM]
        for resp in _build_response("r", "p", 0, True, batch, num_outputs=num_outputs):
            self.assertIsNone(resp.extra_streams)

    def test_one_dimensional_audio_track_is_shared_by_every_sample(self):
        batch = _store_batch()
        batch.audio = torch.randn(8)
        batch.audio_sample_rate = 24000
        for resp in _build_response("r", "p", 0, True, batch):
            audio = _maybe_deserialize(resp.extra_streams["audio"])
            self.assertTrue(torch.equal(audio["generated_output"], batch.audio))

    def test_audio_rows_must_match_the_batch(self):
        """Merged outputs with a missing audio part would pair samples with the wrong audio."""
        batch = _store_batch()
        batch.audio = torch.randn(1, 8)
        with self.assertRaisesRegex(ValueError, "audio has 1 outputs"):
            _build_response("r", "p", 0, True, batch)

    def test_eval_response_stores_nothing(self):
        batch = OutputBatch(
            output=torch.randn(2, 1, 8, 8),
            audio=torch.randn(2, 8),
            audio_sample_rate=24000,
            rollout_trajectory_data=None,
        )
        batch.metrics = None
        stored = {}
        _build_response("r", "p", 0, False, batch, stored=stored)
        self.assertEqual(stored, {})


class TestRolloutOutputStore(unittest.TestCase):
    def _store(self):
        backend = _MemoryBackend()
        store = RolloutOutputStore()
        args = types.SimpleNamespace(
            output_store_backend="memory", output_store_backend_extra_config=None
        )
        with patch("radix_transfer_plugins.create_backend", return_value=backend):
            store.initialize(args)
        return store, backend

    def test_disabled_without_a_backend(self):
        store = RolloutOutputStore()
        store.initialize(types.SimpleNamespace(output_store_backend="none"))
        self.assertFalse(store.enabled)

    def test_put_and_delete(self):
        store, backend = self._store()
        self.assertTrue(store.enabled)
        ref = store.put({"x": torch.ones(2, dtype=torch.bfloat16)})
        self.assertEqual(
            [(f.name, f.dtype, f.shape) for f in ref.fields], [("x", "bfloat16", (2,))]
        )
        self.assertIn(ref.key, backend.objects)
        store.delete(ref)
        self.assertEqual(backend.objects, {})
        store.delete(ref)
        store.close()
        self.assertFalse(store.enabled)

    def test_unsent_response_deletes_its_object(self):
        store, backend = self._store()
        ref = store.put({"x": torch.ones(2)})
        with patch.object(rollout_api, "rollout_output_store", store):
            parts = rollout_api._stream_parts([b"a", b"b"], ref)
            next(parts)
            parts.close()
        self.assertEqual(backend.objects, {})

    def test_sent_response_keeps_its_object(self):
        store, backend = self._store()
        ref = store.put({"x": torch.ones(2)})
        with patch.object(rollout_api, "rollout_output_store", store):
            self.assertEqual(
                list(rollout_api._stream_parts([b"a", b"b"], ref)), [b"a", b"b"]
            )
        self.assertIn(ref.key, backend.objects)


# Every module that defines a DecodingStage subclass; the completeness test
# walks the subclass tree after importing them.
_DECODING_STAGE_MODULES = (
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.glm_image",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.helios_decoding",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.hunyuan_image3.decoding",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.joy_echo.memory",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.kandinsky6.decoding",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.decoding_av",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ming_image",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.stages",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.sana_wm.base",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.sana_wm.refiner",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.sana_wm.streaming",
    "sglang.multimodal_gen.runtime.pipelines_core.stages.realtime.vae",
    "sglang.multimodal_gen.runtime.pipelines.glm_image",
)


def _all_subclasses(cls: type) -> set[type]:
    found = set()
    for sub in cls.__subclasses__():
        found.add(sub)
        found |= _all_subclasses(sub)
    return found


class TestRolloutWithoutGeneratedOutput(unittest.TestCase):
    """rollout_return_generated_output=False: the decoders return the trajectory without running the VAE."""

    def _request(self):
        from sglang.multimodal_gen.configs.sample.sampling_params import (
            SamplingParams,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

        req = Req(
            sampling_params=SamplingParams(
                prompt="x", rollout=True, rollout_return_generated_output=False
            )
        )
        req.rollout_trajectory_data = _primary_only_trajectory(
            rollout_log_probs=torch.randn(2, 3)
        )
        return req

    def test_decoders_return_the_trajectory_without_the_vae(self):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
            DecodingStage,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
            MiniMaxH3DecodingStage,
        )

        class _UnusedVAE(torch.nn.Module):
            def decode(self, latents):
                raise AssertionError("the VAE ran")

        for stage in (
            DecodingStage(_UnusedVAE()),
            object.__new__(MiniMaxH3DecodingStage),
        ):
            req = self._request()
            output = stage.forward(req, server_args=None)
            self.assertIsNone(output.output)
            self.assertIs(output.rollout_trajectory_data, req.rollout_trajectory_data)

    def test_h3_verification_accepts_only_a_rollout_trajectory_without_media(self):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
            rollout_output_without_decode,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
            MiniMaxH3DecodingStage,
        )

        stage = object.__new__(MiniMaxH3DecodingStage)
        stage.audio_vae = object()
        trajectory_only = rollout_output_without_decode(self._request())
        self.assertTrue(stage.verify_output(trajectory_only, None).is_valid())
        # An empty output that is not a rollout trajectory still fails.
        self.assertFalse(stage.verify_output(OutputBatch(), None).is_valid())

    def test_every_decoding_stage_skips_or_declares_it_cannot(self):
        """A subclass whose forward is not wrapped reaches its VAE (or indexes output) and fails here,
        unless it declares skip_decode_supported = False, which admission turns into a rejection."""
        import importlib

        from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
            DecodingStage,
        )

        for module in _DECODING_STAGE_MODULES:
            importlib.import_module(module)
        # test-local subclasses elsewhere in the suite are not stages a server runs
        stages = {
            cls
            for cls in _all_subclasses(DecodingStage)
            if cls.__module__.startswith("sglang.multimodal_gen.runtime")
        }
        self.assertGreaterEqual(len(stages), 14)
        stateful = {cls.__name__ for cls in stages if not cls.skip_decode_supported}
        # the forwards that also advance state; a new entry needs its own reason
        self.assertEqual(
            stateful,
            {"JoyEchoAVDecodingStage", "NomasDecodingStage", "CausalVaeDecodingStage"},
        )
        for stage_cls in (DecodingStage, *sorted(stages, key=lambda c: c.__name__)):
            if not stage_cls.skip_decode_supported:
                continue
            req = self._request()
            output = stage_cls.forward(object.__new__(stage_cls), req, None)
            self.assertTrue(output.generated_output_skipped, stage_cls.__name__)
            self.assertIsNone(output.output, stage_cls.__name__)
            self.assertIs(output.rollout_trajectory_data, req.rollout_trajectory_data)

    def test_h3_verification_accepts_a_skipped_decode_without_a_trajectory(self):
        """The skip signal alone must satisfy verification; a rule that infers the skip from a trajectory misses this."""
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
            MiniMaxH3DecodingStage,
        )

        stage = object.__new__(MiniMaxH3DecodingStage)
        skipped = OutputBatch(generated_output_skipped=True)
        self.assertTrue(stage.verify_output(skipped, None).is_valid())

    def test_skipped_decode_does_not_release_the_allocator_cache(self):
        """Cache release means the decoded tensor left output; a skip never produced one."""
        from sglang.multimodal_gen.runtime.managers.gpu_worker import (
            _releases_cache_after,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
            rollout_output_without_decode,
        )

        req = self._request()
        self.assertFalse(_releases_cache_after(rollout_output_without_decode(req), req))
        self.assertTrue(
            _releases_cache_after(OutputBatch(output_file_paths=["out.mp4"]), req)
        )

    def test_skip_request_is_rejected_before_the_forward_unless_the_last_stage_decodes(
        self,
    ):
        from sglang.multimodal_gen.configs.sample.sampling_params import (
            SamplingParams,
        )
        from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
            _engine_error,
        )
        from sglang.multimodal_gen.runtime.managers.gpu_worker import (
            _skip_decode_error,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
        from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
            SKIP_DECODE_UNSUPPORTED_ERROR,
            DecodingStage,
        )

        class _StatefulDecode(DecodingStage):
            skip_decode_supported = False

        decode = object.__new__(DecodingStage)
        stateful = object.__new__(_StatefulDecode)
        other = types.SimpleNamespace()
        skip = [self._request()]
        wants_output = [Req(sampling_params=SamplingParams(prompt="x"))]
        self.assertIsNone(_skip_decode_error([other, decode], skip, disagg_mode=False))
        self.assertEqual(
            _skip_decode_error([decode, other], skip, disagg_mode=False),
            SKIP_DECODE_UNSUPPORTED_ERROR,
        )
        self.assertEqual(
            _skip_decode_error([other, stateful], skip, disagg_mode=False),
            SKIP_DECODE_UNSUPPORTED_ERROR,
        )
        # the skip signal does not cross the disaggregated role boundary
        self.assertEqual(
            _skip_decode_error([other, decode], skip, disagg_mode=True),
            SKIP_DECODE_UNSUPPORTED_ERROR,
        )
        self.assertIsNone(
            _skip_decode_error([decode, other], wants_output, disagg_mode=True)
        )
        self.assertEqual(_engine_error(SKIP_DECODE_UNSUPPORTED_ERROR).status_code, 400)
        self.assertEqual(_engine_error("forward failed").status_code, 500)

    def test_rollout_requests_never_share_a_dynamic_batch(self):
        """The batched split carries no rollout trajectory, so a rollout request must get no batch signature."""
        from sglang.multimodal_gen.configs.sample.sampling_params import (
            SamplingParams,
        )
        from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.server_args = types.SimpleNamespace(
            pipeline_config=types.SimpleNamespace(
                supports_sequential_dit_inference=lambda: False
            )
        )
        self.assertIsNone(scheduler._build_dynamic_batch_signature(self._request()))
        plain = Req(sampling_params=SamplingParams(prompt="x"))
        self.assertIsInstance(scheduler._build_dynamic_batch_signature(plain), tuple)

    def test_response_has_one_entry_per_output_and_no_media(self):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
            rollout_output_without_decode,
        )

        batch = rollout_output_without_decode(self._request())
        resps = _build_response("rn", "p", 0, True, batch, num_outputs=2)
        self.assertEqual(len(resps), 2)
        for index, resp in enumerate(resps):
            self.assertIsNone(resp.generated_output)
            self.assertTrue(
                torch.equal(
                    bytes_to_tensor(resp.rollout_log_probs["data"]),
                    batch.rollout_trajectory_data.streams[
                        PRIMARY_STREAM
                    ].rollout_log_probs[index],
                )
            )


class TestRolloutPreQueueHook(unittest.IsolatedAsyncioTestCase):
    """A model's reference stages read media facts that only its pre-queue hook writes."""

    async def _generate(self, forward):
        from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
            RolloutRequest,
        )

        calls = []

        class _SamplingParams:
            num_outputs_per_prompt = 1

            def prepare_rollout_request_for_queue(self, req):
                on_loop_thread = threading.current_thread() is threading.main_thread()
                calls.append(
                    ("prepare on the event loop" if on_loop_thread else "prepare", req)
                )

            def cleanup_video_request(self, req):
                calls.append(("cleanup", req))

        async def _forward(req):
            calls.append(("forward", req))
            return forward()

        with (
            patch.object(rollout_api, "get_global_server_args", return_value=None),
            patch.object(
                rollout_api, "build_sampling_params", return_value=_SamplingParams()
            ),
            patch.object(rollout_api, "prepare_request", return_value="queued"),
            patch.object(rollout_api.async_scheduler_client, "forward", _forward),
            patch.object(rollout_api, "_build_response", return_value=[]),
        ):
            try:
                await rollout_api.rollout_generate(RolloutRequest(prompt="x"))
            except rollout_api.HTTPException:
                calls.append(("failed", "queued"))
        return [name for name, req in calls if req == "queued"]

    async def test_the_request_is_prepared_before_the_queue_and_cleaned_up_after(self):
        self.assertEqual(
            await self._generate(OutputBatch), ["prepare", "forward", "cleanup"]
        )

    async def test_a_request_the_hook_cannot_prepare_is_answered_with_its_reason(self):
        """An unreadable reference file is not a ValueError; it must not surface as a bare 500."""
        from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
            RolloutRequest,
        )

        class _SamplingParams:
            def prepare_rollout_request_for_queue(self, req):
                raise FileNotFoundError("refs/missing.png")

        with (
            patch.object(rollout_api, "get_global_server_args", return_value=None),
            patch.object(
                rollout_api, "build_sampling_params", return_value=_SamplingParams()
            ),
            patch.object(rollout_api, "prepare_request", return_value="queued"),
        ):
            with self.assertRaises(rollout_api.HTTPException) as raised:
                await rollout_api.rollout_generate(RolloutRequest(prompt="x"))
        self.assertEqual(raised.exception.status_code, 500)
        self.assertIn("refs/missing.png", raised.exception.detail)

    async def test_a_failed_generation_still_cleans_up(self):
        def _fail():
            raise RuntimeError("the worker failed")

        self.assertEqual(
            await self._generate(_fail), ["prepare", "forward", "cleanup", "failed"]
        )

    async def test_stop_before_first_step_validation(self):
        from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
        from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
            RolloutRequest,
        )

        server_args = types.SimpleNamespace(
            pipeline_config=types.SimpleNamespace(
                sampling_params_cls=SamplingParams,
            ),
            model_path="dummy",
        )
        with (
            patch.object(
                rollout_api, "get_global_server_args", return_value=server_args
            ),
            patch.object(
                rollout_api,
                "build_sampling_params",
                side_effect=lambda _rid, **kw: SamplingParams(**kw),
            ),
        ):
            with self.assertRaises(rollout_api.HTTPException) as raised:
                await rollout_api.rollout_generate(
                    RolloutRequest(
                        prompt="x",
                        rollout=False,
                        rollout_return_generated_output=False,
                        rollout_stop_step_index=-1,
                    )
                )
            self.assertEqual(raised.exception.status_code, 400)

            with self.assertRaises(rollout_api.HTTPException) as raised:
                await rollout_api.rollout_generate(
                    RolloutRequest(
                        prompt="x",
                        rollout=True,
                        rollout_return_generated_output=True,
                        rollout_stop_step_index=-1,
                    )
                )
            self.assertEqual(raised.exception.status_code, 400)


class TestSkipDitLoad(unittest.TestCase):
    def test_skip_dit_load_request_admission(self):
        from sglang.multimodal_gen.configs.sample.sampling_params import (
            SamplingParams,
        )
        from sglang.multimodal_gen.runtime.managers.gpu_worker import (
            _skip_dit_load_error,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
        from sglang.multimodal_gen.runtime.post_training.rollout_hooks import (
            SKIP_DIT_LOAD_UNSUPPORTED_REQUEST_ERROR,
        )

        valid = Req(
            sampling_params=SamplingParams(
                prompt="x",
                rollout=True,
                rollout_stop_step_index=-1,
                rollout_return_generated_output=False,
            )
        )
        self.assertIsNone(_skip_dit_load_error([valid], skip_dit_load=True))
        for bad_kwargs in (
            dict(
                rollout=False,
                rollout_return_generated_output=True,
            ),
            dict(
                rollout=True,
                rollout_stop_step_index=0,
                rollout_return_generated_output=False,
            ),
            dict(
                rollout=True,
                rollout_stop_step_index=None,
                rollout_return_generated_output=False,
            ),
            dict(
                rollout=True,
                rollout_stop_step_index=0,
                rollout_return_generated_output=True,
            ),
        ):
            bad = Req(sampling_params=SamplingParams(prompt="x", **bad_kwargs))
            self.assertEqual(
                _skip_dit_load_error([bad], skip_dit_load=True),
                SKIP_DIT_LOAD_UNSUPPORTED_REQUEST_ERROR,
            )
            self.assertIsNone(_skip_dit_load_error([bad], skip_dit_load=False))

        exc = rollout_api._engine_error(SKIP_DIT_LOAD_UNSUPPORTED_REQUEST_ERROR)
        self.assertEqual(exc.status_code, 400)

    def test_skip_dit_load_warmup_and_weight_update_guards(self):
        from sglang.multimodal_gen.runtime.post_training.gpu_worker_post_training_mixin import (
            GPUWorkerPostTrainingMixin,
        )
        from sglang.multimodal_gen.runtime.server_args import ServerArgs

        args = ServerArgs(model_path="dummy", skip_dit_load=True)
        self.assertEqual(args.warmup_mode, "off")
        with self.assertRaises(ValueError):
            ServerArgs(model_path="dummy", skip_dit_load=True, warmup_mode="server")
        with self.assertRaises(ValueError):
            ServerArgs(
                model_path="dummy",
                skip_dit_load=True,
                lora_path="/tmp/adapter.safetensors",
            )
        with self.assertRaises(ValueError):
            ServerArgs(
                model_path="dummy",
                skip_dit_load=True,
                lora_target_modules=["to_q"],
            )

        class _DummyWorker(GPUWorkerPostTrainingMixin):
            def __init__(self):
                self.pipeline = object()
                self.server_args = types.SimpleNamespace(skip_dit_load=True)

        worker = _DummyWorker()
        for fn in (
            lambda: worker.update_weights_from_disk("dummy"),
            lambda: worker.update_weights_from_tensor(types.SimpleNamespace()),
            lambda: worker.update_weights_from_distributed(types.SimpleNamespace()),
            lambda: worker.update_weights_from_tensor_checker(types.SimpleNamespace()),
        ):
            ok, msg = fn()
            self.assertFalse(ok)
            self.assertIn("--skip-dit-load", msg)

    def test_composed_pipeline_skip_dit_load_filters_denoisers(self):
        from sglang.multimodal_gen.configs.pipeline_configs.wan import (
            WanT2V480PConfig,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
            ComposedPipelineBase,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages import (
            DecodingStage,
            DenoisingStage,
        )
        from sglang.multimodal_gen.runtime.server_args import ServerArgs

        class _DummyPipeline(ComposedPipelineBase):
            pipeline_name = "DummyPipeline"
            _required_config_modules = [
                "tokenizer",
                "text_encoder",
                "vae",
                "scheduler",
                "transformer",
                "transformer_2",
            ]

            def load_modules(self, server_args, loaded_modules=None):
                return {name: object() for name in self.required_config_modules}

            def create_pipeline_stages(self, server_args):
                self.add_stage(
                    DenoisingStage(
                        transformer=self.get_module("transformer"),
                        scheduler=self.get_module("scheduler"),
                    )
                )
                self.add_stage(DecodingStage(vae=self.get_module("vae")))

        args = ServerArgs(
            model_path="dummy",
            skip_dit_load=True,
            pipeline_config=WanT2V480PConfig(),
        )
        with patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.base.get_global_server_args",
            return_value=args,
        ):
            pipeline = _DummyPipeline("dummy", args, executor=object())
        self.assertEqual(
            pipeline.required_config_modules,
            ["tokenizer", "text_encoder", "vae", "scheduler"],
        )
        self.assertNotIn("transformer", pipeline.modules)
        self.assertNotIn("transformer_2", pipeline.modules)
        self.assertIsNone(pipeline.get_module("transformer"))

    def test_skip_dit_load_rejects_unsupported_pipelines_at_startup(self):
        from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
        from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
            MiniMaxH3PipelineConfig,
        )
        from sglang.multimodal_gen.configs.pipeline_configs.wan import (
            WanT2V480PConfig,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
            ComposedPipelineBase,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages import (
            DecodingStage,
            DenoisingStage,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising import (
            MiniMaxH3DenoisingStage,
        )
        from sglang.multimodal_gen.runtime.server_args import ServerArgs

        class _CustomDenoisingStage(DenoisingStage):
            pass

        class _NoSkipDecodeStage(DecodingStage):
            skip_decode_supported = False

        def _make_pipeline(stage_factory, *, is_video=False, pipeline_config=None):
            class _P(ComposedPipelineBase):
                pipeline_name = "TestPipeline"
                is_video_pipeline = is_video
                _required_config_modules = ["vae", "scheduler", "transformer"]

                def load_modules(self, server_args, loaded_modules=None):
                    return {name: object() for name in self.required_config_modules}

                def create_pipeline_stages(self, server_args):
                    stage_factory(self)

            args = ServerArgs(
                model_path="dummy",
                skip_dit_load=True,
                pipeline_config=pipeline_config or WanT2V480PConfig(),
            )
            with patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.base.get_global_server_args",
                return_value=args,
            ):
                return _P("dummy", args, executor=object())

        # Unregistered pipeline_config (no denoising_env_args)
        unregistered_cfg = PipelineConfig()
        unregistered_cfg.dit_config.arch_config.num_attention_heads = 1
        with self.assertRaisesRegex(ValueError, "does not support --skip-dit-load"):
            _make_pipeline(
                lambda p: (
                    p.add_stage(DenoisingStage(transformer=None, scheduler=object())),
                    p.add_stage(DecodingStage(vae=object())),
                ),
                pipeline_config=unregistered_cfg,
            )

        # Custom DenoisingStage subclass that has not opted in
        with self.assertRaisesRegex(ValueError, "does not support --skip-dit-load"):
            _make_pipeline(
                lambda p: (
                    p.add_stage(
                        _CustomDenoisingStage(transformer=None, scheduler=object())
                    ),
                    p.add_stage(DecodingStage(vae=object())),
                )
            )

        # Decoding stage that does not support skipping decode
        with self.assertRaisesRegex(ValueError, "cannot skip VAE decode"):
            _make_pipeline(
                lambda p: (
                    p.add_stage(DenoisingStage(transformer=None, scheduler=object())),
                    p.add_stage(_NoSkipDecodeStage(vae=object())),
                )
            )

        # MiniMax H3 image pipeline (is_video_pipeline=False) rejected, video accepted
        with self.assertRaisesRegex(ValueError, "does not support --skip-dit-load"):
            _make_pipeline(
                lambda p: (
                    p.add_stage(MiniMaxH3DenoisingStage(transformer=None, pipeline=p)),
                    p.add_stage(DecodingStage(vae=object())),
                ),
                is_video=False,
                pipeline_config=MiniMaxH3PipelineConfig(),
            )
        video_p = _make_pipeline(
            lambda p: (
                p.add_stage(MiniMaxH3DenoisingStage(transformer=None, pipeline=p)),
                p.add_stage(DecodingStage(vae=object())),
            ),
            is_video=True,
            pipeline_config=MiniMaxH3PipelineConfig(),
        )
        self.assertIsNotNone(video_p)

    def test_init_skipped_component_configs_preserves_class_name_and_fails_fast(self):
        from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
            MiniMaxH3PipelineConfig,
        )
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
        from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
            ComposedPipelineBase,
        )
        from sglang.multimodal_gen.runtime.server_args import ServerArgs

        class _CfgPipeline(ComposedPipelineBase):
            pipeline_name = "CfgPipeline"
            _required_config_modules = ["vae"]
            _unfiltered_required_config_modules = ("vae", "transformer")

            def __init__(self, role=RoleType.MONOLITHIC):
                self._disagg_role = role
                self._required_config_modules = ["vae"]
                self._unfiltered_required_config_modules = ("vae", "transformer")
                self._extra_config_module_map = {}
                self._external_component_paths = {}
                self.model_path = "/tmp/dummy_model"

            def load_modules(self, server_args, loaded_modules=None):
                return {}

            def create_pipeline_stages(self, server_args):
                return

        # 1. Preserves _class_name for MiniMaxH3DiTConfig.update_model_arch
        cfg = MiniMaxH3PipelineConfig()
        args = ServerArgs(model_path="dummy", skip_dit_load=True, pipeline_config=cfg)
        pruned_hf_cfg = {
            "_class_name": "MiniMaxH3PrunedTransformer3DModel",
            "_diffusers_version": "0.33.0",
            "time_embed_dim": 640,
            "adaln_rank": 128,
            "time_table_size": 1001,
            "audio_enabled": True,
        }
        p = _CfgPipeline()
        with patch(
            "sglang.multimodal_gen.runtime.utils.hf_diffusers_utils.get_diffusers_component_config",
            return_value=dict(pruned_hf_cfg),
        ):
            p._init_skipped_component_configs(
                {"vae": ["diffusers", "VAE"], "transformer": ["diffusers", "DiT"]},
                args,
            )
        self.assertEqual(cfg.dit_config.arch_config.adaln_affine_input_dim, 640)
        self.assertEqual(cfg.dit_config.arch_config.time_embed_dim, 128)
        self.assertEqual(cfg.dit_config.arch_config.adaln_curve_grid, 1001)

        # 2. Fails fast when reading skipped denoiser config fails under skip_dit_load
        with (
            patch(
                "sglang.multimodal_gen.runtime.utils.hf_diffusers_utils.get_diffusers_component_config",
                side_effect=FileNotFoundError("missing config.json"),
            ),
            self.assertRaisesRegex(RuntimeError, "skip_dit_load=True"),
        ):
            p._init_skipped_component_configs(
                {"vae": ["diffusers", "VAE"], "transformer": ["diffusers", "DiT"]},
                args,
            )

        # 3. Does not touch transformer config in disagg mode when skip_dit_load=False
        disagg_args = ServerArgs(
            model_path="dummy",
            skip_dit_load=False,
            pipeline_config=MiniMaxH3PipelineConfig(),
        )
        p_disagg = _CfgPipeline(role=RoleType.ENCODER)
        with patch(
            "sglang.multimodal_gen.runtime.utils.hf_diffusers_utils.get_diffusers_component_config",
            side_effect=AssertionError("should not read transformer config in disagg"),
        ):
            p_disagg._init_skipped_component_configs(
                {"vae": ["diffusers", "VAE"], "transformer": ["diffusers", "DiT"]},
                disagg_args,
            )

    def test_filter_transformer_kwargs_without_transformer_uses_registered_env_args(
        self,
    ):
        from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
        from sglang.multimodal_gen.configs.pipeline_configs.wan import (
            WanT2V480PConfig,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages import DenoisingStage
        from sglang.multimodal_gen.runtime.server_args import ServerArgs

        args = ServerArgs(
            model_path="dummy",
            skip_dit_load=True,
            pipeline_config=WanT2V480PConfig(),
        )
        with patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.base.get_global_server_args",
            return_value=args,
        ):
            stage = DenoisingStage(transformer=None, scheduler=object())
        filtered = stage._filter_transformer_kwargs(
            {
                "encoder_hidden_states": "keep",
                "encoder_attention_mask": "drop",
                "guidance": "drop",
            },
            WanT2V480PConfig(),
        )
        self.assertEqual(filtered, {"encoder_hidden_states": "keep"})
        with self.assertRaisesRegex(RuntimeError, "no registered denoising_env_args"):
            stage._filter_transformer_kwargs(
                {"encoder_hidden_states": "x"}, PipelineConfig()
            )


if __name__ == "__main__":
    unittest.main()
