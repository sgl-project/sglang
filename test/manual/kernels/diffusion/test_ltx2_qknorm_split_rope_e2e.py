"""Opt-in LTX-2 QKNorm+RoPE decoded-quality and denoising validation."""

import gc
import json
import os
import socket
import statistics
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sglang.multimodal_gen.configs.models.dits.ltx_2 import (
    LTX2ArchConfig,
    LTX2Config,
    LTX2RopeType,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.attention import layer as attn_layer
from sglang.multimodal_gen.runtime.layers.attention.backends import sdpa
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import ltx_2 as ltx2_module
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)
from sglang.srt.environ import envs


@contextmanager
def _ltx2_attention_env():
    if not model_parallel_is_initialized():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            master_port = str(sock.getsockname()[1])
        ensure_distributed_env_defaults()
        with patch.dict(os.environ, {"MASTER_PORT": master_port}):
            maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    with ExitStack() as stack:
        for name, value in (
            ("get_attn_backend", sdpa.SDPABackend),
            ("get_compute_dtype", torch.bfloat16),
            ("get_sequence_parallel_world_size", 1),
            ("get_ring_parallel_world_size", 1),
            ("_resolve_sp_attention_mode", ("ulysses", False)),
            ("_maybe_install_backend_autotune", None),
        ):
            stack.enter_context(patch.object(attn_layer, name, return_value=value))
        stack.enter_context(set_forward_context(0, None))
        yield


def _split_rope_reference(x, cos, sin):
    batch = x.shape[0]
    _, num_heads, seq_len, _ = cos.shape
    last = 2 * cos.shape[-1]
    x = x.reshape(batch, seq_len, num_heads, last).swapaxes(1, 2)
    half = last // 2
    split_x = x.reshape(*x.shape[:-1], 2, half)
    first_x = split_x[..., :1, :]
    second_x = split_x[..., 1:, :]
    cos_u = cos.unsqueeze(-2)
    sin_u = sin.unsqueeze(-2)
    out = split_x * cos_u
    out[..., :1, :].addcmul_(-sin_u, second_x)
    out[..., 1:, :].addcmul_(sin_u, first_x)
    return (
        out.reshape(*out.shape[:-2], last)
        .swapaxes(1, 2)
        .reshape(batch, seq_len, num_heads * last)
    )


def _qknorm_rope_reference(
    q, k, q_norm, k_norm, q_cos, q_sin, k_cos, k_sin, *, eps, **_
):
    q_normalized = F.rms_norm(q.float(), (q.shape[-1],), q_norm.weight.float(), eps)
    k_normalized = F.rms_norm(k.float(), (k.shape[-1],), k_norm.weight.float(), eps)
    return (
        _split_rope_reference(q_normalized, q_cos, q_sin).to(dtype=q.dtype),
        _split_rope_reference(k_normalized, k_cos, k_sin).to(dtype=k.dtype),
    )


def _pixel_distribution_kl(reference, actual):
    bins = 256
    ref_hist = np.histogram(reference, bins=bins, range=(0.0, 1.0))[0]
    actual_hist = np.histogram(actual, bins=bins, range=(0.0, 1.0))[0]
    p = ref_hist.astype(np.float64) / ref_hist.sum()
    q = actual_hist.astype(np.float64) / actual_hist.sum()
    mask = p > 0
    assert np.all(q[mask] > 0)
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def _ssim_psnr(reference, actual):
    reference = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    mse = float(np.mean((reference - actual) ** 2))
    psnr = float("inf") if mse == 0 else float(20 * np.log10(1.0 / np.sqrt(mse)))

    def box_sum(values):
        integral = np.pad(values, ((4, 3), (4, 3), (0, 0))).cumsum(0).cumsum(1)
        return (
            integral[7:, 7:]
            - integral[:-7, 7:]
            - integral[7:, :-7]
            + integral[:-7, :-7]
        )

    mean_x = box_sum(reference) / 49.0
    mean_y = box_sum(actual) / 49.0
    var_x = 49.0 * (box_sum(reference * reference) / 49.0 - mean_x * mean_x) / 48.0
    var_y = 49.0 * (box_sum(actual * actual) / 49.0 - mean_y * mean_y) / 48.0
    covariance = 49.0 * (box_sum(reference * actual) / 49.0 - mean_x * mean_y) / 48.0
    c1 = 0.01**2
    c2 = 0.03**2
    ssim = ((2 * mean_x * mean_y + c1) * (2 * covariance + c2)) / (
        (mean_x * mean_x + mean_y * mean_y + c1) * (var_x + var_y + c2)
    )
    return float(np.mean(ssim)), psnr


@torch.no_grad()
def _decode_video_quality(default, actual, expected):
    from sglang.multimodal_gen.configs.models.vaes.ltx_video import (
        LTXVideoVAEArchConfig,
        LTXVideoVAEConfig,
    )
    from sglang.multimodal_gen.runtime.models.vaes.ltx_2_vae import (
        AutoencoderKLLTX2Video,
    )

    arch = LTXVideoVAEArchConfig(
        block_out_channels=[8, 16, 32],
        down_block_types=["LTX2VideoDownBlock3D"] * 3,
        spatio_temporal_scaling=[True] * 3,
        layers_per_block=[1, 1, 1, 1],
        downsample_type=["spatial", "temporal", "spatiotemporal"],
        decoder_block_out_channels=[8, 16, 32],
        decoder_spatio_temporal_scaling=[True] * 3,
        decoder_layers_per_block=[1, 1, 1, 1],
        decoder_inject_noise=[False] * 4,
        upsample_residual=[True] * 3,
        upsample_factor=[2] * 3,
    )
    vae = AutoencoderKLLTX2Video(LTXVideoVAEConfig(arch_config=arch)).cuda().eval()

    def decode(output):
        latent = output[0].reshape(1, 2, 4, 4, 128).permute(0, 4, 1, 2, 3)
        decoded = vae.decode(latent.float().contiguous(), return_dict=False)[0]
        assert torch.isfinite(decoded).all()
        frames = (decoded[0] / 2 + 0.5).clamp(0, 1).float()
        return frames.permute(1, 2, 3, 0).cpu().numpy()

    baseline_frames = decode(default)
    candidate_frames = decode(actual)
    oracle_frames = decode(expected)
    assert baseline_frames.shape == candidate_frames.shape == oracle_frames.shape
    assert baseline_frames.shape[-1] == 3
    ssim_values = []
    psnr_values = []
    lpips_values = []
    try:
        import lpips

        perceptual = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    except ImportError:
        perceptual = None
    for baseline, candidate, oracle in zip(
        baseline_frames, candidate_frames, oracle_frames, strict=True
    ):
        ssim, psnr = _ssim_psnr(baseline, candidate)
        ssim_values.append(ssim)
        psnr_values.append(psnr)
        if perceptual is not None:
            baseline_input = torch.from_numpy(baseline).permute(2, 0, 1).cuda()
            candidate_input = torch.from_numpy(candidate).permute(2, 0, 1).cuda()
            lpips_values.append(
                perceptual(
                    baseline_input.unsqueeze(0) * 2 - 1,
                    candidate_input.unsqueeze(0) * 2 - 1,
                ).item()
            )
        np.testing.assert_array_equal(oracle, candidate)
    result = {
        "decoded_shape": list(candidate_frames.shape),
        "decoded_bitwise_equal": bool(
            np.array_equal(baseline_frames, candidate_frames)
        ),
        "decoded_max_abs_diff": float(
            np.max(np.abs(baseline_frames - candidate_frames))
        ),
        "pixel_histogram_kl": _pixel_distribution_kl(baseline_frames, candidate_frames),
        "ssim_mean": float(np.mean(ssim_values)),
        "ssim_worst_frame": float(np.min(ssim_values)),
        "psnr_mean_db": float(np.mean(psnr_values)),
        "psnr_worst_frame_db": float(np.min(psnr_values)),
        "lpips_mean": float(np.mean(lpips_values)) if lpips_values else None,
        "lpips_worst_frame": float(np.max(lpips_values)) if lpips_values else None,
        "oracle_decoded_bitwise_equal": True,
    }
    assert result["decoded_bitwise_equal"]
    print("DECODE_QUALITY " + json.dumps(result, sort_keys=True), flush=True)


@torch.no_grad()
def _validate_complete_transformer_and_decode():
    torch.cuda.manual_seed(20261126)
    with _ltx2_attention_env():
        arch = LTX2ArchConfig(
            num_layers=1,
            num_attention_heads=2,
            attention_head_dim=32,
            in_channels=128,
            out_channels=128,
            cross_attention_dim=64,
            caption_channels=64,
            audio_num_attention_heads=2,
            audio_attention_head_dim=16,
            audio_in_channels=128,
            audio_out_channels=128,
            audio_cross_attention_dim=32,
            rope_type=LTX2RopeType.SPLIT,
        )
        model = ltx2_module.LTX2VideoTransformer3DModel(
            LTX2Config(arch_config=arch), hf_config={}
        ).to(device="cuda", dtype=torch.bfloat16)
        model.eval()
        for parameter in model.parameters():
            parameter.normal_(0, 0.05)
        encoder_mask = torch.ones(1, 6, device="cuda", dtype=torch.int64)
        encoder_mask[:, 4:] = 0
        forward_kwargs = {
            "hidden_states": torch.randn(
                1, 32, 128, device="cuda", dtype=torch.bfloat16
            ),
            "audio_hidden_states": torch.randn(
                1, 5, 128, device="cuda", dtype=torch.bfloat16
            ),
            "encoder_hidden_states": torch.randn(
                1, 6, 64, device="cuda", dtype=torch.bfloat16
            ),
            "audio_encoder_hidden_states": torch.randn(
                1, 6, 64, device="cuda", dtype=torch.bfloat16
            ),
            "timestep": torch.tensor([500.0], device="cuda"),
            "encoder_attention_mask": encoder_mask,
            "audio_encoder_attention_mask": encoder_mask,
            "num_frames": 2,
            "height": 4,
            "width": 4,
            "audio_num_frames": 5,
        }
        reference_qk = []

        def reference_dispatch(*args, **kwargs):
            result = _qknorm_rope_reference(*args, **kwargs)
            reference_qk.append(result)
            return result

        with patch.object(
            ltx2_module,
            "_ltx2_try_fused_qknorm_split_rope",
            side_effect=reference_dispatch,
        ):
            expected = model(**forward_kwargs)

        def observed_forward():
            calls = []
            real_dispatch = ltx2_module.ltx2_qknorm_split_rope_cuda

            def capture(*args, **kwargs):
                result = real_dispatch(*args, **kwargs)
                calls.append((kwargs["backend"], result))
                return result

            with patch.object(
                ltx2_module, "ltx2_qknorm_split_rope_cuda", side_effect=capture
            ):
                outputs = model(**forward_kwargs)
            return outputs, calls

        ltx2_module._LTX2_QKNORM_SPLIT_ROPE_CUDA_DISABLED = False
        default, default_calls = observed_forward()
        with envs.SGLANG_USE_LTX2_QKNORM_SPLIT_ROPE_VIBECUDA.override(True):
            actual, actual_calls = observed_forward()
        restored, restored_calls = observed_forward()

    expected_calls = 4 * len(model.transformer_blocks)
    assert len(reference_qk) == len(actual_calls) == expected_calls
    assert [backend for backend, _ in actual_calls] == ["vibecuda"] * expected_calls
    assert [backend for backend, _ in default_calls] == ["kda"] * expected_calls
    assert [backend for backend, _ in restored_calls] == ["kda"] * expected_calls
    for (_, actual_qk), expected_qk in zip(actual_calls, reference_qk, strict=True):
        assert all(
            torch.equal(a, e) for a, e in zip(actual_qk, expected_qk, strict=True)
        )
    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert all(torch.equal(a, e) for a, e in zip(restored, default, strict=True))
    print(
        f"COMPLETE_TRANSFORMER PASS ({expected_calls} exact fused sites; KDA restored)",
        flush=True,
    )
    _decode_video_quality(default, actual, expected)


@torch.no_grad()
def _validate_denoising():
    gc.collect()
    torch.cuda.empty_cache()

    def run_trajectory(model, inputs, steps=20, retain=False):
        video = inputs["hidden_states"].clone()
        audio = inputs["audio_hidden_states"].clone()
        trace = []
        for step in range(steps):
            kwargs = dict(inputs)
            kwargs["hidden_states"] = video
            kwargs["audio_hidden_states"] = audio
            kwargs["timestep"] = torch.tensor([1000.0 - step * 50.0], device="cuda")
            video_update, audio_update = model(**kwargs)
            video = video - 0.025 * video_update.reshape(video.shape)
            audio = audio - 0.025 * audio_update.reshape(audio.shape)
            if retain:
                assert torch.isfinite(video).all() and torch.isfinite(audio).all()
                trace.append((video.clone(), audio.clone()))
        return trace if retain else (video, audio)

    def profile_trajectory(model, inputs, backend):
        with (
            envs.SGLANG_USE_LTX2_QKNORM_SPLIT_ROPE_VIBECUDA.override(
                backend == "vibecuda"
            ),
            torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof,
        ):
            run_trajectory(model, inputs)
        events = [
            event
            for event in prof.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
        replaced = [
            event
            for event in events
            if "ltx2" in event.name.lower() and "qknorm" in event.name.lower()
        ]
        assert replaced
        return {
            "kernel_ms": sum(event.device_time_total for event in replaced) / 1000,
            "launches": len(replaced),
            "total_gpu_ms": sum(event.device_time_total for event in events) / 1000,
        }

    results = []
    for stage, video_tokens, height, width in (
        ("stage1", 1536, 16, 32),
        ("stage2", 6144, 32, 64),
    ):
        torch.cuda.manual_seed(20261128)
        with _ltx2_attention_env():
            arch = LTX2ArchConfig(
                num_layers=8,
                num_attention_heads=32,
                attention_head_dim=128,
                rope_type=LTX2RopeType.SPLIT,
            )
            model = ltx2_module.LTX2VideoTransformer3DModel(
                LTX2Config(arch_config=arch), hf_config={}
            ).to(device="cuda", dtype=torch.bfloat16)
            model.eval()
            for parameter in model.parameters():
                parameter.normal_(0, 0.05)
            inputs = {
                "hidden_states": torch.randn(
                    1, video_tokens, 128, device="cuda", dtype=torch.bfloat16
                ),
                "audio_hidden_states": torch.randn(
                    1, 126, 128, device="cuda", dtype=torch.bfloat16
                ),
                "encoder_hidden_states": torch.randn(
                    1, 128, 3840, device="cuda", dtype=torch.bfloat16
                ),
                "audio_encoder_hidden_states": torch.randn(
                    1, 128, 3840, device="cuda", dtype=torch.bfloat16
                ),
                "timestep": torch.tensor([1000.0], device="cuda"),
                "encoder_attention_mask": torch.ones(
                    1, 128, device="cuda", dtype=torch.int64
                ),
                "audio_encoder_attention_mask": torch.ones(
                    1, 128, device="cuda", dtype=torch.int64
                ),
                "num_frames": 3,
                "height": height,
                "width": width,
                "audio_num_frames": 126,
            }
            ltx2_module._LTX2_QKNORM_SPLIT_ROPE_CUDA_DISABLED = False
            for enabled in (False, True):
                with envs.SGLANG_USE_LTX2_QKNORM_SPLIT_ROPE_VIBECUDA.override(enabled):
                    run_trajectory(model, inputs, steps=1)
            traces = {}
            for backend in ("kda", "vibecuda"):
                with envs.SGLANG_USE_LTX2_QKNORM_SPLIT_ROPE_VIBECUDA.override(
                    backend == "vibecuda"
                ):
                    traces[backend] = run_trajectory(model, inputs, retain=True)
            for baseline_step, candidate_step in zip(
                traces["kda"], traces["vibecuda"], strict=True
            ):
                assert all(
                    torch.equal(baseline, candidate)
                    for baseline, candidate in zip(
                        baseline_step, candidate_step, strict=True
                    )
                )
            timings = {"kda": [], "vibecuda": []}
            peaks = {"kda": [], "vibecuda": []}
            for repeat in range(5):
                order = ("kda", "vibecuda")
                if repeat % 2:
                    order = tuple(reversed(order))
                for backend in order:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    with envs.SGLANG_USE_LTX2_QKNORM_SPLIT_ROPE_VIBECUDA.override(
                        backend == "vibecuda"
                    ):
                        start = time.perf_counter()
                        run_trajectory(model, inputs)
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - start
                    timings[backend].append(elapsed)
                    peaks[backend].append(torch.cuda.max_memory_allocated() / 2**30)
            profiles = {
                backend: profile_trajectory(model, inputs, backend)
                for backend in ("kda", "vibecuda")
            }
        baseline_s = statistics.median(timings["kda"])
        candidate_s = statistics.median(timings["vibecuda"])
        result = {
            "stage": stage,
            "device": torch.cuda.get_device_name(),
            "steps": 20,
            "layers": 8,
            "video_tokens": video_tokens,
            "audio_tokens": 126,
            "all_steps_bitwise_equal": True,
            "baseline_ms": baseline_s * 1000,
            "candidate_ms": candidate_s * 1000,
            "baseline_samples_ms": [value * 1000 for value in timings["kda"]],
            "candidate_samples_ms": [value * 1000 for value in timings["vibecuda"]],
            "e2e_speedup": baseline_s / candidate_s,
            "baseline_steps_per_s": 20 / baseline_s,
            "candidate_steps_per_s": 20 / candidate_s,
            "baseline_peak_gib": max(peaks["kda"]),
            "candidate_peak_gib": max(peaks["vibecuda"]),
            "peak_ratio": max(peaks["vibecuda"]) / max(peaks["kda"]),
            "baseline_operator": profiles["kda"],
            "candidate_operator": profiles["vibecuda"],
            "operator_speedup": profiles["kda"]["kernel_ms"]
            / profiles["vibecuda"]["kernel_ms"],
            "baseline_operator_share": profiles["kda"]["kernel_ms"]
            / profiles["kda"]["total_gpu_ms"],
        }
        results.append(result)
        print("E2E_QUALITY_PERF " + json.dumps(result, sort_keys=True), flush=True)
        del model, inputs, traces
        gc.collect()
        torch.cuda.empty_cache()
    print(
        "E2E_AGGREGATE "
        + json.dumps(
            {
                "e2e_geomean": float(
                    np.exp(np.mean([np.log(r["e2e_speedup"]) for r in results]))
                ),
                "operator_geomean": float(
                    np.exp(np.mean([np.log(r["operator_speedup"]) for r in results]))
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ltx2_qknorm_split_rope_e2e():
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("VibeCUDA LTX-2 validation requires SM100 or SM103")
    _validate_complete_transformer_and_decode()
    _validate_denoising()
