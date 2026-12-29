# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import pytest
import torch

from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
    decode_message,
    encode_message,
    local_types,
)
from sglang.multimodal_gen.runtime.distributed.rank_wire import (
    export_peer_tensor,
    open_peer_tensor,
)
from sglang.multimodal_gen.runtime.ipc.cuda import (
    CudaIpcRef,
    _map_tree,
    attach_cuda_tensors,
    detach_cuda_tensors,
    materialize_cuda_refs,
    release_retained_producer_tensors,
    spill_cuda_tensors,
)
from sglang.srt.utils.media_wire import MediaDecoder, encode_media


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for CUDA IPC tests")


def test_ipc_handle_message_is_much_smaller_than_tensor() -> None:
    _require_cuda()
    tensor = torch.ones(16, 90, 160, device="cuda", dtype=torch.bfloat16)
    ref = CudaIpcRef.from_tensor(tensor)
    assert len(encode_message(ref)) < 2048
    rebuilt = ref.materialize()
    assert rebuilt.device.type == "cuda"
    assert rebuilt.shape == tensor.shape
    assert rebuilt.dtype == tensor.dtype
    assert torch.equal(rebuilt, tensor)


def test_local_views_share_storage_but_have_independent_ipc_exports():
    _require_cuda()
    tensor = torch.arange(32, device="cuda")
    first, second = tensor[:8], tensor[8:]
    refs = [CudaIpcRef.from_tensor(view) for view in (first, second)]
    decoded = decode_message(encode_message(refs), local_types())
    for ref, view in zip(decoded, (first, second)):
        rebuilt = ref.materialize()
        assert torch.equal(rebuilt, view)
        assert rebuilt.data_ptr() != view.data_ptr()


def test_spill_does_not_mutate_caller_req_tensors() -> None:
    _require_cuda()

    @dataclass
    class _Holder:
        latents: torch.Tensor
        prompt_embeds: list

    latents = torch.arange(24, device="cuda", dtype=torch.float32).reshape(2, 3, 4)
    embeds = [torch.ones(3, 5, device="cuda", dtype=torch.float32)]
    holder = _Holder(latents=latents, prompt_embeds=embeds)

    spilled = spill_cuda_tensors(holder)
    assert isinstance(spilled.latents, CudaIpcRef)
    assert isinstance(spilled.prompt_embeds[0], CudaIpcRef)
    assert holder.latents is latents
    assert holder.prompt_embeds[0] is embeds[0]

    restored = materialize_cuda_refs(spilled)
    assert torch.equal(restored.latents, latents)
    assert torch.equal(restored.prompt_embeds[0], embeds[0])


def test_detach_attach_keeps_non_cuda_fields() -> None:
    _require_cuda()

    @dataclass
    class _Holder:
        extra: dict
        vae_image_sizes: list
        image_embeds: list
        latents: torch.Tensor
        prompt_embeds: list

    latents = torch.arange(24, device="cuda", dtype=torch.float32).reshape(2, 3, 4)
    embeds = [torch.ones(2, 8, device="cuda", dtype=torch.float32)]
    holder = _Holder(
        extra={"comfyui_session_id": "run-1"},
        vae_image_sizes=[(64, 48)],
        image_embeds=[],
        latents=latents,
        prompt_embeds=embeds,
    )

    skeleton, tensors = detach_cuda_tensors(holder)
    assert holder.latents is latents
    assert skeleton.extra["comfyui_session_id"] == "run-1"
    assert skeleton.vae_image_sizes == [(64, 48)]
    assert skeleton.image_embeds == []
    assert skeleton.latents is None

    restored = attach_cuda_tensors(skeleton, tensors)
    assert restored.extra["comfyui_session_id"] == "run-1"
    assert restored.vae_image_sizes == [(64, 48)]
    assert restored.image_embeds == []
    assert restored.latents.device.type == "cuda"
    assert torch.equal(restored.latents, latents)
    assert torch.equal(restored.prompt_embeds[0], embeds[0])


def test_cross_process_peer_metadata() -> None:
    _require_cuda()
    ctx = torch.multiprocessing.get_context("spawn")
    tensor = torch.arange(80, device="cuda", dtype=torch.float32).reshape(5, 16)[1:]
    metadata = encode_media(export_peer_tensor(tensor))
    assert len(metadata) < 2048
    queue = ctx.Queue()
    proc = ctx.Process(target=_peer_child, args=(queue, metadata))
    proc.start()
    try:
        assert queue.get(timeout=45) == ((4, 16), 16.0, 79.0)
    finally:
        proc.join(timeout=15)
        if proc.is_alive():
            proc.kill()
            proc.join()
    assert proc.exitcode == 0


def _peer_child(queue, payload):
    t = open_peer_tensor(MediaDecoder().decode(payload))
    queue.put((tuple(t.shape), float(t[0, 0]), float(t[-1, -1])))


def test_cross_process_ipc_roundtrip() -> None:
    _require_cuda()
    ctx = torch.multiprocessing.get_context("spawn")
    tensor = torch.arange(64, device="cuda", dtype=torch.float32).reshape(4, 16)
    ref = CudaIpcRef.from_tensor(tensor)
    queue = ctx.Queue()
    proc = ctx.Process(target=_cross_process_child, args=(queue, encode_message(ref)))
    proc.start()
    try:
        shape, dtype, first, last = queue.get(timeout=30)
    finally:
        proc.join(timeout=30)
        if proc.is_alive():
            proc.kill()
            proc.join()
        release_retained_producer_tensors()
    assert proc.exitcode == 0
    assert shape == (4, 16)
    assert dtype == "torch.float32"
    assert first == 0.0
    assert last == 63.0


def _cross_process_child(queue, payload: bytes) -> None:
    ref = decode_message(payload, local_types())
    rebuilt = ref.materialize()
    queue.put(
        (
            tuple(rebuilt.shape),
            str(rebuilt.dtype),
            float(rebuilt.reshape(-1)[0]),
            float(rebuilt.reshape(-1)[-1]),
        )
    )


def test_tree_walk_reaches_tensors_nested_in_req_extra() -> None:
    """ControlNet residuals ride in req.extra as dict -> list -> tensor (None gaps)."""

    @dataclass
    class _Holder:
        extra: dict

    residual = torch.ones(1, 4, 8)
    holder = _Holder(
        extra={"comfyui_control": {"input": [residual, None], "output": [residual]}}
    )
    seen = []

    def mark(value):
        if isinstance(value, torch.Tensor):
            seen.append(value)
            return "ref"
        return value

    mapped = _map_tree(holder, mark, copy_dataclasses=True)
    assert len(seen) == 2
    assert mapped.extra["comfyui_control"] == {
        "input": ["ref", None],
        "output": ["ref"],
    }
    assert holder.extra["comfyui_control"]["input"][0] is residual


def _check_weight_payload(payload):
    from sglang.multimodal_gen.runtime.post_training.weight_wire import (
        decode_named_tensors,
    )

    pairs = dict(decode_named_tensors(payload))
    view = pairs["view"]
    assert view.is_cuda and view.dtype == torch.float32
    assert view is pairs["alias"]
    assert view.shape == (1024, 512)
    assert (view[0, 0].item(), view[-1, -1].item()) == (512, 1025 * 512 - 1)
    assert torch.equal(pairs["transposed"], view.T)
    assert pairs["cpu"].device.type == "cpu"


def test_weight_update_uses_ipc_for_cuda_only():
    _require_cuda()
    from sglang.multimodal_gen.runtime.post_training.weight_wire import (
        decode_named_tensors,
        encode_named_tensors,
    )

    view = torch.arange(1025 * 512, device="cuda", dtype=torch.float32).view(1025, 512)[
        1:
    ]
    weights = [
        ("view", view),
        ("alias", view),
        ("transposed", view.T),
        ("cpu", torch.ones(2)),
    ]
    inline = encode_named_tensors(weights, use_cuda_ipc=False)
    restored = dict(decode_named_tensors(inline))
    torch.testing.assert_close(restored["view"], view.cpu())
    assert restored["view"] is restored["alias"]

    if torch.version.cuda is None:
        pytest.skip("CUDA IPC weight sharing is CUDA-only")

    payload = encode_named_tensors(weights, output_str=True)
    assert len(payload) < 2048
    ctx = torch.multiprocessing.get_context("spawn")
    proc = ctx.Process(target=_check_weight_payload, args=(payload,))
    proc.start()
    proc.join(timeout=60)
    if proc.is_alive():
        proc.kill()
        proc.join()
    assert proc.exitcode == 0


def test_weight_update_resolves_producer_gpu_uuid():
    _require_cuda()
    if torch.version.cuda is None:
        pytest.skip("CUDA IPC weight sharing is CUDA-only")
    from sglang.multimodal_gen.runtime.post_training.weight_wire import (
        _resolve_cuda_device,
    )

    last = torch.cuda.device_count() - 1
    uid = str(torch.cuda.get_device_properties(last).uuid)
    assert _resolve_cuda_device(uid) == last
    assert _resolve_cuda_device(f"GPU-{uid.upper()}") == last
    assert (
        _resolve_cuda_device("00000000-0000-0000-0000-000000000000")
        == torch.cuda.current_device()
    )


def test_comfyui_cuda_generator_roundtrips_to_worker_gpu():
    _require_cuda()
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

    gen = torch.Generator("cuda").manual_seed(2026)
    _ = torch.randn(4, device="cuda", generator=gen)
    ref_gen = torch.Generator("cuda")
    ref_gen.set_state(gen.get_state())
    expected_next = torch.randn(8, device="cuda", generator=ref_gen)

    req = Req(
        sampling_params=SamplingParams(prompt="", width=64, height=64, num_frames=1),
        latents=torch.ones(1, 4, 4, device="cuda"),
        generator=[gen],
        extra={"comfyui_session_id": "cuda-sampler-step"},
    )
    payload = encode_message(spill_cuda_tensors([req]))
    decoded = decode_message(payload, local_types())
    restored = materialize_cuda_refs(
        decoded, device=torch.device(f"cuda:{torch.cuda.current_device()}")
    )
    restored_gen = restored[0].generator[0]
    assert isinstance(restored_gen, torch.Generator)
    assert restored_gen.device.type == "cuda"
    actual_next = torch.randn(8, device="cuda", generator=restored_gen)
    torch.testing.assert_close(actual_next, expected_next)
    release_retained_producer_tensors()


def test_release_unopened_cuda_weights_reclaims_producer_allocation():
    _require_cuda()
    if torch.version.cuda is None:
        pytest.skip("CUDA IPC weight sharing is CUDA-only")
    import gc

    from sglang.multimodal_gen.runtime.post_training.weight_wire import (
        encode_named_tensors,
        release_unopened_cuda_weights,
    )

    gc.collect()
    torch.cuda.ipc_collect()
    baseline = torch.cuda.memory_allocated()

    big = torch.ones(4 * 1024 * 1024, device="cuda", dtype=torch.float32)
    payload = encode_named_tensors([("w", big), ("alias", big)], output_str=True)
    assert release_unopened_cuda_weights(payload) == 1
    del big
    gc.collect()
    torch.cuda.ipc_collect()
    assert torch.cuda.memory_allocated() <= baseline
