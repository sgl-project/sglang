"""Exercise the decode vote without GPUs or a transfer engine.

PYTHONPATH=python:test/registered/unit/disaggregation torchrun --standalone \
    --nproc-per-node=4 test/manual/disaggregation/verify_pd_media_agreement.py
"""

from datetime import timedelta

import msgspec
import torch
import torch.distributed as dist
from test_media_metadata import (
    EXPANDED_IDS,
    IDENTITY,
    IMAGE_TOKEN_ID,
    MediaMetadata,
    decode_request,
    export_metadata,
    import_metadata,
    prefill_request,
)


@torch.inference_mode()
def check(case):
    faulty = dist.get_rank() == dist.get_world_size() - 1
    text = case == "text" or (faulty and case == "mixed")
    req = decode_request([1, 2] if text else EXPANDED_IDS)
    req.rid = "other" if faulty and case == "rid" else "r"
    req.bootstrap_room = 42 if faulty and case == "room" else 41
    if case == "prompt":
        req.origin_input_ids[-1] += 1
    original = list(req.origin_input_ids)

    def read():
        if text:
            return b""
        payload = export_metadata(prefill_request(), merge_size=2, capacity=4096)
        if faulty:
            if case == "identity":
                meta = msgspec.msgpack.decode(payload, type=MediaMetadata)
                meta.images[0].identity = bytes(32)
                return msgspec.msgpack.encode(meta)
            if case == "invalid":
                return b"\xc1"
            if case == "slot":
                raise ValueError("invalid slot length")
        return payload

    try:
        import_metadata(
            read,
            req,
            merge_size=2,
            image_token_id=IMAGE_TOKEN_ID,
            expected_image_tokens=0 if text else 6,
            group=dist.group.WORLD,
        )
    except ValueError as exc:
        expected = (
            "expanded prompt does not match" if case == "prompt" else "ranks disagree"
        )
        assert expected in str(exc)
        assert case not in ("image", "text", "recovery")
        assert req.multimodal_inputs is None
        assert list(req.origin_input_ids) == original
    else:
        assert case in ("image", "text", "recovery")
        if text:
            assert req.multimodal_inputs is None
        else:
            assert req.multimodal_inputs.mm_items[0].identity == IDENTITY
    dist.barrier()
    if dist.get_rank() == 0:
        print(f"PASS tp={dist.get_world_size()} {case}", flush=True)


if __name__ == "__main__":
    dist.init_process_group("gloo", timeout=timedelta(seconds=45))
    try:
        assert dist.get_world_size() > 1
        for case in (
            "image",
            "text",
            "mixed",
            "invalid",
            "slot",
            "prompt",
            "rid",
            "room",
            "identity",
            "recovery",
        ):
            check(case)
    finally:
        dist.destroy_process_group()
