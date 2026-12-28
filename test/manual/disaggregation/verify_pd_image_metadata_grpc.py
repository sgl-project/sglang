"""Compare native gRPC P/D with full images and Prefill-transferred metadata.

Run once against default P/D with ``--mode original --report original.json``.
Then restart P/D with SGLANG_PD_MEDIA_METADATA_MODE=transfer (same model and
capacity on both workers) and run with ``--mode transfer --baseline original.json``.
Generate Python stubs from proto/ with grpc_tools.protoc and put them on PYTHONPATH.
"""

import argparse
import base64
import io
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc
from PIL import Image
from transformers import AutoProcessor

from sglang.api.v1 import generate_pb2, service_pb2_grpc


def png_uri(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def build_request(rid, ids, sources, host, port, room, max_new_tokens):
    req = generate_pb2.GenerateRequest(stream=False)
    req.rid.one = rid
    req.input_ids.one.ids.extend(ids)
    req.return_logprob.one = True
    req.bootstrap_host.one.value = host
    req.bootstrap_port.one.value = port
    req.bootstrap_room.one.value = room
    params = req.sampling_params.one
    params.temperature = 0
    params.max_new_tokens = max_new_tokens
    params.ignore_eos = True
    for source in sources:
        req.image_data.many.items.add().item.source = source
    return req


def terminal(stub, body):
    frames = []
    for item in stub.Generate(body, timeout=90):
        if item.HasField("error"):
            raise RuntimeError(item.error.error.message)
        if item.frame.meta_info.HasField("finish_reason"):
            frames.append(item.frame)
    if len(frames) != 1:
        raise AssertionError(f"Expected one terminal frame, got {len(frames)}")
    return frames[0]


def run_case(
    args, prefill, decode, executor, plain, expanded, sources, *, mismatch=False
):
    room = uuid.uuid4().int & ((1 << 62) - 1)
    rid = "pd-media-" + uuid.uuid4().hex
    host, port = args.bootstrap_host, args.bootstrap_port
    p = build_request(rid, plain, sources, host, port, room, 1)
    if args.mode == "original":
        d = build_request(rid, plain, sources, host, port, room, 12)
    else:
        d = build_request(rid, expanded, [], host, port, room, 12)
    assert d.HasField("image_data") == (args.mode == "original" and bool(sources))
    pending = executor.submit(terminal, decode, d)
    pf = terminal(prefill, p)
    assert pf.meta_info.finish_reason.WhichOneof("kind") in ("length", "stop")
    try:
        df = pending.result()
    except (grpc.RpcError, RuntimeError) as exc:
        if mismatch and "expanded prompt does not match" in str(exc):
            return {"rid": rid, "rejected": True}
        raise
    finish = df.meta_info.finish_reason
    if mismatch:
        assert finish.WhichOneof("kind") == "abort", finish
        assert "expanded prompt does not match" in finish.abort.message, finish
        return {"rid": rid, "rejected": True}
    assert finish.WhichOneof("kind") == "length", finish
    assert pf.meta_info.prompt_tokens == df.meta_info.prompt_tokens == len(expanded)
    tokens = list(df.output_ids.ids)
    logprobs = [
        [p.token_id, p.logprob if p.HasField("logprob") else None]
        for p in df.meta_info.output_token_logprobs.entries
    ]
    assert len(tokens) == len(logprobs) == 12
    assert [entry[0] for entry in logprobs] == tokens
    assert pf.meta_info.image_tokens == df.meta_info.image_tokens
    return {
        "rid": rid,
        "prompt_tokens": df.meta_info.prompt_tokens,
        "image_tokens": df.meta_info.image_tokens,
        "tokens": tokens,
        "logprobs": logprobs,
        "decode_request_bytes": d.ByteSize(),
    }


def prompts(processor, images):
    tokenizer = processor.tokenizer
    image_token = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    content = "\n".join("<|vision_start|><|image_pad|><|vision_end|>" for _ in images)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": content + "\nName the colors in order."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not images:
        return ids, ids
    vision = processor.image_processor
    grids = vision(images, return_tensors="pt").image_grid_thw.tolist()
    assert ids.count(image_token) == len(grids) == len(images)
    row_counts = iter(t * h * w // vision.merge_size**2 for t, h, w in grids)
    expanded = []
    for token in ids:
        expanded.extend([token] * next(row_counts) if token == image_token else [token])
    return ids, expanded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prefill", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--bootstrap-host", default="127.0.0.1")
    parser.add_argument("--bootstrap-port", required=True, type=int)
    parser.add_argument("--mode", required=True, choices=("original", "transfer"))
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.mode == "transfer" and args.baseline is None:
        parser.error("--baseline is required in transfer mode")
    processor = AutoProcessor.from_pretrained(args.model)
    a = Image.new("RGB", (224, 224), "red")
    b = Image.new("RGB", (320, 256), "blue")
    cases = {"A": [a], "A+B": [a, b], "B+A": [b, a], "A+A": [a, a], "text": []}
    results = {}
    with (
        grpc.insecure_channel(args.prefill) as p_channel,
        grpc.insecure_channel(args.decode) as d_channel,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        p = service_pb2_grpc.SglangServiceStub(p_channel)
        d = service_pb2_grpc.SglangServiceStub(d_channel)
        if args.mode == "transfer":
            plain, expanded = prompts(processor, [a])
            wrong = [*expanded[:-1], expanded[-1] + 1]
            results["mismatch"] = run_case(
                args, p, d, executor, plain, wrong, [png_uri(a)], mismatch=True
            )
        for name, images in cases.items():
            plain, expanded = prompts(processor, images)
            results[name] = run_case(
                args, p, d, executor, plain, expanded, list(map(png_uri, images))
            )
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        for name in cases:
            for key in ("prompt_tokens", "image_tokens", "tokens", "logprobs"):
                assert results[name][key] == baseline[name][key], (name, key)
    args.report.write_text(json.dumps(results, indent=2) + "\n")
    print(f"{args.mode}: {len(results)} native gRPC P/D cases passed", flush=True)


if __name__ == "__main__":
    main()
