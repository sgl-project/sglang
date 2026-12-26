"""Exercise #51754 + #51560 against native api.v1 Prefill/Decode listeners.

Generate Python protobuf stubs from proto/ with grpc_tools.protoc and add their
output folder to PYTHONPATH. Supply JSON cases with name, images (encoder media
URLs), prefill_ids (unexpanded), decode_ids (expanded), and optional expected
output_ids. Run warm-A, A+B, B+A, and A+A in that order. To check actual vision
forward calls, enable encoder metrics, point --encoder-metrics-url to the idle
encoder's /metrics, and give each case an expected_encoder_forwards count.
Record Prefill's grid order and Decode's media reads at their respective workers.
"""

import argparse
import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import grpc
from sglang.api.v1 import generate_pb2, service_pb2_grpc


def encoder_forward_count(url):
    metric = "sglang:encoder_model_forward_seconds"
    with urlopen(url, timeout=5) as response:
        lines = response.read().decode().splitlines()
    if f"# TYPE {metric} histogram" not in lines:
        raise ValueError("Encoder metrics endpoint lacks the model-forward histogram")
    sample = re.compile(rf"{re.escape(metric)}_count(?:\{{[^}}]*\}})?\s+(\S+)")
    return sum(float(m[1]) for line in lines if (m := sample.fullmatch(line)))


def generate(stub, body):
    frames = []
    for item in stub.Generate(body, timeout=60):
        if item.HasField("error"):
            raise RuntimeError(item.error)
        frames.append(item.frame)
    if not frames:
        raise RuntimeError("native Generate returned no frames")
    finish = frames[-1].meta_info.finish_reason.WhichOneof("kind")
    if finish not in ("stop", "length"):
        raise RuntimeError(f"native Generate did not complete successfully: {finish}")
    return frames[-1]


def encode(encoder, rid, images, index=0, total=1):
    body = {
        "req_id": f"{rid}_local_part_{index}",
        "mm_items": images,
        "modality": "IMAGE",
        "part_idx": index,
        "num_parts": total,
    }
    with urlopen(
        Request(
            f"{encoder.rstrip('/')}/encode",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        ),
        timeout=60,
    ) as response:
        response.read()


def serve_case(args, case, prefill, decode, executor):
    rid = case.get("rid") or uuid.uuid4().hex
    images = case["images"]
    room = uuid.uuid4().int & ((1 << 62) - 1)
    p = generate_pb2.GenerateRequest(stream=True)
    p.rid.one = rid
    p.input_ids.one.ids.extend(case["prefill_ids"])
    p.bootstrap_host.one.value = args.bootstrap_host
    p.bootstrap_port.one.value = args.bootstrap_port
    p.bootstrap_room.one.value = room
    p.sampling_params.one.temperature = 0
    p.sampling_params.one.max_new_tokens = 1

    d = generate_pb2.GenerateRequest()
    d.CopyFrom(p)
    del d.input_ids.one.ids[:]
    d.input_ids.one.ids.extend(case["decode_ids"])
    d.sampling_params.one.max_new_tokens = 8
    # A cache publisher uses native /scheduler_receive_url for each staged
    # {rid}_local_part_{index}. The router owns lookup and pins those artifacts.
    # A fixed case RID lets the test publisher stage them before Generate.
    sources = case.get("image_sources")
    if sources is None:
        handoff = {
            "encoder_url": args.encoder,
            "parts": [{"modality": "IMAGE", "items": len(images)}],
        }
        dispatch = [(0, images)]
    else:
        if len(sources) != len(images) or not sources:
            raise ValueError("one source is required for each image")
        if any(s not in ("cache", "encoder") for s in sources):
            raise ValueError("unknown image source")
        if "cache" in sources and (not args.cache or not case.get("rid")):
            raise ValueError("cached cases require --cache and a pre-staged RID")
        handoff = {
            "image_sources": [
                {"url": args.encoder if s == "encoder" else args.cache, "items": 1}
                for s in sources
            ]
        }
        dispatch = [(i, [images[i]]) for i, s in enumerate(sources) if s == "encoder"]
    p.encoder_handoff = json.dumps(handoff)
    total = len(sources) if sources else 1
    # D starts independently. Encoder registrations may wait until P starts.
    if args.encoder_metrics_url:
        expected_forwards = case["expected_encoder_forwards"]
        before = encoder_forward_count(args.encoder_metrics_url)
    decoded = executor.submit(generate, decode, d)
    encoded = [
        executor.submit(encode, args.encoder, rid, items, i, total)
        for i, items in dispatch
    ]
    p_frame = generate(prefill, p)
    for job in encoded:
        job.result()
    d_frame = decoded.result()
    measured = {}
    if args.encoder_metrics_url:
        actual = encoder_forward_count(args.encoder_metrics_url) - before
        if actual != expected_forwards:
            raise AssertionError(
                f"Expected {expected_forwards} encoder forwards, got {actual}"
            )
        measured["encoder_forward_calls"] = actual
    if p_frame.meta_info.prompt_tokens != len(case["decode_ids"]):
        raise AssertionError("Prefill's expanded prompt size differs from Decode's")
    if "output_ids" in case and list(d_frame.output_ids.ids) != case["output_ids"]:
        raise AssertionError("Decode differs from the known-good full-media baseline")
    print(
        json.dumps(
            {
                "case": case["name"],
                **measured,
                "rid": rid,
                "encoder_dispatches": len(dispatch),
                "images_sent_to_encoder": sum(len(v) for _, v in dispatch),
                "prefill_prompt_tokens": p_frame.meta_info.prompt_tokens,
                "decode_prompt_tokens": d_frame.meta_info.prompt_tokens,
                "output_ids": list(d_frame.output_ids.ids),
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True)
    parser.add_argument(
        "--encoder-metrics-url", help="Isolated encoder's metrics endpoint"
    )
    parser.add_argument("--cache", help="Trusted, pre-staged cache publisher URL")
    parser.add_argument("--prefill", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--bootstrap-host", required=True)
    parser.add_argument("--bootstrap-port", required=True, type=int)
    parser.add_argument("--cases", required=True)
    args = parser.parse_args()
    with (
        open(args.cases, encoding="utf-8") as source,
        grpc.insecure_channel(args.prefill) as p_channel,
        grpc.insecure_channel(args.decode) as d_channel,
        ThreadPoolExecutor() as executor,
    ):
        prefill = service_pb2_grpc.SglangServiceStub(p_channel)
        decode = service_pb2_grpc.SglangServiceStub(d_channel)
        for case in json.load(source):
            serve_case(args, case, prefill, decode, executor)


if __name__ == "__main__":
    main()
