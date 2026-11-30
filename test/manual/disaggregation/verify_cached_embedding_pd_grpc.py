"""Exercise #51754 + #51560 against native api.v1 Prefill/Decode listeners.

Generate Python protobuf stubs from proto/ with grpc_tools.protoc and add their
output folder to PYTHONPATH. Supply JSON cases with name, images (encoder media
URLs), prefill_ids (unexpanded), decode_ids (expanded), and optional expected
output_ids. Run warm-A, A+B, B+A, and A+A in that order. Record encoder forward
item counts and Prefill/Decode observations separately from the wire transcript.
"""
import argparse
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import grpc
from sglang.api.v1 import generate_pb2, service_pb2_grpc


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


def encode(encoder, rid, images):
    body = {
        "req_id": f"{rid}_local_part_0",
        "mm_items": images,
        "modality": "IMAGE",
        "part_idx": 0,
        "num_parts": 1,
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
    rid = uuid.uuid4().hex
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
    p.encoder_handoff = json.dumps(
        {
            "encoder_url": args.encoder,
            "parts": [{"modality": "IMAGE", "items": len(images)}],
        }
    )
    # D receives the expanded prompt and bootstrap info, no media or E handoff.
    # ZMQ /encode can wait for Prefill to register its receive address.
    encoded = executor.submit(encode, args.encoder, rid, images)
    decoded = executor.submit(generate, decode, d)
    p_frame = generate(prefill, p)
    encoded.result()
    d_frame = decoded.result()
    if p_frame.meta_info.prompt_tokens != len(case["decode_ids"]):
        raise AssertionError("Prefill's expanded prompt size differs from Decode's")
    if "output_ids" in case and list(d_frame.output_ids.ids) != case["output_ids"]:
        raise AssertionError("Decode differs from the known-good full-media baseline")
    print(
        json.dumps(
            {
                "case": case["name"],
                "rid": rid,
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
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        prefill = service_pb2_grpc.SglangServiceStub(p_channel)
        decode = service_pb2_grpc.SglangServiceStub(d_channel)
        for case in json.load(source):
            serve_case(args, case, prefill, decode, executor)


if __name__ == "__main__":
    main()
