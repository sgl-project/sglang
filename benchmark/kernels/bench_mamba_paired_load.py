"""Compare merged single-destination rows with paired rows on identical buffers."""

import argparse
import statistics

import torch

from sglang.kernels.ops.mamba.transfer_mamba import transfer_kv_mamba_pf_lf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--item-bytes", type=int, default=262144)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    torch.manual_seed(42)
    host = torch.randint(
        256,
        (args.batch, args.layers, args.item_bytes),
        dtype=torch.uint8,
        pin_memory=True,
    )
    device = torch.empty(
        (args.layers, args.batch * 2, args.item_bytes), dtype=torch.uint8, device="cuda"
    )
    src = torch.randperm(args.batch, device="cuda")
    sources = [src.repeat_interleave(2), src]
    dst = torch.randperm(args.batch * 2, device="cuda")
    samples = [[], []]
    for rep in range(args.repeats + 5):
        for paired in (False, True) if rep % 2 else (True, False):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for layer in range(args.layers):
                transfer_kv_mamba_pf_lf(
                    host,
                    device[layer],
                    sources[paired],
                    dst,
                    layer,
                    args.item_bytes,
                    args.layers * args.item_bytes,
                    paired_load=paired,
                )
            end.record()
            end.synchronize()
            if rep >= 5:
                samples[paired].append(start.elapsed_time(end))
    print(torch.cuda.get_device_name(), vars(args))
    for paired in (False, True):
        payload = host.numel() * (1 if paired else 2)
        print(
            f"paired={paired} logical_host_bytes={payload} median_ms={statistics.median(samples[paired]):.4f}"
        )


if __name__ == "__main__":
    main()
