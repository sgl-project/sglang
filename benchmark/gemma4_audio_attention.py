"""Compare local audio attention with its PyTorch reference under CUDA graphs.

Run from an editable SGLang checkout:
    python benchmark/gemma4_audio_attention.py --rep-ms 500

Frame counts are after the audio encoder's subsampling. Projection GEMMs and
relative-position projection are excluded from both timed implementations.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import triton.testing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rep-ms", type=int, default=500)
    args = parser.parse_args()
    test_path = (
        Path(__file__).resolve().parents[1]
        / "test/registered/kernels/ops/attention/test_gemma4_audio_attention.py"
    )
    spec = importlib.util.spec_from_file_location(
        "audio_attention_reference", test_path
    )
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    torch.manual_seed(20261130)
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}))
    with torch.inference_mode():
        for batch, frames in [(1, 96), (1, 384), (4, 96), (4, 384), (1, 768)]:
            _, eager, fused = reference.make(batch, frames, padding="tail")
            torch.testing.assert_close(fused(), eager(), rtol=3e-5, atol=3e-5)
            eager_ms = triton.testing.do_bench_cudagraph(eager, rep=args.rep_ms)
            fused_ms = triton.testing.do_bench_cudagraph(fused, rep=args.rep_ms)
            print(
                json.dumps(
                    {
                        "batch": batch,
                        "encoder_frames": frames,
                        "reference_ms": eager_ms,
                        "fused_ms": fused_ms,
                        "speedup": eager_ms / fused_ms,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
