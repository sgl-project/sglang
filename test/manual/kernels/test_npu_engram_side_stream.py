"""One-card A5 MemFabric MTE smoke test (1 GiB host pool, no model weights).

Run in the serving environment with the MemFabric kernels configured:
    python test/manual/kernels/test_npu_engram_side_stream.py --device 0

Checks eager and captured two-layer lookups with changing IDs. Use full-width
BF16 projections so the next gather can overlap the previous WKV's input reads.
"""

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import EngramPoolConfig
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.modules import engram_offload as offload
from sglang.srt.layers.engram import Engram, EngramEmbedding, EngramLayout

_ROWS = 8192
_DIM = 256
_LAYOUT = EngramLayout.from_config(
    SimpleNamespace(
        engram_layer_ids=[1, 14],
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_vocab_size=97,
        engram_num_embeddings=[_ROWS, _ROWS],
        engram_head_dim=_DIM,
    )
)
_COLS = (_LAYOUT.max_ngram_size - 1) * _LAYOUT.n_heads


def make_layer(layer_id, index):
    backend = offload.NpuEngramOffloadBackend(_LAYOUT, _DIM, layer_id)
    embed = EngramEmbedding.__new__(EngramEmbedding)
    torch.nn.Module.__init__(embed)
    embed._offload_backend = backend
    embed.staged_by_scheduler = False
    with torch.device("npu"):
        backend.install_params(embed)
    codes = torch.randn(_ROWS, _DIM).to(torch.float8_e4m3fn)
    scales = torch.full((_ROWS, _DIM // FP8_BLOCK_SIZE), 127, dtype=torch.uint8)
    embed.weight.weight_loader(embed.weight, codes)
    embed.scale.weight_loader(embed.scale, scales)
    backend.finish_load(str(layer_id))
    assert backend.side_stream_enabled()
    layer = Engram.__new__(Engram)
    torch.nn.Module.__init__(layer)
    layer.embed = embed
    layer.layer_hash_index = index
    layer._kv_pending = None
    weight = torch.randn(_COLS * _DIM, 5120 * 5, device="npu", dtype=torch.bfloat16)
    layer.wkv = lambda rows: (rows @ weight, None)
    return layer


def build_layers(args):
    pool = EngramPoolConfig(
        store_url=f"tcp://127.0.0.1:{args.port}", timeout_seconds=60
    )
    config = SimpleNamespace(
        offload=SimpleNamespace(engram_config=SimpleNamespace(pool=pool)),
        graph=SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(max_bs=max(args.rows))
            )
        ),
    )
    parallel = SimpleNamespace(nnodes=1, pp_size=1, tp_size=1, dp_size=1)
    with (
        patch.object(offload, "get_exec", return_value=config),
        patch.object(offload, "get_parallel", return_value=parallel),
        patch.object(
            offload,
            "get_schedule",
            return_value=SimpleNamespace(chunked_prefill_size=0),
        ),
        patch.object(offload, "max_speculative_num_draft_tokens", return_value=1),
    ):
        return [make_layer(i, j) for j, i in enumerate(_LAYOUT.layer_ids)]


def check(layers, rows, shared, replays):
    inputs = torch.zeros((rows, len(layers), _COLS), dtype=torch.long, device="npu")
    batch = SimpleNamespace(engram_staged_rows=None)
    gather = layers[0].prefetch_stream()
    main = torch.npu.Stream()
    main.wait_stream(torch.npu.current_stream())

    def run():
        gather.wait_stream(main)
        with torch.npu.stream(gather):
            ids = inputs + 1
            for i, layer in enumerate(layers):
                if not layer.prefetch(ids[:, i], batch):
                    raise RuntimeError(f"Layer {i} did not prefetch")
        results = []
        for layer in layers:
            kv = layer.take_prefetched_kv((rows, _COLS))
            assert kv is not None
            results.append(kv.clone())
        return results

    def reference():
        ids = inputs + 1
        return [
            layer.project_wkv(layer.embed(ids[:, i]).flatten(-2))
            for i, layer in enumerate(layers)
        ]

    def compare(results):
        for actual, expected in zip(results, reference(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    with envs.SGLANG_NPU_ENGRAM_WKV_SHARE_GATHER_STREAM.override(shared):
        with torch.npu.stream(main):
            for _ in range(3):
                inputs.random_(0, _ROWS - 1)
                compare(run())
        main.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=main, auto_dispatch_capture=True):
            results = run()
        with torch.npu.stream(main):
            for _ in range(replays):
                inputs.random_(0, _ROWS - 1)
                graph.replay()
                compare(results)
        main.synchronize()
    print(f"PASS rows={rows} shared={shared} replays={replays}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 32, 192])
    parser.add_argument("--port", type=int, default=18500)
    parser.add_argument("--replays", type=int, default=10)
    args = parser.parse_args()
    if min(args.rows) < 1 or args.replays < 1:
        parser.error("rows and replays must be positive")
    torch.npu.set_device(args.device)
    torch.manual_seed(42)
    with (
        envs.SGLANG_NPU_ENGRAM_OFFLOAD_PREFETCH.override(True),
        envs.SGLANG_NPU_ENGRAM_WKV_SIDE_STREAM.override(True),
        envs.SGLANG_NPU_ENGRAM_WKV_SHARE_GATHER_STREAM.override(False),
    ):
        layers = build_layers(args)
        for shared in (False, True):
            for rows in args.rows:
                check(layers, rows, shared, args.replays)


if __name__ == "__main__":
    main()
