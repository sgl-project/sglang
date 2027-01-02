"""One-card A5 MemFabric MTE smoke test (1 GiB host pool, no model weights).

Run in the serving environment with the MemFabric kernels configured:
    python test/manual/kernels/test_npu_engram_side_stream.py --device 0

Compare inline and prefetched WKV in eager execution and graph replay.
"""

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import EngramPoolConfig
from sglang.srt.hardware_backend.npu.modules import engram_offload as offload
from sglang.srt.layers.engram import EngramLayout
from sglang.srt.model_executor.forward_mode import ForwardMode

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


class Projection(torch.nn.Module):
    def __init__(self, layer_id, index):
        super().__init__()
        self.layer_hash_index = index
        self.embed = torch.nn.Module()
        backend = offload.NpuEngramOffloadBackend(_LAYOUT, _DIM, layer_id)
        self.embed._offload_backend = backend
        with torch.device("npu"):
            backend.install_params(self.embed)
        codes = torch.randn(_ROWS, _DIM).to(torch.float8_e4m3fn)
        scales = torch.full((_ROWS, _DIM // FP8_BLOCK_SIZE), 127, dtype=torch.uint8)
        self.embed.weight.weight_loader(self.embed.weight, codes)
        self.embed.scale.weight_loader(self.embed.scale, scales)
        backend.finish_load(str(layer_id))
        self.weight = torch.randn(
            _COLS * _DIM, 5120 * 5, device="npu", dtype=torch.bfloat16
        )

    def embed_rows(self, ids, batch, cp_all_tokens):
        return self.embed._offload_backend.gather(ids)

    def project(self, rows):
        return rows.flatten(-2) @ self.weight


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
        layers = {
            i: SimpleNamespace(engram=Projection(i, j))
            for j, i in enumerate(_LAYOUT.layer_ids)
        }
        prefetch = offload.NpuEngramPrefetch.create(layers, _LAYOUT.layer_ids)
        assert prefetch is not None
        return prefetch


def check(prefetch, rows, replays):
    inputs = torch.zeros(
        (rows, len(_LAYOUT.layer_ids), _COLS), dtype=torch.long, device="npu"
    )
    batch = SimpleNamespace(engram_staged_rows=None, forward_mode=ForwardMode.DECODE)
    main = torch.npu.Stream()
    main.wait_stream(torch.npu.current_stream())

    def run():
        pending = prefetch.prefetch(inputs, batch, None)
        results = []
        for i in _LAYOUT.layer_ids:
            _, kv, ready = pending.pop(i)
            prefetch.wait(kv, ready)
            results.append(kv.clone())
        return results

    def compare(results):
        for actual, (_, layer) in zip(results, prefetch.entries, strict=True):
            ids = inputs[:, layer.layer_hash_index]
            expected = layer.project(layer.embed_rows(ids, batch, False))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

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
    print(f"PASS rows={rows} replays={replays}")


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
    prefetch = build_layers(args)
    for rows in args.rows:
        check(prefetch, rows, args.replays)


if __name__ == "__main__":
    main()
