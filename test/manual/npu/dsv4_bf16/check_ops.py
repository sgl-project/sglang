"""Compare the BF16 paged attention and index selection with a CPU reference."""

import argparse

import torch

from sglang.srt.hardware_backend.npu.attention.dsv4_bf16 import (
    bf16_sparse_attention,
    write_rows,
)
from sglang.srt.hardware_backend.npu.attention.dsv4_bf16_indexer import bf16_c4_topk


@torch.inference_mode()
def check(device):
    # Each request has a different prefix. The second one has >512 C4 keys.
    torch.manual_seed(950)
    lengths = [129, 2177]
    cu = [0, 3, 5]
    rows = [127, 128, 129, 2176, 2177]
    requests = [0, 0, 0, 1, 1]

    def rand(*shape):
        return torch.randn(*shape).bfloat16()

    def move(*args):
        return [x.to(device) for x in args]

    tables = torch.randperm(36).int().reshape(2, 18)
    sidecar = torch.tensor([[1, 3], [2, 0]], dtype=torch.int32)
    swa = rand(36, 128, 1, 512)
    keys = rand(36, 32, 1, 128)
    c4 = rand(36, 32, 1, 512)
    c128 = rand(4, 16, 1, 512)
    q, index_q, w = rand(5, 8, 512), rand(5, 64, 128), rand(5, 64)
    sink = torch.randn(8)
    cu_q = torch.tensor(cu, dtype=torch.int32)
    kv_len = torch.tensor(lengths, dtype=torch.int32)
    ids = bf16_c4_topk(*move(index_q, keys, w, cu_q, kv_len, tables), topk=512)
    for i, (r, length) in enumerate(zip(requests, rows)):
        n = length // 4
        chosen = ids[i].cpu().long()
        selected = chosen[chosen >= 0]
        if selected.unique().numel() != min(512, n) or selected.max() >= n:
            raise ValueError(f"Invalid C4 top-k indices at row {i}")
        all_keys = keys[tables[r].long()].view(-1, 128)[:n]
        scores = ((index_q[i] @ all_keys.T).float().relu() * w[i, :, None]).sum(0)
        # Near ties may change the last selected ID across devices.
        torch.testing.assert_close(
            scores[selected].sort(descending=True).values,
            scores.topk(min(512, n)).values,
            rtol=0.01,
            atol=0.1,
        )
    print(f"PASS {device} BF16 indexer")
    for ratio, cmp, table in ((0, None, None), (4, c4, tables), (128, c128, sidecar)):
        result = bf16_sparse_attention(
            *move(q, swa, tables, cu_q, kv_len),
            scale=512**-0.5,
            window=128,
            sinks=sink.to(device),
            ratio=ratio,
            compressed=cmp.to(device) if ratio else None,
            compressed_table=table.to(device) if ratio else None,
            topk=ids if ratio == 4 else None,
        ).cpu()
        expected = []
        for i, (r, n) in enumerate(zip(requests, rows)):
            kv = swa[tables[r].long()].view(-1, 512)[max(0, n - 128) : n]
            if ratio:
                hist = cmp[table[r].long()].view(-1, 512)[: n // ratio]
                if ratio == 4:
                    selected = ids[i].cpu().long()
                    hist = hist[selected[selected >= 0]]
                kv = torch.cat((kv, hist))
            scores = (q[i] @ kv.T).float() * 512**-0.5
            probs = torch.cat((scores, sink[:, None]), dim=-1).softmax(-1)
            expected.append(probs[:, :-1].bfloat16() @ kv)
        torch.testing.assert_close(result, torch.stack(expected), rtol=0.02, atol=0.01)
        print(f"PASS {device} BF16 attention ratio={ratio}")


@torch.inference_mode()
def check_graph():
    """Replay identical op shapes with different live lengths, slots and weights."""
    device = "npu"
    torch.manual_seed(950)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    swa, c4, c128 = rand(36, 128, 1, 512), rand(36, 32, 1, 512), rand(4, 16, 1, 512)
    keys = rand(36, 32, 1, 128)
    pages = torch.arange(36, dtype=torch.int32, device=device).view(2, 18)
    sidecar = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    cu = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    lengths = torch.tensor([128, 2176], dtype=torch.int32, device=device)
    slots = torch.tensor([127, 4479], device=device)
    weight = rand(512, 512)
    x, q, iq, w = rand(2, 512), rand(2, 64, 512), rand(2, 64, 128), rand(2, 64)
    sink = torch.randn(64, device=device)

    def step(cache):
        write_rows(cache, slots, x @ weight.T)
        ids = bf16_c4_topk(iq, keys, w, cu, lengths, pages, 512)
        outputs = [ids]
        for ratio, buf, table in (
            (0, None, None),
            (4, c4, pages),
            (128, c128, sidecar),
        ):
            outputs.append(
                bf16_sparse_attention(
                    q,
                    cache,
                    pages,
                    cu,
                    lengths,
                    scale=512**-0.5,
                    window=128,
                    sinks=sink,
                    ratio=ratio,
                    compressed=buf,
                    compressed_table=table,
                    topk=ids if ratio == 4 else None,
                )
            )
        return outputs

    for _ in range(2):
        step(swa)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        captured = step(swa)
    for lens, locs in [
        ([1, 0], [0, -1]),
        ([127, 2177], [126, 4480]),
        ([128, 2176], [127, 4479]),
    ]:
        lengths.copy_(torch.tensor(lens, dtype=torch.int32, device=device))
        slots.copy_(torch.tensor(locs, device=device))
        weight.copy_(rand(512, 512))
        expected_cache = swa.clone()
        expected = step(expected_cache)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(swa, expected_cache, rtol=0, atol=0)
        for got, want in zip(captured, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    print("PASS NPU graph BF16 writes, indexer and attention with live inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "npu"], default="npu")
    parser.add_argument(
        "--graph", action="store_true", help="Also capture and replay on one NPU"
    )
    args = parser.parse_args()
    if args.graph and args.device != "npu":
        parser.error("--graph requires --device npu")
    if args.device == "npu":
        import torch_npu  # noqa: F401
    check(args.device)
    if args.graph:
        check_graph()
