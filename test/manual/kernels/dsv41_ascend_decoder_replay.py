"""A2 CANN 9.2 probe for independent SWA and global causal lengths.

Run on the serving image with python test/manual/kernels/dsv41_ascend_decoder_replay.py.
"""

import torch


def check(n, q_len, device):
    from sglang.srt.hardware_backend.npu.dsv4.decoder_replay import replay_window

    page, heads, dim, k = 128, 32, 512, 512
    pages = (n + page - 1) // page
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32)[None, :]
    swa, global_kv = torch.randn(2, pages, page, 1, dim).bfloat16()
    q = torch.randn(q_len, heads, dim).bfloat16()
    sink = torch.linspace(-1, 1, heads)
    floor = max(0, n - page)
    # Include the latest legal global key and a future key in each row.
    # The latter must be removed by the global causal mask.
    indices = torch.arange(k, dtype=torch.int32).repeat(q_len, 1)
    indices[:, -2] = torch.arange(n - q_len, n)
    indices[:, -1] = torch.arange(n - q_len + 1, n + 1)
    indices[-1, -1] = -1
    raw = swa[table[0].long()].reshape(-1, dim)
    glob = global_kv[table[0].long()].reshape(-1, dim)
    expected = []
    for row, pos in enumerate(range(n - q_len, n)):
        idx = indices[row]
        kv = torch.cat(
            (raw[floor : pos + 1], glob[idx[(idx >= 0) & (idx <= pos)].long()])
        ).float()
        logits = q[row].float() @ kv.T * dim**-0.5
        weights = torch.cat((logits, sink[:, None]), 1).softmax(-1)
        expected.append(weights[:, :-1] @ kv)

    window = replay_window(table.to(device), [n], [floor], page)
    local = window.pages(swa.to(device))
    if device == "cpu":
        torch.testing.assert_close(
            local[window.table[0].long()].reshape(-1, dim)[: n - floor], raw[floor:n]
        )
        return

    from sgl_kernel_npu.operators.attention import (
        sparse_flash_mla,
        sparse_flash_mla_metadata,
    )

    params = dict(
        cu_seqlens_q=torch.tensor([0, q_len], dtype=torch.int32, device=device),
        seqused_ori_kv=window.lengths,
        seqused_cmp_kv=torch.tensor([n], dtype=torch.int32, device=device),
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    metadata = sparse_flash_mla_metadata(
        heads,
        1,
        dim,
        batch_size=1,
        has_ori_kv=True,
        has_cmp_kv=True,
        cmp_topk=k,
        **params,
    )
    out, _ = sparse_flash_mla(
        q.to(device),
        ori_kv=local,
        ori_block_table=window.table,
        cmp_kv=global_kv.to(device),
        cmp_block_table=table.to(device),
        cmp_sparse_indices=indices[:, None, :].to(device),
        sinks=sink.to(device),
        metadata=metadata,
        softmax_scale=dim**-0.5,
        **params,
    )
    torch.testing.assert_close(
        out.cpu().float(), torch.stack(expected), atol=0.005, rtol=0.02
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true", help="Check page addressing only")
    args = parser.parse_args()
    if not args.cpu:
        import sgl_kernel_npu  # noqa: F401 - register the bundled CANN ops first
        import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    torch.manual_seed(41)
    for length, rows in [(4096, 128), (4097, 128), (8191, 128), (8224, 32)]:
        check(length, rows, "cpu" if args.cpu else "npu")
        print("PASS", "CPU addressing" if args.cpu else "NPU vs FP32", length, rows)
