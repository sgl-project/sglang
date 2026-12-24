from copy import copy

import torch

from sglang.srt.model_executor.forward_context import ForwardContext, forward_context


def check_mlu_speculative_dp_padding(fixture, k, v=None):
    """DP padding must preserve each request's attention output and add zero rows."""
    backend, batch, q = fixture.backend, fixture.forward_batch, fixture.q
    padded = copy(batch)
    if batch.forward_mode.is_target_verify():
        # Align two odd-width chains to attention TP=4 without adding a request.
        pad_tokens = -q.shape[0] % 4
    else:
        # A shorter DP rank can gain a whole request after draft metadata planning.
        pad_tokens = batch.spec_info.num_tokens_per_req
        padded.batch_size += 1

    def pad(tensor):
        return torch.cat([tensor, torch.zeros_like(tensor[:pad_tokens])])

    padded.out_cache_loc = pad(batch.out_cache_loc)
    padded.positions = torch.arange(padded.out_cache_loc.numel(), device=q.device)
    padded._attn_output = None
    padded.mha_return_lse = False
    with forward_context(ForwardContext(attn_backend=backend)):
        actual = backend.forward(
            pad(q), pad(k), pad(v) if v is not None else None, fixture.layer, padded
        )
        expected = backend.forward(q, k, v, fixture.layer, batch)
    torch.testing.assert_close(actual, pad(expected), rtol=0, atol=0)


def check_mlu_attention_graph_replay(fixture, k, v=None):
    """Capture attention once and compare replay with eager after request and page reuse."""
    backend, batch, q = fixture.backend, fixture.forward_batch, fixture.q
    bs, width = batch.batch_size, batch.spec_info.num_tokens_per_req
    # TARGET_VERIFY supplies prefix lengths; the fixture's K/V include the query.
    verify_width = width if batch.forward_mode.is_target_verify() else 0
    kv_lens = batch.seq_lens + verify_width
    kv_starts = kv_lens.cumsum(0) - kv_lens
    offsets = torch.arange(-width, 0, device=q.device)
    current_k = torch.empty_like(k[: bs * width])
    current_v = torch.empty_like(v[: bs * width]) if v is not None else None

    def stage_tokens():
        batch.seq_lens.copy_(batch.seq_lens_cpu)
        reqs = batch.req_pool_indices
        positions = batch.seq_lens[:, None] + verify_width + offsets
        batch.out_cache_loc.copy_(
            backend.req_to_token[reqs[:, None], positions].flatten()
        )
        indices = (kv_starts[reqs, None] + positions).flatten()
        current_k.copy_(k[indices])
        if v is not None:
            current_v.copy_(v[indices])

    def forward():
        return backend.forward(
            q, current_k, current_v, fixture.layer, batch, return_lse=True
        )

    def graph_forward():
        backend.init_forward_metadata_in_graph(batch)
        return forward()

    stage_tokens()
    backend.init_cuda_graph_state(bs, q.shape[0])
    backend.init_forward_metadata_out_graph(batch, in_capture=True)
    graph_forward()
    torch.mlu.synchronize()
    graph = torch.mlu.MLUGraph()
    with torch.mlu.graph(graph):
        captured = graph_forward()
    meta = backend.forward_metadata
    captured_table_ptr = meta.block_tables.data_ptr()
    captured_lengths_ptr = meta.seq_lens.data_ptr()

    def check_replay():
        backend.init_forward_metadata(batch)
        expected = forward()
        # Replay must write the current tokens, even after eager populated their slots.
        backend.token_to_kv_pool.set_kv_buffer(
            fixture.layer,
            batch.out_cache_loc,
            torch.zeros_like(current_k),
            torch.zeros_like(current_v) if current_v is not None else None,
        )
        backend.init_forward_metadata_out_graph(batch)
        graph.replay()
        meta = backend.forward_metadata
        assert meta.block_tables.data_ptr() == captured_table_ptr
        assert meta.seq_lens.data_ptr() == captured_lengths_ptr
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)

    # Replay the original requests at their captured lengths.
    check_replay()

    # Swap the requests, shorten their lengths and supply new queries in batch order.
    batch.req_pool_indices.copy_(batch.req_pool_indices.flip([0]))
    batch.seq_lens_cpu.copy_(batch.seq_lens_cpu.flip([0]) - 4)
    queries = q.unflatten(0, (bs, width))
    queries.copy_(-queries.flip([0]))
    stage_tokens()
    check_replay()

    # Reuse the other request's initialized first page and grow back into the cached range.
    first_pages = backend.req_to_token[:, : backend.page_size]
    first_pages.copy_(first_pages.flip([0]))
    batch.seq_lens_cpu.add_(4)
    stage_tokens()
    check_replay()
