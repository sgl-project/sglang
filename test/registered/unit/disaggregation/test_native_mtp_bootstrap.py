"""Asymmetric PD protocol properties; GPU and RDMA are boundary substitutes.

The fixtures differ from ordinary transfer tests: target hidden rows persist
across allocations and Decode constructs real ScheduleBatch draft suffixes.
No model execution or accelerator performance is established by this suite.
"""

import ctypes
import threading
from array import array
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from sglang.srt.disaggregation import native_mtp
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.nixl import conn
from sglang.srt.disaggregation.utils import compute_mamba_state_slice_byte_blocks
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
from sglang.srt.model_executor.forward_batch_info import (
    get_model_capture_hidden_states_mode,
    get_server_return_hidden_states_mode,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_context, get_disagg, get_parallel, get_spec
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def runtime():
    with get_context().override_server_args(
        disaggregation_native_mtp_bootstrap=True,
        enable_return_hidden_states=False,
        return_hidden_states_mode=None,
        enable_custom_logit_processor=False,
        enable_watermark=False,
        enable_deterministic_inference=False,
        chunked_prefill_size=3,
    ):
        yield


def request(tokens, output=(43,), prefix=0, slot=0):
    req = Req(
        rid=str(slot),
        origin_input_text="",
        origin_input_ids=array("q", tokens),
        sampling_params=SamplingParams(max_new_tokens=16),
    )
    req.output_ids = array("q", output)
    req.kv.req_pool_idx = slot
    req.prefix_len = prefix
    req.refresh_fill_ids()
    req.extend_end = len(tokens) + len(output) - 1
    return req


def scheduler():
    slots = torch.arange(128, dtype=torch.int32).reshape(4, 32)
    hidden = torch.arange(256, dtype=torch.float32).reshape(128, 1, 2)
    hidden = torch.cat((hidden, hidden + 1000), dim=-1)
    return SimpleNamespace(
        req_to_token_pool=SimpleNamespace(device="cpu", req_to_token=slots),
        token_to_kv_pool_allocator=SimpleNamespace(
            hands_out_virtual_ids=False,
            get_kvcache=lambda: SimpleNamespace(
                pd_mtp_hidden_pool=SimpleNamespace(kv_buffer=[hidden])
            ),
        ),
        tree_cache=None,
        model_config=SimpleNamespace(vocab_size=128),
        enable_overlap=True,
        spec_algorithm=SpeculativeAlgorithm.EAGLE,
    )


@pytest.mark.parametrize(
    "start,end,expected,tail",
    [(0, 3, [1, 2, 3], 4), (3, 5, [4, 5], 6), (5, 7, [6, 7], 8)],
)
def test_draft_suffix_preserves_prefix_and_uses_next_prompt_token(
    start, end, expected, tail
):
    """Chunk boundaries rotate to the next prompt token, not the sampled tail."""
    s = scheduler()
    req = request([1, 2, 3, 4, 5, 6], output=(7, 8), slot=2)
    before = (req.prefix_len, req.extend_end, list(req.full_untruncated_fill_ids))
    batch, actual_tail = native_mtp._draft_prefill_chunk(s, req, start, end)
    assert batch.input_ids.tolist() == expected
    assert actual_tail == tail
    assert batch.out_cache_loc.tolist() == list(range(64 + start, 64 + end))
    assert batch.prefix_lens == [start]
    assert batch.seq_lens.tolist() == [end]
    assert batch.sampling_info.vocab_size == 128
    assert (
        req.prefix_len,
        req.extend_end,
        list(req.full_untruncated_fill_ids),
    ) == before


def test_hidden_capture_is_internal_and_follows_exact_slots():
    assert get_model_capture_hidden_states_mode() == CaptureHiddenMode.FULL
    assert get_server_return_hidden_states_mode() == CaptureHiddenMode.NULL
    storage = torch.full((16, 1, 4), -1.0)
    pool = SimpleNamespace(pd_mtp_hidden_pool=SimpleNamespace(kv_buffer=[storage]))
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, out_cache_loc=torch.tensor([9, 2, 11])
    )
    output = SimpleNamespace(
        hidden_states=torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    )
    native_mtp.capture_target_hidden(pool, batch, output)
    torch.testing.assert_close(
        storage[batch.out_cache_loc, 0, :2], output.hidden_states
    )
    assert (storage[:, 0, 2:] == -1).all()
    assert (storage[[0, 1, 3, 10, 12]] == -1).all()
    with pytest.raises(RuntimeError, match="FULL"):
        native_mtp.capture_target_hidden(
            pool, batch, SimpleNamespace(hidden_states=output.hidden_states[:1])
        )


@pytest.mark.parametrize("cp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("page_size", [1, 4, 64])
def test_sharded_hidden_allocation_capture_and_page_transfer(cp_size, page_size):
    """Exercise real allocations and scatter descriptors, not just budget math.

    Encoder embeddings and target hidden use different packed ranges. Reordered
    pages must reconstruct both without touching cached prefixes or other ranks.
    """
    hidden_size = 12  # Non-power-of-two width; CP1 spans both components.
    token_count = 8 * page_size
    target = SimpleNamespace(size=token_count, page_size=page_size)
    kvc = SimpleNamespace(
        is_draft_worker=False,
        post_capture_kv_active=False,
        device="cpu",
        model_config=SimpleNamespace(hidden_size=hidden_size, dtype=torch.bfloat16),
    )
    values = torch.arange(token_count * hidden_size).reshape(token_count, hidden_size)
    hidden, embeds = values.to(torch.bfloat16), (values + 5000).to(torch.bfloat16)
    whole = torch.cat((hidden, embeds), dim=-1)
    dst = torch.full(
        (token_count + page_size, 1, 2 * hidden_size), -1, dtype=torch.bfloat16
    )
    locs = torch.arange(token_count)
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, out_cache_loc=locs)
    output = SimpleNamespace(hidden_states=hidden)
    src_pages, dst_pages = [3, 1, 6], [5, 2, 0]
    agent = CopyAgent()
    for rank in range(cp_size):
        with (
            get_disagg().override(disaggregation_mode="prefill"),
            get_parallel().override(
                tp_size=cp_size,
                moe_tp_size=cp_size,
                attn_cp_size=cp_size,
                attn_cp_rank=rank,
            ),
        ):
            pool = native_mtp.make_hidden_pool(kvc, target)
            layout = native_mtp.hidden_pool_layout(hidden_size)
        storage = pool.kv_buffer[0]
        # Includes the padding page, so a full-width accidental allocation fails.
        assert storage.nbytes * cp_size == dst.nbytes
        assert storage.nbytes == (token_count + page_size) * layout.local_width * 2
        wrapper = SimpleNamespace(pd_mtp_hidden_pool=pool)
        native_mtp.store_input_embeddings(wrapper, locs, embeds)
        native_mtp.capture_target_hidden(wrapper, batch, output)
        torch.testing.assert_close(
            storage[:token_count, 0],
            whole[:, layout.start : layout.start + layout.local_width],
        )
        ptrs, _, lens = pool.get_contiguous_buf_infos()
        blocks = native_mtp.hidden_transfer_blocks(
            ptrs,
            lens,
            [dst.data_ptr()],
            [dst[0].nbytes * page_size],
            src_pages,
            dst_pages,
            page_size=page_size,
            shard_size=cp_size,
            shard_rank=rank,
        )
        agent.initialize_xfer(
            "WRITE",
            [(s, n, rank) for s, _, n in blocks],
            [(d, n, 0) for _, d, n in blocks],
            "cpu",
        )
        assert (
            native_mtp.hidden_transfer_blocks(
                ptrs,
                lens,
                [dst.data_ptr()],
                [dst[0].nbytes * page_size],
                [],
                [],
                page_size=page_size,
                shard_size=cp_size,
                shard_rank=rank,
            )
            == []
        )
    for src, dest in zip(src_pages, dst_pages):
        torch.testing.assert_close(
            dst[dest * page_size : (dest + 1) * page_size, 0],
            whole[src * page_size : (src + 1) * page_size],
        )
    untouched = [
        i for p in (1, 3, 4, 6, 7, 8) for i in range(p * page_size, (p + 1) * page_size)
    ]
    assert (dst[untouched] == -1).all()
    covered = [p + i for p, n in agent.writes for i in range(n)]
    assert len(covered) == len(set(covered)) == 3 * page_size * dst[0].nbytes
    with (
        get_disagg().override(disaggregation_mode="decode"),
        get_parallel().override(attn_cp_size=1, attn_cp_rank=0),
    ):
        decode_pool = native_mtp.make_hidden_pool(kvc, target)
    assert decode_pool.kv_buffer[0].shape == dst.shape


@pytest.mark.parametrize(
    "broken",
    [
        "version",
        "missing",
        "page",
        "row",
        "shards",
        "entry",
        "kv_ids",
        "kv_stride",
        "schema",
    ],
)
def test_sharded_hidden_peer_rejects_incompatible_layout(broken):
    """A CP owner must match the page stride of its own global layer on decode."""
    local = SimpleNamespace(
        kv_layer_ids=[2],
        kv_item_lens=[16],
        state_types=[StateType.PD_MTP_HIDDEN, StateType.MAMBA, StateType.DSA],
        state_data_ptrs=[[100], [200], [300]],
        state_item_lens=[[16], [64], [16]],
        state_layer_ids=[[0], [1], [2]],
        state_dim_per_tensor=[[], [8], []],
        state_slice_outer_counts=[[], [1], []],
        native_mtp_dtype_signature="bf16-fp32",
        native_mtp_tail_size=0,
        native_mtp_hidden_row_bytes=32,
        native_mtp_hidden_shard_size=8,
        native_mtp_hidden_shard_rank=3,
        page_size=4,
        engine_rank=3,
    )
    peer = SimpleNamespace(
        dst_kv_layer_ids=[0, 2],
        dst_kv_item_lens=[16, 16],
        dst_native_mtp_schema={
            **native_mtp.state_schema(local),
            "hidden": {"row_bytes": 32, "shard_size": 1, "page_size": 4},
        },
        dst_state_data_ptrs=[[1000], [2000], [3000]],
        dst_state_data_lens=[[1280], [2560], [160]],
        dst_state_item_lens=[[128], [256], [16]],
        dst_state_layer_ids=[[0], [1], [2]],
        dst_state_dim_per_tensor=[[], [32], []],
        decode_tp_size=2,
    )
    native_mtp.validate_peer_state(local, peer, 8)
    schema = peer.dst_native_mtp_schema
    if broken == "version":
        schema["version"] = 2
    elif broken == "missing":
        schema.pop("hidden")
    elif broken == "entry":
        peer.dst_state_item_lens[0] = [64]
    elif broken == "kv_ids":
        peer.dst_kv_layer_ids = []
    elif broken == "kv_stride":
        peer.dst_kv_item_lens[1] = 8
    elif broken == "schema":
        peer.dst_native_mtp_schema = ["invalid"]
    else:
        schema["hidden"][
            {"page": "page_size", "row": "row_bytes", "shards": "shard_size"}[broken]
        ] *= 2
    with pytest.raises(ValueError):
        native_mtp.validate_peer_state(local, peer, 8)


def test_hidden_transfer_batches_cover_long_prompt_without_overwriting_peers():
    src = np.arange(8204 * 6, dtype=np.int32).reshape(8204, 6)
    dst = np.full((8208, 48), -1, dtype=np.int32)
    pages = np.arange(2051, dtype=np.int32)
    batches = native_mtp.iter_hidden_transfer_blocks(
        [src.ctypes.data],
        [src[0].nbytes * 4],
        [dst.ctypes.data],
        [dst[0].nbytes * 4],
        pages,
        pages + 1,
        page_size=4,
        shard_size=8,
        shard_rank=7,
    )
    sizes = []
    for blocks in batches:
        sizes.append(len(blocks))
        for sp, dp, size in blocks:
            ctypes.memmove(dp, sp, size)
    assert max(sizes) <= 4096
    assert sum(sizes) == len(src)
    np.testing.assert_array_equal(dst[4:, 42:], src)
    assert (dst[:4] == -1).all() and (dst[:, :42] == -1).all()


def test_hidden_shard_topology_survives_bootstrap_registration():
    import asyncio
    import json
    from unittest.mock import AsyncMock

    from sglang.srt.disaggregation.common.conn import (
        CommonKVBootstrapServer,
        PrefillServerInfo,
    )

    async def check():
        # Suppress only the listening thread; execute the real route handlers.
        with patch.object(CommonKVBootstrapServer, "run"):
            server = CommonKVBootstrapServer("127.0.0.1", 0)
        data = dict(
            attn_tp_size=8,
            attn_tp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            pp_size=1,
            pp_rank=0,
            system_dp_size=1,
            system_dp_rank=0,
            rank_ip="127.0.0.1",
            rank_port=9000,
            page_size=64,
            kv_cache_dtype="bfloat16",
            native_mtp_hidden_shard_size=8,
        )
        query = dict(
            prefill_dp_rank="-1",
            prefill_cp_rank="-1",
            target_tp_rank="-1",
            target_pp_rank="-1",
        )
        for rank in range(8):
            response = await server._handle_route_put(
                SimpleNamespace(
                    json=AsyncMock(return_value={**data, "attn_tp_rank": rank})
                )
            )
            assert response.status == 200
        response = await server._handle_route_get(SimpleNamespace(query=query))
        info = PrefillServerInfo(**json.loads(response.text))
        assert info.native_mtp_hidden_shard_size == 8
        assert not info.enable_dsa_cache_layer_split
        # A mixed v2/v3 P deployment must not silently downgrade the topology.
        response = await server._handle_route_put(
            SimpleNamespace(
                json=AsyncMock(return_value={**data, "native_mtp_hidden_shard_size": 1})
            )
        )
        assert response.status == 400
        assert server.native_mtp_hidden_shard_size == 8

    asyncio.run(check())


def test_nonowner_kpool_compression_without_outputs_has_no_local_kernel():
    from sglang.srt.layers.attention.dsa import dsa_indexer_kpool as indexer_module
    from sglang.srt.layers.attention.dsa import kpool_fp8_index
    from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool

    # A non-owner has a zero-row allocation. The kernel rejects a launch with
    # both WRITE_CACHE and RETURN_COMPRESSED false; skipping it is required.
    pool = SimpleNamespace(_is_layer_owned=lambda _: False)
    slots = torch.ones((2, 4, 128), dtype=torch.bfloat16)

    def forbidden(**kwargs):
        raise AssertionError("non-owner launched a write-only kernel")

    with (
        patch.object(indexer_module, "get_token_to_kv_pool", return_value=pool),
        patch.object(kpool_fp8_index, "kpool_softmax_rotate_write_cache", forbidden),
    ):
        assert (
            IndexerKPool._write_compressed_pooled_index_cache(
                SimpleNamespace(),
                slots,
                slots,
                torch.arange(2),
                None,
                3,
            )
            is None
        )


def test_input_embeddings_are_saved_before_inplace_layers_and_keep_token_order():
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        forward_context,
    )

    storage = torch.full((16, 1, 4), -1.0)
    pool = SimpleNamespace(pd_mtp_hidden_pool=SimpleNamespace(kv_buffer=[storage]))
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, out_cache_loc=torch.tensor([9, 2, 11])
    )
    # Text and two encoder rows (image/video), before CP sharding.
    embeds = torch.tensor([[1.0, 2.0], [101.0, 102.0], [201.0, 202.0]])
    expected = embeds.clone()
    with forward_context(
        ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=pool))
    ):
        native_mtp.capture_input_embeddings(batch, embeds)
    embeds.zero_()  # The target layer may reuse/modify its input.
    torch.testing.assert_close(storage[batch.out_cache_loc, 0, 2:], expected)
    assert (storage[:, 0, :2] == -1).all()
    assert (storage[[0, 1, 3, 10, 12]] == -1).all()
    with pytest.raises(RuntimeError, match="unsharded"):
        native_mtp.store_input_embeddings(pool, batch.out_cache_loc, embeds[:1])


@pytest.mark.parametrize("multimodal", [False, True])
def test_target_embedding_preparation_persists_text_and_encoder_rows(multimodal):
    from sglang.srt.managers import mm_utils
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        forward_context,
    )

    storage = torch.full((8, 1, 4), -1.0)
    pool = SimpleNamespace(pd_mtp_hidden_pool=SimpleNamespace(kv_buffer=[storage]))
    ids = torch.tensor([1, 2, 3])
    # Mixed batch: one multimodal request and one text-only request.
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        contains_mm_inputs=lambda: multimodal,
        mm_inputs=[SimpleNamespace(mm_items=[]), None] if multimodal else [None, None],
        extend_prefix_lens_cpu=[0, 0],
        extend_seq_lens_cpu=[2, 1],
        out_cache_loc=torch.tensor([5, 2, 7]),
        input_embeds=torch.empty(3, 2),
        spec_algorithm=None,
    )
    text_embeds = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    encoded = torch.tensor([[101.0, 102.0], [103.0, 104.0], [5.0, 6.0]])
    model = SimpleNamespace(get_input_embeddings=lambda: lambda _: text_embeds)
    with (
        forward_context(
            ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=pool))
        ),
        patch.object(mm_utils, "get_server_args", return_value=None),
        patch.object(
            mm_utils, "embed_mm_inputs", return_value=(encoded, {})
        ) as encoder,
    ):
        result = mm_utils.prepare_mm_inputs(ids, batch, model, {})
    assert encoder.call_count == int(multimodal)
    expected = encoded if multimodal else text_embeds
    torch.testing.assert_close(result, expected)
    result.zero_()
    torch.testing.assert_close(storage[batch.out_cache_loc, 0, 2:], expected)


def test_cp_graph_preparation_saves_full_embeddings_before_sharding():
    from sglang.srt.layers.cp.bcg import bcg

    storage = torch.full((16, 1, 4), -1.0)
    pool = SimpleNamespace(pd_mtp_hidden_pool=SimpleNamespace(kv_buffer=[storage]))
    table = torch.arange(32).reshape(16, 2).float()
    runner = SimpleNamespace(
        model_runner=SimpleNamespace(
            model=SimpleNamespace(get_input_embeddings=lambda: lambda ids: table[ids]),
            pp_group=SimpleNamespace(is_first_rank=True),
            token_to_kv_pool=pool,
        )
    )
    graph = bcg.PrefillCPBCGInput(
        torch.empty(6, 2), torch.empty(6, dtype=torch.long), {6: 3}
    )
    address = graph.input_embeds.data_ptr()
    for count in (5, 3):
        batch = SimpleNamespace(
            extend_num_tokens=count,
            input_ids=torch.arange(6),
            positions=torch.arange(6),
            out_cache_loc=torch.tensor([9, 3, 5, 1, 8, 0]),
        )

        def prepare(fb):
            fb.attn_cp_metadata = SimpleNamespace(per_rank_actual_token=[3, 3])

        with (
            get_parallel().override(
                tp_size=2, moe_tp_size=2, attn_cp_size=2, attn_cp_rank=0, pp_rank=0
            ),
            patch.object(bcg, "prepare_cp_forward", prepare),
            patch.object(
                bcg, "cp_split_before_forward", lambda x, p, fb: (x[::2], p[::2])
            ),
        ):
            graph.prepare(runner, batch, static_num_tokens=6, capture=False)
        torch.testing.assert_close(
            storage[batch.out_cache_loc[:count], 0, 2:], table[:count]
        )
        assert graph.input_embeds.data_ptr() == address
        torch.testing.assert_close(
            batch.input_embeds[: graph.live_local_tokens], table[:count:2]
        )
    assert (storage[0] == -1).all()  # Padding is not persistent token state.


@pytest.mark.parametrize("start,end,length", [(0, 3, 7), (3, 6, 7), (6, 7, 7)])
def test_visual_bootstrap_uses_next_slot_across_chunks_and_cached_prefix(
    start, end, length
):
    slots = torch.tensor([[9, 3, 7, 2, 11, 5, 13]])
    state = torch.arange(64).reshape(16, 1, 4).float()
    pool = SimpleNamespace(kv_buffer=[state])
    # An internal chunk tail can be a hashed visual sentinel; never look it up.
    tail = torch.tensor([99 if end == length else 1_000_000])
    embed = MagicMock(return_value=torch.tensor([[901.0, 902.0]]))
    expected = state[slots[0, start + 1 : min(end + 1, length)], 0, 2:].clone()
    if end == length:
        expected = torch.cat((expected, embed.return_value))
    actual = native_mtp.shifted_input_embeddings(
        pool, slots, 0, start, end, length, tail, embed
    )
    torch.testing.assert_close(actual, expected)
    if end == length:
        embed.assert_called_once_with(tail)
    else:
        embed.assert_not_called()
    original = state.clone()
    actual.zero_()  # Draft normalization must not corrupt persistent embeddings.
    torch.testing.assert_close(state, original)


@pytest.mark.parametrize("cp_size", [1, 8])
def test_hidden_backup_restore_and_accept_compaction_follow_target_slots(cp_size):
    from sglang.srt.mem_cache import memory_pool
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MLATokenToKVPool
    from sglang.srt.runtime_context import get_parallel

    def make_pool():
        pool = MLATokenToKVPool.__new__(MLATokenToKVPool)
        pool.size, pool.page_size, pool.layer_num = 16, 1, 1
        pool.cpu_offloading_chunk_size = 2
        pool.dcp_replicated = True
        pool.kv_buffer = [torch.arange(256).reshape(16, 1, 16).float()]
        pool.kv_buffer[0] = torch.cat(
            (pool.kv_buffer[0], pool.kv_buffer[0] + 1000), dim=-1
        )
        return pool

    pool = HybridLinearKVPool.__new__(HybridLinearKVPool)
    pool.full_kv_pool, pool.pd_mtp_hidden_pool = make_pool(), make_pool()
    if cp_size == 8:
        hidden = pool.pd_mtp_hidden_pool
        hidden.pd_mtp_layout = native_mtp.HiddenLayout(16, 8, 7)
        hidden.kv_buffer[0] = hidden.kv_buffer[0][:, :, 28:].contiguous()
    source, restored = torch.tensor([2, 7, 9]), torch.tensor([11, 12, 13])
    expected = pool.pd_mtp_hidden_pool.kv_buffer[0][source].clone()
    with (
        get_parallel().override(attn_dcp_rank=0, attn_dcp_size=1),
        patch.object(memory_pool.current_platform, "synchronize"),
    ):
        backup = pool.get_cpu_copy(source)
        pool.pd_mtp_hidden_pool.kv_buffer[0].zero_()
        pool.load_cpu_copy(backup, restored)
        torch.testing.assert_close(
            pool.pd_mtp_hidden_pool.kv_buffer[0][restored], expected
        )
        pool.move_kv_cache(source, restored)
        torch.testing.assert_close(
            pool.pd_mtp_hidden_pool.kv_buffer[0][source], expected
        )
        with pytest.raises(ValueError, match="missing target hidden"):
            pool.load_cpu_copy(backup[:2], source)


@pytest.mark.parametrize("dst_tp", [1, 2, 4, 8])
@pytest.mark.parametrize("outer", [1, 3])
def test_cp8_state_reassembly_writes_each_byte_once(dst_tp, outer):
    """Reconstruct global head-major state from independent CP8 shards."""
    whole = torch.arange(outer * 64 * 6).reshape(outer, 64, 6)
    for dst_rank in range(dst_tp):
        width = 64 // dst_tp
        output = torch.full((outer * width * 6,), -1, dtype=torch.int64)
        writes = torch.zeros_like(output)
        for src_rank in range(8):
            source = whole[:, src_rank * 8 : (src_rank + 1) * 8].contiguous().view(-1)
            # The wire uses byte offsets; using uint8-sized semantic cells
            # keeps the expected global coordinate pattern easy to diagnose.
            if max(src_rank * dst_tp, dst_rank * 8) >= min(
                (src_rank + 1) * dst_tp, (dst_rank + 1) * 8
            ):
                continue
            blocks = compute_mamba_state_slice_byte_blocks(
                src_item_len=source.numel(),
                dst_item_len=output.numel(),
                src_dim=8,
                dst_dim=width,
                outer_count=outer,
                src_attn_tp_size=8,
                dst_attn_tp_size=dst_tp,
                local_tp_rank_in_group=src_rank,
                dst_tp_rank_in_group=dst_rank,
            )
            for src, dst, count in blocks:
                output[dst : dst + count] = source[src : src + count]
                writes[dst : dst + count] += 1
        torch.testing.assert_close(
            output.reshape(outer, width, 6),
            whole[:, dst_rank * width : (dst_rank + 1) * width],
        )
        assert (writes == 1).all()


def test_storage_layout_names_do_not_collide():
    common = dict(model_name="GLM", dtype="bf16-fp32")
    names = {
        native_mtp.storage_namespace(
            **common,
            role="prefill",
            tp_size=1,
            cp_size=8,
            tp_rank=0,
            cp_rank=r,
            layer_split=True,
        )
        for r in range(8)
    }
    names.update(
        native_mtp.storage_namespace(
            **common,
            role="decode",
            tp_size=tp,
            cp_size=1,
            tp_rank=r,
            cp_rank=0,
            layer_split=False,
        )
        for tp in (1, 2, 4, 8)
        for r in range(tp)
    )
    assert len(names) == 23
    assert "GLM" not in names
    for rank in range(8):
        cfg = HiCacheStorageConfig(
            tp_rank=rank,
            tp_size=8,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=True,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="GLM",
        )
        assert cfg.is_storage_writer == (rank == 0)
        cfg.rank_local_state = True
        assert cfg.is_storage_writer


class CopyAgent:
    """Substitute only RDMA: production code builds every byte descriptor."""

    def __init__(self):
        self.writes = []

    def get_xfer_descs(self, blocks, kind):
        return [(int(p), int(n), int(g)) for p, n, g in blocks]

    def initialize_xfer(self, mode, src, dst, peer):
        for (sp, sn, _), (dp, dn, _) in zip(src, dst, strict=True):
            assert sn == dn
            ctypes.memmove(dp, sp, sn)
            self.writes.append((dp, sn))
        return object()

    def prep_xfer_dlist(self, peer, runs, kind):
        return [
            (int(p + stride * i), int(n), int(g))
            for p, n, g, stride, count in runs
            for i in range(int(count))
        ]

    def make_prepped_xfer(self, mode, src, src_indices, dst, dst_indices):
        return self.initialize_xfer(
            mode, [src[i] for i in src_indices], [dst[i] for i in dst_indices], "cpu"
        )

    def transfer(self, handle):
        return "DONE"

    def check_xfer_state(self, handle):
        return "DONE"

    def check_remote_metadata(self, peer):
        return True


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("dst_tp", [1, 2, 4, 8])
def test_nixl_cp8_target_only_transfer_without_duplicate_writes(dst_tp, split):
    """CP shards must aggregate without layer split; replicated bytes have one writer.

    Exercise the worker, byte descriptors and completion messages, including
    split owners outside the KDA overlap and each independent decode DP group.
    """
    whole = np.arange(3 * 64 * 6, dtype=np.int32).reshape(3, 64, 6)
    index = np.arange(8 * 8 * 16, dtype=np.uint8).reshape(8, 8, 16)
    kv = index + 1
    # Canonical D row: target hidden plus encoder/text embedding, both copied exactly once.
    hidden = np.arange(8 * 48, dtype=np.uint8).reshape(8, 48)
    seed = np.arange(4 * 32, dtype=np.int64).reshape(4, 32)
    replicated_state = np.arange(4 * 8, dtype=np.int32).reshape(4, 8)
    # Only target K/score tails and hidden rows are registered; D owns its draft.
    tails = np.arange(16 * 4 * 8 * 2, dtype=np.int32).reshape(16, 4, 8, 2)
    tail_ids = list(range(8)) * 2
    for engine_rank in range(8):
        dst_rank = engine_rank % dst_tp
        width = 64 // dst_tp
        target = np.zeros((4, 3, width, 6), dtype=np.int32)
        target_index = np.zeros_like(index)
        target_tail = np.zeros_like(tails)
        target_kv = np.zeros_like(kv)
        target_seed = np.zeros_like(seed)
        target_hidden = np.zeros_like(hidden)
        target_replicated = np.zeros_like(replicated_state)
        agent = CopyAgent()
        receiver = conn.NixlKVManager.__new__(conn.NixlKVManager)
        receiver.exchange_aux_item_lens = True
        receiver.customized_info_enabled = False
        receiver.enable_kv_packing = False
        receiver.kv_shard_state_peer_only = False
        receiver.is_mla_backend, receiver.is_hybrid_mla_backend = False, True
        receiver.attn_tp_size, receiver.attn_cp_size = dst_tp, 1
        receiver.attn_cp_rank, receiver.pp_size, receiver.pp_rank = 0, 1, 0
        receiver.kv_args = SimpleNamespace(engine_rank=engine_rank)
        receiver.kv_args.draft_rows_dcp_collapsed = False
        receiver.kv_args.glm_mtp_schema = getattr(
            receiver.kv_args, "glm_mtp_schema", None
        )
        info = SimpleNamespace(
            enable_dsa_cache_layer_split=split,
            native_mtp_hidden_shard_size=8,
            attn_cp_size=1,
            attn_tp_size=8,
            pp_size=1,
        )
        receiver._resolve_rank_mapping(info)
        ranks = list(range(8))
        assert info.target_tp_ranks == ranks
        assert info.required_prefill_response_num == len(ranks)
        room = engine_rank + 100
        receiver.request_status = {room: conn.KVPoll.Transferring}
        receiver.prefill_response_tracker = {room: set()}
        receiver.required_prefill_response_num_table = {room: len(ranks)}
        receiver.enable_staging = False
        receiver.failure_lock, receiver.failure_records = threading.Lock(), {}
        receiver.deferred_bootstrap = None
        statuses = []

        def receive_status(
            endpoint, parts, *, receiver=receiver, statuses=statuses, **kwargs
        ):
            msg_room, status, prefill_rank, reason = receiver.parse_kv_status_message(
                parts
            )
            statuses.append((prefill_rank, status))
            receiver.apply_prefill_status(
                bootstrap_room=msg_room,
                status=status,
                prefill_rank=prefill_rank,
                failure_reason=reason,
            )

        for rank in ranks:
            source = np.zeros((4, 3, 8, 6), dtype=np.int32)
            source[1] = whole[:, rank * 8 : (rank + 1) * 8]
            m = conn.NixlKVManager.__new__(conn.NixlKVManager)
            m.exchange_aux_item_lens = True
            m.customized_info_enabled = False
            m.enable_kv_packing = False
            m.kv_shard_state_peer_only = False
            m.agent = agent
            m._state_layout_rejections, m._prepared_state_plans = {}, {}
            m.prep_handles, m.pp_size, m.state_tp_size = {}, 1, 8
            m.attn_cp_size, m.attn_cp_rank = 8, rank
            m.attn_tp_size, m.attn_tp_rank, m.pp_rank = 1, 0, 0
            m.is_mla_backend, m.is_hybrid_mla_backend = False, True
            ids = [rank] if split else list(range(8))
            positions = ids
            local_tail = tails
            local_hidden = hidden[:, rank * 6 : (rank + 1) * 6].copy()
            m.kv_args = SimpleNamespace(
                engine_rank=rank,
                gpu_id=rank,
                kv_data_ptrs=[kv[i].ctypes.data for i in positions],
                kv_data_lens=[kv[0].nbytes] * len(ids),
                kv_item_lens=[16] * len(ids),
                kv_data_mem_kinds=["VRAM"] * len(ids),
                kv_layer_ids=ids,
                aux_data_ptrs=[seed.ctypes.data],
                aux_item_lens=[seed[0].nbytes],
                native_mtp_dtype_signature="test_int32_uint8",
                native_mtp_layer_split=split,
                native_mtp_tail_size=8,
                native_mtp_hidden_row_bytes=48,
                native_mtp_hidden_shard_size=8,
                native_mtp_hidden_shard_rank=rank,
                page_size=1,
                prefill_start_layer=0,
                prefill_end_layer=8,
                state_types=[
                    StateType.MAMBA,
                    StateType.DSA,
                    StateType.DSA_TAIL,
                    StateType.PD_MTP_HIDDEN,
                ],
                state_data_ptrs=[
                    [source.ctypes.data, replicated_state.ctypes.data],
                    [index[i].ctypes.data for i in positions],
                    [a.ctypes.data for a in local_tail],
                    [local_hidden.ctypes.data],
                ],
                state_item_lens=[
                    [source[0].nbytes, replicated_state[0].nbytes],
                    [16] * len(ids),
                    [tails[0, 0].nbytes] * len(local_tail),
                    [local_hidden[0].nbytes],
                ],
                state_dim_per_tensor=[[8, 0], [], [], []],
                state_slice_outer_counts=[[3, 1], [], [], []],
                state_layer_ids=[[0, 0], ids, tail_ids, [0]],
            )
            m.kv_args.draft_rows_dcp_collapsed = False
            m.kv_args.glm_mtp_schema = getattr(m.kv_args, "glm_mtp_schema", None)
            peer = SimpleNamespace(
                agent_name="cpu",
                decode_tp_size=dst_tp,
                decode_tp_rank=dst_rank,
                dst_state_data_ptrs=[
                    [target.ctypes.data, target_replicated.ctypes.data],
                    [a.ctypes.data for a in target_index],
                    [a.ctypes.data for a in target_tail],
                    [target_hidden.ctypes.data],
                ],
                dst_state_item_lens=[
                    [target[0].nbytes, target_replicated[0].nbytes],
                    [16] * 8,
                    [tails[0, 0].nbytes] * 16,
                    [hidden[0].nbytes],
                ],
                dst_state_data_lens=[
                    [target.nbytes, target_replicated.nbytes],
                    [a.nbytes for a in target_index],
                    [a.nbytes for a in target_tail],
                    [target_hidden.nbytes],
                ],
                dst_state_dim_per_tensor=[[width, 0], [], [], []],
                dst_state_layer_ids=[[0, 0], list(range(8)), tail_ids, [0]],
                dst_kv_ptrs=[a.ctypes.data for a in target_kv],
                dst_kv_item_lens=[16] * 8,
                dst_kv_layer_ids=list(range(8)),
                dst_kv_mem_kinds=["VRAM"] * 8,
                dst_aux_ptrs=[target_seed.ctypes.data],
                dst_aux_item_lens=[seed[0].nbytes],
                dst_speculative_algorithm="EAGLE",
                dst_native_mtp_bootstrap=True,
                dst_native_mtp_schema={
                    "version": native_mtp.STATE_VERSION,
                    "mode": "target-only-mtp",
                    "hidden": {"row_bytes": 48, "shard_size": 1, "page_size": 1},
                    "types": [st.value for st in m.kv_args.state_types],
                    "dtype": m.kv_args.native_mtp_dtype_signature,
                    "tail_size": 8,
                    "outer": m.kv_args.state_slice_outer_counts,
                },
                dst_num_slots=8,
                requires_dcp_relayout=False,
                gpu_id=engine_rank,
                kv_xfer_segments=None,
            )
            m.decode_kv_args_table = {"cpu": peer}
            m.src_mem_kind, m._num_slots_src = "VRAM", 8
            m.request_status = {room: conn.KVPoll.WaitingForInput}
            m.transfer_infos = {
                room: {
                    "cpu": conn.TransferInfo(
                        room=room,
                        endpoint="127.0.0.1",
                        dst_port=5555,
                        agent_name="cpu",
                        dst_kv_indices=np.array([5, 2, 0], dtype=np.int32),
                        dst_aux_index=2,
                        required_dst_info_num=info.required_dst_info_num,
                        dst_state_indices=[
                            [2],
                            [5, 2, 0],
                            [2, 4, 3, 0, 0, 8],
                            [5, 2, 0],
                        ],
                    )
                }
            }
            m.req_to_decode_prefix_len = {}
            m._staging_outstanding = defaultdict(int)
            m.enable_staging = m.enable_deferred_decode_kv_release = False
            m.deferred_bootstrap = None
            m.failure_lock, m.failure_records = threading.Lock(), {}
            m._send_multipart_locked = receive_status
            chunks = [
                conn.TransferKVChunk(
                    room=room,
                    prefill_kv_indices=np.array([3, 1, 6][a:b], dtype=np.int32),
                    index_slice=slice(a, b),
                    is_last_chunk=last,
                    prefill_aux_index=1 if last else None,
                    state_indices=[[1], [3, 1, 6], [1, 2, 3, 0, 0, 8], [3, 1, 6]]
                    if last
                    else None,
                )
                for a, b, last in ((0, 1, False), (1, 3, True))
            ]
            queue = SimpleNamespace(get=MagicMock(side_effect=[*chunks, SystemExit()]))
            with (
                get_parallel().override(enable_cp_tp_group_sharing=True),
                get_spec().override(speculative_algorithm=None),
            ):
                m._validate_peer_metadata(peer)
                m._prepare_payload_xfer(peer)
                with pytest.raises(SystemExit):
                    m.transfer_worker(queue)
            assert not m.failure_records
            assert m.request_status[room] == conn.KVPoll.Success
            assert receiver.request_status[room] == (
                conn.KVPoll.Success if rank == ranks[-1] else conn.KVPoll.Transferring
            )
        assert statuses == [(r, conn.KVPoll.Success) for r in ranks]
        np.testing.assert_array_equal(
            target[2], whole[:, dst_rank * width : (dst_rank + 1) * width]
        )
        np.testing.assert_array_equal(target_index[:, [5, 2, 0]], index[:, [3, 1, 6]])
        np.testing.assert_array_equal(target_tail[:, 2, 4:7], tails[:, 1, 2:5])
        np.testing.assert_array_equal(target_kv[:, [5, 2, 0]], kv[:, [3, 1, 6]])
        np.testing.assert_array_equal(target_seed[2], seed[1])
        np.testing.assert_array_equal(target_hidden[[5, 2, 0]], hidden[[3, 1, 6]])
        np.testing.assert_array_equal(target_replicated[2], replicated_state[1])
        for array, expected in (
            (target, target[2].nbytes),
            (target_index, 8 * 3 * 16),
            (target_tail, 16 * 3 * 2 * 4),
            (target_kv, 8 * 3 * 16),
            (target_seed, seed[0].nbytes),
            (target_hidden, 3 * hidden[0].nbytes),
            (target_replicated, replicated_state[0].nbytes),
        ):
            lo, hi = array.ctypes.data, array.ctypes.data + array.nbytes
            covered = [p + i for p, n in agent.writes if lo <= p < hi for i in range(n)]
            assert len(covered) == len(set(covered)) == expected


class CPUStream:
    def wait_stream(self, other):
        pass


@pytest.mark.parametrize("has_local_arrivals", [False, True])
def test_bootstrap_chunks_merge_seeds_in_request_order_and_join_idle_work(
    has_local_arrivals,
):
    """An idle DP rank still joins peer bootstrap, even with no local arrivals.

    Local control delivery does not align request intake; skipping bootstrap
    at an empty prebuilt queue would mismatch the next collective with peers.
    """
    s = scheduler()
    reqs = [request([1, 2, 3, 4, 5, 6, 7], prefix=2), request([11, 12], slot=1)]
    s.forward_stream = s.schedule_stream = CPUStream()
    s.forward_stream_ctx = nullcontext()
    seen = []
    idle_rounds = []

    def rendezvous(batch, need_sync):
        assert need_sync
        if batch is not None:
            return batch
        idle_rounds.append(1)
        if len(idle_rounds) == 1:
            return SimpleNamespace(
                forward_mode=ForwardMode.IDLE,
                device="cpu",
                draft_global_num_tokens=None,
            )
        return None

    def forward(batch, hidden, tail, *, shifted_input_embeds=None):
        if batch.forward_mode.is_idle():
            assert hidden.shape == (0, 2)
            seen.append("idle")
            return None
        seen.append(
            (batch.input_ids.tolist(), tail.tolist(), batch.out_cache_loc.tolist())
        )
        torch.testing.assert_close(
            hidden,
            torch.stack(
                (batch.out_cache_loc * 2, batch.out_cache_loc * 2 + 1), dim=1
            ).float(),
        )
        torch.testing.assert_close(shifted_input_embeds[:-1], hidden[1:] + 1000)
        if tail.item() == 43:
            assert shifted_input_embeds[-1].tolist() == [43.0, 43.0]
        else:
            torch.testing.assert_close(shifted_input_embeds[-1], hidden[-1] + 1002)
        return EagleDraftInput(
            topk_p=torch.ones(1, 1),
            topk_index=tail.reshape(1, 1),
            hidden_states=hidden[-1:],
            bonus_tokens=tail,
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
        )

    s.dp_attn_adapter = SimpleNamespace(maybe_prepare_mlp_sync_batch=rendezvous)
    s.model_worker = SimpleNamespace(
        draft_worker=SimpleNamespace(
            parallel_layout=None,
            _draft_extend_for_prefill=forward,
            draft_runner=SimpleNamespace(
                model=SimpleNamespace(
                    model=SimpleNamespace(
                        embed_tokens=lambda ids: ids.float().unsqueeze(1).expand(-1, 2)
                    )
                )
            ),
        )
    )
    with (
        patch(
            "sglang.srt.speculative.spec_utils.draft_tp_context",
            lambda _: nullcontext(),
        ),
        patch(
            "sglang.srt.layers.moe.utils.speculative_moe_backend_context", nullcontext
        ),
        patch(
            "sglang.srt.layers.moe.utils.speculative_moe_a2a_backend_context",
            nullcontext,
        ),
        patch.object(torch.Tensor, "record_stream", lambda *_: None),
    ):
        if has_local_arrivals:
            result = native_mtp.bootstrap_draft(s, SimpleNamespace(reqs=reqs))
        else:
            from sglang.srt.disaggregation.decode import (
                SchedulerDisaggregationDecodeMixin,
            )

            s._get_new_prebuilt_batch = lambda _: None
            result = SchedulerDisaggregationDecodeMixin.get_new_prebuilt_batch(s, None)
    if has_local_arrivals:
        assert seen == [
            ([3, 4, 5], [6], [2, 3, 4]),
            ([6, 7], [43], [5, 6]),
            ([11, 12], [43], [32, 33]),
            "idle",
        ]
        assert result.bonus_tokens.tolist() == [43, 43]
        assert result.hidden_states.tolist() == [[12.0, 13.0], [66.0, 67.0]]
    else:
        assert seen == ["idle"]
        assert result is None
    assert len(idle_rounds) == 2


def test_bootstrap_rejects_shared_last_draft_slot():
    s = scheduler()
    s.model_worker = SimpleNamespace(draft_worker=object())
    with pytest.raises(RuntimeError, match="private prompt suffix"):
        native_mtp.bootstrap_draft(s, SimpleNamespace(reqs=[request([1, 2], prefix=2)]))


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("language_model_only", [False, True])
@pytest.mark.parametrize("local_control", [False, True])
def test_bootstrap_config_keeps_asymmetric_speculation_explicit(
    role, split, language_model_only, local_control
):
    from sglang.srt.arg_groups import model_hook

    cfg = ServerArgs(model_path="GLM")
    cfg.disaggregation_native_mtp_bootstrap = True
    cfg.disaggregation_mode = role
    cfg.disaggregation_transfer_backend = "nixl"
    cfg.language_model_only = language_model_only
    cfg.tp_size = cfg.ep_size = 8
    cfg.attn_cp_size = 8 if role == "prefill" else 1
    cfg.enable_prefill_cp = role == "prefill"
    cfg.enable_dsa_cache_layer_split = role == "prefill" and split
    cfg.cp_strategy = "interleave"
    cfg.speculative_algorithm = None if role == "prefill" else "EAGLE"
    cfg.speculative_eagle_topk = 1
    cfg.enable_dp_attention_local_control_broadcast = local_control
    model = SimpleNamespace(
        hf_config=SimpleNamespace(
            architectures=["Glm5NextForConditionalGeneration"],
            model_type="glm5_next",
        )
    )
    for dp in [1] if role == "prefill" else [1, 2, 4, 8]:
        cfg.attn_dp_size = dp
        native_mtp.validate_native_mtp_bootstrap(cfg, model)
        # The encoder hook used to reject this combination later in resolution,
        # despite the native-bootstrap validator accepting it.
        with (
            patch.object(model_hook, "resolving_view", return_value=cfg),
            patch.object(model_hook, "model_config_of", return_value=model),
        ):
            model_hook.handle_language_model_only(cfg)
            cfg.disaggregation_native_mtp_bootstrap = False
            if language_model_only:
                with pytest.raises(ValueError, match="incompatible"):
                    model_hook.handle_language_model_only(cfg)
            cfg.disaggregation_native_mtp_bootstrap = True
    for flag in (
        "disaggregation_enable_kv_checksum",
        "disaggregation_decode_enable_offload_kvcache",
    ):
        setattr(cfg, flag, True)
        with pytest.raises(ValueError, match=flag.replace("_", "-")):
            native_mtp.validate_native_mtp_bootstrap(cfg, model)
        setattr(cfg, flag, False)
    for flag in ("enable_pd_role_switch", "enable_two_batch_overlap", "enable_lora"):
        setattr(cfg, flag, True)
        with pytest.raises(ValueError, match="requires static device KV"):
            native_mtp.validate_native_mtp_bootstrap(cfg, model)
        setattr(cfg, flag, False)
    cfg.speculative_algorithm = "EAGLE" if role == "prefill" else None
    with pytest.raises(ValueError, match="prefill must not|decode requires"):
        native_mtp.validate_native_mtp_bootstrap(cfg, model)


@pytest.mark.parametrize("multimodal", [False, True])
def test_bootstrap_draft_method_builds_shifted_forward_at_existing_slots(multimodal):
    """Exercise the real draft method through ForwardBatch and KVLocPlan."""
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

    s = scheduler()
    tokens = (
        [11, 12, 13, 14, 15, 16] if not multimodal else [11, 12, 999, 999, 999, 999]
    )
    req = request(tokens, output=(17,))
    batch, tail = native_mtp._draft_prefill_chunk(s, req, 2, 5)
    translator = RunnerIds(
        req_to_token=s.req_to_token_pool.req_to_token,
        token_to_kv_pool_allocator=s.token_to_kv_pool_allocator,
        token_to_kv_pool=SimpleNamespace(
            id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key="full")}
        ),
        page_size=1,
        device="cpu",
        is_draft_worker=True,
    )
    hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    def forward(fb):
        assert fb.input_ids.tolist() == tokens[3:6]
        assert fb.positions.tolist() == [2, 3, 4]
        assert fb.seq_lens.tolist() == [5]
        assert fb.out_cache_loc.tolist() == [2, 3, 4]
        assert fb.extend_prefix_lens_cpu == [2]
        assert fb.capture_hidden_mode == CaptureHiddenMode.LAST
        torch.testing.assert_close(fb.spec_info.hidden_states, hidden)
        if multimodal:
            # Already shifted visual rows must not be rotated or re-embedded.
            torch.testing.assert_close(fb.mm_input_embeds, hidden + 1000)
            assert not fb.contains_mm_inputs()
        return SimpleNamespace(
            logits_output=SimpleNamespace(
                next_token_logits=torch.tensor([[0.0, 1.0, 3.0]]),
                hidden_states=hidden[-1:],
            )
        )

    runner = SimpleNamespace(
        device="cpu",
        is_draft_worker=True,
        runner_ids=translator,
        model_config=SimpleNamespace(
            model_is_mrope=False,
            is_multimodal=False,
            requires_mm_token_modalities=False,
        ),
        ngram_embedding_manager=SimpleNamespace(enabled=False),
        lora_manager=None,
        prefill_attention_backend_str="torch_native",
        canary_manager=None,
        forward=forward,
    )
    worker = object.__new__(EagleDraftWorker)
    worker.draft_runtime = SimpleNamespace(note_draft_extend=lambda: None)
    worker.draft_runner = runner
    worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE
    worker.seed_dsa_topk_from_draft_extend = False
    worker.topk = 1
    # Only kernel boundaries are substituted. Rotation, batch construction,
    # positions, slot binding and seed assembly are production logic.
    with (
        patch(
            "sglang.srt.speculative.spec_utils.sampling_softmax",
            lambda x: torch.softmax(x, dim=-1),
        ),
        patch("sglang.srt.speculative.eagle_worker_v2.fast_topk", torch.topk),
        get_context().override_server_args(speculative_use_rejection_sampling=False),
    ):
        out = worker._draft_extend_for_prefill(
            batch,
            hidden,
            torch.tensor([tail]),
            shifted_input_embeds=hidden + 1000 if multimodal else None,
        )
    assert out.bonus_tokens.tolist() == [tokens[5]]
    assert out.topk_index.tolist() == [[2]]
    torch.testing.assert_close(out.hidden_states, hidden[-1:])


def test_peer_schema_rejects_missing_state_and_same_width_wrong_dtype():
    """Byte counts alone cannot distinguish fp16 from bf16 hidden states."""
    local = SimpleNamespace(
        kv_layer_ids=[2],
        kv_item_lens=[16],
        state_types=[StateType.PD_MTP_HIDDEN, StateType.MAMBA, StateType.DSA],
        state_data_ptrs=[[100], [200], [300]],
        state_item_lens=[[32], [64], [16]],
        state_layer_ids=[[0], [1], [2]],
        state_dim_per_tensor=[[], [8], []],
        state_slice_outer_counts=[[], [1], []],
        native_mtp_dtype_signature="bf16-fp32",
        native_mtp_hidden_row_bytes=32,
        native_mtp_hidden_shard_size=1,
        native_mtp_hidden_shard_rank=0,
        page_size=1,
    )
    peer = SimpleNamespace(
        dst_kv_layer_ids=[2],
        dst_kv_item_lens=[16],
        dst_native_mtp_schema=dict(
            version=native_mtp.STATE_VERSION,
            mode="target-only-mtp",
            hidden={"row_bytes": 32, "shard_size": 1, "page_size": 1},
            types=[s.value for s in local.state_types],
            dtype="bf16-fp32",
            outer=[[], [1], []],
        ),
        dst_state_data_ptrs=[[1000], [2000], [3000, 4000]],
        dst_state_data_lens=[[320], [2560], [160, 0]],
        dst_state_item_lens=[[32], [256], [16, 0]],
        dst_state_layer_ids=[[0], [1], [2, 3]],
        dst_state_dim_per_tensor=[[], [32], []],
        decode_tp_size=2,
    )
    native_mtp.validate_peer_state(local, peer, 8)
    peer.dst_native_mtp_schema["version"] = 1
    with pytest.raises(ValueError, match="schema/dtype mismatch"):
        native_mtp.validate_peer_state(local, peer, 8)
    peer.dst_native_mtp_schema["version"] = native_mtp.STATE_VERSION
    peer.dst_native_mtp_schema["dtype"] = "fp16-fp32"
    with pytest.raises(ValueError, match="dtype mismatch"):
        native_mtp.validate_peer_state(local, peer, 8)
    peer.dst_native_mtp_schema["dtype"] = local.native_mtp_dtype_signature
    peer.dst_state_data_ptrs.pop()
    with pytest.raises(ValueError, match="component count"):
        native_mtp.validate_peer_state(local, peer, 8)


def test_nixl_and_mooncake_register_the_same_embedding_schema():
    from sglang.srt.disaggregation.mooncake import mtp

    manager = conn.NixlKVManager.__new__(conn.NixlKVManager)

    manager.exchange_aux_item_lens = True

    manager.customized_info_enabled = False

    manager.enable_kv_packing = False

    manager.kv_shard_state_peer_only = False
    manager.kv_args = SimpleNamespace(
        kv_data_ptrs=[100],
        kv_data_lens=[160],
        kv_item_lens=[16],
        kv_data_mem_kinds=["VRAM"],
        kv_layer_ids=[2],
        aux_data_ptrs=[200],
        aux_item_lens=[8],
        gpu_id=0,
        engine_rank=0,
        state_types=[StateType.PD_MTP_HIDDEN, StateType.MAMBA, StateType.DSA],
        state_data_ptrs=[[300], [400], [500]],
        state_data_lens=[[640], [640], [160]],
        state_item_lens=[[64], [64], [16]],
        state_dim_per_tensor=[[], [8], []],
        state_slice_outer_counts=[[], [1], []],
        state_layer_ids=[[0], [1], [2]],
        native_mtp_dtype_signature="bf16-fp32",
        native_mtp_hidden_row_bytes=64,
        native_mtp_hidden_shard_size=1,
        native_mtp_hidden_shard_rank=0,
        page_size=1,
        native_mtp_tail_size=0,
    )
    manager.kv_args.draft_rows_dcp_collapsed = False
    manager.kv_args.glm_mtp_schema = getattr(manager.kv_args, "glm_mtp_schema", None)
    manager.enable_staging = False
    manager.local_ip, manager.rank_port = "127.0.0.1", 9000
    manager.attn_tp_size, manager.dcp_size, manager.dcp_rank = 8, 1, 0
    manager.agent = SimpleNamespace(name="test", get_agent_metadata=lambda: b"agent")
    with get_spec().override(speculative_algorithm="EAGLE"):
        peer = conn.KVArgsRegisterInfo.from_zmq(
            manager.build_receiver_registration_message()[1:]
        )
        mooncake = mtp.build_metadata(manager.kv_args)
    assert peer.dst_native_mtp_schema == mooncake["schema"]
    assert peer.dst_native_mtp_schema["version"] == native_mtp.STATE_VERSION
    assert peer.dst_state_item_lens[0] == [64]
    native_mtp.validate_peer_state(manager.kv_args, peer, 8)


@pytest.mark.parametrize("page_size,extra_buffer", [(1, False), (4, True)])
def test_kda_checkpoint_keys_draft_lookahead_without_shifting_state_depth(
    page_size, extra_buffer
):
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.test.kits.unified_radix_cache.config import CacheConfig
    from sglang.test.kits.unified_radix_cache.fixtures import (
        build_fixture,
        match_prefix,
    )
    from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures

    fixture = UnifiedRadixCacheFixtures()
    fixture.cfg = CacheConfig(
        components=(ComponentType.FULL, ComponentType.MAMBA),
        page_size=page_size,
        enable_mamba_extra_buffer=extra_buffer,
        is_eagle=True,
        mamba_eagle_lookahead=True,
    )
    with patch(
        "sglang.test.kits.unified_radix_cache.fixtures.get_device", return_value="cpu"
    ):
        cache, allocator, pool = build_fixture(fixture.cfg)
    req, slots = fixture._make_inflight_req(
        cache, allocator, pool, [1, 2, 3, 4], output_ids=(5,)
    )
    req.extend_end = 4
    if extra_buffer:
        req.kv.mamba_last_track_seqlen = 4
    cache.checkpoint(req, up_to=4)
    assert cache.tree_core.is_eagle
    assert req.kv.cache_protected_len == 4
    # Four target slots + state at depth four, keyed by the known next token.
    assert match_prefix(cache, [1, 2, 3, 4, 5]).device_prefix_len == 4
    assert match_prefix(cache, [1, 2, 3, 4, 5, 6]).device_prefix_len == 4
    # A different boundary token must not reuse the shifted fourth draft KV.
    assert match_prefix(cache, [1, 2, 3, 4, 99]).device_prefix_len < 4
    assert match_prefix(cache, [1, 2, 3, 4]).device_prefix_len < 4

    # No lookahead is available: leave the new checkpoint unpublished rather
    # than silently placing the state at depth eight under a depth-seven key.
    other, _ = fixture._make_inflight_req(
        cache,
        allocator,
        pool,
        list(range(21, 29)),
    )
    if extra_buffer:
        other.kv.mamba_last_track_seqlen = 8
    cache.checkpoint(other, up_to=8)
    assert other.kv.cache_protected_len == 0
    assert match_prefix(cache, list(range(21, 30))).device_prefix_len == 0

    from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
        resolve_tree_core_backend,
    )

    assert resolve_tree_core_backend("rust", cache.cache_init_params) == "python"

    # Finishing must release request-owned recurrent slots both with and
    # without lookahead, while leaving the cached four-token state valid.
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    from sglang.test.mem_cache_utils import finish_req

    finish_req(cache, req, 4)
    finish_req(cache, other, 8)
    assert match_prefix(cache, [1, 2, 3, 4, 5]).device_prefix_len == 4
    assert match_prefix(cache, list(range(21, 30))).device_prefix_len == 0
    cache.evict(EvictParams(num_tokens=128))
    assert match_prefix(cache, [1, 2, 3, 4, 5]).device_prefix_len == 0


@pytest.mark.parametrize("length", [257, 513, 8193])
def test_target_only_tail_remaps_to_speculative_ring_once(length):
    from sglang.srt.disaggregation.utils import get_dsa_tail_state_indices

    source = np.arange(3 * 4 * 2, dtype=np.float32).reshape(3, 4, 2)
    target = np.full((4, 10, 2), -1.0, dtype=np.float32)
    agent = CopyAgent()
    for rank in range(8):
        manager = conn.NixlKVManager.__new__(conn.NixlKVManager)
        manager.exchange_aux_item_lens = True
        manager.customized_info_enabled = False
        manager.enable_kv_packing = False
        manager.kv_shard_state_peer_only = False
        manager.agent = agent
        manager._post_xfer = lambda *_: None
        manager._state_layout_rejections = {}
        manager._prepared_state_plans = {}
        manager.prep_handles = {}
        manager.pp_size = 1
        manager.state_tp_size = 8
        manager.is_mla_backend = False
        manager.is_hybrid_mla_backend = True
        manager.kv_args = SimpleNamespace(
            engine_rank=rank,
            gpu_id=rank,
            kv_data_ptrs=[],
            prefill_start_layer=0,
            prefill_end_layer=1,
            native_mtp_dtype_signature="torch.float32",
            state_types=[StateType.DSA_TAIL],
            state_data_ptrs=[[source.ctypes.data]],
            state_item_lens=[[source[0].nbytes]],
            state_dim_per_tensor=[[]],
            state_slice_outer_counts=[[]],
            state_layer_ids=[[]],
        )
        manager.kv_args.draft_rows_dcp_collapsed = False
        manager.kv_args.glm_mtp_schema = getattr(
            manager.kv_args, "glm_mtp_schema", None
        )
        src_idx = get_dsa_tail_state_indices(
            SimpleNamespace(
                kpool_use_compress=True,
                index_kpool=4,
                tail_extra_slots=0,
            ),
            1,
            length,
        )
        dst_idx = get_dsa_tail_state_indices(
            SimpleNamespace(
                kpool_use_compress=True,
                index_kpool=4,
                tail_extra_slots=6,
            ),
            2,
            length,
        )
        list(
            manager.maybe_send_extra(
                "cpu",
                [src_idx],
                [[target.ctypes.data]],
                [dst_idx],
                0,
                1,
                decode_tp_rank=0,
                dst_state_item_lens=[[target[0].nbytes]],
                dst_state_dim_per_tensor=[[]],
                dst_state_layer_ids=[[]],
            )
        )
    np.testing.assert_array_equal(target[2, (length - 1) % 10], source[1, 0])
    assert sum(n for _, n in agent.writes) == source[1, 0].nbytes


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
