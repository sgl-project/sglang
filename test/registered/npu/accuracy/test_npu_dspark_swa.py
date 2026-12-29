"""Single-card numerical regression for DSpark draft attention on Ascend."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=45, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=45, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=45, suite="nightly-acc-test-4-npu-a5", nightly=True)


@pytest.mark.parametrize("use_v2", [False, True], ids=["fia-v1", "fia-v2"])
@pytest.mark.parametrize("window", [4095, -1], ids=["sliding", "full"])
def test_dspark_draft_attention(use_v2, window):
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
        AscendAttnBackend,
        AscendAttnMaskBuilder,
        ForwardMetadata,
    )
    from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.speculative.spec_info import SpecInputType

    prefix, draft = 8192, 7
    heads, dim, page = 8, 128, 128
    length = prefix + draft
    pages = (length + page - 1) // page
    layer = RadixAttention(
        heads,
        dim,
        dim**-0.5,
        num_kv_heads=1,
        layer_id=0,
        sliding_window_size=window,
        attn_type=AttentionType.ENCODER_ONLY,
    )

    # Zero Q and K make attention the mean of all visible values. Mark the
    # first query's left boundary, its neighbors and the last draft token.
    values = torch.zeros(pages * page, dim, dtype=torch.bfloat16, device="cpu")
    markers = [0, prefix - 4096, prefix - 4095, prefix - 4094, length - 1]
    for channel, pos in enumerate(markers):
        values[pos, channel] = 4096
    expected = []
    for pos in range(prefix, length):
        start = 0 if window == -1 else pos - window
        # Every draft query can see the rest of this short draft block.
        expected.append(values[start:length].float().mean(0))
    expected = torch.stack(expected)[:, None, :].expand(draft, heads, dim)

    # Reverse the physical pages so the reference stays in logical token order.
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device="cpu")
    v = values.view(pages, page, dim).flip(0).npu()
    k = torch.zeros_like(v)
    q = torch.zeros(draft, heads, dim, dtype=v.dtype, device=v.device)
    backend = SimpleNamespace(
        use_flash_mla=False,
        use_paged_mtp=False,
        use_mla=False,
        dense_mla_dcp_target=False,
        use_quant_flash_attn=False,
        use_flash_attn=False,
        graph_mode=False,
        is_hybrid_swa=False,
        use_fias_v2_bsnd=use_v2,
        page_size=page,
        speculative_num_draft_tokens=draft,
        mtp_mask=AscendAttnMaskBuilder.generate_mask_flag(2048).npu(),
        forward_metadata=ForwardMetadata(
            block_tables=table[None, :].npu(),
            seq_lens_cpu_int=torch.tensor([length], dtype=torch.int32, device="cpu"),
        ),
        token_to_kv_pool=SimpleNamespace(
            get_key_buffer=lambda _: k, get_value_buffer=lambda _: v
        ),
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        global_num_token_non_padded_cpu=draft,
        spec_info=SimpleNamespace(spec_input_type=SpecInputType.DFLASH_VERIFY),
    )
    output = AscendAttnBackend.forward_mtp(
        backend, q, None, None, layer, batch, save_kv_cache=False
    )
    actual = output.cpu().float().reshape_as(expected)
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
