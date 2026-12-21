import pytest
import torch
from sgl_kernel import concat_mla_absorb_q, concat_mla_k


@pytest.mark.parametrize("tokens", [0, 1])
def test_concat_mla_k(tokens):
    nope = torch.randn(tokens, 128, 128, device="cuda", dtype=torch.bfloat16)
    rope = torch.randn(tokens, 1, 64, device="cuda", dtype=torch.bfloat16)
    out = nope.new_empty((tokens, 128, 192))
    concat_mla_k(out, nope, rope)
    expected = torch.cat((nope, rope.expand(-1, 128, -1)), dim=-1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tokens,heads", [(0, 8), (4, 0), (1, 8)])
def test_concat_mla_absorb_q(tokens, heads):
    a = torch.randn(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(tokens, heads, 64, device="cuda", dtype=torch.bfloat16)
    out = concat_mla_absorb_q(a, b)
    torch.testing.assert_close(out, torch.cat((a, b), dim=-1), rtol=0, atol=0)
