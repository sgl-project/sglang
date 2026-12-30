# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=9, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=34, suite="base-b-test-1-gpu-small-amd")

# Adapted from https://github.com/vllm-project/vllm/blob/633f943e30a4444d890d26b81850f7217736f840/tests/kernels/mamba/test_mamba_ssm_ssd.py

import os

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange, repeat

from sglang.kernels.ops.mamba.triton_ops import mamba_chunk_scan_combined
from sglang.srt.layers.attention.mamba.mamba2_metadata import Mamba2Metadata
from sglang.srt.utils import get_device
from sglang.srt.utils.device import is_hip
from sglang.utils import is_in_ci

if is_hip():
    os.environ["AMDGCN_USE_BUFFER_OPS"] = "0"

# Added by the IBM Team, 2024

# Adapted from https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/modules/ssd_minimal.py


# this is the segsum implementation taken from above
def segsum(x):
    """Calculates segment sum."""
    T = x.size(-1)
    x = repeat(x, "... d -> ... d e", e=T)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=0)
    x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
    return x_segsum


def ssd_minimal_discrete(
    X,
    A,
    B,
    C,
    block_len,
    initial_states=None,
    return_intermediate_states=False,
):
    """
    Arguments:
        X: (batch, length, n_heads, d_head)
        A: (batch, length, n_heads)
        B: (batch, length, n_heads, d_state)
        C: (batch, length, n_heads, d_state)
    Return:
        Y: (batch, length, n_heads, d_head)
    """
    assert X.dtype == A.dtype == B.dtype == C.dtype
    assert X.shape[1] % block_len == 0

    # Rearrange into blocks/chunks
    X, A, B, C = (
        rearrange(x, "b (c l) ... -> b c l ...", l=block_len) for x in (X, A, B, C)
    )

    A = rearrange(A, "b c l h -> b h c l")
    A_cumsum = torch.cumsum(A, dim=-1)

    # 1. Compute the output for each intra-chunk (diagonal blocks)
    L = torch.exp(segsum(A))
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)

    # 2. Compute the state for each intra-chunk
    # (right term of low-rank factorization of off-diagonal blocks; B terms)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)

    # 3. Compute the inter-chunk SSM recurrence; produces correct SSM states at
    #    chunk boundaries
    # (middle term of factorization of off-diag blocks; A terms)
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, :1])
    states = torch.cat([initial_states, states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    # 4. Compute state -> output conversion per chunk
    # (left term of low-rank factorization of off-diagonal blocks; C terms)
    state_decay_out = torch.exp(A_cumsum)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, state_decay_out)

    # Add output of intra-chunk and inter-chunk terms
    # (diagonal and off-diagonal blocks)
    Y = rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")
    if return_intermediate_states:
        return Y, final_state, states
    return Y, final_state


def generate_random_inputs(batch_size, seqlen, n_heads, d_head, itype, device=None):

    if device is None:
        device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    torch.manual_seed(0)
    A = -torch.exp(torch.rand(n_heads, dtype=itype, device=device))
    dt = F.softplus(
        torch.randn(batch_size, seqlen, n_heads, dtype=itype, device=device) - 4
    )
    X = torch.randn((batch_size, seqlen, n_heads, d_head), dtype=itype, device=device)
    B = torch.randn((batch_size, seqlen, n_heads, d_head), dtype=itype, device=device)
    C = torch.randn((batch_size, seqlen, n_heads, d_head), dtype=itype, device=device)

    return A, dt, X, B, C


def generate_continuous_batched_examples(
    example_lens_by_batch,
    num_examples,
    full_length,
    last_taken,
    exhausted,
    n_heads,
    d_head,
    itype,
    device=None,
    return_naive_ref=True,
):

    # this function generates a random examples of certain length
    # and then cut according to "example_lens_by_batch" and feed
    # them in continuous batches to the kernels.
    # If if return_naive_ref=True, the naive torch implementation
    # ssd_minimal_discrete will be used to compute and return
    # reference output.

    # generate the full-length example
    A, dt, X, B, C = generate_random_inputs(
        num_examples, full_length, n_heads, d_head, itype, device
    )
    # Capture the resolved device from the tensors
    device = X.device

    if return_naive_ref:
        Y_min, final_state_min = ssd_minimal_discrete(
            X * dt.unsqueeze(-1), A * dt, B, C, block_len=full_length // 4
        )

    # internal function that outputs a cont batch of examples
    # given a tuple of lengths for each example in the batch
    # e.g., example_lens=(8, 4) means take 8 samples from first eg,
    #       4 examples from second eg, etc
    def get_continuous_batch(example_lens: tuple[int, ...]):

        indices = []
        for i, x in enumerate(example_lens):
            c = last_taken.get(i, 0)
            indices.append((c, c + x))
            last_taken[i] = (c + x) % full_length
            exhausted[i] = last_taken[i] == 0

        return (
            torch.concat([x[i, s:e] for i, (s, e) in enumerate(indices)]).unsqueeze(0)
            for x in (dt, X, B, C)
        )

    # internal function that maps "n" to the appropriate right boundary
    # value when forming continuous batches from examples of length given
    # by "full_length".
    # - e.g., when n > full_length, returns n % full_length
    #         when n == full_length, returns full_length
    def end_boundary(n: int):
        return n - ((n - 1) // full_length) * full_length

    IND_E = None
    for spec in example_lens_by_batch:
        # get the (maybe partial) example seen in this cont batch
        dt2, X2, B2, C2 = get_continuous_batch(spec)

        # get the metadata
        cu_seqlens = torch.tensor((0,) + spec, device=device).cumsum(
            dim=0, dtype=torch.int32
        )
        seq_idx = torch.zeros(
            cu_seqlens[-1], dtype=torch.int32, device=cu_seqlens.device
        )
        for i, (srt, end) in enumerate(
            zip(
                cu_seqlens,
                cu_seqlens[1:],
            )
        ):
            seq_idx[srt:end] = i

        # for cont batch
        if IND_E is None:
            IND_S = [0 for _ in range(len(spec))]
        else:
            IND_S = [x % full_length for x in IND_E]
        IND_E = [end_boundary(x + y) for x, y in zip(IND_S, spec)]

        yield (
            (
                [Y_min[s, IND_S[s] : IND_E[s]] for s in range(num_examples)]
                if return_naive_ref
                else None
            ),
            cu_seqlens,
            seq_idx.unsqueeze(0),
            (A, dt2, X2, B2, C2),
        )


SINGLE_ITYPE = [torch.float32, torch.float16, torch.bfloat16]
SINGLE_NHEADS = [3, 4, 11, 16, 32]
SINGLE_DHEAD = [5, 8, 19, 32, 128]
SINGLE_SEQ_LEN_CHUNK_SIZE = [(112, 16), (128, 32)]

if is_in_ci():
    SINGLE_ITYPE = [torch.float32, torch.bfloat16]
    SINGLE_NHEADS = [3, 32]
    SINGLE_DHEAD = [5, 128]
    SINGLE_SEQ_LEN_CHUNK_SIZE = [(112, 16)]


@pytest.mark.parametrize("itype", SINGLE_ITYPE)
@pytest.mark.parametrize("n_heads", SINGLE_NHEADS)
@pytest.mark.parametrize("d_head", SINGLE_DHEAD)
@pytest.mark.parametrize("seq_len_chunk_size", SINGLE_SEQ_LEN_CHUNK_SIZE)
def test_mamba_chunk_scan_single_example(d_head, n_heads, seq_len_chunk_size, itype):
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    # this tests the kernels on a single example (no batching)

    # TODO: the bfloat16 case requires higher thresholds. To be investigated

    if itype == torch.bfloat16:
        atol, rtol = 5e-2, 5e-2
    else:
        atol, rtol = 8e-3, 5e-3

    # set seed
    batch_size = 1  # batch_size
    # ssd_minimal_discrete requires chunk_size divide seqlen
    # - this is only required for generating the reference seqs,
    #   it is not an operational limitation.
    seqlen, chunk_size = seq_len_chunk_size

    A, dt, X, B, C = generate_random_inputs(batch_size, seqlen, n_heads, d_head, itype)

    Y_min, final_state_min = ssd_minimal_discrete(
        X * dt.unsqueeze(-1), A * dt, B, C, chunk_size
    )
    Y = torch.empty_like(X)
    final_state = mamba_chunk_scan_combined(
        X, dt, A, B, C, chunk_size, D=None, return_final_states=True, out=Y
    )

    # just test the last in sequence
    torch.testing.assert_close(Y[:, -1], Y_min[:, -1], atol=atol, rtol=rtol)

    # just test the last head
    # NOTE, in the kernel we always cast states to fp32
    torch.testing.assert_close(
        final_state[:, -1],
        final_state_min[:, -1].to(torch.float32),
        atol=atol,
        rtol=rtol,
    )


BATCHED_ITYPE = [torch.float32, torch.float16]
BATCHED_NHEADS = [4, 8, 13]
BATCHED_DHEAD = [5, 16, 21, 32]

if is_in_ci():
    BATCHED_ITYPE = [torch.float32]
    BATCHED_NHEADS = [4, 13]
    BATCHED_DHEAD = [5, 32]


@pytest.mark.parametrize("itype", BATCHED_ITYPE)
@pytest.mark.parametrize("n_heads", BATCHED_NHEADS)
@pytest.mark.parametrize("d_head", BATCHED_DHEAD)
@pytest.mark.parametrize(
    "seq_len_chunk_size_cases",
    [
        # small-ish chunk_size (8)
        (64, 8, 2, [(64, 32), (64, 32)]),
        (64, 8, 2, [(32, 32), (32, 32), (32, 32)]),
        (64, 8, 2, [(8, 8), (8, 8), (8, 8)]),  # chunk size boundary
        (
            64,
            8,
            2,
            [(4, 4), (4, 4), (4, 4), (4, 4)],
        ),  # chunk_size larger than cont batches
        (
            64,
            8,
            5,
            [
                (64, 32, 16, 8, 8),
                (8, 16, 32, 16, 8),
                (8, 8, 16, 32, 16),
            ],
        ),  # mode examples with varied lengths
        # large-ish chunk_size (256)
        (64, 256, 1, [(5,), (1,), (1,), (1,)]),  # irregular sizes with small sequences
        (
            64,
            256,
            2,
            [(5, 30), (1, 2), (1, 2), (1, 2)],
        ),  # irregular sizes with small sequences
        # we also need to test some large seqlen
        # to catch errors with init states decay
        (768, 128, 2, [(138, 225), (138, 225)]),
    ],
)
def test_mamba_chunk_scan_cont_batch(d_head, n_heads, seq_len_chunk_size_cases, itype):
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    # this test with multiple examples in a continuous batch
    # (i.e. chunked prefill)

    seqlen, chunk_size, num_examples, cases = seq_len_chunk_size_cases

    # This test can have larger error for longer sequences
    if seqlen > 256:
        atol, rtol = 1e-2, 5e-3
    else:
        atol, rtol = 5e-3, 5e-3

    # hold state during the cutting process so we know if an
    # example has been exhausted and needs to cycle
    last_taken: dict = {}  # map: eg -> pointer to last taken sample
    exhausted: dict = {}  # map: eg -> boolean indicating example is exhausted

    states = None
    for (
        Y_min,
        cu_seqlens,
        seq_idx,
        (A, dt, X, B, C),
    ) in generate_continuous_batched_examples(
        cases, num_examples, seqlen, last_taken, exhausted, n_heads, d_head, itype
    ):
        chunk_indices, chunk_offsets = (
            Mamba2Metadata._query_start_loc_to_chunk_indices_offsets(
                cu_seqlens, chunk_size, cu_seqlens[-1]
            )
        )

        Y = torch.empty_like(X)
        new_states = mamba_chunk_scan_combined(
            X,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=None,
            cu_seqlens=cu_seqlens,
            seq_idx=seq_idx,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            return_varlen_states=True,
            initial_states=states,
            out=Y,
        )

        # just test the last in sequence
        for i in range(num_examples):
            # just test one dim and dstate
            Y_eg = Y[0, cu_seqlens[i] : cu_seqlens[i + 1], 0, 0]
            Y_min_eg = Y_min[i][:, 0, 0]
            torch.testing.assert_close(Y_eg, Y_min_eg, atol=atol, rtol=rtol)

        # update states
        states = new_states
        for i, clear in exhausted.items():
            if clear:
                states[i].fill_(0.0)
                exhausted[i] = False


@pytest.mark.parametrize("chunk_size", [8, 256])
@pytest.mark.parametrize(
    "seqlens",
    [
        (16, 2, 8, 13),
        (270, 88, 212, 203),
        (16, 20),
    ],
)
def test_mamba_chunk_scan_cont_batch_prefill_chunking(chunk_size, seqlens):
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    # This test verifies the correctness of the chunked prefill implementation
    # in the mamba2 ssd kernels, by comparing concatenation (in the sequence
    # dimension) of chunked results with the full sequence result.
    # It is different from test_mamba_chunk_scan_cont_batch by:
    # 1. Not using the naive torch implementation (ssd_minimal_discrete) to get
    #    reference outputs. Instead, it compares chunked kernel outputs to full
    #    sequence kernel outputs. This is the most straightforward way to
    #    assert chunked prefill correctness.
    # 2. It focuses on cases where sequences change in the middle of mamba
    #    chunks, and not necessarily on chunk boundaries.

    max_seqlen = max(seqlens)
    # This test can have larger error for longer sequences
    if max_seqlen > 256:
        atol, rtol = 1e-2, 5e-3
    else:
        atol, rtol = 5e-3, 5e-3

    num_sequences = len(seqlens)
    n_heads = 16
    d_head = 64
    itype = torch.float32

    # hold state during the cutting process so we know if an
    # example has been exhausted and needs to cycle
    last_taken: dict = {}  # map: eg -> pointer to last taken sample
    exhausted: dict = {}  # map: eg -> boolean indicating example is exhausted
    _, cu_seqlens, seq_idx, (A, dt, X, B, C) = next(
        generate_continuous_batched_examples(
            [seqlens],
            num_sequences,
            max_seqlen,
            last_taken,
            exhausted,
            n_heads,
            d_head,
            itype,
            return_naive_ref=False,
        )
    )
    seqlens = torch.tensor(seqlens, dtype=torch.int32, device=X.device)
    device = X.device

    ## full seqlen computation
    chunk_indices, chunk_offsets = (
        Mamba2Metadata._query_start_loc_to_chunk_indices_offsets(
            cu_seqlens, chunk_size, cu_seqlens[-1]
        )
    )
    Y_ref = torch.empty_like(X)
    state_ref = mamba_chunk_scan_combined(
        X,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=None,
        cu_seqlens=cu_seqlens,
        seq_idx=seq_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        return_varlen_states=True,
        initial_states=None,
        out=Y_ref,
    )

    ## chunked seqlen computation
    # first chunk
    chunked_seqlens = seqlens // 2
    chunked_cu_seqlens = torch.cat(
        [torch.tensor([0], device=device), torch.cumsum(chunked_seqlens, dim=0)], dim=0
    )
    chunked_seq_idx = (
        torch.repeat_interleave(
            torch.arange(len(chunked_seqlens), device=device),
            chunked_seqlens,
            output_size=chunked_cu_seqlens[-1],
        )
        .unsqueeze(0)
        .to(torch.int32)
    )
    chunked_input_seq_len = chunked_cu_seqlens[-1]
    X_chunked = torch.zeros_like(X)[:, :chunked_input_seq_len, ...]
    dt_chunked = torch.zeros_like(dt)[:, :chunked_input_seq_len, ...]
    B_chunked = torch.zeros_like(B)[:, :chunked_input_seq_len, ...]
    C_chunked = torch.zeros_like(C)[:, :chunked_input_seq_len, ...]
    for i in range(num_sequences):
        # fmt: off
        chunk_f = lambda x, i: x[:, cu_seqlens[i]:cu_seqlens[i] + chunked_seqlens[i], ...]  # noqa: E501

        X_chunked[:, chunked_cu_seqlens[i]:chunked_cu_seqlens[i+1], ...] = chunk_f(X, i)  # noqa: E501
        dt_chunked[:, chunked_cu_seqlens[i]:chunked_cu_seqlens[i+1], ...] = chunk_f(dt, i)  # noqa: E501
        B_chunked[:, chunked_cu_seqlens[i]:chunked_cu_seqlens[i+1], ...] = chunk_f(B, i)  # noqa: E501
        C_chunked[:, chunked_cu_seqlens[i]:chunked_cu_seqlens[i+1], ...] = chunk_f(C, i)  # noqa: E501
        # fmt: on

    chunk_indices, chunk_offsets = (
        Mamba2Metadata._query_start_loc_to_chunk_indices_offsets(
            chunked_cu_seqlens, chunk_size, chunked_cu_seqlens[-1]
        )
    )
    Y_partial = torch.empty_like(X_chunked)
    partial_state = mamba_chunk_scan_combined(
        X_chunked,
        dt_chunked,
        A,
        B_chunked,
        C_chunked,
        chunk_size,
        D=None,
        cu_seqlens=chunked_cu_seqlens,
        seq_idx=chunked_seq_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        return_varlen_states=True,
        initial_states=None,
        out=Y_partial,
    )

    # remaining chunk
    remaining_chunked_seqlens = seqlens - chunked_seqlens
    remaining_chunked_cu_seqlens = torch.cat(
        [
            torch.tensor([0], device=device),
            torch.cumsum(remaining_chunked_seqlens, dim=0),
        ],
        dim=0,
    )
    remaining_chunked_seq_idx = (
        torch.repeat_interleave(
            torch.arange(len(remaining_chunked_seqlens), device=device),
            remaining_chunked_seqlens,
            output_size=remaining_chunked_cu_seqlens[-1],
        )
        .unsqueeze(0)
        .to(torch.int32)
    )
    remaining_chunked_input_seq_len = remaining_chunked_cu_seqlens[-1]
    # fmt: off
    remaining_X_chunked = torch.zeros_like(X)[:, :remaining_chunked_input_seq_len, ...]  # noqa: E501
    remaining_dt_chunked = torch.zeros_like(dt)[:, :remaining_chunked_input_seq_len, ...]  # noqa: E501
    remaining_B_chunked = torch.zeros_like(B)[:, :remaining_chunked_input_seq_len, ...]  # noqa: E501
    remaining_C_chunked = torch.zeros_like(C)[:, :remaining_chunked_input_seq_len, ...]  # noqa: E501
    for i in range(num_sequences):
        remaining_chunk_f = lambda x, i: x[:, cu_seqlens[i] + chunked_seqlens[i]:cu_seqlens[i+1], ...]  # noqa: E501

        remaining_X_chunked[:, remaining_chunked_cu_seqlens[i]:remaining_chunked_cu_seqlens[i+1], ...] = remaining_chunk_f(X, i)  # noqa: E501
        remaining_dt_chunked[:, remaining_chunked_cu_seqlens[i]:remaining_chunked_cu_seqlens[i+1], ...] = remaining_chunk_f(dt, i)  # noqa: E501
        remaining_B_chunked[:, remaining_chunked_cu_seqlens[i]:remaining_chunked_cu_seqlens[i+1], ...] = remaining_chunk_f(B, i)  # noqa: E501
        remaining_C_chunked[:, remaining_chunked_cu_seqlens[i]:remaining_chunked_cu_seqlens[i+1], ...] = remaining_chunk_f(C, i)  # noqa: E501

    # assert input chunking is correct
    concat_chunk_f = lambda pt1, pt2, i: torch.cat([
        pt1[:,chunked_cu_seqlens[i]:chunked_cu_seqlens[i+1],...],
        pt2[:,remaining_chunked_cu_seqlens[i]:remaining_chunked_cu_seqlens[i+1],...],
        ],
        dim=1)
    concat_batch_f = lambda pt1, pt2: torch.cat([concat_chunk_f(pt1, pt2, i) for i in range(num_sequences)], dim=1)  # noqa: E501
    # fmt: on

    assert concat_batch_f(X_chunked, remaining_X_chunked).equal(X)
    assert concat_batch_f(dt_chunked, remaining_dt_chunked).equal(dt)
    assert concat_batch_f(B_chunked, remaining_B_chunked).equal(B)
    assert concat_batch_f(C_chunked, remaining_C_chunked).equal(C)

    chunk_indices, chunk_offsets = (
        Mamba2Metadata._query_start_loc_to_chunk_indices_offsets(
            remaining_chunked_cu_seqlens, chunk_size, remaining_chunked_cu_seqlens[-1]
        )
    )

    Y_chunked = torch.empty_like(remaining_X_chunked)
    state_chunked = mamba_chunk_scan_combined(
        remaining_X_chunked,
        remaining_dt_chunked,
        A,
        remaining_B_chunked,
        remaining_C_chunked,
        chunk_size,
        D=None,
        cu_seqlens=remaining_chunked_cu_seqlens,
        seq_idx=remaining_chunked_seq_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        return_varlen_states=True,
        initial_states=partial_state,
        out=Y_chunked,
    )
    Y = concat_batch_f(Y_partial, Y_chunked)

    # kernel chunked is same as kernel overall
    for i in range(num_sequences):
        Y_seq = Y[:, cu_seqlens[i] : cu_seqlens[i + 1], ...]
        Y_ref_seq = Y_ref[:, cu_seqlens[i] : cu_seqlens[i + 1], ...]
        torch.testing.assert_close(
            Y_seq[:, : chunked_seqlens[i], ...],
            Y_ref_seq[:, : chunked_seqlens[i], ...],
            atol=atol,
            rtol=rtol,
            msg=lambda x: f"seq{i} output part1 " + x,
        )  # noqa: B023
        torch.testing.assert_close(
            Y_seq[:, chunked_seqlens[i] :, ...],
            Y_ref_seq[:, chunked_seqlens[i] :, ...],
            atol=atol,
            rtol=rtol,
            msg=lambda x: f"seq{i} output part2 " + x,
        )  # noqa: B023

        state_seq = state_chunked[i]
        state_seq_ref = state_ref[i]
        torch.testing.assert_close(
            state_seq,
            state_seq_ref,
            atol=atol,
            rtol=rtol,
            msg=lambda x: f"seq{i} state " + x,
        )  # noqa: B023


@pytest.mark.parametrize("itype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_heads", [4, 16])
@pytest.mark.parametrize("d_head", [32, 64])
@pytest.mark.parametrize("seq_len_chunk_size", [(128, 32), (256, 64)])
def test_mamba_chunk_scan_intermediate_states(
    d_head,
    n_heads,
    seq_len_chunk_size,
    itype,
):
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    if itype == torch.bfloat16:
        atol, rtol = 5e-2, 5e-2
    else:
        atol, rtol = 8e-3, 5e-3

    batch_size = 1
    seqlen, chunk_size = seq_len_chunk_size

    A, dt, X, B, C = generate_random_inputs(batch_size, seqlen, n_heads, d_head, itype)

    _, ref_final_state, ref_states = ssd_minimal_discrete(
        X * dt.unsqueeze(-1), A * dt, B, C, chunk_size, return_intermediate_states=True
    )

    Y = torch.empty_like(X)
    states, final_state = mamba_chunk_scan_combined(
        X,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=None,
        return_intermediate_states=True,
        return_final_states=True,
        out=Y,
    )

    num_chunks = seqlen // chunk_size
    assert states.shape == (batch_size, num_chunks, n_heads, d_head, d_head)
    assert ref_states.shape == states.shape

    torch.testing.assert_close(
        final_state[:, -1],
        ref_final_state[:, -1].to(torch.float32),
        atol=atol,
        rtol=rtol,
    )

    for chunk_idx in range(num_chunks):
        torch.testing.assert_close(
            states[:, chunk_idx, -1],
            ref_states[:, chunk_idx, -1].to(states.dtype),
            atol=atol,
            rtol=rtol,
            msg=lambda x: f"chunk {chunk_idx} " + x,
        )


@pytest.mark.parametrize("chunk_size", [64, 128])
@pytest.mark.parametrize(
    "seqlens",
    [
        (500, 700, 900),
        (256, 300, 400),
        (130, 200, 300),
    ],
)
def test_mamba_chunk_scan_track_states_at_request_boundary(chunk_size, seqlens):
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    n_heads, d_head, itype = 8, 64, torch.float32
    A, dt, X, B, C = generate_random_inputs(
        1, sum(seqlens), n_heads, d_head, itype, device
    )
    starts = [sum(seqlens[:i]) for i in range(len(seqlens) + 1)]

    def run(x, d, b, c, lens, **kwargs):
        cu_seqlens = torch.tensor(
            [sum(lens[:i]) for i in range(len(lens) + 1)],
            dtype=torch.int32,
            device=device,
        )
        seq_idx = torch.repeat_interleave(
            torch.arange(len(lens), dtype=torch.int32, device=device),
            torch.tensor(lens, dtype=torch.int32, device=device),
        ).unsqueeze(0)
        return mamba_chunk_scan_combined(
            x,
            d,
            A,
            b,
            c,
            chunk_size,
            D=None,
            cu_seqlens=cu_seqlens,
            seq_idx=seq_idx,
            initial_states=None,
            out=torch.empty_like(x),
            return_varlen_states=True,
            **kwargs,
        )

    tracked = [
        (i, (ln // chunk_size) * chunk_size)
        for i, ln in enumerate(seqlens)
        if ln >= chunk_size and ln % chunk_size != 0
    ]
    assert tracked, "case must exercise the unaligned path"

    _, _, track_states = run(
        X,
        dt,
        B,
        C,
        list(seqlens),
        return_track_states=True,
        track_seq_idx=torch.tensor(
            [i for i, _ in tracked], dtype=torch.int64, device=device
        ),
        track_end_locs=torch.tensor(
            [starts[i] + n for i, n in tracked], dtype=torch.int32, device=device
        ),
    )
    assert track_states.shape == (1, len(tracked), n_heads, d_head, d_head)
    track_states = track_states.squeeze(0)

    for j, (i, n) in enumerate(tracked):
        sl = slice(starts[i], starts[i] + n)
        expected = run(
            X[:, sl].contiguous(),
            dt[:, sl].contiguous(),
            B[:, sl].contiguous(),
            C[:, sl].contiguous(),
            [n],
        )
        torch.testing.assert_close(
            track_states[j],
            expected[0],
            atol=1e-2,
            rtol=5e-3,
            msg=lambda m, i=i, n=n: f"request {i} snapshot at {n} tokens: " + m,
        )


@pytest.mark.parametrize("len_a", [5, 16], ids=["same_chunk", "chunk_boundary"])
@pytest.mark.parametrize("target", ["x", "B"])
@pytest.mark.parametrize("nonfinite_value", [torch.inf, torch.nan], ids=["inf", "nan"])
def test_mamba_chunk_scan_isolates_nonfinite_request(len_a, target, nonfinite_value):
    """Regression test for https://github.com/sgl-project/sglang/issues/51108.

    One request's non-finite input (x or B, inf or nan) must not corrupt another
    request's output or final state in the same packed prefill.

    `len_a=5` ("same_chunk") puts both requests in chunk 0, exercising the
    chunk-local masking in `_chunk_state_fwd_kernel` / `_chunk_scan_fwd_kernel`.
    `len_a=16` ("chunk_boundary") makes request A exactly fill chunk 0 (chunk_size
    is 16), so request B starts in chunk 1 and the only remaining contamination
    path is the cross-chunk state carry in `_state_passing_fwd_kernel`, which
    masks the same way (`scale = where(mask, exp(dA_cs), 0.0); states = scale *
    states + new_states`) and is just as vulnerable to `0 * inf = nan`.
    """
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    torch.manual_seed(0)
    n_heads, d_head, d_state = 2, 4, 8
    len_b = 30
    seqlen = len_a + len_b

    x = torch.ones(1, seqlen, n_heads, d_head, device=device)
    B = torch.ones(1, seqlen, 1, d_state, device=device)
    if target == "x":
        x[0, 2, 0, 1] = nonfinite_value  # only request A (the first len_a tokens)
    else:
        B[0, 2, 0, 1] = nonfinite_value
    dt = torch.ones(1, seqlen, n_heads, device=device)
    A = torch.zeros(n_heads, device=device)
    C = torch.ones(1, seqlen, 1, d_state, device=device)
    seq_idx = torch.repeat_interleave(
        torch.arange(2, dtype=torch.int32, device=device),
        torch.tensor([len_a, len_b], device=device),
    ).unsqueeze(0)
    cu_seqlens = torch.tensor([0, len_a, seqlen], dtype=torch.int32, device=device)

    out = torch.empty_like(x)
    states = mamba_chunk_scan_combined(
        x,
        dt,
        A,
        B,
        C,
        16,  # chunk_size
        seq_idx=seq_idx,
        cu_seqlens=cu_seqlens,
        out=out,
        return_varlen_states=True,
    )

    victim_out = out[:, len_a:]
    expected = (
        d_state * torch.arange(1, len_b + 1, device=device, dtype=torch.float32)
    )[None, :, None, None].expand(1, len_b, n_heads, d_head)

    assert states[1].isfinite().all(), "request B's final state must stay finite"
    assert victim_out.isfinite().all(), "request B's output must stay finite"
    torch.testing.assert_close(victim_out, expected)
    torch.testing.assert_close(states[1], torch.full_like(states[1], float(len_b)))


@pytest.mark.parametrize("target", ["x", "B"])
def test_mamba_chunk_scan_lone_request_nonfinite_input_stays_nonfinite(target):
    """A single, unbatched request's own non-finite input must still surface as
    non-finite output, not be silently sanitized into a finite-but-wrong value.

    The sanitization added for #51108 only guards the masked-select paths that
    exist when `seq_idx` is given (HAS_SEQ_IDX); without it there is one
    sequence per batch row and no `0 * inf` path to guard against, so the fix
    must not apply there.
    """
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    torch.manual_seed(0)
    n_heads, d_head, d_state = 2, 4, 8
    seqlen = 30

    x = torch.ones(1, seqlen, n_heads, d_head, device=device)
    B = torch.ones(1, seqlen, 1, d_state, device=device)
    if target == "x":
        x[0, 2, 0, 1] = torch.inf
    else:
        B[0, 2, 0, 1] = torch.inf
    dt = torch.ones(1, seqlen, n_heads, device=device)
    A = torch.zeros(n_heads, device=device)
    C = torch.ones(1, seqlen, 1, d_state, device=device)

    out = torch.empty_like(x)
    mamba_chunk_scan_combined(x, dt, A, B, C, 16, out=out)

    assert not out.isfinite().all(), (
        "a lone request's own non-finite input must not be silently sanitized "
        "into finite-but-wrong output"
    )


@pytest.mark.parametrize("target", ["x", "dt"])
def test_mamba_chunk_scan_single_seq_with_seq_idx_nonfinite_input_stays_nonfinite(
    target,
):
    """BBuf review (PR 51342): `chunk_has_boundary` (set when a chunk's first and
    last seq_idx differ) skips both the dt_k ownership mask and the extra
    per-channel `tl.dot` ownership reduction for any chunk that does not mix
    sequences, falling back to the plain `cb *= dt_k` / `tl.dot(cb, x)` path. A
    single packed request -- `seq_idx` given (HAS_SEQ_IDX=True), but only one
    sequence, so every chunk has chunk_has_boundary=False -- must take that cheap
    path through every one of its multiple chunks and still land on the same
    finite/non-finite split as the unpacked (no seq_idx) reference (nan vs inf can
    differ with fp associativity), exercising the cheap path's correctness
    independently from the lone-request-no-seq_idx case above (which never enters
    HAS_SEQ_IDX code at all).
    """
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    chunk_size, lens = 16, [40]
    offender = (0, 2, target, torch.inf)
    results = _packed_vs_independent(lens, chunk_size, offender)
    packed_out, packed_state, alone_out, alone_state = results[0]

    assert not packed_out.isfinite().all(), (
        "the request's own non-finite input must surface as non-finite even on "
        "the cheap (no-boundary) path"
    )
    assert not packed_state.isfinite().all()
    torch.testing.assert_close(
        packed_out.isfinite(),
        alone_out.isfinite(),
        msg="finite/non-finite split on the cheap path must match the unpacked reference",
    )


@pytest.mark.parametrize("target", ["x", "B"])
@pytest.mark.parametrize(
    "chunk_size,lens",
    [(16, [40, 30]), (16, [16, 20, 20]), (128, [200, 100, 60])],
    ids=["two_seqs_carry", "three_seqs_chain", "chunk128_three_seqs"],
)
def test_mamba_chunk_scan_nonfinite_stays_with_its_request_across_chunks(
    chunk_size, lens, target
):
    """The first request carries a non-finite x or B at token 2 and spans several
    chunks. Every later request in the packed prefill must stay exact (output and
    final state), through chunk boundaries and through a chain of three requests.
    The offender's own last token must stay non-finite: its carried state must not
    be zeroed in later chunks, only kept out of the other requests' rows.
    """
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    n_heads, d_head, d_state = 2, 16, 16
    seqlen = sum(lens)

    x = torch.ones(1, seqlen, n_heads, d_head, device=device)
    B = torch.ones(1, seqlen, 1, d_state, device=device)
    if target == "x":
        x[0, 2, 0, 1] = torch.inf
    else:
        B[0, 2, 0, 1] = torch.inf
    dt = torch.ones(1, seqlen, n_heads, device=device)
    A = torch.zeros(n_heads, device=device)
    C = torch.ones(1, seqlen, 1, d_state, device=device)
    seq_idx = torch.repeat_interleave(
        torch.arange(len(lens), dtype=torch.int32, device=device),
        torch.tensor(lens, device=device),
    ).unsqueeze(0)
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device=device
    )

    out = torch.empty_like(x)
    states = mamba_chunk_scan_combined(
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        seq_idx=seq_idx,
        cu_seqlens=cu_seqlens,
        out=out,
        return_varlen_states=True,
    )

    assert not out[:, lens[0] - 1].isfinite().all(), (
        "the offending request's own carried state must stay visible in its last "
        "token, not be zeroed"
    )
    start = lens[0]
    for i, n in enumerate(lens[1:], start=1):
        expected = (
            d_state * torch.arange(1, n + 1, device=device, dtype=torch.float32)
        )[None, :, None, None].expand(1, n, n_heads, d_head)
        torch.testing.assert_close(out[:, start : start + n], expected)
        torch.testing.assert_close(states[i], torch.full_like(states[i], float(n)))
        start += n


def _packed_vs_independent(lens, chunk_size, offender, itype_softplus=False):
    """Run `lens` packed (seq_idx + cu_seqlens) and each request on its own.

    offender is None (all inputs finite) or (request, token, field, value): that one
    input element is set to `value`. Returns, per request, (packed output, packed
    final state, independent output, independent final state).
    """
    device = get_device()
    n_heads, d_head, d_state = 4, 16, 16
    gen = torch.Generator(device=device).manual_seed(0)
    total = sum(lens)
    rnd = lambda *shape: torch.randn(*shape, device=device, generator=gen)
    x = rnd(1, total, n_heads, d_head)
    dt = torch.rand(1, total, n_heads, device=device, generator=gen) * 0.1 + 0.01
    A = -(torch.rand(n_heads, device=device, generator=gen) + 0.5)
    B = rnd(1, total, 1, d_state) * 0.5
    C = rnd(1, total, 1, d_state) * 0.5
    starts = [0]
    for n in lens:
        starts.append(starts[-1] + n)
    if offender is not None:
        request, token, field, value = offender
        {"x": x, "dt": dt, "B": B, "C": C}[field][0, starts[request] + token, 0] = value

    seq_idx = torch.repeat_interleave(
        torch.arange(len(lens), dtype=torch.int32, device=device),
        torch.tensor(lens, device=device),
    ).unsqueeze(0)
    cu_seqlens = torch.tensor(starts, dtype=torch.int32, device=device)
    packed_out = torch.empty_like(x)
    packed_states = mamba_chunk_scan_combined(
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        seq_idx=seq_idx,
        cu_seqlens=cu_seqlens,
        out=packed_out,
        dt_softplus=itype_softplus,
        return_varlen_states=True,
    )
    results = []
    for i, n in enumerate(lens):
        sl = slice(starts[i], starts[i] + n)
        alone_out = torch.empty_like(x[:, sl])
        alone_state = mamba_chunk_scan_combined(
            x[:, sl],
            dt[:, sl],
            A,
            B[:, sl],
            C[:, sl],
            chunk_size,
            out=alone_out,
            dt_softplus=itype_softplus,
            return_final_states=True,
        )[0]
        results.append((packed_out[:, sl], packed_states[i], alone_out, alone_state))
    return results


# (request lengths, chunk size, offending request, offending token). In each layout a
# healthy request starts in the chunk where the offending request has its token, or
# in the next chunk: the cases where state or decay leaks across a request boundary.
_PACKED_NONFINITE_LAYOUTS = [
    ([5, 30], 16, 0, 2),
    ([40, 30], 16, 0, 39),
    ([7, 9, 20, 11], 16, 2, 19),
    ([100, 60, 90], 64, 1, 30),
    ([33, 70, 5], 32, 1, 69),
]


@pytest.mark.parametrize(
    "lens,chunk_size,bad_request,bad_token", _PACKED_NONFINITE_LAYOUTS
)
@pytest.mark.parametrize(
    "field,value,softplus",
    [
        ("none", 0.0, False),
        ("dt", torch.inf, False),
        ("dt", torch.inf, True),
        ("dt", torch.nan, False),
        ("dt", -torch.inf, False),
        ("C", torch.nan, False),
        ("x", torch.inf, False),
        ("B", torch.nan, False),
    ],
    ids=[
        "all_finite",
        "dt_inf",
        "dt_inf_softplus",
        "dt_nan",
        "dt_neginf",
        "C_nan",
        "x_inf",
        "B_nan",
    ],
)
def test_mamba_chunk_scan_nonfinite_input_does_not_reach_other_requests(
    lens, chunk_size, bad_request, bad_token, field, value, softplus
):
    """Every request other than the offending one must be finite and match its own
    independent run (fp32 inputs, 1e-3), however another request's input is broken.

    dt = nan and -inf are neutralised by the dt >= 0 clamp before the cumsum, so they
    pass without any special handling. dt = +inf survives the clamp and used to turn
    the cumsum of dt * A, and so the decay of every later token in its chunk,
    non-finite for the requests packed after it.
    """
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    offender = None if field == "none" else (bad_request, bad_token, field, value)
    results = _packed_vs_independent(lens, chunk_size, offender, softplus)
    for i, (packed_out, packed_state, alone_out, alone_state) in enumerate(results):
        if offender is not None and i == bad_request:
            continue
        assert packed_out.isfinite().all(), f"request {i} output is not finite"
        assert packed_state.isfinite().all(), f"request {i} state is not finite"
        torch.testing.assert_close(packed_out, alone_out, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(packed_state, alone_state, rtol=1e-3, atol=1e-3)


def test_mamba_chunk_scan_offender_x_matches_its_own_standalone_run():
    """BBuf review (pullrequestreview-6005666966, line 524): with lengths [5, 30]
    and an infinite x at token 2 of request 0, the old blanket x sanitize
    (`x = tl.where((x - x) == 0.0, x, 0.0)`) replaced every non-finite x in a
    boundary chunk, including request 0's own, so request 0's token 4 came out
    finite even though its own carried state is non-finite. The classification
    (nan / +inf / -inf / finite) of a packed request's own output must match
    its unpacked reference, not just stay isolated from other requests.
    """
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    lens, chunk_size = [5, 30], 16
    offender = (0, 2, "x", torch.inf)
    results = _packed_vs_independent(lens, chunk_size, offender)
    packed_out, _packed_state, alone_out, _alone_state = results[0]

    def classify(t):
        return torch.isnan(t), torch.isposinf(t), torch.isneginf(t)

    # Compare from the offending token on. Tokens before it are causally
    # independent of it, but the unpacked kernel itself turns them non-finite
    # when they share a chunk with the offender (0 * inf through tl.dot with the
    # causal-masked cb), and that depends on where chunk boundaries fall, which
    # differs between packed and standalone runs. The packed run keeps them
    # finite; see test_mamba_chunk_scan_future_nonfinite_does_not_reach_earlier_token.
    first = offender[1]
    for packed_flag, alone_flag in zip(
        classify(packed_out[:, first:]), classify(alone_out[:, first:])
    ):
        assert torch.equal(packed_flag, alone_flag), (
            "request 0's own non-finite classification diverged from its standalone run"
        )
    # The healthy request must still be finite and match its own reference.
    healthy_out, healthy_state, healthy_alone_out, healthy_alone_state = results[1]
    assert healthy_out.isfinite().all()
    assert healthy_state.isfinite().all()
    torch.testing.assert_close(healthy_out, healthy_alone_out, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(healthy_state, healthy_alone_state, rtol=1e-3, atol=1e-3)


def test_mamba_chunk_scan_offender_dt_underflowed_cb_matches_standalone():
    """BBuf review (pullrequestreview-6005666966, line 505): with A = -1, an
    infinite first dt, and 128 subsequent unit-step decays in one chunk, cb
    underflows to exact 0 by the end of the run (exp(-128) rounds to 0 in
    fp32). The old `cb = tl.where(cb != 0.0, cb * dt_k, cb)` treated that
    underflowed-but-same-sequence 0 the same as a cross-sequence 0 and skipped
    the multiply, so the offending request's own infinite dt got silently
    dropped and its last token came out finite instead of nan. A healthy
    request packed right after it must stay exact.
    """
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    n_heads, d_head, d_state = 1, 8, 8
    chunk_size = 256
    offender_len, healthy_len = 129, 20
    lens = [offender_len, healthy_len]
    total = sum(lens)

    gen = torch.Generator(device=device).manual_seed(1)
    x = torch.randn(1, total, n_heads, d_head, device=device, generator=gen)
    dt = torch.ones(1, total, n_heads, device=device)
    dt[0, 0, 0] = torch.inf
    A = torch.full((n_heads,), -1.0, device=device)
    B = torch.randn(1, total, 1, d_state, device=device, generator=gen) * 0.5
    C = torch.randn(1, total, 1, d_state, device=device, generator=gen) * 0.5

    assert float(torch.exp(torch.tensor(-128.0, dtype=torch.float32))) == 0.0, (
        "this reproduction depends on exp(-128) underflowing to exact 0 in fp32"
    )

    seq_idx = torch.repeat_interleave(
        torch.arange(len(lens), dtype=torch.int32, device=device),
        torch.tensor(lens, device=device),
    ).unsqueeze(0)
    cu_seqlens = torch.tensor(
        [0, offender_len, offender_len + healthy_len], dtype=torch.int32, device=device
    )
    packed_out = torch.empty_like(x)
    packed_states = mamba_chunk_scan_combined(
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        seq_idx=seq_idx,
        cu_seqlens=cu_seqlens,
        out=packed_out,
        return_varlen_states=True,
    )

    def run_alone(start, n):
        xs, dts, Bs, Cs = (
            x[:, start : start + n],
            dt[:, start : start + n],
            B[:, start : start + n],
            C[:, start : start + n],
        )
        out = torch.empty_like(xs)
        state = mamba_chunk_scan_combined(
            xs, dts, A, Bs, Cs, chunk_size, out=out, return_final_states=True
        )[0]
        return out, state

    alone_off_out, _alone_off_state = run_alone(0, offender_len)
    alone_healthy_out, alone_healthy_state = run_alone(offender_len, healthy_len)

    packed_off_last = packed_out[0, offender_len - 1]
    assert torch.isnan(packed_off_last).all(), "offender's last token should be nan"
    assert torch.equal(
        torch.isnan(packed_off_last), torch.isnan(alone_off_out[0, -1])
    ), "offender's own non-finite classification diverged from its standalone run"

    healthy_out = packed_out[:, offender_len:]
    assert healthy_out.isfinite().all()
    assert packed_states[1].isfinite().all()
    torch.testing.assert_close(healthy_out, alone_healthy_out, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        packed_states[1], alone_healthy_state, rtol=1e-3, atol=1e-3
    )


def test_mamba_chunk_scan_isolates_nonfinite_channel_from_other_request():
    """BBuf review (PR 51342): two fresh requests (no carried/init state) packed
    into one chunk can each carry a non-finite value in a DIFFERENT channel of
    the same head. The old select (`own_has_nonfinite[:, None]`) was a per-row
    flag broadcast across every channel, so once a row's own sequence owned a
    non-finite value in ANY channel, `dot_raw` was picked for ALL of that row's
    channels -- including ones where the row's own data was finite but another
    packed request's `0 * nan` leaked in. Each request's output must match its
    standalone run exactly in every channel it does not itself corrupt, and its
    own non-finite channel must still surface as non-finite, matching standalone.
    """
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    n_heads, d_head, d_state = 1, 8, 8
    len_a, len_b, chunk_size = 4, 4, 16  # both fresh requests share one tile
    total = len_a + len_b

    gen = torch.Generator(device=device).manual_seed(7)
    x = torch.randn(1, total, n_heads, d_head, device=device, generator=gen)
    dt = torch.rand(1, total, n_heads, device=device, generator=gen) * 0.1 + 0.01
    A = -(torch.rand(n_heads, device=device, generator=gen) + 0.5)
    B = torch.randn(1, total, 1, d_state, device=device, generator=gen) * 0.5
    C = torch.randn(1, total, 1, d_state, device=device, generator=gen) * 0.5

    chan_a, chan_b = 1, 5  # different channels of the same (only) head
    x[0, 1, 0, chan_a] = torch.nan  # request A's own non-finite channel
    x[0, len_a + 1, 0, chan_b] = torch.inf  # request B's own non-finite channel

    seq_idx = torch.repeat_interleave(
        torch.arange(2, dtype=torch.int32, device=device),
        torch.tensor([len_a, len_b], device=device),
    ).unsqueeze(0)
    cu_seqlens = torch.tensor([0, len_a, total], dtype=torch.int32, device=device)

    packed_out = torch.empty_like(x)
    mamba_chunk_scan_combined(
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        seq_idx=seq_idx,
        cu_seqlens=cu_seqlens,
        out=packed_out,
        return_varlen_states=True,
    )

    def run_alone(start, n):
        sl = slice(start, start + n)
        alone_out = torch.empty_like(x[:, sl])
        mamba_chunk_scan_combined(
            x[:, sl], dt[:, sl], A, B[:, sl], C[:, sl], chunk_size, out=alone_out
        )
        return alone_out

    alone_a = run_alone(0, len_a)
    alone_b = run_alone(len_a, len_b)

    other_chans_a = [c for c in range(d_head) if c != chan_a]
    torch.testing.assert_close(
        packed_out[:, :len_a, :, other_chans_a],
        alone_a[:, :, :, other_chans_a],
        rtol=1e-3,
        atol=1e-3,
        msg="request A's channels untouched by its own nan must match its standalone run",
    )
    assert not packed_out[:, :len_a, :, chan_a].isfinite().all(), (
        "request A's own non-finite channel must still surface as non-finite"
    )

    other_chans_b = [c for c in range(d_head) if c != chan_b]
    torch.testing.assert_close(
        packed_out[:, len_a:, :, other_chans_b],
        alone_b[:, :, :, other_chans_b],
        rtol=1e-3,
        atol=1e-3,
        msg="request B's channels untouched by its own inf must match its standalone run",
    )
    assert not packed_out[:, len_a:, :, chan_b].isfinite().all(), (
        "request B's own non-finite channel must still surface as non-finite"
    )


def test_mamba_chunk_scan_future_nonfinite_does_not_reach_earlier_token():
    """BBuf review (PR 51342): lengths [1, 257, 1] with chunk_size 256 put the
    middle request's tokens 255 and 256 in the same physical chunk (global
    positions 256 and 257) alongside a sequence boundary. A non-finite x at
    token 256 is a FUTURE token for token 255: it is already zeroed in cb by the
    causal mask, but a non-causal ownership flag still counted it and picked
    `dot_raw` for token 255, where 0 * nan made a token that is finite when run
    alone non-finite only when packed. Token 255 must match its standalone run;
    token 256 itself must still surface as non-finite.
    """
    device = get_device()
    if device not in ["cuda", "xpu"]:
        pytest.skip("Test only supports CUDA and XPU devices")

    n_heads, d_head, d_state, chunk_size = 1, 8, 8, 256
    lens = [1, 257, 1]
    total = sum(lens)
    mid_start = lens[0]

    gen = torch.Generator(device=device).manual_seed(11)
    x = torch.randn(1, total, n_heads, d_head, device=device, generator=gen)
    dt = torch.rand(1, total, n_heads, device=device, generator=gen) * 0.1 + 0.01
    A = -(torch.rand(n_heads, device=device, generator=gen) + 0.5)
    B = torch.randn(1, total, 1, d_state, device=device, generator=gen) * 0.5
    C = torch.randn(1, total, 1, d_state, device=device, generator=gen) * 0.5
    x[0, mid_start + 256, 0, 3] = torch.nan  # middle request's token 256

    seq_idx = torch.repeat_interleave(
        torch.arange(len(lens), dtype=torch.int32, device=device),
        torch.tensor(lens, device=device),
    ).unsqueeze(0)
    cu_seqlens = torch.tensor(
        [0, lens[0], lens[0] + lens[1], total], dtype=torch.int32, device=device
    )

    packed_out = torch.empty_like(x)
    mamba_chunk_scan_combined(
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        seq_idx=seq_idx,
        cu_seqlens=cu_seqlens,
        out=packed_out,
        return_varlen_states=True,
    )

    sl = slice(mid_start, mid_start + lens[1])
    alone_out = torch.empty_like(x[:, sl])
    mamba_chunk_scan_combined(
        x[:, sl], dt[:, sl], A, B[:, sl], C[:, sl], chunk_size, out=alone_out
    )

    assert alone_out[0, 255].isfinite().all(), "premise: token 255 finite alone"
    assert packed_out[0, mid_start + 255].isfinite().all(), (
        "future nan at token 256 leaked into token 255 only when packed"
    )
    torch.testing.assert_close(
        packed_out[0, mid_start + 255],
        alone_out[0, 255],
        rtol=1e-3,
        atol=1e-3,
    )
    assert not packed_out[0, mid_start + 256].isfinite().all(), (
        "the offending token itself must still surface as non-finite"
    )
    assert packed_out[0, mid_start + lens[1]].isfinite().all(), (
        "the third request must stay finite"
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
