# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_npu_ci,
)

register_cuda_ci(est_time=9, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=34, suite="base-b-test-1-gpu-small-amd")
register_npu_ci(est_time=180, suite="full-test-1-npu-a3", nightly=True)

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


@pytest.mark.parametrize(
    "lengths,dstate",
    [((2,), 128), ((2, 3), 128), ((128, 2), 128), ((130,), 128), ((2, 3), 256)],
)
def test_cached_chunk_scan_matches_recurrence(lengths, dstate):
    """Cached multi-token chunk scans must compile and match recurrence on CUDA/XPU/NPU."""
    device = get_device()
    if device not in ("cuda", "xpu", "npu"):
        pytest.skip("requires an accelerator")
    generator = torch.Generator().manual_seed(419)
    heads, groups, hdim, chunk_size = 4, 2, 80, 128
    total = sum(lengths)
    x = torch.randn(1, total, heads, hdim, generator=generator).bfloat16()
    b = torch.randn(1, total, groups, dstate, generator=generator).bfloat16()
    c = torch.randn(1, total, groups, dstate, generator=generator).bfloat16()
    dt = torch.rand(1, total, heads, generator=generator) * 0.05 + 0.01
    a = -torch.rand(heads, generator=generator) - 0.5
    initial = torch.randn(len(lengths), heads, hdim, dstate, generator=generator)
    seq_idx = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    cu_seqlens = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0).to(device)
    chunk_indices, chunk_offsets = (
        Mamba2Metadata._query_start_loc_to_chunk_indices_offsets(
            cu_seqlens, chunk_size, total
        )
    )
    expected = torch.empty_like(x, dtype=torch.float32)
    expected_states = initial.clone()
    for pos, seq in enumerate(seq_idx.tolist()):
        step_dt = dt[0, pos, :, None, None]
        step_b = b[0, pos].float().repeat_interleave(heads // groups, dim=0)
        step_c = c[0, pos].float().repeat_interleave(heads // groups, dim=0)
        expected_states[seq] = (
            torch.exp(step_dt * a[:, None, None]) * expected_states[seq]
            + step_dt * x[0, pos].float()[:, :, None] * step_b[:, None, :]
        )
        expected[0, pos] = (expected_states[seq] * step_c[:, None, :]).sum(-1)

    out = torch.empty_like(x, device=device)
    states = mamba_chunk_scan_combined(
        x.to(device),
        dt.to(device),
        a.to(device),
        b.to(device),
        c.to(device),
        chunk_size,
        initial_states=initial.to(device),
        seq_idx=seq_idx.to(device=device, dtype=torch.int32).unsqueeze(0),
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        cu_seqlens=cu_seqlens,
        out=out,
        return_varlen_states=True,
    )
    observed = out.cpu().float()
    observed_states = states.cpu().float()
    torch.testing.assert_close(observed, expected, atol=0.25, rtol=0.02)
    torch.testing.assert_close(observed_states, expected_states, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("use_initial_states", [False, True])
def test_transposed_unaligned_x_with_track_states(use_initial_states):
    """Seqlen-contiguous transposed x (from causal_conv1d_fn().transpose(0, 1))
    with an unaligned total token count must work with prefix-cache track states
    on NPU without MTE alignment faults or UB overflow.
    """
    device = get_device()
    if device not in ("cuda", "xpu", "npu"):
        pytest.skip("requires an accelerator")
    generator = torch.Generator().manual_seed(701)
    lengths = (99, 209, 209)  # total=517 (not a multiple of 16)
    total = sum(lengths)
    heads, groups, hdim, dstate, chunk_size = 16, 2, 80, 128, 128
    # Mirror causal_conv1d_fn().transpose(0, 1) stride layout: (total, 1, hdim*total, total)
    x_raw = torch.randn(heads * hdim, total, generator=generator).bfloat16().to(device)
    x_transposed = x_raw.transpose(0, 1).view(1, total, heads, hdim)
    x_contig = x_transposed.contiguous()
    b = torch.randn(1, total, groups, dstate, generator=generator).bfloat16().to(device)
    c = torch.randn(1, total, groups, dstate, generator=generator).bfloat16().to(device)
    dt = (
        (torch.rand(1, total, heads, generator=generator) * 0.05 + 0.01)
        .bfloat16()
        .to(device)
    )
    a = (-torch.rand(heads, generator=generator) - 0.5).to(device)
    initial = (
        torch.randn(len(lengths), heads, hdim, dstate, generator=generator).to(device)
        if use_initial_states
        else None
    )
    seq_idx = (
        torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
        .to(device=device, dtype=torch.int32)
        .unsqueeze(0)
    )
    cu_seqlens = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0).to(device)
    chunk_indices, chunk_offsets = (
        Mamba2Metadata._query_start_loc_to_chunk_indices_offsets(
            cu_seqlens, chunk_size, total
        )
    )
    # Track unaligned seqs 1 & 2 at 128-token checkpoints (99+128=227, 308+128=436)
    track_seq_idx = torch.tensor([1, 2], dtype=torch.int64, device=device)
    track_end_locs = torch.tensor(
        [99 + 128, 308 + 128], dtype=torch.int64, device=device
    )

    out_t = torch.empty_like(x_contig)
    _, varlen_t, track_t = mamba_chunk_scan_combined(
        x_transposed,
        dt,
        a,
        b,
        c,
        chunk_size,
        initial_states=initial,
        seq_idx=seq_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        cu_seqlens=cu_seqlens,
        return_varlen_states=True,
        return_final_states=False,
        return_track_states=True,
        track_seq_idx=track_seq_idx,
        track_end_locs=track_end_locs,
        out=out_t,
        state_dtype=torch.float32,
    )
    out_c = torch.empty_like(x_contig)
    _, varlen_c, track_c = mamba_chunk_scan_combined(
        x_contig,
        dt,
        a,
        b,
        c,
        chunk_size,
        initial_states=initial,
        seq_idx=seq_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        cu_seqlens=cu_seqlens,
        return_varlen_states=True,
        return_final_states=False,
        return_track_states=True,
        track_seq_idx=track_seq_idx,
        track_end_locs=track_end_locs,
        out=out_c,
        state_dtype=torch.float32,
    )
    torch.testing.assert_close(
        out_t.cpu().float(), out_c.cpu().float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(
        varlen_t.cpu().float(), varlen_c.cpu().float(), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        track_t.cpu().float(), track_c.cpu().float(), atol=1e-3, rtol=1e-3
    )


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


@pytest.mark.parametrize("chunk_size", [128, 256])
def test_mamba_chunk_scan_strong_decay(chunk_size):
    """Strong decay must not erase later small steps in the same chunk, including
    those of the next sequence in the batch."""
    if get_device() != "cuda":
        pytest.skip("Test only supports CUDA devices")
    torch.manual_seed(0)
    n_heads, d_head = 4, 16
    seqlens = (100, 156)
    total = sum(seqlens)
    device = "cuda"

    A = -torch.full((n_heads,), 1e5, device=device)
    # decay per step is dt * A: -0.02 for weak steps, -6e5 for strong ones
    dt = torch.full((total, n_heads), 2e-7, device=device)
    dt[:64] = 6.0
    X = torch.randn(total, n_heads, d_head, device=device)
    B = torch.randn(total, n_heads, d_head, device=device)
    C = torch.randn(total, n_heads, d_head, device=device) / d_head**0.5

    # step-by-step reference in float64
    ref = torch.empty(total, n_heads, d_head, dtype=torch.float64, device=device)
    decay = torch.exp(dt.double() * A.double())
    start = 0
    for length in seqlens:
        state = torch.zeros(n_heads, d_head, d_head, dtype=torch.float64, device=device)
        for t in range(start, start + length):
            state *= decay[t, :, None, None]
            state += (dt[t, :, None] * X[t]).double()[:, :, None] * B[t, :, None, :]
            ref[t] = torch.einsum("hpn,hn->hp", state, C[t].double())
        start += length

    cu_seqlens = torch.tensor([0, seqlens[0], total], dtype=torch.int32, device=device)
    Y = torch.empty_like(X)
    chunk_indices, chunk_offsets = (
        Mamba2Metadata._query_start_loc_to_chunk_indices_offsets(
            cu_seqlens, chunk_size, cu_seqlens[-1]
        )
    )
    seq_idx = torch.repeat_interleave(
        torch.arange(len(seqlens), dtype=torch.int32, device=device),
        torch.tensor(seqlens, device=device),
    )
    mamba_chunk_scan_combined(
        X.unsqueeze(0),
        dt.unsqueeze(0),
        A,
        B.unsqueeze(0),
        C.unsqueeze(0),
        chunk_size,
        D=None,
        cu_seqlens=cu_seqlens,
        seq_idx=seq_idx.unsqueeze(0),
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        out=Y.unsqueeze(0),
    )

    start = 0
    for length in seqlens:
        expected = ref[start : start + length]
        error = (Y[start : start + length].double() - expected).norm()
        assert error / expected.norm() < 1e-2
        start += length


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


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
