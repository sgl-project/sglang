"""Chain top-p verify sampling (--speculative-use-chain-top-p-sampling) in the EAGLE verify.

The coin key replaces the rank-0 broadcast: every rank of an attention-TP group must
derive the same key, in separate processes, while attention-DP groups, DP replicas and
workers must not share one, or their requests would draw coupled tokens. In
``eagle_sample`` the flag routes only a sampled top-k 1 chain batch to the kernel; any
other batch, and every batch with the flag off, keeps the reference sampler; a forced
acceptance length drawn on the host keeps the reference outputs."""

import os
import subprocess
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.sampling import verify_topp_chain
from sglang.kernels.selector import select_kernel
from sglang.kernels.spec import PlatformInfo
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import chain_topp_sampling, eagle_utils, spec_utils
from sglang.srt.speculative.chain_topp_sampling import stream_key, worker_tag
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
register_cuda_ci(est_time=60, stage="base-b", runner_config="4-gpu-b200")

_BASE = dict(seed=810067124, dp_rank=None, attn_dp_rank=0, worker_tag="port:17501")


def test_multi_node_worker_shares_one_tag():
    """The nodes of a multi-node worker share dist_init_addr but each has its own
    nccl_port; a tag that read the port would split one TP group's draws."""
    tag = worker_tag(dist_init_addr="10.0.0.1:8300", nccl_port=17503)
    assert tag == worker_tag(dist_init_addr="10.0.0.1:8300", nccl_port=17504)
    assert tag != worker_tag(dist_init_addr="10.0.0.2:8300", nccl_port=17503)
    # Single-node workers side by side differ only by nccl_port.
    assert worker_tag(dist_init_addr=None, nccl_port=17501) != worker_tag(
        dist_init_addr=None, nccl_port=17502
    )


def test_key_is_equal_across_processes():
    """TP ranks are separate processes; a key built on the salted hash() differs."""
    code = (
        "from sglang.srt.speculative.chain_topp_sampling import stream_key; "
        f"print(stream_key(**{_BASE!r}))"
    )
    keys = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for hash_seed in ("1", "2")
    }
    assert keys == {str(stream_key(**_BASE))}


def test_key_separates_dp_groups_and_workers():
    """Every input reaches the key: dropping one would give two attention-DP groups,
    DP replicas or workers the same coins."""
    variants = [
        _BASE,
        {**_BASE, "seed": 505792843},
        {**_BASE, "dp_rank": 0},
        {**_BASE, "dp_rank": 1},
        {**_BASE, "attn_dp_rank": 1},
        {**_BASE, "worker_tag": "port:17502"},
    ]
    keys = [stream_key(**variant) for variant in variants]
    assert len(set(keys)) == len(keys)
    assert all(0 <= key < 1 << 63 for key in keys)


@pytest.mark.parametrize(
    "arch, supported",
    [((8, 0), False), ((8, 9), False), ((9, 0), True), ((10, 0), True)],
)
def test_kernel_needs_sm90(arch, supported):
    """The capability platform_supported() checks: the kernel uses thread-block
    clusters, so an SM80/SM89 GPU must keep the reference sampler."""
    platform = PlatformInfo(
        device_type="cuda", cuda_arch_major=arch[0], cuda_arch_minor=arch[1]
    )
    spec = select_kernel("sampling.verify_topp_chain")
    assert spec.is_available(platform) is supported


_KEY = stream_key(**_BASE)
_BS, _WIDTH, _VOCAB = 4, 6, 4096


class _ReferenceSampled(Exception):
    pass


def _verify_case(*, need_top_k=False, seed=53):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    info = SimpleNamespace(
        facts=SamplingFacts(need_top_k=need_top_k, need_top_p=True),
        top_ks=torch.full((_BS,), 20, device="cuda", dtype=torch.int32),
        top_ps=torch.full((_BS,), 0.95, device="cuda"),
        min_ps=None,
        temperatures=torch.ones((_BS, 1), device="cuda"),
        sampling_seeds=None,
        penalties=None,
        logit_bias=None,
    )
    nxt = torch.arange(1, _WIDTH + 1, device="cuda").repeat(_BS, 1)
    nxt[:, -1] = -1
    verify_input = SimpleNamespace(
        draft_token_num=_WIDTH,
        max_tree_depth=_WIDTH,
        tree_topk=1,
        draft_token=torch.full((_BS * _WIDTH,), 3, device="cuda", dtype=torch.int64),
        retrieve_index=torch.arange(_BS * _WIDTH, device="cuda").view(_BS, _WIDTH),
        retrieve_next_token=nxt,
        retrieve_next_sibling=torch.full((_BS, _WIDTH), -1, device="cuda"),
        draft_probs=None,
    )
    batch = SimpleNamespace(
        device="cuda",
        seq_lens=torch.full((_BS,), 9, device="cuda"),
        sampling_info=info,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )
    # Token 3, every draft, holds ~0.77 of each row, so most rows accept some drafts.
    logits = torch.randn(_BS * _WIDTH, _VOCAB, device="cuda", generator=gen)
    logits[:, 3] += 10.0
    return verify_input, batch, logits


def _run(verify_input, batch, logits, *, flag, simulate=False, sim_seed=0):
    single_rank = SimpleNamespace(world_size=1)
    with ExitStack() as stack:
        override = get_context().override_server_args(
            tp_size=1,
            enable_deterministic_inference=True,
            speculative_use_chain_top_p_sampling=flag,
        )
        override.install()
        stack.callback(override.restore)
        stack.enter_context(
            get_parallel().override(tp_group=single_rank, attn_tp_group=single_rank)
        )
        stack.enter_context(get_flags().dp.override(enabled=False))
        stack.enter_context(patch.object(chain_topp_sampling, "_key", lambda: _KEY))
        if simulate:
            stack.enter_context(patch.object(spec_utils, "SIMULATE_ACC_LEN", 3.0))
            stack.enter_context(
                patch.object(spec_utils, "SIMULATE_ACC_TOKEN_MODE", "real-draft-token")
            )
        logits = logits.clone()
        return eagle_utils.eagle_sample(
            verify_input,
            batch,
            SimpleNamespace(next_token_logits=logits, next_token_logits_layout=None),
            logits,
            batch.sampling_info,
            watermark=False,
            simulated_acc_len_rng=torch.Generator().manual_seed(sim_seed),
        )


_needs_clusters = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="the chain top-p kernel needs SM90 or newer",
)


@_needs_clusters
def test_flag_routes_only_sampled_chains_to_the_kernel():
    """Flag on: a sampled chain batch never reaches the reference sampler, and its
    outputs are chain_accept over the kernel's samples. Flag off, a top-k batch, or a
    GPU below SM90 keeps the reference sampler."""
    from sglang.kernels.ops.sampling.verify_topp_chain import (
        existing_state,
        new_state,
        verify_topp_chain_sample,
    )
    from sglang.kernels.ops.speculative.eagle import chain_accept

    def reference(**_):
        raise _ReferenceSampled

    verify_input, batch, logits = _verify_case()
    with patch.object(eagle_utils, "tree_speculative_sampling_target_only", reference):
        for flag, need_top_k in [(False, False), (True, True)]:
            case = _verify_case(need_top_k=need_top_k)
            with pytest.raises(_ReferenceSampled):
                _run(*case, flag=flag)
        # A GPU below SM90 (no thread-block clusters) keeps the reference sampler.
        with patch.object(verify_topp_chain, "platform_supported", lambda: False):
            with pytest.raises(_ReferenceSampled):
                _run(*_verify_case(), flag=True)

        state = existing_state(torch.device("cuda"))
        snapshot = new_state(torch.device("cuda"))
        if state is not None:
            snapshot.copy_(state)
        predict, accept_lens, accept_index = _run(
            verify_input, batch, logits, flag=True
        )

    tokens, _ = verify_topp_chain_sample(
        logits,
        batch.sampling_info.temperatures,
        batch.sampling_info.top_ps,
        _WIDTH,
        _KEY,
        want_argmax=False,
        state=snapshot,
    )
    want_predict = torch.empty_like(predict)
    want_index = torch.empty_like(accept_index)
    want_lens, want_index = chain_accept(
        predict=want_predict,
        accept_index=want_index,
        num_correct_drafts=torch.empty_like(accept_lens),
        candidates=verify_input.draft_token.view(_BS, _WIDTH),
        retrieve_index=verify_input.retrieve_index,
        retrieve_next_token=verify_input.retrieve_next_token,
        retrieve_next_sibling=verify_input.retrieve_next_sibling,
        target_predict=tokens.view(_BS, _WIDTH),
        bonus_target=tokens.view(_BS, _WIDTH),
        simulated_acc_len=None,
        real_draft_tokens=False,
        verify=True,
        finish=True,
    )
    assert torch.equal(accept_lens, want_lens)
    assert torch.equal(accept_index, want_index)
    assert torch.equal(predict, want_predict)
    # Some rows accept drafts, so the comparison covers the walk.
    assert (accept_lens > 1).any()


@_needs_clusters
def test_host_forced_acceptance_keeps_reference_outputs():
    """SGLANG_SIMULATE_ACC_LEN drawn on the host with real draft tokens: the flag
    changes nothing the verify returns for the accepted positions (forced length, the
    drafts, the target-argmax bonus), given the same length stream."""
    verify_input, batch, logits = _verify_case(seed=59)
    outputs = [
        _run(verify_input, batch, logits, flag=flag, simulate=True, sim_seed=7)
        for flag in (False, True)
    ]
    (ref_predict, ref_lens, ref_index), (predict, lens, index) = outputs
    assert torch.equal(lens, ref_lens)
    assert torch.equal(index, ref_index)
    taken = index[index >= 0].long()
    assert torch.equal(predict[taken], ref_predict[taken])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
