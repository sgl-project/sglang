"""Native Nemotron-H regression for Ascend Mamba2 dispatch and state layout."""

import math

import pytest
import torch
from safetensors.torch import load_file

import sglang
from sglang.srt.configs.nemotron_h import NemotronHConfig
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=300, suite="full-test-1-npu-a3", nightly=True)


def _engine(tmp_path, *, disable_radix_cache=True, **options):
    config = NemotronHConfig(
        architectures=["NemotronHForCausalLM"],
        layers_block_type=["mamba", "attention", "mlp"],
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        mamba_chunk_size=128,
        mamba_num_heads=8,
        mamba_n_groups=1,
        n_groups=1,
        mamba_head_dim=64,
    )
    config.save_pretrained(tmp_path)
    return sglang.Engine(
        model_path=str(tmp_path),
        skip_tokenizer_init=True,
        load_format="dummy",
        dtype="bfloat16",
        attention_backend="ascend",
        context_length=512,
        mem_fraction_static=0.25,
        disable_radix_cache=disable_radix_cache,
        disable_overlap_schedule=True,
        chunked_prefill_size=-1,
        random_seed=419,
        **options,
    )


@pytest.mark.parametrize("disable_cuda_graph", [True, False], ids=["eager", "graph"])
def test_native_mamba2_prefill_and_decode(tmp_path, disable_cuda_graph):
    engine = _engine(
        tmp_path,
        max_running_requests=1,
        max_total_tokens=512,
        disable_cuda_graph=disable_cuda_graph,
        cuda_graph_max_bs_decode=1,
    )
    try:
        state = engine.get_server_info()["internal_states"][0]
        assert state["decode_cuda_graph_bs"] == ([] if disable_cuda_graph else [1])
        input_ids = [80, 444, 55, 187]
        response = engine.generate(
            input_ids=input_ids,
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": 4,
                "ignore_eos": True,
            },
            return_logprob=True,
        )
        assert len(response["output_ids"]) == 4
        assert response["meta_info"]["prompt_tokens"] == len(input_ids)
        logprobs = response["meta_info"]["output_token_logprobs"]
        assert len(logprobs) == 4
        assert all(math.isfinite(row[0]) for row in logprobs)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("checkpoints", [False, True], ids=["private", "checkpoints"])
def test_streaming_mamba_matches_full_prefill(tmp_path, checkpoints):
    """A page rewind must restore a matching Mamba state or rematch the prefix."""
    options = (
        dict(mamba_radix_cache_strategy="extra_buffer", mamba_track_interval=128)
        if checkpoints
        else {}
    )
    engine = _engine(
        tmp_path,
        page_size=128,
        max_running_requests=2,
        max_total_tokens=4096,
        disable_cuda_graph=True,
        enable_streaming_session=True,
        disable_radix_cache=not checkpoints,
        **options,
    )
    try:
        # Performance dummy weights suppress the recurrent contribution. Use
        # nontrivial deterministic weights so stale state changes the logits.
        exported = tmp_path / "exported"
        exported.mkdir()
        engine.save_sharded_model(path=str(exported), pattern=None, max_size=None)
        weights = {}
        for shard in exported.glob("*.safetensors"):
            weights.update(load_file(str(shard)))
        assert weights
        for name, value in weights.items():
            if name.endswith(".A"):
                value.fill_(-0.2)
            elif name.endswith(".dt_bias"):
                value.fill_(-2.0)
            elif name.endswith(".D") or ("norm" in name and name.endswith("weight")):
                value.fill_(1.0)
            elif name.endswith("bias"):
                value.zero_()
            else:
                value.mul_(100.0)
        assert engine.begin_weight_update()[0]
        try:
            result = engine.update_weights_from_tensor(
                list(weights.items()), load_format="direct"
            )
            assert result[0], result
        finally:
            assert engine.end_weight_update()[0]

        # With tracking disabled an unaligned turn must rematch from scratch.
        cases = (
            (127, 1, [[]]),
            (128, 1, [[18]]),
            (129, 1, [[], [18, 21]]),
            (128, 2, [[]]),
            (127, 2, [[]]),
            (383, 2, [[]]),
            # Restore S128 repeatedly, replace it with S256, then reuse S256.
            (200, 1, [[], [], list(range(52)), [], [], [], []]),
            (257, 1, [[]]),
        )
        for n, (start, generated, suffixes) in enumerate(cases):
            prompt = [(i * 37 + 11 + n * 13) % 1024 for i in range(start)]
            salt = f"turn-{n}"
            sid = engine.open_session(capacity_of_str_len=512, streaming=True)
            sampling = dict(temperature=0.0, max_new_tokens=generated, ignore_eos=True)
            first = engine.generate(
                input_ids=prompt,
                sampling_params=sampling,
                session_params={"id": sid},
                cache_salt=salt,
            )
            sampling = dict(temperature=0.0, max_new_tokens=1, ignore_eos=True)
            history = prompt + first["output_ids"]
            for step, suffix in enumerate(suffixes):
                consumed = len(history) - 1  # The final sample is still pending.
                expected = (
                    consumed - consumed % 128
                    if checkpoints
                    else (consumed if consumed % 128 == 0 else 0)
                )
                actual = engine.generate(
                    input_ids=suffix,
                    sampling_params=sampling,
                    session_params={"id": sid},
                    cache_salt=salt,
                    return_logprob=True,
                    top_logprobs_num=1024,
                )
                history.extend(suffix)
                reference = engine.generate(
                    input_ids=history,
                    cache_salt=f"reference-{n}-{step}",
                    sampling_params=sampling,
                    return_logprob=True,
                    top_logprobs_num=1024,
                )
                assert reference["meta_info"]["cached_tokens"] == 0
                assert actual["meta_info"]["cached_tokens"] == expected, (
                    start,
                    generated,
                    consumed,
                )
                history.extend(actual["output_ids"])
                assert actual["output_ids"] == reference["output_ids"]
                actual_scores, reference_scores = [
                    torch.tensor(
                        [
                            row[0]
                            for row in sorted(
                                response["meta_info"]["output_top_logprobs"][0],
                                key=lambda row: row[1],
                            )
                        ]
                    )
                    for response in (actual, reference)
                ]
                torch.testing.assert_close(
                    actual_scores, reference_scores, atol=0.02, rtol=0.002
                )
            engine.close_session(sid)
    finally:
        engine.shutdown()


def test_triton_convolution_updates_only_the_selected_ascend_slot():
    from sglang.srt.layers.attention.mamba import mamba

    torch.npu.set_device(0)
    rng = torch.Generator().manual_seed(419)
    inputs = torch.randn(130, 768, generator=rng, dtype=torch.bfloat16)
    weights = torch.randn(768, 4, generator=rng, dtype=torch.bfloat16)
    pool = torch.randn(3, 3, 768, generator=rng, dtype=torch.bfloat16)
    storage = pool.npu()
    state = mamba.mamba2_conv_state_view(storage)
    slot = torch.tensor([1], dtype=torch.int32, device="npu")

    # A fresh prompt ignores the old slot contents, then decode reads its tail.
    prompt = mamba.causal_conv1d_fn_triton(
        inputs[:-1].npu().T,
        weights.npu(),
        None,
        conv_states=state,
        query_start_loc=torch.tensor([0, 129], dtype=torch.int32, device="npu"),
        seq_lens_cpu=[129],
        cache_indices=slot,
        has_initial_state=torch.tensor([False], device="npu"),
        activation="silu",
    )
    pool[1] = inputs[126:129]
    torch.testing.assert_close(storage.cpu(), pool, atol=0, rtol=0)
    last = mamba.causal_conv1d_update_triton(
        inputs[-1:].npu(), state, weights.npu(), None, "silu", conv_state_indices=slot
    )
    pool[1] = inputs[-3:]
    torch.testing.assert_close(storage.cpu(), pool, atol=0, rtol=0)

    padded = torch.nn.functional.pad(inputs.float(), (0, 0, 3, 0))
    expected = torch.nn.functional.silu(
        (padded.unfold(0, 4, 1) * weights.float()).sum(-1)
    )
    actual = torch.cat([prompt.T.cpu(), last.cpu()])
    torch.testing.assert_close(actual, expected.bfloat16(), atol=0.02, rtol=0.002)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
