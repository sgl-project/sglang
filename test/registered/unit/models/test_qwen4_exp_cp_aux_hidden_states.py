"""Qwen4-Exp aux rows must match the global extend indices used by logits.

Rank-local zigzag captures can either run out of rows or silently return padding
when the padded shard happens to have as many rows as the full sequence.
"""

import sys
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.arg_groups.cp_tp_group_sharing_hook import resolve_cp_tp_group_sharing
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.validation_hook import handle_aux_hidden_state_capture
from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
from sglang.srt.layers.cp.base import disable_cp_strategy, get_cp_strategy
from sglang.srt.layers.cp.utils import (
    ZigzagCPStrategy,
    cp_split_before_forward,
    is_cp_active,
    prepare_cp_forward,
)
from sglang.srt.layers.layer_boundary import GatedResidualState, TokenAxis, layer_stack
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.test.boundary_fixtures import parallel_of, planning
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _CPGroup:
    """Simulate only the wire transfer. Production zigzag splits and restores rows."""

    def __init__(self, fb, tokens):
        self.world_size = get_parallel().attn_cp_size
        self.calls = 0
        self.shards = []
        if is_cp_active(fb):
            for rank in range(self.world_size):
                with get_parallel().override(attn_cp_rank=rank, tp_rank=rank):
                    peer = replace(fb)
                    prepare_cp_forward(peer)
                    shard, _ = cp_split_before_forward(tokens, fb.positions, peer)
                    self.shards.append(shard)
            prepare_cp_forward(fb)

    def all_gather_into_tensor(self, output, local):
        self.calls += 1
        rank = get_parallel().attn_cp_rank
        # Each test read scales the same nonzero token IDs. Apply that scale
        # to peers only, keeping the actual local contribution and wire length.
        scale = local[0] / self.shards[rank][0]
        for i, block in enumerate(output.chunk(self.world_size)):
            block.copy_(local if i == rank else self.shards[i][: len(local)] * scale)


@contextmanager
def _prefill(
    lengths=(8,),
    *,
    size=2,
    rank=0,
    prefixes=None,
    mode=CaptureHiddenMode.FULL,
    return_input_logprobs=False,
):
    batch_size = len(lengths)
    prefixes = prefixes or [0] * batch_size
    extend_lens = torch.tensor(lengths, dtype=torch.int32)
    seq_lens = extend_lens + torch.tensor(prefixes, dtype=torch.int32)
    ids = torch.arange(1, sum(lengths) + 1)
    tokens = ids.float().unsqueeze(1)
    fb = ForwardBatch(
        forward_mode=ForwardMode.EXTEND if batch_size else ForwardMode.IDLE,
        batch_size=batch_size,
        input_ids=ids,
        positions=torch.tensor(
            [p + i for p, n in zip(prefixes, lengths) for i in range(n)],
            dtype=torch.long,
        ),
        req_pool_indices=torch.arange(batch_size),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        seq_lens_sum=int(seq_lens.sum()),
        out_cache_loc=torch.arange(len(ids)),
        extend_seq_lens=extend_lens,
        extend_seq_lens_cpu=list(lengths),
        extend_prefix_lens_cpu=prefixes,
        capture_hidden_mode=mode,
        return_logprob=return_input_logprobs,
        extend_logprob_start_lens_cpu=[1] * batch_size,
        extend_input_logprob_token_ids_gpu=torch.zeros(
            len(ids) - batch_size, dtype=torch.long
        ),
        top_logprobs_nums=[0] * batch_size,
        token_ids_logprobs=[None] * batch_size,
    )
    cp = {"enable_prefill_cp": size > 1, "enable_cp_tp_group_sharing": size > 1}
    with (
        disable_cp_strategy(),
        published_topology(
            device="cpu",
            ranks={"world_rank": rank},
            tp_size=size,
            attn_cp_size=size,
            cp_strategy="zigzag",
            enable_return_aux_hidden_states=True,
            speculative_algorithm="EAGLE3",
            **cp,
        ),
    ):
        if size > 1:
            strategy = get_cp_strategy()
            assert isinstance(strategy, ZigzagCPStrategy)
            if batch_size > 1:
                # [5, 8] includes a request shorter than 2 * CP4.
                strategy.allow_short_requests()
        group = _CPGroup(fb, tokens)
        topology = parallel_of(
            attn_dp=1,
            attn_tp=1,
            attn_cp=size,
            attn_cp_rank=rank,
            tp_rank=rank,
            **cp,
        )
        with get_parallel().override(attn_cp_group=group), planning(topology):
            yield fb, tokens, group


class _Layer(qwen4_exp.Qwen4ExpLayerExtensionMixin):
    """Run the actual gated attention read and capture, leaving the streams unchanged."""

    ple = None
    attn_hyper_connection = SimpleNamespace(hc_norm=None)
    _is_layer_to_capture = True

    def __init__(self, config, layer_id, linear):
        def mix(x):
            return (-x if linear else 3 * x), (x, x, None)

        residual = GatedResidualState(
            expand=lambda x: x,
            attn_mix=mix,
            ffn_mix=None,
            attn_combine=None,
            ffn_combine=None,
        )
        self.attn_boundary, _ = qwen4_exp._build_qwen4_exp_stages(
            config, layer_id, residual.residual_ops(), linear_attention=linear
        )

    def __call__(
        self,
        hidden_states,
        forward_batch,
        ple_batch,
        captured_last_layer_outputs,
        **kwargs,
    ):
        self.prepared = self._prepare_attn_stage(
            hidden_states, forward_batch, ple_batch, captured_last_layer_outputs
        )
        return hidden_states


class _Model:
    has_ple = False
    start_layer = 0
    hyper_connection_mixer = SimpleNamespace(
        hc_norm=None, mix=lambda x, prepared_norm: (2 * x, None)
    )

    def __init__(self, *kinds, final_mix=False, last_rank=True):
        self.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=last_rank)
        self.capture_final_mix = final_mix
        self.end_layer = len(kinds)
        config = SimpleNamespace(model_type="qwen4_exp_text", num_experts=8)
        with layer_stack():
            self.layers = [
                _Layer(config, i, kind == "gdn") for i, kind in enumerate(kinds)
            ]

    def __call__(self, fb, tokens):
        return qwen4_exp.Qwen4ExpModel.forward(
            self, fb.input_ids, fb.positions, fb, inputs_embeds=tokens
        )


def _logits(fb, hidden, aux):
    processor = LogitsProcessor(SimpleNamespace(vocab_size=2), skip_all_gather=True)
    head = SimpleNamespace(weight=torch.tensor([[1.0], [0.0]]))
    return processor(fb.input_ids, hidden, head, fb, aux_hidden_states=aux)


@pytest.mark.parametrize("rank", [0, 1])
def test_qsa_capture_restores_global_rows(rank):
    with _prefill(rank=rank) as (fb, tokens, group):
        model = _Model("qsa")
        main, _, aux = model(fb, tokens)
        layer = model.layers[0]
        assert TokenAxis.ATTN_CP in layer.attn_boundary.entry(fb).input_rows.sharded
        assert layer.prepared.shape == (4, 1)
        output = _logits(fb, main, aux)
        torch.testing.assert_close(output.hidden_states, 3 * tokens)
        torch.testing.assert_close(
            output.next_token_logits, torch.tensor([[16.0, 0.0]])
        )
        assert group.calls == 3  # QSA capture, main, HC streams


def test_gdn_boundary_already_gathers_in_token_order():
    with _prefill() as (fb, tokens, group):
        model = _Model("gdn")
        _, _, aux = model(fb, tokens)
        layer = model.layers[0]
        assert TokenAxis.ATTN_CP not in layer.attn_boundary.entry(fb).input_rows.sharded
        assert group.calls == 3  # GDN read, main, HC streams
        torch.testing.assert_close(layer.prepared, -tokens)
        layer.prepared.zero_()
        torch.testing.assert_close(aux[0], -tokens)


@pytest.mark.parametrize("size", [2, 4])
def test_final_mix_reuses_gather_and_owns_snapshot(size):
    with _prefill(size=size) as (fb, tokens, group):
        model = _Model("qsa", final_mix=True)
        model.layers[0]._is_layer_to_capture = False
        main, hc, aux = model(fb, tokens)
        assert group.calls == 2  # main and HC streams only
        assert len(aux) == 1
        torch.testing.assert_close(main, 2 * tokens)
        torch.testing.assert_close(hc, tokens)
        main.zero_()
        torch.testing.assert_close(aux[0], 2 * tokens)


@pytest.mark.parametrize("rank", [0, 1])
def test_padded_shard_has_global_shape_but_last_row_is_padding(rank):
    with _prefill((4,), rank=rank, mode=CaptureHiddenMode.LAST) as (fb, tokens, _):
        model = _Model("qsa")
        main, _, aux = model(fb, tokens)
        local = model.layers[0].prepared
        assert local.shape == tokens.shape == (4, 1)
        assert local[-1].item() == 0
        torch.testing.assert_close(aux[0], 3 * tokens)
        assert _logits(fb, main, aux).hidden_states.item() == 12


@pytest.mark.parametrize("mode", list(CaptureHiddenMode))
@pytest.mark.parametrize("return_input_logprobs", [False, True])
def test_mixed_capture_order(mode, return_input_logprobs):
    with _prefill((5, 8), mode=mode, return_input_logprobs=return_input_logprobs) as (
        fb,
        tokens,
        group,
    ):
        main, hc, aux = _Model("gdn", "qsa", final_mix=True)(fb, tokens)
        output = _logits(fb, main, aux)
        assert group.calls == (3 if mode == CaptureHiddenMode.NULL else 4)
        assert (hc is None) == (mode == CaptureHiddenMode.NULL)
        if return_input_logprobs:
            assert output.input_token_logprobs.shape == (11,)
        else:
            assert output.input_token_logprobs is None
        packed = torch.cat([-tokens, 3 * tokens, 2 * tokens], dim=1)
        torch.testing.assert_close(torch.cat(aux, dim=1), packed)
        if mode == CaptureHiddenMode.NULL:
            assert output.hidden_states is None
        elif mode == CaptureHiddenMode.LAST:
            torch.testing.assert_close(output.hidden_states, packed[[4, 12]])
        else:
            torch.testing.assert_close(output.hidden_states, packed)
            torch.testing.assert_close(output.last_hidden_states, 2 * tokens)


@pytest.mark.parametrize(
    "size,rank", [(size, rank) for size in (2, 4) for rank in range(size)]
)
@pytest.mark.parametrize("prefixes", [[0, 0], [12, 4]])
def test_uneven_requests_capture_only_extend_rows(size, rank, prefixes):
    with _prefill((5, 8), size=size, rank=rank, prefixes=prefixes) as (
        fb,
        tokens,
        group,
    ):
        main, _, aux = _Model("gdn", "qsa", final_mix=True)(fb, tokens)
        assert group.calls == 4
        output = _logits(fb, main, aux)
        torch.testing.assert_close(
            output.hidden_states, torch.cat([-tokens, 3 * tokens, 2 * tokens], dim=1)
        )
        torch.testing.assert_close(
            output.next_token_logits[:, 0], torch.tensor([10.0, 26.0])
        )


@pytest.mark.parametrize("size,lengths", [(2, (3,)), (1, (8,)), (2, ())])
def test_inactive_cp_and_idle(size, lengths):
    with _prefill(lengths, size=size) as (fb, tokens, group):
        main, hc, aux = _Model("qsa", final_mix=True)(fb, tokens)
        assert group.calls == 0
        torch.testing.assert_close(main, 2 * tokens)
        if lengths:
            torch.testing.assert_close(hc, tokens)
        else:
            assert hc is None
        output = _logits(fb, main, aux)
        torch.testing.assert_close(
            output.hidden_states, torch.cat([3 * tokens, 2 * tokens], dim=1)
        )


def test_non_last_pipeline_rank_relays_multimodal_embeddings():
    with _prefill(size=1) as (fb, tokens, group):
        fb.mm_input_embeds = torch.ones(2, 1)
        proxy = _Model("qsa", last_rank=False)(fb, tokens)
        assert isinstance(proxy, PPProxyTensors)
        assert set(proxy.tensors) == {"hidden_states", "mm_input_embeds"}
        assert proxy["mm_input_embeds"] is fb.mm_input_embeds
        torch.testing.assert_close(proxy["hidden_states"], tokens)
        assert group.calls == 0


@pytest.mark.parametrize(
    "method,capture_only", [("DFLASH", True), ("EAGLE3", True), ("DFLASH", False)]
)
def test_cp_tp_sharing_requires_capture_only(method, capture_only):
    args = ServerArgs(
        model_path="dummy",
        tp_size=2,
        attn_cp_size=2,
        enable_prefill_cp=True,
        cp_strategy="zigzag",
        moe_a2a_backend="none",
        cuda_graph_config=CudaGraphConfig(),
        speculative_algorithm=method,
        enable_return_aux_hidden_states=capture_only,
        return_aux_hidden_state_layer_ids=[0, 1] if capture_only else None,
    )
    model = SimpleNamespace(
        hf_config=Qwen4ExpConfig(architectures=["Qwen4ExpForConditionalGeneration"])
    )
    handle_aux_hidden_state_capture(args)
    if capture_only:
        resolve_cp_tp_group_sharing(args, model)
        assert resolution_result(args, "enable_cp_tp_group_sharing") is True
        assert resolution_result(args, "speculative_algorithm") is None
        assert resolution_result(args, "aux_hidden_state_capture") == method.lower()
    else:
        with pytest.raises(
            ValueError, match="--speculative-algorithm is not supported"
        ):
            resolve_cp_tp_group_sharing(args, model)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
