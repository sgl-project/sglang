import itertools
from array import array
from typing import Optional

import numpy as np
import torch

from sglang.srt import runtime_context as rc
from sglang.srt.managers.req import Req
from sglang.srt.sampling.logit_bias import LogitBiasRows
from sglang.srt.sampling.penalties import PenaltyRows
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs

_REQ_IDS = itertools.count(1)


def make_sampling_req(
    *,
    rid: Optional[str] = None,
    slot: Optional[int] = None,
    origin_input_ids=(),
    output_ids=(),
    filler_seed: int = 0,
    grammar=None,
    custom_logit_processor: Optional[str] = None,
    return_sampling_mask: bool = False,
    return_sampling_logprobs: bool = False,
    eos_token_ids=None,
    vocab_size: Optional[int] = None,
    **sampling_params_kwargs,
) -> Req:
    req = Req(
        rid=rid or f"r{next(_REQ_IDS)}",
        origin_input_text="",
        origin_input_ids=array("q", origin_input_ids),
        sampling_params=SamplingParams(**sampling_params_kwargs),
        return_sampling_mask=return_sampling_mask,
        return_sampling_logprobs=return_sampling_logprobs,
        custom_logit_processor=custom_logit_processor,
        eos_token_ids=eos_token_ids,
        vocab_size=vocab_size,
        filler_seed=filler_seed,
    )
    if slot is not None:
        req.kv.req_pool_idx = slot
    if output_ids:
        req.output_ids = array("q", output_ids)
    req.grammar = grammar
    return req


def publish_sampling_context(test, **server_args_kwargs) -> None:
    test.addCleanup(rc.reset_context)
    rc.publish(
        ServerArgs(model_path="dummy", device="cpu", **server_args_kwargs),
        role="test",
    )


def build_penalty_rows(reqs, pool):
    """The step's penalties from each request's index, as the scheduler's
    `SamplingParamsPool` gather gives them."""
    host = np.array(
        [-1 if r.penalty_index is None else r.penalty_index for r in reqs],
        dtype=np.int64,
    )
    indices = torch.tensor(host, dtype=torch.int32, device=pool.device)
    return PenaltyRows.build(pool, indices, host)


def dense_logit_bias_rows(bias: torch.Tensor) -> LogitBiasRows:
    """Every element of a dense [bs, vocab] fp32 bias as an entry, so applying it
    adds the whole tensor."""
    rows, token_ids = torch.meshgrid(
        torch.arange(bias.shape[0], device=bias.device),
        torch.arange(bias.shape[1], device=bias.device),
        indexing="ij",
    )
    return LogitBiasRows(
        rows=rows.flatten(), token_ids=token_ids.flatten(), values=bias.flatten()
    )
