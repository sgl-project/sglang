# SPDX-License-Identifier: Apache-2.0
from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view


@_register_for("MPNetModel")
def _mpnet_overrides(server_args, hf_config):
    cfg = resolving_view(server_args)
    if cfg.dcp_size > 1:
        raise ValueError(
            "MPNet relative position bias does not support context parallelism"
        )
    if (cfg.prefill_attention_backend or cfg.attention_backend) not in (None, "triton"):
        raise ValueError(
            "MPNet relative position bias requires the Triton prefill backend"
        )
    return {"attention_backend": "triton"}
