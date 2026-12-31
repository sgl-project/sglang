"""Model adapter for native DeepSeek-V4 BF16 checkpoints on Ascend 950."""

from sglang.srt.hardware_backend.npu.dsv4.bf16_weights import init_npu_weight_filter
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout,
    uses_full_bf16,
)
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4ForCausalLM as _DeepseekV4ForCausalLM,
)
from sglang.srt.runtime_context import process_model_config


class DeepseekV4ForCausalLM(_DeepseekV4ForCausalLM):
    def __init__(self, config, quant_config=None, prefix=""):
        # The runner owns a fresh HF config. Its MoE gates allocate their
        # parameters during the parent constructor.
        self._npu_weight_filter = None
        if (
            quant_config is None
            and config.model_type == "deepseek_v4"
            and uses_full_bf16(process_model_config().hf_config)
        ):
            config.router_fp32 = True
            config._npu_v4_layout = NPUDSV4KVLayout.V4_FULL_BF16
            self._npu_weight_filter = init_npu_weight_filter(self, config)
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)

    def load_weights(self, weights, is_nextn=False):
        if self._npu_weight_filter is not None:
            weights = self._npu_weight_filter(weights, is_nextn=is_nextn)
        return super().load_weights(weights, is_nextn=is_nextn)


EntryClass = DeepseekV4ForCausalLM
