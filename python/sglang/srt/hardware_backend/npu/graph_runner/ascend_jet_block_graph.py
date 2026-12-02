from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)


class AscendJetBlockDecodeGraphBackend(NPUCudaGraphBackend):
    def _decode_update_attr_name(self):
        return "actual_seq_kvlen"
