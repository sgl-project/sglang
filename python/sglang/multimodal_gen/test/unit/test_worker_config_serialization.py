# SPDX-License-Identifier: Apache-2.0


import addict
import pytest
import torch

from sglang.multimodal_gen.runtime.managers.config_wire import (
    ConfigDecoder,
    ConfigEncoder,
)


class _ConfigTensor(torch.Tensor):
    pass


@pytest.mark.parametrize(
    "tensor_type", [torch.Tensor, torch.nn.Parameter, _ConfigTensor]
)
def test_config_wire_preserves_cpu_tensor_types(tensor_type):
    tensor = torch.arange(4, dtype=torch.float32).as_subclass(tensor_type)
    encoder = ConfigEncoder()
    payload = encoder.encode(tensor)
    restored = ConfigDecoder(encoder.bindings).decode(payload)
    assert type(restored) is tensor_type
    torch.testing.assert_close(restored, tensor, rtol=0, atol=0)


@pytest.mark.parametrize("options", [{}, {"video": {"window": 4}}])
def test_worker_configuration_round_trip_preserves_nested_model_defaults(options):
    from sglang.multimodal_gen.configs.pipeline_configs.wan import WanT2V480PConfig
    from sglang.multimodal_gen.runtime.managers.worker_bootstrap import (
        ServerArgsPayload,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    args = object.__new__(ServerArgs)
    args.pipeline_config = WanT2V480PConfig()
    args.model_path = "test"
    args.attention_backend_config = addict.Dict(options)
    restored = ServerArgsPayload.capture(args).materialize()
    assert type(restored.attention_backend_config) is addict.Dict
    assert restored.attention_backend_config == options
    if options:
        assert restored.attention_backend_config.video.window == 4
    assert type(restored.pipeline_config) is WanT2V480PConfig
    assert restored.model_path == args.model_path
    assert type(restored.pipeline_config.dit_config) is type(
        args.pipeline_config.dit_config
    )
