# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sglang.multimodal_gen.runtime.postprocess.rife_interpolator import Model


@pytest.mark.parametrize(
    ("prefix", "strip_module_prefix"),
    [("", True), ("module.", True), ("", False)],
    ids=["plain", "dataparallel", "plain-no-strip"],
)
def test_load_model_loads_prefixed_and_unprefixed_checkpoints(
    tmp_path, prefix, strip_module_prefix
):
    """A RIFE checkpoint loads whether or not its keys carry a DataParallel prefix."""
    source = Model().eval()
    with torch.no_grad():
        for index, parameter in enumerate(source.flownet.parameters(), start=1):
            parameter.fill_(float(index))

    state = {
        f"{prefix}{name}": value for name, value in source.flownet.state_dict().items()
    }
    torch.save(state, tmp_path / "flownet.pkl")

    loaded = Model().eval()
    with torch.no_grad():
        for parameter in loaded.flownet.parameters():
            parameter.zero_()

    loaded.load_model(str(tmp_path), strip_module_prefix=strip_module_prefix)

    for name, expected in source.flownet.state_dict().items():
        torch.testing.assert_close(
            loaded.flownet.state_dict()[name], expected, rtol=0, atol=0
        )
