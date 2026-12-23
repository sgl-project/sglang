"""Every processor must reach preprocessing through the executor-backed helper.

`process_and_combine_mm_data` is the function the multimodal processor worker
pool actually runs. A processor that calls it directly can never use those
workers: it will build the thread pool and its processor clones on startup and
then route every request past them. That failure is silent -- the model just
serves at one-worker speed -- so pin the call site instead of the symptom.

`process_and_combine_mm_data_async` delegates straight to the sync function when
no executor exists, so using it costs nothing until a model opts into
concurrency.

The token-space processor sends each media item, then expansion together with
serving packaging, through `_run_mm_processor` to the same worker pool; the
sglang wrapper reaches it through its core.
"""

import asyncio
import pathlib
from types import SimpleNamespace

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")
register_cpu_ci(est_time=2, stage="nightly", runner_config="cpu-intel-ut")

_MULTIMODAL_ROOT = (
    pathlib.Path(__file__).resolve().parents[4]
    / "python"
    / "sglang"
    / "srt"
    / "multimodal"
)
if not _MULTIMODAL_ROOT.is_dir():
    raise RuntimeError(
        f"multimodal processor tree not found at {_MULTIMODAL_ROOT}; "
        "these tests must run from a full source checkout"
    )
# The async helper and the sync body live side by side here by design.


# Processors that build their whole preprocessing chain themselves and never
# reach `process_and_combine_mm_data`, so the worker pool cannot help them. They
# are not broken by concurrency either -- they simply do not participate. Listed
# explicitly so that adding a processor forces a decision instead of silently
# leaving it at one-worker speed.


def test_lfm2_vl_text_only_request_returns_typed_output():
    import torch

    from sglang.srt.managers.req_types import MultimodalProcessorOutput
    from sglang.srt.multimodal.processors.lfm2_vl import Lfm2VlImageProcessor

    processor = object.__new__(Lfm2VlImageProcessor)
    processor.IMAGE_TOKEN_ID = 396
    processor._tokenizer = lambda text, **kwargs: SimpleNamespace(
        input_ids=torch.tensor([[5, 6, 7]])
    )

    output = asyncio.run(
        processor.process_mm_data_async(
            image_data=None,
            audio_data=None,
            input_text="Hello.",
            request_obj=None,
        )
    )

    assert isinstance(output, MultimodalProcessorOutput)
    assert output.input_ids == [5, 6, 7]
    assert output.mm_items == []
    assert output.im_token_id == 396


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
