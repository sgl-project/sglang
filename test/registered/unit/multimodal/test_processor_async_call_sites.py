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

import ast
import asyncio
import pathlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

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
_EXEMPT = {"base_processor.py"}


def _enclosing_function(node, parents):
    current = parents.get(id(node))
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return current
        current = parents.get(id(current))
    return None


def _call_sites():
    """Yield (path, lineno, attribute, enclosing_function) for every call."""
    for path in sorted(_MULTIMODAL_ROOT.rglob("*.py")):
        if path.name in _EXEMPT:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents = {
            id(child): parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr.startswith("process_and_combine_mm_data")
            ):
                continue
            yield path, node.lineno, func.attr, _enclosing_function(node, parents)


def test_no_processor_bypasses_the_worker_pool():
    offenders = [
        f"{path.relative_to(_MULTIMODAL_ROOT)}:{lineno}"
        for path, lineno, attr, _ in _call_sites()
        if not attr.endswith("_async")
    ]
    assert not offenders, (
        "these call sites bypass the multimodal processor worker pool; use "
        "`await self.process_and_combine_mm_data_async(...)`: " + ", ".join(offenders)
    )


def test_every_call_site_can_await():
    """An `await` needs an async def around it, so the migration stays possible."""
    offenders = [
        f"{path.relative_to(_MULTIMODAL_ROOT)}:{lineno}"
        for path, lineno, _, enclosing in _call_sites()
        if not isinstance(enclosing, ast.AsyncFunctionDef)
    ]
    assert not offenders, (
        "preprocessing is reached from a non-async function, so it cannot go "
        "through the worker pool: " + ", ".join(offenders)
    )


@pytest.mark.parametrize("media_source", ["arguments", "request"])
def test_sglang_entry_forwards_the_request_to_its_core(media_source):
    from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
        TokenSpaceSGLangProcessor,
    )

    wrapper = object.__new__(TokenSpaceSGLangProcessor)
    wrapper._core = SimpleNamespace(process=AsyncMock(return_value=object()))
    wrapper._image_device = "image device"
    from sglang.srt.managers.io_struct import GenerateReqInput

    request_obj = GenerateReqInput(
        input_ids=[1, 101, 2],
        video_data=["request video"],
        audio_data=["audio"],
        mm_token_expansion_start_len=1,
    )
    media = (
        {"video_data": ["video"], "audio_data": ["audio"]}
        if media_source == "arguments"
        else {}
    )
    output = asyncio.run(
        wrapper.process_mm_data_async(
            image_data=["image"],
            input_text=[1, 101, 2],
            request_obj=request_obj,
            max_req_input_len=8,
            **media,
        )
    )

    assert output is wrapper._core.process.return_value
    wrapper._core.process.assert_awaited_once_with(
        ["image"],
        media.get("video_data", request_obj.video_data),
        ["audio"],
        input_ids=[1, 101, 2],
        mm_token_expansion_start_len=1,
        package_output=wrapper._package_output,
        image_device="image device",
        compute_mrope_positions=True,
    )


def test_expansion_and_packaging_share_one_worker_task():
    from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
        TokenSpaceProcessStrategy,
    )
    from sglang.srt.multimodal.token_space_mm_process.processor import (
        TokenSpaceProcessor,
    )

    processor = object.__new__(TokenSpaceProcessor)
    processor.strategy = TokenSpaceProcessStrategy(None, None)
    processor._item_feature_cache = None
    processor._load_media_lists = AsyncMock(return_value=([object()], [], []))
    processor._run_mm_processor = AsyncMock(return_value="result")
    package_output = object()

    asyncio.run(
        processor.process(["image"], input_ids=[1], package_output=package_output)
    )

    final = processor._run_mm_processor.await_args_list[-1]
    assert final.args == (processor._build_output,)
    assert final.kwargs["item_features"] == ["result"]
    assert final.kwargs["package_output"] is package_output
    assert processor._run_mm_processor.await_count == 2


def _process_mm_data_overrides():
    """Yield (path, node) for every subclass override of `process_mm_data`."""
    for path in sorted(_MULTIMODAL_ROOT.rglob("*.py")):
        if path.name in _EXEMPT:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "process_mm_data":
                yield path, node


def test_overrides_take_the_worker_pools_processor_clone():
    """An override that reaches for `self._processor` puts every worker thread on
    one shared HF processor, which is exactly what the per-thread clone exists to
    prevent. Either accept `processor=` and resolve it, or delegate to super.
    """
    offenders = []
    for path, node in _process_mm_data_overrides():
        args = [a.arg for a in node.args.args] + [a.arg for a in node.args.kwonlyargs]
        body = ast.dump(node)
        reaches_for_shared = "attr='_processor'" in body
        resolves_injected = "_resolve_processor" in body
        if reaches_for_shared and not resolves_injected:
            offenders.append(f"{path.relative_to(_MULTIMODAL_ROOT)}:{node.lineno}")
        elif "processor" not in args and not (
            "'super'" in body or not reaches_for_shared
        ):
            offenders.append(f"{path.relative_to(_MULTIMODAL_ROOT)}:{node.lineno}")
    assert not offenders, (
        "these `process_mm_data` overrides bypass the worker pool's processor "
        "clone; accept `processor=None` and resolve it with "
        "`self._resolve_processor(processor)`: " + ", ".join(offenders)
    )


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
