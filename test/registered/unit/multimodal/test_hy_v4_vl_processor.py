import array
import asyncio
import concurrent.futures
import sys
import threading
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, pre_tokenizers
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from sglang.srt.configs.hy_v4 import HYV4VLConfig
from sglang.srt.configs.hy_v4_vl_processing import (
    HYV4VLImageProcessor,
    HYV4VLProcessor,
    HYV4VLVideoProcessor,
)
from sglang.srt.managers.mm_utils import MultiModalityDataPaddingPatternMultimodalTokens
from sglang.srt.managers.req_types import MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.hy_v4_vl import (
    HYV4VLMultimodalProcessor,
    get_hy_v4_vl_mrope_positions,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SPECIAL_TOKENS = {
    "image_start_token": "<hy_image_start>",
    "image_end_token": "<hy_image_end>",
    "image_token": "<hy_image_pad>",
    "image_newline_token": "<hy_image_newline>",
    "video_start_token": "<hy_video_start>",
    "video_end_token": "<hy_video_end>",
    "video_token": "<hy_video_pad>",
}
VOCAB = ["[UNK]", "[PAD]", *SPECIAL_TOKENS.values()]
VOCAB += ["<image>", "<video>", "hi", "<0.0", "<0.5", "seconds>"]
HI = VOCAB.index("hi")
IMAGE_MARKER, VIDEO_MARKER = VOCAB.index("<image>"), VOCAB.index("<video>")
PAD = VOCAB.index("[PAD]")
START, END, IMAGE_PAD = 2, 3, 4
IMAGE_TRIPLE = "".join(VOCAB[i] for i in (START, IMAGE_PAD, END))


@pytest.fixture
def processor():
    tokenizer = Tokenizer(
        WordLevel(dict(zip(VOCAB, range(len(VOCAB)))), unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        extra_special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.add_special_tokens(
        {"extra_special_tokens": ["<image>", "<video>"]},
        replace_extra_special_tokens=False,
    )
    config = HYV4VLConfig(
        **{f"{key}_id": VOCAB.index(token) for key, token in SPECIAL_TOKENS.items()},
        vision_config=dict(
            max_image_size=64, img_max_token_num=4096, max_vit_seq_len=16384
        ),
    )
    return HYV4VLProcessor(
        HYV4VLImageProcessor(min_pixels=4096, max_pixels=16384),
        tokenizer,
        HYV4VLVideoProcessor(
            min_frames=2,
            max_frames=8,
            max_pixels=16384,
            timestamp_token_reserve=0,
            video_max_image_size=64,
        ),
        config=config,
    )


@pytest.fixture
def mm_processor(processor):
    reset_context()
    server_args = ServerArgs(model_path="dummy", mm_process_config={})
    publish(server_args, role="tokenizer")
    mm = HYV4VLMultimodalProcessor(processor.config, server_args, processor, "auto")
    yield mm
    mm.shutdown()
    reset_context()


@pytest.mark.parametrize(
    "limit,max_pixels",
    [("img_max_token_num", 4097 * 32**2), ("max_vit_seq_len", 16385 * 16**2)],
)
def test_image_budget_above_vision_token_limits_is_rejected(
    processor, limit, max_pixels
):
    with pytest.raises(ValueError, match=limit):
        HYV4VLProcessor(
            HYV4VLImageProcessor(max_pixels=max_pixels),
            processor.tokenizer,
            processor.video_processor,
            config=processor.config,
        )


def _two_frame_video():
    frames = torch.zeros((2, 64, 64, 3), dtype=torch.uint8)
    return frames, {"fps": 2.0, "frames_indices": [0, 1], "do_sample_frames": False}


def _process(mm_processor, prompt, images, videos=None):
    request = SimpleNamespace(video_data=videos, audio_data=None, rid="rid-0")
    return asyncio.run(
        mm_processor.process_mm_data_async(
            image_data=images, input_text=prompt, request_obj=request
        )
    )


@pytest.mark.parametrize(
    "prompt",
    [
        f"hi <image> hi {IMAGE_TRIPLE} hi <video> hi",
        [HI, IMAGE_MARKER, HI, START, IMAGE_PAD, END, HI, VIDEO_MARKER, HI],
    ],
    ids=["text", "token_ids"],
)
def test_processor_expands_both_placeholder_forms_and_video(mm_processor, prompt):
    output = _process(
        mm_processor,
        prompt,
        [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 96))],
        [_two_frame_video()],
    )

    assert [(item.modality, item.offsets) for item in output.mm_items] == [
        (Modality.IMAGE, [(2, 7)]),
        (Modality.IMAGE, [(11, 19)]),
        (Modality.VIDEO, [(26, 27), (32, 33)]),
    ]
    assert output.mrope_position_delta.item() == 28 - len(output.input_ids)
    mm_inputs = MultimodalInputs.from_processor_output(output)
    for item in output.mm_items:
        item.set_pad_value()
    padded = MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(
        array.array("q", output.input_ids), mm_inputs
    )

    positions, delta = mm_processor.compute_mrope_positions(padded, output.mm_items)
    torch.testing.assert_close(positions, output.mrope_positions)
    torch.testing.assert_close(delta, output.mrope_position_delta)

    padded[4] = HI
    with pytest.raises(ValueError, match="placeholders"):
        mm_processor.compute_mrope_positions(padded, output.mm_items)


def _scheduled_mrope_positions(mm_inputs, prefix_lens, extend_lens, decode=False):
    seq_lens = torch.tensor(prefix_lens) + torch.tensor(extend_lens)
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
        batch_size=len(mm_inputs),
        input_ids=torch.zeros(sum(extend_lens), dtype=torch.long),
        req_pool_indices=torch.arange(len(mm_inputs)),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        seq_lens_sum=int(seq_lens.sum()),
        out_cache_loc=torch.arange(sum(extend_lens)),
    )
    batch = SimpleNamespace(
        multimodal_inputs=mm_inputs,
        prefix_lens=prefix_lens,
        extend_lens=extend_lens,
        dllm_config=None,
        reqs=[SimpleNamespace(session=None, eviction_request=None)] * len(mm_inputs),
    )
    forward_batch._compute_mrope_positions(SimpleNamespace(device="cpu"), batch)
    return forward_batch.mrope_positions


def test_scheduled_mrope_positions_follow_chunks_batches_and_decode(mm_processor):
    output = _process(
        mm_processor, f"hi {IMAGE_TRIPLE} hi hi", [Image.new("RGB", (64, 96))]
    )
    mm_inputs = MultimodalInputs.from_processor_output(output)
    prompt_len = len(output.input_ids)
    ((start, end),) = output.mm_items[0].offsets
    cuts = [0, start + 2, end - 1, prompt_len]
    chunks = [
        _scheduled_mrope_positions([mm_inputs], [start], [end - start])
        for start, end in zip(cuts, cuts[1:])
    ]
    torch.testing.assert_close(torch.cat(chunks, dim=1), output.mrope_positions)

    mixed = _scheduled_mrope_positions(
        [None, mm_inputs], [0, cuts[1]], [4, prompt_len - cuts[1]]
    )
    torch.testing.assert_close(mixed[:, :4], torch.arange(4).repeat(3, 1))
    torch.testing.assert_close(mixed[:, 4:], output.mrope_positions[:, cuts[1] :])
    decode = _scheduled_mrope_positions(
        [mm_inputs, None], [prompt_len, 4], [1, 1], decode=True
    )
    assert decode.tolist() == [[int(output.mrope_positions.max()) + 1, 4]] * 3


def test_parallel_encode_keeps_padding_and_truncation_private(processor):
    # Warm first: the custom pre-tokenizer installed below cannot be deep-copied.
    processor(text=["hi"])
    entered, release = threading.Event(), threading.Event()

    class HoldFirstEncode:
        def pre_tokenize(self, pretok):
            if not entered.is_set():
                entered.set()
                assert release.wait(10)
            pretok.split(lambda _, text: text.split(" ", "removed"))

    processor.tokenizer.backend_tokenizer.pre_tokenizer = (
        pre_tokenizers.PreTokenizer.custom(HoldFirstEncode())
    )
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        holder = pool.submit(processor.tokenizer.encode, "hi")
        try:
            assert entered.wait(10)
            output = processor(
                text=["hi hi hi", "hi"],
                padding=True,
                truncation=True,
                max_length=2,
                return_tensors="pt",
            )
        finally:
            release.set()
        assert holder.result(timeout=10) == [HI]
    assert output["input_ids"].tolist() == [[HI, HI], [HI, PAD]]


def test_video_extra_tokens_compress_between_frames():
    config = HYV4VLConfig(vision_config={"cat_extra_token": 1})
    frame = [120118, *[120124] * 8, 120119]
    ids = [120122, 10, 11, *frame, 12, 11, *frame, 120123]
    positions, delta = get_hy_v4_vl_mrope_positions(ids, [], [[2, 4, 4]], config)
    assert positions[:, [11, 16, 23]].tolist() == [[8, 13, 17]] * 3
    assert delta.item() == -6


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
