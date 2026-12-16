"""DeepSeek V4.1 keeps the image features of a request off the GPU.

A request keeps its multimodal items until it finishes. A feature that sits on
the GPU on such an item holds that memory for the whole life of the request, so
each running request with images would hold all of them on the GPU.

Two things keep that from happening:

- The scheduler does not upload a host feature for this model. The model's
  encoder uploads a temporary copy of each image it encodes.
- A feature that arrives on the GPU goes to host memory after the embedding.
  The model calls `embed_mm_inputs` itself, to keep the scheduler hash IDs
  intact, so it does not pass through `prepare_mm_inputs`, which does this for
  other models.

The features must stay usable on the host: the embedding cache is best effort,
so a later prefill pass (a chunk boundary inside an image, a retracted request)
may encode an image again.

The first two tests run on CPU. The other three move real tensors and need
CUDA.
"""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import sglang.srt.models.deepseek_v4 as dsv4
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HIDDEN = 8
VOCAB = 64

# One request: text, image 0, text, image 1, text. Offsets are (start, end)
# inclusive, as the processor writes them.
ITEM_OFFSETS = [(2, 5), (9, 12)]
TOTAL_LEN = 16

# Prefill passes (prefix_len, extend_len). Each one covers one image.
FIRST_PASS = (0, 8)
SECOND_PASS = (8, 8)


@pytest.fixture(autouse=True)
def single_process_embedding_state():
    """Applied to every test in this module (`autouse`), named by none of them.

    The embedding path reads the config namespaces and the attention-TP rank,
    which a served engine sets at startup. It also keeps the embedding cache and
    the host offload event in module state, so each test starts with a cache
    that stores nothing and with no event.
    """
    override = get_context().override_server_args(tp_size=1)
    override.install()
    saved_cache = mm_schedule.embedding_cache
    saved_event = mm_schedule.host_offload_event
    # A cache that admits nothing: every pass has to encode from the feature.
    mm_schedule.init_mm_embedding_cache(0)
    mm_schedule.host_offload_event = None
    try:
        with get_parallel().override(attn_tp_rank=0, attn_tp_size=1, tp_size=1):
            yield
    finally:
        mm_schedule.embedding_cache = saved_cache
        mm_schedule.host_offload_event = saved_event
        override.restore()


class DeepseekV4ForCausalLM:
    """The parts of the model that `_prepare_mm_embeddings` uses.

    It has the model's class name, because the scheduler decides by that name
    whether it uploads a feature before the encoder runs. Like the model's
    encoder, it uploads a temporary copy and leaves the item's feature alone.
    """

    def __init__(self, device: torch.device):
        self.embedding = torch.nn.Embedding(VOCAB, HIDDEN, device=device)
        self.events = []

    def get_input_embeddings(self):
        return self.embedding

    def get_image_feature(self, items):
        device = self.embedding.weight.device
        spans = []
        for item in items:
            self.events.append(("encode", item.feature.device.type))
            pixels = torch.as_tensor(item.feature, device=device)
            start, end = item.offsets[0]
            # One row per image token, filled from the feature's own values.
            spans.append(pixels.float().mean().expand(end - start + 1, HIDDEN).clone())
        return spans


def _make_items():
    """Two images whose features arrive on the host, as from the tokenizer."""
    items = []
    for i, offset in enumerate(ITEM_OFFSETS):
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.full((3, 4, 4), float(i + 1)),
            offsets=[offset],
        )
        item.set_hash(1000 + i)
        items.append(item)
    return items


def _request_input_ids(items):
    ids = list(range(1, TOTAL_LEN + 1))
    for item in items:
        start, end = item.offsets[0]
        ids[start : end + 1] = item.padding_sequence(end - start + 1)
    return ids


def _prefill_pass(model, items, prefill_pass, device):
    """Run the model's embedding step for one prefill pass of the request."""
    prefix_len, extend_len = prefill_pass
    input_ids = torch.tensor(
        _request_input_ids(items)[prefix_len : prefix_len + extend_len],
        dtype=torch.int64,
        device=device,
    )
    forward_batch = SimpleNamespace(
        mm_inputs=[MultimodalInputs(mm_items=items)],
        extend_prefix_lens_cpu=[prefix_len],
        extend_seq_lens_cpu=[extend_len],
        mm_input_embeds=None,
    )
    return dsv4.DeepseekV4ForCausalLM._prepare_mm_embeddings(
        model, input_ids, forward_batch
    )


def test_scheduler_does_not_upload_host_features_for_this_model():
    model = dsv4.DeepseekV4ForCausalLM.__new__(dsv4.DeepseekV4ForCausalLM)
    torch.nn.Module.__init__(model)

    assert mm_schedule._can_skip_pre_embed_feature_move(model.get_image_feature)


def test_prepare_mm_embeddings_offloads_the_request_items_after_encoding():
    device = torch.device("cpu")
    items = _make_items()
    model = DeepseekV4ForCausalLM(device)

    with patch.object(
        dsv4,
        "offload_mm_features_to_host",
        side_effect=lambda *args: model.events.append(("offload", None)),
    ) as offload:
        input_embeds = _prefill_pass(model, items, FIRST_PASS, device)

    assert model.events == [("encode", "cpu"), ("offload", None)]
    (mm_inputs_list, offload_device), _ = offload.call_args
    assert [mm_input.mm_items for mm_input in mm_inputs_list] == [items]
    assert mm_inputs_list[0].mm_items[0] is items[0]
    assert offload_device == input_embeds.device
    # Image 0 fills rows 2 to 5 of the pass with its own value.
    torch.testing.assert_close(input_embeds[2:6], torch.full((4, HIDDEN), 1.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_host_feature_gets_no_gpu_copy_on_the_request():
    device = torch.device("cuda", 0)
    items = _make_items()
    features = [item.feature for item in items]
    model = DeepseekV4ForCausalLM(device)

    input_embeds = _prefill_pass(model, items, FIRST_PASS, device)

    # The encoder got the host feature and uploaded its own temporary copy.
    assert model.events == [("encode", "cpu")]
    assert [item.feature is feature for item, feature in zip(items, features)] == [
        True,
        True,
    ]
    assert mm_schedule.host_offload_event is None
    torch.testing.assert_close(
        input_embeds[2:6], torch.full((4, HIDDEN), 1.0, device=device)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_feature_that_arrives_on_the_gpu_goes_to_the_host_and_stays_usable():
    device = torch.device("cuda", 0)
    items = _make_items()
    original = items[0].feature.clone()
    items[0].feature = items[0].feature.to(device)
    model = DeepseekV4ForCausalLM(device)

    first = _prefill_pass(model, items, FIRST_PASS, device)

    assert model.events == [("encode", "cuda")]
    assert [item.feature.device.type for item in items] == ["cpu", "cpu"]
    assert mm_schedule.host_offload_event is not None

    # The cache holds nothing, as after an eviction or for a retracted request:
    # the same pass encodes again from the host copy and gives the same rows.
    again = _prefill_pass(model, items, FIRST_PASS, device)
    assert model.events == [("encode", "cuda"), ("encode", "cpu")]
    torch.testing.assert_close(again, first, rtol=0, atol=0)
    torch.testing.assert_close(items[0].feature, original, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_the_encoder_reads_a_host_copy_only_after_the_copy_is_finished():
    device = torch.device("cuda", 0)
    items = _make_items()
    model = DeepseekV4ForCausalLM(device)
    producer = torch.cuda.Stream(device)

    # All tensors exist before the race starts, so no allocation can let the
    # producer catch up. The host copy starts with a value the feature never
    # has: an encoder that does not wait for the copy reads that value.
    source = torch.full((3, 64, 64), 7.0, device=device)
    host_copy = torch.full((3, 64, 64), -1.0).pin_memory()
    busy = torch.ones((4096, 4096), device=device)
    torch.cuda.synchronize(device)

    with torch.cuda.stream(producer):
        # Work queued ahead of the copy keeps it unfinished for a while.
        for _ in range(256):
            busy = (busy @ busy) / 4096
        host_copy.copy_(source, non_blocking=True)
        copy_done = torch.cuda.Event()
        copy_done.record(producer)
    items[0].feature = host_copy
    mm_schedule.host_offload_event = copy_done

    copy_was_unfinished = not copy_done.query()
    input_embeds = _prefill_pass(model, items, FIRST_PASS, device)

    if not copy_was_unfinished:
        pytest.skip("the copy finished before the pass started: nothing was tested")
    torch.testing.assert_close(
        input_embeds[2:6], torch.full((4, HIDDEN), 7.0, device=device)
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
