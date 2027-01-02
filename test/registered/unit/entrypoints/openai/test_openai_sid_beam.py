"""Beam rank, score, and usage must survive both OpenAI HTTP adapters."""

import sys
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

register_cpu_ci(est_time=17, suite="base-a-test-cpu")


@pytest.fixture
def client(tmp_path):
    maybe_stub_sgl_kernel()

    from sglang.srt.entrypoints.http_server import (
        openai_v1_chat_completions,
        openai_v1_completions,
        validation_exception_handler,
    )
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.entrypoints.openai.serving_completions import (
        OpenAIServingCompletion,
    )
    from sglang.srt.parser.template_manager import TemplateManager
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    reset_context()
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    save_file(
        {},
        tmp_path / "trie_output_head.safetensors",
        metadata=dict(
            format_version="1",
            token_start="100",
            codebook_size="128",
            num_codebooks="3",
        ),
    )
    manager = Mock(served_model_name="x", model_path=str(tmp_path))
    manager.config_value.return_value = None
    manager.request_logger.log_requests = False
    manager.result = {
        "text": "ok",
        "meta_info": {
            "id": "rid",
            "weight_version": "test",
            "finish_reason": {"type": "stop"},
            "prompt_tokens": 4,
            "completion_tokens": 1,
        },
    }
    manager.model_config = Mock(
        is_multimodal=False,
        model_path=str(tmp_path),
        revision=None,
        is_draft_model=False,
        vocab_size=512,
        hf_eos_token_id=set(),
    )
    manager.model_config.hf_config = Mock(
        model_type="llama",
        architectures=["LlamaForCausalLM"],
        beam_trie_output_head=True,
    )
    manager.model_config.hf_config.to_dict.return_value = {}
    manager.model_config.get_default_sampling_params.return_value = {"top_k": 20}
    manager.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"hi": 0, "?": 1}, unk_token="?")),
        chat_template="{{ messages[0].content }}",
    )
    requests = []

    async def generate(request, raw_request):
        requests.append(request)
        yield manager.result

    manager.generate_request = generate
    app = FastAPI()
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.post("/v1/completions")(openai_v1_completions)
    app.post("/v1/chat/completions")(openai_v1_chat_completions)
    templates = TemplateManager()
    app.state.openai_serving_completion = OpenAIServingCompletion(manager, templates)
    app.state.openai_serving_chat = OpenAIServingChat(manager, templates)
    try:
        with TestClient(app) as http:
            yield http, manager, requests
    finally:
        reset_context()


@pytest.fixture(params=["/v1/completions", "/v1/chat/completions"])
def endpoint(request):
    if request.param == "/v1/completions":
        return request.param, {"prompt": "hi"}
    return request.param, {"messages": [{"role": "user", "content": "hi"}]}


def _result(prefix="A", scores=(-0.125, -0.75)):
    from sglang.srt.beam_search.output import build_beam_search_out

    beams = [
        {
            "text": f"{prefix}{rank}",
            "output_ids": [100, 228, 356 + rank],
            "meta_info": {"sequence_score": score, "finish_reason": {"type": "length"}},
        }
        for rank, score in enumerate(scores)
    ]
    beams[0]["meta_info"].update(
        id="rid",
        weight_version="test",
        prompt_tokens=4,
        completion_tokens=3 * len(scores),
    )
    return build_beam_search_out({"beam_results": beams})


@pytest.mark.parametrize("options", [{}, {"beam_width": None}, {"beam_width": 1}])
def test_ordinary_sampling(client, endpoint, options):
    http, _, requests = client
    path, prompt = endpoint
    response = http.post(
        path, json={**prompt, "model": "x", "temperature": 0.5, **options}
    )
    assert response.status_code == 200, response.text
    assert requests[0].input_ids or requests[0].text
    if options.get("beam_width") is None:
        assert "beam_width" not in requests[0].sampling_params
    else:
        assert requests[0].sampling_params["beam_width"] == 1
    assert requests[0].sampling_params["temperature"] == 0.5
    data = response.json()
    assert "sglext" not in data
    assert len(data["choices"]) == 1
    assert data["usage"]["total_tokens"] == 5


def test_ranked_sid_choices(client, endpoint):
    from sglang.srt.sampling.sampling_params import SamplingParams

    http, manager, requests = client
    path, prompt = endpoint
    manager.result = _result()
    response = http.post(
        path,
        json={**prompt, "beam_width": 64, "n": 2, "return_token_ids": True},
    )
    assert response.status_code == 200, response.text
    request = requests[0]
    params = request.sampling_params
    assert (params["beam_width"], params["n"], params["max_new_tokens"]) == (64, 2, 3)
    assert params["top_k"] == -1
    assert not params["skip_special_tokens"]
    SamplingParams(**params).verify(vocab_size=512)
    request.normalize_batch_and_arguments()
    assert request.parallel_sample_num == 1
    data = response.json()
    choices = data["choices"]
    assert [c["index"] for c in choices] == [0, 1]
    assert [c["finish_reason"] for c in choices] == ["length", "length"]
    if "prompt" in prompt:
        assert [c["text"] for c in choices] == ["A0", "A1"]
        ids = [c["token_ids"] for c in choices]
    else:
        assert [c["message"]["content"] for c in choices] == ["A0", "A1"]
        ids = [c["response_token_ids"] for c in choices]
    assert ids == [[100, 228, 356], [100, 228, 357]]
    assert data["sglext"]["sequence_scores"] == [-0.125, -0.75]
    assert data["usage"]["total_tokens"] == 10


def test_chat_token_limit_and_extensions(client):
    http, manager, requests = client
    manager.result = _result(scores=(-0.5,))
    response = http.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "beam_width": 16,
            "max_tokens": 8,
            "max_completion_tokens": 3,
            "skip_special_tokens": True,
            "return_output_ids_in_sglext": True,
            "return_meta_info": True,
        },
    )
    assert response.status_code == 200, response.text
    params = requests[0].sampling_params
    assert params["n"] == 1 and params["max_new_tokens"] == 3
    assert params["skip_special_tokens"]
    data = response.json()
    assert data["sglext"] == {
        "output_ids": [[100, 228, 356]],
        "sequence_scores": [-0.5],
    }
    assert data["choices"][0]["meta_info"]["sequence_score"] == -0.5
    assert "beam_results" not in data["choices"][0]["meta_info"]


def test_model_without_trie_keeps_native_beam_limits(client):
    http, manager, requests = client
    manager.model_config.hf_config.beam_trie_output_head = False
    manager.result = _result()
    second = manager.result["meta_info"]["beam_results"][1]
    second["meta_info"]["finish_reason"] = {"type": "stop", "matched": 357}
    response = http.post(
        "/v1/completions",
        json={"prompt": "hi", "beam_width": 4, "n": 2, "max_tokens": 9},
    )
    assert response.status_code == 200, response.text
    assert requests[0].sampling_params["max_new_tokens"] == 9
    choices = response.json()["choices"]
    assert [c["finish_reason"] for c in choices] == ["length", "stop"]
    assert choices[1]["matched_stop"] == 357


def test_batched_echo_and_prompt_usage(client):
    http, manager, _ = client
    manager.result = [_result(), _result("B")]
    response = http.post(
        "/v1/completions",
        json={
            "prompt": ["a", "b"],
            "echo": True,
            "beam_width": 8,
            "n": 2,
            "max_tokens": 3,
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert [c["text"] for c in data["choices"]] == ["aA0", "aA1", "bB0", "bB1"]
    assert data["sglext"]["sequence_scores"] == [-0.125, -0.75] * 2
    assert data["usage"]["prompt_tokens"] == 8
    assert data["usage"]["completion_tokens"] == 12


@pytest.mark.parametrize(
    "options, field",
    [
        ({"beam_width": 0}, "beam_width"),
        ({"beam_width": -1}, "beam_width"),
        ({"beam_width": True}, "beam_width"),
        ({"n": 5}, "beam_width"),
        ({"stream": True}, "stream"),
        ({"logit_bias": {"1": 3.0}}, "logit_bias"),
        ({"top_p": 0.9}, "top_p"),
        ({"temperature": 0}, "temperature"),
        ({"regex": "abc"}, "regex"),
        ({"stop": "END"}, "stop"),
        ({"min_tokens": 1}, "min_tokens"),
        ({"watermark": {"enabled": True}}, "watermark"),
        ({"max_tokens": 2}, "max_tokens"),
        ({"stop_token_ids": [100]}, "stop_token_ids"),
        ({"logprobs": 1}, "logprobs"),
    ],
)
def test_beam_validation(client, endpoint, options, field):
    http, _, requests = client
    path, prompt = endpoint
    response = http.post(path, json={**prompt, "beam_width": 4, **options})
    assert response.status_code == 400, response.text
    assert response.json()["code"] == 400
    assert field in response.json()["message"]
    assert not requests


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
