import json

from sglang_simulator.dataset.autobench import (
    AutoBenchmarkDataset,
    sample_autobench_requests,
)


class _Tokenizer:
    def __init__(self, messages):
        self.messages = messages
        self.calls = 0

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, return_dict=False
    ):
        assert messages == self.messages
        assert tokenize and add_generation_prompt and not return_dict
        self.calls += 1
        return [42, 17, 23]


def test_autobench_generate_replays_chat_as_token_ids(tmp_path):
    messages = [{"role": "user", "content": "hello"}]
    path = tmp_path / "trace.jsonl"
    path.write_text(
        json.dumps({"messages": messages, "timestamp": 150, "output_len": 3})
        + "\n"
        + json.dumps({"prompt": [99, 100], "timestamp": 175, "output_len": 4})
        + "\n",
        encoding="utf-8",
    )
    tokenizer = _Tokenizer(messages)
    chat, raw = AutoBenchmarkDataset(str(path), 0, None).load(tokenizer)
    assert chat.prompt == [42, 17, 23]
    assert (chat.prompt_len, chat.output_len, chat.timestamp) == (3, 3, 150)
    assert raw.prompt == [99, 100]
    assert (raw.prompt_len, raw.output_len, raw.timestamp) == (2, 4, 175)
    assert tokenizer.calls == 1

    original, _ = sample_autobench_requests(str(path), 0, tokenizer)
    assert original.prompt == messages
