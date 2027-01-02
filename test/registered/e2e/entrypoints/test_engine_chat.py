import asyncio
import sys

import pytest
from transformers import AutoTokenizer

import sglang as sgl
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=70, stage="base-b", runner_config="1-gpu-small")


def test_offline_chat_matches_template_and_engine_generation():
    path = "HuggingFaceTB/SmolLM2-135M-Instruct"
    chats = [
        [{"role": "user", "content": "Name a musical instrument."}],
        [
            {"role": "user", "content": "What is two plus two?"},
            {"role": "assistant", "content": "Four."},
            {"role": "user", "content": "Now double it."},
        ],
    ]
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokens = tokenizer.apply_chat_template(
        chats, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    with sgl.Engine(
        model_path=path,
        context_length=256,
        max_total_tokens=1024,
        max_running_requests=8,
        mem_fraction_static=0.5,
        disable_decode_cuda_graph=True,
        disable_prefill_cuda_graph=True,
    ) as engine:
        expected = engine.generate(
            input_ids=tokens, sampling_params={"temperature": 0, "max_new_tokens": 8}
        )
        options = dict(
            temperature=0, max_completion_tokens=8, return_prompt_token_ids=True
        )
        batch = engine.chat(chats, **options)
        assert [out["output_ids"] for out in batch] == [
            out["output_ids"] for out in expected
        ]
        assert [out["prompt_token_ids"] for out in batch] == tokens
        one = engine.loop.run_until_complete(engine.async_chat(chats[1], **options))
        assert one["output_ids"] == batch[1]["output_ids"]

        async def stream_one():
            stream = await engine.async_chat(
                chats[1], stream=True, temperature=0, max_completion_tokens=8
            )
            return [event["text"] async for event in stream]

        assert engine.loop.run_until_complete(stream_one())[-1] == one["text"]
        by_index = {}
        for event in engine.chat(
            chats, temperature=0, max_completion_tokens=8, stream=True
        ):
            by_index[event["index"]] = event["text"]
        assert [by_index[i] for i in range(len(chats))] == [
            out["text"] for out in batch
        ]

        repeated = engine.chat(chats, n=2, **options)
        expected_text = [out["text"] for out in batch for _ in range(2)]
        assert [out["text"] for out in repeated] == expected_text
        by_index.clear()
        for event in engine.chat(
            chats, n=2, temperature=0, max_completion_tokens=8, stream=True
        ):
            by_index[event["index"]] = event["text"]
        assert [by_index[i] for i in range(4)] == expected_text

        async def wait_until_idle():
            while engine.tokenizer_manager.rid_to_state:
                await asyncio.sleep(0.01)

        # Stop reading early for both single and parallel samples.
        for n in (1, 2):
            stream = engine.chat(
                chats, n=n, temperature=0, max_completion_tokens=32, stream=True
            )
            next(stream)
            stream.close()
            engine.loop.run_until_complete(
                asyncio.wait_for(wait_until_idle(), timeout=10)
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
