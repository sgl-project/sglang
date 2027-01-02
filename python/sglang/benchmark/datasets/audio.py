import io
import random
import wave
from argparse import Namespace
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import pybase64
from transformers import AutoProcessor

from sglang.benchmark.datasets.common import (
    BaseDataset,
    DatasetRow,
    compute_random_lens,
    gen_mm_prompt,
)
from sglang.benchmark.utils import get_processor

SUPPORTED_AUDIO_BACKENDS = (
    "sglang",
    "sglang-native",
    "sglang-oai-chat",
    "vllm-chat",
    "lmdeploy-chat",
)
AUDIO_CONTENTS = ("random", "silence")


@dataclass
class AudioDataset(BaseDataset):
    num_requests: int
    audio_count: int
    input_len: int
    output_len: int
    range_ratio: float
    audio_content: str
    audio_duration: float
    sample_rate: int
    backend: str
    random_audio_count: bool
    seed: int

    @classmethod
    def from_args(cls, args: Namespace) -> "AudioDataset":
        return cls(
            num_requests=args.num_prompts,
            audio_count=args.audio_count,
            input_len=args.random_input_len,
            output_len=args.random_output_len,
            range_ratio=args.random_range_ratio,
            audio_content=args.audio_content,
            audio_duration=args.audio_duration,
            sample_rate=args.audio_sample_rate,
            backend=args.backend,
            random_audio_count=args.random_audio_count,
            seed=args.seed,
        )

    def load(self, tokenizer=None, model_id=None) -> List[DatasetRow]:
        processor = get_processor(model_id)
        # Processor initialization may consume global RNG state. Reset it here so
        # --seed fixes the generated prompts and clip contents.
        random.seed(self.seed)
        np.random.seed(self.seed)
        return sample_audio_requests(
            num_requests=self.num_requests,
            audio_count=self.audio_count,
            input_len=self.input_len,
            output_len=self.output_len,
            range_ratio=self.range_ratio,
            processor=processor,
            audio_content=self.audio_content,
            audio_duration=self.audio_duration,
            sample_rate=self.sample_rate,
            backend=self.backend,
            random_audio_count=self.random_audio_count,
        )


def encode_wav_pcm16(samples: np.ndarray, sample_rate: int) -> bytes:
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())
    return buf.getvalue()


def gen_audio_data_uri(
    audio_content: str, audio_duration: float, sample_rate: int
) -> Tuple[np.ndarray, str, int]:
    if audio_content not in AUDIO_CONTENTS:
        raise ValueError(
            f"Unsupported audio content: {audio_content}. "
            f"Choose from {', '.join(AUDIO_CONTENTS)}."
        )
    if audio_duration <= 0:
        raise ValueError(f"audio_duration must be > 0, got {audio_duration}.")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}.")

    num_samples = max(int(audio_duration * sample_rate), 1)
    if audio_content == "silence":
        samples = np.zeros(num_samples, dtype=np.float32)
    else:
        t = np.arange(num_samples, dtype=np.float32) / sample_rate
        freq = np.random.uniform(200.0, 2000.0)
        tone = np.sin(2.0 * np.pi * freq * t)
        noise = np.random.uniform(-0.1, 0.1, size=num_samples).astype(np.float32)
        samples = (0.3 * tone + noise).astype(np.float32)

    wav_bytes = encode_wav_pcm16(samples, sample_rate)
    encoded = pybase64.b64encode(wav_bytes).decode("utf-8")
    data_uri = f"data:audio/wav;base64,{encoded}"
    return samples, data_uri, len(data_uri.encode("utf-8"))


def _processor_tokenizer(processor: Any) -> Any:
    if hasattr(processor, "tokenizer"):
        return processor.tokenizer
    return processor


def _input_ids_len(input_ids: Any) -> int:
    if isinstance(input_ids, (list, tuple)):
        if input_ids and isinstance(input_ids[0], (list, tuple)):
            return len(input_ids[0])
        return len(input_ids)
    return int(input_ids.numel())


def _count_processor_tokens(
    processor: AutoProcessor,
    prompt_str: str,
    audios: List[np.ndarray],
    sample_rate: int,
) -> Optional[int]:
    attempts = (
        {
            "text": [prompt_str],
            "audio": audios,
            "sampling_rate": sample_rate,
            "padding": False,
            "return_tensors": "pt",
        },
        {
            "text": [prompt_str],
            "audios": audios,
            "sampling_rate": sample_rate,
            "padding": False,
            "return_tensors": "pt",
        },
        {
            "text": [prompt_str],
            "audio": audios,
            "padding": False,
            "return_tensors": "pt",
        },
        {
            "text": prompt_str,
            "audio": audios,
            "sampling_rate": sample_rate,
            "return_tensors": "pt",
        },
    )
    for kwargs in attempts:
        try:
            result = processor(**kwargs)
            return _input_ids_len(result["input_ids"])
        except Exception:
            continue
    return None


def count_audio_prompt_tokens(
    text_prompt: str,
    audios: List[np.ndarray],
    processor: AutoProcessor,
    sample_rate: int,
) -> Tuple[str, int, int]:
    try:
        content_items = [{"type": "audio", "audio": audio} for audio in audios]
        content_items.append({"type": "text", "text": text_prompt})
        prompt_str = processor.apply_chat_template(
            [{"role": "user", "content": content_items}],
            add_generation_prompt=True,
            tokenize=False,
        )
    except Exception as e:
        print(f"Error applying chat template: {e}, fallback to <audio> tag")
        if type(processor).__name__ == "MiniCPMOProcessor":
            prompt_str = f"(<audio>./</audio>){text_prompt}"
        else:
            prompt_str = f"<audio>{text_prompt}"

    prompt_len = _count_processor_tokens(processor, prompt_str, audios, sample_rate)
    tokenizer = _processor_tokenizer(processor)
    if prompt_len is None:
        prompt_len = len(tokenizer.encode(prompt_str))

    try:
        text_only_prompt = processor.apply_chat_template(
            [{"role": "user", "content": text_prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
        text_prompt_len = len(tokenizer.encode(text_only_prompt))
    except Exception:
        text_prompt_len = len(tokenizer.encode(text_prompt))

    return prompt_str, prompt_len, text_prompt_len


def create_audio_data_row(
    text_prompt: str,
    audios: List[np.ndarray],
    audios_base64: List[str],
    output_len: int,
    processor: AutoProcessor,
    sample_rate: int,
    backend: str,
) -> DatasetRow:
    if backend not in SUPPORTED_AUDIO_BACKENDS:
        raise ValueError(
            f"Audio dataset only supports backends: {SUPPORTED_AUDIO_BACKENDS}, "
            f"got '{backend}'."
        )

    prompt_str, prompt_len, text_prompt_len = count_audio_prompt_tokens(
        text_prompt, audios, processor, sample_rate
    )
    audio_prompt_len = max(prompt_len - text_prompt_len, 0)
    # Chat-completions backends apply their own chat template, so send raw text.
    # Native SGLang /generate does not apply a template and needs the audio
    # placeholder-bearing prompt generated by the processor.
    use_raw_prompt = backend in ("sglang-oai-chat", "vllm-chat", "lmdeploy-chat")

    return DatasetRow(
        prompt=text_prompt if use_raw_prompt else prompt_str,
        prompt_len=prompt_len,
        output_len=output_len,
        text_prompt_len=text_prompt_len,
        audio_prompt_len=audio_prompt_len,
        audio_data=audios_base64,
    )


def sample_audio_requests(
    num_requests: int,
    audio_count: int,
    input_len: int,
    output_len: int,
    range_ratio: float,
    processor: AutoProcessor,
    audio_content: str,
    audio_duration: float,
    sample_rate: int,
    backend: str,
    random_audio_count: bool = False,
) -> List[DatasetRow]:
    if audio_count < 1:
        raise ValueError(f"audio_count must be >= 1, got {audio_count}.")
    if audio_content not in AUDIO_CONTENTS:
        raise ValueError(
            f"Unsupported audio content: {audio_content}. "
            f"Choose from {', '.join(AUDIO_CONTENTS)}."
        )

    if random_audio_count:
        audio_counts = np.random.randint(1, audio_count + 1, size=num_requests)
    else:
        audio_counts = np.full(num_requests, audio_count)
    total_audios = int(np.sum(audio_counts))

    input_lens = compute_random_lens(
        full_len=input_len, range_ratio=range_ratio, num=num_requests
    )
    output_lens = compute_random_lens(
        full_len=output_len, range_ratio=range_ratio, num=num_requests
    )

    tokenizer = _processor_tokenizer(processor)
    audio_pad_id = (
        processor.audio_token_id if hasattr(processor, "audio_token_id") else None
    )

    dataset: List[DatasetRow] = []
    total_audio_bytes = 0
    for i in range(num_requests):
        request_audio_count = int(audio_counts[i])
        text_prompt = gen_mm_prompt(tokenizer, audio_pad_id, int(input_lens[i]))
        generated = [
            gen_audio_data_uri(audio_content, audio_duration, sample_rate)
            for _ in range(request_audio_count)
        ]
        audios, audios_base64, audios_bytes = zip(*generated)
        total_audio_bytes += sum(audios_bytes)
        dataset.append(
            create_audio_data_row(
                text_prompt,
                list(audios),
                list(audios_base64),
                int(output_lens[i]),
                processor,
                sample_rate,
                backend,
            )
        )

    print(f"#Input tokens: {np.sum([x.prompt_len for x in dataset])}")
    print(f"#Output tokens: {np.sum([x.output_len for x in dataset])}")
    print(f"#Total audio clips: {total_audios}")
    if random_audio_count:
        print(
            f"#Audio clips per request: min={np.min(audio_counts)}, "
            f"max={np.max(audio_counts)}, mean={np.mean(audio_counts):.2f}"
        )
    else:
        print(f"#Audio clips per request: {audio_count} (fixed)")
    print(
        f"#Audio duration: {audio_duration:.3f}s at {sample_rate} Hz, "
        f"content={audio_content}"
    )

    text_prompt_lens = np.array([r.text_prompt_len for r in dataset])
    audio_prompt_lens = np.array([r.audio_prompt_len for r in dataset])
    print("\n=== Token Breakdown (per request avg / total) ===")
    print(
        f"  Text prompt tokens (with chat template): "
        f"avg={np.mean(text_prompt_lens):.1f}, total={np.sum(text_prompt_lens)}"
    )
    print(
        f"  Audio tokens: avg={np.mean(audio_prompt_lens):.1f}, "
        f"total={np.sum(audio_prompt_lens)}"
    )
    print(
        f"\nCreated {len(dataset)} {audio_content} wav clips with average "
        f"{total_audio_bytes // max(num_requests, 1)} bytes per request"
    )
    return dataset
