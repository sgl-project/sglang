import importlib
from collections.abc import Iterator, Mapping
from typing import Dict, Tuple, Type

from sglang.benchmark.datasets.common import BaseDataset, DatasetRow

_DATASET_SPECS: Dict[str, Tuple[str, str]] = {
    "agentic-trace": ("agentic_trace", "AgenticTraceDataset"),
    "sharegpt": ("sharegpt", "ShareGPTDataset"),
    "custom": ("custom", "CustomDataset"),
    "openai": ("openai_dataset", "OpenAIDataset"),
    # TODO: "random" vs "random-ids" should be a flag (e.g. --random-source=sharegpt|integers),
    # not two separate dataset names sharing the same class.
    "random": ("random", "RandomDataset"),
    "random-ids": ("random", "RandomDataset"),
    "generated-shared-prefix": (
        "generated_shared_prefix",
        "GeneratedSharedPrefixDataset",
    ),
    "mmmu": ("mmmu", "MMMUDataset"),
    "image": ("image", "ImageDataset"),
    "mooncake": ("mooncake", "MooncakeDataset"),
    "longbench_v2": ("longbench_v2", "LongBenchV2Dataset"),
    "speed-bench": ("speed_bench", "SpeedBenchDataset"),
}


class _LazyDatasetMapping(Mapping[str, Type[BaseDataset]]):
    """Dataset registry that imports each dataset module on first lookup."""

    def __init__(self, specs: Mapping[str, Tuple[str, str]]) -> None:
        self._specs = specs
        self._cache: Dict[str, Type[BaseDataset]] = {}

    def __getitem__(self, key: str) -> Type[BaseDataset]:
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        module_name, class_name = self._specs[key]
        module = importlib.import_module(f"{__name__}.{module_name}")
        dataset_cls: Type[BaseDataset] = getattr(module, class_name)
        self._cache[key] = dataset_cls
        return dataset_cls

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, key: object) -> bool:
        return key in self._specs


DATASET_MAPPING: Mapping[str, Type[BaseDataset]] = _LazyDatasetMapping(_DATASET_SPECS)

DATASET_RESULT_ARG_KEYS: Dict[str, Tuple[str, ...]] = {
    "agentic-trace": ("sharegpt_output_len",),
    "autobench": ("sharegpt_output_len",),
    "sharegpt": ("sharegpt_output_len",),
    "custom": ("sharegpt_output_len",),
    "openai": ("sharegpt_output_len",),
    "longbench_v2": ("sharegpt_output_len",),
    "random": ("random_input_len", "random_output_len", "random_range_ratio"),
    "random-ids": ("random_input_len", "random_output_len", "random_range_ratio"),
    "generated-shared-prefix": (
        "gsp_num_groups",
        "gsp_prompts_per_group",
        "gsp_system_prompt_len",
        "gsp_question_len",
        "gsp_output_len",
        "gsp_range_ratio",
        "gsp_group_distribution",
        "gsp_zipf_alpha",
    ),
    "mmmu": ("random_output_len",),
    "image": ("random_input_len", "random_output_len", "random_range_ratio"),
}


def get_dataset(args, tokenizer, model_id=None):
    dataset_name = args.dataset_name
    if dataset_name.startswith("random") and dataset_name not in DATASET_MAPPING:
        dataset_name = "random-ids"

    if dataset_name not in DATASET_MAPPING:
        raise ValueError(f"Unknown dataset: {args.dataset_name}")

    dataset_cls = DATASET_MAPPING[dataset_name]
    dataset = dataset_cls.from_args(args)
    return dataset.load(tokenizer=tokenizer, model_id=model_id)


__all__ = [
    "DATASET_MAPPING",
    "DATASET_RESULT_ARG_KEYS",
    "DatasetRow",
    "get_dataset",
]
