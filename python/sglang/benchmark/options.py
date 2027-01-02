"""Benchmark options shared by more than one benchmark entry.

Each group is a dataclass whose fields are the defaults. An entry inherits the
groups it uses, so its options stay flat attributes, and overrides a field or a
ClassVar to change a default or a choice list. ``add_cli_args`` is cooperative:
each group adds its flags, then calls ``super()``; ``TrafficArgs`` calls each
group's ``add_cli_args`` on its own parser instead of inheriting.
"""

import argparse
import dataclasses
import itertools
import random
from typing import ClassVar, Iterator, List, Optional, Tuple

import numpy as np

PROFILE_ACTIVITIES = ("CPU", "GPU", "CUDA_PROFILER", "ROCPROF", "XPU", "MLU")

GSP_ARGUMENT_GROUP = "generated-shared-prefix dataset arguments"


def argument_group(parser: argparse.ArgumentParser, title: str):
    """The parser's argument group with this title, created on first use."""
    for group in parser._action_groups:
        if group.title == title:
            return group
    return parser.add_argument_group(title)


class OptionGroup:
    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        pass

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        return cls(**{f.name: getattr(args, f.name) for f in dataclasses.fields(cls)})


@dataclasses.dataclass
class BatchRunArgs(OptionGroup):
    run_name: str = "default"
    batch_size: Tuple[int, ...] = (1,)
    input_len: Tuple[int, ...] = (1024,)
    output_len: Tuple[int, ...] = (16,)
    result_filename: str = "result.jsonl"

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--run-name", type=str, default=cls.run_name)
        parser.add_argument("--batch-size", type=int, nargs="+", default=cls.batch_size)
        parser.add_argument("--input-len", type=int, nargs="+", default=cls.input_len)
        parser.add_argument("--output-len", type=int, nargs="+", default=cls.output_len)
        parser.add_argument(
            "--result-filename",
            type=str,
            default=cls.result_filename,
            help="Store the results line by line in the JSON Line format to this file.",
        )
        super().add_cli_args(parser)


@dataclasses.dataclass
class ServerEndpointArgs(OptionGroup):
    base_url: Optional[str] = None

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--base-url",
            type=str,
            default=cls.base_url,
            help="Base URL of the server to benchmark.",
        )
        super().add_cli_args(parser)


@dataclasses.dataclass
class ServerProfileArgs(OptionGroup):
    profile: bool = False
    profile_activities: Tuple[str, ...] = ("CPU", "GPU")
    profile_start_step: Optional[int] = None
    profile_steps: Optional[int] = None
    profile_by_stage: bool = False
    profile_detailed_annotations: bool = False
    profile_output_dir: Optional[str] = None
    profile_prefix: Optional[str] = None

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--profile",
            action="store_true",
            default=cls.profile,
            help="Profile the server during the run (POST /start_profile).",
        )
        parser.add_argument(
            "--profile-activities",
            type=str,
            nargs="+",
            default=list(cls.profile_activities),
            # MEM is a server-side memory snapshot, not a profiler activity.
            choices=[*PROFILE_ACTIVITIES, "MEM"],
            help="Profiler activities to capture: CPU, GPU, XPU, MLU, CUDA_PROFILER, ROCPROF, MEM "
            "(MEM dumps a torch.cuda.memory snapshot, viewable at https://pytorch.org/memory_viz).",
        )
        parser.add_argument(
            "--profile-start-step",
            type=int,
            default=cls.profile_start_step,
            help="Start profiling after this many forward steps. Useful for warmup.",
        )
        parser.add_argument(
            "--profile-steps",
            type=int,
            default=cls.profile_steps,
            help="Number of forward steps to profile.",
        )
        parser.add_argument(
            "--profile-by-stage", action="store_true", default=cls.profile_by_stage
        )
        parser.add_argument(
            "--profile-detailed-annotations",
            action="store_true",
            default=cls.profile_detailed_annotations,
            help="Ask the server to fold per-step request and KV-length aggregates "
            "into the trace's step[...] markers (detailed_annotations in /start_profile).",
        )
        parser.add_argument(
            "--profile-output-dir",
            type=str,
            default=cls.profile_output_dir,
            help="Output directory for profile traces.",
        )
        parser.add_argument(
            "--profile-prefix",
            type=str,
            default=cls.profile_prefix,
            help="Prefix for profile trace filenames.",
        )
        super().add_cli_args(parser)


@dataclasses.dataclass
class LoraArgs(OptionGroup):
    lora_name: Optional[List[str]] = None
    lora_request_distribution: str = "uniform"
    lora_zipf_alpha: float = 1.5

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--lora-name",
            type=str,
            nargs="*",
            default=cls.lora_name,
            help="Name(s) of pre-loaded LoRA adapter(s) to apply. The server must "
            "be launched with --enable-lora and --lora-paths <name>=<path> for "
            "each name. With several names, each request samples one per "
            "--lora-request-distribution.",
        )
        parser.add_argument(
            "--lora-request-distribution",
            type=str,
            default=cls.lora_request_distribution,
            choices=["uniform", "distinct", "skewed"],
            help="How to sample a LoRA adapter per request when more than one "
            "is listed in --lora-name. 'uniform' picks uniformly at random, "
            "'distinct' round-robins so consecutive requests get different "
            "adapters, 'skewed' samples from a Zipf distribution over "
            "--lora-name (see --lora-zipf-alpha).",
        )
        parser.add_argument(
            "--lora-zipf-alpha",
            type=float,
            default=cls.lora_zipf_alpha,
            help="Zipf exponent for 'skewed' LoRA sampling: the number of "
            "requests to adapter i is alpha times the number to adapter i+1. "
            "Must be > 1. Only used when --lora-request-distribution=skewed.",
        )
        super().add_cli_args(parser)

    def validate_lora(self) -> None:
        if self.lora_request_distribution in ("distinct", "skewed"):
            assert self.lora_name is not None and len(self.lora_name) > 1, (
                "More than 1 LoRA adapter must be specified via --lora-name to use "
                "'distinct' or 'skewed' request distribution."
            )
        assert self.lora_zipf_alpha > 1, (
            f"Got invalid value for --lora-zipf-alpha of {self.lora_zipf_alpha}. "
            "It must be greater than 1."
        )

    def sample_lora_names(self, *, seed: int) -> Iterator[str]:
        """Sample adapters independently of dataset preparation and request timing."""
        names = self.lora_name
        if self.lora_request_distribution == "uniform":
            # Avoid replaying dataset sampling seeded with the same integer.
            rng = random.Random(f"lora-uniform:{seed}")
            while True:
                yield rng.choice(names)
        elif self.lora_request_distribution == "distinct":
            yield from itertools.cycle(names)
        elif self.lora_request_distribution == "skewed":
            # Separate LoRA draws from get_request's globally seeded NumPy stream.
            rng = np.random.default_rng([seed, 1])
            weights = np.array([self.lora_zipf_alpha**-i for i in range(len(names))])
            probs = weights / np.sum(weights)
            while True:
                yield rng.choice(names, p=probs)
        else:
            raise ValueError(
                "Unexpected lora_request_distribution: "
                f"{self.lora_request_distribution!r}"
            )


@dataclasses.dataclass
class RequestArgs(OptionGroup):
    return_logprob: bool = False
    disable_ignore_eos: bool = False
    temperature: float = 0.0
    fake_prefill: bool = False

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--return-logprob",
            action="store_true",
            default=cls.return_logprob,
            help="Return logprob.",
        )
        parser.add_argument(
            "--disable-ignore-eos",
            action="store_true",
            default=cls.disable_ignore_eos,
            help="Let requests stop at EOS or stop tokens instead of sending "
            "ignore_eos=true, for real prompts such as sharegpt or custom.",
        )
        parser.add_argument(
            "--temperature",
            type=float,
            default=cls.temperature,
            help="Sampling temperature.",
        )
        parser.add_argument(
            "--fake-prefill",
            action="store_true",
            default=cls.fake_prefill,
            help="Enable fake prefill mode for decode-only benchmarking. "
            "Use with a decode server running --disaggregation-transfer-backend fake "
            "to benchmark pure decode performance without a real prefill node.",
        )
        super().add_cli_args(parser)


@dataclasses.dataclass
class DatasetArgs(OptionGroup):
    dataset_name: str = "sharegpt"
    dataset_path: str = ""
    seed: int = 42
    apply_chat_template: bool = False
    gsp_num_groups: int = 64
    gsp_system_prompt_len: int = 2048
    gsp_question_len: int = 128
    gsp_output_len: int = 256

    DATASET_NAMES: ClassVar[Tuple[str, ...]] = (
        "agentic-trace",
        "sharegpt",
        "custom",
        "openai",
        "random",
        "random-ids",
        "generated-shared-prefix",
        "mmmu",
        "image",
        "mooncake",
        "longbench_v2",
        "speed-bench",
        "timed-trace",
    )
    DATASET_NAME_HELP: ClassVar[str] = (
        "Name of the dataset to benchmark on. timed-trace is implemented "
        "by the Rust client only (--rust-client)."
    )

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        # Added on the parser itself, not a group: a parser subclass may
        # override add_argument to extend these choices.
        parser.add_argument(
            "--dataset-name",
            type=str,
            default=cls.dataset_name,
            choices=list(cls.DATASET_NAMES),
            help=cls.DATASET_NAME_HELP,
        )
        parser.add_argument(
            "--dataset-path",
            type=str,
            default=cls.dataset_path,
            help="Path to the dataset.",
        )
        parser.add_argument(
            "--seed", type=int, default=cls.seed, help="The random seed."
        )
        parser.add_argument(
            "--apply-chat-template",
            action="store_true",
            default=cls.apply_chat_template,
            help="Format each text prompt as a user message through the "
            "model's chat template.",
        )
        gsp = argument_group(parser, GSP_ARGUMENT_GROUP)
        gsp.add_argument(
            "--gsp-num-groups",
            type=int,
            default=cls.gsp_num_groups,
            help="Number of system prompt groups for generated-shared-prefix dataset",
        )
        gsp.add_argument(
            "--gsp-system-prompt-len",
            type=int,
            default=cls.gsp_system_prompt_len,
            help="Target length in tokens for system prompts in generated-shared-prefix dataset",
        )
        gsp.add_argument(
            "--gsp-question-len",
            type=int,
            default=cls.gsp_question_len,
            help="Target length in tokens for questions in generated-shared-prefix dataset",
        )
        gsp.add_argument(
            "--gsp-output-len",
            type=int,
            default=cls.gsp_output_len,
            help="Target length in tokens for outputs in generated-shared-prefix dataset",
        )
        super().add_cli_args(parser)
