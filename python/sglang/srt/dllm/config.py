from typing import Any

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.server_args import ServerArgs


def _require_positive_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"dLLM {name} must be a positive integer, got {value!r}")


def uses_multi_block_prefill(config: Any) -> bool:
    return (
        not config.requires_separate_context_encoding
        and config.prefill_block_size > config.block_size
    )


def _validate_multi_block_prefill_backend(
    *, block_size: int, prefill_block_size: int, prefill_attention_backend: str
) -> None:
    if prefill_block_size > block_size and prefill_attention_backend != "flashinfer":
        raise ValueError(
            "dLLM multi-block prefill currently requires the FlashInfer "
            "prefill attention backend: "
            f"{prefill_block_size=}, {block_size=}, "
            f"{prefill_attention_backend=}"
        )


class DllmConfig:
    def __init__(
        self,
        algorithm: str,
        algorithm_config: dict[str, Any],
        block_size: int,
        mask_id: int,
        max_running_requests: int,
        first_done_first_out_mode: bool = False,
        requires_separate_context_encoding: bool = False,
        capture_input_preparation: bool = False,
        delete_token_id: int | None = None,
        split_token_id: int | None = None,
        prefill_block_size: int | None = None,
    ):
        self.algorithm = algorithm
        self.algorithm_config = algorithm_config
        self.block_size = block_size
        self.prefill_block_size = (
            block_size if prefill_block_size is None else prefill_block_size
        )
        self.mask_id = mask_id
        self.max_running_requests = max_running_requests
        self.first_done_first_out_mode = first_done_first_out_mode
        self.requires_separate_context_encoding = requires_separate_context_encoding
        self.capture_input_preparation = capture_input_preparation
        self.delete_token_id = delete_token_id
        self.split_token_id = split_token_id

    @property
    def uses_multi_block_prefill(self) -> bool:
        return uses_multi_block_prefill(self)

    def validate_request(self, req) -> str | None:
        from sglang.srt.dllm.algorithm import get_algorithm_cls

        return get_algorithm_cls(self.algorithm).validate_request(req)

    @staticmethod
    def from_server_args(
        server_args: ServerArgs,
    ):

        cfg = resolving_view(server_args)
        if cfg.dllm_algorithm is None:
            return None

        model_config = ModelConfig.from_server_args(
            server_args,
            model_path=cfg.model_path,
            model_revision=cfg.revision,
        )
        DLLM_PARAMS = {
            "LLaDA2MoeModelLM": {"block_size": 32, "mask_id": 156895},
            "SDARForCausalLM": {"block_size": 4, "mask_id": 151669},
            "SDARMoeForCausalLM": {"block_size": 4, "mask_id": 151669},
            "DiffusionGemmaForBlockDiffusion": {
                "block_size": getattr(model_config.hf_config, "canvas_length", 256),
                "mask_id": -1,
                "algorithm": "Gemma4Renoise",
            },
        }

        architectures = getattr(model_config.hf_config, "architectures", None) or []
        if not architectures:
            raise RuntimeError("The model config does not declare an architecture")
        arch = architectures[0]
        # Other models may not define these diffusion config fields.
        if arch == "NemotronLabsDiffusionModel":
            mask_id = model_config.hf_config.mask_token_id
            vocab_size = model_config.vocab_size
            if isinstance(mask_id, bool) or not isinstance(mask_id, int):
                raise ValueError(
                    f"mask_token_id must be an integer token ID, got {mask_id!r}"
                )
            if vocab_size < 2:
                raise ValueError(
                    "NemotronLabsDiffusionModel requires vocab_size >= 2 so at "
                    f"least one non-mask token exists, got {vocab_size}"
                )
            if not 0 <= mask_id < vocab_size:
                raise ValueError(
                    "mask_token_id must be within the model vocabulary "
                    f"[0, {vocab_size}), got {mask_id}"
                )
            DLLM_PARAMS[arch] = {
                "block_size": model_config.hf_config.block_size,
                "mask_id": mask_id,
                "algorithm": "NemotronFastDiffuser",
            }
        if arch in DLLM_PARAMS:
            params = DLLM_PARAMS[arch]
            block_size = params["block_size"]
            mask_id = params["mask_id"]
        else:
            raise RuntimeError(f"Unknown diffusion LLM: {arch}")

        from sglang.srt.dllm.algorithm import get_algorithm_cls

        algorithm_cls = get_algorithm_cls(cfg.dllm_algorithm)
        required_algorithm = params.get("algorithm")
        if required_algorithm is not None and required_algorithm != cfg.dllm_algorithm:
            raise ValueError(
                f"{arch} requires the {required_algorithm} diffusion algorithm"
            )
        if (
            algorithm_cls.supported_architectures
            and arch not in algorithm_cls.supported_architectures
        ):
            raise ValueError(
                f"{cfg.dllm_algorithm} does not support model architecture {arch}"
            )

        delete_token_id = None
        split_token_id = None
        if cfg.dllm_algorithm == "JointThresholdInDel":
            delete_token_id = getattr(model_config.hf_config, "delete_token_id", None)
            split_token_id = getattr(model_config.hf_config, "split_token_id", None)

            if delete_token_id is None or split_token_id is None:
                override_example = (
                    '{"delete_token_id": 156930, "split_token_id": 156931}'
                )
                raise RuntimeError(
                    "JointThresholdInDel is not supported for checkpoint "
                    f"{cfg.model_path!r}: the checkpoint must declare both "
                    "delete_token_id and split_token_id. Use a checkpoint with "
                    "explicit Insert/Delete support. If you are certain this "
                    "checkpoint was trained for Insert/Delete decoding, declare the "
                    "correct token IDs in config.json or pass them with "
                    "`--json-model-override-args "
                    f"'{override_example}'`. "
                    "Use the token IDs defined by your checkpoint."
                )

            vocab_size = model_config.vocab_size
            for token_name, token_id in (
                ("delete_token_id", delete_token_id),
                ("split_token_id", split_token_id),
            ):
                if isinstance(token_id, bool) or not isinstance(token_id, int):
                    raise ValueError(
                        f"{token_name} must be an integer token ID, got {token_id!r}"
                    )
                if not 0 <= token_id < vocab_size:
                    raise ValueError(
                        f"{token_name} must be within the model vocabulary "
                        f"[0, {vocab_size}), got {token_id}"
                    )

            if len({mask_id, delete_token_id, split_token_id}) != 3:
                raise ValueError(
                    "JointThresholdInDel token IDs must be distinct, got "
                    f"mask_id={mask_id}, delete_token_id={delete_token_id}, "
                    f"split_token_id={split_token_id}"
                )

        max_running_requests = (
            1 if cfg.max_running_requests is None else cfg.max_running_requests
        )

        algorithm_config = {}
        if cfg.dllm_algorithm_config is not None:
            try:
                import yaml
            except ImportError:
                raise ImportError(
                    "Please install PyYAML to use YAML config files. "
                    "`pip install pyyaml`"
                )
            with open(cfg.dllm_algorithm_config, "r") as f:
                loaded = yaml.safe_load(f)
            algorithm_config = {} if loaded is None else loaded

            if not isinstance(algorithm_config, dict):
                raise ValueError("The dLLM algorithm config must be a YAML mapping")

            # Parse common algorithm configurations
            block_size = algorithm_config.get("block_size", block_size)

        algorithm_cls.validate_block_size(block_size)

        # Preserve the previous fixed-block behavior unless the user explicitly
        # opts into larger prefill chunks.
        prefill_block_size = algorithm_config.get("prefill_block_size", block_size)
        if cfg.dllm_prefill_block_size is not None:
            prefill_block_size = cfg.dllm_prefill_block_size
        _require_positive_int("prefill_block_size", prefill_block_size)
        if prefill_block_size < block_size or prefill_block_size % block_size != 0:
            raise ValueError(
                "dllm prefill_block_size must be a positive multiple of block_size "
                f"and no smaller than it: {prefill_block_size=}, {block_size=}"
            )
        # Separate context encoding prefills the whole unaligned context in one
        # causal pass, bounded only by the prefill token budget, so a
        # block-multiple prefill size has nothing to configure.
        if (
            algorithm_cls.requires_separate_context_encoding
            and prefill_block_size != block_size
        ):
            raise ValueError(
                f"{cfg.dllm_algorithm} encodes context separately and does not "
                f"support a dLLM prefill_block_size: {prefill_block_size=}, "
                f"{block_size=}"
            )

        # Each dLLM step needs one complete block, so reject smaller budgets
        # to avoid unschedulable requests and scheduler livelock.
        if cfg.max_prefill_tokens is not None and block_size > cfg.max_prefill_tokens:
            raise ValueError(
                f"{cfg.dllm_algorithm} block_size ({block_size}) exceeds "
                f"max_prefill_tokens ({cfg.max_prefill_tokens})"
            )

        if arch == "NemotronLabsDiffusionModel":
            min_capacity = block_size + 8
            if model_config.context_len < min_capacity:
                raise ValueError(
                    f"NemotronFastDiffuser context_len ({model_config.context_len}) "
                    f"leaves no prompt headroom for block_size ({block_size}), "
                    f"requires at least {min_capacity} tokens"
                )
            if cfg.max_total_tokens is not None and cfg.max_total_tokens < min_capacity:
                raise ValueError(
                    f"NemotronFastDiffuser max_total_tokens ({cfg.max_total_tokens}) "
                    f"leaves no prompt headroom for block_size ({block_size}), "
                    f"requires at least {min_capacity} tokens"
                )
            algorithm_cls.validate_algorithm_config(algorithm_config)

        checkpoint_block_size = getattr(model_config.hf_config, "block_size", None)
        if (
            getattr(model_config.hf_config, "expert_capacity", None) is not None
            and block_size != checkpoint_block_size
        ):
            raise ValueError(
                "LLaDA2 block routing requires the dLLM block size to match the "
                f"checkpoint block_size ({checkpoint_block_size}), got {block_size}. "
                "Remove the block_size override from --dllm-algorithm-config or "
                "set it to the checkpoint value."
            )

        return DllmConfig(
            algorithm=cfg.dllm_algorithm,
            algorithm_config=algorithm_config,
            block_size=block_size,
            mask_id=mask_id,
            max_running_requests=max_running_requests,
            first_done_first_out_mode=cfg.dllm_fdfo,
            requires_separate_context_encoding=(
                algorithm_cls.requires_separate_context_encoding
            ),
            capture_input_preparation=(
                algorithm_cls.capture_input_preparation
                and algorithm_config.get("capture_input_preparation", True)
            ),
            delete_token_id=delete_token_id,
            split_token_id=split_token_id,
            prefill_block_size=prefill_block_size,
        )
