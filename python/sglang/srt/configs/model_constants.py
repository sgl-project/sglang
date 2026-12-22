"""Lightweight stdlib-only constants and math helpers shared across config,
arg-group, quantization, and entrypoint modules without triggering heavy imports."""

INKLING2_ARCHS = (
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
)

ERNIE5_5_MOE_ARCH = "Ernie5_5_MoeForCausalLM"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

QWEN4_MODEL_TYPES = ("qwen4_moe", "qwen4")

E2M1_MAX = 6.0

SCHEDULER_PIDS_ARG = "scheduler_pids"


def divide(numerator: int, denominator: int) -> int:
    assert numerator % denominator == 0, (
        f"{numerator} is not divisible by {denominator}"
    )
    return numerator // denominator
