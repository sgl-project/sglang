"""DeepSeek-V4.1 SM90 optimizations: one switch and the subsystems it turns on.

``SGLANG_OPT_DSV41_SM90`` turns on the H20-tuned DeepSeek-V4.1 paths. While it is
off, or for another model or another architecture, the set is empty and every
caller keeps the upstream path. ``SGLANG_OPT_DSV41_SM90_DISABLE`` drops subsystems
by name (triage, ablations); ``SGLANG_OPT_DSV41_SM90_LOSSY`` names the paths whose
outputs are not bitwise to the ones they replace, and while unset takes the role's
``DEFAULT_LOSSY``; ``SGLANG_OPT_DSV41_DP_LOCAL_ROUTER`` adds or drops
``dp_local_router`` in that selection. Callers ask ``dsv41_sm90_on(<subsystem>)``
once at construction and keep the answer. Upstream settings the switch implies
live in ``_LAUNCH_ENV``.
"""

import logging
import os

import msgspec

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg, get_flags, get_parallel
from sglang.srt.utils.device import is_sm90_supported

logger = logging.getLogger(__name__)

# One name per ported subsystem, as the DISABLE list spells them.
SUBSYSTEMS = (
    "startup",
    "moe",
    "fp8_gemm",
    "indexer",
    "cp",
    "mhc",
    "attn_proj",
    "prefill_graph",
    "mix_decode",
    "decode",
    "lm_head",
    "runtime",
    "pd",
    "epd",
)

# Not bitwise to the path they replace; active when named by SGLANG_OPT_DSV41_SM90_LOSSY
# or the role's DEFAULT_LOSSY.
LOSSY_OPTIONS = (
    # Quantize target LM head logits in FP8 (e4m3, 128x128 block scales).
    "fp8_lm_head_target",
    # Decode role: each DP rank routes its own rows; the router GEMM's accumulation
    # order changes with its row count unless SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER=1
    # pins the SM90 Gluon router to uniform SPLIT=2 across M=1..2048.
    "dp_local_router",
    # Decode role: split-K swap-AB rows with fixed-order FP32 K partials.
    "dp_swapab_split",
)

# Role-specific defaults when SGLANG_OPT_DSV41_SM90_LOSSY is unset;
# set SGLANG_OPT_DSV41_SM90_LOSSY="" to disable all non-bitwise options.
DEFAULT_LOSSY: dict[str, tuple[str, ...]] = {}

# Per-option override of the LOSSY list for dp_local_router: a truthy value selects
# it while moe is on, a falsy one drops it, unset or anything else leaves the list.
_DP_LOCAL_ROUTER_ENV = "SGLANG_OPT_DSV41_DP_LOCAL_ROUTER"
_ROW_INVARIANT_ROUTER_ENV = "SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER"
_ENV_TRUTHY = ("1", "true", "yes", "y", "on")
_ENV_FALSY = ("0", "false", "no", "n", "off")

ROLES = ("mix", "prefill", "decode", "encoder")

_MODEL_TYPE = "deepseek_v41"

# Role-scoped env defaults: (name, value, subsystem, roles).
# Exported for child workers only where unset, so an explicit env value always wins.
_LAUNCH_ENV: tuple[tuple[str, str, str, tuple[str, ...]], ...] = ()


class Dsv41Sm90Selection(msgspec.Struct, frozen=True):
    subsystems: frozenset[str] = frozenset()
    lossy: frozenset[str] = frozenset()
    role: str = ""
    # Why the set is empty although the switch is on; "" otherwise.
    off_reason: str = ""


def _parse_names(*, names, allowed, env_name: str) -> frozenset[str]:
    unknown = sorted(set(names) - set(allowed))
    if unknown:
        raise ValueError(
            f"{env_name}: unknown name(s) {unknown}; expected a subset of {list(allowed)}"
        )
    return frozenset(names)


def _role(*, disaggregation_mode: str, encoder_only: bool) -> str:
    if encoder_only:
        return "encoder"
    if disaggregation_mode in ("prefill", "decode"):
        return disaggregation_mode
    return "mix"


def resolve_dsv41_sm90(
    *,
    enabled: bool,
    model_type: str,
    sm90: bool,
    disable: tuple,
    lossy: tuple,
    disaggregation_mode: str,
    encoder_only: bool,
) -> Dsv41Sm90Selection:
    if not enabled:
        return Dsv41Sm90Selection()
    disabled = _parse_names(
        names=disable, allowed=SUBSYSTEMS, env_name="SGLANG_OPT_DSV41_SM90_DISABLE"
    )
    lossy_on = _parse_names(
        names=lossy, allowed=LOSSY_OPTIONS, env_name="SGLANG_OPT_DSV41_SM90_LOSSY"
    )
    if model_type != _MODEL_TYPE:
        return Dsv41Sm90Selection(off_reason=f"model_type {model_type!r}")
    if not sm90:
        return Dsv41Sm90Selection(off_reason="not an SM90 device")
    return Dsv41Sm90Selection(
        subsystems=frozenset(SUBSYSTEMS) - disabled,
        lossy=lossy_on,
        role=_role(disaggregation_mode=disaggregation_mode, encoder_only=encoder_only),
    )


def _apply_dp_local_router_override(
    *, lossy: tuple, disable: tuple, role: str, attn_dp_size: int = 1
) -> tuple:
    dp_capable = role == "decode" or (role == "mix" and attn_dp_size > 1)
    if "moe" in disable or not dp_capable:
        return tuple(name for name in lossy if name != "dp_local_router")
    raw = os.environ.get(_DP_LOCAL_ROUTER_ENV, "").strip().lower()
    if raw in _ENV_FALSY:
        return tuple(name for name in lossy if name != "dp_local_router")
    if raw in _ENV_TRUTHY and "dp_local_router" not in lossy:
        return (*lossy, "dp_local_router")
    return tuple(lossy)


def resolve_dsv41_sm90_from_env(
    *,
    model_config,
    disaggregation_mode: str,
    encoder_only: bool,
    attn_dp_size: int = 1,
) -> Dsv41Sm90Selection:
    """The selection the switch envs give this model and device. Server-arg
    resolution asks it before any worker has materialized the flags."""
    enabled = envs.SGLANG_OPT_DSV41_SM90.get()
    if not enabled:
        return Dsv41Sm90Selection()
    role = _role(disaggregation_mode=disaggregation_mode, encoder_only=encoder_only)
    lossy_env = envs.SGLANG_OPT_DSV41_SM90_LOSSY
    disable = envs.SGLANG_OPT_DSV41_SM90_DISABLE.get()
    lossy = (
        lossy_env.get()
        if lossy_env.is_set()
        else DEFAULT_LOSSY.get(role, ())
    )
    return resolve_dsv41_sm90(
        enabled=enabled,
        model_type=model_config.hf_config.model_type,
        sm90=is_sm90_supported(),
        disable=disable,
        lossy=_apply_dp_local_router_override(
            lossy=lossy, disable=disable, role=role, attn_dp_size=attn_dp_size
        ),
        disaggregation_mode=disaggregation_mode,
        encoder_only=encoder_only,
    )


def apply_dsv41_sm90_launch_env(
    *,
    model_config,
    disaggregation_mode: str,
    encoder_only: bool,
    attn_dp_size: int = 1,
) -> None:
    """Export this role's ``_LAUNCH_ENV``; runs in the launcher before any child."""
    selection = resolve_dsv41_sm90_from_env(
        model_config=model_config,
        disaggregation_mode=disaggregation_mode,
        encoder_only=encoder_only,
        attn_dp_size=attn_dp_size,
    )
    for name, value, subsystem, roles in _LAUNCH_ENV:
        if subsystem in selection.subsystems and selection.role in roles:
            os.environ.setdefault(name, value)


def initialize_dsv41_sm90(*, model_config) -> None:
    """Materialize ``flags.dsv41_sm90``; runs once per worker at layer-runtime init."""
    disagg = get_disagg()
    parallel = get_parallel()
    selection = resolve_dsv41_sm90_from_env(
        model_config=model_config,
        disaggregation_mode=disagg.disaggregation_mode,
        encoder_only=disagg.encoder_only,
        attn_dp_size=parallel.attn_dp_size,
    )
    lossy = selection.lossy
    if "dp_local_router" in lossy:
        if not (parallel.attn_dp_size > 1 and parallel.attn_tp_size == 1):
            lossy = lossy - {"dp_local_router"}
    flags = get_flags().dsv41_sm90
    flags.subsystems = selection.subsystems
    flags.lossy = lossy
    flags.role = selection.role
    if selection.off_reason:
        logger.warning(
            "SGLANG_OPT_DSV41_SM90 is set but stays off: %s", selection.off_reason
        )
    elif selection.subsystems:
        logger.info(
            "DeepSeek-V4.1 SM90 optimizations on: role=%s, disabled=%s, lossy=%s",
            selection.role,
            sorted(set(SUBSYSTEMS) - selection.subsystems),
            sorted(lossy),
        )


def dsv41_sm90_on(subsystem: str) -> bool:
    assert subsystem in SUBSYSTEMS, subsystem
    return subsystem in get_flags().dsv41_sm90.subsystems


def dsv41_sm90_lossy(option: str) -> bool:
    assert option in LOSSY_OPTIONS, option
    return option in get_flags().dsv41_sm90.lossy


def dsv41_sm90_role() -> str:
    return get_flags().dsv41_sm90.role


def dsv41_sm90_is_decode_or_dp_mix() -> bool:
    """True when this worker runs attention-DP decode paths (disaggregated decode
    role, or single-node mix with ``attn_dp_size > 1``)."""
    role = dsv41_sm90_role()
    return role == "decode" or (role == "mix" and get_parallel().attn_dp_size > 1)


def dsv41_sm90_row_invariant_router() -> bool:
    """Whether the uniform-SPLIT=2 row-invariant SM90 Gluon router (M=1..2048)
    is active for the DeepSeek-V4.1 MoE subsystem."""
    if not dsv41_sm90_on("moe"):
        return False
    if os.environ.get("SGLANG_OPT_DSV41_SM90_GLUON_ROUTER", "1") == "0":
        return False
    return (
        os.environ.get(_ROW_INVARIANT_ROUTER_ENV, "0").strip().lower() in _ENV_TRUTHY
    )
