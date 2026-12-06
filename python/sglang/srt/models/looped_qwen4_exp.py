"""Looped (recurrent-depth) Qwen4-Exp.

Runs a frozen window of decoder layers ``num_passes`` times instead of once. The
window's weights are never duplicated: extra passes reuse the *same* layer objects,
so the added parameters are only the between-pass bridges in
``sglang.srt.layers.looped_qwen4_bridges``.

Geometry for the released 35B adapter (``sliderforthewin/Looped-Qwen4-35B-A3B``):
``core_start=12``, ``core_end=28`` (L12..L27, 16 layers), ``mixer_layers=[15, 19,
23, 27]``, ``num_passes=3``. Prelude L0..L11 and coda L28..L39 run once.

Three constraints this implementation enforces, all of which the upstream vLLM
plugin also requires:

* The PLE layer must sit in the prelude. Looping the n-gram table would duplicate
  it per pass, and the released adapter was trained with it unlooped.
* Pipeline parallelism is not supported. A looped core spans a contiguous window
  that a PP split would cut.
* Passes share one KV cache (``share_cache``) or each gets its own
  (``cache_layer_id``), mirroring ``configs/inkling2.py``. Sharing is what makes
  the loop affordable on a small card, at the cost of passes overwriting each
  other's attention cache -- see the note in ``cache_layer_id``.
"""

from __future__ import annotations

import json
import logging
import os

import torch
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.looped_qwen4_bridges import (
    HCCrossPassMixer,
    HCWorkspaceEntry,
    apply_loop_cd_hidden,
)
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpVLModel,
)
from torch import nn

logger = logging.getLogger(__name__)

# Env interface. The adapter path is required; everything else has a default that
# matches the released sidecar, so a bare LOOPED_ADAPTER is a working T=3 config.
ENV_ADAPTER = "SGLANG_LOOPED_QWEN4_ADAPTER"
ENV_PASSES = "SGLANG_LOOPED_QWEN4_NUM_PASSES"
ENV_CD_OMEGA = "SGLANG_LOOPED_QWEN4_CD_OMEGA"
ENV_CD_REF = "SGLANG_LOOPED_QWEN4_CD_REF"
ENV_SHARE_CACHE = "SGLANG_LOOPED_QWEN4_SHARE_CACHE"
ENV_S_HAT_MODE = "SGLANG_LOOPED_QWEN4_S_HAT_MODE"

# Geometry of the released 35B adapter. Used when the sidecar JSON is absent.
DEFAULT_CORE_START = 12
DEFAULT_CORE_END = 28
DEFAULT_MIXER_LAYERS = (15, 19, 23, 27)
DEFAULT_RANK = 128


class LoopedQwen4ExpModel(Qwen4ExpVLModel):
    """``Qwen4ExpVLModel`` with its middle layer window run ``num_passes`` times."""

    def __init__(
        self,
        config,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)

        adapter = os.environ.get(ENV_ADAPTER)
        if not adapter:
            raise ValueError(
                f"{ENV_ADAPTER} must point at a loop adapter directory or "
                "safetensors file to use LoopedQwen4Exp"
            )
        meta = _load_adapter_meta(adapter)
        self.core_start = int(meta.get("core_start", DEFAULT_CORE_START))
        self.core_end = int(meta.get("core_end", DEFAULT_CORE_END))
        self.mixer_layers = tuple(
            int(x) for x in meta.get("mixer_layers", DEFAULT_MIXER_LAYERS)
        )
        self.num_passes = int(
            os.environ.get(ENV_PASSES, meta.get("num_passes", 3))
        )
        self.share_cache = os.environ.get(ENV_SHARE_CACHE, "0") == "1"
        self.cd_omega = float(os.environ.get(ENV_CD_OMEGA, "0.0"))
        # The code default upstream is "prev", but the released 35B JSON and the
        # published scorecard both used "first". Default to the trained value.
        self.cd_ref = os.environ.get(ENV_CD_REF, meta.get("loop_cd_ref", "first"))
        rank = int(meta.get("entry_rank", meta.get("mixer_rank", DEFAULT_RANK)))
        delta_rms_match = bool(meta.get("delta_rms_match", True))

        self._validate(config)

        eps = float(getattr(config, "rms_norm_eps", 1e-6))

        # One entry per extra pass, at the core_end -> core_start seam.
        s_hat_mode = os.environ.get(
            ENV_S_HAT_MODE, meta.get("s_hat_mode", "rms_match")
        )
        self.workspace_entries = nn.ModuleList(
            [
                HCWorkspaceEntry(
                    self.hc_count,
                    self.hidden_size,
                    rank,
                    eps,
                    delta_rms_match,
                    s_hat_mode,
                )
                for _ in range(max(0, self.num_passes - 1))
            ]
        )
        # One mixer per (extra pass, mixer layer). Only the trained layers get
        # weights; the rest stay zero so the loop is a no-op at those layers.
        self.cross_pass_mixers = nn.ModuleDict()
        for p in range(1, self.num_passes):
            for lid in self.mixer_layers:
                self.cross_pass_mixers[f"{p}_{lid}"] = HCCrossPassMixer(
                    self.hc_count, self.hidden_size, rank, eps, delta_rms_match
                )

        self._install_per_pass_caches()
        # The KV pool sizes itself from the model's layer ids, so declare the
        # extra per-pass slots here rather than duplicating the geometry.
        self.extra_full_attention_layer_ids = [
            self.cache_layer_id(i, p)
            for p in range(1, self.num_passes)
            for i in range(self.core_start, self.core_end)
            if getattr(self.layers[i], "attn", None) is not None
        ]
        _load_sidecar(self, adapter, self.num_passes)
        logger.info(
            "Looped Qwen4-Exp: core [%d, %d) x %d passes, mixers %s, "
            "share_cache=%s, cd_omega=%.3f, cd_ref=%s",
            self.core_start,
            self.core_end,
            self.num_passes,
            list(self.mixer_layers),
            self.share_cache,
            self.cd_omega,
            self.cd_ref,
        )

    def _install_per_pass_caches(self) -> None:
        """Give each extra pass its own attention cache and QSA indexer.

        With ``share_cache`` every pass reads and writes the physical layer's
        cache, so pass ``p >= 1`` overwrites pass 0's attention state and its
        sparse-indexer buffer. The reference vLLM plugin avoids this by keeping
        the weight-bearing submodules shared while giving each pass a distinct
        ``Attention`` and ``QSAIndexer``; ``configs/inkling2.py`` does the same
        through ``cache_layer_id``.

        Only the full_attention layers in the core need this: the GDN layers keep
        a small fixed-size recurrent state rather than a growing KV cache.
        """
        if self.share_cache or self.num_passes <= 1:
            return

        import copy as _copy

        for i in range(self.core_start, self.core_end):
            layer = self.layers[i]
            from sglang.srt.layers.radix_attention import RadixAttention

            attn = getattr(layer, "attn", None)
            if not isinstance(attn, RadixAttention):
                # A linear_attention (GDN) layer: fixed-size recurrent state,
                # no growing KV cache, so nothing to duplicate per pass.
                continue

            passes = [attn]
            for p in range(1, self.num_passes):
                clone = _copy.copy(attn)  # shallow: shares weights and config
                clone.layer_id = self.cache_layer_id(i, p)
                passes.append(clone)
            layer.pass_attn = nn.ModuleList(passes)

            indexer = getattr(layer, "indexer", None)
            if indexer is not None:
                idx_passes = [indexer]
                for p in range(1, self.num_passes):
                    ic = _copy.copy(indexer)
                    ic.layer_id = self.cache_layer_id(i, p)
                    idx_passes.append(ic)
                layer.pass_indexer = nn.ModuleList(idx_passes)

    def _validate(self, config) -> None:
        if not 0 <= self.core_start < self.core_end <= len(self.layers):
            raise ValueError(
                f"loop core [{self.core_start}, {self.core_end}) must lie within "
                f"{len(self.layers)} layers"
            )
        if self.num_passes < 1:
            raise ValueError(f"num_passes must be >= 1, got {self.num_passes}")
        if not self.pp_group.is_first_rank or not self.pp_group.is_last_rank:
            raise ValueError(
                "looped Qwen4-Exp does not support pipeline parallelism: a looped "
                "core spans a contiguous window that a PP split would cut"
            )
        ple_ids = list(getattr(config, "ple_layer_ids", None) or [])
        for pid in ple_ids:
            # Config ids are 1-indexed; the layer index is id - 1.
            if not 0 <= int(pid) - 1 < self.core_start:
                raise ValueError(
                    f"PLE layer {pid} (index {int(pid) - 1}) must precede "
                    f"core_start={self.core_start}: the n-gram table is not looped"
                )

    def cache_layer_id(self, layer_id: int, pass_idx: int) -> int:
        """KV cache layer of one layer visit.

        With ``share_cache`` every pass reads and writes the physical layer's
        cache. That is what makes looping affordable on a small card, but it means
        pass ``p >= 1`` overwrites pass 0's attention state for that layer.
        """
        if self.share_cache or pass_idx == 0:
            return layer_id
        core = self.core_end - self.core_start
        return len(self.layers) + (pass_idx - 1) * core + layer_id - self.core_start

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        inputs_embeds: torch.Tensor | None = None,
        pp_proxy_tensors=None,
    ):
        if self.num_passes == 1:
            # T=1 is the stock model; take the unmodified path so a control run is
            # bit-identical to the base architecture.
            return super().forward(
                input_ids, positions, forward_batch, inputs_embeds, pp_proxy_tensors
            )

        from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
        from sglang.srt.layers.layer_boundary.residual.batch import (
            clear as clear_residual_batch,
        )
        from sglang.srt.models.qwen4_exp import (
            _commit_ple_batch,
            _MixStreams,
            _prepare_ple_batch,
        )

        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_tokens(input_ids)
        residual_batch.start(forward_batch)

        ple_batch = (
            _prepare_ple_batch(
                input_ids=input_ids,
                forward_batch=forward_batch,
                ngram_size=self.ple_ngram_size,
                ngram_eos_token_id=self.ple_ngram_eos_token_id,
            )
            if self.has_ple
            else None
        )

        aux_hidden_states = AuxHiddenStateList()
        prepared_norm = None

        def _select(i: int, pass_idx: int) -> None:
            """Point a looped layer at its pass-specific attention and indexer."""
            layer = self.layers[i]
            attns = getattr(layer, "pass_attn", None)
            if attns is not None:
                layer.attn = attns[min(pass_idx, len(attns) - 1)]
            idxs = getattr(layer, "pass_indexer", None)
            if idxs is not None:
                layer.indexer = idxs[min(pass_idx, len(idxs) - 1)]

        def run_layer(i: int) -> None:
            """One layer visit, advancing ``hidden_states`` and ``prepared_norm``."""
            nonlocal hidden_states, prepared_norm
            layer = self.layers[i]
            if i + 1 < self.end_layer:
                next_ple = self.layers[i + 1].ple
                if next_ple is not None:
                    next_ple.start_prefetch(batch=ple_batch, forward_batch=forward_batch)
            next_norm = None
            if i + 1 < self.end_layer:
                next_layer = self.layers[i + 1]
                if next_layer.ple is None:
                    next_norm = next_layer.attn_hyper_connection.hc_norm
            elif self.pp_group.is_last_rank:
                next_norm = self.hyper_connection_mixer.hc_norm
            with (
                get_global_expert_distribution_recorder().with_current_layer(i),
                layer.hc_norms(prepared_norm, next_norm) as norms,
            ):
                hidden_states = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    ple_batch=ple_batch,
                    captured_last_layer_outputs=(
                        aux_hidden_states
                        if getattr(layer, "_is_layer_to_capture", False)
                        else None
                    ),
                )
            prepared_norm = norms.output

        # Prelude: run once.
        for i in range(self.start_layer, self.core_start):
            run_layer(i)

        # The prelude exit is the anchor every later pass starts from.
        anchor = hidden_states
        m_first = None
        m_prev = anchor
        for pass_idx in range(self.num_passes):
            if pass_idx:
                hidden_states = self.workspace_entries[pass_idx - 1](anchor, m_prev)
                # A bridge returns a new tensor, and a new pass restarts the HC
                # norm chain: no layer has normalized this state yet, and the
                # residual stream's object-identity contract must be reset.
                prepared_norm = None
                clear_residual_batch(forward_batch)
                residual_batch.start(forward_batch)
            if pass_idx == 0:
                m_first = None
            for i in range(self.core_start, self.core_end):
                if pass_idx and i in self.mixer_layers:
                    mixer = self.cross_pass_mixers[f"{pass_idx}_{i}"]
                    hidden_states = mixer(hidden_states, m_prev)
                    prepared_norm = None
                    clear_residual_batch(forward_batch)
                    residual_batch.start(forward_batch)
                _select(i, pass_idx)
                run_layer(i)
            if pass_idx == 0:
                m_first = hidden_states
            m_prev = hidden_states

        # LoopCD-Hidden on the widened state, before the coda reads it.
        if self.cd_omega:
            ref = m_first if self.cd_ref == "first" else m_prev
            hidden_states = apply_loop_cd_hidden(
                hidden_states, ref, self.cd_omega, self.hc_count
            )
            prepared_norm = None
            clear_residual_batch(forward_batch)
            residual_batch.start(forward_batch)

        # Coda: run once.
        for i in range(self.core_end, self.end_layer):
            run_layer(i)

        _commit_ple_batch(batch=ple_batch, forward_batch=forward_batch)

        hc_hidden_states = hidden_states
        hidden_states = residual_batch.final_norm(
            hidden_states,
            forward_batch,
            _MixStreams(self.hyper_connection_mixer, prepared_norm),
        )
        # This override replaces Qwen4ExpVLModel.forward, so it must apply that
        # wrapper's unwrap itself: the caller expects a single tensor, and
        # last_hc_hidden_states is read afterwards by the CausalLM wrapper.
        if not forward_batch.forward_mode.is_idle():
            self.last_aux_hidden_states = aux_hidden_states
            self.last_hc_hidden_states = self._captured_hc_hidden_states(
                hc_hidden_states, input_ids, forward_batch
            )
            if self.layers_to_capture:
                return hidden_states, self.last_aux_hidden_states
            return hidden_states
        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states


def _load_adapter_meta(adapter: str) -> dict:
    """Read the sidecar JSON next to the adapter, if present."""
    for candidate in (
        adapter,
        os.path.join(adapter, "loop_adapter_mlx.json"),
        os.path.join(adapter, "ckpt_best.json"),
        os.path.join(adapter, "ckpt_best_alesha_v3.json"),
    ):
        if os.path.isfile(candidate) and candidate.endswith(".json"):
            with open(candidate) as f:
                return json.load(f)
    return {}


def _load_sidecar(model: LoopedQwen4ExpModel, adapter: str, num_passes: int) -> None:
    """Copy the pre-folded sidecar tensors into the bridge parameters."""
    path = adapter
    if os.path.isdir(path):
        for name in ("loop_adapter_mlx.safetensors", "ckpt_best_alesha_v3.safetensors"):
            if os.path.isfile(os.path.join(path, name)):
                path = os.path.join(path, name)
                break
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no adapter safetensors at {adapter}")

    from safetensors.torch import load_file

    tensors = load_file(path, device="cpu")
    loaded, missing = 0, []

    def put(param: torch.Tensor, key: str) -> None:
        nonlocal loaded
        t = tensors.get(key)
        if t is None:
            missing.append(key)
            return
        if tuple(t.shape) != tuple(param.shape):
            raise ValueError(
                f"{key}: sidecar shape {tuple(t.shape)} != module {tuple(param.shape)}"
            )
        with torch.no_grad():
            param.copy_(t.to(param.dtype))
        loaded += 1

    for p in range(1, num_passes):
        entry = model.workspace_entries[p - 1]
        put(entry.norm_s.weight, "workspace_entry.norm_s.weight")
        put(entry.norm_a.weight, "workspace_entry.norm_a.weight")
        put(entry.entry_a_t, "workspace_entry.entry_a_t")
        put(entry.entry_b_t, "workspace_entry.entry_b_t")
        put(entry.gs_tanh, f"pass.{p}.workspace_entry.gs_tanh")
        put(entry.gm, f"pass.{p}.workspace_entry.gm")

        for lid in model.mixer_layers:
            mixer = model.cross_pass_mixers[f"{p}_{lid}"]
            put(mixer.norm.weight, f"mixer.{lid}.norm.weight")
            put(mixer.mix_a_t, f"mixer.{lid}.mix_a_t")
            put(mixer.mix_b_t, f"mixer.{lid}.mix_b_t")
            put(mixer.gamma, f"pass.{p}.mixer.{lid}.gamma")
            put(mixer.one_plus_dkappa, f"pass.{p}.mixer.{lid}.one_plus_dkappa")

    if missing:
        raise KeyError(
            f"{len(missing)} adapter tensors missing for num_passes={num_passes}, "
            f"first: {missing[:4]}"
        )
    logger.info("Looped Qwen4-Exp: loaded %d adapter tensors from %s", loaded, path)


class LoopedQwen4ExpForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    """``Qwen4ExpForConditionalGeneration`` whose language model loops its core.

    ``language_model_cls`` is the only change: the wrapper, the vision tower and the
    weight loader are all inherited, so the loop is reachable without touching the
    base class.
    """

    @property
    def extra_full_attention_layer_ids(self):
        # The KV configurator reads this off the CausalLM wrapper, while the
        # geometry lives on the inner model.
        return getattr(self.model, "extra_full_attention_layer_ids", None)

    def __init__(
        self,
        config,
        quant_config=None,
        prefix: str = "",
        language_model_cls=LoopedQwen4ExpModel,
    ) -> None:
        super().__init__(
            config, quant_config, prefix, language_model_cls=language_model_cls
        )


EntryClass = [LoopedQwen4ExpForConditionalGeneration]
