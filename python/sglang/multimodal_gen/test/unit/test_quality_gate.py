# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

from torch import nn

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion


def test_rejected_fusion_can_mount_after_weights_change():
    fusion = QualityGatedFusion(
        name="test fusion",
        marker_attr="_fusion_site",
        enabled_attr="_fusion_enabled",
        reject_reason=lambda site: "requires bias" if site.bias is None else None,
    )
    site = nn.Linear(2, 2, bias=False)
    root = nn.Sequential(site)
    fusion.mark(site)

    with patch("sglang.kernels.ops.diffusion.sites.quality_gate.logger") as logger:
        assert not fusion.mount(root)
        assert not fusion.mount(root)
        assert not fusion.is_enabled(site)
        logger.info.assert_called_once()

        site.bias = nn.Parameter(site.weight.new_zeros(2))
        assert fusion.mount(root)
        assert fusion.is_enabled(site)

        fusion.unmount(root)
        site.register_parameter("bias", None)
        assert not fusion.mount(root)
        assert not fusion.is_enabled(site)
        assert logger.info.call_count == 2


def test_toggle_rediscovers_late_sites_and_keeps_custom_handlers(monkeypatch):
    from sglang.multimodal_gen.runtime.pipelines_core.stages import denoising

    class ObservedFusion(QualityGatedFusion):
        def unmount(self, root):
            calls.append("unmount")
            super().unmount(root)

    calls = []
    site = nn.Linear(2, 2, bias=False)
    root = nn.Sequential(site)
    fusion = QualityGatedFusion(
        name="ordinary", marker_attr="_test_site", enabled_attr="_test_enabled"
    )
    observed = ObservedFusion(
        name="observed", marker_attr="_other_site", enabled_attr="_other_enabled"
    )
    monkeypatch.setattr(
        denoising,
        "_QUALITY_FUSION_HANDLERS",
        (("lossless", fusion), ("high", observed)),
    )
    denoising.toggle_quality_fusions([root], "exact")
    assert calls == ["unmount"]
    assert not fusion.is_enabled(site)
    # torch registers this metadata in _parameters, outside the instance dictionary.
    site.register_parameter(fusion.marker_attr, nn.Parameter(site.weight.detach()))
    denoising.toggle_quality_fusions([root], "lossless")
    assert fusion.is_enabled(site)
    denoising.toggle_quality_fusions([root], "exact")
    assert not fusion.is_enabled(site)


def test_toggle_preserves_dynamic_marker_lookup(monkeypatch):
    from sglang.multimodal_gen.runtime.pipelines_core.stages import denoising

    class DynamicSite(nn.Module):
        def __getattr__(self, name):
            if name == "_dynamic_site":
                return True
            return super().__getattr__(name)

    fusion = QualityGatedFusion(
        name="dynamic", marker_attr="_dynamic_site", enabled_attr="_dynamic_enabled"
    )
    monkeypatch.setattr(denoising, "_QUALITY_FUSION_HANDLERS", (("lossless", fusion),))
    site = DynamicSite()
    denoising.toggle_quality_fusions([site], "lossless")
    assert fusion.is_enabled(site)
