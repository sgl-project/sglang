# Vendor provider mark (new brand only)

Autoregressive and Diffusion overviews render a provider shelf from `docs/src/snippets/cookbook/model-index.jsx` and `docs/src/snippets/cookbook/provider-marks.jsx`. Every indexed vendor needs either an entry in `provider-marks.jsx` with transparent artwork in `docs/cards/providers/` or an entry in the `unbranded` list in `docs/scripts/tests/cookbook-model-index.test.mjs` when the vendor publishes no mark.

If the vendor already exists in `provider-marks.jsx`, skip this guide.

## Spec

| Property | Value |
|---|---|
| Path | `docs/cards/providers/<org-slug>.svg` (or `.png`), or `<org-slug>-light.*` and `<org-slug>-dark.*` when the Light mark has low contrast on `#242424` |
| Format | Transparent SVG preferred (cropped tight to the ink), or tightly cropped RGBA PNG (`<= 128px` tall) |
| Safety | SVGs must contain no `<script>`, `<foreignObject>`, `<image>`, `<text>`, or inline `on*` handlers (enforced by `cookbook-model-index.test.mjs`) |
| Contrast | Strongest ink reaches at least `3:1` against `#ffffff` in Light and `#242424` in Dark |

## 1. Source artwork

Use the vendor's official brand asset (press kit, website SVG, or GitHub org icon). Prefer an icon-only mark cropped tight to its bounding box so wide marks scale evenly at `2rem` height inside `.sgc-mark`. Add a separate `dark` variant when the Light asset uses dark ink that blends into `#242424`.

## 2. Register and track

Add one entry keyed by the exact `docs.json` vendor group name in `docs/src/snippets/cookbook/provider-marks.jsx`:

```js
"VendorName": { light: "/cards/providers/vendor.svg", ratio: 1.0 },
```

Or with Light and Dark files:

```js
"VendorName": { light: "/cards/providers/vendor-light.svg", dark: "/cards/providers/vendor-dark.svg", ratio: 1.0 },
```

Track PNG assets with `git add -f docs/cards/providers/<org-slug>.png` because the root `.gitignore` ignores `*.png` repo-wide.

## 3. Validate

```bash
node docs/scripts/gen_cookbook_model_index.mjs --check
node --test docs/scripts/tests/cookbook-model-index.test.mjs
cd docs && mint validate && mint broken-links
```
