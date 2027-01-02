# SGLang Docs and Cookbook Guidelines

Guidelines for editing `docs/` (Mintlify documentation and integrated SGLang Cookbook).

## Source of Truth

- **Verify before writing**: never guess CLI flags, env vars, defaults, parser IDs, or model specs. Check `python/sglang/` and `rust/` in this repo, or authoritative platform docs (CUDA, ROCm, Ascend, XPU).
- **Site configuration**: `docs/docs.json` defines navigation, redirects, and global settings. Never create or edit `mint.json`.
- **Voice and conventions**: read 2-3 neighboring `.mdx` pages before adding new content.

## Layout Under `docs/`

- `docs/docs/` -- core SGLang documentation pages (`.mdx`).
- `docs/cookbook/` -- model deployment guides (`autoregressive/`, `diffusion/`, `omni/`, `specbundle/`, `base/`).
- `docs/src/snippets/` -- shared JSX widgets (`_deployment.jsx`, `_playground.jsx`, `_community.jsx`) and per-model configs under `configs/<hf-org>/<slug>.jsx`.
- `docs/images/` and `docs/cards/logos/` -- static assets (track new PNGs with `git add -f`, since `*.png` is gitignored repo-wide).
- `docs/.mintignore` -- files excluded from Mintlify processing.

## Mintlify and MDX Rules

- **Frontmatter**: every `.mdx` file must begin on line 1 with `---` and declare `title` and top-level `description` (never `metatags.description`). Leave `mode` unset on model pages so the right-hand ToC stays visible (`mode: wide` is only for category `intro.mdx` grids).
- **Navigation**: add every new page to `docs/docs.json` using a root-relative path without `.mdx` (e.g. `cookbook/autoregressive/DeepSeek/DeepSeek-V4`). Unlisted pages stay hidden.
- **Internal links**: use root-relative paths without extensions (`/cookbook/.../<Model>`). Never use `../` relative links or `.md`/`.mdx` suffixes.
- **Components**: prefer Mintlify components (`<Accordion>`, `<Tabs>`, `<Steps>`, `<CodeGroup>`, `<Note>`, `<Tip>`, `<Warning>`, `<Info>`). Do not use Docusaurus admonitions (`:::`), GitHub alerts (`> [!NOTE]`), inline `<details>`, or `@site`/`@theme` imports.
- **Tables**: do not use Markdown pipe tables on new cookbook pages; use JSX `<table>` markup or bullet lists instead.
- **Code blocks**: label every fence with a language tag (and title where appropriate, e.g. `bash Command`, `python Example`). Use four backticks around nested fences.
- **Commands and style**: use `sglang serve` (never deprecated `launch_server`), port `30000`, consistent placeholders (`MODEL_PATH`, `HF_TOKEN`, `HOST`, `PORT`), second-person active voice, sentence-case headings, and prerequisites before commands. Specify platform, parallelism knobs, and required tokens. Avoid marketing filler and emoji.

## Cookbook Workflows and References

Cookbook pages are config-driven: `_deployment.jsx` and `_playground.jsx` contain no model-specific code, and each model contributes data under `docs/src/snippets/configs/<hf-org>/` plus an `.mdx` page.

- Mintlify syntax, JSX tables, frontmatter, and invocation-example rules: `.agents/skills/cookbook-add-model/references/mintlify-authoring.md`
- Config schema, cell matrix, Playground axes, rating keys, benchmarks, and shared cookbook rules: `.agents/skills/cookbook-add-model/references/authoring-reference.md`
- Add a new model: `.agents/skills/cookbook-add-model/SKILL.md` (`/cookbook-add-model`)
- Migrate a legacy page: `.agents/skills/cookbook-migrate-model/SKILL.md` (`/cookbook-migrate-model`)
- Review a cookbook PR: `.agents/skills/cookbook-review-pr/SKILL.md` (`/cookbook-review-pr`)

## Validation

Run before submitting changes under `docs/`:

```bash
node docs/scripts/gen_cookbook_model_index.mjs --check
python3 docs/scripts/gen_metrics_reference.py --check
node docs/scripts/check_cookbook_configs.mjs
cd docs && mint validate && mint broken-links
```

Use `cd docs && mint dev` for local preview at `http://localhost:3000`.
