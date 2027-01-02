// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use anyhow::{Context, Result};
use sglang_processor::dynamo_tokenizers::{traits, CacheTokenUsage, CachedTokenizer, Tokenizer};
use sglang_processor::{PromptAffixes, TokenizerBackend as ProcessorBackend};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use super::stats::{L1Counters, L1State, TokenizerStats};
use crate::config::{TokenizerBackend, TokenizerConfig};

/// Load a local tokenizer file or Hugging Face repo with the default HF, uncached encoder.
pub fn load(source: &str) -> Result<Arc<Tokenizer>> {
    load_with(source, TokenizerConfig::default()).map(|(t, _)| t)
}

/// Load a local tokenizer file or Hugging Face repo, honoring HF cache/auth settings, with the
/// configured encode backend and L1 cache. Tiktoken `.model` files also require sibling
/// config.json and tokenizer_config.json.
pub fn load_with(
    source: &str,
    cfg: TokenizerConfig,
) -> Result<(Arc<Tokenizer>, Arc<TokenizerStats>)> {
    let path = resolve(source)?;
    build(&path, cfg).with_context(|| format!("load tokenizer for {source}"))
}

/// Local tokenizer file for a path or an HF repo id.
fn resolve(source: &str) -> Result<String> {
    if Path::new(source).is_file() || looks_like_path(source) {
        return Ok(source.to_owned());
    }
    download_tokenizer(source)?
        .into_os_string()
        .into_string()
        .map_err(|_| anyhow::anyhow!("downloaded tokenizer path is not valid UTF-8"))
}

/// BOS per `add_bos_token` (default true) for v4 BOS-flag classes, else the
/// tokenizer.json post-processor's, and EmbeddingGemma's EOS. Tiktoken models add
/// none. Errs when the router cannot reproduce the engine's tokens.
pub fn prompt_affixes(source: &str, files: &ModelFiles) -> Result<PromptAffixes> {
    let path = resolve(source)?;
    if !path.ends_with(".json") {
        return Ok(Default::default());
    }
    // Through `files`, which downloads it: a cold HF cache holds only tokenizer.json.
    // A missing or failed download leaves the special tokens unknown, so /generate keeps text.
    files.ensure_downloaded("tokenizer_config.json")?;
    let config = files
        .json("tokenizer_config.json")?
        .context("no tokenizer_config.json beside the tokenizer")?;
    sglang_processor::prompt_affixes(Path::new(&path), &config, || {
        files
            .ensure_downloaded("config.json")
            .and_then(|()| files.json("config.json"))
            .map_err(|e| format!("{e:#}"))
    })
    .map_err(anyhow::Error::msg)
}

fn build(path: &str, cfg: TokenizerConfig) -> Result<(Arc<Tokenizer>, Arc<TokenizerStats>)> {
    let backend = match cfg.backend {
        TokenizerBackend::Hf => ProcessorBackend::HuggingFace,
        TokenizerBackend::Fast => ProcessorBackend::Fastokens,
    };
    let (inner, backend) =
        sglang_processor::load_encoder(path, backend).map_err(anyhow::Error::msg)?;
    let l1 = Arc::new(L1Counters::default());
    let (tokenizer, l1_state) = if cfg.l1_cache_mb == 0 {
        (Tokenizer::from(inner), L1State::Off)
    } else {
        let specials = boundary_tokens(path)?;
        if specials.is_empty() {
            tracing::warn!(
                path,
                "--tokenizer-l1-cache-mb is set but the tokenizer declares no safely splittable \
                 special tokens; the L1 cache is inert"
            );
            (Tokenizer::from(inner), L1State::DisabledNoSpecials)
        } else {
            let bytes = cfg.l1_cache_mb.saturating_mul(1 << 20);
            let cached = with_l1(inner, specials, bytes, &l1)?;
            (Tokenizer::from(Arc::new(cached)), L1State::Active)
        }
    };
    let stats = TokenizerStats {
        backend,
        l1_state,
        l1,
    };
    Ok((Arc::new(tokenizer), Arc::new(stats)))
}

/// Wrap `inner` in the L1 prefix cache, extending on partial hits so each turn of a growing
/// conversation reuses all earlier turns, and feed `counters` from its observers.
fn with_l1(
    inner: Arc<dyn traits::Tokenizer>,
    specials: Vec<String>,
    max_memory_bytes: usize,
    counters: &Arc<L1Counters>,
) -> Result<CachedTokenizer> {
    let usage = Arc::clone(counters);
    Ok(CachedTokenizer::new(inner, specials, max_memory_bytes)?
        .with_extend(true)
        .with_token_observer(Arc::new(move |u: CacheTokenUsage| {
            usage
                .cached_tokens
                .fetch_add(u.cached_tokens as u64, Ordering::Relaxed);
            usage
                .encoded_tokens
                .fetch_add(u.uncached_tokens as u64, Ordering::Relaxed);
        })))
}

/// L1 matches literal spellings, so only unconditional, non-overlapping added tokens
/// are safe boundaries. Consider all added tokens as competitors, including ordinary
/// tokens that can consume a candidate spelling as part of a longer match.
fn boundary_tokens(path: &str) -> Result<Vec<String>> {
    #[derive(serde::Deserialize)]
    struct AddedToken {
        content: String,
        #[serde(default)]
        special: bool,
        #[serde(default)]
        single_word: bool,
        normalized: Option<bool>,
        #[serde(default)]
        lstrip: bool,
        #[serde(default)]
        rstrip: bool,
    }
    #[derive(serde::Deserialize)]
    struct TokenizerJson {
        #[serde(default)]
        added_tokens: Vec<AddedToken>,
    }
    if !path.ends_with(".json") {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
    let parsed: TokenizerJson =
        serde_json::from_str(&text).with_context(|| format!("parse added_tokens in {path}"))?;
    let safe = |t: &AddedToken| {
        t.special
            && t.normalized == Some(false)
            && !t.single_word
            && !t.lstrip
            && !t.rstrip
            && !t.content.is_empty()
    };
    // HF also merges special-token declarations from the sibling config. A declaration
    // there can change matching flags or introduce a token overlapping a JSON boundary.
    // Match HF's treatment of this optional file: ignore missing/invalid config entries.
    let config_tokens: Vec<AddedToken> = Path::new(path)
        .parent()
        .and_then(|dir| std::fs::read_to_string(dir.join("tokenizer_config.json")).ok())
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|config| config.get("added_tokens_decoder")?.as_object().cloned())
        .into_iter()
        .flat_map(|tokens| tokens.into_values())
        .filter_map(|value| serde_json::from_value::<AddedToken>(value).ok())
        .filter(|t| t.special)
        .collect();
    let tokens = &parsed.added_tokens;
    Ok(tokens
        .iter()
        .filter(|t| safe(t) && !suffix_overlaps(&t.content, &t.content))
        .filter(|t| {
            tokens.iter().chain(&config_tokens).all(|other| {
                if other.content == t.content {
                    return safe(other);
                }
                other.content.is_empty()
                    || !(t.content.contains(&other.content)
                        || other.content.contains(&t.content)
                        || suffix_overlaps(&t.content, &other.content)
                        || suffix_overlaps(&other.content, &t.content))
            })
        })
        .map(|t| t.content.clone())
        .collect())
}

/// Whether a proper suffix of `left` can start `right` (including self-overlap).
fn suffix_overlaps(left: &str, right: &str) -> bool {
    left.char_indices()
        .skip(1)
        .any(|(start, _)| right.starts_with(&left[start..]))
}

/// Treat `source` as a filesystem path (rather than a HuggingFace repo id)
/// when it has a path-like shape — an absolute/relative prefix or a
/// tokenizer-file suffix. HF repo ids are `namespace/name` with none of these markers, so a
/// missing local file like `/models/tok.json` reports a load error instead of
/// silently attempting a (doomed) network fetch.
fn looks_like_path(source: &str) -> bool {
    source.starts_with('/')
        || source.starts_with("./")
        || source.starts_with("../")
        || source.starts_with('~')
        || source.ends_with(".json")
        || source.ends_with(".model")
}

/// Keep the tokenizer.json path unchanged; tiktoken models additionally need
/// their configuration siblings in the same HF snapshot directory.
fn download_tokenizer(repo_id: &str) -> Result<std::path::PathBuf> {
    if let Ok(path) = download_repo_file(repo_id, "tokenizer.json") {
        return Ok(path);
    }
    let path = download_repo_file(repo_id, "tiktoken.model").with_context(|| {
        format!(
            "download tokenizer.json or tiktoken.model for HuggingFace repo {repo_id:?} \
             (pass --tokenizer-path with a local tokenizer file, or set HF_TOKEN \
             for a gated/private repo)"
        )
    })?;
    for sibling in ["config.json", "tokenizer_config.json"] {
        download_repo_file(repo_id, sibling)?;
    }
    Ok(path)
}

/// Pure asset-selection logic backing [`ModelFiles::processor_source`].
fn resolve_processor_source_with<F, C>(
    local_dir: Option<&Path>,
    repo_files: Option<&std::collections::HashSet<String>>,
    cached_tokenizer: C,
    mut download: F,
) -> Result<Option<String>>
where
    F: FnMut(&str) -> Result<std::path::PathBuf>,
    C: FnOnce() -> Option<std::path::PathBuf>,
{
    if let Some(dir) = local_dir {
        return Ok(Some(dir.to_string_lossy().into_owned()));
    }
    let Some(names) = repo_files else {
        if let Some(dir) = cached_tokenizer()
            .and_then(|path| path.parent().map(|dir| dir.to_string_lossy().into_owned()))
        {
            return Ok(Some(dir));
        }
        tracing::warn!(
            "HuggingFace repo listing unavailable and no cached tokenizer snapshot found; \
             omitting shared processor source"
        );
        return Ok(None);
    };
    let mut snapshot_dir: Option<String> = None;
    let mut record_dir = |name: &str, path: &Path| {
        if snapshot_dir.is_none() {
            let dir = if name.contains('/') {
                path.parent().and_then(Path::parent)
            } else {
                path.parent()
            };
            snapshot_dir = dir.map(|dir| dir.to_string_lossy().into_owned());
        }
    };
    for name in [
        "tokenizer_config.json",
        "special_tokens_map.json",
        "config.json",
        "chat_template.json",
        "tokenizer.json",
        "tiktoken.model",
    ] {
        if names.contains(name) {
            let path = download(name)?;
            record_dir(name, &path);
        }
    }
    for name in names.iter().filter(|s| {
        s.ends_with(".jinja")
            && (!s.contains('/')
                || s.strip_prefix("additional_chat_templates/")
                    .is_some_and(|rest| !rest.contains('/')))
    }) {
        let path = download(name)?;
        record_dir(name, &path);
    }
    Ok(snapshot_dir)
}

/// FIPS builds never contact HuggingFace Hub: hf-hub's HTTP client (ureq)
/// hardcodes ring for TLS, which is not a FIPS-validated module.
const FIPS_NO_HUB: &str = "FIPS builds do not download from HuggingFace Hub (its TLS client \
                           is not FIPS-validated); pass --tokenizer-path with a local tokenizer file";

/// Download `file` from a HuggingFace repo id and return the cached local path.
fn download_repo_file(repo_id: &str, file: &str) -> Result<std::path::PathBuf> {
    use hf_hub::api::sync::ApiBuilder;
    if cfg!(feature = "fips") {
        anyhow::bail!("{FIPS_NO_HUB}");
    }
    let api = ApiBuilder::from_env()
        .build()
        .context("initialize HuggingFace Hub client")?;
    api.model(repo_id.to_string())
        .get(file)
        .with_context(|| format!("download {file} for HuggingFace repo {repo_id:?}"))
}

/// Look up `file` in the local HuggingFace Hub cache without making network
/// requests or logging warnings on miss.
fn cached_repo_file(repo_id: &str, file: &str) -> Option<std::path::PathBuf> {
    let cache = ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"]
        .iter()
        .find_map(|var| std::env::var_os(var).filter(|v| !v.is_empty()))
        .map(|dir| hf_hub::Cache::new(dir.into()))
        .unwrap_or_else(hf_hub::Cache::from_env);
    cache
        .model(repo_id.to_owned())
        .get(file)
        .filter(|path| path.is_file())
}

/// List the files an HF repo ships. `None` (with a warning) when the listing
/// fails, e.g. offline with a warm cache; callers fall back to the already
/// cached snapshot directory or individual cache-first downloads.
fn list_repo_files(repo_id: &str) -> Option<std::collections::HashSet<String>> {
    use hf_hub::api::sync::ApiBuilder;
    if cfg!(feature = "fips") {
        return None;
    }
    let listing = ApiBuilder::from_env()
        .build()
        .context("initialize HuggingFace Hub client")
        .and_then(|api| {
            api.model(repo_id.to_string())
                .info()
                .context("list repo files")
        });
    match listing {
        Ok(info) => Some(info.siblings.into_iter().map(|s| s.rfilename).collect()),
        Err(e) => {
            tracing::warn!(repo = %repo_id, error = %format!("{e:#}"),
                "could not list HuggingFace repo files; falling back to local cache");
            None
        }
    }
}

/// Files co-located with the tokenizer named by `source` (the same value passed
/// to [`load`]): siblings of a local `tokenizer.json`, or files of the same HF
/// repo. The repo is listed once so only files it ships are downloaded; a file
/// the model lacks resolves to `None` without a network round-trip.
pub struct ModelFiles {
    source: String,
    /// Directory of a local `tokenizer.json`; `None` for an HF repo id.
    local_dir: Option<std::path::PathBuf>,
    /// Repo listing; `None` when the Hub listing failed.
    repo_files: Option<std::collections::HashSet<String>>,
}

impl ModelFiles {
    pub fn open(source: &str) -> Self {
        let local_dir = (Path::new(source).is_file() || looks_like_path(source)).then(|| {
            Path::new(source)
                .parent()
                .map_or_else(Default::default, Path::to_path_buf)
        });
        let repo_files = match local_dir {
            Some(_) => None,
            None => list_repo_files(source),
        };
        Self {
            source: source.to_owned(),
            local_dir,
            repo_files,
        }
    }

    fn path(&self, file: &str) -> Option<std::path::PathBuf> {
        let path = match &self.local_dir {
            Some(dir) => dir.join(file),
            None => {
                if self
                    .repo_files
                    .as_ref()
                    .is_some_and(|files| !files.contains(file))
                {
                    return None;
                }
                match download_repo_file(&self.source, file) {
                    Ok(p) => p,
                    Err(e) => {
                        tracing::warn!(repo = %self.source, %file, error = %format!("{e:#}"),
                            "could not download; chat-formatter detection may be degraded for this \
                             model (check HF_TOKEN / network for a gated or private repo)");
                        return None;
                    }
                }
            }
        };
        path.is_file().then_some(path)
    }

    pub(super) fn tokenizer_source(&self) -> &str {
        &self.source
    }

    /// Materialize the template assets before the shared, offline selector reads
    /// the same snapshot as the tokenizer. Local tokenizers already have them.
    pub(super) fn processor_source(&self) -> Result<Option<String>> {
        resolve_processor_source_with(
            self.local_dir.as_deref(),
            self.repo_files.as_ref(),
            || {
                cached_repo_file(&self.source, "tokenizer.json")
                    .or_else(|| cached_repo_file(&self.source, "tiktoken.model"))
            },
            |name| download_repo_file(&self.source, name),
        )
    }

    /// Fail if the model may ship `file` but it cannot be downloaded,
    /// which the readers below only warn about and report as absent.
    fn ensure_downloaded(&self, file: &str) -> Result<()> {
        if self.local_dir.is_none()
            && self
                .repo_files
                .as_ref()
                .is_none_or(|files| files.contains(file))
        {
            download_repo_file(&self.source, file)?;
        }
        Ok(())
    }

    /// Read the text `file`; `None` when the model ships no such file.
    pub fn text(&self, file: &str) -> Result<Option<String>> {
        self.path(file)
            .map(|p| std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display())))
            .transpose()
    }

    /// Parse the JSON `file`; `None` when the model ships no such file.
    pub fn json(&self, file: &str) -> Result<Option<serde_json::Value>> {
        self.text(file)?
            .map(|text| serde_json::from_str(&text).with_context(|| format!("parse {file}")))
            .transpose()
    }
}

pub fn encode(t: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let enc = t.encode(text).context("encode")?;
    Ok(enc.into_token_ids())
}

#[cfg(test)]
mod model_files_tests {
    use super::ModelFiles;
    use serde_json::json;

    #[test]
    fn reads_sibling_json_and_template_files() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = dir.path().join("tokenizer.json");
        std::fs::write(&tokenizer, "{}").unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
        std::fs::write(dir.path().join("chat_template.jinja"), "{{ messages }}").unwrap();

        let files = ModelFiles::open(tokenizer.to_str().unwrap());
        assert_eq!(
            files.json("config.json").unwrap(),
            Some(json!({"model_type":"llama"}))
        );
        assert_eq!(
            files.text("chat_template.jinja").unwrap().as_deref(),
            Some("{{ messages }}")
        );
        assert!(files.json("tokenizer_config.json").unwrap().is_none());
        assert!(files.text("missing.jinja").unwrap().is_none());
    }

    #[test]
    fn invalid_json_is_an_error_instead_of_a_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = dir.path().join("tokenizer.json");
        std::fs::write(&tokenizer, "{}").unwrap();
        std::fs::write(dir.path().join("config.json"), "invalid JSON").unwrap();

        let files = ModelFiles::open(tokenizer.to_str().unwrap());
        let error = files.json("config.json").unwrap_err();
        assert!(error.to_string().contains("config.json"));
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use crate::tokenizer::stats::EncodeBackend;
    use serde_json::{json, Value};

    fn added(content: &str) -> Value {
        json!({"content": content, "special": true, "single_word": false,
            "normalized": false, "lstrip": false, "rstrip": false})
    }

    /// Keep an independent safe boundary so both the cold path and an actual cache hit
    /// exercise the unsafe spelling. Compare each backend with its own uncached encoder.
    fn check(mut tokens: Vec<Value>, config: Option<Value>, text: &str, keep_safe: bool) {
        if keep_safe {
            tokens.insert(0, added("[SAFE]"));
        }
        for (i, token) in tokens.iter_mut().enumerate() {
            token["id"] = json!(257 + i);
        }
        let mut data: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/tiny_tokenizer.json")).unwrap();
        data["model"]["type"] = json!("BPE");
        data["added_tokens"] = tokens.into();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, data.to_string()).unwrap();
        if let Some(config) = config {
            std::fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
        }
        let path = path.to_str().unwrap();
        let expected_boundaries = if keep_safe { vec!["[SAFE]"] } else { vec![] };
        assert_eq!(boundary_tokens(path).unwrap(), expected_boundaries);
        let text = if keep_safe {
            format!("[SAFE]{text}")
        } else {
            text.to_owned()
        };
        for backend in [TokenizerBackend::Hf, TokenizerBackend::Fast] {
            let (plain, _) = load_with(
                path,
                TokenizerConfig {
                    backend,
                    l1_cache_mb: 0,
                },
            )
            .unwrap();
            let expected = encode(&plain, &text).unwrap();
            let (cached, stats) = load_with(
                path,
                TokenizerConfig {
                    backend,
                    l1_cache_mb: 1,
                },
            )
            .unwrap();
            assert_eq!(
                stats.backend(),
                match backend {
                    TokenizerBackend::Hf => EncodeBackend::Hf,
                    TokenizerBackend::Fast => EncodeBackend::Fast,
                }
            );
            for pass in 0..3 {
                assert_eq!(
                    encode(&cached, &text).unwrap(),
                    expected,
                    "{backend:?}, pass {pass}: {text}"
                );
            }
            if keep_safe {
                assert!(stats.l1_tokens().0 > 0, "must exercise a cache hit");
            } else {
                assert_eq!(stats.l1_state(), L1State::DisabledNoSpecials);
                assert_eq!(stats.l1_tokens(), (0, 0));
            }
        }
    }

    #[test]
    fn l1_excludes_whole_word_boundaries() {
        let mut cat = added("cat");
        cat["single_word"] = json!(true);
        check(vec![cat], None, "catfish", true);
    }

    #[test]
    fn l1_excludes_overlapping_added_tokens() {
        check(
            vec![added("<x>"), added("<x>long")],
            None,
            "<x>longtail",
            true,
        );
        let mut ordinary = added("<x>long");
        ordinary["special"] = json!(false);
        check(vec![added("<x>"), ordinary], None, "<x>longtail", true);
        check(
            vec![added("<x>"), added(">tail")],
            None,
            "<x>tailmore",
            true,
        );
        check(vec![added("aba")], None, "ababa!", true);
        check(vec![added("猫猫")], None, "猫猫猫!", true);
    }

    #[test]
    fn l1_checks_sibling_special_token_declarations() {
        let mut cat = added("cat");
        cat["single_word"] = json!(true);
        check(
            vec![added("cat")],
            Some(json!({"added_tokens_decoder": {"258": cat}})),
            "catfish",
            true,
        );
        check(
            vec![added("<x>")],
            Some(json!({"added_tokens_decoder": {"259": added("<x>long")}})),
            "<x>longtail",
            true,
        );
    }

    #[test]
    fn l1_passes_through_without_safe_boundaries() {
        let mut cat = added("cat");
        cat["single_word"] = json!(true);
        check(vec![cat], None, "catfish", false);
    }

    #[test]
    fn resolve_processor_source_with_selects_listed_assets() {
        use std::collections::{BTreeSet, HashSet};

        // Missing repo listing falls back to the cached tokenizer snapshot dir when warm,
        // or returns `Ok(None)` without probing when cold.
        let warm_offline = resolve_processor_source_with(
            None,
            None,
            || Some(Path::new("/cache/offline/tokenizer.json").to_path_buf()),
            |_| unreachable!("warm offline cache should not probe downloads"),
        )
        .unwrap();
        assert_eq!(warm_offline.as_deref(), Some("/cache/offline"));

        let cold = resolve_processor_source_with(
            None,
            None,
            || None,
            |_| unreachable!("missing repo listing should not probe downloads"),
        )
        .unwrap();
        assert_eq!(cold, None);

        // With repo listing (`Some`), downloads only known assets + root/additional `.jinja`.
        let repo_files: HashSet<String> = [
            "tokenizer_config.json",
            "special_tokens_map.json",
            "config.json",
            "custom.jinja",
            "additional_chat_templates/tool_use.jinja",
            "additional_chat_templates/nested/deep.jinja",
            "sub/ignored.jinja",
            "model.safetensors",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let mut downloaded = BTreeSet::new();
        let dir = resolve_processor_source_with(
            None,
            Some(&repo_files),
            || None,
            |name| {
                downloaded.insert(name.to_owned());
                Ok(Path::new("/cache/snap").join(name))
            },
        )
        .unwrap();
        assert_eq!(dir.as_deref(), Some("/cache/snap"));
        assert_eq!(
            downloaded,
            BTreeSet::from([
                "additional_chat_templates/tool_use.jinja".to_owned(),
                "config.json".to_owned(),
                "custom.jinja".to_owned(),
                "special_tokens_map.json".to_owned(),
                "tokenizer_config.json".to_owned(),
            ])
        );

        // When only an `additional_chat_templates/*.jinja` file is downloaded, `snapshot_dir`
        // resolves to the snapshot root rather than the subdirectory.
        let additional_only: HashSet<String> =
            ["additional_chat_templates/tool_use.jinja".to_owned()]
                .into_iter()
                .collect();
        let dir = resolve_processor_source_with(
            None,
            Some(&additional_only),
            || None,
            |name| Ok(Path::new("/cache/snap").join(name)),
        )
        .unwrap();
        assert_eq!(dir.as_deref(), Some("/cache/snap"));
    }
}
