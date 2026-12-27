//! Tokenizer and corpus files: the local HF cache first, then the Hub.
//!
//! The cache lookup mirrors `rust/sglang-server`'s `resolve_model_file`, so a
//! model the Python scheduler already downloaded is found without network
//! access. Only a cache miss reaches the Hub, using `huggingface_hub`'s
//! `HF_ENDPOINT` and login-token resolution, and the download is cached for
//! the next run.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use tokenizers::pipeline::Tokenizer;

pub const SHAREGPT_REPO: &str = "anon8231489123/ShareGPT_Vicuna_unfiltered";
pub const SHAREGPT_FILE: &str = "ShareGPT_V3_unfiltered_cleaned_split.json";

/// `huggingface_hub`'s default Hub endpoint; `HF_ENDPOINT` overrides it.
const DEFAULT_HUB_ENDPOINT: &str = "https://huggingface.co";

/// Locate a `tokenizer.json`, given a file, a directory holding one, or an HF
/// repo id.
pub async fn resolve_tokenizer(http: &reqwest::Client, source: &str) -> Result<PathBuf> {
    resolve_file(http, source, "tokenizer.json", RepoKind::Model)
        .await
        .with_context(|| format!("cannot find a tokenizer for {source}"))
}

/// Load a tokenizer from an already-resolved path.
pub fn load_tokenizer(path: &Path) -> Result<Tokenizer> {
    let raw =
        std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    let mut config: serde_json::Value =
        serde_json::from_str(&raw).with_context(|| format!("cannot parse {}", path.display()))?;
    tokenizers::canonicalize_value(&mut config)
        .map_err(|error| anyhow::anyhow!("{}: {error}", path.display()))
        .context("tokenizer.json failed to canonicalize")?;
    let canonical = serde_json::to_string(&config)
        .with_context(|| format!("cannot serialize {}", path.display()))?;
    tokenizers::from_json(&canonical)
        .map_err(|error| anyhow::anyhow!("{}: {error}", path.display()))
        .context("tokenizer.json failed to load")
}

/// The ShareGPT conversations file, from `--dataset-path` or the Hub.
pub async fn resolve_sharegpt(http: &reqwest::Client, dataset_path: &str) -> Result<PathBuf> {
    if !dataset_path.is_empty() {
        let path = PathBuf::from(dataset_path);
        anyhow::ensure!(
            path.is_file(),
            "--dataset-path {dataset_path} is not a file"
        );
        return Ok(path);
    }
    resolve_file(http, SHAREGPT_REPO, SHAREGPT_FILE, RepoKind::Dataset)
        .await
        .context("cannot obtain the ShareGPT dataset; pass --dataset-path")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RepoKind {
    Model,
    Dataset,
}

impl RepoKind {
    /// The Hub URL segment; a dataset repo is namespaced, a model repo is not.
    fn url_prefix(self) -> &'static str {
        match self {
            Self::Model => "",
            Self::Dataset => "datasets/",
        }
    }

    fn hub_type(self) -> hf_hub::RepoType {
        match self {
            Self::Model => hf_hub::RepoType::Model,
            Self::Dataset => hf_hub::RepoType::Dataset,
        }
    }
}

/// The Hub endpoint downloads use, as `huggingface_hub` resolves `HF_ENDPOINT`
/// with a trailing slash stripped.
fn hub_endpoint(configured: Option<String>) -> String {
    configured
        .unwrap_or_else(|| DEFAULT_HUB_ENDPOINT.to_owned())
        .trim_end_matches('/')
        .to_owned()
}

/// The Hub URL for `filename` in `repo_id`, as `huggingface_hub` spells it.
fn hub_url(endpoint: &str, repo_id: &str, filename: &str, kind: RepoKind) -> String {
    format!(
        "{endpoint}/{}{repo_id}/resolve/main/{filename}",
        kind.url_prefix()
    )
}

/// A local path as given, a file inside a given directory, or `filename` from
/// the repo `source` names.
async fn resolve_file(
    http: &reqwest::Client,
    source: &str,
    filename: &str,
    kind: RepoKind,
) -> Result<PathBuf> {
    let path = Path::new(source);
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        let candidate = path.join(filename);
        anyhow::ensure!(candidate.is_file(), "{} has no {filename}", path.display());
        return Ok(candidate);
    }
    if let Some(cached) = from_hub_cache(source, filename, kind) {
        return Ok(cached);
    }
    download(http, source, filename, kind).await
}

/// Look `filename` up in the local HF hub cache. Python resolves the cache
/// directory as `HF_HUB_CACHE` > `HUGGINGFACE_HUB_CACHE` > `HF_HOME/hub`,
/// while the hf-hub crate only knows `HF_HOME`; honour the overrides first or
/// a model the scheduler downloaded is missed.
fn from_hub_cache(repo_id: &str, filename: &str, kind: RepoKind) -> Option<PathBuf> {
    use hf_hub::{Cache, Repo};

    let cache = ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"]
        .iter()
        .find_map(|var| std::env::var(var).ok())
        .map(|dir| Cache::new(dir.into()))
        .unwrap_or_else(Cache::from_env);
    cache
        .repo(Repo::with_revision(
            repo_id.to_owned(),
            kind.hub_type(),
            "main".to_owned(),
        ))
        .get(filename)
}

/// Fetch `filename` from the Hub into this crate's own cache directory.
/// Downloads to a temporary file and renames, so an interrupted run does not
/// leave a truncated file that the next one would read as complete.
async fn download(
    http: &reqwest::Client,
    repo_id: &str,
    filename: &str,
    kind: RepoKind,
) -> Result<PathBuf> {
    let destination = download_cache_dir()?.join(format!(
        "{}--{filename}",
        repo_id.replace(['/', '\\'], "--")
    ));
    if destination.is_file() {
        return Ok(destination);
    }

    let url = hub_url(
        &hub_endpoint(std::env::var("HF_ENDPOINT").ok()),
        repo_id,
        filename,
        kind,
    );
    eprintln!("downloading {url}");
    let mut request = http.get(&url);
    if let Some(token) = hf_token() {
        request = request.bearer_auth(token);
    }
    let response = request.send().await.with_context(|| format!("GET {url}"))?;
    anyhow::ensure!(
        response.status().is_success(),
        "GET {url} returned {}",
        response.status()
    );
    let body = response.bytes().await?;

    let partial = destination.with_extension("partial");
    std::fs::write(&partial, &body)
        .with_context(|| format!("cannot write {}", partial.display()))?;
    std::fs::rename(&partial, &destination)?;
    eprintln!("cached at {}", destination.display());
    Ok(destination)
}

/// The value `huggingface_hub.get_token` accepts from a token string: CR/LF
/// dropped, then surrounding whitespace stripped; empty is no token.
fn clean_token(token: &str) -> Option<String> {
    let token = token.replace(['\r', '\n'], "");
    let token = token.trim();
    (!token.is_empty()).then(|| token.to_owned())
}

/// `huggingface_hub`'s token file: `HF_TOKEN_PATH`, else `HF_HOME/token`, else
/// `XDG_CACHE_HOME/huggingface/token`, else `~/.cache/huggingface/token`.
fn token_path(
    hf_token_path: Option<PathBuf>,
    hf_home: Option<PathBuf>,
    xdg_cache_home: Option<PathBuf>,
    home: Option<PathBuf>,
) -> Option<PathBuf> {
    if let Some(path) = hf_token_path {
        return Some(path);
    }
    let base = hf_home.or_else(|| {
        xdg_cache_home
            .map(|cache| cache.join("huggingface"))
            .or_else(|| home.map(|home| home.join(".cache").join("huggingface")))
    })?;
    Some(base.join("token"))
}

/// The token `hf auth login` stored, for a gated tokenizer or dataset.
fn stored_token() -> Option<String> {
    let path = token_path(
        std::env::var_os("HF_TOKEN_PATH").map(PathBuf::from),
        std::env::var_os("HF_HOME").map(PathBuf::from),
        std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from),
        std::env::var_os("HOME").map(PathBuf::from),
    )?;
    clean_token(&std::fs::read_to_string(path).ok()?)
}

/// `os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")`,
/// where an empty `HF_TOKEN` falls through but whitespace does not.
fn environment_token(hf_token: Option<&str>, legacy_token: Option<&str>) -> Option<String> {
    let raw = hf_token
        .filter(|token| !token.is_empty())
        .or_else(|| legacy_token.filter(|token| !token.is_empty()));
    raw.and_then(clean_token)
}

fn hf_token() -> Option<String> {
    let hf_token = std::env::var("HF_TOKEN").ok();
    let legacy_token = std::env::var("HUGGING_FACE_HUB_TOKEN").ok();
    environment_token(hf_token.as_deref(), legacy_token.as_deref()).or_else(stored_token)
}

/// Where downloads land: under the HF home when one is set, else a per-user
/// directory in the temp dir.
fn download_cache_dir() -> Result<PathBuf> {
    let root = std::env::var("HF_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir())
        .join("sglang-bench");
    std::fs::create_dir_all(&root).with_context(|| format!("cannot create {}", root.display()))?;
    Ok(root)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A path that exists is used as given; a directory is searched for the
    /// file; a missing file inside a real directory is an error rather than a
    /// silent fall through to a Hub download of the directory's name.
    #[tokio::test]
    async fn local_paths_resolve_before_the_hub() {
        let dir = std::env::temp_dir().join(format!("sglang-bench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tokenizer.json");
        std::fs::write(&file, b"{}").unwrap();

        let http = reqwest::Client::new();
        let from_file = resolve_file(
            &http,
            file.to_str().unwrap(),
            "tokenizer.json",
            RepoKind::Model,
        )
        .await;
        assert_eq!(from_file.unwrap(), file);

        let from_dir = resolve_file(
            &http,
            dir.to_str().unwrap(),
            "tokenizer.json",
            RepoKind::Model,
        )
        .await;
        assert_eq!(from_dir.unwrap(), file);

        let missing =
            resolve_file(&http, dir.to_str().unwrap(), "absent.json", RepoKind::Model).await;
        assert!(missing.is_err());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A dataset repo lives under a different Hub path than a model repo;
    /// swapping them yields a 404 on every download.
    #[test]
    fn dataset_and_model_repos_use_different_url_prefixes() {
        assert_eq!(RepoKind::Model.url_prefix(), "");
        assert_eq!(RepoKind::Dataset.url_prefix(), "datasets/");
    }

    /// `HF_ENDPOINT` replaces the hardcoded Hub origin, with `huggingface_hub`'s
    /// trailing-slash stripping, and keeps the model/dataset path split.
    #[test]
    fn hub_urls_follow_hf_endpoint() {
        assert_eq!(hub_endpoint(None), DEFAULT_HUB_ENDPOINT);
        let mirror = hub_endpoint(Some("https://hf-mirror.example/".into()));
        assert_eq!(mirror, "https://hf-mirror.example");
        assert_eq!(
            hub_url(&mirror, "org/model", "tokenizer.json", RepoKind::Model),
            "https://hf-mirror.example/org/model/resolve/main/tokenizer.json"
        );
        assert_eq!(
            hub_url(
                DEFAULT_HUB_ENDPOINT,
                SHAREGPT_REPO,
                SHAREGPT_FILE,
                RepoKind::Dataset,
            ),
            format!("{DEFAULT_HUB_ENDPOINT}/datasets/{SHAREGPT_REPO}/resolve/main/{SHAREGPT_FILE}")
        );
    }

    /// The token file is found where `huggingface_hub` looks: `HF_TOKEN_PATH`,
    /// then `HF_HOME`, `XDG_CACHE_HOME`, and the home cache, in that order.
    #[test]
    fn token_path_follows_huggingface_hub() {
        let path = |value: &str| Some(PathBuf::from(value));
        assert_eq!(
            token_path(path("/token"), path("/home"), path("/xdg"), path("/user")),
            path("/token")
        );
        assert_eq!(
            token_path(None, path("/home"), path("/xdg"), path("/user")),
            Some(PathBuf::from("/home/token"))
        );
        assert_eq!(
            token_path(None, None, path("/xdg"), path("/user")),
            Some(PathBuf::from("/xdg/huggingface/token"))
        );
        assert_eq!(
            token_path(None, None, None, path("/user")),
            Some(PathBuf::from("/user/.cache/huggingface/token"))
        );
        assert_eq!(token_path(None, None, None, None), None);
    }

    /// A token file's newlines and surrounding whitespace are stripped, and a
    /// whitespace-only file holds no token.
    #[test]
    fn stored_token_is_cleaned() {
        assert_eq!(clean_token("  hf_test \r\n"), Some("hf_test".into()));
        assert_eq!(clean_token(" \n"), None);
    }

    /// Environment tokens follow `huggingface_hub`: `HF_TOKEN` wins over the
    /// legacy name unless it is absent or empty; whitespace-only is no token.
    #[test]
    fn environment_tokens_follow_huggingface_hub() {
        assert_eq!(
            environment_token(Some(" hf_env \n"), Some("hf_legacy")),
            Some("hf_env".into())
        );
        assert_eq!(
            environment_token(Some(""), Some(" hf_legacy\n")),
            Some("hf_legacy".into())
        );
        assert_eq!(environment_token(Some("   "), Some("hf_legacy")), None);
        assert_eq!(environment_token(None, Some("")), None);
    }

    #[tokio::test]
    async fn an_explicit_dataset_path_must_exist() {
        let http = reqwest::Client::new();
        assert!(
            resolve_sharegpt(&http, "/nonexistent/sharegpt.json")
                .await
                .is_err()
        );
    }
}
