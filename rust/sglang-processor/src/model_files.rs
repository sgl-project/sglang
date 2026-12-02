//! Model file resolution from local paths and the HF hub cache.

use std::path::{Path, PathBuf};

/// Resolve a model file from the tokenizer source: a dir → `dir/<file>`, a file →
/// its sibling, else an HF Hub repo id → the local cache. `None` if not found.
pub fn resolve_model_file(path: &str, revision: Option<&str>, filename: &str) -> Option<String> {
    let p = Path::new(path);
    if p.is_dir() {
        let f = p.join(filename);
        return f.is_file().then(|| f.to_string_lossy().into_owned());
    }
    if p.is_file() {
        // `path` is a file (e.g. `tokenizer.json`); look for the sibling.
        let f = p.parent()?.join(filename);
        return f.is_file().then(|| f.to_string_lossy().into_owned());
    }
    // Not a local path → HF Hub repo id (offline cache lookup).
    resolve_from_hub_cache(path, revision, filename)
}

/// Resolve the tokenizer source used by the renderer.
pub fn resolve_tokenizer_file(path: &str, revision: Option<&str>) -> Option<String> {
    let input = Path::new(path);
    if input.is_file() && is_supported_tokenizer_file(input) {
        return Some(input.to_string_lossy().into_owned());
    }
    let directory = model_directory(path, revision)?;
    discover_tokenizer_in_dir(&directory).map(|path| path.to_string_lossy().into_owned())
}

/// Resolve a dedicated Hugging Face chat-template file when the template is
/// not embedded in `tokenizer_config.json`.
#[cfg(feature = "render")]
pub(crate) fn resolve_chat_template_file(path: &str, revision: Option<&str>) -> Option<String> {
    let directory = model_directory(path, revision)?;
    discover_chat_template_in_dir(&directory).map(|path| path.to_string_lossy().into_owned())
}

#[cfg(feature = "render")]
pub(crate) fn checkpoint_chat_templates(
    path: &str,
    revision: Option<&str>,
) -> Vec<(String, PathBuf)> {
    let Some(directory) = model_directory(path, revision) else {
        return Vec::new();
    };
    let default = directory.join("chat_template.jinja");
    let mut templates = Vec::new();
    if default.is_file() {
        templates.push(("default".into(), default));
    }
    for path in sorted_directory_files(&directory.join("additional_chat_templates")) {
        if path
            .extension()
            .is_some_and(|extension| extension == "jinja")
            && let Some(name) = path.file_stem().and_then(|name| name.to_str())
        {
            templates.push((name.to_owned(), path));
        }
    }
    templates
}

fn model_directory(path: &str, revision: Option<&str>) -> Option<PathBuf> {
    let input = Path::new(path);
    if input.is_dir() {
        return Some(input.to_path_buf());
    }
    if input.is_file() {
        return input.parent().map(Path::to_path_buf);
    }
    [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "tiktoken.model",
    ]
    .into_iter()
    .find_map(|name| hub_file(path, revision, name))
    .and_then(|file| file.parent().map(Path::to_path_buf))
}

fn discover_tokenizer_in_dir(directory: &Path) -> Option<PathBuf> {
    let tokenizer_config = directory.join("tokenizer_config.json");
    let prefers_tiktoken = std::fs::read_to_string(tokenizer_config)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|config| {
            config
                .get("tokenizer_class")
                .and_then(serde_json::Value::as_str)
                .map(|class| class.to_ascii_lowercase().contains("tiktoken"))
        })
        .unwrap_or(false);
    let hugging_face = directory.join("tokenizer.json");
    let tiktoken = directory.join("tiktoken.model");
    let discovered_tiktoken = || {
        sorted_directory_files(directory).find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".tiktoken"))
        })
    };
    if prefers_tiktoken {
        tiktoken
            .is_file()
            .then_some(tiktoken)
            .or_else(discovered_tiktoken)
            .or_else(|| hugging_face.is_file().then_some(hugging_face))
    } else {
        hugging_face
            .is_file()
            .then_some(hugging_face)
            .or_else(|| tiktoken.is_file().then_some(tiktoken))
            .or_else(discovered_tiktoken)
    }
}

#[cfg(feature = "render")]
fn discover_chat_template_in_dir(directory: &Path) -> Option<PathBuf> {
    for name in ["chat_template.json", "chat_template.jinja"] {
        let candidate = directory.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    sorted_directory_files(directory).find(|path| {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".jinja"))
    })
}

fn directory_files(directory: &Path) -> impl Iterator<Item = PathBuf> {
    std::fs::read_dir(directory)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
}

fn sorted_directory_files(directory: &Path) -> impl Iterator<Item = PathBuf> {
    let mut files = directory_files(directory).collect::<Vec<_>>();
    files.sort();
    files.into_iter()
}

fn is_supported_tokenizer_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            name == "tokenizer.json" || name == "tiktoken.model" || name.ends_with(".tiktoken")
        })
}

/// Locate a file for an HF Hub repo id in the local cache. Offline —
/// the scheduler pre-downloads the model. `None` if not cached.
fn resolve_from_hub_cache(repo_id: &str, revision: Option<&str>, filename: &str) -> Option<String> {
    hub_file(repo_id, revision, filename).map(|path| path.to_string_lossy().into_owned())
}

fn hub_file(repo_id: &str, revision: Option<&str>, filename: &str) -> Option<PathBuf> {
    use hf_hub::{Cache, Repo, RepoType};

    // Python resolves the cache dir as HF_HUB_CACHE > HUGGINGFACE_HUB_CACHE >
    // HF_HOME/hub > ~/.cache/huggingface/hub; the hf-hub crate only knows
    // HF_HOME. Honor the explicit cache-dir overrides first, or the Rust
    // server misses models the Python scheduler already downloaded.
    let cache = ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"]
        .iter()
        .find_map(|var| std::env::var(var).ok())
        .map(|dir| Cache::new(dir.into()))
        .unwrap_or_else(Cache::from_env);
    let repo = Repo::with_revision(
        repo_id.to_string(),
        RepoType::Model,
        revision.unwrap_or("main").to_string(),
    );
    // hf-hub resolves only refs; like huggingface_hub, also find a pinned commit's snapshot.
    let pinned = revision
        .filter(|commit| commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(|commit| {
            let snapshots = cache.path().join(repo.folder_name()).join("snapshots");
            snapshots.join(commit).join(filename)
        })
        .filter(|path| path.is_file());
    pinned.or_else(|| cache.repo(repo).get(filename))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_TEMP_DIR: AtomicU64 = AtomicU64::new(0);

    fn temp_model_dir(label: &str) -> PathBuf {
        let sequence = NEXT_TEMP_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sglang-processor-{label}-{}-{sequence}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[cfg(feature = "render")]
    #[test]
    fn discovers_an_additional_template_without_a_root_template() {
        let directory = temp_model_dir("additional-templates");
        let named = directory.join("additional_chat_templates");
        std::fs::create_dir(&named).unwrap();
        let template = named.join("tool_use.jinja");
        std::fs::write(&template, "{{ messages }}").unwrap();
        std::fs::write(named.join("ignored.txt"), "").unwrap();

        assert_eq!(
            checkpoint_chat_templates(directory.to_str().unwrap(), None),
            vec![("tool_use".into(), template)]
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn model_discovery_finds_tiktoken_and_dedicated_chat_template() {
        let directory = temp_model_dir("model-files");
        std::fs::write(
            directory.join("tokenizer_config.json"),
            r#"{"tokenizer_class":"KimiTikTokenTokenizer"}"#,
        )
        .unwrap();
        std::fs::write(directory.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(directory.join("tokenizer.tiktoken"), "token").unwrap();
        std::fs::write(directory.join("chat_template.jinja"), "{{ messages }}").unwrap();

        assert_eq!(
            resolve_tokenizer_file(directory.to_str().unwrap(), None),
            Some(
                directory
                    .join("tokenizer.tiktoken")
                    .to_string_lossy()
                    .into_owned()
            )
        );
        #[cfg(feature = "render")]
        assert_eq!(
            resolve_chat_template_file(directory.to_str().unwrap(), None),
            Some(
                directory
                    .join("chat_template.jinja")
                    .to_string_lossy()
                    .into_owned()
            )
        );

        std::fs::remove_dir_all(directory).unwrap();
    }
}
