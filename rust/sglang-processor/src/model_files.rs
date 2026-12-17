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

/// Checkpoint template files discovered by Transformers' `PreTrainedTokenizerBase._from_pretrained`:
/// - `Single`: only `"default"` exists (root `chat_template.jinja` or lone
///   `additional_chat_templates/default.jinja`), which Transformers loads as a single `str`.
/// - `Named`: one or more non-default `additional_chat_templates/<stem>.jinja` files exist,
///   which Transformers loads as a dict replacing `tokenizer_config.json["chat_template"]`
///   (with `additional_chat_templates/default.jinja` overwriting root `chat_template.jinja`).
#[cfg(feature = "render")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CheckpointChatTemplates {
    None,
    Single(PathBuf),
    Named(Vec<(String, PathBuf)>),
}

#[cfg(feature = "render")]
impl CheckpointChatTemplates {
    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::None)
    }
}

/// Discover root `chat_template.jinja` (`"default"`) and sorted
/// `additional_chat_templates/<stem>.jinja` templates, plus a fallback
/// dedicated template file (`chat_template.json` or standalone `*.jinja`) when
/// no checkpoint `.jinja` templates exist.
#[cfg(feature = "render")]
pub(crate) fn discover_checkpoint_chat_templates(
    path: &str,
    revision: Option<&str>,
) -> (CheckpointChatTemplates, Option<PathBuf>) {
    let Some(directory) = model_directory(path, revision) else {
        return (CheckpointChatTemplates::None, None);
    };
    let templates = checkpoint_chat_templates_in_dir(&directory);
    let fallback = if templates.is_empty() {
        discover_chat_template_in_dir(&directory)
    } else {
        None
    };
    (templates, fallback)
}

#[cfg(feature = "render")]
fn checkpoint_chat_templates_in_dir(directory: &Path) -> CheckpointChatTemplates {
    let default = directory.join("chat_template.jinja");
    let mut templates: Vec<(String, PathBuf)> = Vec::new();
    if default.is_file() {
        templates.push(("default".into(), default));
    }
    for path in sorted_directory_files(&directory.join("additional_chat_templates")) {
        if path
            .extension()
            .is_some_and(|extension| extension == "jinja")
            && let Some(name) = path.file_stem().and_then(|name| name.to_str())
        {
            if let Some((_, existing)) = templates.iter_mut().find(|(key, _)| key == name) {
                *existing = path;
            } else {
                templates.push((name.to_owned(), path));
            }
        }
    }
    if templates.is_empty() {
        CheckpointChatTemplates::None
    } else if templates.len() == 1 && templates[0].0 == "default" {
        CheckpointChatTemplates::Single(templates.remove(0).1)
    } else {
        CheckpointChatTemplates::Named(templates)
    }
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

fn sorted_directory_files(directory: &Path) -> impl Iterator<Item = PathBuf> {
    let mut files = std::fs::read_dir(directory)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .collect::<Vec<_>>();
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
            discover_checkpoint_chat_templates(directory.to_str().unwrap(), None),
            (
                CheckpointChatTemplates::Named(vec![("tool_use".into(), template)]),
                None,
            )
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(feature = "render")]
    #[test]
    fn discovers_default_before_sorted_additional_templates() {
        let directory = temp_model_dir("default-and-additional");
        let default = directory.join("chat_template.jinja");
        std::fs::write(&default, "default {{ messages }}").unwrap();
        let named = directory.join("additional_chat_templates");
        std::fs::create_dir(&named).unwrap();
        let zebra = named.join("zebra.jinja");
        let alpha = named.join("alpha.jinja");
        std::fs::write(&zebra, "z").unwrap();
        std::fs::write(&alpha, "a").unwrap();

        assert_eq!(
            discover_checkpoint_chat_templates(directory.to_str().unwrap(), None),
            (
                CheckpointChatTemplates::Named(vec![
                    ("default".into(), default),
                    ("alpha".into(), alpha),
                    ("zebra".into(), zebra),
                ]),
                None,
            )
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(feature = "render")]
    #[test]
    fn root_only_is_single_and_additional_default_overwrites_root() {
        let directory = temp_model_dir("root-overwrite");
        let root_default = directory.join("chat_template.jinja");
        std::fs::write(&root_default, "root").unwrap();
        assert_eq!(
            discover_checkpoint_chat_templates(directory.to_str().unwrap(), None),
            (CheckpointChatTemplates::Single(root_default), None)
        );
        let named = directory.join("additional_chat_templates");
        std::fs::create_dir(&named).unwrap();
        let override_default = named.join("default.jinja");
        std::fs::write(&override_default, "additional default").unwrap();
        assert_eq!(
            discover_checkpoint_chat_templates(directory.to_str().unwrap(), None),
            (
                CheckpointChatTemplates::Single(override_default.clone()),
                None
            )
        );
        let tool_use = named.join("tool_use.jinja");
        std::fs::write(&tool_use, "tool").unwrap();
        assert_eq!(
            discover_checkpoint_chat_templates(directory.to_str().unwrap(), None),
            (
                CheckpointChatTemplates::Named(vec![
                    ("default".into(), override_default),
                    ("tool_use".into(), tool_use),
                ]),
                None,
            )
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
        std::fs::write(directory.join("chat_template.json"), "{}").unwrap();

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
            discover_checkpoint_chat_templates(directory.to_str().unwrap(), None),
            (
                CheckpointChatTemplates::None,
                Some(directory.join("chat_template.json")),
            )
        );

        std::fs::remove_dir_all(directory).unwrap();
    }
}
