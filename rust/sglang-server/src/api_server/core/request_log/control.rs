//! The [`RequestLog`] in force, which `/configure_logging` changes while the
//! server runs, as Python's `TokenizerManager.configure_logging` changes its
//! request logger and dump settings. A request keeps the log it arrived under
//! to its end: one that arrived before logging was turned on has no `Finish`
//! line, and one that arrived before the dumps were is in none.

use std::sync::{Arc, Mutex};

use arc_swap::ArcSwapOption;

use super::dump::DumpTarget;
use super::{LogSink, RequestDumper, RequestLog, RequestLogger, Targets, lock};
use crate::message::config::{RequestLogConfig, RuntimeLoggingConfig, ServerArgs};
use crate::message::io_struct::LoggingConfig;

pub(crate) struct RequestLogControl {
    /// `None` while nothing is logged or kept, so requests pay nothing.
    current: ArcSwapOption<RequestLog>,
    /// `None` on a server that takes no changes (built in tests).
    runtime: Option<Runtime>,
}

/// What a change builds the next log from.
struct Runtime {
    config: RuntimeLoggingConfig,
    /// The launched log, without its logger.
    base: RequestLog,
    dumper: Arc<RequestDumper>,
    settings: Mutex<Settings>,
}

/// Python's `RequestLogger` and dump settings, each kept until it is changed.
#[derive(Clone)]
struct Settings {
    log_requests: bool,
    log_requests_level: i64,
    json: bool,
    /// Opened when logging is first turned on.
    targets: Option<Arc<Targets>>,
    /// Empty for no dumps.
    dump_requests_folder: String,
    dump_requests_threshold: usize,
    dump_requests_exclude_meta_keys: Vec<String>,
}

impl RequestLogControl {
    /// The log `args` launches with; an error when a log file cannot be
    /// opened.
    pub(crate) fn from_server_args(args: &ServerArgs) -> Result<Arc<Self>, String> {
        let base = RequestLog::without_logger(args);
        let mut log = base.clone();
        let mut targets = None;
        if let Some(config) = &args.request_log {
            let opened = targets.insert(Arc::new(Targets::open(config)?));
            log.logger = Some(logger(config, opened)?);
        }
        let runtime = match args.runtime_logging.clone() {
            Some(config) => Some(Runtime {
                dumper: Arc::new(RequestDumper::new(
                    &config,
                    args.server_added_custom_params.clone(),
                )?),
                settings: Mutex::new(Settings {
                    log_requests: args.request_log.is_some(),
                    log_requests_level: config.log_requests_level,
                    json: config.json,
                    targets,
                    // Python's `init_request_logging_and_dumping`.
                    dump_requests_folder: String::new(),
                    dump_requests_threshold: 1000,
                    dump_requests_exclude_meta_keys: vec![
                        "routed_experts".into(),
                        "hidden_states".into(),
                    ],
                }),
                config,
                base,
            }),
            None => None,
        };
        Ok(Arc::new(Self {
            current: ArcSwapOption::new(log.is_on().then(|| Arc::new(log))),
            runtime,
        }))
    }

    /// A log that takes no changes.
    #[cfg(test)]
    pub(crate) fn fixed(log: Arc<RequestLog>) -> Arc<Self> {
        Arc::new(Self {
            current: ArcSwapOption::new(Some(log)),
            runtime: None,
        })
    }

    /// Nothing on, and only the dumps to turn on.
    #[cfg(test)]
    pub(crate) fn off() -> Arc<Self> {
        let settings = RequestLogConfig {
            max_length: 2048,
            skip_names: Vec::new(),
            out_skip_names: Vec::new(),
            json: false,
            class_name: "GenerateReqInput".into(),
            fields: Vec::new(),
            batch_item_fields: Vec::new(),
            batch_shared_fields: Vec::new(),
            headers: Vec::new(),
            exceeded_ms: -1,
            openai_requests: false,
            chat_completion_fields: Vec::new(),
            completion_fields: Vec::new(),
            stdout: true,
            files: Vec::new(),
        };
        Self::from_server_args(&ServerArgs {
            runtime_logging: Some(RuntimeLoggingConfig {
                log_requests_level: 2,
                json: false,
                modes: vec![(2, settings)],
                request_module: "sglang.srt.managers.io_struct".into(),
                request_defaults: vec![("rid".into(), "null".into())],
            }),
            ..Default::default()
        })
        .unwrap()
    }

    /// The log in force; `None` while nothing is on.
    pub(crate) fn current(&self) -> Option<Arc<RequestLog>> {
        self.current.load_full()
    }

    /// The dumps to write; `None` on a server that takes no changes.
    pub(crate) fn dumper(&self) -> Option<&Arc<RequestDumper>> {
        Some(&self.runtime.as_ref()?.dumper)
    }

    /// Apply the settings `change` names, all or none, to the requests that
    /// arrive from now on. Creates the dump folder and may open log files, so
    /// it blocks.
    pub(crate) fn configure(&self, change: &LoggingConfig) -> Result<(), String> {
        if change.crash_dump_folder.is_some() {
            return Err(
                "crash_dump_folder is fixed at launch on the Rust server: the launching process \
                 waits for the dump only with --crash-dump-folder"
                    .into(),
            );
        }
        let Some(runtime) = &self.runtime else {
            return Err("this server's request logging cannot be changed".into());
        };
        let mut settings = lock(&runtime.settings);
        let mut next = settings.clone();
        next.update(change)?;

        let mut log = runtime.base.clone();
        let config = runtime.log_config(&next)?;
        if next.log_requests {
            let targets = match &next.targets {
                Some(targets) => targets,
                None => next.targets.insert(Arc::new(Targets::open(config)?)),
            };
            log.logger = Some(logger(config, targets)?);
        }
        let target = next.dump_target()?;
        log.dumper = target.is_some().then(|| runtime.dumper.clone());
        runtime.dumper.set_target(target);
        self.current.store(log.is_on().then(|| Arc::new(log)));
        *settings = next;
        Ok(())
    }
}

fn logger(config: &RequestLogConfig, targets: &Arc<Targets>) -> Result<Arc<RequestLogger>, String> {
    let sink = LogSink::Targets(targets.clone());
    Ok(Arc::new(RequestLogger::new(config.clone(), sink)?))
}

impl Runtime {
    fn log_config(&self, settings: &Settings) -> Result<&RequestLogConfig, String> {
        self.config
            .modes
            .iter()
            .find(|(level, config)| {
                *level == settings.log_requests_level && config.json == settings.json
            })
            .map(|(_, config)| config)
            .ok_or_else(|| {
                format!(
                    "invalid log_requests_level: {}",
                    settings.log_requests_level
                )
            })
    }
}

impl Settings {
    fn update(&mut self, change: &LoggingConfig) -> Result<(), String> {
        if let Some(on) = change.log_requests {
            self.log_requests = on;
        }
        if let Some(level) = change.log_requests_level {
            self.log_requests_level = level;
        }
        if let Some(format) = &change.log_requests_format {
            self.json = match format.as_str() {
                "json" => true,
                "text" => false,
                _ => return Err(format!("invalid log_requests_format: {format:?}")),
            };
        }
        if let Some(folder) = &change.dump_requests_folder {
            self.dump_requests_folder = folder.clone();
        }
        if let Some(threshold) = change.dump_requests_threshold {
            self.dump_requests_threshold = usize::try_from(threshold)
                .ok()
                .filter(|threshold| *threshold > 0)
                .ok_or_else(|| {
                    format!("dump_requests_threshold must be at least 1, got {threshold}")
                })?;
        }
        if let Some(keys) = &change.dump_requests_exclude_meta_keys {
            self.dump_requests_exclude_meta_keys = keys.clone();
        }
        Ok(())
    }

    /// Where the dumps go. The folder is created and checked now, while the
    /// error still reaches whoever asked for the dumps.
    fn dump_target(&self) -> Result<Option<DumpTarget>, String> {
        use rustix::fs::Access;

        let folder = &self.dump_requests_folder;
        if folder.is_empty() {
            return Ok(None);
        }
        std::fs::create_dir_all(folder)
            .and_then(|()| {
                Ok(rustix::fs::access(
                    folder.as_str(),
                    Access::WRITE_OK | Access::EXEC_OK,
                )?)
            })
            .map_err(|e| format!("cannot write to dump_requests_folder {folder:?}: {e}"))?;
        Ok(Some(DumpTarget {
            folder: folder.clone(),
            threshold: self.dump_requests_threshold,
            exclude_meta_keys: self
                .dump_requests_exclude_meta_keys
                .iter()
                .cloned()
                .collect(),
        }))
    }
}
