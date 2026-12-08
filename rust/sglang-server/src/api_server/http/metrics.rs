//! `GET /metrics`: the port of Python's `add_prometheus_middleware`. With
//! `--enable-metrics` every process writes its prometheus_client samples
//! under `PROMETHEUS_MULTIPROC_DIR`, this frontend included (see
//! [`crate::api_server::core::FrontendMetrics`]); each scrape merges all of
//! them and renders the text format (see [`crate::utils::prometheus`]), off
//! the GIL.

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;

use super::app::AppState;
use super::auth::DeclaredRoute;
use crate::api_server::core::FrontendMetrics;
use crate::utils::prometheus;

/// Python's `CONTENT_TYPE_PLAIN_0_0_4`, the type it answers a scrape that
/// does not ask for OpenMetrics.
const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Mounted only when metrics are enabled; Python has no `/metrics` otherwise.
/// Python's mount also answers any `/metrics` subpath.
pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .declared_route("/metrics", get(metrics))
        .declared_route("/metrics/", get(metrics))
        .declared_route("/metrics/{*path}", get(metrics))
}

async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let Some(config) = &state.server_args.metrics else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let dir = PathBuf::from(&config.multiproc_dir);
    let frontend = state.core.metrics().cloned();
    // Writing this frontend's file and reading every process's is blocking
    // file I/O. The write is best effort: what is on disk is still served.
    let collected = tokio::task::spawn_blocking(move || {
        if let Some(frontend) = &frontend {
            frontend.flush_or_warn();
        }
        let files = prometheus::read_dir_files(&dir)?;
        let mut families = prometheus::merge(
            files
                .iter()
                .map(|(name, data)| (name.as_str(), data.as_slice())),
        );
        // Only the serving listener can supply its current render configuration.
        families.retain(|family| family.name != FrontendMetrics::RENDER_INFO);
        families.extend(frontend.as_deref().and_then(FrontendMetrics::render_info));
        Ok::<_, std::io::Error>(prometheus::render(&families))
    })
    .await;
    match collected {
        Ok(Ok(text)) => ([(header::CONTENT_TYPE, CONTENT_TYPE)], text).into_response(),
        Ok(Err(error)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("reading {}: {error}", config.multiproc_dir),
        )
            .into_response(),
        Err(error) => (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::config::{DisaggregationMode, MetricsConfig, ServerArgs};
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    fn app(config: MetricsConfig, frontend: Option<Arc<FrontendMetrics>>) -> Router {
        let server_args = Arc::new(ServerArgs {
            metrics: Some(config),
            ..Default::default()
        });
        let state = Arc::new(AppState {
            core: crate::api_server::handlers::CoreHandle::new(
                flume::unbounded().0,
                flume::unbounded().0,
                crate::api_server::handlers::CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: Default::default(),
                    metrics: frontend,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            ),
            generation_policy: crate::message::request::GenerationPolicy::from(
                server_args.as_ref(),
            ),
            server_args,
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });
        routes().with_state(state)
    }

    async fn get(app: Router, uri: &str) -> (StatusCode, String, String) {
        let response = app
            .oneshot(Request::get(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let content_type = response
            .headers()
            .get(header::CONTENT_TYPE)
            .map(|value| value.to_str().unwrap().to_owned())
            .unwrap_or_default();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (
            status,
            content_type,
            String::from_utf8(body.to_vec()).unwrap(),
        )
    }

    #[tokio::test]
    async fn render_info_tracks_only_the_scraped_listener() {
        let dir = std::env::temp_dir().join(format!("render-info-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let name = FrontendMetrics::RENDER_INFO;
        let old = prometheus::Entry {
            key: prometheus::mmap_key(
                name,
                name,
                &[("render_fingerprint".into(), "old".into())],
                "Old.",
            ),
            value: 1.0,
            timestamp: 0.0,
        };
        let data = prometheus::encode_entries([&old]);
        prometheus::write_file(&dir, "gauge_max_1.db", &data).unwrap();

        let listener = |model: &str, digest: Option<&str>| {
            let mut config = MetricsConfig::for_dir(&dir);
            config.labels.insert("model_name".into(), model.into());
            config.labels.insert("site".into(), "a\"b".into());
            config
                .labels
                .insert("render_fingerprint".into(), "custom".into());
            let mut frontend = FrontendMetrics::new(&config, DisaggregationMode::Null).unwrap();
            frontend.render_fingerprint = digest.map(str::to_owned);
            app(config, Some(Arc::new(frontend)))
        };
        let first = listener("model-a", Some("abc"));
        let second = listener("model-b", Some("def"));
        for (app, model, digest) in [
            (first.clone(), "model-a", "abc"),
            (second, "model-b", "def"),
            (first, "model-a", "abc"),
        ] {
            let (status, _, body) = get(app, "/metrics").await;
            assert_eq!(status, StatusCode::OK);
            let lines: Vec<_> = body.lines().filter(|line| line.contains(name)).collect();
            let sample = format!(
                r#"{name}{{model_name="{model}",render_fingerprint="{digest}",site="a\"b"}} 1.0"#
            );
            assert_eq!(
                lines,
                [
                    format!("# HELP {name} Worker render configuration."),
                    format!("# TYPE {name} gauge"),
                    sample,
                ]
            );
        }
        let (status, _, body) = get(listener("model-c", None), "/metrics").await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains(name), "{body}");

        // Other multiprocess readers never inherit a listener's digest.
        let files = prometheus::read_dir_files(&dir).unwrap();
        let stored = prometheus::merge(
            files
                .iter()
                .map(|(name, data)| (name.as_str(), data.as_slice())),
        );
        let family = stored.iter().find(|family| family.name == name).unwrap();
        assert_eq!(family.samples.len(), 1);
        assert_eq!(
            family.samples[0].labels,
            [("render_fingerprint".to_owned(), "old".to_owned())]
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A scrape merges every process's file in the directory, writing the
    /// frontend's own first if it can; a missing directory is a 500, as
    /// Python's collector raises.
    #[tokio::test]
    async fn serves_the_merged_directory() {
        let dir = std::env::temp_dir().join(format!("metrics-route-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Two processes' counter files for one series.
        for (pid, value) in [(1, 2.0), (2, 3.0)] {
            let entry = prometheus::Entry {
                key: prometheus::mmap_key("sglang:x", "sglang:x_total", &[], "X."),
                value,
                timestamp: 0.0,
            };
            let data = prometheus::encode_entries([&entry]);
            prometheus::write_file(&dir, &format!("counter_{pid}.db"), &data).unwrap();
        }
        let config = MetricsConfig::for_dir(&dir);
        let expected =
            "# HELP sglang:x_total X.\n# TYPE sglang:x_total counter\nsglang:x_total 5.0\n";
        for uri in ["/metrics", "/metrics/", "/metrics/any"] {
            let (status, content_type, body) = get(app(config.clone(), None), uri).await;
            assert_eq!(status, StatusCode::OK, "{uri}");
            assert_eq!(content_type, CONTENT_TYPE);
            assert_eq!(body, expected);
        }

        let frontend = Arc::new(FrontendMetrics::new(&config, DisaggregationMode::Null).unwrap());
        frontend.observe_get_loads(std::time::Duration::from_micros(300));
        let (_, _, body) = get(app(config.clone(), Some(frontend)), "/metrics").await;
        assert!(body.contains(expected), "{body}");
        assert!(
            body.contains("sglang:get_loads_duration_seconds_bucket{le=\"0.0005\"} 1.0\n"),
            "{body}"
        );

        // A frontend file that cannot be written (here a directory in its
        // place) still serves what is on disk.
        let blocked = Arc::new(FrontendMetrics::new(&config, DisaggregationMode::Null).unwrap());
        blocked.observe_get_loads(std::time::Duration::from_micros(300));
        std::fs::remove_file(dir.join(format!("histogram_rust-{}.db", std::process::id())))
            .unwrap();
        std::fs::create_dir_all(
            dir.join(format!("histogram_rust-{}.db", std::process::id()))
                .join("x"),
        )
        .unwrap();
        let (status, _, body) = get(app(config.clone(), Some(blocked)), "/metrics").await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains(expected), "{body}");

        std::fs::remove_dir_all(&dir).unwrap();
        let (status, _, _) = get(app(config, None), "/metrics").await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    }
}
