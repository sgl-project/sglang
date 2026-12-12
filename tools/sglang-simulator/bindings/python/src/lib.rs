use std::collections::{HashMap, HashSet};
use std::sync::{atomic::Ordering, Arc};

use pyo3::{exceptions::PyValueError, prelude::*};
use sgl_router::config::DecodePolicyKind;
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::admission::CandidateDomain;
use sgl_router::policies::decode::{build_decode_policy, DecodePolicy, DecodeSelectionContext};
use sgl_router::policies::{
    load_based::LoadBasedPolicy, power_of_two::PowerOfTwoChoicesPolicy, random::RandomPolicy,
    round_robin::RoundRobinPolicy, Policy, SelectionContext,
};
use sgl_router::workers::Worker;

fn basic_policy(name: &str) -> PyResult<Arc<dyn Policy>> {
    Ok(match name {
        "round_robin" => Arc::new(RoundRobinPolicy::new()),
        "random" => Arc::new(RandomPolicy::new()),
        "power_of_two" => Arc::new(PowerOfTwoChoicesPolicy::new()),
        "load_based" => Arc::new(LoadBasedPolicy::new()),
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported thin policy: {name}"
            )))
        }
    })
}

enum Selector {
    Basic(Arc<dyn Policy>),
    Decode(Box<dyn DecodePolicy>),
}

#[pyclass]
struct PyPolicy {
    selector: Selector,
    mode: WorkerMode,
    workers: HashMap<String, Arc<Worker>>,
}

#[pymethods]
impl PyPolicy {
    #[new]
    #[pyo3(signature = (name = "round_robin", role = "prefill"))]
    fn new(name: &str, role: &str) -> PyResult<Self> {
        let mode = match role {
            "prefill" => WorkerMode::Prefill,
            "decode" => WorkerMode::Decode,
            _ => return Err(PyValueError::new_err("role must be prefill or decode")),
        };
        let selector = match (role, name) {
            ("decode", "power_of_two") => {
                Selector::Decode(build_decode_policy(DecodePolicyKind::PowerOfTwo))
            }
            ("decode", "legacy_host_affinity") => {
                Selector::Decode(build_decode_policy(DecodePolicyKind::LegacyHostAffinity))
            }
            _ => Selector::Basic(basic_policy(name)?),
        };
        Ok(Self {
            selector,
            mode,
            workers: HashMap::new(),
        })
    }

    #[pyo3(signature = (workers, prefill_url = None))]
    fn select_worker(
        &mut self,
        workers: Vec<(String, usize)>,
        prefill_url: Option<String>,
    ) -> PyResult<usize> {
        if workers.is_empty() {
            return Err(PyValueError::new_err("worker pool must not be empty"));
        }
        let mut urls = HashSet::new();
        for (url, _) in &workers {
            let parsed =
                url::Url::parse(url).map_err(|_| PyValueError::new_err("invalid worker URL"))?;
            if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
                return Err(PyValueError::new_err("worker URL must be HTTP or HTTPS"));
            }
            if !urls.insert(url.as_str()) {
                return Err(PyValueError::new_err("duplicate worker URL"));
            }
        }
        let model = ModelId("simulator".into());
        let pool: Vec<_> = workers
            .iter()
            .map(|(url, load)| {
                let worker = self.workers.entry(url.clone()).or_insert_with(|| {
                    Arc::new(Worker::new(WorkerSpec {
                        id: WorkerId(url.clone()),
                        url: url.clone(),
                        mode: self.mode,
                        model_ids: vec![model.clone()],
                        ..Default::default()
                    }))
                });
                worker.active_requests.store(*load, Ordering::Relaxed);
                Arc::clone(worker)
            })
            .collect();
        let selected = match &self.selector {
            Selector::Basic(policy) => policy.select(&pool, &SelectionContext::new(&model, None)),
            Selector::Decode(policy) => {
                let mut context = DecodeSelectionContext::new();
                if let Some(url) = prefill_url.as_deref() {
                    context = context.with_prefill_url(url);
                }
                policy
                    .propose(&CandidateDomain::global_decode(&pool), &context)
                    .map(|proposal| proposal.primary)
            }
        }
        .ok_or_else(|| PyValueError::new_err("policy could not select a worker"))?;
        pool.iter()
            .position(|worker| worker.id == selected.id)
            .ok_or_else(|| PyValueError::new_err("selection escaped the worker pool"))
    }
}

#[pymodule]
fn sgl_router_policy(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPolicy>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(a: usize, b: usize) -> Vec<(String, usize)> {
        vec![("http://a:30000".into(), a), ("http://b:30000".into(), b)]
    }

    #[test]
    fn basic_choice_and_round_robin_state() {
        let mut rr = PyPolicy::new("round_robin", "prefill").unwrap();
        for i in 0..6 {
            assert_eq!(rr.select_worker(pool(0, 0), None).unwrap(), i % 2);
        }
        for (name, role) in [
            ("load_based", "prefill"),
            ("power_of_two", "prefill"),
            ("power_of_two", "decode"),
        ] {
            let mut policy = PyPolicy::new(name, role).unwrap();
            assert_eq!(policy.select_worker(pool(8, 0), None).unwrap(), 1);
            assert_eq!(policy.select_worker(pool(0, 8), None).unwrap(), 0);
        }
    }
}
