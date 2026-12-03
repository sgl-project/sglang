use pyo3::{exceptions::PyValueError, prelude::*};
use sgl_router::offline::OfflineRouter;

/// PD policy bridge that starts no proxy service and makes no network access.
#[pyclass]
struct PyRouter {
    inner: OfflineRouter,
}

#[pymethods]
impl PyRouter {
    #[new]
    #[pyo3(signature = (prefill_policy = "round_robin", decode_policy = "power_of_two", policy_args = Vec::new()))]
    fn new(prefill_policy: &str, decode_policy: &str, policy_args: Vec<String>) -> PyResult<Self> {
        OfflineRouter::new(prefill_policy, decode_policy, &policy_args)
            .map(|inner| Self { inner })
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn route(
        &mut self,
        prefill: Vec<(String, usize)>,
        decode: Vec<(String, usize)>,
        request_json: &str,
    ) -> PyResult<(usize, usize)> {
        self.inner
            .route_json(&prefill, &decode, request_json)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

#[pymodule]
fn sgl_router_policy(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRouter>()?;
    Ok(())
}
