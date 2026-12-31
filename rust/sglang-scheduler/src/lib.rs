//! Stable ordering for priority-enabled FCFS and the LPM head window.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

fn priority_indices(priorities: &[i64], arrivals: &[f64], low_first: bool) -> Option<Vec<usize>> {
    let compare = |&i: &usize, &j: &usize| {
        // The scheduler uses i64::MIN as a default priority. Negating it would overflow.
        let priority = if low_first {
            priorities[i].cmp(&priorities[j])
        } else {
            priorities[j].cmp(&priorities[i])
        };
        priority.then_with(|| {
            arrivals[i]
                .partial_cmp(&arrivals[j])
                .expect("validated arrival")
        })
    };
    let indices = 0..priorities.len();
    if indices.clone().is_sorted_by(|a, b| compare(a, b).is_le()) {
        return None;
    }
    let mut order: Vec<_> = indices.collect();
    order.sort_by(compare);
    Some(order)
}

/// Return the ordered references, or None if the queue is already ordered.
#[pyfunction]
fn priority_order<'py>(
    queue: &Bound<'py, PyList>,
    priorities: Vec<i64>,
    arrivals: Vec<f64>,
    low_first: bool,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    if queue.len() != priorities.len() || queue.len() != arrivals.len() {
        return Err(PyValueError::new_err(
            "expected one priority and arrival per request",
        ));
    }
    if arrivals.iter().any(|t| t.is_nan()) {
        return Err(PyValueError::new_err("arrival time cannot be NaN"));
    }
    let Some(order) = priority_indices(&priorities, &arrivals, low_first) else {
        return Ok(None);
    };
    // Gather opaque references here to avoid boxing each index in Python.
    order
        .into_iter()
        .map(|i| queue.get_item(i))
        .collect::<PyResult<_>>()
        .map(Some)
}

#[pymodule]
fn _scheduler(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(priority_order, m)?)
}

#[cfg(test)]
mod tests {
    use super::priority_indices;

    #[test]
    fn reversing_priority_preserves_arrival_order_and_stable_ties() {
        let priorities = [i64::MIN, 0, i64::MAX, 0, 0, i64::MIN];
        let arrivals = [2.0, 1.0, 3.0, 0.0, -0.0, 1.0];
        assert_eq!(
            priority_indices(&priorities, &arrivals, false),
            Some(vec![2, 3, 4, 1, 5, 0])
        );
        assert_eq!(
            priority_indices(&priorities, &arrivals, true),
            Some(vec![5, 0, 3, 4, 1, 2])
        );
    }
}
