//! Exact working sets for the scheduler's bounded LPM window.

use pyo3::buffer::{PyBuffer, ReadOnlyCell};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Token = ReadOnlyCell<i64>;

fn common_prefix(a: &[Token], b: &[Token]) -> usize {
    // Compare 64-byte blocks so equal runs can vectorize on borrowed buffers.
    let mut matched = 0;
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        if x.each_ref().map(Token::get) != y.each_ref().map(Token::get) {
            break;
        }
        matched += 8;
    }
    matched
        + a[matched..]
            .iter()
            .zip(&b[matched..])
            .take_while(|(x, y)| x.get() == y.get())
            .count()
}

/// Sum the shared prefix of each consecutive reuse pair whose working set
/// exceeds capacity. The scheduler keeps the borrowed token buffers unchanged.
#[pyfunction]
pub(super) fn lpm_risk_tokens(
    py: Python<'_>,
    rows: Vec<(usize, PyBuffer<i64>)>,
    prefix_tokens: usize,
    capacity: usize,
) -> PyResult<usize> {
    let n = rows.len();
    // Bound the pair table to BOUNDED_LPM_WINDOW_SIZE even for direct calls.
    if n > 64 || prefix_tokens == 0 {
        return Err(PyValueError::new_err(
            "invalid bounded LPM window or prefix",
        ));
    }
    let tokens = rows
        .iter()
        .map(|(_, ids)| {
            ids.as_slice(py)
                .ok_or_else(|| PyValueError::new_err("expected contiguous token IDs"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    // Each row extends its best match at most its own length in total.
    let mut lcp = vec![0; n * n];
    let mut intervening = vec![0; n];
    let mut risk = 0;
    for right in 0..n {
        let mut best = 0;
        let mut anchor = right;
        for left in (0..right).rev() {
            if rows[left].0 == rows[right].0 {
                // If LCP(left, anchor) differs from LCP(right, anchor),
                // the smaller one is exactly LCP(left, right).
                let known = lcp[anchor * n + left];
                let shared = if known == best {
                    best + common_prefix(&tokens[left][best..], &tokens[right][best..])
                } else {
                    best.min(known)
                };
                lcp[right * n + left] = shared;
                // The first crossing in reverse order is the previous reuse.
                if best < prefix_tokens
                    && shared >= prefix_tokens
                    && intervening[left] + shared > capacity
                {
                    risk += shared;
                }
                if shared > best {
                    best = shared;
                    anchor = left;
                }
            }
            // Add only the suffix new to [left, right). Between consecutive
            // reuses, no intervening row can overlap past the shared prefix.
            intervening[left] += tokens[right].len() - best;
        }
    }
    Ok(risk)
}
