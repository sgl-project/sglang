use std::sync::Arc;

use mem_cache::{
    CacheAction, CacheInitParams, FullComponent, InsertParams, KeyNamespaceRef, SwaComponent,
    UnifiedTreeCore,
};
use tch::Tensor;

#[derive(Debug)]
struct Marker;

#[cfg(feature = "python-extension")]
impl Marker {
    fn into_py_tagged(
        self,
        py: mem_cache::pyo3::Python<'_>,
    ) -> mem_cache::pyo3::PyResult<mem_cache::pyo3::Py<mem_cache::pyo3::PyAny>> {
        use mem_cache::pyo3::IntoPyObjectExt;
        "marker".into_py_any(py)
    }
}
mem_cache::impl_cache_action!(Marker, "marker", insert_barrier = false);

#[test]
fn public_extension_items_work_from_another_crate() {
    assert!(Marker.tag() == "marker" && !Marker.requires_insert_barrier());
    let params = CacheInitParams {
        page_size: 2,
        swa_sliding_window_size: Some(8),
        ..Default::default()
    };
    let swa = Arc::new(SwaComponent::new(&params).preserving_full_ids());
    let mut core = UnifiedTreeCore::with_components(params, vec![Arc::new(FullComponent), swa]);
    let key = vec![1, 2, 3, 4];
    let leaf = core.insert(&InsertParams {
        rotation_base: None,
        key: &key,
        namespace: KeyNamespaceRef::new(None, None),
        session_id: None,
        value: Tensor::from_slice(&[10i64, 11, 12, 13]),
        prev_prefix_len: 0,
        swa_evicted_seqlen: 0,
        swa_branching_seqlen: None,
        mamba_value: None,
        mamba_host_value: None,
        allow_missing_mamba: false,
        refresh_existing_mamba: false,
        inserted_len: 0,
        priority: 0,
        track_adopted_ranges: false,
    });
    let leaf = leaf.last_device_node_id.unwrap();
    assert_eq!(core.page_size(), 2);
    let (prefix, action) = core.split_node_(core.resolve(leaf).unwrap(), 2);
    assert!(action.is_none());
    assert_eq!(core.node(prefix).key, vec![1, 2]);
}
