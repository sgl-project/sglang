//! Python encoding for the common cache actions.

use super::*;
use crate::cache_action::{
    BackupKV, FreeComponentDeviceSlot, FreeComponentHostSlot, FreeDeviceKV, FreeDeviceKVFullOnly,
    MambaEvictExcessPathStates, RebuildFullToSwaMapping, RecoverSwaWithLockedFull, SwaRebuild,
    UpdatePendingBackupOnNodeSplit,
};

/// A Python list of the backend's index values.
fn values_to_py<'py, V: RadixValue>(
    py: Python<'py>,
    values: Vec<V>,
) -> PyResult<Bound<'py, PyList>> {
    let values = values
        .into_iter()
        .map(|value| value.into_py_value(py))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, values)
}

impl<V: RadixValue> FreeDeviceKV<V> {
    pub(crate) fn into_py_tagged(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tag = self.tag();
        let indices = values_to_py(py, self.indices)?;
        (tag, indices).into_py_any(py)
    }
}

impl<V: RadixValue> FreeDeviceKVFullOnly<V> {
    pub(crate) fn into_py_tagged(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tag = self.tag();
        let indices = values_to_py(py, self.indices)?;
        (tag, indices, self.tree_owned).into_py_any(py)
    }
}

impl BackupKV {
    pub(crate) fn into_py_tagged(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tag = self.tag();
        (tag, self.node_ids).into_py_any(py)
    }
}

impl UpdatePendingBackupOnNodeSplit {
    pub(crate) fn into_py_tagged(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tag = self.tag();
        (
            tag,
            self.ack_id,
            self.old_node_id,
            self.new_node_id,
            self.new_child_node_id,
        )
            .into_py_any(py)
    }
}

impl MambaEvictExcessPathStates {
    pub(crate) fn into_py_tagged(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tag = self.tag();
        (tag, self.tail_node_id).into_py_any(py)
    }
}

impl<V: RadixValue> FreeComponentDeviceSlot<V> {
    pub(crate) fn into_py_tagged(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tag = self.tag();
        let indices = values_to_py(py, self.indices)?;
        (tag, component_type_to_u8(self.component_type), indices).into_py_any(py)
    }
}

impl<V: RadixValue> FreeComponentHostSlot<V> {
    pub(crate) fn into_py_tagged(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tag = self.tag();
        let indices = values_to_py(py, self.host_indices)?;
        (tag, component_type_to_u8(self.component_type), indices).into_py_any(py)
    }
}

impl<V: RadixValue> RebuildFullToSwaMapping<V> {
    pub(crate) fn into_py_tagged(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tag = self.tag();
        let full_indices = values_to_py(py, self.full_indices)?;
        let swa_indices = values_to_py(py, self.swa_indices)?;
        (tag, full_indices, swa_indices).into_py_any(py)
    }
}

impl<V: RadixValue> RecoverSwaWithLockedFull<V> {
    pub(crate) fn into_py_tagged(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tag = self.tag();
        (
            tag,
            self.node_id,
            self.kept_full.into_py_value(py)?,
            self.incoming_full.into_py_value(py)?,
        )
            .into_py_any(py)
    }
}

impl<V: RadixValue> SwaRebuild<V> {
    pub(crate) fn into_py_tagged(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tag = self.tag();
        (tag, self.node_id, self.source_value.into_py_value(py)?).into_py_any(py)
    }
}
