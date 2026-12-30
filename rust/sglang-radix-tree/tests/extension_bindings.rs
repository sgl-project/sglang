//! A crate that depends on `mem_cache` wraps `UnifiedTreeCore` in its own type
//! and generates the Python class for it with `tree_core_binding!`. The
//! generated class needs PyO3, so this test builds only with the
//! `python-extension` feature.

#![cfg(feature = "python-extension")]

use std::ops::{Deref, DerefMut};

use mem_cache::{CacheInitParams, ChildKeyType, ComponentType, Family, UnifiedTreeCore};

pub struct CountingCore<K: ChildKeyType> {
    inner: UnifiedTreeCore<K>,
    resets: usize,
}

impl<K: ChildKeyType> CountingCore<K> {
    fn validate_init_params(
        params: &CacheInitParams,
        slots: &[(ComponentType, Family)],
    ) -> Result<(), String> {
        UnifiedTreeCore::<K>::validate_init_params(params, slots)
    }

    fn new_with_slots(params: CacheInitParams, slots: Vec<(ComponentType, Family)>) -> Self {
        Self {
            inner: UnifiedTreeCore::new_with_slots(params, slots),
            resets: 0,
        }
    }

    fn reset(&mut self) {
        self.resets += 1;
        self.inner.reset();
    }
}

impl<K: ChildKeyType> Deref for CountingCore<K> {
    type Target = UnifiedTreeCore<K>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<K: ChildKeyType> DerefMut for CountingCore<K> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

mem_cache::tree_core_binding! {
    adapter = CountingAdapter; core = CountingCore;
    CountingTreeBinding, Vec<i64>, {
        fn reset_count(&self) -> usize {
            self.inner.core().resets
        }
    };
}

#[test]
fn generated_class_is_a_pyclass() {
    fn assert_pyclass<T: pyo3::PyClass>() {}
    assert_pyclass::<CountingTreeBinding>();
}
