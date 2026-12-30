// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{models::storage_pages, KvContext};

fn index() -> SessionIndex {
    SessionIndex::new(SessionLimits {
        max_sessions: 2,
        max_branches: 1,
        max_requests: 2,
        max_token_material_bytes: 32,
        max_claims: 1,
        max_intents: 1,
        max_identifier_bytes: 128,
        max_components: 1,
    })
}

fn task(id: &str) -> SessionIdentity {
    SessionIdentity {
        caller_id: "router".into(),
        session_id: id.into(),
        incarnation: "i".into(),
    }
}

fn route(revision: u64, id: &str, len: usize) -> Route {
    Route {
        context: KvContext {
            session_id: "child".into(),
            incarnation: "i".into(),
            revision,
            branch_id: "main".into(),
            branch_revision: revision,
            request_id: id.into(),
            request_incarnation: "i".into(),
        },
        tokens: vec![revision as u32; len],
        original_end: len,
        salt: None,
        worker: "worker".into(),
        observed_at: Instant::now(),
        prefetch_end: None,
    }
}

fn domain(page_size: u64) -> Domain {
    Domain {
        pool: "pool".into(),
        tenant: "tenant".into(),
        namespace: "w".into(),
        layout_id: "full".into(),
        page_size,
        windows: BTreeMap::from([("full".into(), 0)]),
    }
}

#[test]
fn latest_branch_and_frozen_request_share_bounded_material() {
    let mut index = index();
    let child = task("child");
    index.start_session(child.clone(), None, 0).unwrap();
    let branch = Selector::Branch {
        branch_id: "main".into(),
        revision: None,
    };
    let initial = route(1, "r", 5);
    let first = Selector::Request(initial.context.request());
    let layout = domain(2);
    index.associate(&child, &initial, &layout, false).unwrap();
    let frozen = index.select(&child, &branch).unwrap()[0].unwrap();
    assert_eq!(frozen.original_end, 5);
    assert_eq!(frozen.pages(None).1, 2);
    assert_eq!(index.usage.token_material_bytes, 16);
    index
        .associate(&child, &route(2, "s", 5), &layout, false)
        .unwrap();
    for (selector, token) in [(&first, 1), (&branch, 2), (&Selector::Session, 2)] {
        let selected = index.select(&child, selector).unwrap()[0].unwrap();
        assert_eq!(selected.pages(None).0, storage_pages(&[token; 4], 2, None));
    }
    let change = |sessions: &mut SessionIndex, input: Route| {
        sessions.associate(&child, &input, &layout, false)
    };
    let mut stale = route(3, "s", 5);
    stale.context.branch_revision = 1;
    assert_eq!(change(&mut index, stale), Err("StaleRevision".into()));
    let mut side = route(3, "s", 5);
    side.context.branch_id = "side".into();
    for input in [side, route(3, "s", 8), route(3, "t", 5)] {
        assert!(matches!(
            change(&mut index, input),
            Err(ControlError::Capacity(_))
        ));
    }
    assert_eq!(index.session_revision(&child), Some(2));
    assert_eq!(index.usage.token_material_bytes, 32);
    index
        .forget_request(&child, &initial.context.request(), 3)
        .unwrap();
    assert_eq!(
        index.select(&child, &first).unwrap_err(),
        ControlError::from("unknown request")
    );
    assert_eq!(index.usage.token_material_bytes, 16);
}

#[test]
fn snapshots_share_binary_pages_with_jobs() {
    let mut index = index();
    index.limits.max_token_material_bytes = 64;
    let child = task("child");
    index.start_session(child.clone(), None, 0).unwrap();
    index
        .associate(&child, &route(1, "r", 33), &domain(16), false)
        .unwrap();
    let prefix = index.select(&child, &Selector::Session).unwrap()[0].unwrap();
    let (pages, count) = prefix.pages(None);
    let (partial, selected) = prefix.pages(Some(16));
    assert!(Arc::ptr_eq(&pages, &partial));
    assert_eq!(selected, 1);
    let mut other = domain(16);
    other.tenant = "another".into();
    assert!(!prefix.compatible(&other));
    assert_eq!(count, 2);
    assert_eq!(prefix.pages(Some(15)).1, 0);
    assert_eq!(index.usage.token_material_bytes, 64);
    index.finish(&child, 2, false).unwrap();
    assert_eq!(index.usage.token_material_bytes, 0);
    assert_eq!(pages, storage_pages(&[1; 32], 16, None));
}

#[test]
fn finish_reclaims_exactly_the_selected_sessions() {
    for cascade in [false, true] {
        let mut index = index();
        let (parent, child) = (task("parent"), task("child"));
        index.start_session(parent.clone(), None, 0).unwrap();
        index
            .start_session(child.clone(), Some(parent.clone()), 0)
            .unwrap();
        let extra = index.start_session(task("extra"), None, 0);
        assert!(matches!(extra, Err(ControlError::Capacity(_))));
        index
            .associate(&child, &route(1, "r", 5), &domain(2), true)
            .unwrap();
        let ended = index.finish(&parent, 1, cascade).unwrap();
        assert_eq!(
            ended
                .iter()
                .any(|(id, peers)| id == &child && peers.len() == 1),
            cascade
        );
        if !cascade {
            assert_eq!(index.session_revision(&child), Some(1));
            index.finish(&child, 2, false).unwrap();
        }
        assert_eq!(index.usage, IndexUsage::default());
    }
}

#[test]
fn storage_pages_match_engine_namespace_and_skip_partial_pages() {
    let tokens: Vec<_> = (0..33).collect();
    let pages = storage_pages(&tokens, 16, Some("demo"));
    assert_eq!(
        serde_json::to_value(&*pages).unwrap(),
        serde_json::json!([
            "9a819ca6708eb9259833a3d634221cd1499249c9ef74705853fbedff92687ce0",
            "0853ce975b6eecab9efb4604a2c014a5e2a38f3c953dc933549159bcf6fa2b64"
        ])
    );
    assert_eq!(
        storage_pages(&tokens, 16, Some("")),
        storage_pages(&tokens, 16, None)
    );
}
