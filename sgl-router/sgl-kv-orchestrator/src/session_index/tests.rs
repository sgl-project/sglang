// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{models::storage_pages, protocol::HashScheme};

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

fn request(id: &str) -> RequestIdentity {
    RequestIdentity {
        request_id: id.into(),
        incarnation: "i".into(),
    }
}

fn association(revision: u64, branch: &str, id: &str) -> Association {
    Association {
        session: task("child"),
        session_revision: revision,
        branch_id: branch.into(),
        branch_revision: revision,
        request: request(id),
        tokens: vec![revision as u32; 5],
        original_end: 5,
        compatibility: Compatibility {
            namespace: "w".into(),
            cache_salt: None,
            layout_id: "full".into(),
            page_size: 2,
            components: vec!["full".into()],
            hash_scheme: HashScheme::Tokens,
        },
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
    let first = Selector::Request {
        request_id: "r".into(),
        request_incarnation: "i".into(),
    };
    index
        .associate(association(1, "main", "r"), "pool")
        .unwrap();
    let frozen = index.select(&child, &branch).unwrap()[0].unwrap();
    assert_eq!(frozen.original_end, 5);
    assert_eq!(frozen.pages(None).1, 4);
    assert_eq!(index.usage.token_material_bytes, 16);
    index
        .associate(association(2, "main", "s"), "pool")
        .unwrap();
    for (selector, token) in [(&first, 1), (&branch, 2), (&Selector::Session, 2)] {
        let selected = index.select(&child, selector).unwrap()[0].unwrap();
        assert_eq!(selected.pages(None).0, storage_pages(&[token; 4], 2, None));
    }
    let mut stale = association(3, "main", "s");
    stale.branch_revision = 1;
    assert_eq!(index.associate(stale, "pool"), Err("StaleRevision".into()));
    let mut large = association(3, "main", "s");
    large.tokens = vec![0; 8];
    large.original_end = 8;
    for change in [
        large,
        association(3, "side", "s"),
        association(3, "main", "t"),
    ] {
        assert!(matches!(
            index.associate(change, "pool"),
            Err(ControlError::Capacity(_))
        ));
    }
    assert_eq!(index.session_revision(&child), Some(2));
    assert_eq!(index.usage.token_material_bytes, 32);
    index.forget_request(&child, &request("r"), 3).unwrap();
    assert_eq!(
        index.select(&child, &first).unwrap_err(),
        ControlError::from("unknown request")
    );
    assert_eq!(index.usage.token_material_bytes, 16);
}

#[test]
fn snapshots_share_binary_pages_with_jobs() {
    let mut index = index();
    let child = task("child");
    index.start_session(child.clone(), None, 0).unwrap();
    let mut input = association(1, "main", "r");
    input.compatibility.page_size = 16;
    input.tokens = vec![1; 17];
    input.original_end = 17;
    index.associate(input, "pool").unwrap();
    let prefix = index.select(&child, &Selector::Session).unwrap()[0].unwrap();
    let (pages, end) = prefix.pages(None);
    assert!(Arc::ptr_eq(&pages, &prefix.pages(Some(16)).0));
    assert_eq!(end, 16);
    assert!(prefix.pages(Some(15)).0.is_empty());
    assert_eq!(index.usage.token_material_bytes, 32);
    index.finish(&child, 2, false).unwrap();
    assert_eq!(index.usage.token_material_bytes, 0);
    assert_eq!(pages, storage_pages(&[1; 16], 16, None));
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
            .associate(association(1, "main", "r"), "pool")
            .unwrap();
        let ended = index.finish(&parent, 1, cascade).unwrap();
        assert_eq!(ended.contains(&child), cascade);
        if !cascade {
            assert_eq!(index.session_revision(&child), Some(1));
            index.finish(&child, 2, false).unwrap();
        }
        assert_eq!(index.usage(), IndexUsage::default());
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
