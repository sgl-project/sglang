// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use serde_json::json;
use sgl_kv_orchestrator::{
    models::{Compatibility, SessionIdentity},
    protocol::HASH_SCHEME,
    session_index::*,
};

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
        request: Some(request(id)),
        tokens: vec![revision as u32; 5],
        original_end: 5,
        compatibility: Compatibility {
            namespace: "w".into(),
            cache_salt: None,
            layout_id: "full".into(),
            page_size: 2,
            components: vec!["full".into()],
            hash_scheme: HASH_SCHEME.into(),
        },
    }
}

#[test]
fn latest_branch_and_frozen_request_share_bounded_material() {
    use IndexError::{Capacity, StaleRevision, UnknownRequest};
    let mut index = index();
    let child = task("child");
    index.start_session(child.clone(), None, 0).unwrap();
    let branch = json!({"kind": "branch", "branch_id": "main"});
    let first = json!({"kind": "request", "request_id": "r", "request_incarnation": "i"});
    index.associate(association(1, "main", "r")).unwrap();
    let frozen = index.resolve(&child, &branch).unwrap().remove(0);
    assert_eq!(frozen.target.token_ids, Some(vec![1; 4]));
    assert_eq!(frozen.original_end, 5);
    assert_eq!(index.usage().token_material_bytes, 16);
    index.associate(association(2, "main", "s")).unwrap();
    for selector in [first.clone(), json!(frozen.target)] {
        let resolved = index.resolve(&child, &selector).unwrap();
        assert_eq!(resolved[0].target, frozen.target);
    }
    let latest = index.resolve(&child, &branch).unwrap().remove(0);
    assert_eq!(latest.target.token_ids, Some(vec![2; 4]));
    let default = index.resolve(&child, &json!(null)).unwrap();
    assert_eq!(default[0].target, latest.target);
    let mut detached = association(3, "main", "s");
    detached.request = None;
    let mut stale = association(3, "main", "s");
    stale.branch_revision = 1;
    for (change, error) in [
        (detached, Capacity("token material")),
        (stale, StaleRevision),
        (association(3, "side", "s"), Capacity("branches")),
        (association(3, "main", "t"), Capacity("requests")),
    ] {
        assert_eq!(index.associate(change), Err(error));
    }
    assert_eq!(index.session_revision(&child), Some(2));
    assert_eq!(index.usage().token_material_bytes, 32);
    index.forget_request(&child, &request("r"), 3).unwrap();
    assert_eq!(index.resolve(&child, &first).err(), Some(UnknownRequest));
    assert_eq!(index.usage().token_material_bytes, 16);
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
        assert_eq!(extra, Err(IndexError::Capacity("sessions")));
        index.associate(association(1, "main", "r")).unwrap();
        let ended = index.finish(&parent, 1, cascade).unwrap();
        assert_eq!(ended.contains(&child), cascade);
        if !cascade {
            assert_eq!(index.session_revision(&child), Some(1));
            index.finish(&child, 2, false).unwrap();
        }
        assert_eq!(index.usage(), IndexUsage::default());
    }
}
