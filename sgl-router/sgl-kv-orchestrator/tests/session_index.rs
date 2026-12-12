use serde_json::json;
use sgl_kv_orchestrator::{
    models::{Compatibility, SessionIdentity},
    protocol::{HASH_SCHEME, MAX_INTEGER},
    session_index::{
        Association, IndexError, IndexUsage, RequestIdentity, SessionIndex, SessionLimits,
    },
};

fn limits() -> SessionLimits {
    SessionLimits {
        max_sessions: 3,
        max_branches: 2,
        max_requests: 2,
        max_token_material_bytes: 32,
        max_claims: 2,
        max_intents: 2,
        max_identifier_bytes: 128,
        max_components: 1,
    }
}

fn task(id: &str) -> SessionIdentity {
    SessionIdentity {
        caller_id: "router".into(),
        session_id: id.into(),
        incarnation: "one".into(),
    }
}

fn request(id: &str) -> RequestIdentity {
    RequestIdentity {
        request_id: id.into(),
        incarnation: "one".into(),
    }
}

fn association(
    task: &SessionIdentity,
    revision: u64,
    branch: &str,
    request_id: &str,
) -> Association {
    Association {
        session: task.clone(),
        session_revision: revision,
        branch_id: branch.into(),
        branch_revision: revision,
        request: Some(request(request_id)),
        compatibility: Compatibility {
            namespace: "weights".into(),
            cache_salt: None,
            layout_id: "full:p2".into(),
            page_size: 2,
            components: vec!["full".into()],
            hash_scheme: HASH_SCHEME.into(),
        },
        tokens: vec![revision as u32; 5],
        original_end: 5,
    }
}

#[test]
fn selectors_freeze_latest_branch_and_independent_request_prefixes() {
    let task = task("one");
    let mut index = SessionIndex::new(limits());
    index.start_session(task.clone(), None, 0).unwrap();
    index
        .associate(association(&task, 1, "main", "first"))
        .unwrap();
    let branch = json!({"kind":"branch","branch_id":"main"});
    let frozen = index.resolve(&task, &branch).unwrap().remove(0);
    assert_eq!(index.usage().token_material_bytes, 16);
    assert_eq!(frozen.target.token_ids.as_deref(), Some([1; 4].as_slice()));
    assert_eq!(frozen.original_end, 5);
    index
        .associate(association(&task, 2, "main", "next"))
        .unwrap();
    assert_eq!(index.usage().token_material_bytes, 32);

    let request_selector =
        json!({"kind":"request","request_id":"first","request_incarnation":"one"});
    assert_eq!(
        index.resolve(&task, &request_selector).unwrap()[0].target,
        frozen.target
    );
    assert_eq!(
        index.resolve(&task, &json!(frozen.target)).unwrap()[0].target,
        frozen.target
    );
    let latest = index.resolve(&task, &branch).unwrap().remove(0);
    assert_eq!(latest.target.token_ids.as_deref(), Some([2; 4].as_slice()));
    assert_eq!(
        index.resolve(&task, &json!(null)).unwrap()[0].target,
        latest.target
    );
    let historical = json!({"kind":"branch","branch_id":"main","revision":1});
    assert_eq!(
        index.resolve(&task, &historical).err(),
        Some(IndexError::StaleRevision)
    );
    let unknown = json!({"kind":"branch","branch_id":"other"});
    assert_eq!(
        index.resolve(&task, &unknown).err(),
        Some(IndexError::UnknownBranch)
    );

    index.forget_request(&task, &request("first"), 3).unwrap();
    assert_eq!(index.usage().token_material_bytes, 16);
    assert_eq!(
        index.resolve(&task, &request_selector).err(),
        Some(IndexError::UnknownRequest)
    );
    index
        .associate(association(&task, 4, "side", "third"))
        .unwrap();
    let all = index.resolve(&task, &json!({"kind":"session"})).unwrap();
    assert_eq!(
        all.iter()
            .map(|p| p.branch.as_deref().unwrap())
            .collect::<Vec<_>>(),
        ["main", "side"]
    );
    index.forget_request(&task, &request("next"), 5).unwrap();
    assert_eq!(index.usage().token_material_bytes, 32);
    assert_eq!(index.session_revision(&task), Some(5));
}

#[test]
fn replacement_checks_bounds_and_revisions_before_mutating() {
    let task = task("one");
    let mut budget = limits();
    budget.max_token_material_bytes = 16;
    budget.max_branches = 1;
    budget.max_requests = 1;
    let mut index = SessionIndex::new(budget);
    index.start_session(task.clone(), None, 0).unwrap();
    index.associate(association(&task, 1, "main", "r")).unwrap();
    index.associate(association(&task, 1, "main", "r")).unwrap();
    assert_eq!(
        index.associate(association(&task, 2, "side", "r")),
        Err(IndexError::Capacity("branches"))
    );
    assert_eq!(
        index.associate(association(&task, 2, "main", "new")),
        Err(IndexError::Capacity("requests"))
    );

    let mut without_request = association(&task, 2, "main", "r");
    without_request.request = None;
    assert_eq!(
        index.associate(without_request),
        Err(IndexError::Capacity("token material"))
    );
    assert_eq!(index.session_revision(&task), Some(1));

    let mut stale = association(&task, 2, "main", "r");
    stale.branch_revision = 1;
    assert_eq!(index.associate(stale), Err(IndexError::StaleRevision));
    index.associate(association(&task, 2, "main", "r")).unwrap();
    assert_eq!(index.usage().token_material_bytes, 16);
    assert_eq!(index.usage().requests, 1);

    let mut invalid = association(&task, 3, "main", "r");
    invalid.compatibility.components.push("window".into());
    assert_eq!(
        index.associate(invalid),
        Err(IndexError::Capacity("components"))
    );
    assert_eq!(
        index.associate(association(&task, MAX_INTEGER, "main", "r")),
        Err(IndexError::StaleRevision)
    );
}

#[test]
fn cascade_reclaims_all_material_and_leaves_no_active_bindings() {
    let (parent, child, grandchild) = (task("parent"), task("child"), task("grandchild"));
    let mut index = SessionIndex::new(limits());
    index.start_session(parent.clone(), None, 0).unwrap();
    index
        .start_session(child.clone(), Some(parent.clone()), 0)
        .unwrap();
    index
        .start_session(grandchild.clone(), Some(child.clone()), 0)
        .unwrap();
    assert_eq!(
        index.start_session(task("extra"), None, 0),
        Err(IndexError::Capacity("sessions"))
    );
    index
        .associate(association(&child, 1, "main", "r"))
        .unwrap();
    index
        .associate(association(&grandchild, 1, "main", "r"))
        .unwrap();
    assert_eq!(
        index.finish(&parent, 1, true).unwrap(),
        [parent.clone(), child.clone(), grandchild]
    );
    assert_eq!(index.usage(), IndexUsage::default());
    assert_eq!(
        index.finish(&child, 2, false),
        Err(IndexError::UnknownSession)
    );
    assert_eq!(
        index.resolve(&child, &json!(null)).err(),
        Some(IndexError::UnknownSession)
    );
    index.start_session(parent, None, 0).unwrap();
}

#[test]
fn finishing_without_cascade_preserves_children_and_page_alignment_caps_tokens() {
    let (parent, child) = (task("parent"), task("child"));
    let mut budget = limits();
    budget.max_token_material_bytes = 65_536 * size_of::<u32>();
    let mut index = SessionIndex::new(budget);
    index.start_session(parent.clone(), None, 0).unwrap();
    index
        .start_session(child.clone(), Some(parent.clone()), 0)
        .unwrap();
    let mut observed = association(&child, 1, "main", "r");
    observed.compatibility.page_size = 96;
    observed.tokens = vec![42; 70_000];
    observed.original_end = 70_000;
    index.associate(observed).unwrap();

    assert_eq!(index.finish(&parent, 1, false).unwrap(), [parent.clone()]);
    let scope = index.resolve(&child, &json!(null)).unwrap().remove(0);
    assert_eq!(scope.target.end_token, 65_472);
    assert_eq!(scope.original_end, 70_000);
    assert_eq!(
        index.usage().token_material_bytes,
        65_472 * size_of::<u32>()
    );
    index.start_session(parent.clone(), None, 0).unwrap();
    assert_eq!(index.finish(&parent, 1, true).unwrap(), [parent]);
    assert_eq!(index.session_revision(&child), Some(1));
}
