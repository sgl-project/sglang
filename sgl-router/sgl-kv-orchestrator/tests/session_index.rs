use serde_json::{from_value, json};
use sgl_kv_orchestrator::{models::SessionIdentity, protocol::HASH_SCHEME, session_index::*};
fn index() -> SessionIndex {
    let limits = json!({"max_sessions":2,"max_branches":1,"max_requests":2,
        "max_token_material_bytes":32,"max_claims":1,"max_intents":1,"max_identifier_bytes":128,
        "max_components":1});
    SessionIndex::new(from_value(limits).unwrap())
}
fn task(id: &str) -> SessionIdentity {
    from_value(json!({"caller_id":"router","incarnation":"i","session_id":id})).unwrap()
}
fn request(id: &str) -> RequestIdentity {
    RequestIdentity {
        request_id: id.into(),
        incarnation: "i".into(),
    }
}
fn association(rev: u64, branch: &str, id: &str) -> Association {
    Association {
        session: task("child"),
        session_revision: rev,
        branch_id: branch.into(),
        branch_revision: rev,
        request: Some(request(id)),
        tokens: vec![rev as u32; 5],
        original_end: 5,
        compatibility: from_value(json!({"namespace":"w","layout_id":"full","page_size":2,
            "components":["full"],"hash_scheme":HASH_SCHEME}))
        .unwrap(),
    }
}
#[test]
fn latest_branch_and_frozen_request_share_bounded_material() {
    use IndexError::{Capacity, StaleRevision, UnknownRequest};
    let mut i = index();
    let child = task("child");
    i.start_session(child.clone(), None, 0).unwrap();
    let branch = json!({"kind":"branch","branch_id":"main"});
    let first = json!({"kind":"request","request_id":"r","request_incarnation":"i"});
    i.associate(association(1, "main", "r")).unwrap();
    let frozen = i.resolve(&child, &branch).unwrap().remove(0);
    assert_eq!(frozen.target.token_ids, Some(vec![1; 4]));
    assert_eq!(frozen.original_end, 5);
    assert_eq!(i.usage().token_material_bytes, 16);
    i.associate(association(2, "main", "s")).unwrap();
    for selector in [first.clone(), json!(frozen.target)] {
        let resolved = i.resolve(&child, &selector).unwrap();
        assert_eq!(resolved[0].target, frozen.target);
    }
    let latest = i.resolve(&child, &branch).unwrap().remove(0);
    assert_eq!(latest.target.token_ids, Some(vec![2; 4]));
    let default = i.resolve(&child, &json!(null)).unwrap();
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
        assert_eq!(i.associate(change), Err(error));
    }
    assert_eq!(i.session_revision(&child), Some(2));
    assert_eq!(i.usage().token_material_bytes, 32);
    i.forget_request(&child, &request("r"), 3).unwrap();
    assert_eq!(i.resolve(&child, &first).err(), Some(UnknownRequest));
    assert_eq!(i.usage().token_material_bytes, 16);
}
#[test]
fn finish_reclaims_exactly_the_selected_sessions() {
    for cascade in [false, true] {
        let mut i = index();
        let (p, c) = (task("parent"), task("child"));
        i.start_session(p.clone(), None, 0).unwrap();
        i.start_session(c.clone(), Some(p.clone()), 0).unwrap();
        let extra = i.start_session(task("extra"), None, 0);
        assert_eq!(extra, Err(IndexError::Capacity("sessions")));
        i.associate(association(1, "main", "r")).unwrap();
        let ended = i.finish(&p, 1, cascade).unwrap();
        assert_eq!(ended.contains(&c), cascade);
        if !cascade {
            assert_eq!(i.session_revision(&c), Some(1));
            i.finish(&c, 2, false).unwrap();
        }
        assert_eq!(i.usage(), IndexUsage::default());
    }
}
