// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

const READ: &str = "sglang.prefetch";

fn test_actor() -> Actor {
    let workers = Box::new(|| vec!["a".into()]);
    let mut actor = Actor::new(test_config(), workers, None, Arc::default()).unwrap();
    let public = json!({
        "actions": {READ: ["1.0"], "sglang.pin": ["1.0"]},
        "paths": {READ: [["host", "gpu"]]},
        "pin_protections": [{"tier": "gpu", "condition": "eviction_exclusion"}],
    });
    let owner = actor.owners.entry("a".into()).or_default();
    owner.caps = Some(crate::client::tests::caps(public));
    owner.available = true;
    let start = json!({
        "kind": "session_event",
        "event": "task_started",
        "event_id": "start",
        "session_id": "s",
        "incarnation": "i",
        "revision": 0,
    });
    actor.apply(&start).unwrap();
    route(&mut actor, 1);
    actor
}

fn route(actor: &mut Actor, rev: u64) {
    let ctx = json!({
        "session_id": "s",
        "incarnation": "i",
        "branch_id": "main",
        "revision": rev,
        "branch_revision": rev,
        "request_id": rev.to_string(),
        "request_incarnation": "i",
    });
    actor.receive(Message::Routed {
        context: serde_json::from_value(ctx).unwrap(),
        worker: "a".into(),
        tokens: Some(vec![42]),
        original_end: 1,
        salt: None,
        observed_at: Instant::now(),
        prefetch_end: Some(1),
    });
}

fn reply(actor: &mut Actor, status: &str, code: &str) {
    assert!(actor.busy.contains("a"));
    actor.polls.clear();
    let (id, intent) = actor
        .intents
        .iter()
        .find(|(_, intent)| !intent.jobs[0].done())
        .unwrap();
    let mut job = intent.jobs[0].clone();
    assert_eq!(job.action, Action::Prefetch);
    job.set_receipt(json!({
        "ref": {"message_id": job.id},
        "update": {"status": status, "quiescent": true, "code": code},
    }));
    actor.complete(Poll::Action(id.clone(), Box::new(job)));
}

#[test]
fn completion_updates_only_the_matching_child() {
    let mut actor = test_actor();
    let (id, intent) = actor.intents.iter_mut().next().unwrap();
    let mut second = intent.jobs[0].clone();
    second.id.push_str("-second");
    intent.jobs.push(second.clone());
    second.set_receipt(json!({
        "ref": {"message_id": second.id},
        "update": {"status": "completed", "quiescent": true},
    }));
    let id = id.clone();
    actor.complete(Poll::Action(id.clone(), Box::new(second)));
    let jobs = &actor.intents[&id].jobs;
    assert!(!jobs[0].done());
    assert!(jobs[1].done());
}

#[test]
fn pressure_only_blocks_speculation_until_a_successful_prefetch() {
    for code in ["capacity", "queue_pressure", "invalid_target"] {
        let mut actor = test_actor();
        actor.owners.get_mut("a").unwrap().discovery = None;
        reply(&mut actor, "deferred", code);
        assert!(actor.owners["a"].discovery.is_some());
        route(&mut actor, 2);
        if code != "invalid_target" {
            assert!(actor.polls.is_empty());
            let prepare = json!({
                "kind": "session_event",
                "event": "prepare",
                "event_id": "prepare",
                "revision": 3,
                "session_id": "s",
                "incarnation": "i",
                "target": {"kind": "request", "request_id": "2", "request_incarnation": "i"},
            });
            actor.apply(&prepare).unwrap();
            actor.dispatch();
            reply(&mut actor, "completed", "");
            route(&mut actor, 4);
        }
        reply(&mut actor, "completed", "");
    }
}

#[test]
fn active_discovery_and_idle_owner_replacement() {
    let mut actor = test_actor();
    let tick = Duration::from_millis(actor.config.poll_ms);
    let due = |actor: &mut Actor, age| {
        actor.owners.get_mut("a").unwrap().discovery = Some(Instant::now() - age);
        actor.pump();
        actor.owners["a"].discovering
    };
    assert!(!due(&mut actor, Duration::from_millis(1900)));
    assert!(due(&mut actor, Duration::from_secs(2)));
    actor.complete(Poll::Discovery("a".into(), Err("offline".into())));
    assert!(due(&mut actor, tick));
    actor.complete(Poll::Discovery("a".into(), Err("offline".into())));
    actor.discover("new", tick);
    assert!(!actor.owners.contains_key("new"));
    reply(&mut actor, "completed", "");
    actor.discover("new", tick);
    assert!(!actor.owners.contains_key("a"));
}

#[test]
fn route_change_requests_release_of_previous_workers_pin() {
    let mut actor = test_actor();
    let pin = json!({
        "kind": "submit",
        "session_id": "s",
        "incarnation": "i",
        "message_id": "pin",
        "action": "sglang.pin",
        "mode": "acquire",
        "claim_id": "c",
        "revision": 1,
        "ttl_seconds": 10,
        "target": {"kind": "request", "request_id": "1", "request_incarnation": "i"},
    });
    let mut invalid = pin.clone();
    invalid["target"].as_object_mut().unwrap().remove("kind");
    assert!(actor.apply(&invalid).is_err());
    invalid = pin.clone();
    invalid["message_id"] = json!("start");
    assert!(actor.apply(&invalid).is_err());
    invalid["message_id"] = json!("outside");
    invalid["location"] = json!({"tier": "gpu", "engine_id": "outside"});
    assert_eq!(actor.apply(&invalid).unwrap()["operations"], json!([]));
    actor.apply(&pin).unwrap();
    let id = actor
        .intents
        .keys()
        .find(|id| id.id == "pin")
        .unwrap()
        .clone();
    let job = &mut actor.intents.get_mut(&id).unwrap().jobs[0];
    job.claim = json!({"active": true, "revision": 1}).into();
    job.set_receipt(json!({
        "ref": {"message_id": job.id},
        "update": {"status": "completed", "quiescent": true},
    }));

    actor.changed_route(&id.task, "side".into(), "b", Instant::now());
    assert!(!actor.intents[&id].jobs[0].cancel_requested);
    actor.changed_route(&id.task, "main".into(), "b", Instant::now());
    assert!(actor.intents[&id].jobs[0].cancel_requested);
}

#[test]
fn hashed_targets_are_scoped_and_compact() {
    let mut actor = test_actor();
    actor.intents.clear();
    let caps = actor.owners.get_mut("a").unwrap().caps.as_mut().unwrap();
    caps.key_namespace = Some("DeepSeek-V4-Flash:tp4:p256:torch.float8_e4m3fn".into());
    caps.compatibility.page_size = 256;
    let public = Arc::make_mut(&mut caps.public);
    public["hash_only_execution"] = json!(true);
    public["page_hash_scheme"] = json!(crate::protocol::PAGE_HASH_SCHEME);
    let mut input = json!({
        "session_id": "s",
        "incarnation": "i",
        "kind": "session_event",
        "event": "request_observed",
        "event_id": "obs",
        "revision": 2,
        "branch_revision": 2,
        "branch_id": "main",
        "request_id": "r",
        "request_incarnation": "i",
        "worker_url": "a",
        "input_ids": (0..512).collect::<Vec<_>>(),
    });
    actor.apply(&input).unwrap();
    let mut pin = json!({
        "session_id": "s",
        "incarnation": "i",
        "kind": "submit",
        "message_id": "p",
        "action": "sglang.pin",
        "mode": "acquire",
        "claim_id": "c",
        "revision": 1,
        "ttl_seconds": 2,
    });
    let read = json!({
        "session_id": "s",
        "incarnation": "i",
        "kind": "submit",
        "message_id": "r",
        "action": READ,
    });
    actor.apply(&read).unwrap();
    actor.apply(&pin).unwrap();
    let payload = |actor: &Actor, id: &str| {
        actor
            .intents
            .iter()
            .find(|(key, _)| key.id == id)
            .unwrap()
            .1
            .jobs[0]
            .payload
            .clone()
    };
    let full = payload(&actor, "r");
    let hashes = full["target"]["page_hashes"].as_array().unwrap();
    assert_eq!(hashes.len(), 2);
    // Python storage_namespace_seed followed by two get_storage_hash_str pages.
    assert_eq!(
        hashes[0],
        "f7f3516789274029bab24f9ce8cad69959d8edca7c903869fa1f87e89c6755b6"
    );
    let mut explicit = read;
    explicit["message_id"] = json!("explicit");
    explicit["target"] = full["target"].clone();
    assert!(actor.apply(&explicit).is_err());
    explicit["worker_url"] = json!("a");
    actor.apply(&explicit).unwrap();
    assert_eq!(payload(&actor, "explicit")["target"], full["target"]);
    let acquired = payload(&actor, "p");
    assert!(acquired["target"].get("token_ids").is_none());
    assert_eq!(acquired["target"]["page_hashes"], json!([hashes[1]]));
    pin["message_id"] = json!("renew");
    pin["mode"] = json!("renew");
    pin["revision"] = json!(2);
    actor.apply(&pin).unwrap();
    assert!(payload(&actor, "renew").get("target").is_none());
    input["event_id"] = json!("late");
    input["revision"] = json!(1);
    assert!(actor.apply(&input).is_err());
}
