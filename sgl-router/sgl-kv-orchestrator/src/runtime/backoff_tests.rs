use super::*;
const READ: &str = "sglang.prefetch";
fn actor() -> Actor {
    let workers = Box::new(|| vec!["a".into()]);
    let mut a = Actor::new(test_config(), workers, None, Arc::default());
    let public = json!({"actions":{READ:["1.0"],"sglang.pin":["1.0"]},"paths":{READ:[["host","gpu"]]},
        "pin_protections":[{"tier":"gpu","condition":"eviction_exclusion"}]});
    let owner = a.owners.entry("a".into()).or_default();
    owner.caps = Some(crate::client::tests::caps(public));
    owner.available = true;
    let start = json!({"kind":"session_event","event":"task_started","event_id":"start",
        "session_id":"s","incarnation":"i","revision":0});
    a.apply(&start).unwrap();
    route(&mut a, 1);
    a
}
fn route(a: &mut Actor, rev: u64) {
    let ctx = json!({"session_id":"s","incarnation":"i","branch_id":"main","revision":rev,
        "branch_revision":rev,"request_id":rev.to_string(),"request_incarnation":"i"});
    a.receive(Message::Routed {
        context: serde_json::from_value(ctx).unwrap(),
        worker: "a".into(),
        tokens: Some(vec![42]),
        original_end: 1,
        salt: None,
        observed_at: Instant::now(),
        prefetch_end: Some(1),
    });
}
fn reply(a: &mut Actor, status: &str, code: &str) {
    assert!(a.busy.contains("a"));
    a.polls.clear();
    let (id, intent) = a.intents.iter().find(|(_, i)| !i.jobs[0].done()).unwrap();
    let mut job = intent.jobs[0].clone();
    assert_eq!(job.action, READ);
    job.receipt = json!({"ref":{"message_id":job.id},"update":{"status":status,"quiescent":true,"code":code}}).into();
    a.complete(Poll::Action(id.clone(), Box::new(job)));
}
#[test]
fn pressure_only_blocks_speculation_until_a_successful_prefetch() {
    for code in ["capacity", "queue_pressure", "invalid_target"] {
        let mut a = actor();
        reply(&mut a, "deferred", code);
        route(&mut a, 2);
        if code != "invalid_target" {
            assert!(a.polls.is_empty());
            let prepare = json!({"kind":"session_event","event":"prepare","event_id":"prepare","revision":3,
                "session_id":"s","incarnation":"i","target":{"kind":"request","request_id":"2","request_incarnation":"i"}});
            a.apply(&prepare).unwrap();
            a.dispatch();
            reply(&mut a, "completed", "");
            route(&mut a, 4);
        }
        reply(&mut a, "completed", "");
    }
}
#[test]
fn active_discovery_and_idle_owner_replacement() {
    let mut a = actor();
    let tick = Duration::from_millis(a.config.poll_ms);
    let due = |a: &mut Actor, age| {
        a.owners.get_mut("a").unwrap().discovery = Some(Instant::now() - age);
        a.pump();
        a.owners["a"].discovering
    };
    assert!(!due(&mut a, Duration::from_millis(1900)));
    assert!(due(&mut a, Duration::from_secs(2)));
    a.complete(Poll::Discovery("a".into(), Err("offline".into())));
    assert!(due(&mut a, tick));
    a.complete(Poll::Discovery("a".into(), Err("offline".into())));
    a.discover("new", tick);
    assert!(!a.owners.contains_key("new"));
    reply(&mut a, "completed", "");
    a.discover("new", tick);
    assert!(!a.owners.contains_key("a"));
}

#[test]
fn route_change_requests_release_of_previous_workers_pin() {
    let mut a = actor();
    let pin = json!({"kind":"submit","session_id":"s","incarnation":"i","message_id":"pin",
        "action":"sglang.pin","mode":"acquire","claim_id":"c","revision":1,"ttl_seconds":10,
        "target":{"kind":"request","request_id":"1","request_incarnation":"i"}});
    let mut invalid = pin.clone();
    invalid["target"].as_object_mut().unwrap().remove("kind");
    assert!(a.apply(&invalid).is_err());
    invalid = pin.clone();
    invalid["message_id"] = json!("start");
    assert!(a.apply(&invalid).is_err());
    invalid["message_id"] = json!("outside");
    invalid["location"] = json!({"tier":"gpu","engine_id":"outside"});
    assert_eq!(a.apply(&invalid).unwrap()["operations"], json!([]));
    a.apply(&pin).unwrap();
    let id = a.intents.keys().find(|id| id.id == "pin").unwrap().clone();
    let job = &mut a.intents.get_mut(&id).unwrap().jobs[0];
    job.claim = json!({"active":true,"revision":1}).into();
    job.receipt =
        json!({"ref":{"message_id":job.id},"update":{"status":"completed","quiescent":true}})
            .into();

    a.changed_route(&id.task, "side".into(), "b", Instant::now());
    assert!(!a.intents[&id].jobs[0].cancel_requested);
    a.changed_route(&id.task, "main".into(), "b", Instant::now());
    assert!(a.intents[&id].jobs[0].cancel_requested);
}
