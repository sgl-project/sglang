use super::*;

fn discover(actor: &mut Actor, url: &str, epoch: &str) {
    let caps = Capabilities::parse(json!({"engine_id":url,"engine_epoch":epoch,"namespace":"weights",
        "public_protocol":{"actions":{"sglang.prefetch":["1.0"],"sglang.demote":["1.0"],"sglang.pin":["1.0"]},
        "pin_protections":[{"tier":"host","condition":"eviction_priority"}],
        "transfer_paths":{"sglang.prefetch":[["host","gpu"]],"sglang.demote":[["gpu","host"]]},
        "prefix":{"layout_id":"full","page_size":1,"components":["full"],"hash_scheme":crate::protocol::HASH_SCHEME}}})).unwrap();
    actor.owners.entry(url.into()).or_default();
    actor.complete(Poll::Discovery(url.into(), Ok(caps)));
}

fn route(actor: &mut Actor, url: &str, revision: u64) {
    actor.receive(Message::Routed {
        context: KvContext {
            session_id: "s".into(),
            incarnation: "i".into(),
            branch_id: "main".into(),
            revision,
            branch_revision: revision,
            request_id: revision.to_string(),
            request_incarnation: "i".into(),
        },
        original_end: 1,
        tokens: Some(vec![42]),
        salt: None,
        worker: url.into(),
        observed_at: Instant::now(),
        prefetch_end: Some(1),
    });
}

// Complete the single dispatched worker RPC at the actor's poll boundary.
fn reply(actor: &mut Actor, url: &str, action: &str, status: &str, code: &str) {
    assert_eq!(actor.polls.len(), 1);
    assert!(actor.busy.contains(url));
    actor.polls.clear();
    let (id, mut job) = actor
        .intents
        .iter()
        .find_map(|(id, intent)| {
            intent
                .jobs
                .iter()
                .find(|j| j.url == url && !j.done())
                .map(|j| (id.clone(), j.clone()))
        })
        .unwrap();
    assert_eq!(job.action, action);
    job.receipt = Arc::new(json!({"ref":{"message_id":job.id},
        "update":{"status":status,"quiescent":true,"code":code}}));
    actor.complete(Poll::Action(id, Box::new(job)));
}

fn under_pressure(code: &str) -> Actor {
    let mut actor = tests::actor(&["a", "b"]);
    for url in ["a", "b"] {
        discover(&mut actor, url, "1");
    }
    actor
        .apply(
            &json!({"kind":"session_event","session_id":"s","incarnation":"i",
        "event":"task_started","event_id":"start","revision":0}),
        )
        .unwrap();
    route(&mut actor, "a", 1);
    reply(&mut actor, "a", "sglang.prefetch", "deferred", code);
    actor
}

#[test]
fn active_discovery_retries_fast_only_when_unavailable() {
    let mut actor = under_pressure("capacity");
    route(&mut actor, "b", 2);
    assert!(actor.busy.contains("b"));
    let tick = Duration::from_millis(actor.config.poll_ms);
    for age in [tick, IDLE_CAPABILITY_POLL_INTERVAL] {
        actor.owners.get_mut("b").unwrap().discovery = Some(Instant::now() - age);
        actor.pump();
        assert!(!actor.owners["b"].discovering);
    }

    actor.owners.get_mut("b").unwrap().discovery =
        Some(Instant::now() - CAPABILITY_REFRESH_INTERVAL);
    actor.pump();
    assert!(actor.owners["b"].discovering);

    actor.complete(Poll::Discovery("b".into(), Err("unavailable".into())));
    actor.owners.get_mut("b").unwrap().discovery = Some(Instant::now() - tick);
    actor.pump();
    assert!(actor.owners["b"].discovering);
}

#[test]
fn pressure_suppresses_only_speculation_and_success_reopens_it() {
    let mut actor = under_pressure("queue_pressure");
    discover(&mut actor, "a", "1");
    route(&mut actor, "a", 2);
    assert!(actor.polls.is_empty());
    // Target the request recorded while suppressed, using its latest route.
    for (event, revision, action, status) in [
        ("tool_wait", 3, "sglang.demote", "completed"),
        ("prepare", 4, "sglang.prefetch", "deferred"),
        ("resume", 5, "sglang.prefetch", "completed"),
    ] {
        actor
            .apply(
                &json!({"kind":"session_event","event":event,"event_id":event,
            "revision":revision,"pressure":true,"session_id":"s","incarnation":"i",
            "target":{"kind":"request","request_id":"2","request_incarnation":"i"}}),
            )
            .unwrap();
        actor.dispatch();
        reply(&mut actor, "a", action, status, "capacity");
    }
    route(&mut actor, "a", 6);
    reply(&mut actor, "a", "sglang.prefetch", "completed", "");
}

#[test]
fn backoff_is_local_to_the_worker_and_ends_on_expiry_or_epoch_change() {
    for restart in [false, true] {
        let mut actor = under_pressure("capacity");
        route(&mut actor, "b", 2);
        reply(&mut actor, "b", "sglang.prefetch", "completed", "");
        route(&mut actor, "a", 3);
        assert!(actor.polls.is_empty());
        let (worker, _) = actor.last_route.values().next().unwrap();
        assert_eq!(worker, "a");
        if restart {
            discover(&mut actor, "a", "2");
        } else {
            actor.owners.get_mut("a").unwrap().prefetch_backoff_until = Some(Instant::now());
        }
        route(&mut actor, "a", 4);
        reply(&mut actor, "a", "sglang.prefetch", "completed", "");
    }
}

#[test]
fn explicit_submit_dispatches_during_prefetch_backoff() {
    for action in ["sglang.prefetch", "sglang.demote", "sglang.pin"] {
        let mut actor = under_pressure("queue_pressure");
        let mut command = json!({
            "kind":"submit","message_id":"explicit","worker_url":"a","action":action,
            "session_id":"s","incarnation":"i",
            "target":{"kind":"request","request_id":"1","request_incarnation":"i"}
        });
        if action == "sglang.pin" {
            command["claim_id"] = json!("claim");
            command["mode"] = json!("acquire");
            command["revision"] = json!(1);
            command["priority"] = json!(1);
        }
        actor.apply(&command).unwrap();
        actor.dispatch();
        reply(&mut actor, "a", action, "completed", "");
    }
}
