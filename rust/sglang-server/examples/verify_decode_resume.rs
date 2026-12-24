//! Exercise the native gRPC resume path against a running P/D pair. The
//! scheduler should be observed separately using the two printed public RIDs.

use std::collections::HashMap;
use std::error::Error;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::json;
use sglang_api_types::api::v1 as api;
use sglang_api_types::api::v1::generate_stream_item::Item;
use sglang_api_types::api::v1::sglang_service_client::SglangServiceClient;
use sha2::{Digest, Sha256};
use tonic::Streaming;
use tonic::transport::{Channel, Endpoint};
use uuid::Uuid;

type ProbeResult<T> = Result<T, Box<dyn Error + Send + Sync>>;
type Client = SglangServiceClient<Channel>;

const USAGE: &str = "verify_decode_resume --prefill-endpoint http://P:30001 \
    --decode-endpoint http://D:30001 --bootstrap-host P --bootstrap-port 30000 \
    [--max-new-tokens 1300] [--disconnect-after-acked-tokens 800] [--pause-ms 250] \
    [--require-replay-slot [--decode-endpoint http://D2:30001 ...]]";

struct Options {
    prefill: String,
    decode_endpoints: Vec<String>,
    bootstrap_host: String,
    bootstrap_port: i64,
    length: i64,
    disconnect: usize,
    pause: Duration,
    require_replay_slot: bool,
}

impl Options {
    fn parse() -> ProbeResult<Self> {
        let mut args = std::env::args().skip(1);
        let mut values = HashMap::new();
        let mut require_replay_slot = false;
        let mut decode_endpoints = Vec::new();
        while let Some(name) = args.next() {
            if name == "--require-replay-slot" {
                require_replay_slot = true;
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {name}"))?;
            if name == "--decode-endpoint" {
                decode_endpoints.push(value);
                continue;
            }
            if values.insert(name.clone(), value).is_some() {
                return Err(format!("duplicate option {name}").into());
            }
        }
        let required = |args: &mut HashMap<String, String>, name: &str| {
            args.remove(name)
                .ok_or_else(|| format!("missing required option {name}"))
        };
        let options = Self {
            require_replay_slot,
            prefill: required(&mut values, "--prefill-endpoint")?,
            decode_endpoints,
            bootstrap_host: required(&mut values, "--bootstrap-host")?,
            bootstrap_port: required(&mut values, "--bootstrap-port")?.parse()?,
            length: values
                .remove("--max-new-tokens")
                .as_deref()
                .unwrap_or("1300")
                .parse()?,
            disconnect: values
                .remove("--disconnect-after-acked-tokens")
                .as_deref()
                .unwrap_or("800")
                .parse()?,
            pause: Duration::from_millis(
                values
                    .remove("--pause-ms")
                    .as_deref()
                    .unwrap_or("250")
                    .parse()?,
            ),
        };
        if options.decode_endpoints.is_empty()
            || (!options.require_replay_slot && options.decode_endpoints.len() != 1)
            || !values.is_empty()
            || !(1..options.length).contains(&(options.disconnect as i64))
            || !(1..=i64::from(u16::MAX)).contains(&options.bootstrap_port)
        {
            return Err("invalid options".into());
        }
        Ok(options)
    }

    fn request(&self, rid: String, room: i64, resume: bool, rank: u32) -> api::GenerateRequest {
        let optional_int = |value| api::OptionalInt64OrList {
            value: Some(api::optional_int64_or_list::Value::One(
                api::OptionalInt64 { value: Some(value) },
            )),
        };
        api::GenerateRequest {
            rid: Some(api::StringOrList {
                value: Some(api::string_or_list::Value::One(rid)),
            }),
            input_ids: Some(api::TokenIdsOrList {
                value: Some(api::token_ids_or_list::Value::One(api::TokenIds {
                    ids: vec![40, 1095, 264, 4561, 13],
                })),
            }),
            sampling_params: Some(api::SamplingParamsOrList {
                value: Some(api::sampling_params_or_list::Value::One(
                    api::SamplingParams {
                        temperature: Some(0.0),
                        min_new_tokens: Some(self.length),
                        max_new_tokens: Some(self.length),
                        ignore_eos: Some(true),
                        stream_interval: Some(1),
                        ..Default::default()
                    },
                )),
            }),
            stream: Some(true),
            enable_resume: resume.then_some(true),
            bootstrap_host: Some(api::OptionalStringOrList {
                value: Some(api::optional_string_or_list::Value::One(
                    api::OptionalString {
                        value: Some(self.bootstrap_host.clone()),
                    },
                )),
            }),
            bootstrap_port: Some(optional_int(self.bootstrap_port)),
            bootstrap_room: Some(optional_int(room)),
            routed_dp_rank: (rank != 0).then_some(i64::from(rank)),
            ..Default::default()
        }
    }
}

async fn connect(address: &str) -> ProbeResult<Client> {
    let channel = Endpoint::from_shared(address.to_owned())?
        .connect_timeout(Duration::from_secs(5))
        .connect()
        .await?;
    Ok(Client::new(channel))
}

async fn read_attachment(
    stream: &mut Streaming<api::GenerateStreamItem>,
    cursor: u64,
) -> ProbeResult<api::GenerationLease> {
    let item = stream
        .message()
        .await?
        .ok_or("stream ended before Attached")?;
    match item.item {
        Some(Item::Attached(attachment))
            if item.sequence == 0 && attachment.acknowledged_through == cursor =>
        {
            attachment
                .lease
                .ok_or_else(|| "Attached missing lease".into())
        }
        _ => Err("unexpected attachment or cursor".into()),
    }
}

#[derive(Default)]
struct Output {
    ids: Vec<i64>,
    cursor: u64,
    terminals: usize,
}

impl Output {
    fn commit(&mut self, item: api::GenerateStreamItem, rid: &str, rank: u32) -> ProbeResult<()> {
        if item.sequence != self.cursor + 1 || self.terminals != 0 {
            return Err("missing or duplicate response frame".into());
        }
        match item.item {
            Some(Item::Frame(frame)) => {
                let meta = frame.meta_info.ok_or("response missing metadata")?;
                if meta.id != rid || meta.dp_rank.is_some_and(|reported| reported != rank) {
                    return Err("response identifies the wrong request or rank".into());
                }
                self.ids.extend(frame.output_ids.unwrap_or_default().ids);
                if let Some(reason) = meta.finish_reason {
                    if !matches!(reason.kind, Some(api::finish_reason::Kind::Length(_))) {
                        return Err(format!("expected a length terminal, got {reason:?}").into());
                    }
                    self.terminals += 1;
                }
            }
            Some(Item::Error(error)) => return Err(format!("Decode failed: {error:?}").into()),
            _ => return Err("unexpected response frame".into()),
        }
        self.cursor = item.sequence;
        Ok(())
    }
}

async fn ack(
    client: &mut Client,
    lease: &api::GenerationLease,
    through_seq: u64,
) -> ProbeResult<()> {
    let acked = client
        .ack_generation(api::AckGenerationRequest {
            lease: Some(lease.clone()),
            through_seq,
        })
        .await?
        .into_inner()
        .acknowledged_through;
    if acked != through_seq {
        return Err(format!("expected ACK {through_seq}, got {acked}").into());
    }
    Ok(())
}

fn unix_ns() -> ProbeResult<u64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_nanos()
        .try_into()?)
}

fn policy(info: &api::GetServerInfoResponse) -> &str {
    info.deployment_info
        .as_ref()
        .and_then(|d| d.disaggregation_decode_allocation_policy.as_deref())
        .unwrap_or("early")
}

// The placement future includes discovery and any load sampling. Do not poll
// it while a deferred request is still waiting in the Prefill queue.
async fn place_decode<S, D>(
    allocation: &str,
    open_prefill: impl Future<Output = ProbeResult<S>>,
    select_decode: impl Future<Output = ProbeResult<D>>,
) -> ProbeResult<(S, D)>
where
    S: tokio_stream::Stream<Item = Result<api::GenerateStreamItem, tonic::Status>> + Unpin,
{
    use tokio_stream::StreamExt;
    match allocation {
        "early" | "prefill_complete" => {
            let decode = select_decode.await?;
            Ok((open_prefill.await?, decode))
        }
        "prefill_start" => {
            let mut stream = open_prefill.await?;
            let first = stream
                .next()
                .await
                .ok_or("Prefill closed before PrefillStarted")??;
            match first.item {
                Some(Item::PrefillStarted(_)) if first.sequence == 0 => {
                    Ok((stream, select_decode.await?))
                }
                Some(Item::Error(error)) => Err(format!("Prefill failed: {error:?}").into()),
                _ => Err("expected PrefillStarted before Prefill output".into()),
            }
        }
        _ => Err(format!("unsupported Decode allocation policy: {allocation}").into()),
    }
}

async fn finish_prefill(mut stream: Streaming<api::GenerateStreamItem>) -> ProbeResult<usize> {
    let mut terminals = 0;
    while let Some(item) = stream.message().await? {
        match item.item {
            Some(Item::Frame(frame)) => {
                if let Some(reason) = frame.meta_info.and_then(|meta| meta.finish_reason) {
                    if matches!(reason.kind, Some(api::finish_reason::Kind::Abort(_))) {
                        return Err(format!("Prefill aborted: {reason:?}").into());
                    }
                    terminals += 1;
                }
            }
            Some(Item::Error(error)) => return Err(format!("Prefill failed: {error:?}").into()),
            _ => return Err("unexpected Prefill response".into()),
        }
    }
    Ok(terminals)
}

fn has_replay_slot(report: &api::GetLoadResponse, instance: &str, rank: u32) -> ProbeResult<bool> {
    if instance.is_empty() || report.instance_id != instance || report.dp_rank != rank {
        return Err("Decode owner changed during placement".into());
    }
    Ok(report
        .decode_replay_capacity
        .as_ref()
        .is_some_and(|c| c.available_slots > 0))
}

async fn probe(options: Options) -> ProbeResult<()> {
    let mut prefill = connect(&options.prefill).await?;
    let prefill_info = prefill
        .get_server_info(api::GetServerInfoRequest {})
        .await?
        .into_inner();
    if prefill_info.disaggregation_mode != "prefill" {
        return Err("expected a Prefill listener".into());
    }
    let allocation = policy(&prefill_info);
    let prefill_rank = prefill_info
        .deployment_info
        .as_ref()
        .and_then(|info| info.dp_rank)
        .unwrap_or(0);
    let uuid = Uuid::new_v4();
    let room = (uuid.as_u128() & i64::MAX as u128) as i64;
    let prefill_rid = format!("decode-resume-p-{uuid}");
    let decode_rid = format!("decode-resume-d-{uuid}");
    let prefill_request = options.request(prefill_rid.clone(), room, false, prefill_rank);
    let open_prefill = async { Ok(prefill.generate(prefill_request).await?.into_inner()) };
    let select_decode = async {
        for endpoint in &options.decode_endpoints {
            let mut decode = connect(endpoint).await?;
            let info = decode
                .get_server_info(api::GetServerInfoRequest {})
                .await?
                .into_inner();
            if info.disaggregation_mode != "decode"
                || info.decode_resume != Some(true)
                || policy(&info) != allocation
            {
                return Err(
                    "expected a resumable Decode listener with matching allocation policy".into(),
                );
            }
            let rank = info
                .deployment_info
                .as_ref()
                .and_then(|d| d.dp_rank)
                .unwrap_or(0);
            if options.require_replay_slot {
                let report = decode
                    .get_load(api::GetLoadRequest {
                        dp_rank: Some(rank),
                        include_decode_replay_capacity: true,
                    })
                    .await?
                    .into_inner();
                if !has_replay_slot(&report, &info.instance_id, rank)? {
                    continue;
                }
            }
            return Ok((endpoint, decode, info.instance_id, rank));
        }
        Err("no Decode listener reported an available replay slot".into())
    };
    let (prefill_stream, (owner_endpoint, mut decode, instance_id, decode_rank)) =
        place_decode(allocation, open_prefill, select_decode).await?;
    // Never reroute once Generate may have reached this listener.
    let run_decode = async {
        let mut stream = decode
            .generate(options.request(decode_rid.clone(), room, true, decode_rank))
            .await?
            .into_inner();
        let original = read_attachment(&mut stream, 0).await?;
        let owner = original.handle.as_ref().ok_or("Attached missing handle")?;
        if owner.instance_id != instance_id || owner.dp_rank != decode_rank || owner.id.is_empty() {
            return Err("handle does not identify the discovered Decode instance and rank".into());
        }
        let mut output = Output::default();
        while output.ids.len() < options.disconnect {
            output.commit(
                stream
                    .message()
                    .await?
                    .ok_or("stream ended before disconnect")?,
                &decode_rid,
                decode_rank,
            )?;
            // The probe commits to its output vector synchronously, before ACK.
            if output.ids.len() > options.disconnect || output.terminals != 0 {
                return Err(format!(
                    "disconnect boundary fell inside frame {} at {} tokens",
                    output.cursor,
                    output.ids.len()
                )
                .into());
            }
            ack(&mut decode, &original, output.cursor).await?;
        }
        let disconnect_cursor = output.cursor;
        drop(stream);
        drop(decode);
        let disconnected_at = unix_ns()?;
        tokio::time::sleep(options.pause).await;

        let mut decode = connect(owner_endpoint).await?;
        let reattach_started_at = unix_ns()?;
        let mut stream = decode
            .resume_generate(api::ResumeGenerateRequest {
                handle: original.handle.clone(),
                after_seq: disconnect_cursor,
            })
            .await?
            .into_inner();
        let resumed = read_attachment(&mut stream, disconnect_cursor).await?;
        if resumed.handle != original.handle || resumed.fence != original.fence + 1 {
            return Err(
                "resume returned a different execution or failed to advance the fence".into(),
            );
        }
        while let Some(item) = stream.message().await? {
            output.commit(item, &decode_rid, decode_rank)?;
            ack(&mut decode, &resumed, output.cursor).await?;
        }
        Ok::<_, Box<dyn Error + Send + Sync>>((
            output,
            original,
            resumed,
            disconnect_cursor,
            disconnected_at,
            reattach_started_at,
        ))
    };
    let (
        prefill_terminals,
        (output, original, resumed, disconnect_cursor, disconnected_at, reattach_started_at),
    ) = tokio::try_join!(finish_prefill(prefill_stream), run_decode)?;
    if output.ids.len() != options.length as usize
        || output.terminals != 1
        || prefill_terminals != 1
    {
        return Err(format!("unexpected totals: passed {} IDs and {} Decode / {prefill_terminals} Prefill terminals", output.ids.len(), output.terminals).into());
    }
    let mut hash = Sha256::new();
    for id in &output.ids {
        hash.update(id.to_le_bytes());
    }
    println!(
        "{}",
        json!({
            "prefill_rid": prefill_rid, "prefill_instance_id": prefill_info.instance_id, "prefill_rank": prefill_rank,
            "decode_rid": decode_rid, "decode_instance_id": instance_id, "allocation_policy": allocation, "decode_rank": decode_rank,
            "disconnect_cursor": disconnect_cursor, "final_cursor": output.cursor,
            "original_fence": original.fence, "resumed_fence": resumed.fence,
            "disconnected_at_unix_ns": disconnected_at, "reattach_started_at_unix_ns": reattach_started_at,
            "tokens_before_disconnect": options.disconnect, "tokens_after_resume": output.ids.len() - options.disconnect,
            "successful_terminals": output.terminals, "prefill_terminals": prefill_terminals,
            "token_ids_sha256_le_i64": format!("{:x}", hash.finalize()), "token_ids": output.ids,
        })
    );
    Ok(())
}

#[tokio::main]
async fn main() -> ProbeResult<()> {
    let options = Options::parse().inspect_err(|_| eprintln!("{USAGE}"))?;
    tokio::time::timeout(Duration::from_secs(120), probe(options)).await?
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;
    use tokio_stream::{StreamExt, iter};

    fn started() -> api::GenerateStreamItem {
        // Wire bytes from #58704, independent of the generated field numbers.
        api::GenerateStreamItem::decode(&[0x1a, 0][..]).unwrap()
    }

    #[test]
    fn preflight_requires_positive_capacity_on_the_discovered_owner() {
        let mut report = api::GetLoadResponse {
            instance_id: "D".into(),
            dp_rank: 2,
            ..Default::default()
        };
        assert!(!has_replay_slot(&report, "D", 2).unwrap());
        report.decode_replay_capacity = Some(api::DecodeReplayCapacity {
            pool_id: "pool".into(),
            available_slots: 0,
        });
        assert!(!has_replay_slot(&report, "D", 2).unwrap());
        report
            .decode_replay_capacity
            .as_mut()
            .unwrap()
            .available_slots = 1;
        assert!(has_replay_slot(&report, "D", 2).unwrap());
        assert!(has_replay_slot(&report, "D", 1).is_err());
        assert!(has_replay_slot(&report, "previous", 2).is_err());
    }

    #[test]
    fn prefill_start_is_not_an_attachment_or_a_replay_frame() {
        let event = started();
        assert!(matches!(event.item, Some(Item::PrefillStarted(_))));
        let mut output = Output::default();
        assert!(output.commit(event, "d", 0).is_err());
        assert_eq!(output.cursor, 0);
        let attached = api::GenerateStreamItem {
            item: Some(Item::Attached(api::GenerationAttached::default())),
            sequence: 0,
        };
        assert_eq!(attached.encode_to_vec(), [0x2a, 0]);
        assert_eq!(policy(&api::GetServerInfoResponse::default()), "early");
        let info = api::DeploymentInfo::decode(&b"\xb2\x01\x0dprefill_start"[..]).unwrap();
        assert_eq!(
            info.disaggregation_decode_allocation_policy.as_deref(),
            Some("prefill_start")
        );
    }

    #[tokio::test]
    async fn deferred_placement_waits_for_start_and_preserves_the_stream() {
        let (tx, rx) = tokio::sync::mpsc::channel(2);
        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        let placed = std::cell::Cell::new(false);
        let pair = place_decode("prefill_start", async { Ok(stream) }, async {
            placed.set(true);
            Ok(())
        });
        tokio::pin!(pair);
        tokio::select! {
            biased;
            _ = &mut pair => panic!("placed while queued"),
            _ = tokio::task::yield_now() => {}
        }
        assert!(!placed.get());
        tx.send(Ok(started())).await.unwrap();
        let (mut stream, ()) = pair.await.unwrap();
        assert!(placed.get());
        tx.send(Ok(api::GenerateStreamItem::default()))
            .await
            .unwrap();
        assert_eq!(
            stream.next().await.unwrap().unwrap(),
            api::GenerateStreamItem::default()
        );
    }

    #[tokio::test]
    async fn no_decode_on_missing_or_invalid_start() {
        let mut sequenced = started();
        sequenced.sequence = 1;
        for items in [
            vec![],
            vec![Err(tonic::Status::cancelled("queued"))],
            vec![Ok(sequenced)],
            vec![Ok(api::GenerateStreamItem {
                item: Some(Item::Error(api::GenerateStreamError::default())),
                sequence: 0,
            })],
            vec![Ok(api::GenerateStreamItem {
                item: Some(Item::Frame(api::GenerateResponse::default())),
                sequence: 0,
            })],
        ] {
            let result: ProbeResult<(_, ())> =
                place_decode("prefill_start", async { Ok(iter(items)) }, async {
                    panic!("unexpected Decode admission")
                })
                .await;
            assert!(result.is_err());
        }
    }

    #[tokio::test]
    async fn early_preflight_failure_does_not_submit_prefill() {
        let result: ProbeResult<(Streaming<api::GenerateStreamItem>, ())> = place_decode(
            "early",
            async { panic!("unexpected Prefill admission") },
            async { Err::<(), _>("no capacity".into()) },
        )
        .await;
        assert!(result.is_err());
    }
}
