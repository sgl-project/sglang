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
    [--require-replay-slot]";

struct Options {
    prefill: String,
    decode: String,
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
        while let Some(name) = args.next() {
            if name == "--require-replay-slot" {
                require_replay_slot = true;
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {name}"))?;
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
            decode: required(&mut values, "--decode-endpoint")?,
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
        if !values.is_empty()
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

async fn probe(options: Options) -> ProbeResult<()> {
    let mut prefill = connect(&options.prefill).await?;
    let mut decode = connect(&options.decode).await?;
    let prefill_info = prefill
        .get_server_info(api::GetServerInfoRequest {})
        .await?
        .into_inner();
    let decode_info = decode
        .get_server_info(api::GetServerInfoRequest {})
        .await?
        .into_inner();
    let prefill_rank = prefill_info
        .deployment_info
        .and_then(|info| info.dp_rank)
        .unwrap_or(0);
    let decode_rank = decode_info
        .deployment_info
        .and_then(|info| info.dp_rank)
        .unwrap_or(0);
    if prefill_info.disaggregation_mode != "prefill"
        || decode_info.disaggregation_mode != "decode"
        || decode_info.decode_resume != Some(true)
    {
        return Err("expected a Prefill listener and a Decode listener advertising resume".into());
    }
    if options.require_replay_slot {
        let report = decode
            .get_load(api::GetLoadRequest {
                dp_rank: Some(decode_rank),
                include_decode_replay_capacity: true,
            })
            .await?
            .into_inner();
        let capacity = report
            .decode_replay_capacity
            .ok_or("Decode did not report replay capacity")?;
        if capacity.available_slots == 0 {
            return Err(format!(
                "Decode replay pool {} has no available slots",
                capacity.pool_id
            )
            .into());
        }
    }

    let uuid = Uuid::new_v4();
    let room = (uuid.as_u128() & i64::MAX as u128) as i64;
    let prefill_rid = format!("decode-resume-p-{uuid}");
    let decode_rid = format!("decode-resume-d-{uuid}");
    let prefill_request = options.request(prefill_rid.clone(), room, false, prefill_rank);
    let prefill = tokio::spawn(async move {
        let mut stream = prefill.generate(prefill_request).await?.into_inner();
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
        Ok::<_, Box<dyn Error + Send + Sync>>(terminals)
    });
    let mut stream = decode
        .generate(options.request(decode_rid.clone(), room, true, decode_rank))
        .await?
        .into_inner();
    let original = read_attachment(&mut stream, 0).await?;
    let owner = original.handle.as_ref().ok_or("Attached missing handle")?;
    if owner.instance_id != decode_info.instance_id
        || owner.dp_rank != decode_rank
        || owner.id.is_empty()
    {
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

    let mut decode = connect(&options.decode).await?;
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
        return Err("resume returned a different execution or failed to advance the fence".into());
    }
    while let Some(item) = stream.message().await? {
        output.commit(item, &decode_rid, decode_rank)?;
        ack(&mut decode, &resumed, output.cursor).await?;
    }
    let prefill_terminals = prefill.await??;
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
            "decode_rid": decode_rid, "decode_instance_id": owner.instance_id, "decode_rank": decode_rank,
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
