//! Request dumps: with `dump_requests_folder` set (`/configure_logging`),
//! every `dump_requests_threshold` finished requests become one pickle file
//! with what Python's `TokenizerManager.dump_requests` writes, so the same
//! readers replay it (`scripts/playground/replay_request_dump.py`).
//!
//! The requests are kept as the bytes they arrived in and turned into their
//! Python objects' pickle here, on the thread that writes the file. This
//! server lives in the scheduler's process, where building those objects in
//! Python would hold the GIL the scheduler loop needs, for seconds when the
//! requests carry media or long prompts. Python supplies only the launch state
//! the file starts with (`RustServer._write_request_dumps`).
//!
//! Unlike Python's, a dump holds the media the server fetched for a request
//! in place of the URL or path it came from, so it replays anywhere.

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use base64::Engine as _;
use bytes::Bytes;
use serde_json::{Map, Value};

use super::{BatchFields, DumpBody, DumpRequest, MEDIA_FIELDS, is_watermark_secret, lock};
use crate::message::config::RuntimeLoggingConfig;
use crate::message::response::RequestStats;
use crate::multi_modality::payload::is_io_source;

/// A dump is also cut once its requests hold this much, whatever the
/// threshold: 1000 requests with videos would otherwise hold a node's memory.
const MAX_DUMP_BYTES: usize = 1 << 30;

/// Dumps waiting to be written. A dump that finds them all waiting is dropped
/// with an error: the folder's disk is slower than the traffic, and the
/// serving process must not grow until it is killed. With [`MAX_DUMP_BYTES`]
/// it bounds what the dumps hold to a few GiB.
const MAX_WAITING_DUMPS: usize = 4;

/// The folder dumps go to, and when and with what they are written.
pub(super) struct DumpTarget {
    pub(super) folder: String,
    pub(super) threshold: usize,
    /// `meta_info` keys left out of each request's output.
    pub(super) exclude_meta_keys: HashSet<String>,
}

/// Collects the finished requests while a [`DumpTarget`] is set.
pub(crate) struct RequestDumper {
    class: Arc<RequestClass>,
    state: Mutex<DumperState>,
    waiting_tx: flume::Sender<RequestDump>,
    waiting_rx: flume::Receiver<RequestDump>,
}

#[derive(Default)]
struct DumperState {
    target: Option<Arc<DumpTarget>>,
    collected: Vec<DumpRecord>,
    collected_bytes: usize,
}

impl RequestDumper {
    pub(super) fn new(
        config: &RuntimeLoggingConfig,
        omit_custom_params: Vec<String>,
    ) -> Result<Self, String> {
        let (waiting_tx, waiting_rx) = flume::bounded(MAX_WAITING_DUMPS);
        Ok(Self {
            class: Arc::new(RequestClass::new(config, omit_custom_params)?),
            state: Mutex::default(),
            waiting_tx,
            waiting_rx,
        })
    }

    /// Dump to `target` from now on; `None` stops. Requests collected short of
    /// the threshold carry over to another target, as in Python, but not past
    /// a stop: they would hold their memory for as long as no one dumps.
    pub(super) fn set_target(&self, target: Option<DumpTarget>) {
        let stops = target.is_none();
        let mut state = lock(&self.state);
        state.target = target.map(Arc::new);
        if !stops {
            return;
        }
        let dropped = std::mem::take(&mut state.collected);
        state.collected_bytes = 0;
        drop(state); // then `dropped`, which may hold large bodies
        if !dropped.is_empty() {
            tracing::warn!(
                requests = dropped.len(),
                "request dump stopped; requests short of dump_requests_threshold were not written"
            );
        }
    }

    fn target(&self) -> Option<Arc<DumpTarget>> {
        lock(&self.state).target.clone()
    }

    fn collect(&self, record: DumpRecord) {
        let mut state = lock(&self.state);
        let Some(target) = state.target.clone() else {
            return;
        };
        state.collected_bytes += record.bytes();
        state.collected.push(record);
        if state.collected.len() < target.threshold && state.collected_bytes < MAX_DUMP_BYTES {
            return;
        }
        let dump = RequestDump {
            folder: target.folder.clone(),
            records: std::mem::take(&mut state.collected),
            class: self.class.clone(),
        };
        state.collected_bytes = 0;
        drop(state);
        if let Err(error) = self.waiting_tx.try_send(dump) {
            let dropped = error.into_inner();
            tracing::error!(
                requests = dropped.records.len(),
                folder = %dropped.folder,
                "request dump dropped: {MAX_WAITING_DUMPS} earlier dumps are still being written"
            );
        }
    }

    /// The dumps to write, in order.
    pub(crate) fn waiting(&self) -> &flume::Receiver<RequestDump> {
        &self.waiting_rx
    }
}

/// A finished request's record. It is collected once the core's call and the
/// API serving the request have both let go of it, so the API can put the
/// response it sends ([`DumpedResponse`]) in place of the core's output, which
/// lacks what only the API adds: a model package's keys and the
/// `customized_info`.
struct HeldRecord {
    dumper: Arc<RequestDumper>,
    record: Mutex<Option<DumpRecord>>,
    response: OnceLock<Bytes>,
}

impl Drop for HeldRecord {
    fn drop(&mut self) {
        let Some(mut record) = lock(&self.record).take() else {
            return;
        };
        if let Some(response) = self.response.take() {
            record.out = response;
        }
        self.dumper.collect(record);
    }
}

/// An API's hold on the record of a request it serves.
pub(crate) struct DumpedResponse(Arc<HeldRecord>);

impl DumpedResponse {
    /// Dump `response`, the request's last frame, as its output.
    pub(crate) fn set(self, response: &impl serde::Serialize) {
        let Some(target) = self.0.dumper.target() else {
            return;
        };
        let Ok(Value::Object(out)) = serde_json::to_value(response) else {
            unreachable!("a frame is a JSON object");
        };
        let out = OutputWithout {
            out: &out,
            request_stats: None,
            exclude_meta_keys: &target.exclude_meta_keys,
        };
        let _ = self.0.response.set(out.to_json());
    }
}

/// What a dump keeps of one request until it finishes.
pub(super) struct PendingDump {
    held: Arc<HeldRecord>,
    request: DumpRequest,
    normalized: Map<String, Value>,
    created_time: f64,
    /// The bytes of the media sources the server fetched, in
    /// [`MmData::prefetched`](crate::message::request::MmData::prefetched)'s
    /// order.
    pub(super) media: Vec<Bytes>,
}

impl PendingDump {
    pub(super) fn new(
        dumper: Arc<RequestDumper>,
        request: DumpRequest,
        normalized: Map<String, Value>,
        created_time: f64,
    ) -> Self {
        Self {
            held: Arc::new(HeldRecord {
                dumper,
                record: Mutex::default(),
                response: OnceLock::new(),
            }),
            request,
            normalized,
            created_time,
            media: Vec::new(),
        }
    }

    /// Whether the dumps are still on.
    pub(super) fn is_wanted(&self) -> bool {
        self.held.dumper.target().is_some()
    }

    pub(super) fn response(&self) -> DumpedResponse {
        DumpedResponse(self.held.clone())
    }

    /// The request finished with output `out` and the scheduler's
    /// `request_stats`, which Python reports in `meta_info`.
    pub(super) fn finish(
        self,
        out: &Map<String, Value>,
        request_stats: Option<&RequestStats>,
        finished_time: f64,
    ) {
        let Some(target) = self.held.dumper.target() else {
            return;
        };
        let out = OutputWithout {
            out,
            request_stats,
            exclude_meta_keys: &target.exclude_meta_keys,
        };
        *lock(&self.held.record) = Some(DumpRecord {
            request: self.request,
            normalized: self.normalized,
            media: self.media,
            out: out.to_json(),
            created_time: self.created_time,
            finished_time,
        });
    }
}

/// A request's output with its stats in its `meta_info`, less the excluded
/// keys.
struct OutputWithout<'a> {
    out: &'a Map<String, Value>,
    request_stats: Option<&'a RequestStats>,
    exclude_meta_keys: &'a HashSet<String>,
}

impl OutputWithout<'_> {
    fn to_json(&self) -> Bytes {
        Bytes::from(serde_json::to_vec(self).expect("a JSON map serializes"))
    }
}

impl serde::Serialize for OutputWithout<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        struct MetaInfo<'a>(&'a Map<String, Value>, &'a OutputWithout<'a>);
        impl serde::Serialize for MetaInfo<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let Self(meta_info, output) = self;
                let stats = output.request_stats.iter().flat_map(|stats| &stats.0);
                let keys = meta_info.iter().chain(stats);
                serializer
                    .collect_map(keys.filter(|(key, _)| !output.exclude_meta_keys.contains(*key)))
            }
        }

        use serde::ser::SerializeMap; // codespell:ignore ser
        let mut map = serializer.serialize_map(Some(self.out.len()))?;
        for (name, value) in self.out {
            match value {
                Value::Object(meta_info) if name == "meta_info" => {
                    map.serialize_entry(name, &MetaInfo(meta_info, self))?;
                }
                value => map.serialize_entry(name, value)?,
            }
        }
        map.end()
    }
}

/// One finished request of a dump.
struct DumpRecord {
    request: DumpRequest,
    /// The fields normalization set, over the body's.
    normalized: Map<String, Value>,
    media: Vec<Bytes>,
    /// Its output as JSON: a parsed one takes several times the memory.
    out: Bytes,
    created_time: f64,
    finished_time: f64,
}

impl DumpRecord {
    /// About what it holds. The items of a batch each count their shared body.
    fn bytes(&self) -> usize {
        let body = &self.request.body;
        let media: usize = self.media.iter().map(Bytes::len).sum();
        let ids = body
            .chat_prompt_ids
            .get()
            .map_or(0, |ids| size_of_val(&**ids));
        body.json.bytes.len() + ids + media + self.out.len()
    }
}

/// The Python request class of a dump's requests.
struct RequestClass {
    module: String,
    name: String,
    /// The attributes of its instances, with what a normalized request that
    /// sets none of them holds.
    defaults: Vec<(String, Value)>,
    batch_fields: BatchFields,
    /// Server-added `custom_params` keys, left out as a crash dump does.
    omit_custom_params: Vec<String>,
}

impl RequestClass {
    fn new(config: &RuntimeLoggingConfig, omit_custom_params: Vec<String>) -> Result<Self, String> {
        let (_, settings) = config
            .modes
            .first()
            .ok_or("request dump: no request log settings")?;
        let defaults = config
            .request_defaults
            .iter()
            .map(|(name, json)| {
                serde_json::from_str(json)
                    .map(|default| (name.clone(), default))
                    .map_err(|e| format!("request dump: field {name} has an invalid default: {e}"))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            module: config.request_module.clone(),
            name: settings.class_name.clone(),
            defaults,
            batch_fields: BatchFields::new(settings),
            omit_custom_params,
        })
    }

    /// The attributes `record`'s request object holds, and the media sources
    /// left as they were sent because the server did not fetch them. `body`
    /// keeps a batch's body parsed from one item to the next.
    fn attributes(
        &self,
        record: &DumpRecord,
        body: &mut Option<(Arc<DumpBody>, Map<String, Value>)>,
    ) -> (Map<String, Value>, usize) {
        let DumpRequest {
            body: source,
            batch_index,
            ..
        } = &record.request;
        let fields = match body.take() {
            Some((parsed, fields)) if Arc::ptr_eq(&parsed, source) => fields,
            _ => source.fields(&self.omit_custom_params),
        };
        let mut attributes = match *batch_index {
            Some(i) => {
                let mut item = self.batch_fields.shared(&fields);
                item.extend(self.batch_fields.item(&fields, i));
                *body = Some((source.clone(), fields));
                item
            }
            None => fields,
        };
        attributes.extend(record.normalized.clone());
        // Python's requests hold their media as lists.
        for name in MEDIA_FIELDS {
            if let Some(media) = attributes.get_mut(name)
                && !(media.is_null() || media.is_array())
            {
                *media = Value::Array(vec![media.take()]);
            }
        }
        let unfetched = embed_media(&mut attributes, &record.media);
        (attributes, unfetched)
    }
}

/// Put the bytes the server fetched in place of the URLs and paths they came
/// from, as `data:` URIs, and return how many of those are left. `media` is in
/// the order prefetch walks the fields; a processor that resolves its media
/// itself leaves it empty.
fn embed_media(attributes: &mut Map<String, Value>, media: &[Bytes]) -> usize {
    fn each_source(value: &mut Value, visit: &mut dyn FnMut(&mut String)) {
        match value {
            Value::String(source) if is_io_source(source) => visit(source),
            Value::Array(items) => {
                for item in items {
                    each_source(item, visit);
                }
            }
            Value::Object(item) => {
                if let Some(url @ Value::String(_)) = item.get_mut("url") {
                    each_source(url, visit);
                }
            }
            _ => {}
        }
    }
    let mut each = |visit: &mut dyn FnMut(&mut String)| {
        for name in MEDIA_FIELDS {
            if let Some(value) = attributes.get_mut(name) {
                each_source(value, visit);
            }
        }
    };
    let mut sources = 0;
    each(&mut |_| sources += 1);
    if sources != media.len() {
        return sources;
    }
    let mut media = media.iter();
    each(&mut |source| {
        let bytes = media.next().expect("one per source");
        // A bare base64 JPEG starts with `/`, as a path does.
        *source = "data:application/octet-stream;base64,".into();
        base64::engine::general_purpose::STANDARD.encode_string(bytes, source);
    });
    0
}

/// The requests of one dump file.
pub(crate) struct RequestDump {
    folder: String,
    records: Vec<DumpRecord>,
    class: Arc<RequestClass>,
}

impl RequestDump {
    pub(crate) fn folder(&self) -> &str {
        &self.folder
    }

    pub(crate) fn len(&self) -> usize {
        self.records.len()
    }

    /// What each request's object holds besides its defaults.
    #[cfg(test)]
    pub(super) fn attributes(&self) -> Vec<Map<String, Value>> {
        let of = |record| self.class.attributes(record, &mut None).0;
        self.records.iter().map(of).collect()
    }

    /// Each request's output.
    #[cfg(test)]
    pub(crate) fn outputs(&self) -> Vec<Value> {
        let of = |record: &DumpRecord| serde_json::from_slice(&record.out).unwrap();
        self.records.iter().map(of).collect()
    }

    /// Write the file: the dict `launch_state` pickles, with the `requests`
    /// added as Python's `(request, output, created time, finished time)`
    /// tuples. `launch_state` is a pickle of protocol 3, whose opcodes stand on
    /// their own; later ones are framed.
    pub(crate) fn write(self, path: &Path, launch_state: &[u8]) -> io::Result<()> {
        let Some(launch_state) = launch_state
            .strip_prefix(&[pickle::PROTO, 3])
            .and_then(|opcodes| opcodes.strip_suffix(&[pickle::STOP]))
        else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the launch state is not a protocol 3 pickle",
            ));
        };
        let mut out = pickle::Pickler(BufWriter::with_capacity(1 << 20, File::create(path)?));
        // Protocol 4 for its strings past 4 GiB.
        out.0.write_all(&[pickle::PROTO, 4])?;
        out.0.write_all(launch_state)?;
        out.str("requests")?;
        out.0.write_all(&[pickle::EMPTY_LIST])?;
        let mut body = None;
        let mut unfetched = 0;
        for record in self.records {
            let (attributes, left) = self.class.attributes(&record, &mut body);
            unfetched += left;
            let output: Value = serde_json::from_slice(&record.out).expect("serialized here");
            out.0.write_all(&[pickle::MARK])?;
            out.instance(&self.class.module, &self.class.name)?;
            out.entries(self.class.defaults.iter().map(|(name, default)| {
                let value = attributes.get(name).filter(|value| !value.is_null());
                (name.as_str(), value.unwrap_or(default))
            }))?;
            out.0.write_all(&[pickle::BUILD])?;
            out.value(&output, false)?;
            out.float(record.created_time)?;
            out.float(record.finished_time)?;
            out.0.write_all(&[pickle::TUPLE, pickle::APPEND])?;
        }
        out.0.write_all(&[pickle::SETITEM, pickle::STOP])?;
        out.0.flush()?;
        if unfetched > 0 {
            tracing::warn!(
                media = unfetched,
                path = %path.display(),
                "request dump names media by URL: this server did not fetch it"
            );
        }
        Ok(())
    }
}

/// The opcodes of Python's `pickle` this file needs.
mod pickle {
    use super::*;

    pub(super) const PROTO: u8 = 0x80;
    pub(super) const STOP: u8 = b'.';
    pub(super) const MARK: u8 = b'(';
    pub(super) const EMPTY_LIST: u8 = b']';
    pub(super) const APPEND: u8 = b'a';
    pub(super) const TUPLE: u8 = b't';
    pub(super) const SETITEM: u8 = b's';
    pub(super) const BUILD: u8 = b'b';
    const NONE: u8 = b'N';
    const TRUE: u8 = 0x88;
    const FALSE: u8 = 0x89;
    const LONG1: u8 = 0x8a;
    const BINFLOAT: u8 = b'G';
    const BINUNICODE: u8 = b'X';
    const BINUNICODE8: u8 = 0x8d;
    const APPENDS: u8 = b'e';
    const EMPTY_DICT: u8 = b'}';
    const SETITEMS: u8 = b'u';
    const GLOBAL: u8 = b'c';
    const EMPTY_TUPLE: u8 = b')';
    const NEWOBJ: u8 = 0x81;

    /// Items an unpickler takes at once, as Python's pickler batches them.
    const BATCH: usize = 1000;

    pub(super) struct Pickler<W: Write>(pub(super) W);

    impl<W: Write> Pickler<W> {
        /// The object `json.loads` makes of `value`, with watermark secrets
        /// redacted as in the request log ([`is_watermark_secret`]).
        pub(super) fn value(&mut self, value: &Value, in_watermark: bool) -> io::Result<()> {
            match value {
                Value::Null => self.0.write_all(&[NONE]),
                Value::Bool(true) => self.0.write_all(&[TRUE]),
                Value::Bool(false) => self.0.write_all(&[FALSE]),
                Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
                    (Some(i), _, _) => self.int(i.into()),
                    (None, Some(u), _) => self.int(u.into()),
                    (None, None, Some(f)) => self.float(f),
                    (None, None, None) => {
                        unreachable!("a JSON number is an integer or a float")
                    }
                },
                Value::String(s) => self.str(s),
                Value::Array(items) => {
                    self.0.write_all(&[EMPTY_LIST])?;
                    for batch in items.chunks(BATCH) {
                        self.0.write_all(&[MARK])?;
                        for item in batch {
                            self.value(item, in_watermark)?;
                        }
                        self.0.write_all(&[APPENDS])?;
                    }
                    Ok(())
                }
                Value::Object(map) => {
                    self.dict(map.iter().map(|(k, v)| (k.as_str(), v)), in_watermark)
                }
            }
        }

        /// The attributes of an instance.
        pub(super) fn entries<'a>(
            &mut self,
            entries: impl Iterator<Item = (&'a str, &'a Value)>,
        ) -> io::Result<()> {
            self.dict(entries, false)
        }

        fn dict<'a>(
            &mut self,
            entries: impl Iterator<Item = (&'a str, &'a Value)>,
            in_watermark: bool,
        ) -> io::Result<()> {
            self.0.write_all(&[EMPTY_DICT, MARK])?;
            for (name, value) in entries {
                self.str(name)?;
                if is_watermark_secret(name, in_watermark) && !value.is_null() {
                    self.str("<redacted>")?;
                } else {
                    self.value(value, in_watermark || name == "watermark")?;
                }
            }
            self.0.write_all(&[SETITEMS])
        }

        pub(super) fn str(&mut self, s: &str) -> io::Result<()> {
            match u32::try_from(s.len()) {
                Ok(len) => {
                    self.0.write_all(&[BINUNICODE])?;
                    self.0.write_all(&len.to_le_bytes())?;
                }
                Err(_) => {
                    self.0.write_all(&[BINUNICODE8])?;
                    self.0.write_all(&(s.len() as u64).to_le_bytes())?;
                }
            }
            self.0.write_all(s.as_bytes())
        }

        pub(super) fn float(&mut self, f: f64) -> io::Result<()> {
            self.0.write_all(&[BINFLOAT])?;
            self.0.write_all(&f.to_be_bytes())
        }

        /// Token ids are most of a dump, so the short forms matter.
        fn int(&mut self, i: i128) -> io::Result<()> {
            const BININT: u8 = b'J';
            const BININT1: u8 = b'K';
            const BININT2: u8 = b'M';
            if let Ok(byte) = u8::try_from(i) {
                self.0.write_all(&[BININT1, byte])
            } else if let Ok(short) = u16::try_from(i) {
                let [a, b] = short.to_le_bytes();
                self.0.write_all(&[BININT2, a, b])
            } else if let Ok(int) = i32::try_from(i) {
                self.0.write_all(&[BININT])?;
                self.0.write_all(&int.to_le_bytes())
            } else {
                // Two's complement; Python takes the redundant sign bytes.
                let bytes = i.to_le_bytes();
                self.0.write_all(&[LONG1, bytes.len() as u8])?;
                self.0.write_all(&bytes)
            }
        }

        /// A bare instance of the class, whose attributes and [`BUILD`] follow.
        pub(super) fn instance(&mut self, module: &str, class: &str) -> io::Result<()> {
            write!(self.0, "{}{module}\n{class}\n", GLOBAL as char)?;
            self.0.write_all(&[EMPTY_TUPLE, NEWOBJ])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn uri(bytes: &str) -> String {
        let bytes = base64::engine::general_purpose::STANDARD.encode(bytes);
        format!("data:application/octet-stream;base64,{bytes}")
    }

    /// Fetched bytes take their sources' places in the order prefetch fetched
    /// them (images, videos, audio), whatever shape the client gave a field;
    /// inline media and the items' hints stay as they were.
    #[test]
    fn fetched_media_replaces_its_source() {
        let inline = "data:image/png;base64,AAAA";
        let sent = json!({
            "text": "/not/media",
            "audio_data": "file:///a.wav",
            "video_data": {"url": "https://host/v.mp4", "fps": 2.0},
            "image_data": ["https://host/1.png", null, inline, "aGk=", {"url": "/2.png", "detail": "low"}],
        });
        let mut attributes = sent.as_object().unwrap().clone();
        let media = ["one", "two", "video", "audio"].map(Bytes::from);
        assert_eq!(embed_media(&mut attributes, &media), 0);
        assert_eq!(
            Value::Object(attributes),
            json!({
                "text": "/not/media",
                "audio_data": uri("audio"),
                "video_data": {"url": uri("video"), "fps": 2.0},
                "image_data": [uri("one"), null, inline, "aGk=", {"url": uri("two"), "detail": "low"}],
            })
        );

        // Fetched elsewhere (an encoder's): the sources stay.
        let mut attributes = sent.as_object().unwrap().clone();
        assert_eq!(embed_media(&mut attributes, &[]), 4);
        assert_eq!(Value::Object(attributes), sent);
    }
}
