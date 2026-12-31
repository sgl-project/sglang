//! The native `/generate` top-logprob keys outside the shared schema, as
//! Python's `TokenizerManager.add_logprob_to_meta_info` writes them: the flat
//! layouts (`return_flat_raw_top_logprobs`, `return_flat_raw_output_top_logprobs`,
//! `return_flat_raw_top_logprobs_b64`) and an input candidate selector's
//! weights (`input_top_logprobs_weights*`).
//!
//! The keys are written straight from the scheduler's buffers: base64 streams
//! into the response through `collect_str`, and the flat and nested lists are
//! serialized element by element, so no row, string or JSON value is built
//! first.

use std::sync::Arc;

use base64::display::Base64Display;
use base64::engine::general_purpose::STANDARD;
use serde::ser::{SerializeMap, SerializeSeq}; // codespell:ignore ser
use serde::{Serialize, Serializer};

use super::frame::CoreOutput;
use crate::message::prompt_columns::{PromptColumn, PromptDtype};
use crate::message::request::FlatTopLogprobs;
use crate::message::response::{LeF32s, LeI32s};

/// The keys this module writes, which a `customized_info` key of the same
/// name gives way to.
pub(crate) const KEYS: &[&str] = &[
    "input_top_logprobs_val_flat",
    "input_top_logprobs_idx_flat",
    "input_top_logprobs_val_flat_b64",
    "input_top_logprobs_idx_flat_b64",
    "input_top_logprobs_val_flat_b64_dtype",
    "input_top_logprobs_idx_flat_b64_dtype",
    "input_top_logprobs_shape",
    "input_top_logprobs_null_prefix",
    "input_top_logprobs_weights",
    "input_top_logprobs_weights_flat",
    "input_top_logprobs_weights_flat_b64",
    "input_top_logprobs_weights_flat_b64_dtype",
    "output_top_logprobs_val_flat",
    "output_top_logprobs_idx_flat",
    "output_top_logprobs_val_flat_b64",
    "output_top_logprobs_idx_flat_b64",
    "output_top_logprobs_val_flat_b64_dtype",
    "output_top_logprobs_idx_flat_b64_dtype",
    "output_top_logprobs_shape",
    "output_top_logprobs_null_prefix",
];

/// Python's `flat_top_logprobs_layout`: `(null_prefix, k)` of ragged rows
/// (`lens`, 0 for a null row), or `None` when they are not a null prefix
/// followed by rows of one width. `k` is the first row's width, or
/// `top_logprobs_num` without rows.
fn flat_layout(lens: &[u32], top_logprobs_num: usize) -> Option<(usize, usize)> {
    let null_prefix = lens.iter().take_while(|&&len| len == 0).count();
    let rows = &lens[null_prefix..];
    let k = rows.first().map_or(top_logprobs_num, |&len| len as usize);
    rows.iter()
        .all(|&len| len as usize == k)
        .then_some((null_prefix, k))
}

/// The prompt top logprobs a request's outputs carried. They arrive once,
/// with its first output; Python reports their flat and weight keys on every
/// frame after that.
#[derive(Clone, Debug)]
pub(crate) struct PromptTopLogprobs {
    val: LeF32s,
    idx: LeI32s,
    lens: Vec<u32>,
    weights: Option<LeF32s>,
}

/// A request's top-logprob response options: present when it asked for
/// prompt or output top logprobs.
#[derive(Clone, Debug)]
pub(crate) struct TopLogprobKeys {
    top_logprobs_num: usize,
    flat: FlatTopLogprobs,
    prompt: Option<PromptTopLogprobs>,
    columns: Option<Arc<[PromptColumn]>>,
}

impl TopLogprobKeys {
    /// The options of a request with `return_logprob` and `top_logprobs_num`
    /// set, as Python's `top_logprobs_num > 0` gates its keys.
    pub(crate) fn new(
        return_logprob: bool,
        top_logprobs_num: i64,
        flat: FlatTopLogprobs,
    ) -> Option<Self> {
        let top_logprobs_num = usize::try_from(top_logprobs_num).ok()?;
        (return_logprob && top_logprobs_num > 0).then_some(Self {
            top_logprobs_num,
            flat,
            prompt: None,
            columns: None,
        })
    }

    /// Keep the prompt top logprobs `delta` carries (slices of the frame, so
    /// nothing is copied but their row lengths), when a key needs them: the
    /// flat prompt keys or the weights. Nested rows need no cache.
    pub(crate) fn observe(&mut self, delta: &CoreOutput) {
        if let Some(columns) = delta
            .extras
            .as_deref()
            .and_then(|ex| ex.in_prompt_columns.as_ref())
        {
            self.columns = Some(columns.clone());
        }
        if let Some(extras) = delta.extras.as_deref()
            && !extras.in_top_lens.is_empty()
            && (self.flat.prompt || extras.in_top_weights.is_some())
        {
            self.prompt = Some(PromptTopLogprobs {
                val: extras.in_top_val.clone(),
                idx: extras.in_top_idx.clone(),
                lens: extras.in_top_lens.clone(),
                weights: extras.in_top_weights.clone(),
            });
        }
    }

    /// The keys one frame adds, taking out of `output` the nested rows they
    /// replace: Python writes the flat keys instead of `input_top_logprobs`,
    /// and on a finished response instead of `output_top_logprobs` (before
    /// that, neither). Rows a flat layout cannot hold stay nested, and then so
    /// do the weights, as Python falls back.
    pub(crate) fn frame(&self, output: &mut CoreOutput, finished: bool) -> Option<FrameKeys> {
        let mut keys = FrameKeys {
            b64: self.flat.b64,
            columns: self.columns.clone(),
            input: None,
            weights: None,
            output: None,
        };
        let empty = Vec::new();
        let prompt_lens = self.prompt.as_ref().map_or(&empty, |prompt| &prompt.lens);
        let prompt_layout = flat_layout(prompt_lens, self.top_logprobs_num);
        if self.flat.prompt
            && let Some((null_prefix, k)) = prompt_layout
        {
            let (values, ids) = match &self.prompt {
                Some(prompt) => (prompt.val.clone(), prompt.idx.clone()),
                None => Default::default(),
            };
            keys.input = Some(FlatRows {
                side: Side::Input,
                rows: prompt_lens.len() - null_prefix,
                k,
                null_prefix,
                values,
                ids,
            });
            if let Some(extras) = output.extras.as_deref_mut() {
                extras.in_top_lens.clear();
            }
        }
        if let Some(weights) = self
            .prompt
            .as_ref()
            .and_then(|prompt| prompt.weights.clone())
        {
            let k = prompt_layout.map_or(self.top_logprobs_num, |(_, k)| k);
            keys.weights = Some(Weights { values: weights, k });
        }
        if self.flat.output {
            keys.output = self.output_rows(output, finished);
        }
        (keys.input.is_some()
            || keys.weights.is_some()
            || keys.output.is_some()
            || keys.columns.is_some())
        .then_some(keys)
    }
}

impl TopLogprobKeys {
    /// The finished response's flat output table, taking the nested rows out
    /// of `output`; `None` (rows left nested) when a flat layout cannot hold
    /// them. Before the finished response, the rows are taken out with no
    /// table.
    fn output_rows(&self, output: &mut CoreOutput, finished: bool) -> Option<FlatRows> {
        let extras = output.extras.as_deref_mut();
        if !finished {
            if let Some(extras) = extras {
                extras.out_top_lens.clear();
            }
            return None;
        }
        let Some(extras) = extras else {
            // No output top logprobs: Python's empty table.
            return Some(FlatRows {
                side: Side::Output,
                rows: 0,
                k: self.top_logprobs_num,
                null_prefix: 0,
                values: LeF32s::default(),
                ids: LeI32s::default(),
            });
        };
        let (null_prefix, k) = flat_layout(&extras.out_top_lens, self.top_logprobs_num)?;
        let rows = extras.out_top_lens.len() - null_prefix;
        extras.out_top_lens.clear();
        Some(FlatRows {
            side: Side::Output,
            rows,
            k,
            null_prefix,
            values: LeF32s::from(&std::mem::take(&mut extras.out_top_val)[..]),
            ids: LeI32s::from(&std::mem::take(&mut extras.out_top_idx)[..]),
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum Side {
    Input,
    Output,
}

/// One side's flat table: `rows` rows of `k` entries after `null_prefix`
/// null positions.
#[derive(Debug)]
struct FlatRows {
    side: Side,
    rows: usize,
    k: usize,
    null_prefix: usize,
    values: LeF32s,
    ids: LeI32s,
}

/// An input candidate selector's weights: `k` per non-null prompt row, in the
/// prompt rows' layout.
#[derive(Debug)]
struct Weights {
    values: LeF32s,
    k: usize,
}

/// The top-logprob keys of one frame, added to its `meta_info` after the
/// schema's keys.
#[derive(Debug)]
pub(crate) struct FrameKeys {
    b64: bool,
    columns: Option<Arc<[PromptColumn]>>,
    input: Option<FlatRows>,
    weights: Option<Weights>,
    output: Option<FlatRows>,
}

impl FrameKeys {
    /// Structured response fields take precedence over an extension's choice of name.
    pub(crate) fn retain_prompt_columns(&mut self, available: impl Fn(&str) -> bool) {
        if let Some(columns) = &self.columns {
            let allowed = |column: &PromptColumn| available(&column.layout.name);
            if !columns.iter().all(&allowed) {
                self.columns = Some(columns.iter().filter(|c| allowed(c)).cloned().collect());
            }
        }
    }

    /// Whether the frame carries a whole prompt's worth of entries, whose
    /// rendering scales with the prompt.
    pub(crate) fn has_prompt_rows(&self) -> bool {
        self.input.is_some() || self.weights.is_some() || self.columns.is_some()
    }
}

/// `f32`s as JSON numbers; a non-finite one is `null`, as Python's response
/// encoder writes it.
struct Floats<'a>(&'a LeF32s);

impl Serialize for Floats<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(f64::from))
    }
}

struct Ints<'a>(&'a LeI32s);

impl Serialize for Ints<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter())
    }
}

/// Little-endian bytes in standard base64, streamed into the output.
struct Base64<'a>(&'a [u8]);

impl Serialize for Base64<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&Base64Display::new(self.0, &STANDARD))
    }
}

/// Python's nested weights: `null` for the first position, then one row of
/// `k` per position.
struct NestedWeights<'a>(&'a Weights);

impl Serialize for NestedWeights<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Weights { values, k, .. } = self.0;
        let rows = values.len().checked_div(*k).unwrap_or(0);
        let mut seq = serializer.serialize_seq(Some(rows + 1))?;
        seq.serialize_element(&())?;
        for row in 0..rows {
            seq.serialize_element(&Row {
                values,
                start: row * k,
                k: *k,
            })?;
        }
        seq.end()
    }
}

struct Row<'a> {
    values: &'a LeF32s,
    start: usize,
    k: usize,
}

impl Serialize for Row<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(
            (self.start..self.start + self.k)
                .filter_map(|j| self.values.get(j))
                .map(f64::from),
        )
    }
}

impl FlatRows {
    /// Python's `_build_flat_top_logprobs_fields_from_arrays`, key for key.
    fn serialize_entries<M: SerializeMap>(&self, map: &mut M, b64: bool) -> Result<(), M::Error> {
        let (val, idx, val_b64, idx_b64, val_dtype, idx_dtype, shape, null_prefix) = match self.side
        {
            Side::Input => (
                "input_top_logprobs_val_flat",
                "input_top_logprobs_idx_flat",
                "input_top_logprobs_val_flat_b64",
                "input_top_logprobs_idx_flat_b64",
                "input_top_logprobs_val_flat_b64_dtype",
                "input_top_logprobs_idx_flat_b64_dtype",
                "input_top_logprobs_shape",
                "input_top_logprobs_null_prefix",
            ),
            Side::Output => (
                "output_top_logprobs_val_flat",
                "output_top_logprobs_idx_flat",
                "output_top_logprobs_val_flat_b64",
                "output_top_logprobs_idx_flat_b64",
                "output_top_logprobs_val_flat_b64_dtype",
                "output_top_logprobs_idx_flat_b64_dtype",
                "output_top_logprobs_shape",
                "output_top_logprobs_null_prefix",
            ),
        };
        if b64 {
            map.serialize_entry(val_b64, &Base64(self.values.as_le_bytes()))?;
            map.serialize_entry(idx_b64, &Base64(self.ids.as_le_bytes()))?;
            map.serialize_entry(val_dtype, "float32")?;
            map.serialize_entry(idx_dtype, "int32")?;
        } else {
            map.serialize_entry(val, &Floats(&self.values))?;
            map.serialize_entry(idx, &Ints(&self.ids))?;
        }
        map.serialize_entry(shape, &[self.rows, self.k])?;
        map.serialize_entry(null_prefix, &self.null_prefix)
    }
}

/// A packed extension column omits the leading unscored position from its bytes.
#[derive(Serialize)]
struct PackedColumn<'a> {
    data_b64: Base64<'a>,
    dtype: &'static str,
    shape: &'a [usize],
    null_prefix: usize,
}

impl Serialize for FrameKeys {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        if let Some(columns) = &self.columns {
            for column in columns.iter() {
                let layout = &column.layout;
                if layout.packed {
                    let shape = [layout.rows as usize, usize::from(layout.width)];
                    let packed = PackedColumn {
                        data_b64: Base64(&column.data),
                        dtype: match layout.dtype {
                            PromptDtype::F32 => "float32",
                            PromptDtype::F64 => "float64",
                            PromptDtype::I32 => "int32",
                            PromptDtype::I64 => "int64",
                            PromptDtype::U64 => "uint64",
                            PromptDtype::Bool => "bool",
                        },
                        shape: if layout.width == 0 {
                            &shape[..1]
                        } else {
                            &shape
                        },
                        null_prefix: 1,
                    };
                    map.serialize_entry(&layout.name, &packed)?;
                } else {
                    map.serialize_entry(&layout.name, column)?;
                }
            }
        }
        if let Some(input) = &self.input {
            input.serialize_entries(&mut map, self.b64)?;
        }
        // `_build_top_logprobs_weights_fields`: the prompt rows' layout.
        if let Some(weights) = &self.weights {
            // Flat when the prompt rows are.
            match (self.input.is_some(), self.b64) {
                (false, _) => {
                    map.serialize_entry("input_top_logprobs_weights", &NestedWeights(weights))?
                }
                (true, true) => {
                    map.serialize_entry(
                        "input_top_logprobs_weights_flat_b64",
                        &Base64(weights.values.as_le_bytes()),
                    )?;
                    map.serialize_entry("input_top_logprobs_weights_flat_b64_dtype", "float32")?;
                }
                (true, false) => map
                    .serialize_entry("input_top_logprobs_weights_flat", &Floats(&weights.values))?,
            }
        }
        if let Some(output) = &self.output {
            output.serialize_entries(&mut map, self.b64)?;
        }
        map.end()
    }
}

#[cfg(test)]
mod prompt_column_tests {
    use super::*;
    use crate::message::prompt_columns::{PromptColumnLayout, PromptDtype};
    use crate::message::response::{BatchHeader, for_each_chunk, frame_decode_batch_cols};

    #[test]
    fn prompt_columns_match_python_across_schemas_and_stream_frames() {
        let (fixture, events) = crate::api_server::core::frame_metadata_case("prompt_columns");
        assert_eq!(events.len(), 5);
        for event in events {
            let expected = fixture["meta_info"][event.rid.as_str()]
                .as_object()
                .unwrap();
            let prompt = CoreOutput::from(event);
            for flat in [
                FlatTopLogprobs::default(),
                FlatTopLogprobs {
                    prompt: true,
                    output: false,
                    b64: true,
                },
            ] {
                let mut keys = TopLogprobKeys::new(true, 2, flat).unwrap();
                let mut first = prompt.clone();
                let mut later = CoreOutput::default();
                for (frame, finished) in [(&mut first, false), (&mut later, true)] {
                    keys.observe(frame);
                    let rendered = serde_json::to_value(keys.frame(frame, finished)).unwrap();
                    let mut reported = rendered.as_object().cloned().unwrap_or_default();
                    reported.retain(|name, _| !KEYS.contains(&name.as_str()));
                    assert_eq!(&reported, expected);
                }
            }
        }
    }

    fn field(name: &str, rows: u32, width: u16) -> PromptColumnLayout {
        PromptColumnLayout {
            name: name.to_owned(),
            dtype: PromptDtype::F32,
            rows,
            width,
            packed: false,
        }
    }

    fn header(layouts: Vec<Vec<PromptColumnLayout>>) -> BatchHeader {
        BatchHeader {
            rids: vec!["a".into(), "b".into()],
            tok_lens: vec![0; 2],
            finish_reasons: vec![None; 2],
            prompt_tokens: vec![3, 4],
            cached_tokens: vec![0; 2],
            reasoning_tokens: vec![0; 2],
            in_prompt_columns: layouts,
            ..Default::default()
        }
    }

    fn rejects(header: &[u8], data: &[u8]) {
        let packet = frame_decode_batch_cols(header, &[data]);
        let result = for_each_chunk(&packet.slice(1..), |_| panic!("invalid row routed"));
        assert!(!result.ok);
        assert_eq!(result.rids.len(), 2);
    }

    #[test]
    fn prompt_columns_reject_invalid_layouts_before_routing_any_row() {
        for fields in [
            vec![vec![field("input_score", 0, 1)]], // short request column
            vec![vec![], vec![field("id", 0, 0)]],
            vec![vec![], vec![field("input_top_logprobs_val_flat", 0, 0)]],
            vec![vec![], vec![field("input_score", 0, 1025)]],
            vec![
                vec![],
                vec![field("input_score", 0, 1), field("input_score", 0, 1)],
            ],
            vec![
                vec![],
                vec![field("input_score", 0, 0), field("input_other", 1, 0)],
            ],
            vec![
                vec![],
                (0..33)
                    .map(|i| field(&format!("input_value{i}"), 0, 0))
                    .collect(),
            ],
            vec![vec![], vec![field("input_score", 1, 1)]], // truncated data
        ] {
            rejects(&rmp_serde::to_vec(&header(fields)).unwrap(), &[]);
        }
        let mut h = header(vec![vec![], vec![field("input_score", 0, 0)]]);
        h.in_lp_lens = vec![0, 2]; // two prompt positions require a scored row
        rejects(&rmp_serde::to_vec(&h).unwrap(), &[0; 16]);
        let h = header(vec![vec![], vec![field("input_score", 0, 0)]]);
        let encoded = rmp_serde::to_vec(&h).unwrap();
        rejects(&encoded, &[0]); // stray byte
        let mut unknown = encoded;
        let dtype = unknown.windows(3).position(|w| w == b"f32").unwrap();
        unknown[dtype..dtype + 3].copy_from_slice(b"bad");
        rejects(&unknown, &[]); // unknown dtype
    }
}
