//! Optional, named numeric columns over the same scored prompt positions.
//! The first unscored position is a scalar or row of nulls (floats/bools)
//! or -1s (integers). The frame carries only the subsequent values.

use bytes::Bytes;
use serde::ser::SerializeSeq;
use serde::{Deserialize, Serialize, Serializer};

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub enum PromptDtype {
    #[serde(rename = "f32")]
    F32,
    #[serde(rename = "f64")]
    F64,
    #[serde(rename = "i32")]
    I32,
    #[serde(rename = "i64")]
    I64,
    #[serde(rename = "u64")]
    U64,
    #[serde(rename = "bool")]
    Bool,
}

impl PromptDtype {
    fn size(self) -> usize {
        match self {
            Self::Bool => 1,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }
}

/// MessagePack encodes (name, dtype, rows, width); width zero denotes a vector
/// of scalars, and width one denotes a matrix with one element per position.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PromptColumnLayout {
    pub name: String,
    pub dtype: PromptDtype,
    pub rows: u32,
    pub width: u16,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub packed: bool,
}

impl PromptColumnLayout {
    pub(super) fn byte_len(&self) -> Option<usize> {
        (self.rows as usize)
            .checked_mul(usize::from(self.width.max(1)))?
            .checked_mul(self.dtype.size())
    }
}

/// Verify a request's complete shape before routing any row of the batch.
/// Bound zero-payload shapes too, since even they emit the first padding row.
pub(super) fn prompt_columns_len(layouts: &[PromptColumnLayout]) -> Option<usize> {
    if layouts.len() > 32 {
        return None;
    }
    let mut bytes = 0usize;
    for (i, layout) in layouts.iter().enumerate() {
        if !layout.name.starts_with("input_")
            || layout.name.len() <= "input_".len()
            || layout.name.len() > 128
            || [
                "input_top_logprobs",
                "input_token_logprobs",
                "input_token_ids_logprobs",
            ]
            .iter()
            .any(|key| layout.name.starts_with(key))
            || layout.width > 1024
            || layout.rows != layouts[0].rows
            || layouts[..i]
                .iter()
                .any(|previous| previous.name == layout.name)
        {
            return None;
        }
        bytes = bytes.checked_add(layout.byte_len()?)?;
    }
    Some(bytes)
}

#[derive(Debug, Clone)]
pub struct PromptColumn {
    pub layout: PromptColumnLayout,
    pub data: Bytes,
}

/// A clone retains the original frame, and serialization uses at most one row
/// of scratch. JSON renders nonfinite f64 values as null.
impl Serialize for PromptColumn {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        fn rows<S: Serializer, T: Serialize + Copy, const N: usize>(
            serializer: S,
            bytes: &[u8],
            width: u16,
            pad: T,
            decode: impl Fn([u8; N]) -> T,
        ) -> Result<S::Ok, S::Error> {
            let (cells, remainder) = bytes.as_chunks::<N>();
            debug_assert!(remainder.is_empty());
            if width == 0 {
                return serializer
                    .collect_seq(std::iter::once(pad).chain(cells.iter().copied().map(decode)));
            }
            let width = usize::from(width);
            let mut seq = serializer.serialize_seq(Some(cells.len() / width + 1))?;
            let mut row = vec![pad; width];
            seq.serialize_element(&row)?;
            for chunk in cells.chunks_exact(width) {
                for (value, bytes) in row.iter_mut().zip(chunk) {
                    *value = decode(*bytes);
                }
                seq.serialize_element(&row)?;
            }
            seq.end()
        }
        let width = self.layout.width;
        match self.layout.dtype {
            PromptDtype::F32 => rows(serializer, &self.data, width, f64::NEG_INFINITY, |bytes| {
                f64::from(f32::from_le_bytes(bytes))
            }),
            PromptDtype::F64 => rows(
                serializer,
                &self.data,
                width,
                f64::NEG_INFINITY,
                f64::from_le_bytes,
            ),
            PromptDtype::I32 => rows(serializer, &self.data, width, -1, i32::from_le_bytes),
            PromptDtype::I64 => rows(serializer, &self.data, width, -1, i64::from_le_bytes),
            PromptDtype::U64 => rows(serializer, &self.data, width, -1i128, |bytes| {
                i128::from(u64::from_le_bytes(bytes))
            }),
            PromptDtype::Bool => rows(serializer, &self.data, width, None, |[byte]| {
                Some(byte != 0)
            }),
        }
    }
}
