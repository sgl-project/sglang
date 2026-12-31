//! The one result shape every multimodal processor produces -- the built-in
//! Qwen pipeline and external model packages alike -- and its msgpack
//! sidecar. The worker turns it into the ring's named buffers (see
//! `worker::make_buffers`): shaped feature and auxiliary buffers, M-RoPE
//! positions, and `mm.meta`, the sidecar carrying the structured metadata.

use std::collections::BTreeMap;

use serde::Serialize;

/// A feature or auxiliary tensor's values, in the dtypes the scheduler reads.
pub enum TensorData {
    F32(Vec<f32>),
    I64(Vec<i64>),
    /// Raw BF16 bits, handed to numpy as u16.
    Bf16(Vec<u16>),
    /// Raw bytes, e.g. resized uint8 pixels a model normalizes itself.
    U8(Vec<u8>),
}

impl TensorData {
    pub fn len(&self) -> usize {
        match self {
            Self::F32(data) => data.len(),
            Self::I64(data) => data.len(),
            Self::Bf16(data) => data.len(),
            Self::U8(data) => data.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: TensorData,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MmModality {
    Image,
    Video,
    Audio,
}

/// Placeholder and boundary tokens consumed by `MultimodalProcessorOutput`.
/// External processors fill these; the built-in path leaves them `None` and
/// Python reads them from its spec.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct MmTokenIds {
    pub im_token_id: Option<i64>,
    pub im_start_id: Option<i64>,
    pub im_end_id: Option<i64>,
    pub video_token_id: Option<i64>,
    pub audio_token_id: Option<i64>,
    pub audio_start_id: Option<i64>,
    pub audio_end_id: Option<i64>,
}

/// A processor-owned per-item attribute: a scalar (a clip index, a count) or
/// a short list (a `[t, h, w]` grid).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum MmMetaValue {
    Int(i64),
    Ints(Vec<i64>),
}

/// The element type of a feature tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureDtype {
    F32,
    I64,
    Bf16,
    U8,
}

impl FeatureDtype {
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::I64 => "i64",
            Self::Bf16 => "bf16",
            Self::U8 => "u8",
        }
    }

    fn of(data: &TensorData) -> Self {
        match data {
            TensorData::F32(_) => Self::F32,
            TensorData::I64(_) => Self::I64,
            TensorData::Bf16(_) => Self::Bf16,
            TensorData::U8(_) => Self::U8,
        }
    }
}

/// An item identity computed from its feature's descriptor rather than its
/// bytes; only [`MmEncodedItem::set_descriptor_identity`] builds one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorIdentity([u8; 32]);

/// One media item: its feature tensor plus the metadata Python's
/// `MultimodalDataItem` needs.
pub struct MmEncodedItem {
    pub modality: MmModality,
    pub feature: Tensor,
    /// Legacy source/routing hint. Cache equality uses the full output
    /// identity, never this scalar (which callers may override).
    pub hash: u64,
    /// The item's [`hash_identity`](Self::hash_identity), when its processor
    /// already computed it over this exact item, e.g. for a feature served
    /// from its own cache, or from a [`feature_digest`] it computed anyway
    /// (see [`identity_from_digest`](Self::identity_from_digest)). `None`
    /// leaves it to the worker, which fills it in after all processor hooks,
    /// so a request hashes each feature at most once. Caller `mm_hashes`
    /// never touch it.
    pub identity: Option<[u8; 32]>,
    /// The identity of an item whose feature lives elsewhere (an empty
    /// `feature`), from [`set_descriptor_identity`](Self::set_descriptor_identity).
    pub descriptor_identity: Option<DescriptorIdentity>,
    /// Inclusive token spans in the expanded prompt.
    pub offsets: Vec<(u32, u32)>,
    pub model_specific_data: BTreeMap<String, MmMetaValue>,
    /// Shaped model inputs besides the primary feature, e.g. an audio mask.
    pub auxiliary_tensors: BTreeMap<String, Tensor>,
}

/// M-RoPE positions for the expanded prompt, row-major `[3, input_len]`, and
/// the delta added to the plain sequence position during decoding.
pub struct MRope {
    pub positions: Vec<i64>,
    pub delta: i64,
}

/// What one processor invocation produced for the scheduler, besides the
/// expanded `input_ids`.
pub struct MmEncodedEntry {
    pub items: Vec<MmEncodedItem>,
    pub token_ids: Option<MmTokenIds>,
    pub mrope: Option<MRope>,
}

impl MmEncodedEntry {
    /// Reject a result whose tensors or spans cannot be what the scheduler
    /// expects, before anything leaves the worker.
    pub(super) fn validate(&self, input_len: usize) -> Result<(), String> {
        for (index, item) in self.items.iter().enumerate() {
            if !valid_tensor_shape(&item.feature) {
                return Err(format!(
                    "multimodal item {index}: feature shape does not match its data"
                ));
            }
            for (name, tensor) in &item.auxiliary_tensors {
                if name.is_empty() || item.model_specific_data.contains_key(name) {
                    return Err(format!(
                        "multimodal item {index}: invalid or duplicate auxiliary tensor name {name:?}"
                    ));
                }
                if !valid_tensor_shape(tensor) {
                    return Err(format!(
                        "multimodal item {index}: auxiliary tensor {name:?} shape does not match its data"
                    ));
                }
            }
            if item
                .offsets
                .iter()
                .any(|&(start, end)| start > end || end as usize >= input_len)
            {
                return Err(format!(
                    "multimodal item {index}: token offsets are outside the expanded prompt"
                ));
            }
        }
        if let Some(mrope) = &self.mrope
            && mrope.positions.len() != 3 * input_len
        {
            return Err("multimodal M-RoPE positions do not match the expanded prompt".into());
        }
        Ok(())
    }

    /// Fill in each item's identity, hashing only the features whose
    /// processor left it unset.
    pub(super) fn resolve_identities(&mut self) -> Result<(), String> {
        for item in &mut self.items {
            if let Some(DescriptorIdentity(identity)) = item.descriptor_identity {
                if !item.feature.data.is_empty() || item.identity.is_some_and(|id| id != identity) {
                    return Err(
                        "an item with a descriptor identity must have no feature and no other identity"
                            .into(),
                    );
                }
                item.identity = Some(identity);
                continue;
            }
            let identity = item.cache_identity()?;
            if cfg!(debug_assertions) && item.identity.is_some() {
                assert_eq!(
                    Ok(identity),
                    item.hash_identity(),
                    "a processor-supplied identity must match the item's output"
                );
            }
            item.identity = Some(identity);
        }
        Ok(())
    }
}

fn valid_tensor_shape(tensor: &Tensor) -> bool {
    tensor
        .shape
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim))
        == Some(tensor.data.len())
}

/// The `mm.meta` sidecar, msgpack-encoded with named maps so Python decodes it
/// straight into dicts: per-item metadata in `items` order (the item's feature
/// is the `mm.feature.{i}` buffer and its auxiliary tensors are `mm.aux.{i}.{j}`),
/// the token ids, and the M-RoPE delta (its positions are the `mm.mrope` buffer).
#[derive(Serialize)]
pub(super) struct MmMeta<'a> {
    pub items: Vec<MmItemMeta<'a>>,
    pub token_ids: Option<&'a MmTokenIds>,
    pub mrope_delta: Option<i64>,
}

#[derive(Serialize)]
pub(super) struct MmItemMeta<'a> {
    pub modality: MmModality,
    pub hash: u64,
    pub identity: [u8; 32],
    pub offsets: &'a [(u32, u32)],
    pub model_specific_data: &'a BTreeMap<String, MmMetaValue>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub auxiliary_tensor_names: Vec<&'a str>,
}

impl<'a> MmMeta<'a> {
    pub fn of(entry: &'a MmEncodedEntry) -> Result<Self, String> {
        Ok(Self {
            items: entry
                .items
                .iter()
                .map(|item| {
                    Ok(MmItemMeta {
                        modality: item.modality,
                        hash: item.hash,
                        identity: item.cache_identity()?,
                        offsets: &item.offsets,
                        model_specific_data: &item.model_specific_data,
                        auxiliary_tensor_names: item
                            .auxiliary_tensors
                            .keys()
                            .map(String::as_str)
                            .collect(),
                    })
                })
                .collect::<Result<_, String>>()?,
            token_ids: entry.token_ids.as_ref(),
            mrope_delta: entry.mrope.as_ref().map(|m| m.delta),
        })
    }

    pub fn encode(&self) -> Result<Vec<u8>, String> {
        rmp_serde::to_vec_named(self).map_err(|e| format!("mm.meta encode: {e}"))
    }
}

/// The BLAKE3 digest of a feature's bytes: the one pass over them that an
/// item's identity needs. A processor that hashes its feature anyway can
/// compute this however it likes (e.g. `blake3::Hasher::update_rayon`) and
/// derive the identity with [`MmEncodedItem::identity_from_digest`].
pub fn feature_digest(data: &TensorData) -> [u8; 32] {
    blake3::hash(feature_bytes(data)).into()
}

fn feature_bytes(data: &TensorData) -> &[u8] {
    match data {
        TensorData::F32(values) => bytemuck::cast_slice(values),
        TensorData::I64(values) => bytemuck::cast_slice(values),
        TensorData::Bf16(values) => bytemuck::cast_slice(values),
        TensorData::U8(values) => values,
    }
}

impl MmEncodedItem {
    /// The item's full output identity: the precomputed or descriptor one
    /// when set, else [`hash_identity`](Self::hash_identity).
    pub fn cache_identity(&self) -> Result<[u8; 32], String> {
        self.identity
            .or(self
                .descriptor_identity
                .map(|DescriptorIdentity(identity)| identity))
            .map_or_else(|| self.hash_identity(), Ok)
    }

    /// Hash the typed content and geometry of the feature and auxiliary tensors. The
    /// worker does this after all processor hooks and before publication,
    /// unless the processor supplied [`identity`](Self::identity).
    pub fn hash_identity(&self) -> Result<[u8; 32], String> {
        self.identity_from_digest(&feature_digest(&self.feature.data))
    }

    /// [`hash_identity`](Self::hash_identity) from the feature's
    /// [`feature_digest`], without reading the feature bytes again.
    pub fn identity_from_digest(&self, digest: &[u8; 32]) -> Result<[u8; 32], String> {
        output_identity(
            self,
            FeatureDtype::of(&self.feature.data),
            &self.feature.shape,
            feature_bytes(&self.feature.data).len(),
            digest,
        )
    }

    /// Set the identity [`identity_from_digest`](Self::identity_from_digest)
    /// would give this item if its feature had this dtype, shape, byte length
    /// and digest, for an item whose feature lives elsewhere.
    pub fn set_descriptor_identity(
        &mut self,
        dtype: FeatureDtype,
        shape: &[usize],
        data_len: usize,
        digest: &[u8; 32],
    ) -> Result<(), String> {
        let identity = output_identity(self, dtype, shape, data_len, digest)?;
        self.descriptor_identity = Some(DescriptorIdentity(identity));
        Ok(())
    }
}

fn output_identity(
    item: &MmEncodedItem,
    dtype: FeatureDtype,
    shape: &[usize],
    data_len: usize,
    digest: &[u8; 32],
) -> Result<[u8; 32], String> {
    // A path-specific domain keeps different preprocessing implementations
    // separate; the raw bytes are never copied into the metadata buffer.
    let metadata = rmp_serde::to_vec_named(&(
        item.modality,
        dtype.name(),
        cfg!(target_endian = "little"),
        shape,
        &item.model_specific_data,
    ))
    .map_err(|e| format!("mm identity encode: {e}"))?;
    let mut hash = blake3::Hasher::new();
    hash.update(b"sglang-rust-mm-output-v2");
    hash.update(&(metadata.len() as u64).to_be_bytes());
    hash.update(&metadata);
    hash.update(&(data_len as u64).to_be_bytes());
    hash.update(digest);
    for (name, tensor) in &item.auxiliary_tensors {
        let data = feature_bytes(&tensor.data);
        let descriptor =
            rmp_serde::to_vec(&(name, FeatureDtype::of(&tensor.data).name(), &tensor.shape))
                .map_err(|e| format!("mm auxiliary tensor identity encode: {e}"))?;
        hash.update(&(descriptor.len() as u64).to_be_bytes());
        hash.update(&descriptor);
        hash.update(&(data.len() as u64).to_be_bytes());
        hash.update(data);
    }
    Ok(hash.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item() -> MmEncodedItem {
        MmEncodedItem {
            modality: MmModality::Image,
            feature: Tensor {
                shape: vec![2, 2],
                data: TensorData::F32(vec![1.0, 2.0, 3.0, 4.0]),
            },
            hash: 7,
            identity: None,
            descriptor_identity: None,
            offsets: vec![(1, 4)],
            model_specific_data: BTreeMap::from([(
                "image_grid_thw".into(),
                MmMetaValue::Ints(vec![1, 2, 2]),
            )]),
            auxiliary_tensors: BTreeMap::new(),
        }
    }

    #[test]
    fn identity_covers_actual_features_and_semantics_not_caller_hash() {
        let original = item().hash_identity().unwrap();
        let mut changed = item();
        changed.hash = 123;
        changed.offsets = vec![(10, 13)];
        assert_eq!(original, changed.hash_identity().unwrap());
        changed.feature.data = TensorData::F32(vec![1.0, 2.0, 3.0, 5.0]);
        assert_ne!(original, changed.hash_identity().unwrap());

        let mut changed = item();
        changed.feature.shape = vec![1, 4];
        assert_ne!(original, changed.hash_identity().unwrap());
        let mut changed = item();
        changed.modality = MmModality::Video;
        assert_ne!(original, changed.hash_identity().unwrap());
        let mut changed = item();
        changed
            .model_specific_data
            .insert("image_grid_thw".into(), MmMetaValue::Ints(vec![1, 1, 4]));
        assert_ne!(original, changed.hash_identity().unwrap());
        let mut changed = item();
        // Same bytes and shape, but a different element type: every dtype's
        // identity differs from every other's.
        let identities: Vec<[u8; 32]> = [
            TensorData::I64(vec![0; 4]),
            TensorData::F32(vec![0.0; 8]),
            TensorData::Bf16(vec![0; 16]),
            TensorData::U8(vec![0; 32]),
        ]
        .into_iter()
        .map(|data| {
            changed.feature.data = data;
            changed.hash_identity().unwrap()
        })
        .collect();
        for (i, a) in identities.iter().enumerate() {
            for b in &identities[i + 1..] {
                assert_ne!(a, b);
            }
        }

        // A processor holding the feature's digest derives the same identity
        // without reading the feature again, and the digest is load-bearing.
        let digest = feature_digest(&item().feature.data);
        assert_eq!(item().identity_from_digest(&digest), Ok(original));
        assert_ne!(item().identity_from_digest(&[0; 32]), Ok(original));
    }

    #[test]
    fn metadata_exports_all_digest_bytes() {
        let first = item();
        let expected = first.hash_identity().unwrap();
        let mut entry = MmEncodedEntry {
            items: vec![first],
            token_ids: None,
            mrope: None,
        };
        let exported = |entry: &MmEncodedEntry| {
            let encoded = MmMeta::of(entry).unwrap().encode().unwrap();
            let decoded: serde_json::Value = rmp_serde::from_slice(&encoded).unwrap();
            decoded["items"][0]["identity"].clone()
        };
        assert_eq!(exported(&entry), serde_json::json!(expected));
        entry.resolve_identities().unwrap();
        assert_eq!(entry.items[0].identity, Some(expected));
        assert_eq!(exported(&entry), serde_json::json!(expected));
        // A resolved identity is read, not hashed again.
        entry.items[0].identity = Some([7; 32]);
        assert_eq!(exported(&entry), serde_json::json!([7u8; 32].as_slice()));
    }

    /// A descriptor identity is the one `identity_from_digest` gives the item
    /// with its feature in place, auxiliary tensors included. It resolves
    /// only on an item with no feature and no other identity; an item with no
    /// feature that supplies a plain identity still fails the debug check.
    #[test]
    fn descriptor_identity_matches_the_feature_it_describes() {
        let with_mask = || {
            let mut item = item();
            item.auxiliary_tensors.insert(
                "mask".into(),
                Tensor {
                    shape: vec![2],
                    data: TensorData::I64(vec![1, 0]),
                },
            );
            item
        };
        let full = with_mask();
        let digest = feature_digest(&full.feature.data);
        let expected = full.identity_from_digest(&digest).unwrap();
        let described = |feature: Vec<f32>| {
            let mut item = with_mask();
            item.feature = Tensor {
                shape: vec![feature.len()],
                data: TensorData::F32(feature),
            };
            item.set_descriptor_identity(FeatureDtype::F32, &[2, 2], 16, &digest)
                .unwrap();
            item
        };
        let resolve = |item| {
            let mut entry = MmEncodedEntry {
                items: vec![item],
                token_ids: None,
                mrope: None,
            };
            entry.resolve_identities().map(|()| entry.items[0].identity)
        };
        assert_eq!(resolve(described(Vec::new())), Ok(Some(expected)));
        assert!(resolve(described(vec![0.0])).is_err());

        if cfg!(debug_assertions) {
            let mut supplied = with_mask();
            supplied.feature = Tensor {
                shape: vec![0],
                data: TensorData::F32(Vec::new()),
            };
            supplied.identity = Some(expected);
            let unchecked =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| resolve(supplied)));
            assert!(
                unchecked.is_err(),
                "only a descriptor identity skips the check"
            );
        }
    }

    /// A processor-supplied identity is used as is, so a feature it already
    /// hashed is not hashed again; a wrong one fails loud in debug builds.
    #[test]
    fn resolve_keeps_a_supplied_identity() {
        let mut supplied = item();
        supplied.identity = Some(supplied.hash_identity().unwrap());
        let mut entry = MmEncodedEntry {
            items: vec![supplied, item()],
            token_ids: None,
            mrope: None,
        };
        entry.resolve_identities().unwrap();
        let expected = item().hash_identity().unwrap();
        assert_eq!(entry.items[0].identity, Some(expected));
        assert_eq!(entry.items[1].identity, Some(expected));

        if cfg!(debug_assertions) {
            entry.items[0].identity = Some([0; 32]);
            let stale = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                entry.resolve_identities()
            }));
            assert!(stale.is_err(), "a stale supplied identity must not pass");
        }
    }
}
