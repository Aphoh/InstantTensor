//! Safetensors metadata parsing.
//!
//! Reads the safetensors header to extract tensor names, dtypes, shapes, and offsets.

use crate::{DType, Error};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Raw tensor metadata as stored in the safetensors JSON header.
#[derive(Debug, Deserialize)]
pub(crate) struct RawTensorMeta {
    pub dtype: String,
    pub shape: Vec<i64>,
    pub data_offsets: [usize; 2],
}

/// Parsed metadata for a single tensor.
#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<i64>,
    /// Byte offset of the start of tensor data within the file (absolute, including header).
    pub file_offset_start: usize,
    /// Byte offset of the end of tensor data within the file (absolute, including header).
    pub file_offset_end: usize,
    /// Size of the tensor data in bytes.
    pub size_bytes: usize,
}

/// Result of parsing a safetensors file header.
#[derive(Debug)]
pub struct SafetensorsMetadata {
    /// File-level metadata (from the `__metadata__` key), if present.
    pub file_metadata: Option<BTreeMap<String, serde_json::Value>>,
    /// Tensor metadata, sorted by data offset in the file.
    pub tensors: Vec<TensorMeta>,
    /// Total header size in bytes (8-byte length prefix + JSON).
    pub header_size: usize,
}

/// Read the safetensors metadata from a file.
///
/// This reads only the header (typically a few KB), not the tensor data.
pub fn read_safetensors_metadata(path: &Path) -> Result<SafetensorsMetadata, Error> {
    let mut f = File::open(path).map_err(|e| Error::Io(e.to_string()))?;

    // Read 8-byte little-endian header size
    let mut size_buf = [0u8; 8];
    f.read_exact(&mut size_buf)
        .map_err(|e| Error::Io(e.to_string()))?;
    let metadata_size = u64::from_le_bytes(size_buf) as usize;

    // Read JSON metadata
    let mut json_buf = vec![0u8; metadata_size];
    f.read_exact(&mut json_buf)
        .map_err(|e| Error::Io(e.to_string()))?;

    let header_size = 8 + metadata_size;

    let mut raw: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&json_buf).map_err(|e| Error::MetadataParse(e.to_string()))?;

    // Extract __metadata__ if present
    let file_metadata = raw.remove("__metadata__").and_then(|v| {
        if let serde_json::Value::Object(map) = v {
            Some(map.into_iter().collect())
        } else {
            None
        }
    });

    // Parse tensor entries, sorted by offset
    let mut tensors: Vec<TensorMeta> = Vec::with_capacity(raw.len());
    for (name, value) in &raw {
        let meta: RawTensorMeta =
            serde_json::from_value(value.clone()).map_err(|e| Error::MetadataParse(e.to_string()))?;
        let dtype = DType::from_safetensors_str(&meta.dtype)?;
        let size_bytes = meta.data_offsets[1] - meta.data_offsets[0];
        tensors.push(TensorMeta {
            name: name.clone(),
            dtype,
            shape: meta.shape,
            file_offset_start: meta.data_offsets[0] + header_size,
            file_offset_end: meta.data_offsets[1] + header_size,
            size_bytes,
        });
    }

    // Sort by file offset (same order as Python implementation)
    tensors.sort_by_key(|t| t.file_offset_start);

    Ok(SafetensorsMetadata {
        file_metadata,
        tensors,
        header_size,
    })
}
