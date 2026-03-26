//! InstantTensor - High-performance safetensors loader for GPU.
//!
//! Rust bindings for the InstantTensor library, providing ultra-fast distributed
//! loading of safetensors model weights directly to GPU memory.
//!
//! # Usage
//!
//! ```no_run
//! use instanttensor::{SafeOpen, SafeOpenOptions};
//!
//! let files = vec!["model-00001.safetensors", "model-00002.safetensors"];
//!
//! // Basic single-GPU usage
//! let loader = SafeOpen::new(&files, 0, SafeOpenOptions::default())?;
//! for tensor in loader {
//!     let tensor = tensor?;
//!     println!("{}: {:?} {:?} (ptr={:?})",
//!         tensor.name, tensor.dtype, tensor.shape, tensor.device_ptr);
//!     // tensor.device_ptr is a raw GPU pointer - use with your CUDA framework
//!     // IMPORTANT: pointer is only valid until the next iteration!
//! }
//! # Ok::<(), instanttensor::Error>(())
//! ```
//!
//! # Distributed Usage
//!
//! For multi-GPU loading via NCCL, pass the raw `ncclComm_t` pointer:
//!
//! ```no_run
//! use instanttensor::{SafeOpen, SafeOpenOptions};
//!
//! let nccl_comm: u64 = 0; // Your ncclComm_t cast to u64
//! let opts = SafeOpenOptions {
//!     process_group: nccl_comm,
//!     ..Default::default()
//! };
//! let loader = SafeOpen::new(&["model.safetensors"], 0, opts)?;
//! # Ok::<(), instanttensor::Error>(())
//! ```

pub mod safetensors;

use safetensors::{read_safetensors_metadata, TensorMeta};
use std::collections::BTreeMap;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::Once;

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

/// Errors that can occur when using InstantTensor.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(String),

    #[error("metadata parse error: {0}")]
    MetadataParse(String),

    #[error("unsupported dtype: {0}")]
    UnsupportedDtype(String),

    #[error("InstantTensor C API error: {0}")]
    Native(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

// ---------------------------------------------------------------------------
// DType
// ---------------------------------------------------------------------------

/// Tensor data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
    Complex64,
    Float8E4M3,
    Float8E5M2,
    Float8E4M3FNUZ,
    Float8E5M2FNUZ,
    Float8E8M0FNU,
}

impl DType {
    /// Parse a safetensors dtype string (e.g., "F32", "BF16") into a DType.
    pub fn from_safetensors_str(s: &str) -> Result<Self, Error> {
        match s {
            "F64" => Ok(DType::F64),
            "F32" => Ok(DType::F32),
            "F16" => Ok(DType::F16),
            "BF16" => Ok(DType::BF16),
            "I64" => Ok(DType::I64),
            "I32" => Ok(DType::I32),
            "I16" => Ok(DType::I16),
            "I8" => Ok(DType::I8),
            "U64" => Ok(DType::U64),
            "U32" => Ok(DType::U32),
            "U16" => Ok(DType::U16),
            "U8" => Ok(DType::U8),
            "BOOL" => Ok(DType::Bool),
            "C64" => Ok(DType::Complex64),
            "F8_E4M3" => Ok(DType::Float8E4M3),
            "F8_E5M2" => Ok(DType::Float8E5M2),
            "F8_E4M3FNUZ" => Ok(DType::Float8E4M3FNUZ),
            "F8_E5M2FNUZ" => Ok(DType::Float8E5M2FNUZ),
            "F8_E8M0" => Ok(DType::Float8E8M0FNU),
            _ => Err(Error::UnsupportedDtype(s.to_string())),
        }
    }

    /// Size of a single element in bytes.
    pub fn element_size(&self) -> usize {
        match self {
            DType::Bool | DType::I8 | DType::U8 => 1,
            DType::Float8E4M3
            | DType::Float8E5M2
            | DType::Float8E4M3FNUZ
            | DType::Float8E5M2FNUZ
            | DType::Float8E8M0FNU => 1,
            DType::F16 | DType::BF16 | DType::I16 | DType::U16 => 2,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F64 | DType::I64 | DType::U64 | DType::Complex64 => 8,
        }
    }
}

// ---------------------------------------------------------------------------
// TensorView
// ---------------------------------------------------------------------------

/// A view of a tensor loaded onto a GPU device.
///
/// **Important**: The `device_ptr` points into an internal buffer that is recycled
/// during iteration. You must copy the data (e.g., via `cudaMemcpy`) if you need
/// it to persist beyond the next call to [`SafeOpen::next`].
#[derive(Debug)]
pub struct TensorView {
    /// Tensor name (e.g., "model.layers.0.self_attn.q_proj.weight").
    pub name: String,
    /// Raw GPU device pointer to the tensor data.
    pub device_ptr: *mut c_void,
    /// Shape of the tensor.
    pub shape: Vec<i64>,
    /// Data type.
    pub dtype: DType,
    /// CUDA device ID the tensor resides on.
    pub device_id: i32,
    /// Size of the tensor data in bytes.
    pub size_bytes: usize,
}

// TensorView holds a raw GPU pointer that is not accessed from Rust threads directly.
// The pointer is only valid for the duration documented in the API, and is managed by
// the C++ library. It is safe to send the metadata across threads.
unsafe impl Send for TensorView {}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Configuration options for [`SafeOpen`].
#[derive(Debug, Clone)]
pub struct SafeOpenOptions {
    /// Raw `ncclComm_t` pointer cast to `u64`, or 0 for single-GPU mode.
    pub process_group: u64,
    /// GPU buffer size in bytes. `None` for auto-tuning.
    pub buffer_size: Option<usize>,
    /// I/O chunk size in bytes. `None` for auto-tuning.
    pub chunk_size: Option<usize>,
    /// Number of I/O worker threads. `None` for auto-tuning.
    pub concurrency: Option<usize>,
}

impl Default for SafeOpenOptions {
    fn default() -> Self {
        Self {
            process_group: 0,
            buffer_size: None,
            chunk_size: None,
            concurrency: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Global initialization
// ---------------------------------------------------------------------------

static INIT: Once = Once::new();
static mut INIT_RESULT: i32 = 0;

/// Initialize the InstantTensor library.
///
/// Called automatically by [`SafeOpen::new`], but can be called explicitly
/// to control initialization timing.
pub fn init() -> Result<(), Error> {
    INIT.call_once(|| {
        let ret = unsafe { instanttensor_sys::instant_tensor_init() };
        unsafe {
            INIT_RESULT = ret;
        }
    });
    unsafe {
        if INIT_RESULT != 0 {
            return Err(get_last_error());
        }
    }
    Ok(())
}

/// Check if a file resides on an in-memory filesystem (tmpfs/ramfs).
pub fn file_in_memory(path: &Path) -> Result<bool, Error> {
    let c_path = path_to_cstring(path)?;
    let ret = unsafe { instanttensor_sys::instant_tensor_file_in_memory(c_path.as_ptr()) };
    match ret {
        1 => Ok(true),
        0 => Ok(false),
        _ => Err(get_last_error()),
    }
}

/// Clean up global resources. Call before process exit if needed.
pub fn cleanup() {
    unsafe {
        instanttensor_sys::instant_tensor_cleanup();
    }
}

// ---------------------------------------------------------------------------
// SafeOpen
// ---------------------------------------------------------------------------

/// High-performance safetensors loader.
///
/// Opens one or more safetensors files and provides an iterator over tensors
/// loaded directly to GPU memory. Mirrors the Python `safe_open` context manager.
///
/// # Example
///
/// ```no_run
/// use instanttensor::{SafeOpen, SafeOpenOptions};
///
/// let loader = SafeOpen::new(
///     &["model.safetensors"],
///     0,  // CUDA device 0
///     SafeOpenOptions::default(),
/// )?;
///
/// for result in loader {
///     let tensor = result?;
///     println!("{}: {:?} {:?}", tensor.name, tensor.dtype, tensor.shape);
///     // tensor.device_ptr is the raw GPU pointer
/// }
/// # Ok::<(), instanttensor::Error>(())
/// ```
pub struct SafeOpen {
    handle: i32,
    device_id: i32,
    tensor_metas: Vec<TensorMeta>,
    tensor_index: usize,
    file_metadata: Option<BTreeMap<String, serde_json::Value>>,
    closed: bool,
}

impl SafeOpen {
    /// Open safetensors file(s) for loading.
    ///
    /// # Arguments
    ///
    /// * `filenames` - Paths to safetensors files. Providing all files at once
    ///   gives better performance than opening them separately.
    /// * `device_id` - CUDA device index to load tensors onto.
    /// * `opts` - Configuration options (buffer size, chunk size, etc.).
    pub fn new(
        filenames: &[impl AsRef<Path>],
        device_id: i32,
        opts: SafeOpenOptions,
    ) -> Result<Self, Error> {
        if filenames.is_empty() {
            return Err(Error::InvalidArgument("no files provided".into()));
        }

        init()?;

        // Sort filenames (matching Python behavior)
        let mut paths: Vec<PathBuf> = filenames.iter().map(|f| f.as_ref().to_path_buf()).collect();
        paths.sort();

        // Detect if files are in memory to tune defaults
        let all_in_memory = paths
            .iter()
            .all(|p| file_in_memory(p).unwrap_or(false));

        // Auto-tune parameters (matching Python defaults)
        let num_cpus = num_cpus_online();
        let world_size = if opts.process_group != 0 {
            // We don't know world_size without calling NCCL. Use 1 as default
            // for parameter tuning; the C API will query NCCL internally.
            1usize
        } else {
            1
        };

        let chunk_size = opts.chunk_size.unwrap_or(if all_in_memory {
            2 * 1024 * 1024
        } else {
            4 * 1024 * 1024
        });

        let concurrency = opts.concurrency.unwrap_or_else(|| {
            if all_in_memory {
                (num_cpus.min(32) / world_size).max(1)
            } else {
                // Use cufile defaults (64) or aio defaults (32) depending on env.
                // We can't easily check INSTANTTENSOR_USE_CUFILE here, so use
                // a reasonable middle ground. The C++ backend will adapt.
                (32 / world_size).max(1)
            }
        });

        let io_depth = if all_in_memory { 3 } else { 3 };

        // Read metadata from all files
        let mut all_tensor_metas: Vec<TensorMeta> = Vec::new();
        let mut tensor_offset_file_indices: Vec<usize> = Vec::new();
        let mut tensor_offset_values: Vec<usize> = Vec::new();
        let mut file_metadata: Option<BTreeMap<String, serde_json::Value>> = None;

        for (file_idx, path) in paths.iter().enumerate() {
            let meta = read_safetensors_metadata(path)?;

            if meta.file_metadata.is_some() {
                file_metadata = meta.file_metadata;
            }

            // Build tensor_offsets: for each tensor, (file_index, data_start),
            // plus one sentinel (file_index, data_end_of_last_tensor)
            for t in &meta.tensors {
                tensor_offset_file_indices.push(file_idx);
                tensor_offset_values.push(t.file_offset_start);
            }
            // Sentinel: end offset of last tensor
            if let Some(last) = meta.tensors.last() {
                tensor_offset_file_indices.push(file_idx);
                tensor_offset_values.push(last.file_offset_end);
            }

            all_tensor_metas.extend(meta.tensors);
        }

        // Compute buffer size
        let tensor_sizes: Vec<usize> = all_tensor_metas.iter().map(|t| t.size_bytes).collect();
        let buffer_size = opts
            .buffer_size
            .unwrap_or_else(|| compute_recommended_buffer_size(&tensor_sizes, 0.9));

        // Convert filenames to C strings
        let c_filenames: Vec<CString> = paths
            .iter()
            .map(|p| path_to_cstring(p))
            .collect::<Result<_, _>>()?;
        let c_filename_ptrs: Vec<*const c_char> =
            c_filenames.iter().map(|s| s.as_ptr()).collect();

        // Call C API to open
        let mut handle: i32 = -1;
        let ret = unsafe {
            instanttensor_sys::instant_tensor_open(
                c_filename_ptrs.as_ptr(),
                paths.len(),
                device_id,
                opts.process_group,
                buffer_size,
                chunk_size,
                concurrency,
                io_depth,
                tensor_offset_file_indices.as_ptr(),
                tensor_offset_values.as_ptr(),
                tensor_offset_file_indices.len(),
                &mut handle,
            )
        };
        if ret != 0 {
            return Err(get_last_error());
        }

        Ok(Self {
            handle,
            device_id,
            tensor_metas: all_tensor_metas,
            tensor_index: 0,
            file_metadata,
            closed: false,
        })
    }

    /// Get the names of all tensors, ordered by file offset.
    pub fn keys(&self) -> Vec<&str> {
        self.tensor_metas.iter().map(|t| t.name.as_str()).collect()
    }

    /// Get file-level metadata, if present.
    pub fn metadata(&self) -> Option<&BTreeMap<String, serde_json::Value>> {
        self.file_metadata.as_ref()
    }

    /// Get the metadata (dtype, shape) of a specific tensor by name.
    pub fn get_tensor_metadata(&self, name: &str) -> Option<(DType, &[i64])> {
        self.tensor_metas
            .iter()
            .find(|t| t.name == name)
            .map(|t| (t.dtype, t.shape.as_slice()))
    }

    /// Total number of tensors across all files.
    pub fn num_tensors(&self) -> usize {
        self.tensor_metas.len()
    }

    /// Close the loader, releasing GPU resources.
    ///
    /// Called automatically on drop, but can be called explicitly to handle errors.
    pub fn close(&mut self) -> Result<(), Error> {
        if !self.closed {
            self.closed = true;
            let ret = unsafe { instanttensor_sys::instant_tensor_close(self.handle) };
            if ret != 0 {
                return Err(get_last_error());
            }
        }
        Ok(())
    }
}

impl Iterator for SafeOpen {
    type Item = Result<TensorView, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.tensor_index >= self.tensor_metas.len() {
            return None;
        }

        let meta = &self.tensor_metas[self.tensor_index];
        let mut ptr: *mut c_void = std::ptr::null_mut();

        let ret = unsafe {
            instanttensor_sys::instant_tensor_get_tensor_ptr(
                self.handle,
                self.tensor_index as i32,
                meta.size_bytes,
                &mut ptr,
            )
        };

        if ret != 0 {
            return Some(Err(get_last_error()));
        }

        let view = TensorView {
            name: meta.name.clone(),
            device_ptr: ptr,
            shape: meta.shape.clone(),
            dtype: meta.dtype,
            device_id: self.device_id,
            size_bytes: meta.size_bytes,
        };

        self.tensor_index += 1;
        Some(Ok(view))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.tensor_metas.len() - self.tensor_index;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for SafeOpen {}

impl Drop for SafeOpen {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Compute the recommended GPU buffer size for the given tensor sizes.
///
/// This matches the Python `compute_recommended_buffer_size` logic.
pub fn compute_recommended_buffer_size(tensor_sizes: &[usize], overlap_factor: f64) -> usize {
    if tensor_sizes.is_empty() {
        return 4096;
    }

    let max_tensor_size = *tensor_sizes.iter().max().unwrap();

    // Map: buffer_size -> total overlapped tensor bytes
    let mut overlapped: BTreeMap<usize, usize> = BTreeMap::new();
    *overlapped.entry(tensor_sizes[0]).or_insert(0) += tensor_sizes[0];

    for i in 0..tensor_sizes.len() - 1 {
        let tensor_size = tensor_sizes[i + 1];
        let expected_buffer = tensor_sizes[i] + 2 * tensor_sizes[i + 1];
        *overlapped.entry(expected_buffer).or_insert(0) += tensor_size;
    }

    let total: usize = overlapped.values().sum();
    let mut cumulative = 0usize;

    for (&buffer_size, &overlapped_size) in &overlapped {
        cumulative += overlapped_size;
        if cumulative as f64 >= total as f64 * overlap_factor {
            return buffer_size.max(max_tensor_size);
        }
    }

    // Should not reach here, but return a safe default
    max_tensor_size
}

fn path_to_cstring(path: &Path) -> Result<CString, Error> {
    let s = path.to_str().ok_or_else(|| {
        Error::InvalidArgument(format!("path contains invalid UTF-8: {}", path.display()))
    })?;
    CString::new(s)
        .map_err(|_| Error::InvalidArgument(format!("path contains null byte: {}", path.display())))
}

fn get_last_error() -> Error {
    unsafe {
        let ptr = instanttensor_sys::instant_tensor_get_last_error();
        if ptr.is_null() {
            return Error::Native("unknown error (null error message)".into());
        }
        let msg = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        if msg.is_empty() {
            Error::Native("unknown error".into())
        } else {
            Error::Native(msg)
        }
    }
}

fn num_cpus_online() -> usize {
    // Use libc sysconf if available, fallback to 8
    #[cfg(unix)]
    {
        let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
        if n > 0 {
            return n as usize;
        }
    }
    8
}
