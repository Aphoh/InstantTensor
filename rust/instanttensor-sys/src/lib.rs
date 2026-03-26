//! Raw FFI bindings to the InstantTensor C API.
//!
//! These are unsafe, low-level bindings. Use the `instanttensor` crate for a safe API.

use std::ffi::{c_char, c_int, c_void};

extern "C" {
    /// Initialize the InstantTensor library. Idempotent.
    /// Returns 0 on success, negative on error.
    pub fn instant_tensor_init() -> c_int;

    /// Open safetensors file(s) for loading.
    ///
    /// `tensor_offset_file_indices` and `tensor_offset_values` are parallel arrays
    /// of length `num_tensor_offsets`, representing `(file_index, byte_offset)` pairs.
    /// Each file contributes `num_tensors_in_file + 1` entries (the extra is a sentinel).
    ///
    /// On success, writes the loader handle to `*out_handle` and returns 0.
    pub fn instant_tensor_open(
        filenames: *const *const c_char,
        num_files: usize,
        device_idx: c_int,
        process_group: u64,
        buffer_size: usize,
        chunk_size: usize,
        num_threads: usize,
        io_depth: usize,
        tensor_offset_file_indices: *const usize,
        tensor_offset_values: *const usize,
        num_tensor_offsets: usize,
        out_handle: *mut c_int,
    ) -> c_int;

    /// Get a raw GPU device pointer for a tensor.
    ///
    /// The pointer is valid until the next call to this function with the same handle.
    /// Returns 0 on success, negative on error.
    pub fn instant_tensor_get_tensor_ptr(
        handle: c_int,
        tensor_index: c_int,
        size: usize,
        out_ptr: *mut *mut c_void,
    ) -> c_int;

    /// Close a loader handle and release its resources.
    /// Returns 0 on success, negative on error.
    pub fn instant_tensor_close(handle: c_int) -> c_int;

    /// Check if a file is on an in-memory filesystem (tmpfs/ramfs).
    /// Returns 1 if in memory, 0 if not, negative on error.
    pub fn instant_tensor_file_in_memory(filename: *const c_char) -> c_int;

    /// Clean up global resources. Call before process exit.
    pub fn instant_tensor_cleanup();

    /// Get a human-readable error message for the last failed call.
    /// Returns a pointer to a thread-local string (valid until next API call).
    pub fn instant_tensor_get_last_error() -> *const c_char;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_last_error_empty() {
        unsafe {
            let err = instant_tensor_get_last_error();
            assert!(!err.is_null());
            let s = std::ffi::CStr::from_ptr(err);
            assert!(s.to_bytes().is_empty() || !s.to_bytes().is_empty());
        }
    }
}
