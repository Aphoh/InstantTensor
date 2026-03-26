/*
 * InstantTensor C API
 *
 * Pure C interface for the InstantTensor library, suitable for FFI bindings
 * from Rust, Go, or any language with C FFI support.
 *
 * Thread safety: All functions must be called from a single thread (the library
 * uses internal threading but the API surface is not thread-safe).
 *
 * Error handling: Functions that can fail return an int status code (0 = success,
 * negative = error). Use instant_tensor_get_last_error() to retrieve a
 * human-readable error message after a failure.
 */

#ifndef INSTANT_TENSOR_C_API_H
#define INSTANT_TENSOR_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Initialize the InstantTensor library.
 *
 * This initializes the cuFile driver (if INSTANTTENSOR_USE_CUFILE=1) and the
 * internal LoaderManager. It is safe to call multiple times (idempotent).
 *
 * Returns 0 on success, negative on error.
 */
int instant_tensor_init(void);

/**
 * Open safetensors file(s) for loading.
 *
 * @param filenames           Array of null-terminated file path strings.
 * @param num_files           Number of files in the filenames array.
 * @param device_idx          CUDA device index to load tensors onto.
 * @param process_group       Raw ncclComm_t pointer cast to uint64_t, or 0 for
 *                            single-GPU mode.
 * @param buffer_size         GPU buffer size in bytes.
 * @param chunk_size          I/O chunk size in bytes.
 * @param num_threads         Number of I/O worker threads.
 * @param io_depth            I/O pipeline depth.
 * @param tensor_offset_file_indices  Array of file indices for each tensor offset
 *                                    entry (parallel with tensor_offset_values).
 * @param tensor_offset_values        Array of byte offsets for each tensor offset
 *                                    entry (parallel with tensor_offset_file_indices).
 * @param num_tensor_offsets  Length of the tensor_offset arrays. This is
 *                            num_tensors + num_files (one sentinel per file).
 * @param out_handle          Output: loader handle for subsequent calls.
 *
 * Returns 0 on success, negative on error.
 */
int instant_tensor_open(
    const char *const *filenames,
    size_t num_files,
    int device_idx,
    uint64_t process_group,
    size_t buffer_size,
    size_t chunk_size,
    size_t num_threads,
    size_t io_depth,
    const size_t *tensor_offset_file_indices,
    const size_t *tensor_offset_values,
    size_t num_tensor_offsets,
    int *out_handle);

/**
 * Get a raw GPU device pointer to the next tensor's data.
 *
 * The returned pointer points into an internal GPU buffer that is recycled.
 * The pointer is only valid until the next call to instant_tensor_get_tensor_ptr
 * with the same handle.
 *
 * @param handle        Loader handle from instant_tensor_open.
 * @param tensor_index  Zero-based tensor index (must be called sequentially).
 * @param size          Tensor size in bytes.
 * @param out_ptr       Output: GPU device pointer.
 *
 * Returns 0 on success, negative on error.
 */
int instant_tensor_get_tensor_ptr(
    int handle,
    int tensor_index,
    size_t size,
    void **out_ptr);

/**
 * Close a loader handle and release associated resources.
 *
 * @param handle  Loader handle from instant_tensor_open.
 *
 * Returns 0 on success, negative on error.
 */
int instant_tensor_close(int handle);

/**
 * Check if a file resides on an in-memory filesystem (tmpfs/ramfs).
 *
 * @param filename  Null-terminated file path.
 *
 * Returns 1 if in memory, 0 if not, negative on error.
 */
int instant_tensor_file_in_memory(const char *filename);

/**
 * Clean up global resources (CUDA contexts, cuFile driver, etc.).
 *
 * Should be called before process exit to avoid CUDA cleanup errors.
 */
void instant_tensor_cleanup(void);

/**
 * Get the last error message.
 *
 * Returns a pointer to a thread-local static string describing the last error.
 * The pointer is valid until the next call to any instant_tensor_* function
 * from the same thread. Returns an empty string if no error has occurred.
 */
const char *instant_tensor_get_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* INSTANT_TENSOR_C_API_H */
