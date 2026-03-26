/*
 * InstantTensor C API Implementation
 *
 * This file provides extern "C" wrappers around the C++ InstantTensor library.
 * It re-uses the existing namespace-level functions from main.cpp by including
 * the same headers and linking against the same translation unit.
 *
 * Build: compile this alongside main.cpp (minus the PYBIND11_MODULE block)
 * into a shared library. See Makefile.capi for details.
 */

// We need the core C++ implementation but NOT the pybind11 module definition.
// The build system compiles main_core.cpp (main.cpp without PYBIND11_MODULE)
// and this file together into libinstanttensor.so.

#include "instant_tensor_c_api.h"

#include <cstring>
#include <string>
#include <vector>
#include <utility>
#include <stdexcept>

// Forward declarations of the instanttensor namespace functions.
// These are defined in main_core.cpp (the pybind11-free version of main.cpp).
namespace instanttensor {
    void init();
    int open(const std::vector<std::string>& filenames,
             int device_idx,
             size_t process_group,
             size_t buffer_size,
             size_t chunk_size,
             size_t num_threads,
             size_t io_depth,
             const std::vector<std::pair<size_t, size_t>>& tensor_offsets);
    void close(int loader_handle);
    void* get_tensor_ptr(int loader_handle, int tensor_index, size_t size);
    bool file_in_memory(const std::string& filename);
    void cleanup();
}

// Thread-local error message buffer
static thread_local std::string g_last_error;

static void set_error(const char* msg) {
    g_last_error = msg;
}

static void set_error(const std::string& msg) {
    g_last_error = msg;
}

static void clear_error() {
    g_last_error.clear();
}

extern "C" {

int instant_tensor_init(void) {
    clear_error();
    try {
        instanttensor::init();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown error in instant_tensor_init");
        return -1;
    }
}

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
    int *out_handle)
{
    clear_error();
    try {
        std::vector<std::string> files;
        files.reserve(num_files);
        for (size_t i = 0; i < num_files; i++) {
            files.emplace_back(filenames[i]);
        }

        std::vector<std::pair<size_t, size_t>> offsets;
        offsets.reserve(num_tensor_offsets);
        for (size_t i = 0; i < num_tensor_offsets; i++) {
            offsets.emplace_back(tensor_offset_file_indices[i], tensor_offset_values[i]);
        }

        int handle = instanttensor::open(
            files, device_idx, static_cast<size_t>(process_group),
            buffer_size, chunk_size, num_threads, io_depth, offsets);

        if (out_handle) {
            *out_handle = handle;
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown error in instant_tensor_open");
        return -1;
    }
}

int instant_tensor_get_tensor_ptr(
    int handle,
    int tensor_index,
    size_t size,
    void **out_ptr)
{
    clear_error();
    try {
        void* ptr = instanttensor::get_tensor_ptr(handle, tensor_index, size);
        if (out_ptr) {
            *out_ptr = ptr;
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown error in instant_tensor_get_tensor_ptr");
        return -1;
    }
}

int instant_tensor_close(int handle) {
    clear_error();
    try {
        instanttensor::close(handle);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown error in instant_tensor_close");
        return -1;
    }
}

int instant_tensor_file_in_memory(const char *filename) {
    clear_error();
    try {
        return instanttensor::file_in_memory(std::string(filename)) ? 1 : 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown error in instant_tensor_file_in_memory");
        return -1;
    }
}

void instant_tensor_cleanup(void) {
    // Best-effort cleanup, no error reporting
    try {
        instanttensor::cleanup();
    } catch (...) {
    }
}

const char *instant_tensor_get_last_error(void) {
    return g_last_error.c_str();
}

} // extern "C"
