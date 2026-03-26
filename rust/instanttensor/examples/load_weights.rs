//! Example: Load model weights from safetensors files.
//!
//! This mirrors the sglang usage pattern from the InstantTensor Python integration.
//!
//! Usage:
//!   cargo run --example load_weights -- model-00001.safetensors model-00002.safetensors

use instanttensor::{SafeOpen, SafeOpenOptions};
use std::env;

fn main() -> Result<(), instanttensor::Error> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: load_weights <file1.safetensors> [file2.safetensors ...]");
        std::process::exit(1);
    }

    let file_refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();

    // Single-GPU loading (device 0), matching the sglang pattern:
    //
    //   with instanttensor.safe_open(
    //       hf_weights_files, framework="pt", device=device,
    //       process_group=process_group
    //   ) as f:
    //       for name, tensor in f.tensors():
    //           ...
    let loader = SafeOpen::new(&file_refs, 0, SafeOpenOptions::default())?;

    println!("Loading {} tensors...", loader.num_tensors());

    for result in loader {
        let tensor = result?;
        println!(
            "{}: dtype={:?} shape={:?} size={}B ptr={:?}",
            tensor.name, tensor.dtype, tensor.shape, tensor.size_bytes, tensor.device_ptr
        );
        // In a real application, you would copy this data to your tensor framework
        // using cudaMemcpy or similar. The pointer is only valid until the next
        // iteration.
    }

    // Cleanup is automatic via Drop, but can be called explicitly
    instanttensor::cleanup();

    Ok(())
}
