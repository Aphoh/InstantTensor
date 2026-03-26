use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let root_dir = PathBuf::from(&manifest_dir)
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    let build_dir = root_dir.join("build").join("capi");

    // Check for pre-built library or build it
    let lib_path = if let Ok(dir) = env::var("INSTANTTENSOR_LIB_DIR") {
        PathBuf::from(dir)
    } else if build_dir.join("libinstanttensor.so").exists() {
        // Already built
        build_dir.clone()
    } else {
        // Build libinstanttensor.so using the Makefile
        let csrc_dir = root_dir.join("csrc");
        eprintln!("Building libinstanttensor.so from {}", csrc_dir.display());

        let status = Command::new("make")
            .arg("-C")
            .arg(&csrc_dir)
            .status()
            .expect(
                "Failed to run make. Ensure build dependencies (g++, libaio-dev) are installed.\n\
                 Alternatively, pre-build with `make -C csrc` and set INSTANTTENSOR_LIB_DIR.",
            );

        if !status.success() {
            panic!(
                "Failed to build libinstanttensor.so. \
                 You may need to initialize git submodules: `git submodule update --init --recursive`"
            );
        }

        build_dir.clone()
    };

    println!("cargo:rustc-link-search=native={}", lib_path.display());
    println!("cargo:rustc-link-lib=dylib=instanttensor");

    // Re-run if C++ sources change
    println!(
        "cargo:rerun-if-changed={}",
        root_dir.join("csrc/main.cpp").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        root_dir.join("csrc/instant_tensor_c_api.cpp").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        root_dir.join("csrc/instant_tensor_c_api.h").display()
    );
    println!("cargo:rerun-if-env-changed=INSTANTTENSOR_LIB_DIR");

    // Set rpath so the .so can be found at runtime
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_path.display());
}
