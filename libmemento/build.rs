//! Build script for `libmemento`.
//!
//! On macOS, static `ort-sys` CoreML objects reference `___isPlatformVersionAtLeast`, which
//! lives in `libclang_rt.osx.a`. Under release LTO Rust may omit that runtime archive unless
//! linked explicitly. Locating it via `clang --print-file-name=libclang_rt.osx.a` keeps
//! `cargo build --release` working out of the box with zero machine-specific paths.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    #[cfg(target_os = "macos")]
    link_macos_clang_rt();
}

#[cfg(target_os = "macos")]
fn link_macos_clang_rt() {
    use std::path::Path;
    use std::process::Command;

    let output = Command::new("clang")
        .arg("--print-file-name=libclang_rt.osx.a")
        .output()
        .ok();
    let Some(output) = output.filter(|o| o.status.success()) else {
        return;
    };
    let path_str = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let path = Path::new(&path_str);
    if path.is_file() {
        if let Some(dir) = path.parent() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
    }
}
