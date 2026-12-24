use std::fs;
use std::path::Path;
use std::process::Command;

fn main() {
    let pkg_version = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".to_owned());
    let git_dir = Path::new("../.git");
    if git_dir.exists() {
        let head_path = git_dir.join("HEAD");
        println!("cargo:rerun-if-changed={}", head_path.display());
        if let Ok(head) = fs::read_to_string(&head_path) {
            if let Some(rel_ref) = head.trim().strip_prefix("ref: ") {
                println!("cargo:rerun-if-changed={}", git_dir.join(rel_ref).display());
            }
        }
        let packed_refs = git_dir.join("packed-refs");
        if packed_refs.exists() {
            println!("cargo:rerun-if-changed={}", packed_refs.display());
        }
    }

    let git_sha = Command::new("git")
        .args(["rev-parse", "--short=8", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    match git_sha {
        Some(sha) => {
            println!("cargo:rustc-env=MEMENTO_GIT_COMMIT={sha}");
            println!("cargo:rustc-env=MEMENTO_BUILD_VERSION={pkg_version} ({sha})");
        }
        None => {
            println!("cargo:rustc-env=MEMENTO_GIT_COMMIT=unknown");
            println!("cargo:rustc-env=MEMENTO_BUILD_VERSION={pkg_version}");
        }
    }
}
