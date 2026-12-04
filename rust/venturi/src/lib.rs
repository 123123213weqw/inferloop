//! Venturi inference engine: a Rust host over the owned CUDA/C++ runtime.
//!
//! The host admits checkpoints, prepares small constants and assembles the
//! explicit native descriptors. Native code owns weight planes, buffers, state
//! and the generation loop. Unsupported options fail closed; nothing is
//! re-encoded, rerouted or silently cast.

pub mod codecs;
pub mod container;
pub mod cuda;
pub mod error;
pub mod json;
pub mod native;
pub mod nvtx;
pub mod qwen;
pub mod text;

pub use error::{Error, Result};

use std::path::{Path, PathBuf};

/// `Path.expanduser().absolute()` without resolving symlinks.
pub fn expand_user(path: &Path) -> PathBuf {
    let expanded: PathBuf = match path.to_str() {
        Some("~") => home(),
        Some(text) if text.starts_with("~/") => home().join(&text[2..]),
        _ => path.to_path_buf(),
    };
    if expanded.is_absolute() {
        return expanded;
    }
    match std::env::current_dir() {
        Ok(current) => current.join(expanded),
        Err(_) => expanded,
    }
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"))
}
