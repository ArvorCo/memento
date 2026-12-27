//! libmemento — Core engine library for Memento.
//!
//! Provides semantic co-occurrence matrix, eigendecomposition, learning engine,
//! knowledge consolidation, storage/checkpointing, parsers, and chunking.

pub mod chunker;
#[cfg(feature = "code-memory")]
pub mod code_memory;
pub mod consolidation;
pub mod format;
pub mod freshness;
#[cfg(feature = "vault-search")]
pub mod lang_stem;
pub mod learning;
pub mod matrix;
#[cfg(feature = "vault-search")]
pub mod ops_memory;
pub mod parser;
#[cfg(feature = "vault-search")]
pub mod session_memory;
pub mod storage;
pub mod sync;
#[cfg(feature = "vault-search")]
pub mod vault_graph;
#[cfg(feature = "vault-search")]
pub mod vault_search;

// Re-export key types for convenience
pub use format::{MementoFile, SourceRecord, SourceType};
pub use matrix::SemanticMatrix;
pub use storage::{ManifestFile, ManifestStore, RuntimeLayout, SegmentDescriptor, SegmentKind};
