//! Local multilingual semantic embeddings + incremental vector store for hybrid code search.
//!
//! Powered by `fastembed` (ONNX Runtime, pure Rust, zero Python/cloud dependencies).
//! Default model: `intfloat/multilingual-e5-base` (768-dim, 100 languages, asymmetric
//! `query: ` / `passage: ` retrieval).
//!
//! Environment controls:
//! - `MEMENTO_EMBED_DISABLE=1`: disable dense embeddings (pure BM25 mode for ablation/low-RAM)
//! - `MEMENTO_EMBED_MODEL`: override model (`multilingual-e5-base` | `multilingual-e5-small` | `paraphrase-ml-minilm-q`)

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};
use fastembed::{AutoDevicePolicy, EmbeddingModel, TextEmbedding, TextInitOptions};
use serde::{Deserialize, Serialize};

const VECTOR_STORE_FILENAME: &str = "vectors.bin";
const VECTOR_STORE_VERSION: u32 = 2;

/// Pluggable semantic embedder trait so production uses local ONNX (`FastEmbedBackend`)
/// while unit tests can inject a fast deterministic offline embedder.
pub trait SemanticEmbedder: Send + Sync {
    fn model_id(&self) -> &str;
    fn is_enabled(&self) -> bool;
    fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>>;
    fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>>;
}

#[derive(Debug, Clone, Copy)]
enum ConfiguredModel {
    MultilingualE5Small,
    MultilingualE5Base,
    ParaphraseMlMiniLmQ,
}

impl ConfiguredModel {
    fn from_env() -> Self {
        match std::env::var("MEMENTO_EMBED_MODEL")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "multilingual-e5-small" | "e5-small" => Self::MultilingualE5Small,
            "paraphrase-ml-minilm-q" | "minilm-q" | "paraphrase" => Self::ParaphraseMlMiniLmQ,
            _ => Self::MultilingualE5Base,
        }
    }

    fn model_id(self) -> &'static str {
        match self {
            Self::MultilingualE5Small => "multilingual-e5-small-v1",
            Self::MultilingualE5Base => "multilingual-e5-base-v1",
            Self::ParaphraseMlMiniLmQ => "paraphrase-ml-minilm-q-v1",
        }
    }

    fn fastembed_model(self) -> EmbeddingModel {
        match self {
            Self::MultilingualE5Small => EmbeddingModel::MultilingualE5Small,
            Self::MultilingualE5Base => EmbeddingModel::MultilingualE5Base,
            Self::ParaphraseMlMiniLmQ => EmbeddingModel::ParaphraseMLMiniLML12V2Q,
        }
    }

    fn uses_e5_prefixes(self) -> bool {
        matches!(self, Self::MultilingualE5Small | Self::MultilingualE5Base)
    }
}

/// Lazy-loaded local ONNX multilingual embedder backed by `fastembed`.
pub struct FastEmbedBackend {
    cache_dir: PathBuf,
    configured: ConfiguredModel,
    disabled: bool,
    model: Mutex<Option<TextEmbedding>>,
}

impl FastEmbedBackend {
    pub fn new(cache_dir: PathBuf) -> Self {
        let disabled = is_embed_disabled_env();
        Self {
            cache_dir,
            configured: ConfiguredModel::from_env(),
            disabled,
            model: Mutex::new(None),
        }
    }

    fn ensure_loaded<'a>(
        &'a self,
        guard: &'a mut Option<TextEmbedding>,
    ) -> Result<&'a mut TextEmbedding> {
        if guard.is_none() {
            fs::create_dir_all(&self.cache_dir).with_context(|| {
                format!("create fastembed cache dir {}", self.cache_dir.display())
            })?;
            let intra_threads = std::thread::available_parallelism()
                .map(|n| n.get().clamp(2, 6))
                .unwrap_or(4);
            // Force CPU execution provider so macOS CoreML does not compile & cache
            // hundreds of dynamic-shape ANE graphs (which leaks tens of GB of RAM).
            let opts = TextInitOptions::new(self.configured.fastembed_model())
                .with_cache_dir(self.cache_dir.clone())
                .with_show_download_progress(false)
                .with_auto_device(AutoDevicePolicy::PreferCPU)
                .with_max_length(192)
                .with_intra_threads(intra_threads);
            let loaded = TextEmbedding::try_new(opts).with_context(|| {
                format!("load local embedding model {}", self.configured.model_id())
            })?;
            *guard = Some(loaded);
        }
        Ok(guard.as_mut().expect("model just loaded"))
    }
}

impl SemanticEmbedder for FastEmbedBackend {
    fn model_id(&self) -> &str {
        self.configured.model_id()
    }

    fn is_enabled(&self) -> bool {
        !self.disabled && !is_embed_disabled_env()
    }

    fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>> {
        if !self.is_enabled() || query.trim().is_empty() {
            return Ok(None);
        }
        let prefixed = if self.configured.uses_e5_prefixes() {
            format!("query: {}", truncate_chars(query.trim(), 512))
        } else {
            truncate_chars(query.trim(), 512).to_owned()
        };
        let mut guard = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder lock poisoned"))?;
        let model = self.ensure_loaded(&mut guard)?;
        let mut out = model.embed([prefixed], Some(1))?;
        let Some(mut vec) = out.pop() else {
            return Ok(None);
        };
        l2_normalize(&mut vec);
        Ok(Some(vec))
    }

    fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
        if !self.is_enabled() || passages.is_empty() {
            return Ok(Vec::new());
        }
        let inputs: Vec<String> = passages
            .iter()
            .map(|p| {
                let body = truncate_chars(p.trim(), 720);
                if self.configured.uses_e5_prefixes() {
                    format!("passage: {body}")
                } else {
                    body.to_owned()
                }
            })
            .collect();
        // Sort by byte length before micro-batching so short symbols are not padded
        // to the length of the longest function in the batch.
        let mut order: Vec<usize> = (0..inputs.len()).collect();
        order.sort_unstable_by_key(|&i| inputs[i].len());

        let mut guard = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder lock poisoned"))?;
        let model = self.ensure_loaded(&mut guard)?;
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); inputs.len()];
        for chunk in order.chunks(16) {
            let batch: Vec<&str> = chunk.iter().map(|&i| inputs[i].as_str()).collect();
            let mut vecs = model.embed(batch, Some(16))?;
            for (&orig_idx, mut v) in chunk.iter().zip(vecs.drain(..)) {
                l2_normalize(&mut v);
                out[orig_idx] = v;
            }
        }
        Ok(out)
    }
}

/// No-op embedder for pure BM25 ablation mode (`MEMENTO_EMBED_DISABLE=1`) or offline tests.
pub struct DisabledEmbedder;

impl SemanticEmbedder for DisabledEmbedder {
    fn model_id(&self) -> &str {
        "disabled"
    }

    fn is_enabled(&self) -> bool {
        false
    }

    fn embed_query(&self, _query: &str) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    fn embed_passages(&self, _passages: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(Vec::new())
    }
}

pub fn default_embedder(code_dir: &Path) -> Arc<dyn SemanticEmbedder> {
    if is_embed_disabled_env() {
        return Arc::new(DisabledEmbedder);
    }
    let cache_dir = resolve_model_cache_dir(code_dir);
    let model_key = format!(
        "{}::{}",
        ConfiguredModel::from_env().model_id(),
        cache_dir.display()
    );
    static SHARED_EMBEDDERS: OnceLock<Mutex<HashMap<String, Arc<FastEmbedBackend>>>> =
        OnceLock::new();
    let registry = SHARED_EMBEDDERS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = registry.lock() {
        return guard
            .entry(model_key)
            .or_insert_with(|| Arc::new(FastEmbedBackend::new(cache_dir)))
            .clone();
    }
    Arc::new(FastEmbedBackend::new(cache_dir))
}

/// Choose a shared local cache directory for ONNX models:
/// - Honors `MEMENTO_MODELS_DIR` if explicitly set.
/// - Otherwise uses `$MEMENTO_DATA_DIR/models/fastembed` (or `~/.memento/models/fastembed` when
///   `code_dir` is an ephemeral temp directory in tests, avoiding redundant 450 MB downloads).
fn resolve_model_cache_dir(code_dir: &Path) -> PathBuf {
    if let Ok(custom) = std::env::var("MEMENTO_MODELS_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let tmp = std::env::temp_dir();
    if code_dir.starts_with(&tmp)
        || code_dir.starts_with("/var/folders")
        || code_dir.starts_with("/private/var/folders")
    {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return PathBuf::from(home)
                .join(".memento")
                .join("models")
                .join("fastembed");
        }
    }
    code_dir
        .parent()
        .unwrap_or(code_dir)
        .join("models")
        .join("fastembed")
}

pub fn is_embed_disabled_env() -> bool {
    matches!(
        std::env::var("MEMENTO_EMBED_DISABLE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes"
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorEntry {
    pub id: String,
    pub file_key: String,
    pub repo_ci: String,
    pub kind: String,
    pub is_test: bool,
    pub vector: Vec<f32>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistedVectorStore {
    version: u32,
    model_id: String,
    dim: usize,
    entries: Vec<VectorEntry>,
}

/// Compact incremental exact-cosine vector store persisted alongside Tantivy in `vectors.bin`.
#[derive(Debug, Default)]
pub struct VectorStore {
    model_id: String,
    dim: usize,
    entries: Vec<VectorEntry>,
}

impl VectorStore {
    pub fn load(code_dir: &Path, expected_model_id: &str) -> Self {
        let path = code_dir.join(VECTOR_STORE_FILENAME);
        let Ok(bytes) = fs::read(&path) else {
            return Self {
                model_id: expected_model_id.to_owned(),
                dim: 0,
                entries: Vec::new(),
            };
        };
        let Ok(persisted) = bincode::deserialize::<PersistedVectorStore>(&bytes) else {
            return Self {
                model_id: expected_model_id.to_owned(),
                dim: 0,
                entries: Vec::new(),
            };
        };
        if persisted.version != VECTOR_STORE_VERSION || persisted.model_id != expected_model_id {
            return Self {
                model_id: expected_model_id.to_owned(),
                dim: 0,
                entries: Vec::new(),
            };
        }
        Self {
            model_id: persisted.model_id,
            dim: persisted.dim,
            entries: persisted.entries,
        }
    }

    pub fn save(&self, code_dir: &Path) -> Result<()> {
        let path = code_dir.join(VECTOR_STORE_FILENAME);
        let tmp = code_dir.join(format!("{VECTOR_STORE_FILENAME}.tmp"));
        let persisted = PersistedVectorStore {
            version: VECTOR_STORE_VERSION,
            model_id: self.model_id.clone(),
            dim: self.dim,
            entries: self.entries.clone(),
        };
        let bytes = bincode::serialize(&persisted).context("serialize code vectors")?;
        fs::write(&tmp, bytes).context("write temporary vector store")?;
        fs::rename(&tmp, &path).context("replace vector store atomically")?;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.dim = 0;
    }

    pub fn delete_file_keys(&mut self, keys: &HashSet<String>) {
        if keys.is_empty() || self.entries.is_empty() {
            return;
        }
        self.entries.retain(|e| !keys.contains(&e.file_key));
    }

    pub fn delete_repo(&mut self, repo_ci: &str) {
        self.entries.retain(|e| e.repo_ci != repo_ci);
    }

    pub fn upsert_entries(&mut self, mut new_entries: Vec<VectorEntry>) {
        if let Some(first) = new_entries.first() {
            if self.dim == 0 {
                self.dim = first.vector.len();
            }
        }
        self.entries.append(&mut new_entries);
    }

    pub fn has_repo_vectors(&self, repo_ci: &str) -> bool {
        self.entries.iter().any(|e| e.repo_ci == repo_ci)
    }

    /// Exact cosine similarity scan (L2-normalized dot product).
    /// Scans 20,000 × 384-dim f32 vectors in ~3 ms on Apple Silicon with 100% exact recall.
    pub fn search(
        &self,
        query_vec: &[f32],
        repo_ci: Option<&str>,
        kind_ci: Option<&str>,
        include_tests: bool,
        include_docs: bool,
        top_k: usize,
    ) -> Vec<(String, f32)> {
        if query_vec.is_empty() || self.entries.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let mut scored: Vec<(&str, f32)> = Vec::new();
        for e in &self.entries {
            if e.vector.len() != query_vec.len() {
                continue;
            }
            if let Some(r) = repo_ci {
                if e.repo_ci != r {
                    continue;
                }
            }
            if let Some(k) = kind_ci {
                if e.kind != k {
                    continue;
                }
            }
            if !include_tests && e.is_test {
                continue;
            }
            if !include_docs && e.kind == "doc" {
                continue;
            }
            let sim = dot_product(query_vec, &e.vector);
            scored.push((e.id.as_str(), sim));
        }
        if scored.len() > top_k {
            scored.select_nth_unstable_by(top_k, |a, b| b.1.total_cmp(&a.1));
            scored.truncate(top_k);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        scored
            .into_iter()
            .map(|(id, sim)| (id.to_owned(), sim))
            .collect()
    }
}

/// Build the rich semantic passage embedded per function/symbol:
/// separated symbol name + file path + signature + comments/doc + string literals + concise
/// raw code body (preserving syntax & structure that multilingual transformers rely on,
/// sampling both opening and middle body for longer functions).
pub fn build_function_passage(
    qualified_name_words: &str,
    file_path_words: &str,
    kind: &str,
    signature: &str,
    doc: &str,
    full_body: &str,
) -> String {
    let mut parts = Vec::with_capacity(6);
    parts.push(format!("{kind} {qualified_name_words}"));
    parts.push(format!("file: {file_path_words}"));
    if !signature.trim().is_empty() {
        parts.push(format!("sig: {}", collapse_ws(signature, 160)));
    }
    if !doc.trim().is_empty() {
        parts.push(format!("doc: {}", collapse_ws(doc, 220)));
    }
    let literals = extract_string_literals(full_body, 180);
    if !literals.is_empty() {
        parts.push(format!("strings: {literals}"));
    }
    if !full_body.trim().is_empty() {
        let collapsed = collapse_ws(full_body, 1_400);
        if collapsed.len() <= 380 {
            parts.push(collapsed);
        } else {
            let head = truncate_chars(&collapsed, 210);
            let mut mid_idx = collapsed.len() / 2;
            while mid_idx < collapsed.len() && !collapsed.is_char_boundary(mid_idx) {
                mid_idx += 1;
            }
            let mid = truncate_chars(&collapsed[mid_idx..], 170);
            parts.push(format!("{head} ... {mid}"));
        }
    }
    truncate_chars(&parts.join(" | "), 760).to_owned()
}

/// Extract human-readable string literals from source code (error messages, UI labels, SQL, keys).
pub fn extract_string_literals(body: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut seen = HashSet::new();
    let bytes = body.as_bytes();
    let mut i = 0;
    while i < bytes.len() && out.len() < max_chars {
        let quote = bytes[i];
        if quote == b'"' || quote == b'\'' || quote == b'`' {
            let start = i + 1;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    break;
                }
                if bytes[i] == b'\n' && quote != b'`' {
                    break;
                }
                i += 1;
            }
            if i < bytes.len() && bytes[i] == quote {
                if let Ok(raw) = std::str::from_utf8(&bytes[start..i]) {
                    let trimmed = raw.trim();
                    if trimmed.len() >= 3
                        && trimmed.len() <= 120
                        && trimmed.chars().any(char::is_alphabetic)
                        && !trimmed.starts_with("http://")
                        && !trimmed.starts_with("https://")
                        && seen.insert(trimmed.to_owned())
                    {
                        if !out.is_empty() {
                            out.push_str("; ");
                        }
                        let rem = max_chars.saturating_sub(out.len());
                        out.push_str(truncate_chars(trimmed, rem));
                    }
                }
            }
        }
        i += 1;
    }
    out
}

pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn collapse_ws(text: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(text.len().min(max_chars));
    let mut prev_space = true;
    for ch in text.chars() {
        if out.len() >= max_chars {
            break;
        }
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim_end().to_owned()
}

fn truncate_chars(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}
