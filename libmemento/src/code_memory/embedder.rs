//! Local multilingual semantic embeddings + incremental vector store for hybrid code search.
//!
//! Supported pure-Rust local backends (zero Python/cloud dependencies):
//! - `Qwen/Qwen3-Embedding-0.6B-GGUF` (`Q8_0`, 512-dim Matryoshka, code + 100+ languages,
//!   Metal GPU on macOS / CPU fallback via `fastembed`'s `Qwen3TextEmbedding`)
//! - `intfloat/multilingual-e5-base` (768-dim, 100 languages, ONNX CPU)
//! - `intfloat/multilingual-e5-small` (384-dim, ONNX CPU)
//!
//! Environment controls:
//! - `MEMENTO_EMBED_DISABLE=1`: disable dense embeddings (pure BM25 mode for ablation/low-RAM)
//! - `MEMENTO_EMBED_MODEL`: override model (`qwen3-0.6b` | `multilingual-e5-base` | `multilingual-e5-small` | `paraphrase-ml-minilm-q`)

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use fastembed::Qwen3TextEmbedding;
#[cfg(feature = "onnx")]
use fastembed::{AutoDevicePolicy, EmbeddingModel, TextEmbedding, TextInitOptions};
use hf_hub::api::sync::ApiBuilder;
use serde::{Deserialize, Serialize};

use super::models;
use super::reranker::{release_candle_device, select_candle_device, with_autorelease_pool};

const VECTOR_STORE_FILENAME: &str = "vectors.bin";
const VECTOR_STORE_VERSION: u32 = 3;
const QWEN3_EMBED_GGUF_REPO: &str = "Qwen/Qwen3-Embedding-0.6B-GGUF";
const QWEN3_EMBED_GGUF_FILE: &str = "Qwen3-Embedding-0.6B-Q8_0.gguf";
const QWEN3_EMBED_TOKENIZER_REPO: &str = "Qwen/Qwen3-Embedding-0.6B";
const QWEN3_EMBED_OUTPUT_DIM: usize = 512;
pub(crate) const QWEN3_CODE_SEARCH_INSTRUCTION: &str =
    "Given a technical question or query in any language, retrieve relevant source code functions or definitions that answer it";

/// Process-wide shared ONNX Runtime `Environment` so `fastembed` (`TextEmbedding` / `TextRerank`)
/// and our ONNX `translator` never collide on ORT's single-environment restriction.
#[cfg(feature = "onnx")]
pub(crate) fn shared_ort_environment() -> Result<ort::environment::Environment> {
    static ORT_ENV: OnceLock<Mutex<Option<ort::environment::Environment>>> = OnceLock::new();
    let cell = ORT_ENV.get_or_init(|| Mutex::new(None));
    let mut guard = cell
        .lock()
        .map_err(|_| anyhow::anyhow!("ort environment lock poisoned"))?;
    if let Some(env) = guard.as_ref() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .build()
        .map_err(|e| anyhow::anyhow!("init shared ORT environment: {e}"))?;
    *guard = Some(env.clone());
    Ok(env)
}

/// Cooperative priority scheduler that guarantees live query embeddings preempt
/// background passage indexing between small micro-batches.
pub struct QueryPriorityGate {
    waiting_queries: AtomicUsize,
    mu: Mutex<()>,
    cv: Condvar,
}

impl QueryPriorityGate {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            waiting_queries: AtomicUsize::new(0),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        })
    }

    pub fn begin_query(self: &Arc<Self>) -> QueryPriorityGuard {
        self.waiting_queries.fetch_add(1, Ordering::AcqRel);
        QueryPriorityGuard {
            gate: Arc::clone(self),
        }
    }

    pub fn has_waiting_query(&self) -> bool {
        self.waiting_queries.load(Ordering::Acquire) > 0
    }

    pub fn wait_if_query_waiting(&self) {
        if !self.has_waiting_query() {
            return;
        }
        if let Ok(mut guard) = self.mu.lock() {
            while self.has_waiting_query() {
                guard = match self.cv.wait(guard) {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
            }
        }
    }
}

/// RAII guard holding query priority until a live search finishes embedding its query vectors.
pub struct QueryPriorityGuard {
    gate: Arc<QueryPriorityGate>,
}

impl Drop for QueryPriorityGuard {
    fn drop(&mut self) {
        if self.gate.waiting_queries.fetch_sub(1, Ordering::AcqRel) == 1 {
            if let Ok(_g) = self.gate.mu.lock() {
                self.gate.cv.notify_all();
            }
        }
    }
}

/// Pluggable semantic embedder trait so production uses local ONNX/Metal (`FastEmbedBackend`)
/// while unit tests can inject a fast deterministic offline embedder.
pub trait SemanticEmbedder: Send + Sync {
    fn model_id(&self) -> &str;
    fn is_enabled(&self) -> bool;
    /// Optional RAII guard elevating live query priority over background refresh workers.
    fn begin_query_priority(&self) -> Option<QueryPriorityGuard> {
        None
    }
    fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>>;
    fn embed_queries(&self, queries: &[String]) -> Result<Vec<Option<Vec<f32>>>> {
        let mut out = Vec::with_capacity(queries.len());
        for q in queries {
            out.push(self.embed_query(q)?);
        }
        Ok(out)
    }
    fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>>;
    /// Background passage embedding using small preemptable micro-batches that yield to live
    /// queries between batches so searches stay under 500 ms while large files refresh.
    fn embed_passages_background(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_passages(passages)
    }
    /// Minimum cosine similarity threshold for the low-confidence guard when lexical signal is weak.
    /// E5 models have anisotropic cosines (~0.79 threshold); Qwen3-Embedding has isotropic cosines (~0.47).
    fn min_dense_sim(&self) -> f32 {
        0.790
    }
    /// Optional 1-line warning emitted when semantic search is running in BM25-only mode
    /// because local model files have not been downloaded with user consent yet.
    fn missing_model_warning(&self) -> Option<String> {
        None
    }
    /// Immediately release loaded ML weights from RAM/VRAM. Returns true if weights were loaded.
    fn unload(&self) -> bool {
        false
    }
    /// Release loaded ML weights if unused for at least `max_idle`. Returns true if unloaded.
    fn unload_if_idle(&self, _max_idle: Duration) -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConfiguredModel {
    Qwen3Embedding06B,
    MultilingualE5Small,
    MultilingualE5Base,
    ParaphraseMlMiniLmQ,
}

impl ConfiguredModel {
    pub(crate) fn from_env() -> Self {
        Self::from_str_name(&std::env::var("MEMENTO_EMBED_MODEL").unwrap_or_default())
    }

    pub(crate) fn from_str_name(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "qwen3" | "qwen3-0.6b" | "qwen3-embedding-0.6b" | "qwen3-embedding" => {
                Self::Qwen3Embedding06B
            }
            "multilingual-e5-small" | "e5-small" => Self::MultilingualE5Small,
            "multilingual-e5-base" | "e5-base" => Self::MultilingualE5Base,
            "paraphrase-ml-minilm-q" | "minilm-q" | "paraphrase" => Self::ParaphraseMlMiniLmQ,
            _ => {
                #[cfg(any(feature = "metal", not(feature = "onnx")))]
                {
                    Self::Qwen3Embedding06B
                }
                #[cfg(all(not(feature = "metal"), feature = "onnx"))]
                {
                    Self::MultilingualE5Base
                }
            }
        }
    }

    pub(crate) fn model_id(self) -> &'static str {
        match self {
            Self::Qwen3Embedding06B => "qwen3-embedding-0.6b-q8-d512",
            Self::MultilingualE5Small => "multilingual-e5-small-v1",
            Self::MultilingualE5Base => "multilingual-e5-base-v1",
            Self::ParaphraseMlMiniLmQ => "paraphrase-ml-minilm-q-v1",
        }
    }

    #[cfg(feature = "onnx")]
    fn fastembed_model(self) -> Option<EmbeddingModel> {
        match self {
            Self::Qwen3Embedding06B => None,
            Self::MultilingualE5Small => Some(EmbeddingModel::MultilingualE5Small),
            Self::MultilingualE5Base => Some(EmbeddingModel::MultilingualE5Base),
            Self::ParaphraseMlMiniLmQ => Some(EmbeddingModel::ParaphraseMLMiniLML12V2Q),
        }
    }

    pub(crate) fn format_query(self, query: &str) -> String {
        let q = truncate_chars(query.trim(), 512);
        match self {
            Self::Qwen3Embedding06B => {
                format!("Instruct: {QWEN3_CODE_SEARCH_INSTRUCTION}\nQuery: {q}")
            }
            Self::MultilingualE5Small | Self::MultilingualE5Base => format!("query: {q}"),
            Self::ParaphraseMlMiniLmQ => q.to_owned(),
        }
    }

    pub(crate) fn format_passage(self, passage: &str) -> String {
        let max_chars = match self {
            Self::Qwen3Embedding06B => 960,
            _ => 720,
        };
        let body = truncate_chars(passage.trim(), max_chars);
        match self {
            Self::MultilingualE5Small | Self::MultilingualE5Base => format!("passage: {body}"),
            Self::Qwen3Embedding06B | Self::ParaphraseMlMiniLmQ => body.to_owned(),
        }
    }

    pub(crate) fn min_dense_sim(self) -> f32 {
        match self {
            Self::Qwen3Embedding06B => 0.60,
            Self::MultilingualE5Small | Self::MultilingualE5Base => 0.790,
            Self::ParaphraseMlMiniLmQ => 0.45,
        }
    }
}

enum LoadedEmbedder {
    #[cfg(feature = "onnx")]
    Onnx(TextEmbedding),
    Qwen3 {
        model: Box<Qwen3TextEmbedding>,
        device: candle_core::Device,
    },
}

impl LoadedEmbedder {
    fn unload_cleanly(self) {
        with_autorelease_pool(|| match self {
            #[cfg(feature = "onnx")]
            LoadedEmbedder::Onnx(m) => {
                drop(m);
            }
            LoadedEmbedder::Qwen3 { model, device } => {
                // Drop all model weight tensors FIRST so their `Arc<Buffer>` strong counts
                // drop to 1, then synchronize the Metal device so `drop_unused_buffers()`
                // explicitly removes every weight buffer from `MTLResidencySet` & `BufferMap`.
                drop(model);
                release_candle_device(device);
            }
        });
    }
}

/// Lazy-loaded local multilingual embedder backed by `fastembed` (ONNX CPU or Qwen3 Metal GPU).
pub struct FastEmbedBackend {
    cache_dir: PathBuf,
    configured: ConfiguredModel,
    disabled: bool,
    model: Mutex<Option<LoadedEmbedder>>,
    last_used: Mutex<Option<Instant>>,
    priority_gate: Arc<QueryPriorityGate>,
}

impl FastEmbedBackend {
    pub fn bm25_warning_for_state(
        no_download_var: Option<&'static str>,
        embed_disabled: bool,
        locally_cached: bool,
        auto_download: bool,
    ) -> Option<String> {
        if let Some(var) = no_download_var {
            return Some(format!(
                "BM25-only mode (semantic search disabled by {var}=1)"
            ));
        }
        if embed_disabled {
            return Some(
                "BM25-only mode (semantic search disabled by MEMENTO_EMBED_DISABLE=1)".to_owned(),
            );
        }
        if locally_cached || auto_download {
            return None;
        }
        Some(
            "BM25-only mode (semantic models not downloaded, ~800 MB); run `memento models download` to enable hybrid search"
                .to_owned(),
        )
    }

    pub fn new(cache_dir: PathBuf) -> Self {
        let disabled = is_embed_disabled_env();
        Self {
            cache_dir,
            configured: ConfiguredModel::from_env(),
            disabled,
            model: Mutex::new(None),
            last_used: Mutex::new(None),
            priority_gate: QueryPriorityGate::new(),
        }
    }

    fn touch_used(&self) {
        if let Ok(mut g) = self.last_used.lock() {
            *g = Some(Instant::now());
        }
    }

    pub fn unload_model(&self) -> bool {
        let Ok(mut guard) = self.model.lock() else {
            return false;
        };
        let Some(loaded) = guard.take() else {
            return false;
        };
        loaded.unload_cleanly();
        drop(guard);
        if let Ok(mut lu) = self.last_used.lock() {
            *lu = None;
        }
        true
    }

    pub fn unload_model_if_idle(&self, max_idle: Duration) -> bool {
        if max_idle.is_zero() {
            return false;
        }
        let is_idle = self
            .last_used
            .lock()
            .ok()
            .and_then(|g| *g)
            .is_some_and(|t| t.elapsed() >= max_idle);
        if !is_idle {
            return false;
        }
        self.unload_model()
    }

    fn is_locally_cached(&self) -> bool {
        match self.configured {
            ConfiguredModel::Qwen3Embedding06B => {
                models::cached_hf_file(
                    &self.cache_dir,
                    QWEN3_EMBED_GGUF_REPO,
                    QWEN3_EMBED_GGUF_FILE,
                )
                .is_some()
                    && models::cached_hf_file(
                        &self.cache_dir,
                        QWEN3_EMBED_TOKENIZER_REPO,
                        "tokenizer.json",
                    )
                    .is_some()
            }
            ConfiguredModel::MultilingualE5Base => models::cached_hf_file(
                &self.cache_dir,
                "intfloat/multilingual-e5-base",
                "onnx/model.onnx",
            )
            .is_some(),
            ConfiguredModel::MultilingualE5Small => models::cached_hf_file(
                &self.cache_dir,
                "intfloat/multilingual-e5-small",
                "onnx/model.onnx",
            )
            .is_some(),
            ConfiguredModel::ParaphraseMlMiniLmQ => models::cached_hf_file(
                &self.cache_dir,
                "Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q",
                "model_optimized.onnx",
            )
            .is_some(),
        }
    }

    fn ensure_loaded<'a>(
        &'a self,
        guard: &'a mut Option<LoadedEmbedder>,
    ) -> Result<&'a mut LoadedEmbedder> {
        if guard.is_none() {
            if !self.is_locally_cached() && !models::is_auto_download_allowed() {
                anyhow::bail!(
                    "embedding model {} is not downloaded; run `memento models download`",
                    self.configured.model_id()
                );
            }
            fs::create_dir_all(&self.cache_dir).with_context(|| {
                format!("create fastembed cache dir {}", self.cache_dir.display())
            })?;
            let loaded = match self.configured {
                ConfiguredModel::Qwen3Embedding06B => {
                    let gguf_path = match models::cached_hf_file(
                        &self.cache_dir,
                        QWEN3_EMBED_GGUF_REPO,
                        QWEN3_EMBED_GGUF_FILE,
                    ) {
                        Some(p) => p,
                        None => {
                            let api = ApiBuilder::new()
                                .with_cache_dir(self.cache_dir.clone())
                                .with_progress(false)
                                .build()
                                .context("init hf-hub api for Qwen3-Embedding-0.6B")?;
                            api.model(QWEN3_EMBED_GGUF_REPO.to_owned())
                                .get(QWEN3_EMBED_GGUF_FILE)
                                .with_context(|| {
                                    format!(
                                        "download {QWEN3_EMBED_GGUF_REPO}/{QWEN3_EMBED_GGUF_FILE}"
                                    )
                                })?
                        }
                    };
                    let tok_path = match models::cached_hf_file(
                        &self.cache_dir,
                        QWEN3_EMBED_TOKENIZER_REPO,
                        "tokenizer.json",
                    ) {
                        Some(p) => p,
                        None => {
                            let api = ApiBuilder::new()
                                .with_cache_dir(self.cache_dir.clone())
                                .with_progress(false)
                                .build()
                                .context("init hf-hub api for Qwen3-Embedding-0.6B")?;
                            api.model(QWEN3_EMBED_TOKENIZER_REPO.to_owned())
                                .get("tokenizer.json")
                                .with_context(|| {
                                    format!("download {QWEN3_EMBED_TOKENIZER_REPO}/tokenizer.json")
                                })?
                        }
                    };
                    with_autorelease_pool(|| {
                        let device = select_candle_device();
                        let qwen =
                            Qwen3TextEmbedding::from_gguf(&gguf_path, &tok_path, &device, 256)
                                .map_err(|e| {
                                    anyhow::anyhow!("load Qwen3-Embedding-0.6B GGUF: {e}")
                                })?
                                .with_output_dim(QWEN3_EMBED_OUTPUT_DIM)
                                .map_err(|e| anyhow::anyhow!("configure Qwen3 output dim: {e}"))?;
                        Ok::<_, anyhow::Error>(LoadedEmbedder::Qwen3 {
                            model: Box::new(qwen),
                            device,
                        })
                    })?
                }
                _ => {
                    #[cfg(feature = "onnx")]
                    {
                        let fe_model = self
                            .configured
                            .fastembed_model()
                            .expect("non-Qwen3 configured model");
                        let intra_threads = std::thread::available_parallelism()
                            .map(|n| n.get().clamp(2, 6))
                            .unwrap_or(4);
                        let env = shared_ort_environment()?;
                        // Force CPU execution provider so macOS CoreML does not compile & cache
                        // hundreds of dynamic-shape ANE graphs (which leaks tens of GB of RAM).
                        let opts = TextInitOptions::new(fe_model)
                            .with_cache_dir(self.cache_dir.clone())
                            .with_show_download_progress(false)
                            .with_environment(env)
                            .with_auto_device(AutoDevicePolicy::PreferCPU)
                            .with_max_length(192)
                            .with_intra_threads(intra_threads);
                        let onnx = TextEmbedding::try_new(opts).with_context(|| {
                            format!("load local embedding model {}", self.configured.model_id())
                        })?;
                        LoadedEmbedder::Onnx(onnx)
                    }
                    #[cfg(not(feature = "onnx"))]
                    {
                        anyhow::bail!(
                            "embedding model {} requires ONNX support (not compiled on this target); use MEMENTO_EMBED_MODEL=qwen3-0.6b",
                            self.configured.model_id()
                        )
                    }
                }
            };
            *guard = Some(loaded);
        }
        self.touch_used();
        Ok(guard.as_mut().expect("model just loaded"))
    }
}

impl SemanticEmbedder for FastEmbedBackend {
    fn model_id(&self) -> &str {
        self.configured.model_id()
    }

    fn is_enabled(&self) -> bool {
        if self.disabled || is_embed_disabled_env() || models::is_no_download_mode() {
            return false;
        }
        self.is_locally_cached() || models::is_auto_download_allowed()
    }

    fn missing_model_warning(&self) -> Option<String> {
        Self::bm25_warning_for_state(
            models::active_no_download_var(),
            self.disabled || is_embed_disabled_env(),
            self.is_locally_cached(),
            models::is_auto_download_allowed(),
        )
    }

    fn unload(&self) -> bool {
        self.unload_model()
    }

    fn unload_if_idle(&self, max_idle: Duration) -> bool {
        self.unload_model_if_idle(max_idle)
    }

    fn begin_query_priority(&self) -> Option<QueryPriorityGuard> {
        Some(self.priority_gate.begin_query())
    }

    fn min_dense_sim(&self) -> f32 {
        self.configured.min_dense_sim()
    }

    fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>> {
        if !self.is_enabled() || query.trim().is_empty() {
            return Ok(None);
        }
        let prefixed = self.configured.format_query(query);
        let _prio = self.priority_gate.begin_query();
        let mut guard = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder lock poisoned"))?;
        let model = self.ensure_loaded(&mut guard)?;
        let mut out = match model {
            #[cfg(feature = "onnx")]
            LoadedEmbedder::Onnx(m) => m.embed([prefixed], Some(1))?,
            LoadedEmbedder::Qwen3 { model: m, .. } => with_autorelease_pool(|| {
                m.embed(&[prefixed])
                    .map_err(|e| anyhow::anyhow!("Qwen3 embed_query failed: {e}"))
            })?,
        };
        let Some(mut vec) = out.pop() else {
            return Ok(None);
        };
        l2_normalize(&mut vec);
        Ok(Some(vec))
    }

    fn embed_queries(&self, queries: &[String]) -> Result<Vec<Option<Vec<f32>>>> {
        if !self.is_enabled() || queries.is_empty() {
            return Ok(vec![None; queries.len()]);
        }
        let mut active_indices = Vec::with_capacity(queries.len());
        let mut inputs = Vec::with_capacity(queries.len());
        for (idx, q) in queries.iter().enumerate() {
            if !q.trim().is_empty() {
                active_indices.push(idx);
                inputs.push(self.configured.format_query(q));
            }
        }
        if inputs.is_empty() {
            return Ok(vec![None; queries.len()]);
        }
        let _prio = self.priority_gate.begin_query();
        let mut guard = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder lock poisoned"))?;
        let model = self.ensure_loaded(&mut guard)?;
        let vecs = match model {
            #[cfg(feature = "onnx")]
            LoadedEmbedder::Onnx(m) => {
                let refs: Vec<&str> = inputs.iter().map(|s| s.as_str()).collect();
                m.embed(refs, Some(inputs.len()))?
            }
            LoadedEmbedder::Qwen3 { model: m, .. } => with_autorelease_pool(|| {
                m.embed(&inputs)
                    .map_err(|e| anyhow::anyhow!("Qwen3 embed_queries failed: {e}"))
            })?,
        };
        let mut out = vec![None; queries.len()];
        for (orig_idx, mut v) in active_indices.into_iter().zip(vecs) {
            l2_normalize(&mut v);
            out[orig_idx] = Some(v);
        }
        Ok(out)
    }

    fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
        // Inline/foreground indexing must NOT wait on `priority_gate` (a search may itself
        // trigger a tiny inline refresh while holding `query_priority`), though it still
        // releases `self.model` between chunks so concurrent queries don't starve.
        self.embed_passages_batched(passages, 8, 12, false)
    }

    fn embed_passages_background(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
        // Length-sorted, padded-char-budgeted micro-batches (~40-100 ms each on Metal GPU)
        // releasing the model lock and yielding to waiting live queries between EVERY batch
        // so both `code search` and `preflight` stay well under 500 ms during initial indexing!
        self.embed_passages_batched(passages, 8, 4, true)
    }
}

/// Partition an ascending-sorted sequence of passage byte lengths into micro-batches where
/// `batch.len() <= max_items` and `batch.len() * max_len_in_batch <= max_padded_chars`
/// (always advancing by at least 1 item so huge single passages still progress).
/// Keeps worst-case padded GPU forward time strictly bounded for fast live-query preemption.
pub(crate) fn plan_micro_batches(
    sorted_lens: &[usize],
    max_items: usize,
    max_padded_chars: usize,
) -> Vec<std::ops::Range<usize>> {
    let cap = max_items.max(1);
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < sorted_lens.len() {
        let mut end = start + 1;
        while end < sorted_lens.len() && (end - start) < cap {
            let next_count = end - start + 1;
            let padded_cost = next_count.saturating_mul(sorted_lens[end]);
            if max_padded_chars > 0 && padded_cost > max_padded_chars {
                break;
            }
            end += 1;
        }
        ranges.push(start..end);
        start = end;
    }
    ranges
}

impl FastEmbedBackend {
    fn embed_passages_batched(
        &self,
        passages: &[String],
        qwen_batch: usize,
        onnx_batch: usize,
        yield_to_queries: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if !self.is_enabled() || passages.is_empty() {
            return Ok(Vec::new());
        }
        let inputs: Vec<String> = passages
            .iter()
            .map(|p| self.configured.format_passage(p))
            .collect();
        // Sort by byte length before micro-batching so short symbols are not padded
        // to the length of the longest function in the batch.
        let mut order: Vec<usize> = (0..inputs.len()).collect();
        order.sort_unstable_by_key(|&i| inputs[i].len());

        let batch_size = match self.configured {
            ConfiguredModel::Qwen3Embedding06B => qwen_batch.max(1),
            _ => onnx_batch.max(1),
        };
        let max_padded_chars = if yield_to_queries {
            match self.configured {
                ConfiguredModel::Qwen3Embedding06B => 1_550,
                _ => 1_200,
            }
        } else {
            0
        };
        let sorted_lens: Vec<usize> = order.iter().map(|&i| inputs[i].len()).collect();
        let batch_ranges = plan_micro_batches(&sorted_lens, batch_size, max_padded_chars);
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); inputs.len()];

        for range in batch_ranges {
            let chunk = &order[range];
            if yield_to_queries {
                // Background refresh always yields to live queries BEFORE grabbing the model lock!
                self.priority_gate.wait_if_query_waiting();
            }
            let batch: Vec<&str> = chunk.iter().map(|&i| inputs[i].as_str()).collect();
            let mut vecs = {
                let mut guard = self
                    .model
                    .lock()
                    .map_err(|_| anyhow::anyhow!("embedder lock poisoned"))?;
                let was_loaded = guard.is_some();
                let mut model = self.ensure_loaded(&mut guard)?;
                if !was_loaded && yield_to_queries && self.priority_gate.has_waiting_query() {
                    // Hand the freshly loaded model to any waiting live query before running the
                    // first background micro-batch (Item 6b).
                    drop(guard);
                    self.priority_gate.wait_if_query_waiting();
                    guard = self
                        .model
                        .lock()
                        .map_err(|_| anyhow::anyhow!("embedder lock poisoned"))?;
                    model = self.ensure_loaded(&mut guard)?;
                }
                match model {
                    #[cfg(feature = "onnx")]
                    LoadedEmbedder::Onnx(m) => m.embed(batch, Some(chunk.len()))?,
                    LoadedEmbedder::Qwen3 { model: m, .. } => with_autorelease_pool(|| {
                        // Passages are already sorted by byte length and bounded by padded char
                        // budget so every micro-batch runs in one short GPU forward (~40-100ms).
                        if batch.len() > 1 {
                            m.embed_padded(&batch)
                                .map_err(|e| anyhow::anyhow!("Qwen3 embed_passages failed: {e}"))
                        } else {
                            m.embed(&batch)
                                .map_err(|e| anyhow::anyhow!("Qwen3 embed_passages failed: {e}"))
                        }
                    })?,
                }
            };
            for (&orig_idx, mut v) in chunk.iter().zip(vecs.drain(..)) {
                l2_normalize(&mut v);
                out[orig_idx] = v;
            }
            if yield_to_queries && self.priority_gate.has_waiting_query() {
                std::thread::yield_now();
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

    fn missing_model_warning(&self) -> Option<String> {
        models::active_no_download_var()
            .map(|var| format!("BM25-only mode (semantic search disabled by {var}=1)"))
    }
}

static SHARED_EMBEDDERS: OnceLock<RwLock<HashMap<String, Arc<FastEmbedBackend>>>> = OnceLock::new();

pub fn unload_all_shared_embedders() -> Vec<String> {
    let mut unloaded = Vec::new();
    if let Some(reg) = SHARED_EMBEDDERS.get() {
        if let Ok(guard) = reg.read() {
            for backend in guard.values() {
                if backend.unload_model() {
                    unloaded.push(backend.model_id().to_owned());
                }
            }
        }
    }
    unloaded
}

pub fn unload_idle_shared_embedders(max_idle: Duration) -> Vec<String> {
    let mut unloaded = Vec::new();
    if let Some(reg) = SHARED_EMBEDDERS.get() {
        if let Ok(guard) = reg.read() {
            for backend in guard.values() {
                if backend.unload_model_if_idle(max_idle) {
                    unloaded.push(backend.model_id().to_owned());
                }
            }
        }
    }
    unloaded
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
    let registry = SHARED_EMBEDDERS.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(guard) = registry.read() {
        if let Some(existing) = guard.get(&model_key) {
            return existing.clone();
        }
    }
    if let Ok(mut guard) = registry.write() {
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
pub(crate) fn resolve_model_cache_dir(code_dir: &Path) -> PathBuf {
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

/// Owned point-in-time snapshot of `VectorStore` so serialization & disk writes never hold
/// `CodeStore`'s mutex while searches are running.
pub struct VectorStoreSnapshot(PersistedVectorStore);

impl VectorStoreSnapshot {
    pub fn save(&self, code_dir: &Path) -> Result<()> {
        let path = code_dir.join(VECTOR_STORE_FILENAME);
        let tmp = code_dir.join(format!("{VECTOR_STORE_FILENAME}.tmp"));
        let bytes = bincode::serialize(&self.0).context("serialize code vectors")?;
        fs::write(&tmp, bytes).context("write temporary vector store")?;
        fs::rename(&tmp, &path).context("replace vector store atomically")?;
        Ok(())
    }
}

/// Compact incremental exact-cosine vector store persisted alongside Tantivy in `vectors.bin`.
#[derive(Debug, Default)]
pub struct VectorStore {
    model_id: String,
    dim: usize,
    entries: Vec<VectorEntry>,
    evicted: bool,
    last_used: Option<Instant>,
}

impl VectorStore {
    pub fn load(code_dir: &Path, expected_model_id: &str) -> Self {
        let path = code_dir.join(VECTOR_STORE_FILENAME);
        let Ok(bytes) = fs::read(&path) else {
            return Self {
                model_id: expected_model_id.to_owned(),
                dim: 0,
                entries: Vec::new(),
                evicted: false,
                last_used: Some(Instant::now()),
            };
        };
        let Ok(persisted) = bincode::deserialize::<PersistedVectorStore>(&bytes) else {
            return Self {
                model_id: expected_model_id.to_owned(),
                dim: 0,
                entries: Vec::new(),
                evicted: false,
                last_used: Some(Instant::now()),
            };
        };
        if persisted.version != VECTOR_STORE_VERSION || persisted.model_id != expected_model_id {
            return Self {
                model_id: expected_model_id.to_owned(),
                dim: 0,
                entries: Vec::new(),
                evicted: false,
                last_used: Some(Instant::now()),
            };
        }
        Self {
            model_id: persisted.model_id,
            dim: persisted.dim,
            entries: persisted.entries,
            evicted: false,
            last_used: Some(Instant::now()),
        }
    }

    pub fn touch(&mut self) {
        self.last_used = Some(Instant::now());
    }

    pub fn is_evicted(&self) -> bool {
        self.evicted
    }

    pub fn approx_ram_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|e| {
                e.id.len()
                    + e.file_key.len()
                    + e.repo_ci.len()
                    + e.kind.len()
                    + e.vector.len() * std::mem::size_of::<f32>()
                    + std::mem::size_of::<VectorEntry>()
            })
            .sum()
    }

    /// Release all in-RAM vector entries (preserving `vectors.bin` on disk) so idle
    /// `phys_footprint` stays well under 150 MB even on large multi-repo workspaces.
    /// Returns approximate RAM bytes released.
    pub fn evict_from_ram(&mut self) -> usize {
        if self.entries.is_empty() {
            return 0;
        }
        let freed = self.approx_ram_bytes();
        self.entries.clear();
        self.entries.shrink_to_fit();
        self.evicted = true;
        self.last_used = None;
        freed
    }

    pub fn evict_if_idle(&mut self, max_idle: Duration) -> usize {
        if max_idle.is_zero() || self.entries.is_empty() {
            return 0;
        }
        if self.last_used.is_some_and(|t| t.elapsed() >= max_idle) {
            return self.evict_from_ram();
        }
        0
    }

    /// Transparently reload `vectors.bin` from disk if previously evicted from RAM.
    pub fn ensure_loaded(&mut self, code_dir: &Path) {
        if self.evicted {
            let reloaded = Self::load(code_dir, &self.model_id);
            self.dim = reloaded.dim;
            self.entries = reloaded.entries;
            self.evicted = false;
        }
        self.touch();
    }

    pub fn snapshot(&self) -> VectorStoreSnapshot {
        VectorStoreSnapshot(PersistedVectorStore {
            version: VECTOR_STORE_VERSION,
            model_id: self.model_id.clone(),
            dim: self.dim,
            entries: self.entries.clone(),
        })
    }

    pub fn save(&self, code_dir: &Path) -> Result<()> {
        self.snapshot().save(code_dir)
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

    pub fn repo_vector_count(&self, repo_ci: &str) -> usize {
        self.entries.iter().filter(|e| e.repo_ci == repo_ci).count()
    }

    pub fn repo_vector_ids(&self, repo_ci: &str) -> HashSet<String> {
        self.entries
            .iter()
            .filter(|e| e.repo_ci == repo_ci)
            .map(|e| e.id.clone())
            .collect()
    }

    pub fn retain_repo_ids(&mut self, repo_ci: &str, keep_ids: &HashSet<String>) {
        self.entries
            .retain(|e| e.repo_ci != repo_ci || keep_ids.contains(&e.id));
    }

    /// Re-classify `is_test` flags on stored vector entries for `repo_ci` when the `is_test`
    /// path rule version changes, without recomputing any dense embeddings (Item 3a).
    pub fn sync_test_flags<F>(&mut self, repo_ci: &str, mut classify: F) -> bool
    where
        F: FnMut(&str, &str) -> bool,
    {
        let prefix = format!("{repo_ci}::");
        let mut changed = false;
        for e in &mut self.entries {
            if e.repo_ci != repo_ci {
                continue;
            }
            let rel_path = e
                .file_key
                .strip_prefix(&prefix)
                .unwrap_or(e.file_key.as_str());
            let next = classify(rel_path, &e.kind);
            if e.is_test != next {
                e.is_test = next;
                changed = true;
            }
        }
        changed
    }

    #[cfg(test)]
    pub fn set_all_test_flags_for_test(&mut self, repo_ci: &str, value: bool) {
        for e in &mut self.entries {
            if e.repo_ci == repo_ci {
                e.is_test = value;
            }
        }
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

    /// Compute exact cosine similarity for a targeted set of symbol IDs (e.g. BM25 or single-leg
    /// candidates that fell just outside `top_k`) so dual-leg fusion has no cliff at `top_k`.
    pub fn score_ids(
        &self,
        query_vec: &[f32],
        repo_ci: Option<&str>,
        ids: &HashSet<&str>,
    ) -> std::collections::HashMap<String, f32> {
        let mut out = std::collections::HashMap::new();
        if query_vec.is_empty() || ids.is_empty() || self.entries.is_empty() {
            return out;
        }
        for e in &self.entries {
            if let Some(r) = repo_ci {
                if e.repo_ci != r {
                    continue;
                }
            }
            if e.vector.len() == query_vec.len() && ids.contains(e.id.as_str()) {
                out.insert(e.id.clone(), dot_product(query_vec, &e.vector));
                if out.len() == ids.len() {
                    break;
                }
            }
        }
        out
    }
}

/// Build the rich semantic passage embedded per function/symbol:
/// separated symbol name + file path + signature + comments/doc + concise code body
/// with UI/localized string literals stripped out (P0-1a: UI copy lives in its own BM25
/// `string_literals` field so non-English queries never pull localized UI string tables
/// ahead of actual code logic).
pub fn build_function_passage(
    qualified_name_words: &str,
    file_path_words: &str,
    kind: &str,
    signature: &str,
    doc: &str,
    full_body: &str,
) -> String {
    let mut parts = Vec::with_capacity(5);
    parts.push(format!("{kind} {qualified_name_words}"));
    parts.push(format!("file: {file_path_words}"));
    if !signature.trim().is_empty() {
        parts.push(format!("sig: {}", collapse_ws(signature, 160)));
    }
    if !doc.trim().is_empty() {
        parts.push(format!("doc: {}", collapse_ws(doc, 220)));
    }
    let code_only = strip_ui_string_literals(full_body);
    if !code_only.trim().is_empty() {
        let collapsed = collapse_ws(&code_only, 1_400);
        if collapsed.len() <= 420 {
            parts.push(collapsed);
        } else {
            let head = truncate_chars(&collapsed, 230);
            let mut mid_idx = collapsed.len() / 2;
            while mid_idx < collapsed.len() && !collapsed.is_char_boundary(mid_idx) {
                mid_idx += 1;
            }
            let mid = truncate_chars(&collapsed[mid_idx..], 190);
            parts.push(format!("{head} ... {mid}"));
        }
    }
    truncate_chars(&parts.join(" | "), 760).to_owned()
}

/// Strip UI / localized / human-prose string literals from source code so dense embeddings
/// represent code structure and logic rather than translated UI labels. Keeps short
/// single-token ASCII technical constants (e.g. `"POST"`, `"utf-8"`, `"BR"`, `"application/json"`).
pub fn strip_ui_string_literals(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    let bytes = body.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        // Handle triple-quoted strings (`"""..."""` in Swift/Python/Kotlin)
        if (b == b'"' || b == b'\'')
            && i + 2 < bytes.len()
            && bytes[i + 1] == b
            && bytes[i + 2] == b
        {
            let start = i + 3;
            let mut j = start;
            while j + 2 < bytes.len() {
                if bytes[j] == b'\\' && j + 1 < bytes.len() {
                    j += 2;
                    continue;
                }
                if bytes[j] == b && bytes[j + 1] == b && bytes[j + 2] == b {
                    break;
                }
                j += 1;
            }
            if j + 2 < bytes.len() {
                out.push_str("\"\"");
                i = j + 3;
                continue;
            }
        }
        if b == b'"' || b == b'`' || (b == b'\'' && !looks_like_rust_lifetime(bytes, i)) {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() {
                if bytes[j] == b'\\' && j + 1 < bytes.len() {
                    j += 2;
                    continue;
                }
                if bytes[j] == b {
                    break;
                }
                if bytes[j] == b'\n' && b != b'`' {
                    break;
                }
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b {
                if let Ok(inner) = std::str::from_utf8(&bytes[start..j]) {
                    if is_ui_or_prose_literal(inner) {
                        out.push_str("\"\"");
                    } else {
                        out.push(b as char);
                        out.push_str(inner);
                        out.push(b as char);
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        // Copy valid UTF-8 char
        if let Some(ch) = body[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            i += 1;
        }
    }
    out
}

/// Returns true when a symbol's body is predominantly localized UI copy / string tables
/// (e.g. `AginusL10n.ptBR`, i18n dictionaries) so dense vectors skip embedding it while
/// BM25 `string_literals` still indexes every phrase for exact UI searches.
pub fn is_ui_string_heavy(body: &str) -> bool {
    let raw_len = body.trim().len();
    if raw_len < 120 {
        return false;
    }
    let stripped_len = strip_ui_string_literals(body).trim().len();
    let removed = raw_len.saturating_sub(stripped_len);
    (removed as f64 / raw_len as f64) >= 0.55
}

fn is_ui_or_prose_literal(inner: &str) -> bool {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Any non-ASCII character (Portuguese/Spanish/French/CJK accents/scripts) is UI copy
    if !trimmed.is_ascii() {
        return true;
    }
    // Multi-word natural-language string (contains whitespace with >= 2 alphabetic words)
    if trimmed.contains(char::is_whitespace) {
        let alpha_words = trimmed
            .split_whitespace()
            .filter(|w| w.chars().any(char::is_alphabetic))
            .count();
        if alpha_words >= 2 {
            return true;
        }
    }
    // Long literals (> 40 chars) are usually messages/templates/prompts, not identifier keys
    trimmed.len() > 40
}

fn looks_like_rust_lifetime(bytes: &[u8], idx: usize) -> bool {
    // Rust lifetimes/char-literals like `'static`, `'a`, `'_'`: preceded by `&`, `<`, `,`, `(`
    let prev = idx
        .checked_sub(1)
        .and_then(|p| bytes.get(p))
        .copied()
        .unwrap_or(b' ');
    if matches!(prev, b'&' | b'<' | b',' | b'(' | b'+') {
        return true;
    }
    // Single-char literal like `'\n'` or `'/'`
    if idx + 2 < bytes.len() && bytes[idx + 2] == b'\'' {
        return true;
    }
    false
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

#[cfg(test)]
mod bench_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    #[ignore = "live Qwen3-Embedding-0.6B Metal GPU speed benchmark"]
    fn live_qwen3_embedding_metal_benchmark() -> Result<()> {
        let cache_dir = resolve_model_cache_dir(Path::new("/tmp/memento-test"));
        let emb = FastEmbedBackend {
            cache_dir,
            configured: ConfiguredModel::Qwen3Embedding06B,
            disabled: false,
            model: Mutex::new(None),
            last_used: Mutex::new(None),
            priority_gate: QueryPriorityGate::new(),
        };
        let t_load = Instant::now();
        let _ = emb.embed_query("warmup query")?;
        eprintln!(
            "Qwen3-Embedding-0.6B load+warmup: {:.1}ms",
            t_load.elapsed().as_secs_f64() * 1000.0
        );

        let t_q1 = Instant::now();
        let v1 = emb
            .embed_query("how is the number of saved tokens decided in response cache")?
            .unwrap();
        let ms_q1 = t_q1.elapsed().as_secs_f64() * 1000.0;

        let t_q2 = Instant::now();
        let _ = emb.embed_queries(&[
            "como funciona o cache de resposta".to_owned(),
            "how does the response cache work".to_owned(),
        ])?;
        let ms_q2 = t_q2.elapsed().as_secs_f64() * 1000.0;

        let passages: Vec<String> = (0..48)
            .map(|i| {
                format!(
                    "path: crates/aginus/src/cache_{i}.rs\nsymbol: ResponseCache::put\nfn put(&mut self, key: &str, tokens: usize) {{ self.saved += tokens; }}"
                )
            })
            .collect();
        let t_p = Instant::now();
        let pv = emb.embed_passages(&passages)?;
        let ms_p = t_p.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "Qwen3-Embedding-0.6B (dim={}): 1-query={:.1}ms | 2-queries={:.1}ms | 48-passages={:.1}ms ({:.1} pass/s)",
            v1.len(),
            ms_q1,
            ms_q2,
            ms_p,
            48.0 / (ms_p / 1000.0)
        );
        assert_eq!(v1.len(), 512);
        assert_eq!(pv.len(), 48);
        Ok(())
    }

    #[test]
    fn query_priority_gate_preempts_background_microbatches() {
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        let gate = QueryPriorityGate::new();
        let model_lock = Arc::new(Mutex::new(()));
        let bg_started = Arc::new(AtomicBool::new(false));

        let g_bg = Arc::clone(&gate);
        let m_bg = Arc::clone(&model_lock);
        let s_bg = Arc::clone(&bg_started);
        let bg = std::thread::spawn(move || {
            for _ in 0..16 {
                g_bg.wait_if_query_waiting();
                let _guard = m_bg.lock().unwrap();
                s_bg.store(true, Ordering::Release);
                std::thread::sleep(Duration::from_millis(35));
            }
        });

        while !bg_started.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(5));
        }

        for attempt in 1..=2 {
            let t0 = Instant::now();
            let _prio = gate.begin_query();
            let _guard = model_lock.lock().unwrap();
            std::thread::sleep(Duration::from_millis(10));
            drop(_guard);
            drop(_prio);
            let elapsed = t0.elapsed();
            assert!(
                elapsed < Duration::from_millis(180),
                "query #{attempt} must preempt background micro-batches in <180ms, took {:?}",
                elapsed
            );
            std::thread::sleep(Duration::from_millis(15));
        }

        bg.join().unwrap();
    }

    #[test]
    fn tdd_048_item3_background_micro_batches_bound_padded_token_budget() {
        // Mix of 12 short passages (140 chars), 8 medium (380 chars), 6 long (760 chars), 1 huge (960 chars)
        let mut lens = Vec::new();
        lens.extend(std::iter::repeat_n(140usize, 12));
        lens.extend(std::iter::repeat_n(380usize, 8));
        lens.extend(std::iter::repeat_n(760usize, 6));
        lens.push(960usize);

        let ranges = plan_micro_batches(&lens, 8, 1_550);
        // Every index covered exactly once in order
        let mut cursor = 0usize;
        for r in &ranges {
            assert_eq!(r.start, cursor);
            assert!(!r.is_empty());
            assert!(r.len() <= 8);
            if r.len() > 1 {
                let padded_cost = r.len() * lens[r.end - 1];
                assert!(
                    padded_cost <= 1_550,
                    "batch {:?} exceeded padded budget: {} > 1550",
                    r,
                    padded_cost
                );
            }
            cursor = r.end;
        }
        assert_eq!(cursor, lens.len());
        // First short batch still packs 8 items efficiently
        assert_eq!(ranges[0].len(), 8);
        // 760-char passages run at most 2 per batch (not 8 = 6,080 chars!)
        for r in &ranges {
            if lens[r.end - 1] >= 760 {
                assert!(
                    r.len() <= 2,
                    "long 760+ char passages must run <=2 per micro-batch for <500ms preflight preemption, got {}",
                    r.len()
                );
            }
        }
    }
}
