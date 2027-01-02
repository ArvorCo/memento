//! Opt-in local model catalog, offline cache detection, and progress-reporting downloads (Item 10).
//!
//! Memento NEVER silently downloads ~1 GB of ML weights on first search:
//! - If local model files are not yet present in `models/fastembed` (and `MEMENTO_AUTO_DOWNLOAD=1`
//!   is not set), code search runs immediately in fast pure-BM25 mode with zero network I/O and a
//!   concise notice pointing to `memento models download`.
//! - Once the user accepts and runs `memento models download [--json]`, files download into the
//!   standard `hf-hub` cache layout with exact byte sizes and structured JSON progress events,
//!   and the running daemon automatically activates hybrid semantic search on the next query.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use hf_hub::api::sync::ApiBuilder;
use hf_hub::api::Progress;
use hf_hub::Cache;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy)]
pub struct ModelFileSpec {
    pub repo_id: &'static str,
    pub filename: &'static str,
    pub estimated_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub role: &'static str,
    pub description: &'static str,
    pub default_for_platform: bool,
    pub estimated_bytes: u64,
    pub files: &'static [ModelFileSpec],
}

const QWEN3_EMBED_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        repo_id: "Qwen/Qwen3-Embedding-0.6B-GGUF",
        filename: "Qwen3-Embedding-0.6B-Q8_0.gguf",
        estimated_bytes: 639_446_688,
    },
    ModelFileSpec {
        repo_id: "Qwen/Qwen3-Embedding-0.6B",
        filename: "tokenizer.json",
        estimated_bytes: 11_422_654,
    },
];

const E5_BASE_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        repo_id: "intfloat/multilingual-e5-base",
        filename: "onnx/model.onnx",
        estimated_bytes: 1_110_000_000,
    },
    ModelFileSpec {
        repo_id: "intfloat/multilingual-e5-base",
        filename: "tokenizer.json",
        estimated_bytes: 17_100_000,
    },
    ModelFileSpec {
        repo_id: "intfloat/multilingual-e5-base",
        filename: "config.json",
        estimated_bytes: 700,
    },
    ModelFileSpec {
        repo_id: "intfloat/multilingual-e5-base",
        filename: "tokenizer_config.json",
        estimated_bytes: 500,
    },
    ModelFileSpec {
        repo_id: "intfloat/multilingual-e5-base",
        filename: "special_tokens_map.json",
        estimated_bytes: 300,
    },
];

const TRANSLATOR_ROMANCE_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        repo_id: "Xenova/opus-mt-ROMANCE-en",
        filename: "config.json",
        estimated_bytes: 1_400,
    },
    ModelFileSpec {
        repo_id: "Xenova/opus-mt-ROMANCE-en",
        filename: "tokenizer.json",
        estimated_bytes: 3_600_000,
    },
    ModelFileSpec {
        repo_id: "Xenova/opus-mt-ROMANCE-en",
        filename: "onnx/encoder_model_quantized.onnx",
        estimated_bytes: 50_000_000,
    },
    ModelFileSpec {
        repo_id: "Xenova/opus-mt-ROMANCE-en",
        filename: "onnx/decoder_model_quantized.onnx",
        estimated_bytes: 50_000_000,
    },
    ModelFileSpec {
        repo_id: "Xenova/opus-mt-ROMANCE-en",
        filename: "onnx/decoder_with_past_model_quantized.onnx",
        estimated_bytes: 47_000_000,
    },
];

const TRANSLATOR_MUL_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        repo_id: "Xenova/opus-mt-mul-en",
        filename: "config.json",
        estimated_bytes: 1_400,
    },
    ModelFileSpec {
        repo_id: "Xenova/opus-mt-mul-en",
        filename: "tokenizer.json",
        estimated_bytes: 3_200_000,
    },
    ModelFileSpec {
        repo_id: "Xenova/opus-mt-mul-en",
        filename: "onnx/encoder_model_quantized.onnx",
        estimated_bytes: 38_000_000,
    },
    ModelFileSpec {
        repo_id: "Xenova/opus-mt-mul-en",
        filename: "onnx/decoder_model_quantized.onnx",
        estimated_bytes: 38_000_000,
    },
    ModelFileSpec {
        repo_id: "Xenova/opus-mt-mul-en",
        filename: "onnx/decoder_with_past_model_quantized.onnx",
        estimated_bytes: 36_000_000,
    },
];

const QWEN3_RERANKER_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        repo_id: "mradermacher/Qwen3-Reranker-0.6B-GGUF",
        filename: "Qwen3-Reranker-0.6B.Q4_K_M.gguf",
        estimated_bytes: 396_705_472,
    },
    ModelFileSpec {
        repo_id: "Qwen/Qwen3-Reranker-0.6B",
        filename: "tokenizer.json",
        estimated_bytes: 11_422_654,
    },
];

/// Return the canonical catalog of local models managed by Memento.
pub fn model_catalog() -> Vec<ModelSpec> {
    let qwen_default = cfg!(any(feature = "metal", not(feature = "onnx")));
    let onnx_enabled = cfg!(feature = "onnx");
    vec![
        ModelSpec {
            id: "qwen3-embedding",
            role: "embedder",
            description:
                "Qwen3-Embedding-0.6B (Q8_0, 512-dim, code + 100+ languages, Metal GPU/CPU)",
            default_for_platform: qwen_default,
            estimated_bytes: QWEN3_EMBED_FILES.iter().map(|f| f.estimated_bytes).sum(),
            files: QWEN3_EMBED_FILES,
        },
        ModelSpec {
            id: "multilingual-e5-base",
            role: "embedder",
            description: "Multilingual E5-base (ONNX CPU, 100 languages)",
            default_for_platform: !qwen_default,
            estimated_bytes: E5_BASE_FILES.iter().map(|f| f.estimated_bytes).sum(),
            files: E5_BASE_FILES,
        },
        ModelSpec {
            id: "translator-romance",
            role: "translator",
            description: "MarianMT Romance->English INT8 local query translator (PT/ES/FR/IT)",
            default_for_platform: onnx_enabled,
            estimated_bytes: TRANSLATOR_ROMANCE_FILES
                .iter()
                .map(|f| f.estimated_bytes)
                .sum(),
            files: TRANSLATOR_ROMANCE_FILES,
        },
        ModelSpec {
            id: "translator-mul",
            role: "translator",
            description: "MarianMT Multilingual->English INT8 local query translator (other langs)",
            default_for_platform: false,
            estimated_bytes: TRANSLATOR_MUL_FILES.iter().map(|f| f.estimated_bytes).sum(),
            files: TRANSLATOR_MUL_FILES,
        },
        ModelSpec {
            id: "qwen3-reranker",
            role: "reranker",
            description: "Optional Qwen3-Reranker-0.6B (Q4_K_M, opt-in cross-encoder reranker)",
            default_for_platform: false,
            estimated_bytes: QWEN3_RERANKER_FILES.iter().map(|f| f.estimated_bytes).sum(),
            files: QWEN3_RERANKER_FILES,
        },
    ]
}

/// Resolve the model cache directory for a given Memento `data_dir` (honoring `MEMENTO_MODELS_DIR`).
pub fn cache_dir_for_data_dir(data_dir: &Path) -> PathBuf {
    if let Ok(custom) = std::env::var("MEMENTO_MODELS_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    data_dir.join("models").join("fastembed")
}

/// Return the first active env var forcing no-download / BM25-only / offline mode, if any.
pub fn active_no_download_var() -> Option<&'static str> {
    for var in [
        "MEMENTO_NO_DOWNLOAD",
        "MEMENTO_BM25_ONLY",
        "MEMENTO_OFFLINE",
    ] {
        if matches!(
            std::env::var(var)
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes"
        ) {
            return Some(var);
        }
    }
    None
}

/// True when the user explicitly forced BM25-only / offline / no-download mode via env var.
pub fn is_no_download_mode() -> bool {
    active_no_download_var().is_some()
}

/// True ONLY when automatic silent model downloads have been explicitly enabled via env var
/// (`MEMENTO_AUTO_DOWNLOAD=1`). Defaults to `false` so fresh installations never download ~1 GB
/// without user consent.
pub fn is_auto_download_allowed() -> bool {
    if is_no_download_mode() {
        return false;
    }
    matches!(
        std::env::var("MEMENTO_AUTO_DOWNLOAD")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes"
    )
}

/// Pure local-filesystem cache lookup in `hf-hub`'s cache layout (`models--org--repo/snapshots/*`).
/// Performs ZERO network I/O.
pub fn cached_hf_file(cache_dir: &Path, repo_id: &str, filename: &str) -> Option<PathBuf> {
    if !cache_dir.is_dir() {
        return None;
    }
    let cache = Cache::new(cache_dir.to_path_buf());
    if let Some(p) = cache.model(repo_id.to_owned()).get(filename) {
        if p.is_file() {
            return Some(p);
        }
    }
    // Fallback: inspect any existing snapshot directory directly in case refs/main is missing
    let folder = format!("models--{}", repo_id.replace('/', "--"));
    let snaps = cache_dir.join(folder).join("snapshots");
    if let Ok(entries) = fs::read_dir(snaps) {
        for entry in entries.flatten() {
            let candidate = entry.path().join(filename);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Return true if EVERY file of `spec` is already present in `cache_dir` (zero network).
pub fn is_model_installed(cache_dir: &Path, spec: &ModelSpec) -> bool {
    spec.files
        .iter()
        .all(|f| cached_hf_file(cache_dir, f.repo_id, f.filename).is_some())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    pub id: String,
    pub role: String,
    pub description: String,
    pub default_for_platform: bool,
    pub installed: bool,
    pub estimated_bytes: u64,
    pub downloaded_bytes: u64,
    pub missing_files: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsStatusReport {
    pub mode: String,
    pub cache_dir: String,
    pub auto_download: bool,
    pub no_download_mode: bool,
    pub default_estimated_bytes: u64,
    pub default_remaining_bytes: u64,
    pub models: Vec<ModelStatus>,
}

/// Inspect local model cache status offline (zero network I/O).
pub fn inspect_models_status(cache_dir: &Path) -> ModelsStatusReport {
    let catalog = model_catalog();
    let mut models = Vec::with_capacity(catalog.len());
    let mut default_embedder_installed = false;
    let mut default_estimated_bytes = 0u64;
    let mut default_remaining_bytes = 0u64;

    for spec in &catalog {
        let mut downloaded = 0u64;
        let mut missing = Vec::new();
        for f in spec.files {
            if let Some(p) = cached_hf_file(cache_dir, f.repo_id, f.filename) {
                downloaded += fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            } else {
                missing.push(format!("{}/{}", f.repo_id, f.filename));
            }
        }
        let installed = missing.is_empty();
        if spec.default_for_platform {
            default_estimated_bytes += spec.estimated_bytes;
            if !installed {
                default_remaining_bytes += spec.estimated_bytes.saturating_sub(downloaded);
            }
            if spec.role == "embedder" && installed {
                default_embedder_installed = true;
            }
        }
        models.push(ModelStatus {
            id: spec.id.to_owned(),
            role: spec.role.to_owned(),
            description: spec.description.to_owned(),
            default_for_platform: spec.default_for_platform,
            installed,
            estimated_bytes: spec.estimated_bytes,
            downloaded_bytes: downloaded,
            missing_files: missing,
        });
    }

    let no_dl = is_no_download_mode();
    let mode = if default_embedder_installed && !no_dl && !super::embedder::is_embed_disabled_env()
    {
        "hybrid".to_owned()
    } else {
        "bm25_only".to_owned()
    };

    ModelsStatusReport {
        mode,
        cache_dir: cache_dir.display().to_string(),
        auto_download: is_auto_download_allowed(),
        no_download_mode: no_dl,
        default_estimated_bytes,
        default_remaining_bytes,
        models,
    }
}

/// Select models matching `selector` (`default`, `embedder`, `translator`, `all`, or exact model ID).
pub fn select_models(selector: &str) -> Result<Vec<ModelSpec>> {
    let catalog = model_catalog();
    let norm = selector.trim().to_ascii_lowercase();
    let selected: Vec<ModelSpec> = match norm.as_str() {
        "" | "default" => catalog
            .into_iter()
            .filter(|m| m.default_for_platform)
            .collect(),
        "embedder" => catalog
            .into_iter()
            .filter(|m| m.role == "embedder" && m.default_for_platform)
            .collect(),
        "translator" | "translators" => catalog
            .into_iter()
            .filter(|m| m.role == "translator")
            .collect(),
        "all" => catalog
            .into_iter()
            .filter(|m| {
                m.default_for_platform || m.role == "translator" || m.id == "qwen3-reranker"
            })
            .collect(),
        other => catalog.into_iter().filter(|m| m.id == other).collect(),
    };
    if selected.is_empty() {
        bail!(
            "unknown model selector `{selector}`; valid values: default, embedder, translator, all, qwen3-embedding, multilingual-e5-base, translator-romance, translator-mul, qwen3-reranker"
        );
    }
    Ok(selected)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum DownloadEvent {
    Plan {
        cache_dir: String,
        models: Vec<String>,
        total_files: usize,
        cached_files: usize,
        estimated_bytes: u64,
        remaining_estimated_bytes: u64,
        dry_run: bool,
    },
    FileStart {
        model: String,
        repo_id: String,
        filename: String,
        file_index: usize,
        total_files: usize,
        bytes_total: u64,
    },
    Progress {
        model: String,
        filename: String,
        bytes_downloaded: u64,
        bytes_total: u64,
        percent: f64,
        overall_bytes_downloaded: u64,
        overall_bytes_total: u64,
    },
    FileDone {
        model: String,
        filename: String,
        bytes_downloaded: u64,
        cached: bool,
        path: String,
    },
    Complete {
        models_ready: Vec<String>,
        downloaded_bytes: u64,
        total_bytes: u64,
        elapsed_ms: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadSummary {
    pub cache_dir: String,
    pub models_ready: Vec<String>,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub dry_run: bool,
}

/// Build a pure-offline `DownloadEvent::Plan` (ZERO network I/O) for previewing or consent gating.
pub fn plan_models_download(
    cache_dir: &Path,
    selector: &str,
    dry_run: bool,
) -> Result<DownloadEvent> {
    let specs = select_models(selector)?;
    let mut estimated_bytes = 0u64;
    let mut remaining_estimated_bytes = 0u64;
    let mut cached_files = 0usize;
    let mut total_files = 0usize;

    for spec in &specs {
        for f in spec.files {
            total_files += 1;
            estimated_bytes += f.estimated_bytes;
            if cached_hf_file(cache_dir, f.repo_id, f.filename).is_some() {
                cached_files += 1;
            } else {
                remaining_estimated_bytes += f.estimated_bytes;
            }
        }
    }

    Ok(DownloadEvent::Plan {
        cache_dir: cache_dir.display().to_string(),
        models: specs.iter().map(|s| s.id.to_owned()).collect(),
        total_files,
        cached_files,
        estimated_bytes,
        remaining_estimated_bytes,
        dry_run,
    })
}

/// Download selected models with real-time byte-level progress events (or preview plan when `dry_run=true`).
pub fn download_models_with_progress<F>(
    cache_dir: &Path,
    selector: &str,
    dry_run: bool,
    on_event: F,
) -> Result<DownloadSummary>
where
    F: FnMut(DownloadEvent),
{
    download_models_with_progress_opts(cache_dir, selector, dry_run, true, on_event)
}

/// Same as `download_models_with_progress`, allowing callers that already emitted `Plan` (e.g.
/// interactive confirmation prompt) to suppress a duplicate `Plan` event.
pub fn download_models_with_progress_opts<F>(
    cache_dir: &Path,
    selector: &str,
    dry_run: bool,
    emit_plan: bool,
    mut on_event: F,
) -> Result<DownloadSummary>
where
    F: FnMut(DownloadEvent),
{
    let started = Instant::now();
    let specs = select_models(selector)?;
    let mut flat_files: Vec<(&'static str, ModelFileSpec, Option<PathBuf>)> = Vec::new();
    let mut estimated_bytes = 0u64;
    let mut remaining_estimated_bytes = 0u64;
    let mut cached_files = 0usize;

    for spec in &specs {
        for f in spec.files {
            estimated_bytes += f.estimated_bytes;
            let cached = cached_hf_file(cache_dir, f.repo_id, f.filename);
            if cached.is_some() {
                cached_files += 1;
            } else {
                remaining_estimated_bytes += f.estimated_bytes;
            }
            flat_files.push((spec.id, *f, cached));
        }
    }

    let model_ids: Vec<String> = specs.iter().map(|s| s.id.to_owned()).collect();
    let total_files = flat_files.len();
    if emit_plan {
        on_event(DownloadEvent::Plan {
            cache_dir: cache_dir.display().to_string(),
            models: model_ids.clone(),
            total_files,
            cached_files,
            estimated_bytes,
            remaining_estimated_bytes,
            dry_run,
        });
    }

    if dry_run {
        return Ok(DownloadSummary {
            cache_dir: cache_dir.display().to_string(),
            models_ready: specs
                .iter()
                .filter(|s| is_model_installed(cache_dir, s))
                .map(|s| s.id.to_owned())
                .collect(),
            downloaded_bytes: 0,
            total_bytes: estimated_bytes,
            dry_run: true,
        });
    }

    fs::create_dir_all(cache_dir)
        .with_context(|| format!("create model cache dir {}", cache_dir.display()))?;
    let api = ApiBuilder::new()
        .with_cache_dir(cache_dir.to_path_buf())
        .with_progress(false)
        .build()
        .context("initialize hf-hub API client")?;

    let mut total_bytes = 0u64;
    let mut newly_downloaded = 0u64;
    let overall_est = remaining_estimated_bytes.max(1);

    for (idx, (model_id, fspec, cached_opt)) in flat_files.into_iter().enumerate() {
        if let Some(existing) = cached_opt {
            let sz = fs::metadata(&existing).map(|m| m.len()).unwrap_or(0);
            total_bytes += sz;
            on_event(DownloadEvent::FileDone {
                model: model_id.to_owned(),
                filename: fspec.filename.to_owned(),
                bytes_downloaded: sz,
                cached: true,
                path: existing.display().to_string(),
            });
            continue;
        }

        struct Bridge<'a, CB> {
            model: &'static str,
            repo_id: &'static str,
            filename: &'static str,
            file_index: usize,
            total_files: usize,
            file_total: u64,
            file_done: u64,
            last_emitted_done: u64,
            last_emit: Instant,
            overall_base: u64,
            overall_total: u64,
            cb: &'a mut CB,
        }

        impl<CB: FnMut(DownloadEvent)> Progress for Bridge<'_, CB> {
            fn init(&mut self, size: usize, _filename: &str) {
                self.file_total = size as u64;
                (self.cb)(DownloadEvent::FileStart {
                    model: self.model.to_owned(),
                    repo_id: self.repo_id.to_owned(),
                    filename: self.filename.to_owned(),
                    file_index: self.file_index,
                    total_files: self.total_files,
                    bytes_total: self.file_total,
                });
            }

            fn update(&mut self, size: usize) {
                self.file_done = self.file_done.saturating_add(size as u64);
                let delta = self.file_done.saturating_sub(self.last_emitted_done);
                if delta >= 1_048_576 || self.last_emit.elapsed().as_millis() >= 250 {
                    self.last_emitted_done = self.file_done;
                    self.last_emit = Instant::now();
                    let pct = if self.file_total > 0 {
                        ((self.file_done as f64 / self.file_total as f64) * 100.0).min(100.0)
                    } else {
                        0.0
                    };
                    (self.cb)(DownloadEvent::Progress {
                        model: self.model.to_owned(),
                        filename: self.filename.to_owned(),
                        bytes_downloaded: self.file_done,
                        bytes_total: self.file_total,
                        percent: (pct * 10.0).round() / 10.0,
                        overall_bytes_downloaded: self.overall_base + self.file_done,
                        overall_bytes_total: self
                            .overall_total
                            .max(self.overall_base + self.file_total),
                    });
                }
            }

            fn finish(&mut self) {}
        }

        let repo = api.model(fspec.repo_id.to_owned());
        let bridge = Bridge {
            model: model_id,
            repo_id: fspec.repo_id,
            filename: fspec.filename,
            file_index: idx + 1,
            total_files,
            file_total: fspec.estimated_bytes,
            file_done: 0,
            last_emitted_done: 0,
            last_emit: Instant::now(),
            overall_base: newly_downloaded,
            overall_total: overall_est,
            cb: &mut on_event,
        };
        let path = repo
            .download_with_progress(fspec.filename, bridge)
            .with_context(|| format!("download {}/{}", fspec.repo_id, fspec.filename))?;
        let sz = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        total_bytes += sz;
        newly_downloaded += sz;
        on_event(DownloadEvent::FileDone {
            model: model_id.to_owned(),
            filename: fspec.filename.to_owned(),
            bytes_downloaded: sz,
            cached: false,
            path: path.display().to_string(),
        });
    }

    on_event(DownloadEvent::Complete {
        models_ready: model_ids.clone(),
        downloaded_bytes: newly_downloaded,
        total_bytes,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
    });

    Ok(DownloadSummary {
        cache_dir: cache_dir.display().to_string(),
        models_ready: model_ids,
        downloaded_bytes: newly_downloaded,
        total_bytes,
        dry_run: false,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrunedModelItem {
    pub repo_id: String,
    pub path: String,
    pub bytes: u64,
    pub removed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsPruneReport {
    pub cache_dir: String,
    pub dry_run: bool,
    pub pruned_count: usize,
    pub freed_bytes: u64,
    pub kept_repos: Vec<String>,
    pub pruned: Vec<PrunedModelItem>,
}

fn dir_size_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Ok(meta) = fs::symlink_metadata(&p) {
                if meta.is_dir() {
                    total = total.saturating_add(dir_size_bytes(&p));
                } else {
                    total = total.saturating_add(meta.len());
                }
            }
        }
    }
    total
}

/// Remove legacy or non-default HuggingFace model cache directories (`models--<org>--<repo>`)
/// from `cache_dir`, reclaiming disk space (e.g. legacy `multilingual-e5-base` and
/// `translator-mul`) while keeping all default platform models and any explicitly configured
/// env-override model repos intact.
pub fn prune_unused_models(cache_dir: &Path, dry_run: bool) -> Result<ModelsPruneReport> {
    let catalog = model_catalog();
    let mut keep_folders: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut kept_repos: Vec<String> = Vec::new();
    for spec in &catalog {
        if spec.default_for_platform {
            for f in spec.files {
                let folder = format!("models--{}", f.repo_id.replace('/', "--"));
                if keep_folders.insert(folder) {
                    kept_repos.push(f.repo_id.to_owned());
                }
            }
        }
    }
    // Preserve any model explicitly pinned via environment variables
    if let Ok(emb) = std::env::var("MEMENTO_EMBED_MODEL") {
        let lower = emb.trim().to_ascii_lowercase();
        for spec in &catalog {
            if spec.id.eq_ignore_ascii_case(&lower)
                || (lower.contains("e5-base") && spec.id == "multilingual-e5-base")
            {
                for f in spec.files {
                    let folder = format!("models--{}", f.repo_id.replace('/', "--"));
                    if keep_folders.insert(folder) {
                        kept_repos.push(f.repo_id.to_owned());
                    }
                }
            }
        }
    }
    if let Ok(tr) = std::env::var("MEMENTO_TRANSLATE_MODEL") {
        let t = tr.trim();
        if !t.is_empty() {
            let folder = format!("models--{}", t.replace('/', "--"));
            if keep_folders.insert(folder) {
                kept_repos.push(t.to_owned());
            }
        }
    }
    if let Ok(rr) = std::env::var("MEMENTO_RERANK_MODEL") {
        if !rr.trim().is_empty() {
            for spec in &catalog {
                if spec.role == "reranker" {
                    for f in spec.files {
                        let folder = format!("models--{}", f.repo_id.replace('/', "--"));
                        if keep_folders.insert(folder) {
                            kept_repos.push(f.repo_id.to_owned());
                        }
                    }
                }
            }
        }
    }
    kept_repos.sort();

    let mut pruned = Vec::new();
    let mut freed_bytes = 0u64;
    if cache_dir.is_dir() {
        let mut entries: Vec<_> = fs::read_dir(cache_dir)?.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with("models--") || keep_folders.contains(&name) {
                continue;
            }
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let bytes = dir_size_bytes(&path);
            let repo_id = name.trim_start_matches("models--").replacen("--", "/", 1);
            let removed = if dry_run {
                false
            } else {
                fs::remove_dir_all(&path)
                    .with_context(|| format!("remove legacy model cache {}", path.display()))?;
                true
            };
            freed_bytes = freed_bytes.saturating_add(bytes);
            pruned.push(PrunedModelItem {
                repo_id,
                path: path.display().to_string(),
                bytes,
                removed,
            });
        }
    }

    Ok(ModelsPruneReport {
        cache_dir: cache_dir.display().to_string(),
        dry_run,
        pruned_count: pruned.len(),
        freed_bytes,
        kept_repos,
        pruned,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn tdd_046_item10_empty_cache_reports_bm25_only_and_dry_run_plan_without_network() -> Result<()>
    {
        let dir = tempdir()?;
        let report = inspect_models_status(dir.path());
        assert_eq!(report.mode, "bm25_only");
        assert!(
            report.default_estimated_bytes > 500_000_000,
            "default bundle estimate should be >500MB, got {}",
            report.default_estimated_bytes
        );
        assert!(report.models.iter().all(|m| !m.installed));

        let mut events = Vec::new();
        let summary = download_models_with_progress(dir.path(), "default", true, |ev| {
            events.push(ev);
        })?;
        assert!(summary.dry_run);
        assert_eq!(summary.downloaded_bytes, 0);
        assert!(
            matches!(
                events.first(),
                Some(DownloadEvent::Plan { dry_run: true, .. })
            ),
            "dry-run must emit Plan event with size metadata"
        );
        // Directory must remain completely empty (zero files downloaded!)
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
        Ok(())
    }

    #[test]
    fn tdd_0500_models_prune_removes_legacy_and_keeps_default_platform_models() -> Result<()> {
        let dir = tempdir()?;
        let default_repo = model_catalog()
            .into_iter()
            .find(|m| m.default_for_platform)
            .expect("platform default model")
            .files[0]
            .repo_id;
        let keep_dir = dir
            .path()
            .join(format!("models--{}", default_repo.replace('/', "--")))
            .join("snapshots/abc");
        let legacy_e5 = dir
            .path()
            .join("models--intfloat--multilingual-e5-base")
            .join("snapshots/old");
        let legacy_mul = dir
            .path()
            .join("models--Xenova--opus-mt-mul-en")
            .join("snapshots/old");
        fs::create_dir_all(&keep_dir)?;
        fs::create_dir_all(&legacy_e5)?;
        fs::create_dir_all(&legacy_mul)?;
        fs::write(keep_dir.join("model.bin"), vec![1u8; 64])?;
        fs::write(legacy_e5.join("model.onnx"), vec![2u8; 4096])?;
        fs::write(legacy_mul.join("encoder.onnx"), vec![3u8; 2048])?;

        // Dry run reports legacy dirs without deleting them
        let dry = prune_unused_models(dir.path(), true)?;
        assert!(dry.dry_run);
        assert!(dry
            .pruned
            .iter()
            .any(|p| p.repo_id == "Xenova/opus-mt-mul-en"));
        assert!(dry.freed_bytes >= 2048);
        assert!(legacy_mul.exists(), "dry-run must not delete files");

        // Real prune deletes legacy dirs while keeping default platform model
        let real = prune_unused_models(dir.path(), false)?;
        assert!(!real.dry_run);
        assert!(real.pruned.iter().all(|p| p.removed));
        assert!(
            !legacy_mul.exists(),
            "legacy translator-mul must be deleted"
        );
        assert!(keep_dir.exists(), "default platform model must be kept");
        Ok(())
    }
}
