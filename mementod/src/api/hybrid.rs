//! Lock-free, mmap-backed Tantivy hybrid retrieval fused with Memento's learned
//! eigenvectors via Reciprocal Rank Fusion (RRF).

use anyhow::{Context, Result};
use libmemento::ops_memory::redact_secrets;
use libmemento::vault_search::{RefreshOptions, VaultIndex, SYNC_UPGRADE_NOTE_LIMIT};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, UNIX_EPOCH};
use tokio::sync::Semaphore;

use crate::manager::{DocumentRequest, DocumentResponse, QueryResponse, QueryResult};

pub const PREFIX: &str = "vault-lexical://";
const MAX_CONCURRENT_READERS: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
struct IndexStamp {
    meta_mtime_nanos: u128,
    meta_size: u64,
}

struct SharedIndex {
    index: Arc<VaultIndex>,
    root: PathBuf,
    stamp: IndexStamp,
}

#[derive(Clone)]
pub struct Hybrid {
    index_dir: PathBuf,
    semaphore: Arc<Semaphore>,
    shared: Arc<Mutex<SharedIndex>>,
    upgrade_in_flight: Arc<AtomicBool>,
}

impl Hybrid {
    /// Open a Tantivy vault index directory (keeps one warm mmap'd IndexReader in RAM).
    /// Outdated small vaults (<= 500 notes) refresh synchronously in milliseconds; large vaults
    /// open immediately (with defense-in-depth redaction on read) and refresh in a background
    /// thread so `mementod` binds its Unix socket without blocking.
    pub fn new(index_dir: PathBuf) -> Result<Self> {
        let index_dir = index_dir.canonicalize()?;
        let upgrade_in_flight = Arc::new(AtomicBool::new(false));
        let index = match VaultIndex::outdated_refresh_plan(&index_dir) {
            Some((root, opts, tracked_notes)) if tracked_notes <= SYNC_UPGRADE_NOTE_LIMIT => {
                let _ = VaultIndex::refresh_with_options(&index_dir, &root, &opts);
                VaultIndex::open(&index_dir)?
            }
            Some((root, opts, _)) => {
                let idx = VaultIndex::open(&index_dir)?;
                spawn_vault_upgrade(
                    index_dir.clone(),
                    root,
                    opts,
                    Arc::clone(&upgrade_in_flight),
                );
                idx
            }
            None => {
                let idx = VaultIndex::open(&index_dir)?;
                let _ = idx.garbage_collect_stale_files(std::time::Duration::from_secs(60));
                idx
            }
        };
        let root = index.root()?;
        let stamp = read_stamp(&index_dir);
        Ok(Self {
            index_dir,
            semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_READERS)),
            shared: Arc::new(Mutex::new(SharedIndex {
                index: Arc::new(index),
                root,
                stamp,
            })),
            upgrade_in_flight,
        })
    }

    fn current_index(&self) -> Result<(Arc<VaultIndex>, PathBuf)> {
        let latest = read_stamp(&self.index_dir);
        let mut guard = self
            .shared
            .lock()
            .map_err(|_| anyhow::anyhow!("hybrid vault lock poisoned"))?;
        if guard.stamp != latest {
            if guard.index.reload().is_ok() {
                let _ = guard
                    .index
                    .garbage_collect_stale_files(std::time::Duration::from_secs(60));
                if let Ok(root) = guard.index.root() {
                    guard.root = root;
                }
                guard.stamp = latest;
            } else if let Ok(reopened) = VaultIndex::open(&self.index_dir) {
                let root = reopened.root()?;
                guard.index = Arc::new(reopened);
                guard.root = root;
                guard.stamp = latest;
            }
        }
        if guard.index.is_outdated() {
            if let Some((root, opts, tracked_notes)) =
                VaultIndex::outdated_refresh_plan(&self.index_dir)
            {
                if tracked_notes <= SYNC_UPGRADE_NOTE_LIMIT
                    && !self.upgrade_in_flight.load(Ordering::Acquire)
                {
                    let _ = VaultIndex::refresh_with_options(&self.index_dir, &root, &opts);
                    if let Ok(reopened) = VaultIndex::open(&self.index_dir) {
                        let root = reopened.root()?;
                        guard.index = Arc::new(reopened);
                        guard.root = root;
                        guard.stamp = read_stamp(&self.index_dir);
                    }
                } else {
                    spawn_vault_upgrade(
                        self.index_dir.clone(),
                        root,
                        opts,
                        Arc::clone(&self.upgrade_in_flight),
                    );
                }
            }
        }
        Ok((Arc::clone(&guard.index), guard.root.clone()))
    }

    pub async fn search(
        &self,
        query: String,
        semantic_terms: Vec<(String, f64)>,
        limit: usize,
    ) -> Result<Vec<QueryResult>> {
        let permit = self
            .semaphore
            .clone()
            .try_acquire_owned()
            .context("vault lexical search busy")?;
        let engine = self.clone();
        let task = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let (index, _) = engine.current_index()?;
            let mut rows = index.search_hybrid_question(
                &query,
                &semantic_terms,
                limit.saturating_mul(2).clamp(6, 32),
            )?;
            rows.truncate(limit.clamp(1, 20));
            index.excerpts(&mut rows)?;
            Ok(rows
                .into_iter()
                .map(|row| {
                    let raw: String = row
                        .body_match
                        .as_deref()
                        .unwrap_or(&row.excerpt)
                        .chars()
                        .filter(|ch| *ch != '\u{e}' && *ch != '\u{f}')
                        .take(4_000)
                        .collect();
                    QueryResult {
                        content: redact_secrets(&raw).0,
                        score: row.score.unwrap_or_default(),
                        source_path: format!("{PREFIX}{}", row.path),
                        chunk_index: 0,
                    }
                })
                .collect())
        });
        tokio::time::timeout(Duration::from_secs(2), task).await??
    }

    pub async fn search_lexical_paged(
        &self,
        query: String,
        dir: Option<String>,
        subdir: Option<String>,
        tag: Option<String>,
        offset: usize,
        limit: usize,
    ) -> Result<(usize, Vec<libmemento::vault_search::Note>)> {
        let permit = self
            .semaphore
            .clone()
            .try_acquire_owned()
            .context("vault lexical search busy")?;
        let engine = self.clone();
        let task = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let (index, _) = engine.current_index()?;
            let filters = libmemento::vault_search::Filters {
                dir: dir.as_deref(),
                subdir: subdir.as_deref(),
                tag: tag.as_deref(),
                ..Default::default()
            };
            let mut paged =
                index.search_paged(&query, &filters, None, None, offset, Some(limit), false)?;
            index.excerpts(&mut paged.notes)?;
            Ok((paged.total, paged.notes))
        });
        tokio::time::timeout(Duration::from_secs(2), task).await??
    }

    pub async fn document(&self, request: DocumentRequest) -> Result<Option<DocumentResponse>> {
        let engine = self.clone();
        let permit = self
            .semaphore
            .clone()
            .try_acquire_owned()
            .context("vault lexical search busy")?;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let Some(relative) = request.source_path.strip_prefix(PREFIX) else {
                return Ok(None);
            };
            let rel = Path::new(relative);
            if relative.is_empty()
                || rel
                    .components()
                    .any(|part| !matches!(part, Component::Normal(_)))
            {
                return Ok(None);
            }
            let (index, root) = engine.current_index()?;
            let Some(note) = index.get(relative)? else {
                return Ok(None);
            };
            let file = root.join(rel);
            if file.canonicalize()? != file || file.metadata()?.len() > 256_000 {
                return Ok(None);
            }
            let text = redact_secrets(&std::fs::read_to_string(file)?).0;
            let total = text.chars().count();
            let offset = request.offset_chars.min(total);
            let content: String = text
                .chars()
                .skip(offset)
                .take(request.max_chars.clamp(1, 20_000))
                .collect();
            let returned = content.chars().count();
            let next = offset + returned;
            Ok(Some(DocumentResponse {
                source_path: request.source_path.clone(),
                title: Some(note.title),
                content,
                offset_chars: offset,
                returned_chars: returned,
                total_chars: total,
                has_more: next < total,
                next_offset_chars: (next < total).then_some(next),
            }))
        })
        .await?
    }
}

fn spawn_vault_upgrade(
    index_dir: PathBuf,
    root: PathBuf,
    opts: RefreshOptions,
    in_flight: Arc<AtomicBool>,
) {
    if in_flight
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("memento-vault-redact-migrate".into())
        .spawn(move || {
            if let Err(err) = VaultIndex::refresh_with_options(&index_dir, &root, &opts) {
                tracing::warn!(
                    "Background vault upgrade skipped/failed for {}: {err}",
                    index_dir.display()
                );
            }
            in_flight.store(false, Ordering::Release);
        });
}

fn read_stamp(index_dir: &Path) -> IndexStamp {
    let meta = index_dir.join("meta.json");
    let Ok(m) = std::fs::metadata(meta) else {
        return IndexStamp {
            meta_mtime_nanos: 0,
            meta_size: 0,
        };
    };
    let nanos = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    IndexStamp {
        meta_mtime_nanos: nanos,
        meta_size: m.len(),
    }
}

/// Fuse Memento semantic/graph results and eigenvector-boosted Tantivy results
/// using scale-free Reciprocal Rank Fusion (RRF) with canonical-source deduplication.
pub fn blend(response: &mut QueryResponse, lexical: Vec<QueryResult>, limit: usize) {
    if lexical.is_empty() || limit == 0 {
        return;
    }
    const RRF_K: f64 = 12.0;
    const SEMANTIC_WEIGHT: f64 = 1.45;
    const LEXICAL_WEIGHT: f64 = 1.55;

    let semantic = std::mem::take(&mut response.results);
    struct FusedEntry {
        result: QueryResult,
        rrf_score: f64,
        best_raw_score: f64,
        from_both: bool,
    }

    let mut entries: Vec<FusedEntry> = Vec::with_capacity(semantic.len() + lexical.len());

    for (rank, row) in semantic.into_iter().enumerate() {
        let vote = SEMANTIC_WEIGHT / (RRF_K + (rank + 1) as f64);
        let tiebreak = row.score.clamp(0.0, 1.0) * 0.015;
        entries.push(FusedEntry {
            best_raw_score: row.score.clamp(0.0, 1.0),
            rrf_score: vote + tiebreak,
            from_both: false,
            result: row,
        });
    }

    for (rank, row) in lexical.into_iter().enumerate() {
        let vote = LEXICAL_WEIGHT / (RRF_K + (rank + 1) as f64);
        let tiebreak = row.score.clamp(0.0, 1.0) * 0.015;
        if let Some(existing) = entries
            .iter_mut()
            .find(|entry| same_source(&entry.result, &row))
        {
            existing.rrf_score += vote + tiebreak + 0.03;
            existing.best_raw_score = existing.best_raw_score.max(row.score.clamp(0.0, 1.0));
            existing.from_both = true;
        } else {
            entries.push(FusedEntry {
                best_raw_score: row.score.clamp(0.0, 1.0),
                rrf_score: vote + tiebreak,
                from_both: false,
                result: row,
            });
        }
    }

    entries.sort_by(|a, b| {
        b.rrf_score
            .total_cmp(&a.rrf_score)
            .then_with(|| b.best_raw_score.total_cmp(&a.best_raw_score))
            .then_with(|| a.result.source_path.cmp(&b.result.source_path))
    });

    let max_rrf = entries
        .first()
        .map(|entry| entry.rrf_score)
        .unwrap_or(1.0)
        .max(1e-9);

    let mut picked = Vec::with_capacity(limit.min(entries.len()));
    for mut entry in entries.into_iter().take(limit) {
        let rel = (entry.rrf_score / max_rrf).clamp(0.0, 1.0);
        let consensus_boost = if entry.from_both { 0.08 } else { 0.0 };
        entry.result.score =
            (0.55 * entry.best_raw_score + 0.45 * rel + consensus_boost).clamp(0.0, 1.0);
        picked.push(entry.result);
    }

    if let Some(top) = picked.first() {
        let fused_conf = (top.score * 0.85).clamp(0.0, 0.96);
        response.confidence = response.confidence.max(fused_conf);
    }

    let no_semantic_answer = response.answer.trim().is_empty()
        || response
            .answer
            .starts_with("No relevant memories were found")
        || response.answer.starts_with("I could not match this query");
    if no_semantic_answer && !picked.is_empty() {
        let summary = picked
            .iter()
            .take(3)
            .map(|r| {
                let snippet: String = r.content.split_whitespace().collect::<Vec<_>>().join(" ");
                let short: String = snippet.chars().take(220).collect();
                format!("[{}] {}", r.source_path, short)
            })
            .collect::<Vec<_>>()
            .join("\n");
        response.answer = summary;
    }

    response.results = picked;
}

fn same_source(left: &QueryResult, right: &QueryResult) -> bool {
    left.source_path == right.source_path
        || [
            (&left.source_path, &right.source_path),
            (&right.source_path, &left.source_path),
        ]
        .into_iter()
        .any(|(lexical, other)| {
            lexical
                .strip_prefix(PREFIX)
                .is_some_and(|rel| Path::new(other).ends_with(rel))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_note_is_read_without_its_credentials() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("vault");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("acessos.md"), "# Acessos\n\nsenha: abacaxi2026\n").unwrap();
        let db = temp.path().join("vault.tantivy");
        VaultIndex::refresh(&db, &root).unwrap();
        let page = Hybrid::new(db)
            .unwrap()
            .document(DocumentRequest {
                source_path: format!("{PREFIX}acessos.md"),
                offset_chars: 16,
                max_chars: 100,
            })
            .await
            .unwrap()
            .unwrap();
        assert_eq!(page.content, ": [REDACTED_SECRET]\n");
        assert!(!page.has_more);
    }

    #[test]
    fn rrf_consensus_promotes_document_found_by_both_engines() {
        let mut resp = QueryResponse {
            answer: "No relevant memories were found for this query.".into(),
            confidence: 0.2,
            query_tokens: 2,
            key_concepts: vec![],
            results: vec![
                QueryResult {
                    content: "semantic top".into(),
                    score: 0.85,
                    source_path: "/vault/a.md".into(),
                    chunk_index: 0,
                },
                QueryResult {
                    content: "shared consensus".into(),
                    score: 0.78,
                    source_path: "/vault/shared.md".into(),
                    chunk_index: 0,
                },
            ],
        };
        let lexical = vec![
            QueryResult {
                content: "lexical top".into(),
                score: 0.90,
                source_path: "vault-lexical://b.md".into(),
                chunk_index: 0,
            },
            QueryResult {
                content: "shared consensus excerpt".into(),
                score: 0.88,
                source_path: "vault-lexical://shared.md".into(),
                chunk_index: 0,
            },
        ];

        blend(&mut resp, lexical, 3);

        assert_eq!(resp.results.len(), 3);
        assert_eq!(resp.results[0].source_path, "/vault/shared.md");
        assert!(resp.confidence > 0.7);
        assert!(!resp.answer.starts_with("No relevant memories"));
    }
}
