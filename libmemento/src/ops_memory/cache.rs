//! Fingerprint-verified read-only tool output memoization.
//! Avoids re-running expensive inspections or dumping raw 15k-token outputs
//! when the underlying repository commit or file fingerprint has not changed.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use super::redact::redact_secrets;

const MAX_CACHE_ENTRIES: usize = 512;
const CACHE_FILENAME: &str = "tool_cache.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCacheEntry {
    pub cache_key: String,
    pub tool_name: String,
    pub args_key: String,
    pub repo: String,
    pub fingerprint: String,
    pub summary: String,
    pub raw_chars_avoided: usize,
    pub created_at: i64,
    pub expires_at: i64,
    pub hits: u64,
    pub redacted: bool,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct CacheDiskState {
    entries: HashMap<String, ToolCacheEntry>,
    total_hits: u64,
    total_chars_saved: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCacheStats {
    pub entries: usize,
    pub total_hits: u64,
    pub total_chars_saved: u64,
    pub estimated_tokens_saved: u64,
}

pub struct ToolCache {
    path: PathBuf,
    state: Mutex<CacheDiskState>,
}

impl ToolCache {
    pub fn empty(dir: &Path) -> Self {
        Self {
            path: dir.join(CACHE_FILENAME),
            state: Mutex::new(CacheDiskState::default()),
        }
    }

    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join(CACHE_FILENAME);
        let disk = if fs::symlink_metadata(&path).is_ok() {
            match fs::read(&path)
                .map_err(anyhow::Error::from)
                .and_then(|raw| {
                    serde_json::from_slice::<CacheDiskState>(&raw).map_err(anyhow::Error::from)
                }) {
                Ok(mut stored) => {
                    for entry in stored.entries.values_mut() {
                        entry.summary = redact_secrets(&entry.summary).0;
                    }
                    stored
                }
                Err(parse_err) => {
                    match super::quarantine_corrupt_json_file(&path) {
                        Ok(backup) => eprintln!(
                            "memento: quarantined unreadable {} to {} (starting empty): {parse_err}",
                            path.display(),
                            backup.display()
                        ),
                        Err(qerr) => eprintln!(
                            "memento: unreadable {} could not be quarantined ({qerr}); starting empty: {parse_err}",
                            path.display()
                        ),
                    }
                    CacheDiskState::default()
                }
            }
        } else {
            CacheDiskState::default()
        };
        Ok(Self {
            path,
            state: Mutex::new(disk),
        })
    }

    pub fn make_key(tool_name: &str, args_key: &str, repo: &str) -> String {
        format!(
            "{}|{}|{}",
            repo.trim().to_lowercase(),
            tool_name.trim().to_lowercase(),
            args_key.trim()
        )
    }

    pub fn get(
        &self,
        tool_name: &str,
        args_key: &str,
        repo: &str,
        expected_fingerprint: &str,
    ) -> Result<Option<ToolCacheEntry>> {
        let key = Self::make_key(tool_name, args_key, repo);
        let now = now_unix();
        let mut guard = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("tool cache lock poisoned"))?;
        let Some(entry) = guard.entries.get_mut(&key) else {
            return Ok(None);
        };
        if entry.expires_at > 0 && now > entry.expires_at {
            guard.entries.remove(&key);
            let _ = persist(&self.path, &guard);
            return Ok(None);
        }
        if entry.fingerprint != expected_fingerprint {
            return Ok(None);
        }
        entry.hits += 1;
        let saved = entry.raw_chars_avoided.max(entry.summary.len()) as u64;
        let cloned = entry.clone();
        guard.total_hits += 1;
        guard.total_chars_saved += saved;
        let _ = persist(&self.path, &guard);
        Ok(Some(cloned))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn put(
        &self,
        tool_name: &str,
        args_key: &str,
        repo: &str,
        fingerprint: &str,
        summary: &str,
        raw_chars_avoided: usize,
        ttl_seconds: i64,
    ) -> Result<ToolCacheEntry> {
        let (clean_summary, redacted) = redact_secrets(summary);
        let key = Self::make_key(tool_name, args_key, repo);
        let now = now_unix();
        let expires_at = if ttl_seconds > 0 {
            now.saturating_add(ttl_seconds)
        } else {
            0
        };
        let entry = ToolCacheEntry {
            cache_key: key.clone(),
            tool_name: tool_name.trim().to_owned(),
            args_key: args_key.trim().to_owned(),
            repo: repo.trim().to_owned(),
            fingerprint: fingerprint.trim().to_owned(),
            summary: clean_summary.chars().take(12_000).collect(),
            raw_chars_avoided,
            created_at: now,
            expires_at,
            hits: 0,
            redacted,
        };
        let mut guard = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("tool cache lock poisoned"))?;
        guard.entries.insert(key, entry.clone());
        // Evict oldest entries if over cap
        if guard.entries.len() > MAX_CACHE_ENTRIES {
            let mut order: Vec<(String, i64, u64)> = guard
                .entries
                .iter()
                .map(|(k, v)| (k.clone(), v.created_at, v.hits))
                .collect();
            order.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.1.cmp(&b.1)));
            let to_drop = guard.entries.len() - MAX_CACHE_ENTRIES;
            for (k, _, _) in order.into_iter().take(to_drop) {
                guard.entries.remove(&k);
            }
        }
        persist(&self.path, &guard)?;
        Ok(entry)
    }

    pub fn stats(&self) -> ToolCacheStats {
        let Ok(guard) = self.state.lock() else {
            return ToolCacheStats {
                entries: 0,
                total_hits: 0,
                total_chars_saved: 0,
                estimated_tokens_saved: 0,
            };
        };
        ToolCacheStats {
            entries: guard.entries.len(),
            total_hits: guard.total_hits,
            total_chars_saved: guard.total_chars_saved,
            estimated_tokens_saved: guard.total_chars_saved / 4,
        }
    }
}

fn persist(path: &Path, state: &CacheDiskState) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_vec(state)?)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tdd_0433_item2_unreadable_tool_cache_backs_up_and_errors() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cache_path = dir.path().join("tool_cache.json");
        let corrupt_payload = b"{broken tool cache json";
        fs::write(&cache_path, corrupt_payload)?;

        let cache = ToolCache::open(dir.path())?;
        assert_eq!(cache.stats().entries, 0);
        assert!(
            !cache_path.exists(),
            "Item 2/3: unreadable tool_cache.json must be moved to .corrupt-<date>"
        );
        let backups: Vec<_> = fs::read_dir(dir.path())?
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("tool_cache.json.corrupt-")
            })
            .collect();
        assert_eq!(
            backups.len(),
            1,
            "Item 2: expected .corrupt-<date> backup for unreadable tool_cache.json"
        );
        assert_eq!(fs::read(backups[0].path())?, corrupt_payload);
        Ok(())
    }

    #[test]
    fn tdd_0435_item3_corrupt_tool_cache_quarantined_once_and_boots_empty() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cache_path = dir.path().join("tool_cache.json");
        let corrupt_payload = b"{broken tool cache json";
        fs::write(&cache_path, corrupt_payload)?;

        // 1st open: moves corrupt cache aside and boots empty cleanly (never blocks ops/code/sessions!)
        let cache1 = ToolCache::open(dir.path())?;
        assert!(
            !cache_path.exists(),
            "Item 3: unreadable tool_cache.json must be moved out of the way after backup"
        );
        assert_eq!(cache1.stats().entries, 0);
        let backups1: Vec<_> = fs::read_dir(dir.path())?
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("tool_cache.json.corrupt-")
            })
            .collect();
        assert_eq!(backups1.len(), 1);
        assert_eq!(fs::read(backups1[0].path())?, corrupt_payload);
        drop(cache1);

        // 2nd open (restart): zero duplicate .corrupt copies
        let cache2 = ToolCache::open(dir.path())?;
        let backups2: Vec<_> = fs::read_dir(dir.path())?
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("tool_cache.json.corrupt-")
            })
            .collect();
        assert_eq!(backups2.len(), 1);
        cache2.put("t", "a", "r", "fp", "ok", 100, 3600)?;
        assert_eq!(cache2.stats().entries, 1);
        Ok(())
    }
}
