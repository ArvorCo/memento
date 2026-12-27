//! Default tracing filter and bounded log rotation (`3 × 20 MiB` by default).
//!
//! Keeps `RUST_LOG` as highest priority while silencing noisy third-party PDF parser
//! warnings (`lopdf`, `pdf_extract`) in the default filter. Supports both:
//! - Direct rotating file output (`--log-file` / `MEMENTO_LOG_FILE`)
//! - Safe in-place copy-truncate rotation for externally attached append logs (e.g.
//!   `launchd.log` managed by `StandardOutPath`/`StandardErrorPath`).

use std::fs::{self, File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::EnvFilter;

/// Default log filter when `RUST_LOG` is unset. Silences noisy PDF parser warnings
/// (`lopdf`, `pdf_extract`) while preserving `info` logs for Memento itself.
pub const DEFAULT_LOG_FILTER: &str = "info,lopdf=error,pdf_extract=error";

/// Default maximum size per log file before rotation (20 MiB).
pub const DEFAULT_LOG_MAX_BYTES: u64 = 20 * 1024 * 1024;

/// Default number of rotated backup files to retain (`.1` .. `.3`).
pub const DEFAULT_LOG_BACKUPS: usize = 3;

/// Build the tracing `EnvFilter`, giving `RUST_LOG` top priority and falling back to
/// [`DEFAULT_LOG_FILTER`].
pub fn build_env_filter(rust_log_override: Option<&str>) -> EnvFilter {
    if let Some(raw) = rust_log_override {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if let Ok(filter) = EnvFilter::try_new(trimmed) {
                return filter;
            }
        }
    }
    EnvFilter::new(DEFAULT_LOG_FILTER)
}

/// Build the tracing `EnvFilter` from the process environment (`RUST_LOG`), falling back to
/// [`DEFAULT_LOG_FILTER`].
pub fn env_filter_from_env() -> EnvFilter {
    let raw = std::env::var("RUST_LOG").ok();
    build_env_filter(raw.as_deref())
}

/// Read configured rotation limits from `MEMENTO_LOG_MAX_BYTES` and `MEMENTO_LOG_BACKUPS`,
/// falling back to `20 MiB` and `3` backups.
pub fn rotation_config_from_env() -> (u64, usize) {
    let max_bytes = std::env::var("MEMENTO_LOG_MAX_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n >= 1024)
        .unwrap_or(DEFAULT_LOG_MAX_BYTES);
    let max_backups = std::env::var("MEMENTO_LOG_BACKUPS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_LOG_BACKUPS);
    (max_bytes, max_backups)
}

fn backup_path(base: &Path, index: usize) -> PathBuf {
    let mut os = base.as_os_str().to_os_string();
    os.push(format!(".{index}"));
    PathBuf::from(os)
}

fn shift_backups(base: &Path, max_backups: usize) -> io::Result<()> {
    if max_backups == 0 {
        return Ok(());
    }
    let oldest = backup_path(base, max_backups);
    if oldest.exists() {
        let _ = fs::remove_file(&oldest);
    }
    for idx in (1..max_backups).rev() {
        let src = backup_path(base, idx);
        let dst = backup_path(base, idx + 1);
        if src.exists() {
            fs::rename(&src, &dst)?;
        }
    }
    Ok(())
}

/// Copy at most the final `max_bytes` of `src` to `dst_tmp`, then atomically rename to `dst`.
/// Capping to `max_bytes` ensures rotating a previously huge unrotated log never spikes disk
/// usage or leaves a backup larger than the configured cap.
fn copy_tail_capped(src: &Path, dst: &Path, max_bytes: u64) -> io::Result<()> {
    let mut reader = File::open(src)?;
    let len = reader.metadata()?.len();
    if len > max_bytes {
        reader.seek(SeekFrom::End(-(max_bytes as i64)))?;
    }
    let tmp = backup_path(dst, 0);
    let mut writer = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp)?;
    io::copy(&mut reader, &mut writer)?;
    writer.flush()?;
    drop(writer);
    fs::rename(&tmp, dst)?;
    Ok(())
}

/// Rotate an externally-opened append log (such as `launchd.log`) in place using
/// copy-truncate when its size reaches `max_bytes`.
///
/// Returns `Ok(true)` if rotation happened, `Ok(false)` if the file does not exist or is
/// still below `max_bytes`.
pub fn rotate_in_place_if_needed(
    path: &Path,
    max_bytes: u64,
    max_backups: usize,
) -> io::Result<bool> {
    let meta = match fs::metadata(path) {
        Ok(m) if m.is_file() => m,
        Ok(_) => return Ok(false),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    if meta.len() < max_bytes {
        return Ok(false);
    }
    if max_backups > 0 {
        shift_backups(path, max_backups)?;
        let first_backup = backup_path(path, 1);
        copy_tail_capped(path, &first_backup, max_bytes)?;
    }
    let file = OpenOptions::new().write(true).open(path)?;
    file.set_len(0)?;
    Ok(true)
}

/// Thread-safe rotating file writer implementing [`tracing_subscriber::fmt::MakeWriter`].
#[derive(Clone)]
pub struct RotatingLogWriter {
    inner: Arc<Mutex<RotatingState>>,
}

struct RotatingState {
    path: PathBuf,
    max_bytes: u64,
    max_backups: usize,
    file: File,
    current_len: u64,
}

impl RotatingLogWriter {
    pub fn open(path: PathBuf, max_bytes: u64, max_backups: usize) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let current_len = file.metadata()?.len();
        let mut state = RotatingState {
            path,
            max_bytes: max_bytes.max(1024),
            max_backups,
            file,
            current_len,
        };
        if state.current_len >= state.max_bytes {
            state.rotate()?;
        }
        Ok(Self {
            inner: Arc::new(Mutex::new(state)),
        })
    }
}

impl RotatingState {
    fn rotate(&mut self) -> io::Result<()> {
        let _ = self.file.flush();
        if self.max_backups > 0 {
            shift_backups(&self.path, self.max_backups)?;
            let first = backup_path(&self.path, 1);
            if self.current_len > self.max_bytes {
                copy_tail_capped(&self.path, &first, self.max_bytes)?;
                let trunc = OpenOptions::new().write(true).open(&self.path)?;
                trunc.set_len(0)?;
                drop(trunc);
                self.file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&self.path)?;
                self.current_len = 0;
                return Ok(());
            } else {
                fs::rename(&self.path, &first)?;
            }
        } else {
            let _ = fs::remove_file(&self.path);
        }
        self.file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.path)?;
        self.current_len = 0;
        Ok(())
    }

    fn write_all_rotated(&mut self, buf: &[u8]) -> io::Result<()> {
        if self.current_len > 0
            && self.current_len.saturating_add(buf.len() as u64) > self.max_bytes
        {
            self.rotate()?;
        }
        self.file.write_all(buf)?;
        self.current_len = self.current_len.saturating_add(buf.len() as u64);
        if self.current_len >= self.max_bytes {
            self.rotate()?;
        }
        Ok(())
    }
}

pub struct RotatingGuard {
    inner: Arc<Mutex<RotatingState>>,
}

impl Write for RotatingGuard {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut state = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("rotating log mutex poisoned"))?;
        state.write_all_rotated(buf)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut state = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("rotating log mutex poisoned"))?;
        state.file.flush()
    }
}

impl<'a> MakeWriter<'a> for RotatingLogWriter {
    type Writer = RotatingGuard;

    fn make_writer(&'a self) -> Self::Writer {
        RotatingGuard {
            inner: Arc::clone(&self.inner),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn default_filter_silences_lopdf_and_pdf_extract_while_keeping_rust_log_priority() {
        let default_f = build_env_filter(None);
        let rendered = default_f.to_string();
        assert!(rendered.contains("info"), "rendered={rendered}");
        assert!(rendered.contains("lopdf=error"), "rendered={rendered}");
        assert!(
            rendered.contains("pdf_extract=error"),
            "rendered={rendered}"
        );

        let overridden = build_env_filter(Some("debug,lopdf=warn"));
        let overridden_str = overridden.to_string();
        assert!(overridden_str.contains("debug"), "got={overridden_str}");
        assert!(
            overridden_str.contains("lopdf=warn"),
            "got={overridden_str}"
        );
    }

    #[test]
    fn rotating_writer_caps_size_and_keeps_at_most_three_backups() {
        let dir = tempdir().unwrap();
        let log_path = dir.path().join("mementod.log");
        let max_bytes = 2048u64;
        let writer = RotatingLogWriter::open(log_path.clone(), max_bytes, 3).unwrap();

        let line = "2026-12-27T06:00:00Z INFO mementod: sample log line payload 0123456789\n";
        for _ in 0..200 {
            let mut guard = writer.make_writer();
            guard.write_all(line.as_bytes()).unwrap();
            guard.flush().unwrap();
        }

        let active_len = fs::metadata(&log_path).unwrap().len();
        assert!(
            active_len <= max_bytes,
            "active log exceeded cap: {active_len} > {max_bytes}"
        );
        for idx in 1..=3 {
            let bp = backup_path(&log_path, idx);
            assert!(bp.is_file(), "expected backup {idx} to exist");
            let blen = fs::metadata(&bp).unwrap().len();
            assert!(
                blen <= max_bytes,
                "backup {idx} exceeded cap: {blen} > {max_bytes}"
            );
        }
        assert!(
            !backup_path(&log_path, 4).exists(),
            "backup .4 must not exist when max_backups=3"
        );
    }

    #[test]
    fn copy_truncate_rotation_caps_oversized_existing_launchd_log() {
        let dir = tempdir().unwrap();
        let log_path = dir.path().join("launchd.log");
        let max_bytes = 2048u64;
        // Simulate an already-oversized 10 KiB launchd.log before upgrade.
        let mut initial = vec![b'A'; 8192];
        initial.extend_from_slice(&vec![b'Z'; 2048]);
        fs::write(&log_path, &initial).unwrap();

        assert!(rotate_in_place_if_needed(&log_path, max_bytes, 3).unwrap());
        assert_eq!(fs::metadata(&log_path).unwrap().len(), 0);
        let b1 = fs::read(backup_path(&log_path, 1)).unwrap();
        assert_eq!(b1.len() as u64, max_bytes);
        assert!(
            b1.iter().all(|&b| b == b'Z'),
            "backup .1 must preserve the most recent tail bytes"
        );
        // Second call while under threshold is a no-op.
        assert!(!rotate_in_place_if_needed(&log_path, max_bytes, 3).unwrap());
    }
}
