//! Shared freshness / recency scoring and document-date resolution for Memento.
//!
//! Uses a smooth, non-saturating hyperbolic decay (`1 / (1 + age_days / half_life_days)`)
//! combined multiplicatively with textual/semantic relevance (`base * (1 - w + w * decay)`):
//! - Never saturates at `1.0`, so equally strong hits from today vs months ago always separate.
//! - Never inflates weak or unrelated hits above `low_confidence` thresholds.
//! - Resolves explicit document dates in paths/titles (`YYYY-MM-DD`, `YYYY-MM-Wnn`) before
//!   falling back to filesystem `mtime`, preventing bulk syncs or file copies from making old
//!   dated archives look brand new.

use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{Datelike, NaiveDate, TimeZone, Utc};

pub const VAULT_HALF_LIFE_DAYS: f64 = 45.0;
pub const VAULT_FRESHNESS_WEIGHT: f64 = 0.10;

pub const PASSAGES_HALF_LIFE_DAYS: f64 = 60.0;
pub const PASSAGES_FRESHNESS_WEIGHT: f64 = 0.12;

pub const SESSION_HALF_LIFE_DAYS: f64 = 21.0;
pub const SESSION_FRESHNESS_WEIGHT: f64 = 0.12;

pub const OPS_HALF_LIFE_DAYS: f64 = 30.0;
pub const OPS_FRESHNESS_WEIGHT: f64 = 0.12;

/// Gentle recency preference for code symbols so recently-edited active code wins near-ties
/// over untouched legacy copies without overriding exact/semantic code matches.
pub const CODE_HALF_LIFE_DAYS: f64 = 30.0;
pub const CODE_FRESHNESS_WEIGHT: f64 = 0.05;

/// Current UTC Unix timestamp in seconds.
pub fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Smooth hyperbolic recency decay in `[0.0, 1.0]`:
/// - `age_days <= 0` -> `1.0`
/// - `age_days == half_life_days` -> `0.5`
/// - `timestamp_secs <= 0` -> `0.0` (unknown timestamp)
pub fn recency_decay(timestamp_secs: i64, now_secs: i64, half_life_days: f64) -> f64 {
    if timestamp_secs <= 0 || half_life_days <= 0.0 {
        return 0.0;
    }
    let age_days = ((now_secs - timestamp_secs).max(0) as f64) / 86_400.0;
    (1.0 / (1.0 + age_days / half_life_days)).clamp(0.0, 1.0)
}

/// Blend a relevance score `base` with hyperbolic recency without saturating at `1.0`.
///
/// Multiplier lies strictly in `[1.0 - weight, 1.0]`:
/// - Preserves strict monotonicity in both relevance and recency.
/// - Never lifts an irrelevant low-score document over a strong match.
/// - Unknown timestamps (`timestamp_secs <= 0`) receive neutral mid-decay (`0.5`) so undated
///   records are neither unfairly boosted over today's records nor harshly penalized.
pub fn blend_freshness(
    base: f64,
    timestamp_secs: i64,
    now_secs: i64,
    half_life_days: f64,
    weight: f64,
) -> f64 {
    let w = weight.clamp(0.0, 0.35);
    if base <= 0.0 || w <= 0.0 {
        return base;
    }
    let decay = if timestamp_secs > 0 {
        recency_decay(timestamp_secs, now_secs, half_life_days)
    } else {
        0.5
    };
    base * ((1.0 - w) + w * decay)
}

/// Extract the most recent explicit calendar date (`YYYY-MM-DD`, `YYYY_MM_DD`, `YYYY/MM/DD`,
/// `YYYY-MM-Wnn`, or `YYYY-MM`) from a path or title, returning noon UTC Unix seconds.
pub fn extract_explicit_date_unix(text: &str) -> Option<i64> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut best: Option<NaiveDate> = None;

    let mut i = 0usize;
    while i + 6 < len {
        // Require a non-digit boundary before the 4-digit year.
        if i > 0 && bytes[i - 1].is_ascii_digit() {
            i += 1;
            continue;
        }
        if !(bytes[i].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit())
        {
            i += 1;
            continue;
        }
        let year: i32 = match text[i..i + 4].parse() {
            Ok(y) if (1990..=2100).contains(&y) => y,
            _ => {
                i += 1;
                continue;
            }
        };
        let sep1 = bytes[i + 4];
        if !matches!(sep1, b'-' | b'_' | b'/') {
            i += 1;
            continue;
        }
        if !(bytes[i + 5].is_ascii_digit() && bytes[i + 6].is_ascii_digit()) {
            i += 1;
            continue;
        }
        let month: u32 = match text[i + 5..i + 7].parse() {
            Ok(m) if (1..=12).contains(&m) => m,
            _ => {
                i += 1;
                continue;
            }
        };

        // Full date: YYYY-MM-DD (or YYYY-MM DD as seen in some archive titles).
        if i + 9 < len
            && matches!(bytes[i + 7], b'-' | b'_' | b'/' | b' ')
            && bytes[i + 8].is_ascii_digit()
            && bytes[i + 9].is_ascii_digit()
            && (i + 10 == len || !bytes[i + 10].is_ascii_digit())
        {
            if let Ok(day) = text[i + 8..i + 10].parse::<u32>() {
                if let Some(d) = NaiveDate::from_ymd_opt(year, month, day) {
                    best = Some(best.map_or(d, |cur| cur.max(d)));
                    i += 10;
                    continue;
                }
            }
        }

        // ISO week path: YYYY-MM-Wnn (e.g., 2024-12-W51.md) -> map to Monday of that ISO week.
        if i + 10 < len
            && matches!(bytes[i + 7], b'-' | b'_')
            && matches!(bytes[i + 8], b'W' | b'w')
            && bytes[i + 9].is_ascii_digit()
            && bytes[i + 10].is_ascii_digit()
        {
            if let Ok(week) = text[i + 9..i + 11].parse::<u32>() {
                if let Some(d) = NaiveDate::from_isoywd_opt(year, week, chrono::Weekday::Mon) {
                    best = Some(best.map_or(d, |cur| cur.max(d)));
                    i += 11;
                    continue;
                }
            }
        }

        // Year-month boundary (e.g., 2024-05/note.md or 2024-05.md) when no exact day follows.
        if i + 7 == len || !bytes[i + 7].is_ascii_digit() {
            if let Some(d) = NaiveDate::from_ymd_opt(year, month, 15) {
                best = Some(best.map_or(d, |cur| cur.max(d)));
                i += 7;
                continue;
            }
        }

        i += 1;
    }

    best.and_then(|d| {
        d.and_hms_opt(12, 0, 0)
            .map(|dt| Utc.from_utc_datetime(&dt).timestamp())
    })
}

/// Resolve the most trustworthy timestamp for a document:
/// 1. Explicit date in `path` or `title` (protects dated archives such as `2021-04-16.md` from
///    having their freshness inflated when a sync or restore updates filesystem `mtime`).
/// 2. Filesystem `fallback_mtime_secs` for undated living documents (`architecture.md`, `plan.md`).
pub fn effective_document_timestamp(
    path: &str,
    title: Option<&str>,
    fallback_mtime_secs: i64,
) -> i64 {
    let from_path = extract_explicit_date_unix(path);
    let from_title = title.and_then(extract_explicit_date_unix);
    match (from_path, from_title) {
        (Some(a), Some(b)) => a.max(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => fallback_mtime_secs,
    }
}

/// Convert a Unix timestamp (seconds) into a sortable calendar ordinal (`year*372 + month*31 + day`).
pub fn unix_to_day_ordinal(timestamp_secs: i64) -> Option<i64> {
    if timestamp_secs <= 0 {
        return None;
    }
    let dt = chrono::DateTime::<Utc>::from_timestamp(timestamp_secs, 0)?;
    Some((dt.year() as i64 * 372) + (dt.month() as i64 * 31) + dt.day() as i64)
}

/// Extract Unix timestamp in seconds from a `CodeStore` fingerprint (`"<mtime_ns>:<size>"`)
/// or a vault/text `v2:SystemTime { tv_sec: ..., tv_nsec: ... }:<size>:...` fingerprint.
pub fn fingerprint_mtime_secs(stamp: &str) -> Option<i64> {
    if let Some(rest) = stamp.split_once("tv_sec: ").map(|(_, r)| r) {
        let secs_str = rest
            .split(|c: char| !c.is_ascii_digit() && c != '-')
            .next()?;
        return secs_str.parse::<i64>().ok().filter(|&s| s > 0);
    }
    let mtime_str = stamp.split(':').next()?;
    let raw = mtime_str.parse::<i128>().ok()?;
    if raw <= 0 {
        return None;
    }
    // Code fingerprints store nanoseconds since Unix epoch (~1.7e18); normalize to seconds.
    let secs = if raw > 1_000_000_000_000 {
        (raw / 1_000_000_000) as i64
    } else {
        raw as i64
    };
    (secs > 0).then_some(secs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recency_decay_is_monotonic_and_bounded() {
        let now = 1_800_000_000;
        let today = recency_decay(now, now, 30.0);
        let one_month = recency_decay(now - 30 * 86_400, now, 30.0);
        let six_months = recency_decay(now - 180 * 86_400, now, 30.0);
        assert!((today - 1.0).abs() < 1e-9);
        assert!((one_month - 0.5).abs() < 1e-9);
        assert!(today > one_month && one_month > six_months && six_months > 0.0);
        assert_eq!(recency_decay(0, now, 30.0), 0.0);
    }

    #[test]
    fn blend_freshness_separates_saturated_scores_without_lifting_irrelevant_docs() {
        let now = 1_800_000_000;
        let fresh_exact = blend_freshness(1.0, now, now, 30.0, 0.12);
        let stale_exact = blend_freshness(1.0, now - 180 * 86_400, now, 30.0, 0.12);
        let fresh_weak = blend_freshness(0.35, now, now, 30.0, 0.12);

        assert!(fresh_exact > stale_exact + 0.08);
        assert!(stale_exact > fresh_weak + 0.4);
    }

    #[test]
    fn explicit_date_protects_sync_touched_archives_while_living_docs_use_mtime() {
        let now = 1_800_000_000;
        let archive_ts = effective_document_timestamp("archive/2020-01-10-notes.md", None, now);
        let living_ts = effective_document_timestamp("notes/architecture.md", None, now);
        assert!(
            living_ts > archive_ts + 365 * 86_400,
            "archive dated 2020 must not look fresh because of sync mtime"
        );
        assert!(extract_explicit_date_unix("logs/2024-12-W51.md").is_some());
    }

    #[test]
    fn fingerprint_mtime_parses_code_and_vault_formats() {
        assert_eq!(
            fingerprint_mtime_secs("1798351225123456789:4096"),
            Some(1_798_351_225)
        );
        assert_eq!(
            fingerprint_mtime_secs("v2:SystemTime { tv_sec: 1791457283, tv_nsec: 941 }:3598:1:2:3"),
            Some(1_791_457_283)
        );
    }
}
