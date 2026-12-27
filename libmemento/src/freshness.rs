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

/// Tolerance above `now_secs` (1 day) for UTC vs local timezone differences before treating
/// an explicit calendar date as a future date to be ignored in favor of filesystem `mtime`.
pub const FUTURE_DATE_TOLERANCE_SECS: i64 = 86_400;

/// Extract the most recent non-future explicit calendar date from a path, title, or YAML value,
/// returning noon UTC Unix seconds.
///
/// Recognizes:
/// - `YYYY-MM-DD`, `YYYY_MM_DD`, `YYYY/MM/DD`, `YYYY.MM.DD`, `YYYY-MM DD`
/// - `YYYYMMDD` (8 consecutive digits bounded by non-digits)
/// - `DD-MM-YYYY`, `DD_MM_YYYY`, `DD.MM.YYYY`, `DD/MM/YYYY`
/// - `YYYY-MM-Wnn` (ISO week)
/// - `YYYY-MM`, `YYYY_MM`, `YYYY/MM`
///
/// Any candidate date later than `now_secs + FUTURE_DATE_TOLERANCE_SECS` is ignored so future
/// dates (e.g. `"2099-01-01"` in a roadmap title) never masquerade as freshly modified notes.
pub fn extract_explicit_date_unix_at(text: &str, now_secs: i64) -> Option<i64> {
    let max_secs = now_secs.saturating_add(FUTURE_DATE_TOLERANCE_SECS);
    let current_year = chrono::DateTime::<Utc>::from_timestamp(now_secs, 0)
        .map(|dt| dt.year())
        .unwrap_or(2026);
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut best: Option<i64> = None;
    let mut bare_year_best: Option<i64> = None;

    let mut consider = |d: NaiveDate| {
        if let Some(dt) = d.and_hms_opt(12, 0, 0) {
            let ts = Utc.from_utc_datetime(&dt).timestamp();
            if ts <= max_secs {
                best = Some(best.map_or(ts, |cur| cur.max(ts)));
            }
        }
    };

    let mut i = 0usize;
    while i + 4 <= len {
        // Require a non-digit boundary before the date token.
        if i > 0 && bytes[i - 1].is_ascii_digit() {
            i += 1;
            continue;
        }

        // Case 1: 4-digit year first (`YYYYMMDD`, `YYYY.MM.DD`, `YYYY-MM-DD`, `YYYY-MM-Wnn`, `YYYY-MM`,
        // or standalone past year `YYYY` such as `2023 nota.md`).
        if bytes[i].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit()
        {
            if let Ok(year) = text[i..i + 4].parse::<i32>() {
                if (1990..=2100).contains(&year) {
                    // 1a. Compact `YYYYMMDD` (8 digits bounded by non-digits on both sides).
                    if i + 8 <= len
                        && bytes[i + 4].is_ascii_digit()
                        && bytes[i + 5].is_ascii_digit()
                        && bytes[i + 6].is_ascii_digit()
                        && bytes[i + 7].is_ascii_digit()
                        && (i + 8 == len || !bytes[i + 8].is_ascii_digit())
                    {
                        if let (Ok(month), Ok(day)) = (
                            text[i + 4..i + 6].parse::<u32>(),
                            text[i + 6..i + 8].parse::<u32>(),
                        ) {
                            if let Some(d) = NaiveDate::from_ymd_opt(year, month, day) {
                                consider(d);
                                i += 8;
                                continue;
                            }
                        }
                    }

                    // 1b. Separated `YYYY[-_/.]MM...`.
                    if i + 6 < len {
                        let sep1 = bytes[i + 4];
                        if matches!(sep1, b'-' | b'_' | b'/' | b'.')
                            && bytes[i + 5].is_ascii_digit()
                            && bytes[i + 6].is_ascii_digit()
                        {
                            if let Ok(month) = text[i + 5..i + 7].parse::<u32>() {
                                if (1..=12).contains(&month) {
                                    // Full date: YYYY-MM-DD, YYYY_MM_DD, YYYY/MM/DD, YYYY.MM.DD, YYYY-MM DD
                                    let sep2_ok = i + 9 < len
                                        && if sep1 == b'.' {
                                            bytes[i + 7] == b'.'
                                        } else {
                                            matches!(bytes[i + 7], b'-' | b'_' | b'/' | b' ')
                                        };
                                    if sep2_ok
                                        && bytes[i + 8].is_ascii_digit()
                                        && bytes[i + 9].is_ascii_digit()
                                        && (i + 10 == len || !bytes[i + 10].is_ascii_digit())
                                    {
                                        if let Ok(day) = text[i + 8..i + 10].parse::<u32>() {
                                            if let Some(d) =
                                                NaiveDate::from_ymd_opt(year, month, day)
                                            {
                                                consider(d);
                                                i += 10;
                                                continue;
                                            }
                                        }
                                    }

                                    // ISO week path: YYYY-MM-Wnn -> Monday of that ISO week.
                                    if sep1 != b'.'
                                        && i + 10 < len
                                        && matches!(bytes[i + 7], b'-' | b'_')
                                        && matches!(bytes[i + 8], b'W' | b'w')
                                        && bytes[i + 9].is_ascii_digit()
                                        && bytes[i + 10].is_ascii_digit()
                                    {
                                        if let Ok(week) = text[i + 9..i + 11].parse::<u32>() {
                                            if let Some(d) = NaiveDate::from_isoywd_opt(
                                                year,
                                                week,
                                                chrono::Weekday::Mon,
                                            ) {
                                                consider(d);
                                                i += 11;
                                                continue;
                                            }
                                        }
                                    }

                                    // Year-month boundary (e.g., 2024-05/note.md or 2024-05.md).
                                    // Skip dot-separated `YYYY.MM` to avoid treating version numbers as dates.
                                    if sep1 != b'.'
                                        && (i + 7 == len || !bytes[i + 7].is_ascii_digit())
                                    {
                                        if let Some(d) = NaiveDate::from_ymd_opt(year, month, 15) {
                                            consider(d);
                                            i += 7;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 1c. Standalone past calendar year (`2023 nota.md`, `archive/2021/resumo.md`),
                    // used only as fallback when no fuller date is present. Restricted strictly to
                    // past years (`< current_year`) and non-technical prefixes so current-year
                    // files and tokens like `rfc-2023.md`, `port-2022.md`, `v2023.md` keep mtime.
                    let left_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
                    let right_ok = i + 4 == len || !bytes[i + 4].is_ascii_alphanumeric();
                    if year < current_year
                        && left_ok
                        && right_ok
                        && !preceded_by_non_date_prefix(&text[..i])
                    {
                        if let Some(dt) = NaiveDate::from_ymd_opt(year, 7, 1)
                            .and_then(|d| d.and_hms_opt(12, 0, 0))
                        {
                            let ts = Utc.from_utc_datetime(&dt).timestamp();
                            if ts <= max_secs {
                                bare_year_best = Some(bare_year_best.map_or(ts, |cur| cur.max(ts)));
                            }
                        }
                        i += 4;
                        continue;
                    }
                }
            }
        }

        // Case 2: Day-first (`DD-MM-YYYY`, `DD_MM_YYYY`, `DD.MM.YYYY`, `DD/MM/YYYY`)
        // or unambiguous month-first (`MM-DD-YYYY` when day > 12).
        if i + 10 <= len
            && bytes[i].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
            && matches!(bytes[i + 2], b'-' | b'_' | b'.' | b'/')
            && bytes[i + 3].is_ascii_digit()
            && bytes[i + 4].is_ascii_digit()
            && bytes[i + 5] == bytes[i + 2]
            && bytes[i + 6].is_ascii_digit()
            && bytes[i + 7].is_ascii_digit()
            && bytes[i + 8].is_ascii_digit()
            && bytes[i + 9].is_ascii_digit()
            && (i + 10 == len || !bytes[i + 10].is_ascii_digit())
        {
            if let (Ok(first), Ok(second), Ok(year)) = (
                text[i..i + 2].parse::<u32>(),
                text[i + 3..i + 5].parse::<u32>(),
                text[i + 6..i + 10].parse::<i32>(),
            ) {
                if (1990..=2100).contains(&year) {
                    let parsed = if (1..=31).contains(&first) && (1..=12).contains(&second) {
                        NaiveDate::from_ymd_opt(year, second, first)
                    } else if (1..=12).contains(&first) && (13..=31).contains(&second) {
                        NaiveDate::from_ymd_opt(year, first, second)
                    } else {
                        None
                    };
                    if let Some(d) = parsed {
                        consider(d);
                        i += 10;
                        continue;
                    }
                }
            }
        }

        i += 1;
    }

    best.or(bare_year_best)
}

fn preceded_by_non_date_prefix(before: &str) -> bool {
    let trimmed = before.trim_end_matches(['-', '_', ' ', '.']);
    if trimmed.is_empty() {
        return false;
    }
    let prev_word = trimmed
        .rsplit(|c: char| !c.is_ascii_alphanumeric())
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        prev_word.as_str(),
        "rfc"
            | "port"
            | "http"
            | "https"
            | "iso"
            | "ieee"
            | "cve"
            | "pr"
            | "issue"
            | "issues"
            | "err"
            | "error"
            | "bug"
            | "ticket"
            | "id"
            | "num"
            | "code"
            | "ver"
            | "version"
            | "v"
            | "build"
            | "rev"
            | "sha"
            | "pid"
            | "uid"
            | "gid"
    )
}

/// Extract the most recent non-future explicit calendar date from a path or title using the
/// current system clock.
pub fn extract_explicit_date_unix(text: &str) -> Option<i64> {
    extract_explicit_date_unix_at(text, now_unix_secs())
}

/// Extract the most recent non-future date from YAML frontmatter fields (`date`, `updated`,
/// `modified`, `created`, etc.) given the raw frontmatter block (without surrounding `---`).
pub fn extract_frontmatter_date_unix_from_yaml_at(frontmatter: &str, now_secs: i64) -> Option<i64> {
    let mut best: Option<i64> = None;
    for line in frontmatter.lines() {
        // Ignore indented nested YAML keys and comments.
        if line.starts_with([' ', '\t', '#']) {
            continue;
        }
        let Some((raw_key, raw_val)) = line.split_once(':') else {
            continue;
        };
        let key = raw_key.trim().to_ascii_lowercase();
        let is_date_key = matches!(
            key.as_str(),
            "date"
                | "data"
                | "fecha"
                | "updated"
                | "updated_at"
                | "modified"
                | "modified_at"
                | "last_modified"
                | "lastmod"
                | "created"
                | "created_at"
                | "date_created"
                | "criado"
                | "criado_em"
                | "published"
                | "published_at"
                | "publish_date"
                | "date_published"
        );
        if !is_date_key {
            continue;
        }
        let val = raw_val.trim().trim_matches(['"', '\'', '[', ']']).trim();
        if let Some(ts) = extract_explicit_date_unix_at(val, now_secs) {
            best = Some(best.map_or(ts, |cur| cur.max(ts)));
        }
    }
    best
}

/// Extract the most recent non-future YAML frontmatter date (`date:`, `updated:`, `created:`,
/// etc.) from a raw Markdown document starting with `---`.
pub fn extract_frontmatter_date_unix_at(raw_markdown: &str, now_secs: i64) -> Option<i64> {
    let trimmed = raw_markdown.trim_start_matches('\u{feff}');
    let mut lines = trimmed.split_inclusive('\n');
    let first = lines.next()?;
    if first.trim_end() != "---" {
        return None;
    }
    let mut offset = first.len();
    for line in lines {
        if line.trim_end() == "---" {
            return extract_frontmatter_date_unix_from_yaml_at(
                &trimmed[first.len()..offset],
                now_secs,
            );
        }
        offset += line.len();
    }
    None
}

/// Resolve the most trustworthy non-future timestamp for a document:
/// 1. Explicit non-future calendar date in `path`, `title`, or YAML frontmatter (`doc_date`),
///    protecting dated archives (e.g. `2021-04-16.md` or `date: 2023-05-17`) from having their
///    freshness inflated when a sync or restore touches filesystem `mtime`.
/// 2. Filesystem `fallback_mtime_secs` for undated living documents (or when all explicit dates
///    are in the future, such as `"2099-01-01"`).
pub fn effective_document_timestamp_at(
    path: &str,
    title: Option<&str>,
    frontmatter_date_unix: Option<i64>,
    fallback_mtime_secs: i64,
    now_secs: i64,
) -> i64 {
    let max_secs = now_secs.saturating_add(FUTURE_DATE_TOLERANCE_SECS);
    let from_path = extract_explicit_date_unix_at(path, now_secs);
    let from_title = title.and_then(|t| extract_explicit_date_unix_at(t, now_secs));
    let from_fm = frontmatter_date_unix.filter(|&ts| ts > 0 && ts <= max_secs);
    [from_path, from_title, from_fm]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(fallback_mtime_secs)
}

/// Resolve the most trustworthy timestamp for a document using the current system clock.
pub fn effective_document_timestamp(
    path: &str,
    title: Option<&str>,
    fallback_mtime_secs: i64,
) -> i64 {
    effective_document_timestamp_at(path, title, None, fallback_mtime_secs, now_unix_secs())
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

    #[test]
    fn tdd_0427_item3_extended_date_formats_frontmatter_and_future_date_ignored() {
        // Target date: 2023-05-17 12:00:00 UTC
        let expected = NaiveDate::from_ymd_opt(2023, 5, 17)
            .unwrap()
            .and_hms_opt(12, 0, 0)
            .unwrap();
        let expected_ts = Utc.from_utc_datetime(&expected).timestamp();
        let now = 1_800_000_000i64; // 2027-01-15

        // Newly required formats from Prompt 0.4.26 item 3:
        assert_eq!(
            extract_explicit_date_unix("20230517 nota.md"),
            Some(expected_ts),
            "compact YYYYMMDD must be recognized"
        );
        assert_eq!(
            extract_explicit_date_unix("17-05-2023 nota.md"),
            Some(expected_ts),
            "DD-MM-YYYY must be recognized"
        );
        assert_eq!(
            extract_explicit_date_unix("2023.05.17 nota.md"),
            Some(expected_ts),
            "YYYY.MM.DD must be recognized"
        );

        // Existing formats MUST keep working:
        for existing in ["2023-05-17 nota.md", "2023_05_17 nota.md", "2023/05/17.md"] {
            assert_eq!(
                extract_explicit_date_unix(existing),
                Some(expected_ts),
                "existing format {existing:?} must keep working"
            );
        }
        assert!(extract_explicit_date_unix("2023-05 nota.md").is_some());
        assert!(extract_explicit_date_unix("2023/05/nota.md").is_some());

        // Future date in title/path MUST be ignored and fall back to mtime!
        let mtime_900d_ago = now - 900 * 86_400;
        let mtime_5d_ago = now - 5 * 86_400;
        let future_eff = effective_document_timestamp(
            "notes/roadmap.md",
            Some("Plano 2099-01-01"),
            mtime_900d_ago,
        );
        let recent_eff =
            effective_document_timestamp("notes/atual.md", Some("Nota atual"), mtime_5d_ago);
        assert_eq!(
            future_eff, mtime_900d_ago,
            "future date 2099-01-01 must be ignored in favor of filesystem mtime"
        );
        assert!(
            recent_eff > future_eff,
            "5-day-old note must beat 900-day-old note carrying future date 2099-01-01"
        );
    }

    #[test]
    fn tdd_0428_item5_bare_past_year_filename_recognized_without_hurting_current_or_future() {
        let now = 1_798_350_000i64; // 2026-12-27 UTC
        let mid_2023 = NaiveDate::from_ymd_opt(2023, 7, 1)
            .unwrap()
            .and_hms_opt(12, 0, 0)
            .unwrap();
        let expected_2023 = Utc.from_utc_datetime(&mid_2023).timestamp();

        // Bare past year in filename/path MUST be recognized as a dated archive!
        assert_eq!(
            extract_explicit_date_unix_at("2023 nota.md", now),
            Some(expected_2023),
            "bare past year '2023 nota.md' must be recognized as a 2023 date"
        );
        assert_eq!(
            extract_explicit_date_unix_at("archive/2021/resumo.md", now),
            NaiveDate::from_ymd_opt(2021, 7, 1)
                .and_then(|d| d.and_hms_opt(12, 0, 0))
                .map(|dt| Utc.from_utc_datetime(&dt).timestamp()),
            "bare past year directory 'archive/2021/resumo.md' must be recognized"
        );

        // Full date ALWAYS takes precedence over a bare year!
        let exact_2023 = NaiveDate::from_ymd_opt(2023, 5, 17)
            .unwrap()
            .and_hms_opt(12, 0, 0)
            .unwrap();
        assert_eq!(
            extract_explicit_date_unix_at("2023/2023-05-17 nota.md", now),
            Some(Utc.from_utc_datetime(&exact_2023).timestamp()),
            "full date must take precedence over bare year"
        );

        // Current year (2026) and future year (2099) must NOT override real mtime!
        assert_eq!(
            extract_explicit_date_unix_at("2026 nota.md", now),
            None,
            "current year '2026 nota.md' must fall back to real mtime"
        );
        assert_eq!(
            extract_explicit_date_unix_at("2099 nota.md", now),
            None,
            "future year '2099 nota.md' must be ignored"
        );

        // Technical non-date prefixes must NOT be mistaken for calendar years!
        for non_date in ["rfc-2023.md", "port-2022.md", "v2023.md", "issue_2021.md"] {
            assert_eq!(
                extract_explicit_date_unix_at(non_date, now),
                None,
                "technical token {non_date:?} must not be treated as a date"
            );
        }
    }
}
