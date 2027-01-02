//! Local ONNX query translator (non-English -> English) for cross-lingual code search (P0-1b).
//!
//! Uses `Xenova/opus-mt-mul-en` (INT8 quantized MarianMT encoder + KV-cached merged decoder,
//! ~112 MB total) via `ort` + `tokenizers` + `hf-hub` (pure Rust, zero Python/cloud).
//!
//! Key properties:
//! - English queries bypass translation in <0.01 ms (zero overhead).
//! - Any non-English language (Portuguese, Spanish, French, German, Chinese, Japanese, etc.)
//!   is translated locally into English in ~25-50 ms CPU, then searched alongside the original
//!   query via Reciprocal Rank Fusion (RRF).
//! - Code identifiers (`CamelCase`, `snake_case`, `a::b`, `path/file.rs`) are preserved so
//!   exact symbol names are never lost during translation.
//!
//! Environment controls:
//! - `MEMENTO_TRANSLATE_DISABLE=1`: disable local query translation
//! - `MEMENTO_TRANSLATE_MODEL`: override HF repo (default: `Xenova/opus-mt-mul-en`)

#[cfg(feature = "onnx")]
use std::borrow::Cow;
use std::collections::HashMap;
#[cfg(feature = "onnx")]
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

#[cfg(feature = "onnx")]
use anyhow::Context;
use anyhow::Result;
#[cfg(feature = "onnx")]
use hf_hub::api::sync::ApiBuilder;
#[cfg(feature = "onnx")]
use ort::ep::CPU as OrtCpuEp;
#[cfg(feature = "onnx")]
use ort::session::builder::GraphOptimizationLevel;
#[cfg(feature = "onnx")]
use ort::session::{Session, SessionInputValue};
#[cfg(feature = "onnx")]
use ort::value::Value;
#[cfg(feature = "onnx")]
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};
use whatlang::Lang;

use super::embedder::resolve_model_cache_dir;
#[cfg(feature = "onnx")]
use super::embedder::shared_ort_environment;
#[cfg(feature = "onnx")]
use super::models;

const DEFAULT_ROMANCE_REPO: &str = "Xenova/opus-mt-ROMANCE-en";
#[cfg(feature = "onnx")]
const DEFAULT_MUL_REPO: &str = "Xenova/opus-mt-mul-en";
#[cfg(feature = "onnx")]
const MAX_DECODE_STEPS: usize = 44;
#[cfg(feature = "onnx")]
const MAX_CACHE_ENTRIES: usize = 512;

/// Pluggable local query translator trait (allows deterministic offline mocks in tests).
pub trait QueryTranslator: Send + Sync {
    fn model_id(&self) -> &str;
    fn is_enabled(&self) -> bool;
    /// Returns `Ok(Some(english))` when `query` is non-English and was translated,
    /// or `Ok(None)` when `query` is already English or translation is disabled.
    fn translate_to_english(&self, query: &str) -> Result<Option<String>>;
    /// Immediately unload any loaded translation ONNX sessions from RAM.
    fn unload(&self) -> bool {
        false
    }
    /// Unload translation ONNX sessions if idle for at least `max_idle`.
    fn unload_if_idle(&self, _max_idle: Duration) -> bool {
        false
    }
}

fn latin_detector() -> &'static whatlang::Detector {
    static DETECTOR: OnceLock<whatlang::Detector> = OnceLock::new();
    DETECTOR.get_or_init(|| {
        whatlang::Detector::with_allowlist(vec![
            Lang::Eng,
            Lang::Por,
            Lang::Spa,
            Lang::Fra,
            Lang::Ita,
            Lang::Deu,
            Lang::Nld,
        ])
    })
}

/// Fast language gate: returns `true` only when `query` appears to be non-English natural prose.
/// English queries and pure code-identifier queries return `false` in <0.01 ms.
pub fn needs_translation(query: &str) -> bool {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return false;
    }

    // Strip code-like tokens (paths, ::, snake_case, CamelCase, ALL_CAPS) so English
    // identifier names embedded inside a non-English question do not fool detection.
    let mut prose_words: Vec<&str> = Vec::new();
    for raw in trimmed.split_whitespace() {
        let tok = raw.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '_' && c != '-' && c != '/' && c != ':' && c != '.'
        });
        if tok.is_empty() || is_code_like_token(tok) {
            continue;
        }
        prose_words.push(tok);
    }
    if prose_words.is_empty() {
        return false;
    }

    let prose = prose_words.join(" ");

    // Any non-Latin script (CJK, Cyrillic, Arabic, Devanagari, Hangul, Kana, etc.)
    // or non-ASCII Latin diacritics (ç, ã, õ, é, ê, á, í, ó, ú, ñ, ü, à, etc.) -> non-English.
    if prose.chars().any(|c| !c.is_ascii() && c.is_alphabetic()) {
        return true;
    }

    if prose_words.len() == 1 {
        return translate_single_technical_word(prose_words[0]).is_some();
    }

    // Any unambiguous non-English function word (e.g. "de", "da", "para", "como",
    // contextual Portuguese "do"/"no") or 2+ weak function words mark non-English prose
    // even without diacritics or when English software loanwords dominate the query.
    let (strong_fn_hits, total_fn_hits) = count_non_english_function_words(&prose_words);
    if strong_fn_hits >= 1 || total_fn_hits >= 2 {
        return true;
    }

    // Clear unaccented Romance/Germanic orthographic, morphological, verb, or UI-noun markers
    // (e.g. "excluir", "sessao", "senha", "abrir", "mover", "ler", "arquivo", "erro").
    if has_non_english_morph_marker(&prose_words) || has_romance_verb_or_noun(&prose_words) {
        return true;
    }

    // Recognize standard SI scientific/measurement English phrases (`si units`, `si prefix`)
    // without falsely marking Spanish conditional clauses (`si hay error`) as English.
    if total_fn_hits == 0 && is_english_si_phrase(&prose_words) {
        return false;
    }

    // If every prose word is a common English word or English software/infra tech term
    // (and there are no non-English function words or morphological markers), keep it English
    // even when `whatlang` misfires on technical stacks like "kubernetes ingress nginx helm chart".
    if total_fn_hits == 0 && all_common_english_or_tech(&prose_words) {
        return false;
    }

    // Pure-ASCII 3+ word technical/keyword queries with ZERO non-English function words and
    // ZERO non-English morphological markers should not be mangled into another language by
    // trigram drift unless `whatlang` detects a Romance language with high reliability and
    // there is no strong English/computing vocabulary signal.
    let ascii_only_keyword_stack = total_fn_hits == 0 && prose_words.len() >= 3;
    let en_or_tech_hits = prose_words
        .iter()
        .filter(|w| is_common_english_word(w) || is_preserved_english_tech_term(w))
        .count();

    // Use allowlisted Latin `whatlang` trigram detection (avoids micro-language noise like
    // Welsh/Latvian/Finnish on 2-word ASCII queries) over major Latin languages.
    if let Some(info) = latin_detector().detect(&prose) {
        if info.lang() != Lang::Eng {
            if ascii_only_keyword_stack {
                // Any 3+ word pure-ASCII stack containing English/computing vocabulary with zero
                // non-English function words or diacritics is English technical jargon, not prose.
                if en_or_tech_hits >= 1 {
                    return false;
                }
                // Unseen technical noun stacks (e.g. "caddy traefik certbot acme wildcard",
                // "cilium flannel calico cni") often trigger erratic Deu/Nld or low-confidence
                // trigram scores in `whatlang`; only translate if reliably Romance with an actual
                // Romance verb/infinitive cue.
                if matches!(info.lang(), Lang::Deu | Lang::Nld) {
                    return false;
                }
                if !info.is_reliable() || info.confidence() < 0.85 {
                    return false;
                }
                let has_romance_verb = prose_words.iter().any(|w| {
                    let lw = w.to_ascii_lowercase();
                    lw.len() >= 5 && (lw.ends_with("ar") || lw.ends_with("ir"))
                });
                return has_romance_verb;
            }
            if info.is_reliable() || info.confidence() >= 0.25 || total_fn_hits >= 1 {
                return true;
            }
            // On very short 2-3 word ASCII queries, `whatlang` scales confidence below 0.25
            // even for unambiguous Portuguese/Spanish/Italian queries (e.g. "apagar conta",
            // "buscar notas", "limpar cache", "borrar cuenta").
            if matches!(info.lang(), Lang::Por | Lang::Spa | Lang::Ita) {
                return true;
            }
            return false;
        }
        // Short unaccented Romance/Germanic questions can occasionally return low-confidence `Eng`.
        if info.confidence() < 0.45 && total_fn_hits >= 1 {
            return true;
        }
        return false;
    }

    total_fn_hits >= 1
}

fn has_non_english_morph_marker(words: &[&str]) -> bool {
    for w in words {
        let lw = w.to_ascii_lowercase();
        if lw.len() < 4 || !lw.bytes().all(|b| b.is_ascii_alphabetic()) {
            continue;
        }
        // Portuguese digraphs `nh` / `lh` (excluding English prefixes `unh-`, `inh-`, `enh-`,
        // `manh-`, and compound `*-host`).
        if lw.contains("nh")
            && !lw.starts_with("unh")
            && !lw.starts_with("inh")
            && !lw.starts_with("enh")
            && !lw.contains("manh")
        {
            return true;
        }
        if lw.contains("lh") && !lw.ends_with("host") && !lw.contains("hill") {
            return true;
        }
        // Unaccented Romance/Germanic suffixes rare or absent in English code/prose.
        let suffixes = [
            "cao", "sao", "coes", "soes", "ario", "orio", "eiro", "eira", "mento", "dade", "agem",
            "avel", "ivel", "izar", "uir", "ando", "endo", "indo", "ados", "adas", "idos", "idas",
            "cion", "idad", "miento", "heit", "keit", "schaft",
        ];
        if suffixes
            .iter()
            .any(|s| lw.len() > s.len() + 1 && lw.ends_with(s))
        {
            return true;
        }
    }
    false
}

fn is_english_si_phrase(words: &[&str]) -> bool {
    let has_si = words.iter().any(|w| w.eq_ignore_ascii_case("si"));
    has_si
        && words.iter().any(|w| {
            matches!(
                w.to_ascii_lowercase().as_str(),
                "unit"
                    | "units"
                    | "prefix"
                    | "prefixes"
                    | "metric"
                    | "metrics"
                    | "system"
                    | "base"
                    | "derived"
                    | "convert"
                    | "conversion"
                    | "format"
            )
        })
        && words.iter().all(|w| {
            w.eq_ignore_ascii_case("si")
                || is_common_english_word(w)
                || is_preserved_english_tech_term(w)
                || matches!(
                    w.to_ascii_lowercase().as_str(),
                    "unit" | "units" | "prefix" | "prefixes" | "base" | "derived" | "conversion"
                )
        })
}

fn all_common_english_or_tech(words: &[&str]) -> bool {
    words
        .iter()
        .all(|w| is_common_english_word(w) || is_preserved_english_tech_term(w))
}

fn is_common_english_word(w: &str) -> bool {
    let lw = w.to_ascii_lowercase();
    matches!(
        lw.as_str(),
        "a" | "an"
            | "the"
            | "in"
            | "on"
            | "at"
            | "to"
            | "for"
            | "of"
            | "by"
            | "with"
            | "from"
            | "is"
            | "are"
            | "was"
            | "be"
            | "do"
            | "does"
            | "how"
            | "what"
            | "when"
            | "where"
            | "why"
            | "who"
            | "which"
            | "get"
            | "set"
            | "put"
            | "add"
            | "run"
            | "use"
            | "new"
            | "old"
            | "max"
            | "min"
            | "all"
            | "not"
            | "no"
            | "id"
            | "key"
            | "url"
            | "api"
            | "cli"
            | "ttl"
            | "log"
            | "file"
            | "code"
            | "data"
            | "node"
            | "port"
            | "host"
            | "path"
            | "line"
            | "list"
            | "note"
            | "plan"
            | "user"
            | "open"
            | "save"
            | "load"
            | "send"
            | "read"
            | "sync"
            | "drop"
            | "leak"
            | "idle"
            | "busy"
            | "find"
            | "sort"
            | "hash"
            | "json"
            | "rust"
            | "name"
            | "type"
            | "kind"
            | "size"
            | "time"
            | "rate"
            | "lock"
            | "auth"
            | "pair"
            | "test"
            | "mock"
            | "init"
            | "stop"
            | "kill"
            | "wait"
            | "copy"
            | "move"
            | "edit"
            | "diff"
            | "pull"
            | "push"
            | "tree"
            | "root"
            | "head"
            | "tail"
            | "next"
            | "prev"
            | "last"
            | "full"
            | "fast"
            | "slow"
            | "true"
            | "false"
            | "none"
            | "null"
            | "zero"
            | "cache"
            | "clear"
            | "clean"
            | "close"
            | "check"
            | "count"
            | "build"
            | "graph"
            | "index"
            | "limit"
            | "match"
            | "merge"
            | "parse"
            | "query"
            | "retry"
            | "route"
            | "score"
            | "state"
            | "store"
            | "token"
            | "vault"
            | "write"
            | "agent"
            | "error"
            | "event"
            | "field"
            | "frame"
            | "input"
            | "label"
            | "layer"
            | "level"
            | "local"
            | "model"
            | "notes"
            | "nodes"
            | "owner"
            | "patch"
            | "phase"
            | "queue"
            | "range"
            | "reply"
            | "reset"
            | "saved"
            | "scope"
            | "share"
            | "short"
            | "slice"
            | "space"
            | "split"
            | "stack"
            | "stale"
            | "start"
            | "stats"
            | "table"
            | "title"
            | "trace"
            | "track"
            | "trust"
            | "value"
            | "watch"
            | "width"
            | "world"
            | "account"
            | "address"
            | "archive"
            | "backend"
            | "balance"
            | "boolean"
            | "browser"
            | "budget"
            | "channel"
            | "cleanup"
            | "command"
            | "compact"
            | "compile"
            | "compute"
            | "config"
            | "connect"
            | "content"
            | "context"
            | "control"
            | "convert"
            | "counter"
            | "create"
            | "current"
            | "default"
            | "delete"
            | "destroy"
            | "disable"
            | "display"
            | "element"
            | "enabled"
            | "encrypt"
            | "execute"
            | "expired"
            | "extract"
            | "failure"
            | "feature"
            | "fetcher"
            | "filters"
            | "forward"
            | "gateway"
            | "handler"
            | "headers"
            | "helpers"
            | "history"
            | "hygiene"
            | "ignored"
            | "imports"
            | "inbound"
            | "include"
            | "initial"
            | "inspect"
            | "install"
            | "invalid"
            | "invoice"
            | "journal"
            | "keyword"
            | "latency"
            | "layout"
            | "library"
            | "license"
            | "logging"
            | "machine"
            | "manager"
            | "mapping"
            | "matches"
            | "maximum"
            | "members"
            | "memory"
            | "message"
            | "metrics"
            | "migrate"
            | "minimum"
            | "missing"
            | "modules"
            | "monitor"
            | "network"
            | "nothing"
            | "numbers"
            | "objects"
            | "offline"
            | "options"
            | "orphans"
            | "outcome"
            | "outputs"
            | "overlay"
            | "package"
            | "padding"
            | "pairing"
            | "parents"
            | "parsers"
            | "pattern"
            | "payload"
            | "pending"
            | "percent"
            | "persist"
            | "planner"
            | "plugins"
            | "pointer"
            | "polling"
            | "preview"
            | "primary"
            | "privacy"
            | "private"
            | "process"
            | "profile"
            | "project"
            | "prompts"
            | "publish"
            | "queries"
            | "ranking"
            | "readers"
            | "rebuild"
            | "receive"
            | "records"
            | "recover"
            | "refresh"
            | "release"
            | "removes"
            | "renders"
            | "replace"
            | "replica"
            | "reports"
            | "request"
            | "require"
            | "resolve"
            | "respect"
            | "respond"
            | "restore"
            | "results"
            | "retries"
            | "returns"
            | "reverse"
            | "routing"
            | "runtime"
            | "sandbox"
            | "scanner"
            | "schemas"
            | "scoring"
            | "screens"
            | "scripts"
            | "search"
            | "secrets"
            | "section"
            | "segment"
            | "selects"
            | "senders"
            | "servers"
            | "service"
            | "session"
            | "setting"
            | "shading"
            | "shallow"
            | "sharing"
            | "shorten"
            | "sidebar"
            | "signals"
            | "similar"
            | "skipped"
            | "snippet"
            | "sockets"
            | "sorting"
            | "sources"
            | "spatial"
            | "special"
            | "staging"
            | "started"
            | "startup"
            | "station"
            | "storage"
            | "streams"
            | "strings"
            | "structs"
            | "subject"
            | "submits"
            | "summary"
            | "support"
            | "surface"
            | "symbols"
            | "syncing"
            | "systems"
            | "targets"
            | "testing"
            | "threads"
            | "timeout"
            | "timings"
            | "toggles"
            | "tooling"
            | "tracker"
            | "traffic"
            | "trigger"
            | "trusted"
            | "unknown"
            | "updates"
            | "upgrade"
            | "uploads"
            | "utility"
            | "validat"
            | "version"
            | "visible"
            | "warning"
            | "watcher"
            | "weights"
            | "windows"
            | "workers"
            | "wrapper"
            | "writers"
            | "writing"
            | "response"
            | "tokens"
            | "secret"
            | "number"
            | "public"
            | "connection"
            | "invitation"
            | "remove"
            | "update"
            | "rename"
            | "select"
            | "filter"
            | "render"
            | "format"
            | "decode"
            | "encode"
            | "verify"
            | "cancel"
            | "handle"
            | "submit"
            | "reject"
            | "accept"
            | "detect"
            | "expire"
            | "record"
            | "return"
            | "insert"
            | "append"
            | "expand"
            | "reduce"
            | "modify"
            | "notify"
            | "listen"
            | "stream"
            | "export"
            | "import"
            | "backup"
            | "status"
            | "window"
            | "thread"
            | "socket"
            | "client"
            | "server"
            | "schema"
            | "parser"
            | "vector"
            | "weight"
            | "result"
            | "method"
            | "struct"
            | "symbol"
            | "module"
            | "helper"
            | "runner"
            | "worker"
            | "reader"
            | "writer"
            | "loader"
            | "sender"
            | "driver"
            | "engine"
            | "system"
            | "string"
            | "buffer"
            | "cursor"
            | "offset"
            | "length"
            | "height"
            | "column"
            | "folder"
            | "target"
            | "source"
            | "output"
            | "prefix"
            | "suffix"
            | "header"
            | "footer"
            | "button"
            | "dialog"
            | "screen"
            | "banner"
            | "policy"
            | "counts"
            | "limits"
            | "errors"
            | "events"
            | "fields"
            | "frames"
            | "inputs"
            | "labels"
            | "layers"
            | "levels"
            | "models"
            | "owners"
            | "phases"
            | "queues"
            | "ranges"
            | "routes"
            | "scores"
            | "states"
            | "stores"
            | "tables"
            | "titles"
            | "traces"
            | "values"
            | "agents"
            | "volume"
            | "mount"
            | "mounts"
            | "chart"
            | "charts"
            | "scrape"
            | "rotation"
            | "streaming"
            | "wildcard"
            | "toolkit"
            | "cluster"
            | "clusters"
            | "container"
            | "containers"
            | "namespace"
            | "namespaces"
            | "deployment"
            | "deployments"
            | "download"
            | "downloads"
            | "upload"
            | "terminal"
            | "terminals"
            | "link"
            | "links"
            | "job"
            | "jobs"
            | "disk"
            | "disks"
            | "date"
            | "dates"
            | "text"
            | "editor"
            | "editors"
            | "issue"
            | "issues"
            | "doc"
            | "docs"
            | "comment"
            | "comments"
            | "red"
            | "del"
            | "files"
            | "folders"
            | "settings"
            | "configs"
            | "requests"
            | "responses"
            | "handlers"
            | "timeouts"
            | "toolbar"
            | "angular"
            | "scalar"
            | "linear"
            | "regular"
            | "circular"
            | "modular"
            | "total"
            | "keys"
            | "work"
            | "works"
            | "working"
            | "did"
            | "can"
            | "will"
            | "should"
            | "would"
            | "could"
            | "must"
            | "may"
            | "might"
            | "have"
            | "has"
            | "had"
            | "make"
            | "need"
            | "want"
            | "cached"
            | "caching"
            | "retrying"
            | "social"
            | "login"
            | "logout"
            | "signin"
            | "signup"
            | "signout"
            | "unit"
            | "units"
            | "metric"
            | "buffers"
            | "validate"
            | "sessions"
            | "tests"
    )
}

fn is_romance_do(words: &[&str], idx: usize) -> bool {
    if idx == 0 || idx + 1 >= words.len() {
        return false;
    }
    let prev = words[idx - 1].to_ascii_lowercase();
    let next = words[idx + 1].to_ascii_lowercase();
    const EN_PRE_DO: &[&str] = &[
        "how", "what", "why", "when", "where", "which", "who", "i", "we", "you", "they", "to",
        "not", "please", "just", "also", "then", "and", "or", "if", "that", "only", "still",
        "always", "never", "can", "will", "should", "would", "could", "must", "may", "might",
        "both", "all", "some", "many", "most", "few", "other", "others", "these", "those",
        "people", "users", "agents", "workers", "clients", "servers", "threads", "tasks", "tests",
        "scripts",
    ];
    const EN_POST_DO: &[&str] = &[
        "not",
        "it",
        "this",
        "that",
        "them",
        "us",
        "me",
        "you",
        "we",
        "they",
        "i",
        "anything",
        "nothing",
        "something",
        "everything",
        "more",
        "less",
        "so",
        "well",
        "here",
        "there",
        "now",
        "when",
        "if",
        "work",
        "run",
        "use",
        "have",
        "get",
        "set",
        "make",
        "need",
        "want",
        "retry",
        "fail",
        "match",
        "return",
        "send",
        "read",
        "write",
        "check",
        "with",
        "without",
        "for",
        "about",
        "while",
    ];
    if EN_PRE_DO.contains(&prev.as_str()) || EN_POST_DO.contains(&next.as_str()) {
        return false;
    }
    let looks_en_plural = prev.len() >= 4
        && prev.ends_with('s')
        && !prev.ends_with("us")
        && !prev.ends_with("ss")
        && !prev.ends_with("is")
        && !prev.ends_with("os");
    !(looks_en_plural && (is_common_english_word(&next) || is_preserved_english_tech_term(&next)))
}

fn is_romance_no(words: &[&str], idx: usize) -> bool {
    if idx == 0 || idx + 1 >= words.len() {
        return false;
    }
    let prev = words[idx - 1].to_ascii_lowercase();
    let next = words[idx + 1].to_ascii_lowercase();
    const EN_PRE_NO: &[&str] = &[
        "with", "has", "have", "had", "is", "are", "was", "were", "return", "returns", "found",
        "find", "get", "got", "if", "when", "for", "or", "and", "but", "there", "show", "use",
        "take", "give", "leave", "make", "allow", "accept", "report", "emit",
    ];
    if EN_PRE_NO.contains(&prev.as_str()) {
        return false;
    }
    let prev_en = is_common_english_word(&prev) || is_preserved_english_tech_term(&prev);
    let next_en = is_common_english_word(&next) || is_preserved_english_tech_term(&next);
    !(prev_en && next_en)
}

/// Returns `(strong_hits, total_hits)` for non-English function words.
/// `strong_hits` counts unambiguous non-English connectors/function words that never appear
/// in English code prose (e.g. `de`, `da`, `del`, contextual `do`/`no`, `como`, `para`).
fn count_non_english_function_words(words: &[&str]) -> (usize, usize) {
    let all_two_letter_codes = words.len() >= 2 && words.iter().all(|w| w.len() == 2);
    let mut strong = 0usize;
    let mut total = 0usize;
    for (idx, w) in words.iter().enumerate() {
        let lw = w.to_ascii_lowercase();
        let in_middle = idx > 0 && idx + 1 < words.len();
        if !all_two_letter_codes
            && in_middle
            && matches!(
                lw.as_str(),
                "de" | "da" | "del" | "ao" | "aos" | "em" | "na" | "nas"
            )
        {
            strong += 1;
            total += 1;
            continue;
        }
        if lw == "do" && is_romance_do(words, idx) {
            strong += 1;
            total += 1;
            continue;
        }
        if lw == "no" && is_romance_no(words, idx) {
            strong += 1;
            total += 1;
            continue;
        }
        if matches!(
            lw.as_str(),
            "como"
                | "onde"
                | "quando"
                | "quais"
                | "qual"
                | "porque"
                | "quanto"
                | "quantos"
                | "quantas"
                | "para"
                | "pelo"
                | "pela"
                | "pelos"
                | "pelas"
                | "antes"
                | "depois"
                | "sem"
                | "entre"
                | "sobre"
                | "neste"
                | "nesta"
                | "nesse"
                | "nessa"
                | "fica"
                | "funciona"
                | "donde"
                | "cuando"
                | "cuales"
                | "pourquoi"
                | "warum"
                | "welche"
                | "nao"
                | "uma"
                | "das"
                | "que"
                | "por"
                | "los"
                | "las"
                | "una"
                | "les"
                | "une"
                | "sur"
                | "avec"
                | "pour"
                | "dans"
                | "der"
                | "und"
                | "mit"
                | "nicht"
                | "chez"
                | "aux"
                | "della"
                | "dello"
                | "dalla"
        ) {
            strong += 1;
            total += 1;
            continue;
        }
        if lw == "comment"
            && idx == 0
            && words.len() >= 3
            && !is_common_english_word(words[1])
            && !is_preserved_english_tech_term(words[1])
        {
            total += 1;
            continue;
        }
        if matches!(
            lw.as_str(),
            "dos" | "nos" | "com" | "la" | "le" | "des" | "el" | "al" | "du" | "au" | "nel" | "sul"
        ) {
            total += 1;
        }
    }
    (strong, total)
}

/// Detects unambiguous Romance infinitive verbs (`-ar`/`-ir` excluding English `-ar`/`-ir` nouns,
/// and leading `-er` infinitives like `ler`, `mover`, `remover`, `fazer`) and unambiguous
/// Romance software/UI nouns (`arquivo`, `erro`, `tarefa`, `ajustes`, `rede`, `texto`, `fila`, etc.).
fn has_romance_verb_or_noun(words: &[&str]) -> bool {
    const EN_AR_IR_EXCEPTIONS: &[&str] = &[
        "clear",
        "linear",
        "scalar",
        "regular",
        "similar",
        "circular",
        "modular",
        "granular",
        "singular",
        "angular",
        "cellular",
        "popular",
        "familiar",
        "peculiar",
        "particular",
        "nuclear",
        "solar",
        "polar",
        "lunar",
        "calendar",
        "grammar",
        "tabular",
        "dollar",
        "collar",
        "pillar",
        "scholar",
        "sugar",
        "radar",
        "sonar",
        "lidar",
        "avatar",
        "guitar",
        "bazaar",
        "mortar",
        "nectar",
        "cedar",
        "altar",
        "cigar",
        "vinegar",
        "pulsar",
        "quasar",
        "untar",
        "foobar",
        "repair",
        "unpair",
        "impair",
        "chair",
        "stair",
        "flair",
        "their",
        "elixir",
        "memoir",
        "choir",
        "nadir",
        "despair",
        "corsair",
        "affair",
        "planar",
        "molar",
        "velar",
        "vicar",
        "friar",
        "briar",
    ];
    const LEADING_ROMANCE_VERBS: &[&str] = &[
        "ler",
        "ver",
        "fazer",
        "trazer",
        "mover",
        "remover",
        "escrever",
        "obter",
        "manter",
        "conter",
        "receber",
        "devolver",
        "esconder",
        "escolher",
        "percorrer",
        "preencher",
        "proteger",
        "entender",
        "aprender",
        "descer",
        "leer",
        "hacer",
        "volver",
        "poner",
        "tener",
        "lire",
        "faire",
        "ecrire",
        "mettre",
        "prendre",
        "ouvrir",
        "fermer",
        "leggere",
        "scrivere",
        "registrar",
    ];
    const ROMANCE_NOUNS: &[&str] = &[
        "erro",
        "erros",
        "arquivo",
        "arquivos",
        "busca",
        "buscas",
        "tarefa",
        "tarefas",
        "ajuste",
        "ajustes",
        "rede",
        "redes",
        "texto",
        "textos",
        "servidor",
        "servidores",
        "disco",
        "discos",
        "fila",
        "filas",
        "limite",
        "limites",
        "formato",
        "formatos",
        "senha",
        "senhas",
        "chave",
        "chaves",
        "cofre",
        "conta",
        "contas",
        "notas",
        "banco",
        "dados",
        "tela",
        "telas",
        "janela",
        "janelas",
        "sessao",
        "usuario",
        "usuarios",
        "codigo",
        "caminho",
        "convite",
        "chamada",
        "pedido",
        "pedidos",
        "resposta",
        "respostas",
        "memoria",
        "archivo",
        "archivos",
        "carpeta",
        "carpetas",
        "tarea",
        "tareas",
        "cuenta",
        "cuentas",
        "clave",
        "claves",
        "contrasena",
        "busqueda",
        "fichero",
        "fichier",
        "fichiers",
        "dossier",
        "reseau",
        "disque",
        "serveur",
        "erreur",
        "erreurs",
        "compte",
        "parametres",
    ];
    for (idx, w) in words.iter().enumerate() {
        let lw = w.to_ascii_lowercase();
        if !lw.bytes().all(|b| b.is_ascii_alphabetic()) {
            continue;
        }
        if idx == 0 && LEADING_ROMANCE_VERBS.contains(&lw.as_str()) {
            return true;
        }
        if ROMANCE_NOUNS.contains(&lw.as_str()) {
            return true;
        }
        if lw.len() >= 5
            && (lw.ends_with("ar") || lw.ends_with("ir"))
            && !lw.ends_with("bar")
            && !lw.ends_with("dir")
            && lw != "registrar"
            && !is_common_english_word(&lw)
            && !is_preserved_english_tech_term(&lw)
            && !EN_AR_IR_EXCEPTIONS.contains(&lw.as_str())
        {
            return true;
        }
    }
    false
}

fn is_code_like_token(tok: &str) -> bool {
    if !tok.chars().any(|c| c.is_ascii_alphabetic()) {
        return false;
    }
    if tok.contains("::") || tok.contains('/') || tok.contains('_') {
        return true;
    }
    if tok.contains('.') && !tok.ends_with('.') && !tok.starts_with('.') {
        return true;
    }
    let has_upper_after_lower = tok
        .chars()
        .zip(tok.chars().skip(1))
        .any(|(a, b)| a.is_ascii_lowercase() && b.is_ascii_uppercase());
    if has_upper_after_lower {
        return true;
    }
    let ascii_letters: usize = tok.chars().filter(|c| c.is_ascii_alphabetic()).count();
    let ascii_upper: usize = tok.chars().filter(|c| c.is_ascii_uppercase()).count();
    ascii_letters >= 2 && ascii_upper == ascii_letters
}

fn is_preserved_english_tech_term(tok: &str) -> bool {
    matches!(
        tok.to_ascii_lowercase().as_str(),
        "gateway"
            | "hook"
            | "hooks"
            | "log"
            | "logs"
            | "cache"
            | "token"
            | "tokens"
            | "webhook"
            | "webhooks"
            | "timeout"
            | "payload"
            | "schema"
            | "socket"
            | "sockets"
            | "proxy"
            | "relay"
            | "stream"
            | "streams"
            | "worker"
            | "workers"
            | "shard"
            | "shards"
            | "router"
            | "plugin"
            | "plugins"
            | "prompt"
            | "prompts"
            | "snapshot"
            | "bundle"
            | "thread"
            | "threads"
            | "daemon"
            | "endpoint"
            | "endpoints"
            | "callback"
            | "callbacks"
            | "vault"
            | "workspace"
            | "worktree"
            | "sandbox"
            | "query"
            | "branch"
            | "commit"
            | "patch"
            | "diff"
            | "merge"
            | "rebase"
            | "repo"
            | "repos"
            | "git"
            | "queue"
            | "batch"
            | "chunk"
            | "chunks"
            | "retry"
            | "backoff"
            | "lease"
            | "mutex"
            | "cursor"
            | "offset"
            | "layout"
            | "canvas"
            | "script"
            | "scripts"
            | "cron"
            | "sync"
            | "auth"
            | "oauth"
            | "tag"
            | "tags"
            | "blob"
            | "blobs"
            | "peer"
            | "peers"
            | "host"
            | "hosts"
            | "bot"
            | "bots"
            | "skill"
            | "skills"
            | "onboarding"
            | "cli"
            | "gui"
            | "tui"
            | "sdk"
            | "api"
            | "url"
            | "uri"
            | "rpc"
            | "mcp"
            | "acp"
            | "mlx"
            | "ipc"
            | "ttl"
            | "stdin"
            | "stdout"
            | "stderr"
            | "css"
            | "xml"
            | "csv"
            | "pdf"
            | "sql"
            | "playwright"
            | "chromium"
            | "sqlite"
            | "postgres"
            | "redis"
            | "docker"
            | "podman"
            | "kubernetes"
            | "k8s"
            | "kubectl"
            | "ingress"
            | "egress"
            | "nginx"
            | "envoy"
            | "istio"
            | "helm"
            | "terraform"
            | "ansible"
            | "compose"
            | "dockerfile"
            | "kafka"
            | "rabbitmq"
            | "prometheus"
            | "grafana"
            | "alertmanager"
            | "webpack"
            | "vite"
            | "protobuf"
            | "graphql"
            | "websocket"
            | "websockets"
            | "interceptor"
            | "redux"
            | "thunk"
            | "react"
            | "aws"
            | "eks"
            | "ecs"
            | "gke"
            | "aks"
            | "vpc"
            | "subnet"
            | "jwt"
            | "jwks"
            | "oidc"
            | "pkce"
            | "tls"
            | "ssl"
            | "mtls"
            | "cors"
            | "wasm"
            | "ebpf"
            | "systemd"
            | "launchd"
            | "swift"
            | "swiftui"
            | "kotlin"
            | "rust"
            | "typescript"
            | "javascript"
            | "python"
            | "macos"
            | "linux"
            | "windows"
            | "ios"
            | "android"
            | "whatsapp"
            | "telegram"
            | "slack"
            | "nostr"
            | "github"
            | "homebrew"
            | "tantivy"
            | "onnx"
            | "metal"
            | "markdown"
            | "json"
            | "yaml"
            | "toml"
            | "html"
            | "http"
            | "https"
            | "grpc"
            | "regex"
            | "uuid"
            | "base64"
            | "sha256"
            | "hmac"
            | "keychain"
            | "fallback"
            | "runtime"
            | "backend"
            | "frontend"
            | "handler"
            | "middleware"
            | "pipeline"
            | "parser"
            | "tokenizer"
            | "embedder"
            | "reranker"
            | "scheduler"
            | "orchestrator"
            | "login"
            | "logout"
            | "buffer"
            | "buffers"
            | "job"
            | "jobs"
            | "config"
            | "configs"
            | "download"
            | "downloads"
            | "upload"
            | "uploads"
            | "terminal"
            | "terminals"
            | "link"
            | "links"
    )
}

fn fold_romance_word(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    for ch in word.chars() {
        let mapped = match ch {
            'á' | 'à' | 'â' | 'ã' | 'ä' | 'Á' | 'À' | 'Â' | 'Ã' | 'Ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' | 'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' | 'Ú' | 'Ù' | 'Û' | 'Ü' => 'u',
            'ç' | 'Ç' => 'c',
            'ñ' | 'Ñ' => 'n',
            other => other.to_ascii_lowercase(),
        };
        out.push(mapped);
    }
    out
}

fn short_glossary_lookup(folded: &str) -> Option<(&'static str, bool)> {
    // Returns `(english_word, is_verb)` for high-frequency PT/ES/FR software/UI terms
    // that MarianMT routinely mistranslates in short 2-4 word queries.
    let entry = match folded {
        // Verbs
        "abrir" | "ouvrir" | "aprire" => ("open", true),
        "fechar" | "cerrar" | "fermer" | "chiudere" => ("close", true),
        "mover" | "deplacer" | "spostare" => ("move", true),
        "copiar" | "copier" | "copiare" => ("copy", true),
        "apagar" | "excluir" | "deletar" | "remover" | "borrar" | "eliminar" | "supprimer"
        | "effacer" => ("delete", true),
        "cancelar" | "annuler" | "cancellare" => ("cancel", true),
        "validar" | "valider" => ("validate", true),
        "verificar" | "checar" | "verifier" => ("verify", true),
        "executar" | "rodar" | "ejecutar" | "executer" => ("run", true),
        "ler" | "leer" | "lire" | "leggere" => ("read", true),
        "escrever" | "escribir" | "ecrire" | "scrivere" => ("write", true),
        "salvar" | "guardar" | "sauvegarder" | "salvare" => ("save", true),
        "buscar" | "procurar" | "chercher" | "cercare" => ("search", true),
        "encontrar" | "achar" | "trouver" => ("find", true),
        "limpar" | "limpiar" | "nettoyer" => ("clear", true),
        "criar" | "crear" | "creer" => ("create", true),
        "editar" | "editer" => ("edit", true),
        "atualizar" | "actualizar" => ("update", true),
        "baixar" | "descargar" | "telecharger" => ("download", true),
        "carregar" | "cargar" => ("load", true),
        "enviar" | "envoyer" => ("send", true),
        "listar" | "lister" => ("list", true),
        "filtrar" | "filtrer" => ("filter", true),
        "ordenar" | "trier" => ("sort", true),
        "calcular" | "calculer" => ("calculate", true),
        "gerar" | "generar" | "generer" => ("generate", true),
        "converter" | "convertir" => ("convert", true),
        "iniciar" | "demarrer" => ("start", true),
        "parar" | "detener" | "arreter" => ("stop", true),
        "reiniciar" | "redemarrer" => ("restart", true),
        "conectar" | "connecter" => ("connect", true),
        "desconectar" | "deconnecter" => ("disconnect", true),
        "configurar" | "configurer" => ("configure", true),
        "instalar" | "installer" => ("install", true),
        "traduzir" | "traducir" | "traduire" => ("translate", true),
        "mascarar" | "masquer" => ("mask", true),
        "ocultar" | "esconder" | "cacher" => ("hide", true),
        "mostrar" | "exibir" | "afficher" => ("show", true),
        "retomar" | "continuar" | "reprendre" => ("resume", true),
        "retentar" | "reintentar" | "reessayer" => ("retry", true),
        "trocar" | "mudar" | "alterar" | "cambiar" => ("change", true),
        "redefinir" | "resetar" | "restaurar" | "restablecer" | "reinitialiser" => ("reset", true),
        "criptografar" | "cifrar" | "chiffrer" => ("encrypt", true),
        "descriptografar" | "descifrar" | "dechiffrer" => ("decrypt", true),
        "autenticar" | "authentifier" => ("authenticate", true),
        "corrigir" | "arreglar" | "corriger" => ("fix", true),
        "importar" | "importer" => ("import", true),
        "exportar" | "exporter" => ("export", true),
        "desinstalar" | "desinstaller" => ("uninstall", true),
        "receber" | "recibir" | "recevoir" => ("receive", true),
        "bloquear" | "bloquer" => ("lock", true),
        "desbloquear" | "debloquer" => ("unlock", true),
        "expirar" | "expirer" => ("expire", true),
        "renovar" | "renouveler" => ("renew", true),
        "revogar" | "revocar" | "revoquer" => ("revoke", true),
        "codificar" | "encoder" => ("encode", true),
        "decodificar" | "decoder" => ("decode", true),
        "formatar" | "formatear" | "formater" => ("format", true),
        "comprimir" | "compresser" => ("compress", true),
        "agendar" | "programar" => ("schedule", true),
        "notificar" | "notifier" => ("notify", true),
        "renomear" | "renombrar" | "renommer" => ("rename", true),
        "sincronizar" | "synchroniser" => ("sync", true),
        "indexar" | "indexer" => ("index", true),
        // Nouns
        "arquivo" | "archivo" | "fichero" | "fichier" => ("file", false),
        "arquivos" | "archivos" | "ficheros" | "fichiers" => ("files", false),
        "pasta" | "carpeta" | "dossier" => ("folder", false),
        "pastas" | "carpetas" | "dossiers" => ("folders", false),
        "busca" | "busqueda" | "recherche" => ("search", false),
        "tarefa" | "tarea" | "tache" => ("task", false),
        "tarefas" | "tareas" | "taches" => ("tasks", false),
        "ajuste" | "ajustes" | "configuracao" | "configuracoes" | "configuracion"
        | "parametres" => ("settings", false),
        "erro" | "erreur" => ("error", false),
        "erros" | "errores" | "erreurs" => ("errors", false),
        "rede" | "red" | "reseau" => ("network", false),
        "disco" | "disque" => ("disk", false),
        "data" | "fecha" => ("date", false),
        "texto" | "texte" => ("text", false),
        "servidor" | "serveur" => ("server", false),
        "servidores" | "serveurs" => ("servers", false),
        "limite" => ("limit", false),
        "limites" => ("limits", false),
        "fila" | "cola" => ("queue", false),
        "filas" | "colas" => ("queues", false),
        "tamanho" | "tamano" | "taille" => ("size", false),
        "sessao" | "sesion" => ("session", false),
        "sessoes" | "sesiones" => ("sessions", false),
        "teste" | "prueba" => ("test", false),
        "testes" | "pruebas" => ("tests", false),
        "senha" | "contrasena" => ("password", false),
        "senhas" | "contrasenas" => ("passwords", false),
        "chave" | "clave" | "cle" => ("key", false),
        "chaves" | "claves" | "cles" => ("keys", false),
        "cofre" => ("vault", false),
        "conta" | "cuenta" | "compte" => ("account", false),
        "contas" | "cuentas" | "comptes" => ("accounts", false),
        "nota" => ("note", false),
        "notas" => ("notes", false),
        "banco" => ("database", false),
        "dados" | "datos" | "donnees" => ("data", false),
        "tela" | "pantalla" | "ecran" => ("screen", false),
        "janela" | "ventana" | "fenetre" => ("window", false),
        "usuario" | "utilisateur" => ("user", false),
        "usuarios" | "utilisateurs" => ("users", false),
        "codigo" => ("code", false),
        "caminho" | "ruta" | "chemin" => ("path", false),
        "endereco" | "direccion" | "adresse" => ("address", false),
        "convite" | "invitacion" => ("invitation", false),
        "pedido" | "requisicao" => ("request", false),
        "pedidos" | "requisicoes" => ("requests", false),
        "resposta" | "respuesta" | "reponse" => ("response", false),
        "respostas" | "respuestas" | "reponses" => ("responses", false),
        "memoria" | "memoire" => ("memory", false),
        "mensagem" | "mensaje" => ("message", false),
        "mensagens" | "mensajes" => ("messages", false),
        "formato" => ("format", false),
        "permissao" | "permiso" => ("permission", false),
        "permissoes" | "permisos" => ("permissions", false),
        "conexao" | "conexion" | "connexion" => ("connection", false),
        "historico" | "historial" => ("history", false),
        "cabecalho" | "encabezado" => ("header", false),
        "cabecalhos" | "encabezados" => ("headers", false),
        "modelo" | "modele" => ("model", false),
        "modelos" | "modeles" => ("models", false),
        "formulario" | "formulaire" => ("form", false),
        "formularios" | "formulaires" => ("forms", false),
        "trabalho" | "trabajo" => ("job", false),
        "trabalhos" | "trabajos" => ("jobs", false),
        "baixado" | "baixada" | "baixados" | "baixadas" | "descargado" | "descargada"
        | "descargados" | "descargadas" => ("downloaded", false),
        "limitado" | "limitada" | "limitados" | "limitadas" => ("limited", false),
        "pendente" | "pendentes" | "pendiente" | "pendientes" => ("pending", false),
        "ativo" | "ativa" | "ativos" | "ativas" | "activo" | "activa" => ("active", false),
        "arquivado" | "arquivada" | "arquivados" | "arquivadas" | "archivado" | "archivada" => {
            ("archived", false)
        }
        "padrao" | "predeterminado" => ("default", false),
        "remoto" | "remota" => ("remote", false),
        "publico" | "publica" => ("public", false),
        "privado" | "privada" => ("private", false),
        "invalido" | "invalida" => ("invalid", false),
        "valido" | "valida" => ("valid", false),
        "expirado" | "expirada" => ("expired", false),
        "duplicado" | "duplicada" => ("duplicate", false),
        "vazio" | "vazia" | "vacio" | "vacia" => ("empty", false),
        _ => return None,
    };
    Some(entry)
}

fn is_post_noun_adjective(en: &str) -> bool {
    matches!(
        en,
        "downloaded"
            | "limited"
            | "pending"
            | "active"
            | "archived"
            | "default"
            | "local"
            | "remote"
            | "public"
            | "private"
            | "invalid"
            | "valid"
            | "expired"
            | "duplicate"
            | "empty"
    )
}

fn singularize_noun_modifier(word: &str) -> &str {
    match word {
        "tokens" => "token",
        "jobs" => "job",
        "files" => "file",
        "folders" => "folder",
        "sessions" => "session",
        "notes" => "note",
        "tasks" => "task",
        "errors" => "error",
        "keys" => "key",
        "buffers" => "buffer",
        "servers" => "server",
        "users" => "user",
        "requests" => "request",
        "responses" => "response",
        "messages" => "message",
        "headers" => "header",
        "queues" => "queue",
        "tests" => "test",
        _ => word,
    }
}

/// Deterministic single-word translation for unambiguous Romance technical terms (e.g.
/// `senha` -> `password`, `arquivo` -> `file`, `erro` -> `error`) while never translating
/// English words or bilingual cognates (`data`, `status`, `config`, `token`).
fn translate_single_technical_word(word: &str) -> Option<&'static str> {
    if is_code_like_token(word)
        || is_common_english_word(word)
        || is_preserved_english_tech_term(word)
    {
        return None;
    }
    let folded = fold_romance_word(word);
    let (en, _) = short_glossary_lookup(&folded)?;
    if word.eq_ignore_ascii_case(en) {
        return None;
    }
    Some(en)
}

/// Match multi-word Romance technical idioms that cannot be translated word-by-word
/// (e.g. `tentar novamente` / `tentar de novo` -> `retry`, `mot de passe` -> `password`).
/// Returns `(consumed_words, english_term, is_verb)`.
fn match_glossary_phrase(folded_words: &[String]) -> Option<(usize, &'static str, bool)> {
    match folded_words {
        [a, b, c, ..]
            if matches!(a.as_str(), "tentar" | "tente" | "tentando" | "intentar")
                && b == "de"
                && matches!(c.as_str(), "novo" | "nuevo") =>
        {
            Some((3, "retry", true))
        }
        [a, b, ..]
            if matches!(a.as_str(), "tentar" | "tente" | "tentando" | "intentar")
                && matches!(b.as_str(), "novamente" | "nuevamente") =>
        {
            Some((2, "retry", true))
        }
        [a, b, c, ..] if a == "mot" && b == "de" && c == "passe" => Some((3, "password", false)),
        [a, b, c, ..] if a == "mots" && b == "de" && c == "passe" => Some((3, "passwords", false)),
        _ => None,
    }
}

/// Fast deterministic technical glossary for short (1-5 word) non-English software queries
/// (`senha` -> `password`, `mover arquivo` -> `move file`, `limite de tokens` -> `token limit`,
/// `fila de jobs` -> `job queue`, `erro de login` -> `login error`, `tamanho do buffer` ->
/// `buffer size`, `ejecutar pruebas` -> `run tests`, `excluir sessão` -> `delete session`,
/// `validar token` -> `validate token`, `tentar novamente` -> `retry`, `mot de passe` -> `password`).
/// Returns `None` for full sentences or words outside the glossary so MarianMT handles rich prose.
pub(crate) fn translate_short_technical_query(query: &str) -> Option<String> {
    let raw_words: Vec<&str> = query
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '.'))
        .filter(|w| !w.is_empty())
        .collect();
    if raw_words.is_empty() || raw_words.len() > 5 {
        return None;
    }
    if raw_words.len() == 1 {
        return translate_single_technical_word(raw_words[0]).map(str::to_owned);
    }
    let folded_words: Vec<String> = raw_words.iter().map(|w| fold_romance_word(w)).collect();
    let first_folded = folded_words[0].as_str();
    if matches!(
        first_folded,
        "como"
            | "qual"
            | "quais"
            | "onde"
            | "quando"
            | "porque"
            | "por"
            | "donde"
            | "cuando"
            | "cual"
            | "cuales"
            | "comment"
            | "pourquoi"
            | "quel"
            | "quelle"
            | "come"
            | "dove"
    ) {
        return None;
    }

    let mut content: Vec<(String, bool)> = Vec::new();
    let mut connector_between: Option<usize> = None;
    let mut translated_count = 0usize;

    let mut idx = 0usize;
    while idx < raw_words.len() {
        if let Some((consumed, en, is_verb)) = match_glossary_phrase(&folded_words[idx..]) {
            translated_count += 1;
            content.push((en.to_owned(), is_verb));
            idx += consumed;
            continue;
        }
        let raw = raw_words[idx];
        let folded = folded_words[idx].as_str();
        idx += 1;
        if matches!(folded, "de" | "do" | "da" | "dos" | "das" | "del" | "al") {
            if content.len() == 1 && connector_between.is_none() {
                connector_between = Some(1);
                translated_count += 1;
                continue;
            }
            return None;
        }
        if matches!(
            folded,
            "a" | "o" | "os" | "as" | "el" | "la" | "los" | "las" | "um" | "uma" | "un" | "una"
        ) {
            continue;
        }
        if let Some((en, is_verb)) = short_glossary_lookup(folded) {
            if !raw.eq_ignore_ascii_case(en) {
                translated_count += 1;
            }
            content.push((en.to_owned(), is_verb));
        } else if is_code_like_token(raw)
            || is_common_english_word(raw)
            || is_preserved_english_tech_term(raw)
        {
            content.push((raw.to_ascii_lowercase(), false));
        } else {
            return None;
        }
    }

    if translated_count == 0 || content.is_empty() {
        return None;
    }

    // Romance `A de B` noun compound -> English `B A` (`limite de tokens` -> `token limit`,
    // `fila de jobs` -> `job queue`, `erro de login` -> `login error`,
    // `tamanho do buffer` -> `buffer size`), except quantifiers like `total de tokens` -> `total tokens`.
    if connector_between == Some(1) && content.len() == 2 && !content[0].1 {
        let head = &content[0].0;
        let modifier = &content[1].0;
        if matches!(head.as_str(), "total" | "max" | "min" | "list" | "count") {
            return Some(format!("{head} {modifier}"));
        }
        let adj = singularize_noun_modifier(modifier);
        return Some(format!("{adj} {head}"));
    }

    // Reorder Romance `noun + adjective` (`excluir modelo baixado` -> `delete downloaded model`)
    let mut words: Vec<String> = content.into_iter().map(|(w, _)| w).collect();
    if words.len() >= 2 {
        let mut i = 1;
        while i < words.len() {
            if is_post_noun_adjective(&words[i]) && !is_post_noun_adjective(&words[i - 1]) {
                words.swap(i - 1, i);
                i += 2;
            } else {
                i += 1;
            }
        }
    }
    Some(words.join(" "))
}

/// Partial deterministic technical glossary fallback used when no neural ONNX translator is
/// active (or when ONNX returned `None`): translates every known Romance technical term in a
/// phrase while preserving unknown words instead of dropping the entire translation (e.g.
/// `descalibrar senha` -> `descalibrar password`).
pub(crate) fn translate_partial_technical_query(query: &str) -> Option<String> {
    if !needs_translation(query) {
        return None;
    }
    let raw_words: Vec<&str> = query
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '.'))
        .filter(|w| !w.is_empty())
        .collect();
    if raw_words.is_empty() || raw_words.len() > 8 {
        return None;
    }
    let folded_words: Vec<String> = raw_words.iter().map(|w| fold_romance_word(w)).collect();
    let mut out: Vec<String> = Vec::with_capacity(raw_words.len());
    let mut translated_count = 0usize;
    let mut idx = 0usize;
    while idx < raw_words.len() {
        if let Some((consumed, en, _)) = match_glossary_phrase(&folded_words[idx..]) {
            translated_count += 1;
            out.push(en.to_owned());
            idx += consumed;
            continue;
        }
        let raw = raw_words[idx];
        let folded = folded_words[idx].as_str();
        idx += 1;
        if is_code_like_token(raw)
            || is_common_english_word(raw)
            || is_preserved_english_tech_term(raw)
        {
            out.push(raw.to_ascii_lowercase());
            continue;
        }
        if matches!(
            folded,
            "a" | "o"
                | "os"
                | "as"
                | "um"
                | "uma"
                | "de"
                | "do"
                | "da"
                | "dos"
                | "das"
                | "del"
                | "el"
                | "la"
                | "los"
                | "las"
                | "un"
                | "una"
        ) {
            continue;
        }
        if let Some((en, _)) = short_glossary_lookup(folded) {
            if !raw.eq_ignore_ascii_case(en) {
                translated_count += 1;
            }
            out.push(en.to_owned());
        } else {
            out.push(folded.to_owned());
        }
    }
    if translated_count == 0 || out.is_empty() {
        return None;
    }
    let joined = out.join(" ");
    (!joined.eq_ignore_ascii_case(query.trim())).then_some(joined)
}

/// Unambiguous Romance software nouns that MarianMT routinely mistranslates in longer sentences
/// (e.g. `fila` -> `line`, `pruebas` -> `evidence`), mapped to shielded English technical nouns
/// before NMT encoding.
fn romance_mt_noun_override(core: &str) -> Option<&'static str> {
    match fold_romance_word(core).as_str() {
        "fila" | "cola" => Some("queue"),
        "filas" | "colas" => Some("queues"),
        "pruebas" => Some("tests"),
        _ => None,
    }
}

/// Shield code identifiers, filenames, acronyms, and universal English software loanwords
/// with opaque numeric placeholders before NMT encoding so MarianMT never mistranslates or
/// corrupts them (e.g. `latest.json` -> `entrepreneurship.json`, `WhatsApp` -> `LDsApp`,
/// `RPC` -> `CPR`, `rust` -> `initials`, `hooks` -> `reconnections`), then restore them in
/// their exact grammatical slots via [`restore_tech_tokens`].
pub(crate) fn shield_tech_tokens(query: &str) -> (String, Vec<(String, String)>) {
    // Distinct 4-digit primes with zero shared adjacent digit pairs so MarianMT's
    // 3-gram repeat-ban (`collect_repeat_bans`) never collides across multiple placeholders.
    const PLACEHOLDER_CODES: &[&str] = &[
        "4817", "5923", "6379", "8291", "9467", "3581", "2749", "6197", "7349", "5189", "8641",
        "4273",
    ];
    let mut placeholders: Vec<(String, String)> = Vec::new();
    let mut out_parts: Vec<String> = Vec::new();
    let mut code_idx: usize = 0;

    for raw in query.split_whitespace() {
        let trim_pred = |c: char| {
            !c.is_alphanumeric() && c != '_' && c != '-' && c != '/' && c != ':' && c != '.'
        };
        let lead_len = raw.find(|c: char| !trim_pred(c)).unwrap_or(raw.len());
        let leading = &raw[..lead_len];
        let rest = &raw[lead_len..];
        let core_end = rest
            .rfind(|c: char| !trim_pred(c))
            .map(|idx| idx + rest[idx..].chars().next().map_or(0, char::len_utf8))
            .unwrap_or(0);
        let core = &rest[..core_end];
        let trailing = &rest[core_end..];

        let mapped_override = romance_mt_noun_override(core);
        let should_shield = core.len() >= 2
            && core.chars().any(|c| c.is_ascii_alphabetic())
            && (mapped_override.is_some()
                || is_code_like_token(core)
                || is_preserved_english_tech_term(core));

        if should_shield {
            let mut ph_opt: Option<String> = None;
            while code_idx < PLACEHOLDER_CODES.len() {
                let candidate = PLACEHOLDER_CODES[code_idx];
                code_idx += 1;
                if !query.contains(candidate) {
                    ph_opt = Some(candidate.to_owned());
                    break;
                }
            }
            if let Some(ph) = ph_opt {
                out_parts.push(format!("{leading}{ph}{trailing}"));
                let restored_tok = mapped_override.unwrap_or(core).to_owned();
                placeholders.push((ph, restored_tok));
            } else {
                out_parts.push(raw.to_owned());
            }
        } else {
            out_parts.push(raw.to_owned());
        }
    }

    (out_parts.join(" "), placeholders)
}

/// Capitalize the leading letter and append `?` for Romance interrogative queries so
/// MarianMT (`opus-mt-ROMANCE-en`, trained on punctuated sentences) parses them as full
/// questions rather than mid-sentence subordinate clauses.
pub(crate) fn format_query_for_mt(query: &str) -> String {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut chars = trimmed.chars();
    let mut out = String::with_capacity(trimmed.len() + 2);
    if let Some(first) = chars.next() {
        if first.is_lowercase() {
            for up in first.to_uppercase() {
                out.push(up);
            }
        } else {
            out.push(first);
        }
        out.push_str(chars.as_str());
    }
    let first_word = trimmed
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphabetic())
        .to_lowercase();
    let is_interrogative = matches!(
        first_word.as_str(),
        "como"
            | "qual"
            | "quais"
            | "onde"
            | "quando"
            | "quem"
            | "porque"
            | "por"
            | "cómo"
            | "cuál"
            | "cuáles"
            | "dónde"
            | "cuándo"
            | "quién"
            | "qué"
            | "comment"
            | "quel"
            | "quelle"
            | "quels"
            | "quelles"
            | "où"
            | "quand"
            | "pourquoi"
            | "come"
            | "quale"
            | "quali"
            | "dove"
            | "perché"
    ) || trimmed.to_lowercase().starts_with("o que ");
    if is_interrogative && !out.ends_with(['?', '.', '!']) {
        out.push('?');
    }
    out
}

pub(crate) fn restore_tech_tokens(translated: &str, placeholders: &[(String, String)]) -> String {
    if placeholders.is_empty() {
        return translated.to_owned();
    }
    let mut out = translated.to_owned();
    for (ph, orig) in placeholders {
        let mut rebuilt = String::with_capacity(out.len() + orig.len());
        let bytes = out.as_bytes();
        let mut cursor = 0usize;
        while let Some(rel) = out[cursor..].find(ph.as_str()) {
            let start = cursor + rel;
            let end = start + ph.len();
            let prev_is_alnum = start > 0 && bytes[start - 1].is_ascii_alphanumeric();
            let next_is_alnum = end < bytes.len() && bytes[end].is_ascii_alphanumeric();
            if !prev_is_alnum && !next_is_alnum {
                rebuilt.push_str(&out[cursor..start]);
                rebuilt.push_str(orig);
                cursor = end;
            } else {
                rebuilt.push_str(&out[cursor..end]);
                cursor = end;
            }
        }
        rebuilt.push_str(&out[cursor..]);
        out = rebuilt;
    }
    out
}

pub(crate) fn extract_preserved_identifiers(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for raw in query.split_whitespace() {
        let tok = raw.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '_' && c != '-' && c != '/' && c != ':' && c != '.'
        });
        if tok.len() >= 3 && (is_code_like_token(tok) || is_preserved_english_tech_term(tok)) {
            let key = tok.to_ascii_lowercase();
            if seen.insert(key) {
                out.push(tok.to_owned());
            }
        }
    }
    out
}

#[cfg(feature = "onnx")]
fn contains_term_or_singular(lower_text: &str, term: &str) -> bool {
    let lt = term.to_ascii_lowercase();
    if lower_text.contains(&lt) {
        return true;
    }
    if lt.len() > 4 && lt.ends_with('s') {
        let singular = &lt[..lt.len() - 1];
        if lower_text.contains(singular) {
            return true;
        }
    }
    false
}

/// Fix MarianMT (`opus-mt-ROMANCE-en`) mistaking a sentence-initial Romance interrogative
/// (`como ...` / `cómo ...` / `comme ...` / `come ...`) for the conjunction `as ...` / `like ...`.
/// Runs in O(1) without a second ONNX decoder pass, preserving all other translated words.
pub(crate) fn fix_leading_interrogative_as(orig: &str, translated: &str) -> String {
    let orig_first = orig
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphabetic())
        .to_lowercase();
    if !matches!(orig_first.as_str(), "como" | "cómo" | "comme" | "come") {
        return translated.to_owned();
    }
    let trimmed = translated.trim();
    for prefix in ["as ", "As ", "like ", "Like "] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return format!("how {rest}");
        }
    }
    translated.to_owned()
}

pub(crate) fn collect_repeat_bans(generated: &[u32], pad_ban: i64) -> Vec<i64> {
    let mut banned = Vec::with_capacity(6);
    banned.push(pad_ban);
    let len = generated.len();
    if len >= 2 {
        let prev1 = generated[len - 1];
        let prev2 = generated[len - 2];
        // Prevent 3 identical tokens in a row (`A A [A]`)
        if prev1 == prev2 {
            banned.push(prev1 as i64);
        }
        // Prevent immediate 2-token cycle (`A B A [B]`)
        if len >= 3 && generated[len - 3] == prev1 {
            banned.push(prev2 as i64);
        }
        // Standard HuggingFace no_repeat_ngram_size=3: ban any token that would repeat a 3-gram
        for i in 0..len.saturating_sub(2) {
            if generated[i] == prev2 && generated[i + 1] == prev1 {
                let next = generated[i + 2] as i64;
                if !banned.contains(&next) {
                    banned.push(next);
                }
            }
        }
    }
    banned
}

pub(crate) fn patch_marian_tokenizer_json(raw: &[u8]) -> Option<Vec<u8>> {
    let mut json = serde_json::from_slice::<serde_json::Value>(raw).ok()?;
    let mut modified = false;

    // 1. Optimum-exported MarianMT tokenizer.json sometimes writes
    //    `"normalizer": {"type": "Precompiled", "precompiled_charsmap": null}`,
    //    which `tokenizers 1.0` rejects. Replace null Precompiled normalizer with NFKC cleanly.
    let needs_norm_fix = json
        .get("normalizer")
        .and_then(|n| n.as_object())
        .is_some_and(|obj| {
            obj.get("type").and_then(|t| t.as_str()) == Some("Precompiled")
                && obj
                    .get("precompiled_charsmap")
                    .is_none_or(serde_json::Value::is_null)
        });
    if needs_norm_fix {
        json["normalizer"] = serde_json::json!({"type": "NFKC"});
        modified = true;
    }

    // 2. Xenova/opus-mt-ROMANCE-en tokenizer.json sets `model.unk_id = 2` (which is `","`!)
    //    instead of `1` (`"<unk>"`), corrupting out-of-vocab characters into commas.
    let unk_is_at_1 = json
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.get(1))
        .and_then(|entry| entry.as_array())
        .and_then(|pair| pair.first())
        .and_then(|tok| tok.as_str())
        == Some("<unk>");
    let current_unk_id = json
        .get("model")
        .and_then(|m| m.get("unk_id"))
        .and_then(|u| u.as_u64());
    if unk_is_at_1 && current_unk_id != Some(1) {
        if let Some(model_obj) = json.get_mut("model").and_then(|m| m.as_object_mut()) {
            model_obj.insert("unk_id".to_owned(), serde_json::json!(1));
            modified = true;
        }
    }

    if modified {
        serde_json::to_vec(&json).ok()
    } else {
        None
    }
}

#[cfg(feature = "onnx")]
#[derive(Debug, serde::Deserialize)]
struct MarianConfig {
    decoder_start_token_id: i64,
    eos_token_id: i64,
    #[serde(default)]
    pad_token_id: Option<i64>,
    #[serde(default = "default_decoder_layers")]
    decoder_layers: usize,
}

#[cfg(feature = "onnx")]
fn default_decoder_layers() -> usize {
    6
}

#[cfg(feature = "onnx")]
struct LoadedMarian {
    encoder: Session,
    decoder_first: Session,
    decoder_past: Session,
    tokenizer: Tokenizer,
    cfg: MarianConfig,
}

#[cfg(feature = "onnx")]
impl LoadedMarian {
    fn is_cached(repo_id: &str, cache_dir: &Path) -> bool {
        models::cached_hf_file(cache_dir, repo_id, "config.json").is_some()
            && models::cached_hf_file(cache_dir, repo_id, "tokenizer.json").is_some()
            && (models::cached_hf_file(cache_dir, repo_id, "onnx/encoder_model_quantized.onnx")
                .is_some()
                || models::cached_hf_file(cache_dir, repo_id, "onnx/encoder_model_int8.onnx")
                    .is_some())
            && (models::cached_hf_file(cache_dir, repo_id, "onnx/decoder_model_quantized.onnx")
                .is_some()
                || models::cached_hf_file(cache_dir, repo_id, "onnx/decoder_model_int8.onnx")
                    .is_some())
            && (models::cached_hf_file(
                cache_dir,
                repo_id,
                "onnx/decoder_with_past_model_quantized.onnx",
            )
            .is_some()
                || models::cached_hf_file(
                    cache_dir,
                    repo_id,
                    "onnx/decoder_with_past_model_int8.onnx",
                )
                .is_some())
    }

    fn load(repo_id: &str, cache_dir: &Path) -> Result<Self> {
        let cached = Self::is_cached(repo_id, cache_dir);
        if !cached && !models::is_auto_download_allowed() {
            anyhow::bail!(
                "translator model {repo_id} is not downloaded; run `memento models download`"
            );
        }
        fs::create_dir_all(cache_dir)
            .with_context(|| format!("create translator cache dir {}", cache_dir.display()))?;
        let get_file = |filename: &str| -> Result<PathBuf> {
            if let Some(local) = models::cached_hf_file(cache_dir, repo_id, filename) {
                return Ok(local);
            }
            let api = ApiBuilder::new()
                .with_cache_dir(cache_dir.to_path_buf())
                .with_progress(false)
                .build()
                .context("init hf-hub api for translator")?;
            api.model(repo_id.to_owned())
                .get(filename)
                .with_context(|| format!("download {repo_id}/{filename}"))
        };

        let cfg_path = get_file("config.json")?;
        let cfg: MarianConfig =
            serde_json::from_slice(&fs::read(&cfg_path)?).context("parse MarianMT config.json")?;

        let tok_path = get_file("tokenizer.json")?;
        let tokenizer = load_marian_tokenizer(&tok_path)?;

        let enc_path = get_file("onnx/encoder_model_quantized.onnx")
            .or_else(|_| get_file("onnx/encoder_model_int8.onnx"))
            .with_context(|| format!("load {repo_id} quantized encoder"))?;

        let dec_first_path = get_file("onnx/decoder_model_quantized.onnx")
            .or_else(|_| get_file("onnx/decoder_model_int8.onnx"))
            .with_context(|| format!("load {repo_id} quantized first-step decoder"))?;
        let dec_past_path = get_file("onnx/decoder_with_past_model_quantized.onnx")
            .or_else(|_| get_file("onnx/decoder_with_past_model_int8.onnx"))
            .with_context(|| format!("load {repo_id} quantized past decoder"))?;

        let env = shared_ort_environment()?;
        let threads = 2usize;

        let build_sess = |path: &Path| -> Result<Session> {
            Session::builder(&env)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow::anyhow!("ort builder: {e}"))?
                .with_intra_threads(threads)
                .map_err(|e| anyhow::anyhow!("ort threads: {e}"))?
                .with_memory_pattern(false)
                .map_err(|e| anyhow::anyhow!("ort mem pattern: {e}"))?
                .with_execution_providers([OrtCpuEp::default().with_arena_allocator(false).build()])
                .map_err(|e| anyhow::anyhow!("ort cpu ep: {e}"))?
                .commit_from_file(path)
                .with_context(|| format!("load {}", path.display()))
        };

        let encoder = build_sess(&enc_path)?;
        let decoder_first = build_sess(&dec_first_path)?;
        let decoder_past = build_sess(&dec_past_path)?;

        Ok(Self {
            encoder,
            decoder_first,
            decoder_past,
            tokenizer,
            cfg,
        })
    }

    fn translate(&mut self, text: &str) -> Result<String> {
        let mut enc_opts = EncodeOptions::default();
        enc_opts.add_special_tokens = true;
        let encodings = self
            .tokenizer
            .encode(text, &enc_opts)
            .wait()
            .map_err(|e| anyhow::anyhow!("tokenize translator input: {e}"))?;
        let Some(enc) = encodings.first() else {
            return Ok(String::new());
        };
        let mut input_ids: Vec<i64> = enc.ids().iter().map(|&id| id as i64).collect();
        if input_ids.len() > 128 {
            input_ids.truncate(127);
            input_ids.push(self.cfg.eos_token_id);
        }
        if input_ids.last().copied() != Some(self.cfg.eos_token_id) {
            input_ids.push(self.cfg.eos_token_id);
        }
        let enc_len = input_ids.len();
        let attention_mask: Vec<i64> = vec![1; enc_len];

        let enc_mask_val = Value::from_array(([1usize, enc_len], attention_mask))?;

        // 1. Run encoder once
        let enc_inputs: Vec<(Cow<'static, str>, SessionInputValue<'_>)> = vec![
            (
                Cow::Borrowed("input_ids"),
                Value::from_array(([1usize, enc_len], input_ids))?.into(),
            ),
            (
                Cow::Borrowed("attention_mask"),
                SessionInputValue::from(&enc_mask_val),
            ),
        ];
        let mut enc_outputs = self.encoder.run(enc_inputs)?;
        let enc_hidden_val = enc_outputs
            .remove("last_hidden_state")
            .ok_or_else(|| anyhow::anyhow!("encoder returned no last_hidden_state"))?;
        drop(enc_outputs);

        // 2. Step 0 via dedicated first-step decoder (computes encoder KV once, zero-copy!)
        let num_layers = self.cfg.decoder_layers;
        let pad_ban = self
            .cfg
            .pad_token_id
            .unwrap_or(self.cfg.decoder_start_token_id);
        let mut generated: Vec<u32> = Vec::with_capacity(MAX_DECODE_STEPS);

        let first_inputs: Vec<(Cow<'static, str>, SessionInputValue<'_>)> = vec![
            (
                Cow::Borrowed("encoder_attention_mask"),
                SessionInputValue::from(&enc_mask_val),
            ),
            (
                Cow::Borrowed("input_ids"),
                Value::from_array(([1usize, 1usize], vec![self.cfg.decoder_start_token_id]))?
                    .into(),
            ),
            (
                Cow::Borrowed("encoder_hidden_states"),
                SessionInputValue::from(&enc_hidden_val),
            ),
        ];
        let mut first_outputs = self.decoder_first.run(first_inputs)?;
        let first_id_opt = if let Some(v) = first_outputs.get("logits") {
            let (s, d) = v.try_extract_tensor::<f32>()?;
            argmax_last_logit(s, d, &[pad_ban])
        } else {
            let first = first_outputs
                .iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("decoder_first returned no logits"))?;
            let (s, d) = first.1.try_extract_tensor::<f32>()?;
            argmax_last_logit(s, d, &[pad_ban])
        };
        let Some(mut cur_token) = first_id_opt else {
            return Ok(String::new());
        };
        if cur_token == self.cfg.eos_token_id {
            return Ok(String::new());
        }
        generated.push(cur_token as u32);

        // Take ownership of step-0 ORT KV tensors directly (zero Rust Vec<f32> copies!).
        let mut dec_k = Vec::with_capacity(num_layers);
        let mut dec_v = Vec::with_capacity(num_layers);
        let mut enc_k = Vec::with_capacity(num_layers);
        let mut enc_v = Vec::with_capacity(num_layers);
        let mut past_dec_k_names = Vec::with_capacity(num_layers);
        let mut past_dec_v_names = Vec::with_capacity(num_layers);
        let mut past_enc_k_names = Vec::with_capacity(num_layers);
        let mut past_enc_v_names = Vec::with_capacity(num_layers);
        let mut pres_dec_k_names = Vec::with_capacity(num_layers);
        let mut pres_dec_v_names = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let pdk = format!("present.{layer}.decoder.key");
            let pdv = format!("present.{layer}.decoder.value");
            let pek = format!("present.{layer}.encoder.key");
            let pev = format!("present.{layer}.encoder.value");
            dec_k.push(
                first_outputs
                    .remove(&pdk)
                    .ok_or_else(|| anyhow::anyhow!("missing decoder_first output {pdk}"))?,
            );
            dec_v.push(
                first_outputs
                    .remove(&pdv)
                    .ok_or_else(|| anyhow::anyhow!("missing decoder_first output {pdv}"))?,
            );
            enc_k.push(
                first_outputs
                    .remove(&pek)
                    .ok_or_else(|| anyhow::anyhow!("missing decoder_first output {pek}"))?,
            );
            enc_v.push(
                first_outputs
                    .remove(&pev)
                    .ok_or_else(|| anyhow::anyhow!("missing decoder_first output {pev}"))?,
            );
            past_dec_k_names.push(format!("past_key_values.{layer}.decoder.key"));
            past_dec_v_names.push(format!("past_key_values.{layer}.decoder.value"));
            past_enc_k_names.push(format!("past_key_values.{layer}.encoder.key"));
            past_enc_v_names.push(format!("past_key_values.{layer}.encoder.value"));
            pres_dec_k_names.push(pdk);
            pres_dec_v_names.push(pdv);
        }
        drop(first_outputs);

        // 3. Steps 1..MAX_DECODE_STEPS via dedicated `decoder_with_past` (zero-copy KV passing!)
        for _step in 1..MAX_DECODE_STEPS {
            let mut dec_outputs = {
                let mut past_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
                    Vec::with_capacity(2 + num_layers * 4);
                past_inputs.push((
                    Cow::Borrowed("encoder_attention_mask"),
                    SessionInputValue::from(&enc_mask_val),
                ));
                past_inputs.push((
                    Cow::Borrowed("input_ids"),
                    Value::from_array(([1usize, 1usize], vec![cur_token]))?.into(),
                ));
                for layer in 0..num_layers {
                    past_inputs.push((
                        Cow::Borrowed(past_dec_k_names[layer].as_str()),
                        SessionInputValue::from(&dec_k[layer]),
                    ));
                    past_inputs.push((
                        Cow::Borrowed(past_dec_v_names[layer].as_str()),
                        SessionInputValue::from(&dec_v[layer]),
                    ));
                    past_inputs.push((
                        Cow::Borrowed(past_enc_k_names[layer].as_str()),
                        SessionInputValue::from(&enc_k[layer]),
                    ));
                    past_inputs.push((
                        Cow::Borrowed(past_enc_v_names[layer].as_str()),
                        SessionInputValue::from(&enc_v[layer]),
                    ));
                }
                self.decoder_past.run(past_inputs)?
            };
            let banned = collect_repeat_bans(&generated, pad_ban);
            let next_id_opt: Option<i64> = if let Some(v) = dec_outputs.get("logits") {
                let (logits_shape, logits_data) = v.try_extract_tensor::<f32>()?;
                argmax_last_logit(logits_shape, logits_data, &banned)
            } else {
                let first = dec_outputs
                    .iter()
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("decoder_past returned no logits"))?;
                let (logits_shape, logits_data) = first.1.try_extract_tensor::<f32>()?;
                argmax_last_logit(logits_shape, logits_data, &banned)
            };
            let Some(next_id) = next_id_opt else {
                break;
            };
            if next_id == self.cfg.eos_token_id {
                break;
            }
            if generated.len() >= 4
                && generated[generated.len() - 1] == next_id as u32
                && generated[generated.len() - 2] == next_id as u32
            {
                break;
            }
            generated.push(next_id as u32);
            for layer in 0..num_layers {
                if let Some(v) = dec_outputs.remove(&pres_dec_k_names[layer]) {
                    dec_k[layer] = v;
                }
                if let Some(v) = dec_outputs.remove(&pres_dec_v_names[layer]) {
                    dec_v[layer] = v;
                }
            }
            cur_token = next_id;
        }

        let mut dec_opts = DecodeOptions::default();
        dec_opts.skip_special_tokens = true;
        let decoded = self
            .tokenizer
            .decode(&generated, &dec_opts)
            .map_err(|e| anyhow::anyhow!("decode MarianMT tokens: {e}"))?;
        Ok(decoded.trim().to_owned())
    }
}

/// Lazy-loaded local ONNX MarianMT translator with Romance specialization + mul-en fallback
/// and in-memory query cache. When built without the `onnx` feature (e.g. Intel macOS),
/// this cleanly acts as a disabled no-op translator.
pub struct OnnxMarianTranslator {
    override_repo: Option<String>,
    #[cfg(feature = "onnx")]
    cache_dir: PathBuf,
    #[cfg(feature = "onnx")]
    disabled: bool,
    #[cfg(feature = "onnx")]
    models: Mutex<HashMap<String, LoadedMarian>>,
    #[cfg(feature = "onnx")]
    cache: Mutex<HashMap<String, String>>,
    last_used: Mutex<Option<Instant>>,
}

impl OnnxMarianTranslator {
    pub fn new(cache_dir: PathBuf) -> Self {
        let override_repo = std::env::var("MEMENTO_TRANSLATE_MODEL")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        #[cfg(not(feature = "onnx"))]
        let _ = cache_dir;
        Self {
            override_repo,
            #[cfg(feature = "onnx")]
            cache_dir,
            #[cfg(feature = "onnx")]
            disabled: is_translate_disabled_env(),
            #[cfg(feature = "onnx")]
            models: Mutex::new(HashMap::new()),
            #[cfg(feature = "onnx")]
            cache: Mutex::new(HashMap::new()),
            last_used: Mutex::new(None),
        }
    }

    pub fn unload_models(&self) -> bool {
        #[cfg(feature = "onnx")]
        {
            let had = self
                .models
                .lock()
                .ok()
                .map(|mut g| {
                    let was = !g.is_empty();
                    g.clear();
                    g.shrink_to_fit();
                    was
                })
                .unwrap_or(false);
            if had {
                if let Ok(mut lu) = self.last_used.lock() {
                    *lu = None;
                }
            }
            had
        }
        #[cfg(not(feature = "onnx"))]
        {
            false
        }
    }

    pub fn unload_models_if_idle(&self, max_idle: Duration) -> bool {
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
        self.unload_models()
    }

    #[cfg(feature = "onnx")]
    fn select_repo(&self, query: &str) -> &str {
        if let Some(ref custom) = self.override_repo {
            return custom.as_str();
        }
        let latin_fallback_to_romance = !LoadedMarian::is_cached(DEFAULT_MUL_REPO, &self.cache_dir)
            && LoadedMarian::is_cached(DEFAULT_ROMANCE_REPO, &self.cache_dir)
            && query.chars().all(|c| !c.is_alphabetic() || c <= '\u{024F}');
        if is_likely_romance(query) || latin_fallback_to_romance {
            DEFAULT_ROMANCE_REPO
        } else {
            DEFAULT_MUL_REPO
        }
    }
}

#[cfg(feature = "onnx")]
fn is_likely_romance(query: &str) -> bool {
    if query.chars().any(|c| {
        !c.is_ascii()
            && !matches!(
                c,
                'á' | 'à'
                    | 'â'
                    | 'ã'
                    | 'ä'
                    | 'é'
                    | 'è'
                    | 'ê'
                    | 'ë'
                    | 'í'
                    | 'ì'
                    | 'î'
                    | 'ï'
                    | 'ó'
                    | 'ò'
                    | 'ô'
                    | 'õ'
                    | 'ö'
                    | 'ú'
                    | 'ù'
                    | 'û'
                    | 'ü'
                    | 'ç'
                    | 'ñ'
                    | 'Á'
                    | 'À'
                    | 'Â'
                    | 'Ã'
                    | 'Ä'
                    | 'É'
                    | 'È'
                    | 'Ê'
                    | 'Ë'
                    | 'Í'
                    | 'Ì'
                    | 'Î'
                    | 'Ï'
                    | 'Ó'
                    | 'Ò'
                    | 'Ô'
                    | 'Õ'
                    | 'Ö'
                    | 'Ú'
                    | 'Ù'
                    | 'Û'
                    | 'Ü'
                    | 'Ç'
                    | 'Ñ'
            )
    }) {
        return false;
    }
    let words: Vec<&str> = query
        .split_whitespace()
        .map(|raw| {
            raw.trim_matches(|c: char| {
                !c.is_alphanumeric() && c != '_' && c != '-' && c != '/' && c != ':' && c != '.'
            })
        })
        .filter(|w| !w.is_empty())
        .collect();
    let has_german_cue = words.iter().any(|w| {
        let lw = w.to_ascii_lowercase();
        matches!(
            lw.as_str(),
            "warum" | "welche" | "der" | "und" | "mit" | "nicht"
        ) || lw.ends_with("heit")
            || lw.ends_with("keit")
            || lw.ends_with("schaft")
    });
    if let Some(info) = latin_detector().detect(query) {
        if matches!(info.lang(), Lang::Por | Lang::Spa | Lang::Fra | Lang::Ita) {
            return true;
        }
        if matches!(info.lang(), Lang::Deu | Lang::Nld) {
            if !has_german_cue
                && (has_non_english_morph_marker(&words)
                    || has_romance_verb_or_noun(&words)
                    || count_non_english_function_words(&words).0 >= 1)
            {
                return true;
            }
            return false;
        }
    }
    if has_german_cue {
        return false;
    }
    // Check PT/ES/FR diacritics, function words, Romance verbs/nouns, or Romance morphology
    query.chars().any(|c| {
        matches!(
            c,
            'ã' | 'õ' | 'ç' | 'ñ' | 'ê' | 'â' | 'á' | 'é' | 'í' | 'ó' | 'ú'
        )
    }) || count_non_english_function_words(&words).0 >= 1
        || has_romance_verb_or_noun(&words)
        || has_non_english_morph_marker(&words)
}

impl QueryTranslator for OnnxMarianTranslator {
    fn model_id(&self) -> &str {
        self.override_repo
            .as_deref()
            .unwrap_or(DEFAULT_ROMANCE_REPO)
    }

    fn is_enabled(&self) -> bool {
        #[cfg(not(feature = "onnx"))]
        {
            false
        }
        #[cfg(feature = "onnx")]
        {
            if self.disabled || is_translate_disabled_env() || models::is_no_download_mode() {
                return false;
            }
            if models::is_auto_download_allowed() {
                return true;
            }
            if let Some(ref custom) = self.override_repo {
                return LoadedMarian::is_cached(custom, &self.cache_dir);
            }
            LoadedMarian::is_cached(DEFAULT_ROMANCE_REPO, &self.cache_dir)
                || LoadedMarian::is_cached(DEFAULT_MUL_REPO, &self.cache_dir)
        }
    }

    fn translate_to_english(&self, query: &str) -> Result<Option<String>> {
        let normalized = query.trim();
        if normalized.is_empty() || !needs_translation(normalized) {
            return Ok(None);
        }
        // Fast deterministic technical glossary ALWAYS runs even when ONNX models are absent
        // (Item 6), avoiding empty results for short PT/ES/FR software queries without models.
        if let Some(glossary_en) = translate_short_technical_query(normalized) {
            if !glossary_en.eq_ignore_ascii_case(normalized) {
                return Ok(Some(glossary_en));
            }
        }
        #[cfg(not(feature = "onnx"))]
        {
            Ok(None)
        }
        #[cfg(feature = "onnx")]
        {
            if !self.is_enabled() {
                return Ok(None);
            }
            if let Ok(guard) = self.cache.lock() {
                if let Some(cached) = guard.get(normalized) {
                    return Ok(Some(cached.clone()));
                }
            }

            let formatted_for_mt = format_query_for_mt(normalized);
            let (shielded, placeholders) = shield_tech_tokens(&formatted_for_mt);
            let repo_id = self.select_repo(normalized).to_owned();
            let mut models_guard = self
                .models
                .lock()
                .map_err(|_| anyhow::anyhow!("translator lock poisoned"))?;
            if !models_guard.contains_key(&repo_id) {
                let loaded = LoadedMarian::load(&repo_id, &self.cache_dir)?;
                models_guard.insert(repo_id.clone(), loaded);
            }
            let raw_translated = models_guard
                .get_mut(&repo_id)
                .expect("translator loaded")
                .translate(&shielded)?;
            drop(models_guard);
            if let Ok(mut lu) = self.last_used.lock() {
                *lu = Some(Instant::now());
            }

            let restored = restore_tech_tokens(&raw_translated, &placeholders);
            let mut translated = fix_leading_interrogative_as(normalized, &restored);

            if translated.is_empty() || translated.eq_ignore_ascii_case(normalized) {
                return Ok(None);
            }

            // Preserve any exact code identifiers or unambiguous English tech terms
            // from the original query that MT dropped or altered.
            let lower_out = translated.to_ascii_lowercase();
            let mut missing_idents = Vec::new();
            for ident in extract_preserved_identifiers(normalized) {
                if !contains_term_or_singular(&lower_out, &ident) {
                    missing_idents.push(ident);
                }
            }
            if !missing_idents.is_empty() {
                translated.push(' ');
                translated.push_str(&missing_idents.join(" "));
            }

            if let Ok(mut guard) = self.cache.lock() {
                if guard.len() >= MAX_CACHE_ENTRIES {
                    guard.clear();
                }
                guard.insert(normalized.to_owned(), translated.clone());
            }
            Ok(Some(translated))
        }
    }

    fn unload(&self) -> bool {
        self.unload_models()
    }

    fn unload_if_idle(&self, max_idle: Duration) -> bool {
        self.unload_models_if_idle(max_idle)
    }
}

/// No-op translator for unit tests or `MEMENTO_TRANSLATE_DISABLE=1`.
pub struct DisabledTranslator;

impl QueryTranslator for DisabledTranslator {
    fn model_id(&self) -> &str {
        "disabled"
    }

    fn is_enabled(&self) -> bool {
        false
    }

    fn translate_to_english(&self, _query: &str) -> Result<Option<String>> {
        Ok(None)
    }
}

static SHARED_TRANSLATORS: OnceLock<RwLock<HashMap<String, Arc<OnnxMarianTranslator>>>> =
    OnceLock::new();

pub fn unload_all_shared_translators() -> Vec<String> {
    let mut unloaded = Vec::new();
    if let Some(reg) = SHARED_TRANSLATORS.get() {
        if let Ok(guard) = reg.read() {
            for tr in guard.values() {
                if tr.unload_models() {
                    unloaded.push(tr.model_id().to_owned());
                }
            }
        }
    }
    unloaded
}

pub fn unload_idle_shared_translators(max_idle: Duration) -> Vec<String> {
    let mut unloaded = Vec::new();
    if let Some(reg) = SHARED_TRANSLATORS.get() {
        if let Ok(guard) = reg.read() {
            for tr in guard.values() {
                if tr.unload_models_if_idle(max_idle) {
                    unloaded.push(tr.model_id().to_owned());
                }
            }
        }
    }
    unloaded
}

pub fn default_translator(code_dir: &Path) -> Arc<dyn QueryTranslator> {
    if is_translate_disabled_env() {
        return Arc::new(DisabledTranslator);
    }
    let cache_dir = resolve_model_cache_dir(code_dir);
    let key = format!(
        "{}::{}",
        std::env::var("MEMENTO_TRANSLATE_MODEL")
            .unwrap_or_else(|_| DEFAULT_ROMANCE_REPO.to_owned()),
        cache_dir.display()
    );
    let registry = SHARED_TRANSLATORS.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(guard) = registry.read() {
        if let Some(existing) = guard.get(&key) {
            return existing.clone();
        }
    }
    if let Ok(mut guard) = registry.write() {
        return guard
            .entry(key)
            .or_insert_with(|| Arc::new(OnnxMarianTranslator::new(cache_dir)))
            .clone();
    }
    Arc::new(OnnxMarianTranslator::new(cache_dir))
}

#[cfg(feature = "onnx")]
fn load_marian_tokenizer(tok_path: &Path) -> Result<Tokenizer> {
    let raw = fs::read(tok_path).with_context(|| format!("read {}", tok_path.display()))?;
    if let Some(patched) = patch_marian_tokenizer_json(&raw) {
        return tokenizers::from_bytes(patched)
            .map_err(|e| anyhow::anyhow!("load patched MarianMT tokenizer: {e}"));
    }
    tokenizers::from_bytes(raw).map_err(|e| anyhow::anyhow!("load MarianMT tokenizer: {e}"))
}

#[cfg(feature = "onnx")]
fn argmax_last_logit(logits_shape: &[i64], logits_data: &[f32], banned: &[i64]) -> Option<i64> {
    let vocab_size = *logits_shape.last().unwrap_or(&0) as usize;
    if vocab_size == 0 || logits_data.len() < vocab_size {
        return None;
    }
    let last_logits = &logits_data[logits_data.len() - vocab_size..];
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &val) in last_logits.iter().enumerate() {
        if banned.contains(&(i as i64)) {
            continue;
        }
        if val > best_val {
            best_val = val;
            best_id = i;
        }
    }
    Some(best_id as i64)
}

fn is_translate_disabled_env() -> bool {
    matches!(
        std::env::var("MEMENTO_TRANSLATE_DISABLE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn tdd_short_non_english_queries_trigger_translation() {
        let should_translate = [
            "apagar conta",
            "excluir conta",
            "limpar cache",
            "buscar notas",
            "trocar senha",
            "criar usuario",
            "fechar sessao",
            "borrar cuenta",
            "fermer la session",
            "supprimer compte",
            "como apagar conta",
        ];
        let should_stay_english = [
            "delete account",
            "response cache put",
            "saved tokens",
            "rate limit",
            "host address",
            "vault graph",
            "secret vault",
            "cache ttl",
            "ResponseCache::put",
            "PlanCardEngine",
            "clear cache",
            "search notes",
            "create user",
            "open file",
            "parse json",
            "graph layout",
            "search index",
            "token budget",
            "retry request",
            "pairing code",
            "sync vault",
            "max nodes",
            "build plan",
            "drop connection",
        ];

        let latin_detector = whatlang::Detector::with_allowlist(vec![
            Lang::Eng,
            Lang::Por,
            Lang::Spa,
            Lang::Fra,
            Lang::Ita,
            Lang::Deu,
            Lang::Nld,
        ]);
        let mut failures = Vec::new();
        for q in should_translate {
            let det = latin_detector.detect(q);
            eprintln!("PT/NON-EN {q:?} -> allowlist={det:?}");
            if !needs_translation(q) {
                failures.push(format!(
                    "expected needs_translation({q:?}) == true, got false (allowlist={det:?})"
                ));
            }
        }
        for q in should_stay_english {
            let det = latin_detector.detect(q);
            eprintln!("EN/CODE   {q:?} -> allowlist={det:?}");
            if needs_translation(q) {
                failures.push(format!(
                    "expected needs_translation({q:?}) == false, got true (allowlist={det:?})"
                ));
            }
        }
        assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
    }

    #[test]
    fn tdd_048_item5_preserves_dropped_english_tech_terms_in_pt_queries() {
        let preserved = extract_preserved_identifiers(
            "como é montado o serviço do gateway de hooks nos logs do daemon",
        );
        for expected in ["gateway", "hooks", "logs", "daemon"] {
            assert!(
                preserved.iter().any(|p| p.eq_ignore_ascii_case(expected)),
                "Item 5: expected technical English term {expected:?} to be preserved, got {preserved:?}"
            );
        }
    }

    #[test]
    fn tdd_048_item5_fix_interrogative_as_unk_patch_and_repeat_bans() {
        assert_eq!(
            fix_leading_interrogative_as(
                "como um agente ocupado é substituído",
                "as an occupied agent is replaced"
            ),
            "how an occupied agent is replaced"
        );
        assert_eq!(
            fix_leading_interrogative_as("como funciona o cache", "how the cache works"),
            "how the cache works"
        );
        assert_eq!(
            fix_leading_interrogative_as("apagar conta", "delete account"),
            "delete account"
        );

        // Tokenizer JSON patch: fixes both Precompiled(null) normalizer AND unk_id=2 -> 1
        let broken = br#"{
            "normalizer": {"type": "Precompiled", "precompiled_charsmap": null},
            "model": {"unk_id": 2, "vocab": [["</s>", 0.0], ["<unk>", 0.0], [",", -1.0]]}
        }"#;
        let patched = patch_marian_tokenizer_json(broken).expect("must patch broken tokenizer");
        let parsed: serde_json::Value = serde_json::from_slice(&patched).unwrap();
        assert_eq!(parsed["normalizer"]["type"], "NFKC");
        assert_eq!(parsed["model"]["unk_id"], 1);

        // Repeat bans prevent 3-gram loops, 2-gram alternating loops, and 3x identical loops
        let bans_3gram = collect_repeat_bans(&[10, 20, 30, 10, 20], 59513);
        assert!(bans_3gram.contains(&30));
        let bans_2gram = collect_repeat_bans(&[10, 20, 10], 59513);
        assert!(bans_2gram.contains(&20));
        let bans_same = collect_repeat_bans(&[10, 10], 59513);
        assert!(bans_same.contains(&10));
    }

    #[test]
    fn tdd_0412_item4_shield_and_restore_tech_tokens_and_format_interrogative() {
        let formatted =
            format_query_for_mt("como o treinamento federado busca o latest.json da versao");
        assert_eq!(
            formatted,
            "Como o treinamento federado busca o latest.json da versao?"
        );
        // Non-interrogative short query is capitalized without forcing `?`
        assert_eq!(format_query_for_mt("apagar conta"), "Apagar conta");

        // Placeholders shield filenames, acronyms, CamelCase, and English software loanwords,
        // use distinct non-colliding prime codes, and restore them in exact grammatical position.
        let (shielded, phs) = shield_tech_tokens(
            "Como o serviço LaunchAgent do gateway no macOS busca latest.json via RPC?",
        );
        assert!(!shielded.contains("LaunchAgent"));
        assert!(!shielded.contains("gateway"));
        assert!(!shielded.contains("macOS"));
        assert!(!shielded.contains("latest.json"));
        assert!(!shielded.contains("RPC"));
        assert_eq!(phs.len(), 5);
        // Numbers like 64 are NOT shielded
        let (num_shielded, num_phs) =
            shield_tech_tokens("Como a CLI lê 64 linhas em JSON no workspace?");
        assert!(num_shielded.contains("64"));
        assert_eq!(num_phs.len(), 3);

        // Simulated English MT output keeps placeholders in grammatical position -> exact restore
        let fake_mt = format!(
            "How does the {} service of {} on {} fetch {} via {}?",
            phs[0].0, phs[1].0, phs[2].0, phs[3].0, phs[4].0
        );
        let restored = restore_tech_tokens(&fake_mt, &phs);
        assert_eq!(
            restored,
            "How does the LaunchAgent service of gateway on macOS fetch latest.json via RPC?"
        );
    }

    #[test]
    fn tdd_0413_item4_english_tech_keyword_queries_never_translated() {
        let english_tech = [
            "kubernetes ingress nginx helm chart",
            "docker compose postgres volume mount",
            "grpc protobuf streaming interceptor",
            "terraform aws eks vpc subnet",
            "oauth pkce jwt refresh rotation",
            "caddy traefik certbot acme wildcard",
            "cilium flannel calico cni",
            "react redux toolkit thunk middleware",
            "prometheus grafana alertmanager scrape",
        ];
        for q in english_tech {
            assert!(
                !needs_translation(q),
                "Item 4: English technical query {q:?} MUST NOT trigger translation"
            );
        }

        // Control: genuine short & unaccented non-English queries MUST still trigger translation!
        for q in [
            "apagar conta",
            "buscar notas",
            "limpar cache",
            "borrar cuenta",
            "como funciona o cache",
            "onde salva a configuracao do nginx",
            "como configurar ingress no kubernetes",
        ] {
            assert!(
                needs_translation(q),
                "Item 4 control: non-English query {q:?} must still trigger translation"
            );
        }
    }

    #[test]
    fn tdd_0414_item1_short_pt_es_queries_translate_while_english_stays_untranslated() {
        // 5 regressions from 0.4.12 -> 0.4.13
        let regressed_pt = [
            "cancelar a busca",
            "erro de disco",
            "formato de data",
            "editor de texto",
            "status do servidor",
        ];
        // 13 pre-existing short PT/ES misses
        let short_pt_es = [
            "abrir arquivo",
            "abrir ajustes",
            "mover arquivo",
            "cancelar tarefa",
            "cancelar download",
            "erro de rede",
            "error de red",
            "ler config",
            "abrir terminal",
            "copiar link",
            "limite de tokens",
            "total de tokens",
            "fila de jobs",
            "onde a fila de downloads é limitada",
            "excluir modelo baixado",
            "validar formulário",
            "cola de trabajos",
        ];
        // Generalization controls (similar Romance short phrases)
        let extra_pt_es = [
            "erro do banco",
            "chave do wifi",
            "tamanho do cache",
            "error del servidor",
            "fechar janela",
            "salvar config",
            "baixar modelo",
            "erro na rede",
            "busca em memoria",
        ];
        // English queries that MUST remain untranslated
        let english_controls = [
            "cancel download",
            "open file",
            "network error",
            "parse config",
            "do not cache",
            "how do tokens work",
            "what do agents return",
            "to do list",
            "no cache",
            "return no error",
            "parse doc comment",
            "add comment to issue",
            "kubernetes ingress nginx helm chart",
            "docker compose postgres volume mount",
            "caddy traefik certbot acme wildcard",
            "cilium flannel calico cni",
            "del key handler",
            "timeout no retry",
            "sidebar layout",
            "angular scalar linear",
        ];

        let mut failures = Vec::new();
        for q in regressed_pt
            .iter()
            .chain(short_pt_es.iter())
            .chain(extra_pt_es.iter())
        {
            if !needs_translation(q) {
                failures.push(format!("expected needs_translation({q:?}) == true"));
            }
            #[cfg(feature = "onnx")]
            if !is_likely_romance(q) {
                failures.push(format!("expected is_likely_romance({q:?}) == true"));
            }
        }
        for q in english_controls {
            if needs_translation(q) {
                failures.push(format!("expected needs_translation({q:?}) == false"));
            }
        }
        assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
    }

    #[test]
    fn tdd_0415_item4_short_technical_glossary_and_english_controls() {
        // English queries that MUST NOT trigger translation
        for en in [
            "social login",
            "si units",
            "buffer size",
            "login error",
            "move file",
            "token limit",
            "job queue",
            "run tests",
            "delete session",
            "validate token",
        ] {
            assert!(
                !needs_translation(en),
                "Item 4: English query {en:?} must NOT trigger translation"
            );
        }

        // Short PT/ES queries must produce faithful technical English via glossary
        for (query, expected_terms) in [
            ("mover arquivo", &["move", "file"][..]),
            ("limite de tokens", &["token", "limit"][..]),
            ("fila de jobs", &["job", "queue"][..]),
            ("erro de login", &["login", "error"][..]),
            ("tamanho do buffer", &["buffer", "size"][..]),
            ("ejecutar pruebas", &["run", "test"][..]),
            ("excluir sessão", &["delete", "session"][..]),
            ("validar token", &["validate", "token"][..]),
            ("tamanho do cache", &["cache", "size"][..]),
            ("limpar fila", &["clear", "queue"][..]),
        ] {
            assert!(
                needs_translation(query),
                "Item 4: {query:?} must trigger translation"
            );
            let translated = translate_short_technical_query(query)
                .unwrap_or_else(|| panic!("Item 4: expected glossary translation for {query:?}"));
            let lower = translated.to_ascii_lowercase();
            for term in expected_terms {
                assert!(
                    lower.contains(term),
                    "Item 4: {query:?} -> {translated:?} missing expected term {term:?}"
                );
            }
        }
    }

    #[test]
    fn tdd_0416_item4_glossary_variants_and_longer_sentence_shielding() {
        // Short variants now covered deterministically by glossary
        for (query, expected_terms) in [
            (
                "excluir modelo baixado",
                &["delete", "model", "downloaded"][..],
            ),
            ("validar formulário", &["validate", "form"][..]),
            ("cola de trabajos", &["job", "queue"][..]),
        ] {
            assert!(needs_translation(query), "{query:?} must translate");
            let translated = translate_short_technical_query(query)
                .unwrap_or_else(|| panic!("expected glossary translation for {query:?}"));
            let lower = translated.to_ascii_lowercase();
            for term in expected_terms {
                assert!(
                    lower.contains(term),
                    "Item 4: {query:?} -> {translated:?} missing {term:?}"
                );
            }
        }

        // In longer sentences, tech loanwords like `downloads` and software idioms like
        // `fila de downloads` must be shielded/normalized before MarianMT so they never turn
        // into "khaki line".
        let formatted = format_query_for_mt("onde a fila de downloads é limitada");
        let (shielded, phs) = shield_tech_tokens(&formatted);
        assert!(
            phs.iter().any(|(_, orig)| orig.eq_ignore_ascii_case("downloads")),
            "expected 'downloads' to be shielded before MarianMT: shielded={shielded:?} phs={phs:?}"
        );
        assert!(
            phs.iter().any(|(_, orig)| orig.eq_ignore_ascii_case("queue")),
            "expected Romance software noun 'fila' to map to shielded 'queue' before MarianMT: shielded={shielded:?} phs={phs:?}"
        );
    }

    #[test]
    #[ignore = "live local MarianMT translator quality + latency benchmark"]
    fn live_marian_translator_pt_to_en() -> Result<()> {
        let cache_dir = resolve_model_cache_dir(Path::new("/tmp/memento-test"));
        let tr = OnnxMarianTranslator::new(cache_dir);
        let queries = [
            "apagar conta",
            "como o aplicativo impede que o agente vaze segredos",
            "Como o aplicativo impede que o agente vaze segredos?",
            "quando a conexão cai antes da resposta o que impede o mesmo pedido de rodar duas vezes",
            "Quando a conexão cai antes da resposta, o que impede o mesmo pedido de rodar duas vezes?",
            "qual código rejeita um convite de pareamento cujo endereço é público",
            "Qual código rejeita um convite de pareamento cujo endereço é público?",
            "como é montado o identificador do serviço LaunchAgent do gateway no macOS para um perfil específico",
            "Como é montado o identificador do serviço LaunchAgent do gateway no macOS para um perfil específico?",
            "como é instalado ou atualizado um pacote de hooks a partir de uma pasta local validando se o nome bate com o esperado",
            "Como é instalado ou atualizado um pacote de hooks a partir de uma pasta local validando se o nome bate com o esperado?",
            "como abrir o livro-razão recusando cópias antigas ou divergentes antes de migrar ou apagar",
            "Como abrir o livro-razão recusando cópias antigas ou divergentes antes de migrar ou apagar?",
            "como um espectro político é agrupado em bloco de direita, esquerda, centro ou indefinido",
            "Como um espectro político é agrupado em bloco de direita, esquerda, centro ou indefinido?",
            "como uma capa em HTML é aberta no Chromium via Playwright e salva como imagem PNG",
            "Como uma capa em HTML é aberta no Chromium via Playwright e salva como imagem PNG?",
            "como o numero de tokens economizados e decidido ao salvar uma resposta no cache",
            "Como o número de tokens economizados é decidido ao salvar uma resposta no cache?",
            "como o treinamento federado busca o latest.json da versao",
            "como o rust valida o tipo de memoria antes de salvar no memento",
            "como o fluxo de resposta esconde texto dentro de tags de pensamento",
            "como o painel administrativo atualiza um chamado via RPC",
            "como o comprimento e o angulo em radianos sao aplicados como variaveis CSS",
            "onde o sistema pega a lista de contas do WhatsApp configuradas",
            "como o codigo verifica se um caminho de avatar e relativo ao workspace",
            "cancelar a busca",
            "erro de disco",
            "formato de data",
            "editor de texto",
            "status do servidor",
            "abrir arquivo",
            "abrir ajustes",
            "mover arquivo",
            "cancelar tarefa",
            "cancelar download",
            "erro de rede",
            "error de red",
            "ler config",
            "abrir terminal",
            "copiar link",
            "limite de tokens",
            "total de tokens",
            "fila de jobs",
            "onde a fila de downloads é limitada",
            "excluir modelo baixado",
            "validar formulário",
            "cola de trabajos",
        ];
        // Warmup
        let _ = tr.translate_to_english("olá mundo")?;
        for q in queries {
            let t0 = Instant::now();
            let en = tr.translate_to_english(q)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!("TR ({:5.1}ms): {q:?}\n          -> {en:?}", ms);
            assert!(en.as_ref().is_some_and(|s| !s.is_empty()));
        }
        Ok(())
    }

    #[test]
    fn tdd_0433_pt_single_word_translation() {
        for (pt, expected_en) in [
            ("senha", "password"),
            ("arquivo", "file"),
            ("erro", "error"),
            ("busca", "search"),
            ("sessao", "session"),
            ("chave", "key"),
            ("fila", "queue"),
            ("usuario", "user"),
        ] {
            assert!(
                needs_translation(pt),
                "PT single word {pt:?} must trigger needs_translation"
            );
            assert_eq!(
                translate_short_technical_query(pt).as_deref(),
                Some(expected_en),
                "PT single word {pt:?} must translate deterministically to {expected_en:?}"
            );
        }
        // English single words (including cognates like "data" and "status") must NEVER translate!
        for en in [
            "password", "file", "error", "data", "status", "config", "token", "cache", "server",
            "limit", "queue",
        ] {
            assert!(
                !needs_translation(en),
                "English single word {en:?} must NOT trigger translation"
            );
            assert_eq!(
                translate_short_technical_query(en),
                None,
                "English single word {en:?} must NOT be translated by glossary"
            );
        }
    }

    #[test]
    fn tdd_0439_item8_glossary_retry_and_french_password_phrases() {
        for (query, expected) in [
            ("tentar novamente", "retry"),
            ("mot de passe", "password"),
            ("redefinir mot de passe", "reset password"),
            ("tentar novamente download", "retry download"),
        ] {
            assert!(
                needs_translation(query),
                "Item 8: {query:?} must trigger needs_translation"
            );
            assert_eq!(
                translate_short_technical_query(query).as_deref(),
                Some(expected),
                "Item 8: {query:?} must translate deterministically to {expected:?}"
            );
        }
        assert_eq!(
            translate_partial_technical_query("descalibrar tentar novamente").as_deref(),
            Some("descalibrar retry")
        );
        assert_eq!(
            translate_partial_technical_query("verifier mot de passe").as_deref(),
            Some("verify password")
        );
    }
}
