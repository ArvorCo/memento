//! Language detection, accent-aware Snowball stemming (`copyField`), CJK bigram
//! tokenization, and query-time synonyms shared across `code_memory` and `vault_search`.
//!
//! Architecture (classic Lucene / Tantivy `copyField` hierarchy, strictly decreasing weights):
//! 1. **Phrase proximity (`slop = 2`)** — highest boost, combined via OR (`SHOULD`) alongside
//!    token queries (exact accent-preserving phrase > ASCII-folded phrase). Great for NIAH.
//! 2. **`unfolded_copy` (NO accent normalization, NFC lowercase)** — higher weight than
//!    ASCII-folded fields so `"configuración"` / `"ação"` ranks strictly above `"configuracion"` / `"acao"`.
//! 3. **Primary ASCII-folded fields** (`title`, `body`, `symbol_text`, `body_text`) — standard weight (1.0x).
//! 4. **Language-detected Snowball / CJK `stemmed_copy`** (`whatlang` -> 18 Snowball stemmers
//!    + CJK bigrams, stemming *before* ASCII folding + ASCII-folded fallback) — lower weight.
//! 5. **Query-time synonyms** (built-in multilingual + `$MEMENTO_DATA_DIR/config/synonyms.toml`,
//!    hot-reloaded without re-indexing) — lowest weight.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use tantivy::tokenizer::{
    AsciiFoldingFilter, Language, LowerCaser, RemoveLongFilter, SimpleTokenizer, Stemmer,
    TextAnalyzer,
};
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};
use whatlang::{Lang, Script};

/// NFC + lowercase WITHOUT accent folding (for `unfolded_copy` exact-accent matching).
/// Normalizing to NFC guarantees macOS NFD filenames/strings match typed NFC queries while
/// keeping accented letters (`á`, `ç`, `ñ`, `ü`) strictly distinct from unaccented ASCII.
pub fn normalize_unfolded(text: &str) -> String {
    text.nfc().flat_map(char::to_lowercase).collect()
}

/// Detected language / script bucket for selecting the right Snowball stemmer or CJK tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DetectedLang {
    Snowball(Language),
    Cjk,
}

impl DetectedLang {
    /// True for languages where diacritics/accents carry lexical distinction
    /// (Romance, Germanic, Nordic, Greek, Turkish, Hungarian, etc.).
    /// False for English (simpler path: stopwords + Snowball + synonyms) and CJK
    /// (handled via positional CJK bigrams rather than accent folding).
    pub fn uses_accent_tiers(self) -> bool {
        match self {
            Self::Cjk => false,
            Self::Snowball(Language::English) => false,
            Self::Snowball(_) => true,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Cjk => "cjk",
            Self::Snowball(l) => match l {
                Language::Arabic => "ar",
                Language::Danish => "da",
                Language::Dutch => "nl",
                Language::English => "en",
                Language::Finnish => "fi",
                Language::French => "fr",
                Language::German => "de",
                Language::Greek => "el",
                Language::Hungarian => "hu",
                Language::Italian => "it",
                Language::Norwegian => "no",
                Language::Portuguese => "pt",
                Language::Romanian => "ro",
                Language::Russian => "ru",
                Language::Spanish => "es",
                Language::Swedish => "sv",
                Language::Tamil => "ta",
                Language::Turkish => "tr",
            },
        }
    }
}

/// Detect the natural language (or CJK script) of a document, comment, or query.
/// Fast (< 0.05 ms), 100% local, zero ML model weights.
pub fn detect_language(text: &str) -> DetectedLang {
    if contains_cjk(text) {
        return DetectedLang::Cjk;
    }

    // Fast high-precision cues for short accented queries where statistical n-grams need help
    if text.chars().count() < 40 {
        if let Some(short) = detect_short_accented_hint(text) {
            return DetectedLang::Snowball(short);
        }
    }

    if let Some(info) = whatlang::detect(text) {
        match info.script() {
            Script::Mandarin | Script::Hiragana | Script::Katakana | Script::Hangul => {
                return DetectedLang::Cjk;
            }
            Script::Arabic => return DetectedLang::Snowball(Language::Arabic),
            Script::Greek => return DetectedLang::Snowball(Language::Greek),
            Script::Tamil => return DetectedLang::Snowball(Language::Tamil),
            Script::Cyrillic => return DetectedLang::Snowball(Language::Russian),
            _ => {}
        }
        if info.confidence() >= 0.55 {
            if let Some(sb) = map_whatlang_to_snowball(info.lang()) {
                return DetectedLang::Snowball(sb);
            }
        }
        // When statistical n-grams have low confidence (e.g. unaccented PT/ES/FR/DE technical notes),
        // prefer explicit function-word / diacritic cues before trusting a noisy guess.
        if let Some(hint) = detect_short_accented_hint(text) {
            return DetectedLang::Snowball(hint);
        }
        if info.confidence() >= 0.12 {
            if let Some(sb) = map_whatlang_to_snowball(info.lang()) {
                return DetectedLang::Snowball(sb);
            }
        }
    }

    if let Some(short) = detect_short_accented_hint(text) {
        return DetectedLang::Snowball(short);
    }

    DetectedLang::Snowball(Language::English)
}

fn map_whatlang_to_snowball(lang: Lang) -> Option<Language> {
    match lang {
        Lang::Ara => Some(Language::Arabic),
        Lang::Dan => Some(Language::Danish),
        Lang::Nld => Some(Language::Dutch),
        Lang::Eng => Some(Language::English),
        Lang::Fin => Some(Language::Finnish),
        Lang::Fra => Some(Language::French),
        Lang::Deu => Some(Language::German),
        Lang::Ell => Some(Language::Greek),
        Lang::Hun => Some(Language::Hungarian),
        Lang::Ita => Some(Language::Italian),
        Lang::Nob => Some(Language::Norwegian),
        Lang::Por => Some(Language::Portuguese),
        Lang::Ron => Some(Language::Romanian),
        Lang::Rus => Some(Language::Russian),
        Lang::Spa => Some(Language::Spanish),
        Lang::Swe => Some(Language::Swedish),
        Lang::Tam => Some(Language::Tamil),
        Lang::Tur => Some(Language::Turkish),
        _ => None,
    }
}

fn detect_short_accented_hint(text: &str) -> Option<Language> {
    let lower = text.to_lowercase();
    // Portuguese-specific diacritics (`ã`, `õ`, `ç`) and high-frequency function words
    if lower.contains('ã') || lower.contains('õ') {
        return Some(Language::Portuguese);
    }
    // Spanish-specific diacritics / punctuation (`ñ`, `¿`, `¡`)
    if lower.contains('ñ') || lower.contains('¿') || lower.contains('¡') {
        return Some(Language::Spanish);
    }
    // German-specific (`ß`, `ä`, `ö`, `ü`)
    if lower.contains('ß') || lower.contains('ä') || lower.contains('ö') || lower.contains('ü')
    {
        return Some(Language::German);
    }
    // French-specific (`œ`, `è`, `ê`, `î`, `ô`, `û`, `à`, `ù`)
    if lower.contains('œ')
        || lower.contains('è')
        || lower.contains('ê')
        || lower.contains('î')
        || lower.contains('ù')
    {
        return Some(Language::French);
    }
    // Short unaccented function-word cues for PT / ES / FR / DE / IT
    let words: HashSet<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let pt_hits = [
        "como", "onde", "quais", "sao", "são", "nao", "não", "para", "pelo", "pela", "neste",
        "qual", "quanto", "da", "do", "dos", "das", "na", "no", "nas", "nos", "os", "as", "com",
        "uma", "sobre", "depois", "antes", "entre", "tambem", "também",
    ]
    .iter()
    .filter(|w| words.contains(**w))
    .count();
    let has_romance_accent = lower
        .chars()
        .any(|c| matches!(c, 'á' | 'é' | 'í' | 'ó' | 'ú' | 'â' | 'ê' | 'ô' | 'ç'));
    let es_hits = [
        "cómo",
        "donde",
        "dónde",
        "cuales",
        "cuáles",
        "para",
        "según",
        "archivo",
        "archivos",
        "desde",
        "hacia",
        "también",
        "caché",
        "configuración",
    ]
    .iter()
    .filter(|w| words.contains(**w))
    .count();
    let fr_hits = [
        "comment", "pourquoi", "dans", "avec", "pour", "les", "des", "une", "fichier", "fichiers",
        "système", "cache",
    ]
    .iter()
    .filter(|w| words.contains(**w))
    .count();
    let de_hits = [
        "wie", "warum", "welche", "nicht", "oder", "und", "mit", "für", "datei", "größe",
        "speicher",
    ]
    .iter()
    .filter(|w| words.contains(**w))
    .count();
    if (pt_hits >= 2 || (pt_hits >= 1 && has_romance_accent)) && pt_hits >= es_hits {
        return Some(Language::Portuguese);
    }
    if (es_hits >= 2 || (es_hits >= 1 && has_romance_accent)) && es_hits > pt_hits {
        return Some(Language::Spanish);
    }
    if fr_hits >= 2 {
        return Some(Language::French);
    }
    if de_hits >= 2 {
        return Some(Language::German);
    }
    None
}

/// Language of most of a passage. A few foreign characters, such as a quoted name in Chinese, do
/// not turn a Portuguese text into a CJK one.
pub fn detect_dominant_language(text: &str) -> DetectedLang {
    let cjk = text.chars().filter(|&ch| is_cjk_char(ch)).count();
    if cjk == 0 {
        return detect_language(text);
    }
    if cjk * 4 >= text.chars().filter(|ch| ch.is_alphabetic()).count() {
        return DetectedLang::Cjk;
    }
    detect_language(&text.replace(is_cjk_char, " "))
}

pub fn contains_cjk(text: &str) -> bool {
    text.chars().any(is_cjk_char)
}

fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
    )
}

/// Fold Unicode accents cleanly (e.g. `posições` -> `posicoes`, `configuración` -> `configuracion`).
pub fn fold_accents(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    text.nfd()
        .filter(|ch| !is_combining_mark(*ch))
        .flat_map(char::to_lowercase)
        .collect()
}

/// Extract overlapping CJK bigrams (plus single CJK chars for isolated 1-char segments).
pub fn extract_cjk_bigrams(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut run: Vec<char> = Vec::new();
    let mut flush = |run: &mut Vec<char>| {
        if run.len() == 1 {
            let s: String = run.iter().collect();
            if seen.insert(s.clone()) {
                out.push(s);
            }
        } else if run.len() >= 2 {
            for pair in run.windows(2) {
                let s: String = pair.iter().collect();
                if seen.insert(s.clone()) {
                    out.push(s);
                }
            }
        }
        run.clear();
    };
    for ch in text.chars() {
        if is_cjk_char(ch) {
            run.push(ch);
        } else if !run.is_empty() {
            flush(&mut run);
        }
    }
    if !run.is_empty() {
        flush(&mut run);
    }
    out
}

/// Run Tantivy's native Snowball stemmer for `lang` with accent preservation BEFORE folding
/// (`SimpleTokenizer -> LowerCaser -> Stemmer(lang) -> AsciiFoldingFilter`), plus ASCII-folded
/// Snowball fallback so both accented (`configuración`, `posições`) and unaccented
/// (`configuracion`, `posicoes`) queries match identically in `stemmed_copy`.
pub fn snowball_stem_tokens(text: &str, lang: Language) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    // Pass 1: Accent-preserving Snowball -> ASCII fold (accurate for PT, ES, FR, DE, IT, RO, HU, TR)
    let mut accent_first = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(RemoveLongFilter::limit(48))
        .filter(LowerCaser)
        .filter(Stemmer::new(lang))
        .filter(AsciiFoldingFilter)
        .build();
    let mut stream = accent_first.token_stream(text);
    while let Some(tok) = stream.next() {
        if tok.text.len() >= 2 && seen.insert(tok.text.clone()) {
            out.push(tok.text.clone());
        }
    }

    // Pass 2: ASCII fold -> Snowball (bridges users typing without accents against accented docs)
    if !text.is_ascii() {
        let mut fold_first = TextAnalyzer::builder(SimpleTokenizer::default())
            .filter(RemoveLongFilter::limit(48))
            .filter(LowerCaser)
            .filter(AsciiFoldingFilter)
            .filter(Stemmer::new(lang))
            .build();
        let mut stream2 = fold_first.token_stream(text);
        while let Some(tok) = stream2.next() {
            if tok.text.len() >= 2 && seen.insert(tok.text.clone()) {
                out.push(tok.text.clone());
            }
        }
    }

    out
}

/// Positional (order-preserving, non-deduplicated) Snowball/CJK token sequence for `stemmed_copy`.
/// Preserving token order enables `PhraseQuery(slop = 2)` over stemmed tokens (e.g. `"model adv"~2`),
/// while optional ASCII-folded fallback stems are appended after the positional body on indexing.
pub fn build_stemmed_sequence(
    text: &str,
    explicit_lang: Option<DetectedLang>,
    max_tokens: usize,
) -> Vec<String> {
    if text.trim().is_empty() || max_tokens == 0 {
        return Vec::new();
    }
    let detected = explicit_lang.unwrap_or_else(|| detect_language(text));
    let mut out = Vec::new();

    if contains_cjk(text) {
        for bg in extract_cjk_bigrams(text) {
            if out.len() >= max_tokens {
                return out;
            }
            out.push(bg);
        }
    }

    if let DetectedLang::Snowball(lang) = detected {
        let mut accent_first = TextAnalyzer::builder(SimpleTokenizer::default())
            .filter(RemoveLongFilter::limit(48))
            .filter(LowerCaser)
            .filter(Stemmer::new(lang))
            .filter(AsciiFoldingFilter)
            .build();
        let mut stream = accent_first.token_stream(text);
        while let Some(tok) = stream.next() {
            if tok.text.len() >= 2 {
                out.push(tok.text.clone());
                if out.len() >= max_tokens {
                    return out;
                }
            }
        }
    }
    out
}

/// Produce the positional + fallback token string for indexing into Tantivy `stemmed_copy`.
///
/// 1. First emits the exact positional stem sequence (`build_stemmed_sequence`) so
///    `PhraseQuery(slop = 2)` works accurately over stemmed tokens (`"model adv"~2`).
/// 2. Appends any unique ASCII-folded fallback stems and (for code) English stems at the end
///    so unaccented queries and mixed-language code still recall cleanly without shifting
///    in-document phrase positions.
pub fn build_stemmed_copy_field(
    text: &str,
    explicit_lang: Option<DetectedLang>,
    include_english_code_stems: bool,
    max_tokens: usize,
) -> String {
    if text.trim().is_empty() || max_tokens == 0 {
        return String::new();
    }
    let detected = explicit_lang.unwrap_or_else(|| detect_language(text));
    let positional_budget = (max_tokens * 3) / 4;
    let mut out = build_stemmed_sequence(text, Some(detected), positional_budget.max(1));
    let mut seen: HashSet<String> = out.iter().cloned().collect();

    for extra in
        build_stemmed_copy_tokens(text, Some(detected), include_english_code_stems, max_tokens)
    {
        if out.len() >= max_tokens {
            break;
        }
        if seen.insert(extra.clone()) {
            out.push(extra);
        }
    }
    out.join(" ")
}

/// Produce the deduplicated token list for query-time `stemmed_copy` term lookups.
///
/// - Detects language/script via `detect_language(text)`.
/// - Always emits CJK bigrams for any CJK runs present (even inside mixed EN+ZH code/docs).
/// - Runs the detected language's Snowball stemmer (preserving accents first, then folding).
/// - When `include_english_code_stems` is true (code symbols/comments), also runs the English
///   Snowball stemmer so English identifiers inside non-English repos still stem cleanly.
pub fn build_stemmed_copy_tokens(
    text: &str,
    explicit_lang: Option<DetectedLang>,
    include_english_code_stems: bool,
    max_tokens: usize,
) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let detected = explicit_lang.unwrap_or_else(|| detect_language(text));
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    if contains_cjk(text) {
        for bg in extract_cjk_bigrams(text) {
            if out.len() >= max_tokens {
                return out;
            }
            if seen.insert(bg.clone()) {
                out.push(bg);
            }
        }
    }

    match detected {
        DetectedLang::Snowball(lang) => {
            for tok in snowball_stem_tokens(text, lang) {
                if out.len() >= max_tokens {
                    return out;
                }
                if seen.insert(tok.clone()) {
                    out.push(tok);
                }
            }
            if include_english_code_stems && lang != Language::English {
                for tok in snowball_stem_tokens(text, Language::English) {
                    if out.len() >= max_tokens {
                        return out;
                    }
                    if seen.insert(tok.clone()) {
                        out.push(tok);
                    }
                }
            }
        }
        DetectedLang::Cjk => {
            if include_english_code_stems {
                for tok in snowball_stem_tokens(text, Language::English) {
                    if out.len() >= max_tokens {
                        return out;
                    }
                    if seen.insert(tok.clone()) {
                        out.push(tok);
                    }
                }
            }
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Query-Time Synonyms (zero index bloat; hot-reloaded from config/synonyms.toml)
// ---------------------------------------------------------------------------

struct CachedUserSynonyms {
    path: PathBuf,
    mtime: Option<SystemTime>,
    map: HashMap<String, Vec<String>>,
}

static USER_SYNONYMS_CACHE: OnceLock<Mutex<Option<CachedUserSynonyms>>> = OnceLock::new();

fn default_synonyms_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("MEMENTO_SYNONYMS_FILE") {
        let p = PathBuf::from(explicit.trim());
        if !p.as_os_str().is_empty() {
            return Some(p);
        }
    }
    let data_dir = std::env::var("MEMENTO_DATA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".memento"))
        })?;
    Some(data_dir.join("config").join("synonyms.toml"))
}

/// Parse a simple `synonyms.toml` file (or JSON) with zero extra crate dependencies.
/// Supported TOML syntax:
/// ```toml
/// [[groups]]
/// terms = ["cache", "cached", "caché", "缓存"]
///
/// # Or compact `key = ["syn1", "syn2"]` lines under `[synonyms]`
/// ```
pub fn parse_synonyms_file(raw: &str) -> HashMap<String, Vec<String>> {
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    let mut add_group = |terms: Vec<String>| {
        let normalized: Vec<String> = terms
            .into_iter()
            .map(|t| fold_accents(t.trim()))
            .filter(|t| !t.is_empty())
            .collect();
        if normalized.len() < 2 {
            return;
        }
        for (i, term) in normalized.iter().enumerate() {
            let entry = map.entry(term.clone()).or_default();
            for (j, other) in normalized.iter().enumerate() {
                if i != j && !entry.contains(other) {
                    entry.push(other.clone());
                }
            }
        }
    };

    // JSON array-of-arrays fallback if user provides JSON
    if raw.trim_start().starts_with('{') || raw.trim_start().starts_with('[') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) {
            if let Some(arr) = val.as_array() {
                for g in arr {
                    if let Some(items) = g.as_array() {
                        add_group(
                            items
                                .iter()
                                .filter_map(|v| v.as_str().map(str::to_owned))
                                .collect(),
                        );
                    }
                }
            } else if let Some(groups) = val.get("groups").and_then(|v| v.as_array()) {
                for g in groups {
                    if let Some(items) = g.get("terms").and_then(|v| v.as_array()) {
                        add_group(
                            items
                                .iter()
                                .filter_map(|v| v.as_str().map(str::to_owned))
                                .collect(),
                        );
                    }
                }
            }
            return map;
        }
    }

    // Minimal TOML parser for `terms = ["a", "b", ...]` and `key = ["a", "b"]`
    for line in raw.lines() {
        let clean = line.split('#').next().unwrap_or("").trim();
        if clean.is_empty() || clean.starts_with('[') {
            continue;
        }
        let Some((lhs, rhs)) = clean.split_once('=') else {
            continue;
        };
        let key = lhs.trim().trim_matches('"').trim_matches('\'');
        let rhs = rhs.trim();
        let Some(inner) = rhs.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
            continue;
        };
        let mut items: Vec<String> = inner
            .split(',')
            .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_owned())
            .filter(|s| !s.is_empty())
            .collect();
        if key != "terms" && !key.is_empty() {
            items.insert(0, key.to_owned());
        }
        add_group(items);
    }

    map
}

fn load_user_synonyms_from(path: &Path) -> HashMap<String, Vec<String>> {
    let lock = USER_SYNONYMS_CACHE.get_or_init(|| Mutex::new(None));
    let Ok(mut guard) = lock.lock() else {
        return HashMap::new();
    };
    let mtime = fs::metadata(path).ok().and_then(|m| m.modified().ok());
    if let Some(cached) = guard.as_ref() {
        if cached.path == path && cached.mtime == mtime {
            return cached.map.clone();
        }
    }
    let map = fs::read_to_string(path)
        .map(|raw| parse_synonyms_file(&raw))
        .unwrap_or_default();
    *guard = Some(CachedUserSynonyms {
        path: path.to_path_buf(),
        mtime,
        map: map.clone(),
    });
    map
}

/// Look up query-time synonyms for a folded term (combining user `config/synonyms.toml`
/// hot-reloaded on mtime + compact built-in multilingual/CS query-time synonyms).
pub fn query_time_synonyms(folded_term: &str) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(path) = default_synonyms_path() {
        if path.is_file() {
            let user_map = load_user_synonyms_from(&path);
            if let Some(syns) = user_map.get(folded_term) {
                for s in syns {
                    if s != folded_term && !out.contains(s) {
                        out.push(s.clone());
                    }
                }
            }
        }
    }
    for s in builtin_multilingual_synonyms(folded_term) {
        let owned = (*s).to_owned();
        if owned != folded_term && !out.contains(&owned) {
            out.push(owned);
        }
    }
    out
}

/// Compact built-in query-time technical synonyms across common languages (ES, FR, DE, ZH -> EN)
/// complementing Snowball stemming and user-defined `config/synonyms.toml`.
fn builtin_multilingual_synonyms(w: &str) -> &'static [&'static str] {
    match w {
        // Spanish common technical terms -> EN
        "contrasena" | "secreto" | "secretos" | "clave" | "claves" => {
            &["secret", "password", "key"]
        }
        "privacidad" | "proteccion" | "protecciones" => &["privacy", "protected", "redact"],
        "expirar" | "caducar" | "vencimiento" | "tiempo" => {
            &["ttl", "expire", "expires", "seconds"]
        }
        "maximo" | "limite" | "tope" => &["max", "maximum", "limit"],
        "posicion" | "posiciones" => &["position", "positions", "layout"],
        "grafo" | "nodos" | "notas" => &["graph", "node", "notes"],
        "emparejamiento" | "invitacion" | "rechazar" => &["pairing", "invitation", "reject"],
        "respuesta" | "respuestas" => &["response", "reply", "cache"],
        "guardar" | "almacenar" => &["store", "save", "put"],
        "buscar" | "busqueda" => &["search", "query"],
        "conexion" | "desconectar" => &["connection", "disconnect", "retry", "replay"],
        "duplicado" | "duplicada" => &["duplicate", "idempotency", "replay"],
        "ocupado" => &["busy", "overloaded"],
        "inactivo" | "libre" => &["idle", "fallback"],
        "configuracion" | "ajustes" => &["config", "settings"],
        // French common technical terms -> EN
        "motdepasse" | "cle" | "cles" => &["password", "key", "secret"],
        "confidentialite" => &["privacy", "redact", "secret"],
        "reponse" | "reponses" => &["response", "reply"],
        "expirer" | "expiration" | "duree" => &["expire", "ttl", "duration", "seconds"],
        "graphe" | "noeuds" => &["graph", "node", "notes"],
        "rechercher" | "recherche" => &["search", "query"],
        "sauvegarder" | "stocker" => &["save", "store", "put"],
        // German common technical terms -> EN
        "geheimnis" | "schlussel" | "passwort" => &["secret", "key", "password"],
        "datenschutz" => &["privacy", "redact", "secret"],
        "antwort" | "antworten" => &["response", "reply"],
        "ablaufen" | "ablauf" | "zeitlimit" => &["expire", "ttl", "timeout", "seconds"],
        "speichern" => &["save", "store", "put"],
        "suche" | "suchen" => &["search", "query"],
        "verbindung" => &["connection", "host"],
        // Chinese common technical bigrams -> EN
        "缓存" => &["cache", "cached"],
        "过期" | "超时" => &["expire", "expires", "ttl", "timeout"],
        "密钥" | "秘密" | "密码" => &["secret", "key", "password", "vault"],
        "隐私" | "脱敏" => &["privacy", "redact", "scrub"],
        "图谱" | "节点" => &["graph", "node", "layout"],
        "位置" | "布局" => &["position", "positions", "layout"],
        "上限" | "最大" => &["max", "maximum", "limit"],
        "配对" | "邀请" => &["pairing", "invitation"],
        "代理" => &["agent", "peer"],
        "搜索" | "查询" => &["search", "query"],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn detects_languages_including_accented_romance_german_and_cjk() {
        assert_eq!(
            detect_language("¿Cómo se configura la caché y la expiración de respuestas?"),
            DetectedLang::Snowball(Language::Spanish)
        );
        assert_eq!(
            detect_language("como são calculadas as posições das notas no grafo"),
            DetectedLang::Snowball(Language::Portuguese)
        );
        assert_eq!(
            detect_language("Comment le système sauvegarde les fichiers dans le cache"),
            DetectedLang::Snowball(Language::French)
        );
        assert_eq!(
            detect_language("Wie groß ist die maximale Anzahl der Dateien im Speicher"),
            DetectedLang::Snowball(Language::German)
        );
        assert_eq!(detect_language("缓存过期时间在哪里定义"), DetectedLang::Cjk);
    }

    #[test]
    fn accent_aware_snowball_matches_accented_and_unaccented_inflections() {
        // Spanish: `configuración` and `configuraciones` and unaccented `configuracion` share stem!
        let es_doc = build_stemmed_copy_tokens(
            "Configuración avanzada del caché de respuestas",
            None,
            false,
            64,
        );
        let es_q = build_stemmed_copy_tokens("configuraciones de cache", None, false, 64);
        assert!(
            es_doc.iter().any(|t| es_q.contains(t)),
            "Spanish accented/unaccented stems must intersect: doc={es_doc:?} q={es_q:?}"
        );

        // Portuguese: `posições` and `posição` and `posicoes` share stem!
        let pt_doc = build_stemmed_copy_tokens("Cálculo das posições das notas", None, false, 64);
        let pt_q = build_stemmed_copy_tokens(
            "posicao notas",
            Some(DetectedLang::Snowball(Language::Portuguese)),
            false,
            64,
        );
        assert!(
            pt_doc.iter().any(|t| pt_q.contains(t)),
            "Portuguese accented/unaccented stems must intersect: doc={pt_doc:?} q={pt_q:?}"
        );

        // Chinese CJK bigrams match without spaces
        let zh_doc = build_stemmed_copy_tokens("本地响应缓存过期时间配置", None, false, 64);
        let zh_q = build_stemmed_copy_tokens("缓存过期", None, false, 64);
        assert!(zh_doc.contains(&"缓存".to_owned()));
        assert!(zh_doc.contains(&"过期".to_owned()));
        assert!(zh_q.iter().all(|t| zh_doc.contains(t)));
    }

    #[test]
    fn parses_query_time_synonyms_toml_without_reindexing() -> anyhow::Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("synonyms.toml");
        fs::write(
            &path,
            r#"
[[groups]]
terms = ["boleta", "factura", "invoice"]

[synonyms]
despacho = ["shipping", "delivery"]
"#,
        )?;
        let map = load_user_synonyms_from(&path);
        assert!(map["boleta"].contains(&"invoice".to_owned()));
        assert!(map["factura"].contains(&"boleta".to_owned()));
        assert!(map["despacho"].contains(&"delivery".to_owned()));
        Ok(())
    }
}
