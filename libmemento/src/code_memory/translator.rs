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

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};
use hf_hub::api::sync::ApiBuilder;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::session::{Session, SessionInputValue};
use ort::value::Value;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};
use whatlang::Lang;

use super::embedder::{resolve_model_cache_dir, shared_ort_environment};

const DEFAULT_ROMANCE_REPO: &str = "Xenova/opus-mt-ROMANCE-en";
const DEFAULT_MUL_REPO: &str = "Xenova/opus-mt-mul-en";
const MAX_DECODE_STEPS: usize = 24;
const MAX_CACHE_ENTRIES: usize = 512;

/// Pluggable local query translator trait (allows deterministic offline mocks in tests).
pub trait QueryTranslator: Send + Sync {
    fn model_id(&self) -> &str;
    fn is_enabled(&self) -> bool;
    /// Returns `Ok(Some(english))` when `query` is non-English and was translated,
    /// or `Ok(None)` when `query` is already English or translation is disabled.
    fn translate_to_english(&self, query: &str) -> Result<Option<String>>;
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

    if prose_words.len() < 2 {
        return false;
    }

    // Two or more clear non-English function words (e.g. "como funciona ... antes")
    // unambiguously mark non-English prose even without diacritics.
    if count_non_english_function_words(&prose_words) >= 2 {
        return true;
    }

    // Use `whatlang` statistical trigram language detection over ASCII prose.
    if let Some(info) = whatlang::detect(&prose) {
        if info.lang() != Lang::Eng && (info.is_reliable() || info.confidence() >= 0.25) {
            return true;
        }
        // Short unaccented Romance/Germanic questions can occasionally return low-confidence `Eng`.
        if info.lang() == Lang::Eng
            && info.confidence() < 0.45
            && count_non_english_function_words(&prose_words) >= 1
        {
            return true;
        }
        return false;
    }

    count_non_english_function_words(&prose_words) >= 1
}

fn count_non_english_function_words(words: &[&str]) -> usize {
    let mut hits = 0usize;
    for w in words {
        let lw = w.to_ascii_lowercase();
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
                | "comment"
                | "pourquoi"
                | "warum"
                | "welche"
        ) {
            hits += 1;
        }
    }
    hits
}

fn is_code_like_token(tok: &str) -> bool {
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
    ascii_letters >= 3 && ascii_upper == ascii_letters
}

fn extract_preserved_identifiers(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in query.split_whitespace() {
        let tok = raw.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '_' && c != '-' && c != '/' && c != ':' && c != '.'
        });
        if tok.len() >= 3 && is_code_like_token(tok) {
            out.push(tok.to_owned());
        }
    }
    out
}

#[derive(Debug, serde::Deserialize)]
struct MarianConfig {
    decoder_start_token_id: i64,
    eos_token_id: i64,
    #[serde(default)]
    pad_token_id: Option<i64>,
    #[serde(default = "default_decoder_layers")]
    decoder_layers: usize,
}

fn default_decoder_layers() -> usize {
    6
}

struct LoadedMarian {
    encoder: Session,
    decoder_first: Session,
    decoder_past: Session,
    tokenizer: Tokenizer,
    cfg: MarianConfig,
}

impl LoadedMarian {
    fn load(repo_id: &str, cache_dir: &Path) -> Result<Self> {
        fs::create_dir_all(cache_dir)
            .with_context(|| format!("create translator cache dir {}", cache_dir.display()))?;
        let api = ApiBuilder::new()
            .with_cache_dir(cache_dir.to_path_buf())
            .with_progress(false)
            .build()
            .context("init hf-hub api for translator")?;
        let repo = api.model(repo_id.to_owned());

        let cfg_path = repo
            .get("config.json")
            .with_context(|| format!("download {repo_id}/config.json"))?;
        let cfg: MarianConfig =
            serde_json::from_slice(&fs::read(&cfg_path)?).context("parse MarianMT config.json")?;

        let tok_path = repo
            .get("tokenizer.json")
            .with_context(|| format!("download {repo_id}/tokenizer.json"))?;
        let tokenizer = load_marian_tokenizer(&tok_path)?;

        let enc_path = repo
            .get("onnx/encoder_model_quantized.onnx")
            .or_else(|_| repo.get("onnx/encoder_model_int8.onnx"))
            .with_context(|| format!("download {repo_id} quantized encoder"))?;

        let dec_first_path = repo
            .get("onnx/decoder_model_quantized.onnx")
            .or_else(|_| repo.get("onnx/decoder_model_int8.onnx"))
            .with_context(|| format!("download {repo_id} quantized first-step decoder"))?;
        let dec_past_path = repo
            .get("onnx/decoder_with_past_model_quantized.onnx")
            .or_else(|_| repo.get("onnx/decoder_with_past_model_int8.onnx"))
            .with_context(|| format!("download {repo_id} quantized past decoder"))?;

        let env = shared_ort_environment()?;
        let threads = 2usize;

        let build_sess = |path: &Path| -> Result<Session> {
            Session::builder(&env)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow::anyhow!("ort builder: {e}"))?
                .with_intra_threads(threads)
                .map_err(|e| anyhow::anyhow!("ort threads: {e}"))?
                .with_auto_device(AutoDevicePolicy::PreferCPU)
                .map_err(|e| anyhow::anyhow!("ort policy: {e}"))?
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

        // 1. Run encoder once
        let enc_inputs: Vec<(Cow<'static, str>, SessionInputValue<'static>)> = vec![
            (
                Cow::Borrowed("input_ids"),
                Value::from_array(([1usize, enc_len], input_ids))?.into(),
            ),
            (
                Cow::Borrowed("attention_mask"),
                Value::from_array(([1usize, enc_len], attention_mask.clone()))?.into(),
            ),
        ];
        let enc_outputs = self.encoder.run(enc_inputs)?;
        let (enc_shape_usize, enc_hidden): (Vec<usize>, Vec<f32>) =
            if let Some(v) = enc_outputs.get("last_hidden_state") {
                let (s, d) = v.try_extract_tensor::<f32>()?;
                (s.iter().map(|&x| x as usize).collect(), d.to_vec())
            } else {
                let first = enc_outputs
                    .iter()
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("encoder returned no outputs"))?;
                let (s, d) = first.1.try_extract_tensor::<f32>()?;
                (s.iter().map(|&x| x as usize).collect(), d.to_vec())
            };
        drop(enc_outputs);

        // 2. Step 0 via dedicated first-step decoder (computes encoder KV once, no `If` node!)
        let num_layers = self.cfg.decoder_layers;
        let pad_ban = self
            .cfg
            .pad_token_id
            .unwrap_or(self.cfg.decoder_start_token_id);
        let mut generated: Vec<u32> = Vec::with_capacity(MAX_DECODE_STEPS);

        let first_inputs: Vec<(Cow<'static, str>, SessionInputValue<'static>)> = vec![
            (
                Cow::Borrowed("encoder_attention_mask"),
                Value::from_array(([1usize, enc_len], attention_mask.clone()))?.into(),
            ),
            (
                Cow::Borrowed("input_ids"),
                Value::from_array(([1usize, 1usize], vec![self.cfg.decoder_start_token_id]))?
                    .into(),
            ),
            (
                Cow::Borrowed("encoder_hidden_states"),
                Value::from_array((enc_shape_usize, enc_hidden))?.into(),
            ),
        ];
        let first_outputs = self.decoder_first.run(first_inputs)?;
        let first_id_opt = if let Some(v) = first_outputs.get("logits") {
            let (s, d) = v.try_extract_tensor::<f32>()?;
            argmax_last_logit(s, d, pad_ban)
        } else {
            let first = first_outputs
                .iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("decoder_first returned no logits"))?;
            let (s, d) = first.1.try_extract_tensor::<f32>()?;
            argmax_last_logit(s, d, pad_ban)
        };
        let Some(mut cur_token) = first_id_opt else {
            return Ok(String::new());
        };
        if cur_token == self.cfg.eos_token_id {
            return Ok(String::new());
        }
        generated.push(cur_token as u32);

        // Extract step-0 KV caches (encoder KV stays fixed for all subsequent steps!)
        let mut dec_k: Vec<(Vec<usize>, Vec<f32>)> = Vec::with_capacity(num_layers);
        let mut dec_v: Vec<(Vec<usize>, Vec<f32>)> = Vec::with_capacity(num_layers);
        let mut enc_k: Vec<(Vec<usize>, Vec<f32>)> = Vec::with_capacity(num_layers);
        let mut enc_v: Vec<(Vec<usize>, Vec<f32>)> = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let extract = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
                let v = first_outputs
                    .get(name)
                    .ok_or_else(|| anyhow::anyhow!("missing decoder_first output {name}"))?;
                let (s, d) = v.try_extract_tensor::<f32>()?;
                Ok((s.iter().map(|&x| x as usize).collect(), d.to_vec()))
            };
            dec_k.push(extract(&format!("present.{layer}.decoder.key"))?);
            dec_v.push(extract(&format!("present.{layer}.decoder.value"))?);
            enc_k.push(extract(&format!("present.{layer}.encoder.key"))?);
            enc_v.push(extract(&format!("present.{layer}.encoder.value"))?);
        }
        drop(first_outputs);

        // 3. Steps 1..MAX_DECODE_STEPS via dedicated `decoder_with_past` (no encoder matmuls!)
        for _step in 1..MAX_DECODE_STEPS {
            let mut past_inputs: Vec<(Cow<'static, str>, SessionInputValue<'static>)> =
                Vec::with_capacity(2 + num_layers * 4);
            past_inputs.push((
                Cow::Borrowed("encoder_attention_mask"),
                Value::from_array(([1usize, enc_len], attention_mask.clone()))?.into(),
            ));
            past_inputs.push((
                Cow::Borrowed("input_ids"),
                Value::from_array(([1usize, 1usize], vec![cur_token]))?.into(),
            ));
            for layer in 0..num_layers {
                past_inputs.push((
                    Cow::Owned(format!("past_key_values.{layer}.decoder.key")),
                    Value::from_array((dec_k[layer].0.clone(), dec_k[layer].1.clone()))?.into(),
                ));
                past_inputs.push((
                    Cow::Owned(format!("past_key_values.{layer}.decoder.value")),
                    Value::from_array((dec_v[layer].0.clone(), dec_v[layer].1.clone()))?.into(),
                ));
                past_inputs.push((
                    Cow::Owned(format!("past_key_values.{layer}.encoder.key")),
                    Value::from_array((enc_k[layer].0.clone(), enc_k[layer].1.clone()))?.into(),
                ));
                past_inputs.push((
                    Cow::Owned(format!("past_key_values.{layer}.encoder.value")),
                    Value::from_array((enc_v[layer].0.clone(), enc_v[layer].1.clone()))?.into(),
                ));
            }

            let dec_outputs = self.decoder_past.run(past_inputs)?;
            let next_id_opt: Option<i64> = if let Some(v) = dec_outputs.get("logits") {
                let (logits_shape, logits_data) = v.try_extract_tensor::<f32>()?;
                argmax_last_logit(logits_shape, logits_data, pad_ban)
            } else {
                let first = dec_outputs
                    .iter()
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("decoder_past returned no logits"))?;
                let (logits_shape, logits_data) = first.1.try_extract_tensor::<f32>()?;
                argmax_last_logit(logits_shape, logits_data, pad_ban)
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
                if let Some(v) = dec_outputs.get(format!("present.{layer}.decoder.key")) {
                    let (s, d) = v.try_extract_tensor::<f32>()?;
                    dec_k[layer] = (s.iter().map(|&x| x as usize).collect(), d.to_vec());
                }
                if let Some(v) = dec_outputs.get(format!("present.{layer}.decoder.value")) {
                    let (s, d) = v.try_extract_tensor::<f32>()?;
                    dec_v[layer] = (s.iter().map(|&x| x as usize).collect(), d.to_vec());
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
/// and in-memory query cache.
pub struct OnnxMarianTranslator {
    override_repo: Option<String>,
    cache_dir: PathBuf,
    disabled: bool,
    models: Mutex<HashMap<String, LoadedMarian>>,
    cache: Mutex<HashMap<String, String>>,
}

impl OnnxMarianTranslator {
    pub fn new(cache_dir: PathBuf) -> Self {
        let override_repo = std::env::var("MEMENTO_TRANSLATE_MODEL")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        Self {
            override_repo,
            cache_dir,
            disabled: is_translate_disabled_env(),
            models: Mutex::new(HashMap::new()),
            cache: Mutex::new(HashMap::new()),
        }
    }

    fn select_repo(&self, query: &str) -> &str {
        if let Some(ref custom) = self.override_repo {
            return custom.as_str();
        }
        if is_likely_romance(query) {
            DEFAULT_ROMANCE_REPO
        } else {
            DEFAULT_MUL_REPO
        }
    }
}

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
    if let Some(info) = whatlang::detect(query) {
        if matches!(
            info.lang(),
            Lang::Por | Lang::Spa | Lang::Fra | Lang::Ita | Lang::Cat | Lang::Ron
        ) {
            return true;
        }
        if matches!(
            info.lang(),
            Lang::Deu | Lang::Nld | Lang::Swe | Lang::Pol | Lang::Tur
        ) {
            return false;
        }
    }
    // Check PT/ES/FR diacritics or function words
    query.chars().any(|c| {
        matches!(
            c,
            'ã' | 'õ' | 'ç' | 'ñ' | 'ê' | 'â' | 'á' | 'é' | 'í' | 'ó' | 'ú'
        )
    }) || query.split_whitespace().any(|w| {
        matches!(
            w.to_ascii_lowercase().as_str(),
            "como" | "onde" | "quais" | "qual" | "quando" | "para" | "donde" | "cuando" | "comment"
        )
    })
}

impl QueryTranslator for OnnxMarianTranslator {
    fn model_id(&self) -> &str {
        self.override_repo
            .as_deref()
            .unwrap_or(DEFAULT_ROMANCE_REPO)
    }

    fn is_enabled(&self) -> bool {
        !self.disabled && !is_translate_disabled_env()
    }

    fn translate_to_english(&self, query: &str) -> Result<Option<String>> {
        if !self.is_enabled() || !needs_translation(query) {
            return Ok(None);
        }
        let normalized = query.trim();
        if let Ok(guard) = self.cache.lock() {
            if let Some(cached) = guard.get(normalized) {
                return Ok(Some(cached.clone()));
            }
        }

        let repo_id = self.select_repo(normalized).to_owned();
        let mut models_guard = self
            .models
            .lock()
            .map_err(|_| anyhow::anyhow!("translator lock poisoned"))?;
        if !models_guard.contains_key(&repo_id) {
            let loaded = LoadedMarian::load(&repo_id, &self.cache_dir)?;
            models_guard.insert(repo_id.clone(), loaded);
        }
        let mut translated = models_guard
            .get_mut(&repo_id)
            .expect("translator loaded")
            .translate(normalized)?;
        drop(models_guard);

        if translated.is_empty() || translated.eq_ignore_ascii_case(normalized) {
            return Ok(None);
        }

        // Preserve any exact code identifiers from the original query that MT altered.
        let lower_out = translated.to_ascii_lowercase();
        let mut missing_idents = Vec::new();
        for ident in extract_preserved_identifiers(normalized) {
            if !lower_out.contains(&ident.to_ascii_lowercase()) {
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
    static SHARED_TRANSLATORS: OnceLock<Mutex<HashMap<String, Arc<OnnxMarianTranslator>>>> =
        OnceLock::new();
    let registry = SHARED_TRANSLATORS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = registry.lock() {
        return guard
            .entry(key)
            .or_insert_with(|| Arc::new(OnnxMarianTranslator::new(cache_dir)))
            .clone();
    }
    Arc::new(OnnxMarianTranslator::new(cache_dir))
}

fn load_marian_tokenizer(tok_path: &Path) -> Result<Tokenizer> {
    let raw = fs::read(tok_path).with_context(|| format!("read {}", tok_path.display()))?;
    // Optimum-exported MarianMT tokenizer.json sometimes writes
    // `"normalizer": {"type": "Precompiled", "precompiled_charsmap": null}`, which
    // `tokenizers 1.0` rejects. Replace null Precompiled normalizer with NFKC cleanly.
    if let Ok(mut json) = serde_json::from_slice::<serde_json::Value>(&raw) {
        let needs_fix = json
            .get("normalizer")
            .and_then(|n| n.as_object())
            .is_some_and(|obj| {
                obj.get("type").and_then(|t| t.as_str()) == Some("Precompiled")
                    && obj
                        .get("precompiled_charsmap")
                        .is_none_or(serde_json::Value::is_null)
            });
        if needs_fix {
            json["normalizer"] = serde_json::json!({"type": "NFKC"});
            let patched = serde_json::to_vec(&json)?;
            return tokenizers::from_bytes(patched)
                .map_err(|e| anyhow::anyhow!("load patched MarianMT tokenizer: {e}"));
        }
    }
    tokenizers::from_bytes(raw).map_err(|e| anyhow::anyhow!("load MarianMT tokenizer: {e}"))
}

fn argmax_last_logit(logits_shape: &[i64], logits_data: &[f32], ban_id: i64) -> Option<i64> {
    let vocab_size = *logits_shape.last().unwrap_or(&0) as usize;
    if vocab_size == 0 || logits_data.len() < vocab_size {
        return None;
    }
    let last_logits = &logits_data[logits_data.len() - vocab_size..];
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &val) in last_logits.iter().enumerate() {
        if i as i64 == ban_id {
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
    #[ignore = "live local MarianMT translator quality + latency benchmark"]
    fn live_marian_translator_pt_to_en() -> Result<()> {
        let cache_dir = resolve_model_cache_dir(Path::new("/tmp/memento-test"));
        let tr = OnnxMarianTranslator::new(cache_dir);
        let queries = [
            "como são calculadas as posições das notas no grafo",
            "quais agentes instalados o onboarding encontra neste computador",
            "por quanto tempo uma resposta em cache vale antes de expirar",
            "onde fica definido o máximo de notas desenhadas no grafo do vault",
        ];
        // Warmup
        let _ = tr.translate_to_english("olá mundo")?;
        for q in queries {
            let t0 = Instant::now();
            let en = tr.translate_to_english(q)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!("TR ({:.1}ms): {q:?} -> {en:?}", ms);
            assert!(en.as_ref().is_some_and(|s| !s.is_empty()));
        }
        Ok(())
    }
}
