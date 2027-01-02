//! Local multilingual cross-encoder reranker for top-50 code search candidates (P0-2b).
//!
//! Powered by pure-Rust `candle` on Metal GPU (`DType::F16`, zero CoreML leaks) with
//! cross-platform CPU/ONNX fallback:
//! - Default (Metal GPU): `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (12L×384 multilingual,
//!   ~215 MB F16, scores 50 candidates in ~40-80 ms on Apple Silicon Metal GPU!)
//! - Optional high-capacity (Metal GPU): `BAAI/bge-reranker-v2-m3` (24L×1024 multilingual+code,
//!   ~1.1 GB F16 on Metal GPU)
//! - Optional CPU ONNX: `jinaai/jina-reranker-v2-base-multilingual` (INT8), `Xenova/ms-marco-MiniLM-L-6-v2` (INT8)
//!
//! Environment controls:
//! - `MEMENTO_RERANK_DISABLE=1`: disable reranking
//! - `MEMENTO_RERANK_MODEL`: `mmarco-metal` (default on macOS) | `bge-m3-metal` | `jina-int8` | `msmarco-int8` | `qwen3`

#[cfg(feature = "onnx")]
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use candle_core::{quantized::gguf_file, DType, Device, IndexOp, Tensor, D};
use candle_nn::{embedding, layer_norm, linear, Embedding, LayerNorm, Linear, Module, VarBuilder};
use fastembed::{Qwen3Model, Qwen3Reranker};
use hf_hub::api::sync::ApiBuilder;
#[cfg(feature = "onnx")]
use ort::ep::CPU as OrtCpuEp;
#[cfg(feature = "onnx")]
use ort::session::builder::GraphOptimizationLevel;
#[cfg(feature = "onnx")]
use ort::session::{Session, SessionInputValue};
#[cfg(feature = "onnx")]
use ort::value::Value;
use tokenizers::{EncodeOptions, Tokenizer};

use super::embedder::resolve_model_cache_dir;
#[cfg(feature = "onnx")]
use super::embedder::shared_ort_environment;
use super::models;

const MMARCO_L12_HF_REPO: &str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1";
const BGE_M3_HF_REPO: &str = "BAAI/bge-reranker-v2-m3";
const JINA_V2_ML_REPO: &str = "jinaai/jina-reranker-v2-base-multilingual";
const JINA_V2_ML_INT8_FILE: &str = "onnx/model_int8.onnx";
const MSMARCO_L6_REPO: &str = "Xenova/ms-marco-MiniLM-L-6-v2";
const MSMARCO_L6_FILE: &str = "onnx/model_quantized.onnx";
const QWEN3_RERANK_GGUF_REPO: &str = "mradermacher/Qwen3-Reranker-0.6B-GGUF";
const QWEN3_RERANK_GGUF_FILE: &str = "Qwen3-Reranker-0.6B.Q4_K_M.gguf";
const QWEN3_RERANK_TOKENIZER_REPO: &str = "Qwen/Qwen3-Reranker-0.6B";
const QWEN3_CODE_RERANK_INSTRUCTION: &str =
    "Judge whether this code directly answers the technical query";

/// Pluggable reranker trait so production uses Metal/ONNX multilingual cross-encoders
/// while unit tests can inject deterministic offline rerankers.
pub trait SemanticReranker: Send + Sync {
    fn model_id(&self) -> &str;
    fn is_enabled(&self) -> bool;
    /// Optional human-readable reason why the reranker is disabled.
    fn disable_reason(&self) -> Option<&str> {
        None
    }
    /// Score each candidate document against `query`, returning probabilities in `[0.0, 1.0]`
    /// aligned 1-to-1 with `documents`.
    fn score(&self, query: &str, documents: &[String]) -> Result<Vec<f32>>;
    /// Immediately release loaded reranker weights from RAM/VRAM.
    fn unload(&self) -> bool {
        false
    }
    /// Release loaded reranker weights if idle for at least `max_idle`.
    fn unload_if_idle(&self, _max_idle: Duration) -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConfiguredReranker {
    MMarcoL12Metal,
    BgeM3Metal,
    JinaV2MultilingualInt8,
    MsMarcoL6Int8,
    Qwen3Reranker06BGguf,
}

impl ConfiguredReranker {
    pub(crate) fn from_env() -> Self {
        Self::from_str_name(&std::env::var("MEMENTO_RERANK_MODEL").unwrap_or_default())
    }

    pub(crate) fn from_str_name(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mmarco-metal" | "mmarco" | "mmarco-l12" => Self::MMarcoL12Metal,
            "bge-m3-metal" | "bge-m3" | "bge-v2-m3" | "bge" => Self::BgeM3Metal,
            "jina" | "jina-int8" | "jina-v2-ml" => Self::JinaV2MultilingualInt8,
            "msmarco" | "msmarco-int8" | "minilm" => Self::MsMarcoL6Int8,
            "qwen3" | "qwen3-0.6b" => Self::Qwen3Reranker06BGguf,
            _ => {
                #[cfg(any(feature = "metal", not(feature = "onnx")))]
                {
                    Self::MMarcoL12Metal
                }
                #[cfg(all(not(feature = "metal"), feature = "onnx"))]
                {
                    Self::MsMarcoL6Int8
                }
            }
        }
    }

    pub(crate) fn model_id(self) -> &'static str {
        match self {
            Self::MMarcoL12Metal => "mmarco-mMiniLMv2-L12-H384-metal",
            Self::BgeM3Metal => "bge-reranker-v2-m3-metal",
            Self::JinaV2MultilingualInt8 => "jina-reranker-v2-base-multilingual-int8",
            Self::MsMarcoL6Int8 => "ms-marco-MiniLM-L-6-v2-int8",
            Self::Qwen3Reranker06BGguf => "qwen3-reranker-0.6b-q4km",
        }
    }
}

// ============================================================================
// Pure-Rust Candle Metal GPU XLM-RoBERTa Sequence Classification Cross-Encoder
// Supports both `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` and `BAAI/bge-reranker-v2-m3`
// ============================================================================

#[derive(Debug, serde::Deserialize)]
struct XlmRobertaConfig {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    #[serde(default = "default_ln_eps")]
    layer_norm_eps: f64,
    #[serde(default = "default_pad_id")]
    pad_token_id: u32,
}

fn default_ln_eps() -> f64 {
    1e-5
}
fn default_pad_id() -> u32 {
    1
}

struct XlmrEmbeddings {
    word_embeddings: Embedding,
    position_embeddings: Embedding,
    token_type_embeddings: Embedding,
    layer_norm: LayerNorm,
}

impl XlmrEmbeddings {
    fn load(cfg: &XlmRobertaConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(Self {
            word_embeddings: embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("word_embeddings"))?,
            position_embeddings: embedding(
                cfg.max_position_embeddings,
                cfg.hidden_size,
                vb.pp("position_embeddings"),
            )?,
            token_type_embeddings: embedding(
                cfg.type_vocab_size,
                cfg.hidden_size,
                vb.pp("token_type_embeddings"),
            )?,
            layer_norm: layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("LayerNorm"))?,
        })
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        position_ids: &Tensor,
        token_type_ids: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let w = self.word_embeddings.forward(input_ids)?;
        let p = self.position_embeddings.forward(position_ids)?;
        let t = self.token_type_embeddings.forward(token_type_ids)?;
        self.layer_norm.forward(&((w + p)? + t)?)
    }
}

struct XlmrLayer {
    qkv: Linear,
    attn_out: Linear,
    attn_ln: LayerNorm,
    intermediate: Linear,
    output_dense: Linear,
    output_ln: LayerNorm,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
    use_metal_sdpa: bool,
}

impl XlmrLayer {
    fn load(cfg: &XlmRobertaConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = h / cfg.num_attention_heads;
        let vb_attn = vb.pp("attention");
        let vb_self = vb_attn.pp("self");
        let vb_aout = vb_attn.pp("output");
        // Fuse Q, K, V projections into one [3*h, h] GEMM for 3x fewer GPU kernel launches
        let wq = vb_self.pp("query").get((h, h), "weight")?;
        let wk = vb_self.pp("key").get((h, h), "weight")?;
        let wv = vb_self.pp("value").get((h, h), "weight")?;
        let bq = vb_self.pp("query").get(h, "bias")?;
        let bk = vb_self.pp("key").get(h, "bias")?;
        let bv = vb_self.pp("value").get(h, "bias")?;
        let qkv_w = Tensor::cat(&[&wq, &wk, &wv], 0)?;
        let qkv_b = Tensor::cat(&[&bq, &bk, &bv], 0)?;
        let qkv = Linear::new(qkv_w, Some(qkv_b));
        let use_metal_sdpa =
            matches!(vb.device(), Device::Metal(_)) && matches!(head_dim, 32 | 64 | 128);
        Ok(Self {
            qkv,
            attn_out: linear(h, h, vb_aout.pp("dense"))?,
            attn_ln: layer_norm(h, cfg.layer_norm_eps, vb_aout.pp("LayerNorm"))?,
            intermediate: linear(h, cfg.intermediate_size, vb.pp("intermediate.dense"))?,
            output_dense: linear(cfg.intermediate_size, h, vb.pp("output.dense"))?,
            output_ln: layer_norm(h, cfg.layer_norm_eps, vb.pp("output.LayerNorm"))?,
            hidden_size: h,
            num_heads: cfg.num_attention_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
            use_metal_sdpa,
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        attn_bias: &Tensor,
        sdpa_mask: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let (b, s, h) = hidden.dims3()?;
        let qkv = self.qkv.forward(hidden)?;
        let q = qkv
            .narrow(D::Minus1, 0, self.hidden_size)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = qkv
            .narrow(D::Minus1, self.hidden_size, self.hidden_size)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = qkv
            .narrow(D::Minus1, self.hidden_size * 2, self.hidden_size)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;

        let ctx = if self.use_metal_sdpa {
            candle_nn::ops::sdpa(&q, &k, &v, sdpa_mask, false, self.scale as f32, 1.0)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b, s, h))?
        } else {
            let q = q.contiguous()?;
            let k = k.contiguous()?;
            let v = v.contiguous()?;
            let scores = (q.matmul(&k.transpose(D::Minus2, D::Minus1)?)? * self.scale)?;
            let scores = scores.broadcast_add(attn_bias)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            probs
                .matmul(&v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b, s, h))?
        };

        let attn = self.attn_out.forward(&ctx)?;
        let hidden = self.attn_ln.forward(&(attn + hidden)?)?;

        let inter = self.intermediate.forward(&hidden)?.gelu()?;
        let out = self.output_dense.forward(&inter)?;
        self.output_ln.forward(&(out + hidden)?)
    }
}

struct CandleXlmRobertaReranker {
    embeddings: XlmrEmbeddings,
    layers: Vec<XlmrLayer>,
    cls_dense: Linear,
    cls_out: Linear,
    tokenizer: Tokenizer,
    device: Device,
    dtype: DType,
    pad_id: u32,
    max_length: usize,
}

impl CandleXlmRobertaReranker {
    fn load(repo_id: &str, cache_dir: &Path, max_length: usize) -> Result<Self> {
        let api = ApiBuilder::new()
            .with_cache_dir(cache_dir.to_path_buf())
            .with_progress(false)
            .build()
            .context("init hf-hub api for Candle reranker")?;
        let repo = api.model(repo_id.to_owned());
        let cfg_path = repo
            .get("config.json")
            .with_context(|| format!("download {repo_id}/config.json"))?;
        let tok_path = repo
            .get("tokenizer.json")
            .with_context(|| format!("download {repo_id}/tokenizer.json"))?;
        let weights_path = repo
            .get("model.safetensors")
            .with_context(|| format!("download {repo_id}/model.safetensors"))?;

        let cfg: XlmRobertaConfig =
            serde_json::from_slice(&fs::read(&cfg_path)?).context("parse XLM-R config.json")?;
        let tokenizer = tokenizers::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("load XLM-R tokenizer: {e}"))?;

        let device = select_candle_device();
        let dtype = match device {
            Device::Metal(_) => DType::F16,
            _ => DType::F32,
        };
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], dtype, &device) }
            .map_err(|e| anyhow::anyhow!("mmap safetensors for {repo_id}: {e}"))?;

        let embeddings = XlmrEmbeddings::load(&cfg, vb.pp("roberta.embeddings"))
            .map_err(|e| anyhow::anyhow!("load XLM-R embeddings: {e}"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(
                XlmrLayer::load(&cfg, vb.pp(format!("roberta.encoder.layer.{i}")))
                    .map_err(|e| anyhow::anyhow!("load XLM-R layer {i}: {e}"))?,
            );
        }
        let cls_dense = linear(cfg.hidden_size, cfg.hidden_size, vb.pp("classifier.dense"))
            .map_err(|e| anyhow::anyhow!("load classifier.dense: {e}"))?;
        let cls_out = linear(cfg.hidden_size, 1, vb.pp("classifier.out_proj"))
            .map_err(|e| anyhow::anyhow!("load classifier.out_proj: {e}"))?;

        Ok(Self {
            embeddings,
            layers,
            cls_dense,
            cls_out,
            tokenizer,
            device,
            dtype,
            pad_id: cfg.pad_token_id,
            max_length,
        })
    }

    fn score(&self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let mut opts = EncodeOptions::default();
        opts.add_special_tokens = true;

        let mut encoded: Vec<(usize, Vec<u32>)> = Vec::with_capacity(documents.len());
        for (idx, doc) in documents.iter().enumerate() {
            let encs = self
                .tokenizer
                .encode((query, doc.as_str()), &opts)
                .wait()
                .map_err(|e| anyhow::anyhow!("tokenize reranker pair: {e}"))?;
            let Some(enc) = encs.first() else {
                encoded.push((idx, vec![self.pad_id]));
                continue;
            };
            let ids_slice = enc.ids();
            let take = ids_slice.len().min(self.max_length);
            let mut ids: Vec<u32> = ids_slice[..take].to_vec();
            if ids_slice.len() > self.max_length {
                if let Some(&last_id) = ids_slice.last() {
                    if let Some(slot) = ids.last_mut() {
                        *slot = last_id;
                    }
                }
            }
            encoded.push((idx, ids));
        }

        // Score all up-to-50 candidates in ONE single GPU batch (minimal host-GPU syncs!)
        encoded.sort_unstable_by_key(|(_, ids)| ids.len());
        let mut scores = vec![0.0f32; documents.len()];
        let mask_neg = -1e4f32;
        let num_heads = self.layers.first().map(|l| l.num_heads).unwrap_or(12);
        let use_sdpa = self.layers.first().is_some_and(|l| l.use_metal_sdpa);

        for chunk in encoded.chunks(50) {
            let b = chunk.len();
            let max_len = chunk.iter().map(|(_, ids)| ids.len()).max().unwrap_or(1);
            let mut input_ids = vec![self.pad_id; b * max_len];
            let mut pos_ids = vec![self.pad_id; b * max_len];
            let mut attn_bias = vec![mask_neg; b * max_len];

            for (row, (_, ids)) in chunk.iter().enumerate() {
                let base = row * max_len;
                for (col, &id) in ids.iter().enumerate() {
                    input_ids[base + col] = id;
                    // XLM-RoBERTa position IDs start at `pad_token_id + 1` (= 2) for non-pad tokens
                    pos_ids[base + col] = self.pad_id + 1 + col as u32;
                    attn_bias[base + col] = 0.0;
                }
            }

            let t_ids = Tensor::from_vec(input_ids, (b, max_len), &self.device)
                .map_err(|e| anyhow::anyhow!("t_ids: {e}"))?;
            let t_pos = Tensor::from_vec(pos_ids, (b, max_len), &self.device)
                .map_err(|e| anyhow::anyhow!("t_pos: {e}"))?;
            let t_types = Tensor::zeros((b, max_len), DType::U32, &self.device)
                .map_err(|e| anyhow::anyhow!("t_types: {e}"))?;
            let t_bias = Tensor::from_vec(attn_bias, (b, 1, 1, max_len), &self.device)
                .and_then(|t| t.to_dtype(self.dtype))
                .map_err(|e| anyhow::anyhow!("t_bias: {e}"))?;
            let sdpa_mask = if use_sdpa {
                Some(
                    t_bias
                        .broadcast_as((b, num_heads, max_len, max_len))
                        .map_err(|e| anyhow::anyhow!("sdpa_mask: {e}"))?,
                )
            } else {
                None
            };

            let mut hidden = self
                .embeddings
                .forward(&t_ids, &t_pos, &t_types)
                .map_err(|e| anyhow::anyhow!("XLM-R embed: {e}"))?;
            for layer in &self.layers {
                hidden = layer
                    .forward(&hidden, &t_bias, sdpa_mask.as_ref())
                    .map_err(|e| anyhow::anyhow!("XLM-R layer: {e}"))?;
            }

            // XLMRobertaClassificationHead: CLS token [:, 0, :] -> dense -> tanh -> out_proj
            let cls = hidden
                .i((.., 0, ..))
                .and_then(|t| t.contiguous())
                .map_err(|e| anyhow::anyhow!("XLM-R cls slice: {e}"))?;
            let pooled = self
                .cls_dense
                .forward(&cls)
                .and_then(|t| t.tanh())
                .map_err(|e| anyhow::anyhow!("XLM-R cls_dense: {e}"))?;
            let logits = self
                .cls_out
                .forward(&pooled)
                .and_then(|t| t.squeeze(1))
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| anyhow::anyhow!("XLM-R cls_out: {e}"))?;

            for ((orig_idx, _), logit) in chunk.iter().zip(logits) {
                scores[*orig_idx] = 1.0 / (1.0 + (-logit).exp());
            }
        }
        Ok(scores)
    }
}

// ============================================================================
// ONNX CPU Cross-Encoder (fallback for non-Metal platforms or INT8 ablation)
// ============================================================================

#[cfg(feature = "onnx")]
struct OnnxCrossEncoder {
    session: Session,
    tokenizer: Tokenizer,
    pad_id: i64,
    need_token_type_ids: bool,
    max_length: usize,
}

#[cfg(feature = "onnx")]
impl OnnxCrossEncoder {
    fn load(repo_id: &str, onnx_file: &str, cache_dir: &Path, max_length: usize) -> Result<Self> {
        let api = ApiBuilder::new()
            .with_cache_dir(cache_dir.to_path_buf())
            .with_progress(false)
            .build()
            .context("init hf-hub api for ONNX reranker")?;
        let repo = api.model(repo_id.to_owned());
        let model_path = repo
            .get(onnx_file)
            .with_context(|| format!("download {repo_id}/{onnx_file}"))?;
        let tok_path = repo
            .get("tokenizer.json")
            .with_context(|| format!("download {repo_id}/tokenizer.json"))?;
        let cfg_pad = repo
            .get("config.json")
            .ok()
            .and_then(|p| fs::read(p).ok())
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|v| v.get("pad_token_id").and_then(|x| x.as_i64()))
            .unwrap_or(1);

        let tokenizer = tokenizers::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("load reranker tokenizer {}: {e}", tok_path.display()))?;
        let env = shared_ort_environment()?;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 6))
            .unwrap_or(4);

        let session = Session::builder(&env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("ort reranker opt: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("ort reranker threads: {e}"))?
            .with_memory_pattern(false)
            .map_err(|e| anyhow::anyhow!("ort reranker mem pattern: {e}"))?
            .with_execution_providers([OrtCpuEp::default().with_arena_allocator(false).build()])
            .map_err(|e| anyhow::anyhow!("ort reranker cpu ep: {e}"))?
            .commit_from_file(&model_path)
            .with_context(|| format!("load ONNX reranker {}", model_path.display()))?;
        let need_token_type_ids = session
            .inputs()
            .iter()
            .any(|i| i.name() == "token_type_ids");

        Ok(Self {
            session,
            tokenizer,
            pad_id: cfg_pad,
            need_token_type_ids,
            max_length,
        })
    }

    fn score(&mut self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let mut opts = EncodeOptions::default();
        opts.add_special_tokens = true;

        let mut encoded: Vec<(usize, Vec<i64>, Vec<i64>)> = Vec::with_capacity(documents.len());
        for (idx, doc) in documents.iter().enumerate() {
            let encs = self
                .tokenizer
                .encode((query, doc.as_str()), &opts)
                .wait()
                .map_err(|e| anyhow::anyhow!("tokenize reranker pair: {e}"))?;
            let Some(enc) = encs.first() else {
                encoded.push((idx, vec![self.pad_id], vec![0]));
                continue;
            };
            let ids_slice = enc.ids();
            let take = ids_slice.len().min(self.max_length);
            let mut ids: Vec<i64> = ids_slice[..take].iter().map(|&id| id as i64).collect();
            let mut types: Vec<i64> = enc
                .type_ids()
                .unwrap_or(&[])
                .iter()
                .take(take)
                .map(|&t| t as i64)
                .collect();
            if types.len() < ids.len() {
                types.resize(ids.len(), 0);
            }
            if ids_slice.len() > self.max_length {
                if let Some(&last_id) = ids_slice.last() {
                    if let Some(slot) = ids.last_mut() {
                        *slot = last_id as i64;
                    }
                }
            }
            encoded.push((idx, ids, types));
        }
        encoded.sort_unstable_by_key(|(_, ids, _)| ids.len());

        let mut scores = vec![0.0f32; documents.len()];
        for chunk in encoded.chunks(16) {
            let b = chunk.len();
            let max_len = chunk.iter().map(|(_, ids, _)| ids.len()).max().unwrap_or(1);
            let mut input_ids = vec![self.pad_id; b * max_len];
            let mut attention_mask = vec![0i64; b * max_len];
            let mut token_type_ids = vec![0i64; b * max_len];

            for (row, (_, ids, types)) in chunk.iter().enumerate() {
                let base = row * max_len;
                for (col, (&id, &ty)) in ids.iter().zip(types.iter()).enumerate() {
                    input_ids[base + col] = id;
                    attention_mask[base + col] = 1;
                    token_type_ids[base + col] = ty;
                }
            }

            let mut inputs: Vec<(Cow<'static, str>, SessionInputValue<'static>)> =
                Vec::with_capacity(3);
            inputs.push((
                Cow::Borrowed("input_ids"),
                Value::from_array(([b, max_len], input_ids))?.into(),
            ));
            inputs.push((
                Cow::Borrowed("attention_mask"),
                Value::from_array(([b, max_len], attention_mask))?.into(),
            ));
            if self.need_token_type_ids {
                inputs.push((
                    Cow::Borrowed("token_type_ids"),
                    Value::from_array(([b, max_len], token_type_ids))?.into(),
                ));
            }

            let outputs = self.session.run(inputs)?;
            let logits: Vec<f32> = if let Some(v) = outputs.get("logits") {
                let (shape, data) = v.try_extract_tensor::<f32>()?;
                extract_batch_logits(shape, data, b)
            } else {
                let first = outputs
                    .iter()
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("ONNX reranker returned no outputs"))?;
                let (shape, data) = first.1.try_extract_tensor::<f32>()?;
                extract_batch_logits(shape, data, b)
            };

            for ((orig_idx, _, _), logit) in chunk.iter().zip(logits) {
                scores[*orig_idx] = 1.0 / (1.0 + (-logit).exp());
            }
        }
        Ok(scores)
    }
}

#[cfg(feature = "onnx")]
fn extract_batch_logits(shape: &[i64], data: &[f32], batch_size: usize) -> Vec<f32> {
    if batch_size == 0 {
        return Vec::new();
    }
    let cols = if shape.len() >= 2 {
        (*shape.last().unwrap_or(&1) as usize).max(1)
    } else {
        1
    };
    let mut out = Vec::with_capacity(batch_size);
    for row in 0..batch_size {
        let base = row * cols;
        if base >= data.len() {
            out.push(0.0);
        } else if cols == 1 {
            out.push(data[base]);
        } else {
            out.push(data[base + 1] - data[base]);
        }
    }
    out
}

enum LoadedReranker {
    CandleXlmr(CandleXlmRobertaReranker),
    #[cfg(feature = "onnx")]
    OnnxInt8(OnnxCrossEncoder),
    Qwen3 {
        model: Box<Qwen3Reranker>,
        device: Device,
    },
}

/// Run `f` inside a macOS Objective-C `@autoreleasepool` so Metal objects autoreleased on
/// long-lived worker threads (e.g. Tokio `spawn_blocking` threads without a Cocoa runloop)
/// are drained immediately instead of retaining `MTLCommandQueue` / `MTLResidencySet` /
/// `MTLBuffer` allocations for the lifetime of the thread.
#[cfg(target_os = "macos")]
pub(crate) fn with_autorelease_pool<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    extern "C" {
        fn objc_autoreleasePoolPush() -> *mut std::ffi::c_void;
        fn objc_autoreleasePoolPop(pool: *mut std::ffi::c_void);
    }
    struct PoolGuard(*mut std::ffi::c_void);
    impl Drop for PoolGuard {
        fn drop(&mut self) {
            // SAFETY: `self.0` was returned by `objc_autoreleasePoolPush` on this thread
            // and is popped in strict LIFO order before leaving scope (even on unwind).
            unsafe { objc_autoreleasePoolPop(self.0) };
        }
    }
    let _guard = PoolGuard(unsafe { objc_autoreleasePoolPush() });
    f()
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn with_autorelease_pool<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    f()
}

/// Synchronize and release a Candle `Device` AFTER all tensors/models referencing it have
/// been dropped. On Metal (`candle-core`), `device.synchronize()` invokes
/// `MetalDevice::wait_until_completed()` -> `drop_unused_buffers()`, which explicitly removes
/// every pooled weight/compute `MTLBuffer` from both `BufferMap` and `MTLResidencySet`
/// (`removeAllocation:` + `commit()`), ensuring `IOAccelerator (graphics)` `NONVOL` pages
/// actually return to macOS unified memory.
pub(crate) fn release_candle_device(device: Device) {
    with_autorelease_pool(move || {
        let _ = device.synchronize();
    });
}

impl LoadedReranker {
    fn unload_cleanly(self) {
        with_autorelease_pool(|| match self {
            LoadedReranker::CandleXlmr(xlmr) => {
                let CandleXlmRobertaReranker {
                    embeddings,
                    layers,
                    cls_dense,
                    cls_out,
                    tokenizer,
                    device,
                    ..
                } = xlmr;
                drop(embeddings);
                drop(layers);
                drop(cls_dense);
                drop(cls_out);
                drop(tokenizer);
                release_candle_device(device);
            }
            #[cfg(feature = "onnx")]
            LoadedReranker::OnnxInt8(enc) => {
                drop(enc);
            }
            LoadedReranker::Qwen3 { model, device } => {
                drop(model);
                release_candle_device(device);
            }
        });
    }
}

pub struct LocalRerankerBackend {
    cache_dir: PathBuf,
    configured: ConfiguredReranker,
    disabled: bool,
    model: Mutex<Option<LoadedReranker>>,
    last_used: Mutex<Option<Instant>>,
}

impl LocalRerankerBackend {
    pub fn new(cache_dir: PathBuf) -> Self {
        Self::with_configured(cache_dir, ConfiguredReranker::from_env())
    }

    pub(crate) fn with_configured(cache_dir: PathBuf, configured: ConfiguredReranker) -> Self {
        Self {
            cache_dir,
            configured,
            disabled: is_rerank_disabled_env(),
            model: Mutex::new(None),
            last_used: Mutex::new(None),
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
            ConfiguredReranker::MMarcoL12Metal => {
                models::cached_hf_file(&self.cache_dir, MMARCO_L12_HF_REPO, "model.safetensors")
                    .is_some()
                    || models::cached_hf_file(
                        &self.cache_dir,
                        MMARCO_L12_HF_REPO,
                        "pytorch_model.bin",
                    )
                    .is_some()
            }
            ConfiguredReranker::BgeM3Metal => {
                models::cached_hf_file(&self.cache_dir, BGE_M3_HF_REPO, "model.safetensors")
                    .is_some()
            }
            ConfiguredReranker::JinaV2MultilingualInt8 => {
                models::cached_hf_file(&self.cache_dir, JINA_V2_ML_REPO, JINA_V2_ML_INT8_FILE)
                    .is_some()
            }
            ConfiguredReranker::MsMarcoL6Int8 => {
                models::cached_hf_file(&self.cache_dir, MSMARCO_L6_REPO, MSMARCO_L6_FILE).is_some()
            }
            ConfiguredReranker::Qwen3Reranker06BGguf => {
                models::cached_hf_file(
                    &self.cache_dir,
                    QWEN3_RERANK_GGUF_REPO,
                    QWEN3_RERANK_GGUF_FILE,
                )
                .is_some()
                    && models::cached_hf_file(
                        &self.cache_dir,
                        QWEN3_RERANK_TOKENIZER_REPO,
                        "tokenizer.json",
                    )
                    .is_some()
            }
        }
    }

    fn ensure_loaded<'a>(
        &'a self,
        guard: &'a mut Option<LoadedReranker>,
    ) -> Result<&'a mut LoadedReranker> {
        if guard.is_none() {
            if !self.is_locally_cached() && !models::is_auto_download_allowed() {
                anyhow::bail!(
                    "reranker model {} is not downloaded; run `memento models download`",
                    self.configured.model_id()
                );
            }
            fs::create_dir_all(&self.cache_dir).with_context(|| {
                format!("create reranker cache dir {}", self.cache_dir.display())
            })?;
            let env_max_len = std::env::var("MEMENTO_RERANK_MAX_LEN")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .map(|v| v.clamp(64, 384));
            let loaded = match self.configured {
                ConfiguredReranker::MMarcoL12Metal => with_autorelease_pool(|| {
                    Ok::<_, anyhow::Error>(LoadedReranker::CandleXlmr(
                        CandleXlmRobertaReranker::load(
                            MMARCO_L12_HF_REPO,
                            &self.cache_dir,
                            env_max_len.unwrap_or(160),
                        )?,
                    ))
                })?,
                ConfiguredReranker::BgeM3Metal => with_autorelease_pool(|| {
                    Ok::<_, anyhow::Error>(LoadedReranker::CandleXlmr(
                        CandleXlmRobertaReranker::load(
                            BGE_M3_HF_REPO,
                            &self.cache_dir,
                            env_max_len.unwrap_or(160),
                        )?,
                    ))
                })?,
                ConfiguredReranker::JinaV2MultilingualInt8 => {
                    #[cfg(feature = "onnx")]
                    {
                        LoadedReranker::OnnxInt8(OnnxCrossEncoder::load(
                            JINA_V2_ML_REPO,
                            JINA_V2_ML_INT8_FILE,
                            &self.cache_dir,
                            env_max_len.unwrap_or(144),
                        )?)
                    }
                    #[cfg(not(feature = "onnx"))]
                    {
                        anyhow::bail!(
                            "ONNX reranker {} not compiled on this target; use MEMENTO_RERANK_MODEL=mmarco or qwen3",
                            self.configured.model_id()
                        )
                    }
                }
                ConfiguredReranker::MsMarcoL6Int8 => {
                    #[cfg(feature = "onnx")]
                    {
                        LoadedReranker::OnnxInt8(OnnxCrossEncoder::load(
                            MSMARCO_L6_REPO,
                            MSMARCO_L6_FILE,
                            &self.cache_dir,
                            env_max_len.unwrap_or(144),
                        )?)
                    }
                    #[cfg(not(feature = "onnx"))]
                    {
                        anyhow::bail!(
                            "ONNX reranker {} not compiled on this target; use MEMENTO_RERANK_MODEL=mmarco or qwen3",
                            self.configured.model_id()
                        )
                    }
                }
                ConfiguredReranker::Qwen3Reranker06BGguf => with_autorelease_pool(|| {
                    let (qwen, device) =
                        load_qwen3_reranker_gguf(&self.cache_dir, env_max_len.unwrap_or(192))?;
                    Ok::<_, anyhow::Error>(LoadedReranker::Qwen3 {
                        model: Box::new(qwen),
                        device,
                    })
                })?,
            };
            *guard = Some(loaded);
        }
        if let Ok(mut lu) = self.last_used.lock() {
            *lu = Some(Instant::now());
        }
        Ok(guard.as_mut().expect("reranker just loaded"))
    }
}

fn load_qwen3_reranker_gguf(
    cache_dir: &Path,
    max_length: usize,
) -> Result<(Qwen3Reranker, Device)> {
    let gguf_path =
        match models::cached_hf_file(cache_dir, QWEN3_RERANK_GGUF_REPO, QWEN3_RERANK_GGUF_FILE) {
            Some(p) => p,
            None => {
                let api = ApiBuilder::new()
                    .with_cache_dir(cache_dir.to_path_buf())
                    .with_progress(false)
                    .build()
                    .context("init hf-hub api for Qwen3-Reranker")?;
                api.model(QWEN3_RERANK_GGUF_REPO.to_owned())
                    .get(QWEN3_RERANK_GGUF_FILE)
                    .with_context(|| {
                        format!("download {QWEN3_RERANK_GGUF_REPO}/{QWEN3_RERANK_GGUF_FILE}")
                    })?
            }
        };
    let tok_path =
        match models::cached_hf_file(cache_dir, QWEN3_RERANK_TOKENIZER_REPO, "tokenizer.json") {
            Some(p) => p,
            None => {
                let api = ApiBuilder::new()
                    .with_cache_dir(cache_dir.to_path_buf())
                    .with_progress(false)
                    .build()
                    .context("init hf-hub api for Qwen3-Reranker")?;
                api.model(QWEN3_RERANK_TOKENIZER_REPO.to_owned())
                    .get("tokenizer.json")
                    .with_context(|| {
                        format!("download {QWEN3_RERANK_TOKENIZER_REPO}/tokenizer.json")
                    })?
            }
        };

    let device = select_candle_device();
    let mut file =
        fs::File::open(&gguf_path).with_context(|| format!("open {}", gguf_path.display()))?;
    let content = gguf_file::Content::read(&mut file)
        .map_err(|e| anyhow::anyhow!("read Qwen3-Reranker GGUF {}: {e}", gguf_path.display()))?;
    let model = Qwen3Model::from_gguf(&content, &mut file, &device)
        .map_err(|e| anyhow::anyhow!("load Qwen3-Reranker GGUF: {e}"))?;

    let tokenizer = tokenizers::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("load Qwen3-Reranker tokenizer: {e}"))?;
    let no_id = tokenizer
        .token_to_id("no")
        .ok_or_else(|| anyhow::anyhow!("Qwen3-Reranker tokenizer missing `no` token"))?;
    let yes_id = tokenizer
        .token_to_id("yes")
        .ok_or_else(|| anyhow::anyhow!("Qwen3-Reranker tokenizer missing `yes` token"))?;

    let ids_tensor = Tensor::new(&[no_id, yes_id], &Device::Cpu)
        .map_err(|e| anyhow::anyhow!("create no/yes token tensor: {e}"))?;
    let no_yes = model
        .embed_tokens(&ids_tensor)
        .map_err(|e| anyhow::anyhow!("extract no/yes embedding rows: {e}"))?;

    let reranker = Qwen3Reranker::new(model, tokenizer, no_yes, max_length)
        .map_err(|e| anyhow::anyhow!("construct Qwen3Reranker: {e}"))?;
    Ok((reranker, device))
}

pub(crate) fn select_candle_device() -> Device {
    #[cfg(feature = "metal")]
    {
        if !matches!(
            std::env::var("MEMENTO_METAL_DISABLE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes"
        ) {
            if let Ok(dev) = Device::new_metal(0) {
                return dev;
            }
        }
    }
    Device::Cpu
}

impl SemanticReranker for LocalRerankerBackend {
    fn model_id(&self) -> &str {
        self.configured.model_id()
    }

    fn unload(&self) -> bool {
        self.unload_model()
    }

    fn unload_if_idle(&self, max_idle: Duration) -> bool {
        self.unload_model_if_idle(max_idle)
    }

    fn is_enabled(&self) -> bool {
        if self.disabled || is_rerank_disabled_env() || models::is_no_download_mode() {
            return false;
        }
        self.is_locally_cached() || models::is_auto_download_allowed()
    }

    fn disable_reason(&self) -> Option<&str> {
        if self.disabled || is_rerank_disabled_env() {
            Some("reranker disabled via env")
        } else if models::is_no_download_mode() {
            Some("reranker disabled in no-download/BM25-only mode")
        } else if !self.is_locally_cached() && !models::is_auto_download_allowed() {
            Some("reranker model not downloaded; run `memento models download`")
        } else {
            None
        }
    }

    fn score(&self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        if !self.is_enabled() || query.trim().is_empty() || documents.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("reranker lock poisoned"))?;
        let model = self.ensure_loaded(&mut guard)?;
        with_autorelease_pool(|| match model {
            LoadedReranker::CandleXlmr(xlmr) => xlmr.score(query, documents),
            #[cfg(feature = "onnx")]
            LoadedReranker::OnnxInt8(enc) => enc.score(query, documents),
            LoadedReranker::Qwen3 { model: qwen, .. } => qwen
                .score(Some(QWEN3_CODE_RERANK_INSTRUCTION), query, documents)
                .map_err(|e| anyhow::anyhow!("Qwen3Reranker score failed: {e}")),
        })
    }
}

/// No-op reranker for ablation or offline unit tests.
pub struct DisabledReranker;

impl SemanticReranker for DisabledReranker {
    fn model_id(&self) -> &str {
        "disabled"
    }

    fn is_enabled(&self) -> bool {
        false
    }

    fn disable_reason(&self) -> Option<&str> {
        Some("reranker disabled")
    }

    fn score(&self, _query: &str, _documents: &[String]) -> Result<Vec<f32>> {
        Ok(Vec::new())
    }
}

struct DisabledRerankerWithReason(&'static str);

impl SemanticReranker for DisabledRerankerWithReason {
    fn model_id(&self) -> &str {
        "disabled"
    }

    fn is_enabled(&self) -> bool {
        false
    }

    fn disable_reason(&self) -> Option<&str> {
        Some(self.0)
    }

    fn score(&self, _query: &str, _documents: &[String]) -> Result<Vec<f32>> {
        Ok(Vec::new())
    }
}

static SHARED_RERANKERS: OnceLock<RwLock<HashMap<String, Arc<LocalRerankerBackend>>>> =
    OnceLock::new();

pub fn unload_all_shared_rerankers() -> Vec<String> {
    let mut unloaded = Vec::new();
    if let Some(reg) = SHARED_RERANKERS.get() {
        if let Ok(guard) = reg.read() {
            for r in guard.values() {
                if r.unload_model() {
                    unloaded.push(r.model_id().to_owned());
                }
            }
        }
    }
    unloaded
}

pub fn unload_idle_shared_rerankers(max_idle: Duration) -> Vec<String> {
    let mut unloaded = Vec::new();
    if let Some(reg) = SHARED_RERANKERS.get() {
        if let Ok(guard) = reg.read() {
            for r in guard.values() {
                if r.unload_model_if_idle(max_idle) {
                    unloaded.push(r.model_id().to_owned());
                }
            }
        }
    }
    unloaded
}

pub fn default_reranker(code_dir: &Path, embedder_model_id: &str) -> Arc<dyn SemanticReranker> {
    if is_rerank_disabled_env() {
        return Arc::new(DisabledRerankerWithReason(
            "disabled via MEMENTO_RERANK_DISABLE=1",
        ));
    }
    let explicit_model = std::env::var("MEMENTO_RERANK_MODEL")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    // Empirical P0-2 ablation: code-trained `Qwen3-Embedding-0.6B` outperforms general
    // web-prose cross-encoders (`mmarco-L12`, `bge-m3`) on code search while using 2.7x less RAM
    // and 3x lower latency. Keep reranking automatic for `e5-base` or explicit `MEMENTO_RERANK_MODEL`.
    if explicit_model.is_none() && embedder_model_id.starts_with("qwen3-") {
        return Arc::new(DisabledRerankerWithReason(
            "disabled by default with qwen3 embedder (set MEMENTO_RERANK_MODEL to enable)",
        ));
    }
    let cache_dir = resolve_model_cache_dir(code_dir);
    let key = format!(
        "{}::{}",
        ConfiguredReranker::from_env().model_id(),
        cache_dir.display()
    );
    let registry = SHARED_RERANKERS.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(guard) = registry.read() {
        if let Some(existing) = guard.get(&key) {
            return existing.clone();
        }
    }
    if let Ok(mut guard) = registry.write() {
        return guard
            .entry(key)
            .or_insert_with(|| Arc::new(LocalRerankerBackend::new(cache_dir)))
            .clone();
    }
    Arc::new(LocalRerankerBackend::new(cache_dir))
}

fn is_rerank_disabled_env() -> bool {
    matches!(
        std::env::var("MEMENTO_RERANK_DISABLE")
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
    fn tdd_0501_autorelease_pool_and_release_candle_device_unwind_safe() {
        let val = with_autorelease_pool(|| 42usize);
        assert_eq!(val, 42);
        let caught = std::panic::catch_unwind(|| {
            with_autorelease_pool(|| -> usize {
                panic!("verify PoolGuard drops cleanly on unwind");
            })
        });
        assert!(caught.is_err());
        release_candle_device(Device::Cpu);
    }

    #[test]
    #[ignore = "live Candle Metal GPU multilingual reranker speed & accuracy benchmark"]
    fn live_metal_xlmr_reranker_benchmark() -> Result<()> {
        let cache_dir = resolve_model_cache_dir(Path::new("/tmp/memento-test"));
        let docs: Vec<String> = (0..30)
            .map(|i| {
                let extra = "let step = value.saturating_add(1);\n".repeat(i % 9);
                format!(
                    "Sources/Module{i}/File{i}.swift | handleItem{i} (method)\nfunc handleItem{i}(input: String) throws -> Bool {{\n{extra}    guard isPrivate(input) else {{ throw Err.invalid }}\n    return true\n}}"
                )
            })
            .collect();

        for (name, repo_id, max_len) in [
            ("mmarco-160", MMARCO_L12_HF_REPO, 160usize),
            ("bge-m3-160", BGE_M3_HF_REPO, 160usize),
        ] {
            let rr = CandleXlmRobertaReranker::load(repo_id, &cache_dir, max_len)?;
            let _ = rr.score("which code rejects public host addresses", &docs[..3])?;
            for n in [16usize, 24, 30] {
                let t0 = Instant::now();
                let s = rr.score("which code rejects public host addresses", &docs[..n])?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                eprintln!("{name} N={n}: {ms:.1}ms (s0={:.3})", s[0]);
            }
        }

        // Compare Qwen3-Reranker unpadded (variable lengths) vs padded to uniform length!
        let (qwen, _device) = load_qwen3_reranker_gguf(&cache_dir, 224)?;
        let _ = qwen.score(
            Some(QWEN3_CODE_RERANK_INSTRUCTION),
            "which code rejects public host addresses",
            &docs[..3],
        )?;
        for n in [12usize, 16, 20, 24] {
            let t0 = Instant::now();
            let s_raw = qwen.score(
                Some(QWEN3_CODE_RERANK_INSTRUCTION),
                "which code rejects public host addresses",
                &docs[..n],
            )?;
            let ms_raw = t0.elapsed().as_secs_f64() * 1000.0;

            // Pad short docs with trailing newlines so ALL docs hit max_length (1 batched forward!)
            let padded_docs: Vec<String> = docs[..n]
                .iter()
                .map(|d| format!("{d}\n{}", " ".repeat(800)))
                .collect();
            let t1 = Instant::now();
            let s_pad = qwen.score(
                Some(QWEN3_CODE_RERANK_INSTRUCTION),
                "which code rejects public host addresses",
                &padded_docs,
            )?;
            let ms_pad = t1.elapsed().as_secs_f64() * 1000.0;
            let max_diff = s_raw
                .iter()
                .zip(&s_pad)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "qwen3-reranker-224 N={n}: raw={ms_raw:.1}ms | uniform-padded={ms_pad:.1}ms | max_prob_diff={max_diff:.4}"
            );
        }
        Ok(())
    }
}
