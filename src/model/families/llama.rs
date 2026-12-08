//! Llama-style transformers: Llama 2/3, Qwen2 (q/k/v biases), Qwen3 (q/k norms),
//! and their mixture-of-experts variants: Mixtral (`llama` with stacked experts),
//! Qwen2-MoE (plus a gated shared expert) and Qwen3-MoE.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::model::{Attention, FeedForward, Ffn, Layer, Loader, Mixer, Model, Rope, RopeStyle};

pub fn build(file: &Arc<GgufFile>, arch: &str) -> Result<Model> {
    let ld = Loader::new(file, arch);
    let n_layer = ld.n_layer()?;
    let d = ld.usize("embedding_length")?;
    let n_head = ld.usize("attention.head_count")?;
    let kv_heads = ld.per_layer_usize("attention.head_count_kv", n_layer).unwrap_or(vec![n_head; n_layer]);
    let head_dim = ld.opt_usize("attention.key_length").unwrap_or(d / n_head.max(1));
    let eps = ld.f32("attention.layer_norm_rms_epsilon")?;
    let theta = ld.opt_f32("rope.freq_base").unwrap_or(10000.0);
    let n_rot = ld.opt_usize("rope.dimension_count").unwrap_or(head_dim);
    // Qwen2-MoE leaves the selected experts' weights as the softmax gave them;
    // Mixtral and Qwen3-MoE renormalize them (llama.cpp hardcodes the same).
    let norm_experts = arch != "qwen2moe";
    if ld.file.get(&format!("{arch}.rope.scaling.type")).and_then(|v| v.as_str()).is_some_and(|s| s != "none" && s != "linear") {
        return Err(Error::Model("unsupported RoPE scaling type".into()));
    }
    // llama.cpp's converter permutes Llama q/k weights to interleaved pairs; Qwen keeps NEOX order.
    let style = if arch == "llama" { RopeStyle::Interleaved } else { RopeStyle::Neox };

    let tok_embd_t = file.tensor("token_embd.weight").ok_or(Error::MissingTensor("token_embd.weight".into()))?;
    let n_vocab = *tok_embd_t.dims.get(1).ok_or(Error::Model("token_embd is 1-D".into()))?;
    let tok_embd = ld.weight("token_embd.weight", n_vocab, d)?;
    let output = ld.opt_weight("output.weight", n_vocab, d)?.unwrap_or_else(|| tok_embd.clone());
    let output_norm = ld.vector("output_norm.weight", d)?;
    // Llama 3.1+ stores its RoPE scaling as per-frequency factors.
    let freq_factors = ld.opt_vector("rope_freqs.weight", n_rot / 2)?;

    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let p = |s: &str| format!("blk.{i}.{s}");
        let n_kv = kv_heads[i];
        layers.push(Layer {
            norm: ld.vector(&p("attn_norm.weight"), d)?,
            mixer: Mixer::Attention(Attention {
                wq: ld.weight(&p("attn_q.weight"), n_head * head_dim, d)?,
                wk: ld.weight(&p("attn_k.weight"), n_kv * head_dim, d)?,
                wv: ld.weight(&p("attn_v.weight"), n_kv * head_dim, d)?,
                wo: ld.weight(&p("attn_output.weight"), d, n_head * head_dim)?,
                bq: ld.opt_vector(&p("attn_q.bias"), n_head * head_dim)?,
                bk: ld.opt_vector(&p("attn_k.bias"), n_kv * head_dim)?,
                bv: ld.opt_vector(&p("attn_v.bias"), n_kv * head_dim)?,
                q_norm: ld.opt_vector(&p("attn_q_norm.weight"), head_dim)?,
                k_norm: ld.opt_vector(&p("attn_k_norm.weight"), head_dim)?,
                gate: None,
                n_head,
                n_head_kv: n_kv,
                head_dim,
                rope: Rope::new(style, n_rot, theta, freq_factors.as_deref())?,
                window: None,
                scale: 1.0 / (head_dim as f32).sqrt(),
            }),
            post_mixer_norm: None,
            ffn_norm: ld.vector(&p("ffn_norm.weight"), d)?,
            ffn: match ld.moe(i, d, norm_experts)? {
                Some(m) => FeedForward::Moe(m),
                None => {
                    let n_ff = ld.usize("feed_forward_length")?;
                    FeedForward::Dense(Ffn {
                        gate: ld.weight(&p("ffn_gate.weight"), n_ff, d)?,
                        up: ld.weight(&p("ffn_up.weight"), n_ff, d)?,
                        down: ld.weight(&p("ffn_down.weight"), d, n_ff)?,
                    })
                }
            },
            post_ffn_norm: None,
        });
    }

    Ok(Model {
        arch: arch.to_string(),
        name: ld.name(),
        n_embd: d,
        n_vocab,
        n_ctx_train: ld.opt_usize("context_length").unwrap_or(4096),
        norm_eps: eps,
        tok_embd,
        output_norm,
        output,
        layers,
        sampling: ld.sampling_defaults(),
        file: file.clone(),
    })
}
