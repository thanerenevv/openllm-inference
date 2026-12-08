//! Liquid LFM2/LFM3: hybrid of gated short convolutions and (sliding-window)
//! attention with per-head q/k norms, an optional sigmoid output gate, and
//! optional sandwich norms. Layers with 0 KV heads are short-conv layers.
//! LFM2-MoE swaps the FFN of all but the first few layers for sigmoid-routed
//! experts with a selection bias.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::model::{Attention, FeedForward, Ffn, Layer, Loader, Mixer, Model, Rope, RopeStyle, ShortConv};

pub fn build(file: &Arc<GgufFile>, arch: &str) -> Result<Model> {
    let ld = Loader::new(file, arch);
    let n_layer = ld.n_layer()?;
    let d = ld.usize("embedding_length")?;
    let n_head = ld.usize("attention.head_count")?;
    let kv_heads = ld.per_layer_usize("attention.head_count_kv", n_layer)?;
    let head_dim = ld.opt_usize("attention.key_length").unwrap_or(d / n_head.max(1));
    let eps = ld.f32("attention.layer_norm_rms_epsilon")?;
    let theta = ld.opt_f32("rope.freq_base").unwrap_or(10000.0);
    let theta_swa = ld.opt_f32("rope.freq_base_swa").unwrap_or(theta);
    let n_rot = ld.opt_usize("rope.dimension_count").unwrap_or(head_dim);
    let window = ld.opt_usize("attention.sliding_window");
    let swa = ld.per_layer_bool("attention.sliding_window_pattern", n_layer).unwrap_or(vec![false; n_layer]);
    let conv_len = ld.usize("shortconv.l_cache")?;

    let tok_embd_t = file.tensor("token_embd.weight").ok_or(Error::MissingTensor("token_embd.weight".into()))?;
    let n_vocab = *tok_embd_t.dims.get(1).ok_or(Error::Model("token_embd is 1-D".into()))?;
    let tok_embd = ld.weight("token_embd.weight", n_vocab, d)?;
    let output = ld.opt_weight("output.weight", n_vocab, d)?.unwrap_or_else(|| tok_embd.clone());
    // Final norm: LFM2 GGUFs name it token_embd_norm, LFM3 output_norm.
    let output_norm = match ld.opt_vector("output_norm.weight", d)? {
        Some(v) => v,
        None => ld.vector("token_embd_norm.weight", d)?,
    };
    // Frequency factors implement LFM3's partial rotary on full-attention layers.
    let freq_factors = ld.opt_vector("rope_freqs.weight", n_rot / 2)?;

    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let p = |s: &str| format!("blk.{i}.{s}");
        let mixer = if kv_heads[i] == 0 {
            Mixer::ShortConv(ShortConv {
                in_proj: ld.weight(&p("shortconv.in_proj.weight"), 3 * d, d)?,
                out_proj: ld.weight(&p("shortconv.out_proj.weight"), d, d)?,
                kernel: ld.vector(&p("shortconv.conv.weight"), d * conv_len)?,
                kernel_len: conv_len,
            })
        } else {
            let n_kv = kv_heads[i];
            let sliding = swa[i];
            let rope = if sliding {
                Rope::new(RopeStyle::Neox, n_rot, theta_swa, None)?
            } else {
                Rope::new(RopeStyle::Neox, n_rot, theta, freq_factors.as_deref())?
            };
            Mixer::Attention(Attention {
                wq: ld.weight(&p("attn_q.weight"), n_head * head_dim, d)?,
                wk: ld.weight(&p("attn_k.weight"), n_kv * head_dim, d)?,
                wv: ld.weight(&p("attn_v.weight"), n_kv * head_dim, d)?,
                wo: ld.weight(&p("attn_output.weight"), d, n_head * head_dim)?,
                bq: None,
                bk: None,
                bv: None,
                q_norm: ld.opt_vector(&p("attn_q_norm.weight"), head_dim)?,
                k_norm: ld.opt_vector(&p("attn_k_norm.weight"), head_dim)?,
                gate: ld.opt_weight(&p("attn_gate.weight"), n_head, d)?,
                n_head,
                n_head_kv: n_kv,
                head_dim,
                rope,
                window: if sliding {
                    Some(window.ok_or_else(|| Error::MissingKey(format!("{arch}.attention.sliding_window")))?)
                } else {
                    None
                },
                scale: 1.0 / (head_dim as f32).sqrt(),
            })
        };
        layers.push(Layer {
            norm: ld.vector(&p("attn_norm.weight"), d)?,
            mixer,
            post_mixer_norm: ld.opt_vector(&p("post_attention_norm.weight"), d)?,
            ffn_norm: ld.vector(&p("ffn_norm.weight"), d)?,
            ffn: match ld.moe(i, d, true)? {
                Some(m) => FeedForward::Moe(m),
                None => {
                    let n_ff = n_ff_of(&ld, i, ld.usize("feed_forward_length")?)?;
                    FeedForward::Dense(Ffn {
                        gate: ld.weight(&p("ffn_gate.weight"), n_ff, d)?,
                        up: ld.weight(&p("ffn_up.weight"), n_ff, d)?,
                        down: ld.weight(&p("ffn_down.weight"), d, n_ff)?,
                    })
                }
            },
            post_ffn_norm: ld.opt_vector(&p("post_ffw_norm.weight"), d)?,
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

/// LFM2 GGUFs may store a reduced FFN width per layer; read it from the tensor itself.
fn n_ff_of(ld: &Loader, i: usize, default: usize) -> Result<usize> {
    Ok(ld.file.tensor(&format!("blk.{i}.ffn_up.weight")).and_then(|t| t.dims.get(1).copied()).unwrap_or(default))
}
