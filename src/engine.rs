//! A generation session: owns the per-sequence state (KV caches, conv windows),
//! preallocated scratch buffers, and runs the forward pass in chunks.

use std::sync::Arc;

use crate::backend::Backend;
use crate::error::{Error, Result};
use crate::kv::{LayerState, REWIND_MAX, State};
use crate::model::{FeedForward, Mixer, Model};

pub struct SessionConfig {
    /// Maximum number of tokens (prompt + generated) this session can hold.
    pub ctx: usize,
    /// Prompt tokens processed per forward call.
    pub chunk: usize,
    /// Check for NaN/Inf after every layer.
    pub check_numerics: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        SessionConfig { ctx: 8192, chunk: 512, check_numerics: false }
    }
}

struct Scratch {
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    gate: Vec<f32>,
    big1: Vec<f32>,
    big2: Vec<f32>,
    out: Vec<f32>,
    /// Shared-expert output and its per-token gate (MoE models only).
    out2: Vec<f32>,
    sgate: Vec<f32>,
    logits: Vec<f32>,
}

pub struct Session {
    pub model: Arc<Model>,
    backend: Arc<dyn Backend>,
    state: State,
    cfg: SessionConfig,
    s: Scratch,
    pos: usize,
    /// Tokens currently in the context, in order.
    pub tokens: Vec<u32>,
    /// Token count of the last forward call (what `rewind` can undo).
    last_call: usize,
    /// Per-token logits of the last `verify` call, `[n][n_vocab]`.
    verify_logits: Vec<f32>,
}

impl Session {
    /// Estimated bytes of session memory (KV caches + scratch) for these settings.
    pub fn estimate_bytes(model: &Model, cfg: &SessionConfig) -> usize {
        let (_, total) = Self::scratch_sizes(model, cfg.chunk);
        let moe = if model.is_moe() { cfg.chunk.saturating_mul(model.n_embd + 1) } else { 0 };
        State::bytes_for(model, cfg.ctx, cfg.chunk).saturating_add(total.saturating_add(moe).saturating_mul(4))
    }

    fn scratch_sizes(model: &Model, chunk: usize) -> ([usize; 6], usize) {
        let d = model.n_embd;
        let (mut qd, mut kd, mut nh) = (0, 0, 0);
        for l in &model.layers {
            if let Mixer::Attention(a) = &l.mixer {
                qd = qd.max(a.n_head * a.head_dim);
                kd = kd.max(a.n_head_kv * a.head_dim);
                nh = nh.max(a.n_head);
            }
        }
        let big = model.max_ffn().max(3 * d).max(qd);
        let m = |a: usize, b: usize| a.saturating_mul(b);
        let sizes = [m(chunk, d), m(chunk, qd), m(chunk, kd), m(chunk, nh), m(chunk, big), model.n_vocab];
        let total = [m(3, sizes[0]), m(2, sizes[1]), m(2, sizes[2]), sizes[3], m(2, sizes[4]), sizes[5]]
            .into_iter()
            .fold(0usize, |a, b| a.saturating_add(b));
        (sizes, total)
    }

    pub fn new(model: Arc<Model>, backend: Arc<dyn Backend>, cfg: SessionConfig) -> Result<Session> {
        if cfg.ctx == 0 || cfg.chunk == 0 {
            return Err(Error::InvalidArg("context and chunk size must be positive".into()));
        }
        // Refuse sizes that can't fit in RAM up front, instead of failing inside an allocation.
        let need = model.weight_bytes().saturating_add(Self::estimate_bytes(&model, &cfg));
        let limit = crate::backend::pool::physical_memory().unwrap_or(isize::MAX as usize);
        if need > limit {
            return Err(Error::OutOfMemory { need_mb: need >> 20, limit_mb: limit >> 20 });
        }
        let ([xd, qd, kd, gd, bd, vd], _) = Self::scratch_sizes(&model, cfg.chunk);
        let s = Scratch {
            x: vec![0.0; xd],
            h: vec![0.0; xd],
            q: vec![0.0; qd],
            k: vec![0.0; kd],
            v: vec![0.0; kd],
            att: vec![0.0; qd],
            gate: vec![0.0; gd],
            big1: vec![0.0; bd],
            big2: vec![0.0; bd],
            out: vec![0.0; xd],
            out2: if model.is_moe() { vec![0.0; xd] } else { Vec::new() },
            sgate: if model.is_moe() { vec![0.0; cfg.chunk] } else { Vec::new() },
            logits: vec![0.0; vd],
        };
        let state = State::new(&model, cfg.ctx, cfg.chunk);
        Ok(Session { model, backend, state, cfg, s, pos: 0, tokens: Vec::new(), last_call: 0, verify_logits: Vec::new() })
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn ctx(&self) -> usize {
        self.cfg.ctx
    }

    /// Most tokens one `verify` call takes.
    pub fn max_verify(&self) -> usize {
        REWIND_MAX.min(self.cfg.chunk)
    }

    /// Feed a short run of tokens (a sampled token plus a speculative draft) and
    /// keep the logits after each of them; read them with `verify_row`. The call
    /// can then be partly undone with `rewind`.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<()> {
        let n = tokens.len();
        if n == 0 || n > self.max_verify() {
            return Err(Error::InvalidArg(format!("verify takes 1..={} tokens, got {n}", self.max_verify())));
        }
        if self.pos + n > self.cfg.ctx {
            return Err(Error::ContextFull { ctx: self.cfg.ctx });
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.model.n_vocab) {
            return Err(Error::InvalidArg(format!("token id {bad} is outside the vocabulary")));
        }
        let v = self.model.n_vocab;
        let mut buf = std::mem::take(&mut self.verify_logits);
        if buf.len() < n * v {
            buf.resize(self.max_verify() * v, 0.0);
        }
        let r = self.forward_chunk(tokens, false, Some(&mut buf[..n * v]));
        let finite = buf[..n * v].iter().all(|x| x.is_finite());
        self.verify_logits = buf;
        match r {
            Err(e) => {
                self.reset();
                Err(e)
            }
            Ok(()) if !finite => {
                self.reset();
                Err(Error::Numerics("model produced non-finite logits".into()))
            }
            Ok(()) => Ok(()),
        }
    }

    /// Logits after the `i`-th token of the last `verify` call.
    pub fn verify_row(&self, i: usize) -> &[f32] {
        let v = self.model.n_vocab;
        &self.verify_logits[i * v..(i + 1) * v]
    }

    /// Drop the last `n` tokens. They must all come from the most recent forward
    /// call, and that call must have been short (at most `max_verify` tokens).
    pub fn rewind(&mut self, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if n > self.last_call {
            return Err(Error::InvalidArg(format!("can only rewind within the last call ({} tokens)", self.last_call)));
        }
        let keep = self.last_call - n;
        if !self.state.rewind(keep, self.last_call) {
            return Err(Error::InvalidArg("the last call was too long to rewind".into()));
        }
        self.pos -= n;
        self.tokens.truncate(self.pos);
        self.last_call = 0;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.last_call = 0;
        self.pos = 0;
        self.tokens.clear();
        self.state.reset();
    }

    /// Feed tokens; returns logits for the last one.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty() {
            return Err(Error::InvalidArg("no tokens to process".into()));
        }
        if self.pos + tokens.len() > self.cfg.ctx {
            return Err(Error::ContextFull { ctx: self.cfg.ctx });
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.model.n_vocab) {
            return Err(Error::InvalidArg(format!("token id {bad} is outside the vocabulary")));
        }
        let chunk = self.cfg.chunk;
        let n_chunks = tokens.len().div_ceil(chunk);
        for (i, c) in tokens.chunks(chunk).enumerate() {
            if let Err(e) = self.forward_chunk(c, i + 1 == n_chunks, None) {
                // A failed forward leaves caches half-written: never continue from it.
                self.reset();
                return Err(e);
            }
        }
        Ok(&self.s.logits)
    }

    /// Feed tokens and return the logits after every one of them (`[n][n_vocab]`).
    /// For evaluation (perplexity, reference comparisons); slower and memory-hungry.
    pub fn feed_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::InvalidArg("no tokens to process".into()));
        }
        if self.pos + tokens.len() > self.cfg.ctx {
            return Err(Error::ContextFull { ctx: self.cfg.ctx });
        }
        let v = self.model.n_vocab;
        let mut all = vec![0f32; tokens.len() * v];
        let mut done = 0;
        for c in tokens.chunks(self.cfg.chunk) {
            let dst = &mut all[done * v..(done + c.len()) * v];
            if let Err(e) = self.forward_chunk(c, false, Some(dst)) {
                self.reset();
                return Err(e);
            }
            done += c.len();
        }
        Ok(all)
    }

    fn forward_chunk(&mut self, tokens: &[u32], want_logits: bool, all_logits: Option<&mut [f32]>) -> Result<()> {
        let n = tokens.len();
        let m = &*self.model;
        let b = &*self.backend;
        let d = m.n_embd;
        let eps = m.norm_eps;
        let pos0 = self.pos;
        let s = &mut self.s;

        b.embed(&m.tok_embd, tokens, &mut s.x[..n * d]);

        for (li, (layer, st)) in m.layers.iter().zip(self.state.layers.iter_mut()).enumerate() {
            b.rmsnorm(&s.x[..n * d], &layer.norm, eps, d, &mut s.h[..n * d]);
            let h = &s.h[..n * d];
            match (&layer.mixer, st) {
                (Mixer::Attention(a), LayerState::Kv(kv)) => {
                    let (qd, kd) = (a.n_head * a.head_dim, a.n_head_kv * a.head_dim);
                    let (q, k, v) = (&mut s.q[..n * qd], &mut s.k[..n * kd], &mut s.v[..n * kd]);
                    let gl = &mut s.gate[..n * a.n_head];
                    match &a.gate {
                        Some(g) => b.matmul_multi(&[&a.wq, &a.wk, &a.wv, g], h, n, &mut [&mut *q, &mut *k, &mut *v, &mut *gl]),
                        None => b.matmul_multi(&[&a.wq, &a.wk, &a.wv], h, n, &mut [&mut *q, &mut *k, &mut *v]),
                    }
                    if let Some(bias) = &a.bq {
                        b.add_bias(q, bias);
                    }
                    if let Some(bias) = &a.bk {
                        b.add_bias(k, bias);
                    }
                    if let Some(bias) = &a.bv {
                        b.add_bias(v, bias);
                    }
                    if let Some(w) = &a.q_norm {
                        b.rmsnorm_inplace(q, w, eps, a.head_dim);
                    }
                    if let Some(w) = &a.k_norm {
                        b.rmsnorm_inplace(k, w, eps, a.head_dim);
                    }
                    b.rope(q, n, a.n_head, a.head_dim, pos0, &a.rope);
                    b.rope(k, n, a.n_head_kv, a.head_dim, pos0, &a.rope);
                    b.store_kv(kv, k, v, n, pos0);
                    let att = &mut s.att[..n * qd];
                    b.attention(a, kv, q, n, pos0, att);
                    if a.gate.is_some() {
                        b.head_gate(att, &s.gate[..n * a.n_head], n, a.n_head, a.head_dim);
                    }
                    b.matmul(&a.wo, att, n, &mut s.out[..n * d]);
                }
                (Mixer::ShortConv(c), LayerState::Conv(cs)) => {
                    let bcx = &mut s.big1[..n * 3 * d];
                    b.matmul(&c.in_proj, h, n, bcx);
                    let y = &mut s.big2[..n * d];
                    b.short_conv(bcx, cs, &c.kernel, c.kernel_len, d, n, y);
                    b.matmul(&c.out_proj, y, n, &mut s.out[..n * d]);
                }
                _ => return Err(Error::Model(format!("layer {li}: state does not match layer type"))),
            }
            if let Some(w) = &layer.post_mixer_norm {
                b.rmsnorm_inplace(&mut s.out[..n * d], w, eps, d);
            }
            b.add(&mut s.x[..n * d], &s.out[..n * d]);

            // Feed-forward
            b.rmsnorm(&s.x[..n * d], &layer.ffn_norm, eps, d, &mut s.h[..n * d]);
            match &layer.ffn {
                FeedForward::Dense(f) => {
                    let ff = f.up.rows;
                    let (g, u) = (&mut s.big1[..n * ff], &mut s.big2[..n * ff]);
                    b.matmul_multi(&[&f.gate, &f.up], &s.h[..n * d], n, &mut [&mut *g, &mut *u]);
                    b.swiglu(g, u);
                    b.matmul(&f.down, g, n, &mut s.out[..n * d]);
                }
                FeedForward::Moe(moe) => {
                    b.moe_ffn(moe, &s.h[..n * d], n, &mut s.out[..n * d]);
                    if let Some(sh) = &moe.shared {
                        let ff = sh.ffn.up.rows;
                        let (g, u, sg) = (&mut s.big1[..n * ff], &mut s.big2[..n * ff], &mut s.sgate[..n]);
                        match &sh.gate {
                            Some(gw) => b.matmul_multi(&[&sh.ffn.gate, &sh.ffn.up, gw], &s.h[..n * d], n, &mut [&mut *g, &mut *u, &mut *sg]),
                            None => b.matmul_multi(&[&sh.ffn.gate, &sh.ffn.up], &s.h[..n * d], n, &mut [&mut *g, &mut *u]),
                        }
                        b.swiglu(g, u);
                        let so = &mut s.out2[..n * d];
                        b.matmul(&sh.ffn.down, g, n, so);
                        if sh.gate.is_some() {
                            b.head_gate(so, sg, n, 1, d);
                        }
                        b.add(&mut s.out[..n * d], so);
                    }
                }
            }
            if let Some(w) = &layer.post_ffn_norm {
                b.rmsnorm_inplace(&mut s.out[..n * d], w, eps, d);
            }
            b.add(&mut s.x[..n * d], &s.out[..n * d]);

            if self.cfg.check_numerics {
                if let Some(i) = s.x[..n * d].iter().position(|v| !v.is_finite()) {
                    return Err(Error::Numerics(format!(
                        "non-finite activation after layer {li} (token {} of chunk, value {})",
                        i / d,
                        s.x[i]
                    )));
                }
            }
        }

        if let Some(dst) = all_logits {
            b.rmsnorm_inplace(&mut s.x[..n * d], &m.output_norm, eps, d);
            b.matmul(&m.output, &s.x[..n * d], n, dst);
        } else if want_logits {
            let last = &s.x[(n - 1) * d..n * d];
            b.rmsnorm(last, &m.output_norm, eps, d, &mut s.h[..d]);
            b.matmul(&m.output, &s.h[..d], 1, &mut s.logits);
            if s.logits.iter().any(|v| !v.is_finite()) {
                return Err(Error::Numerics("model produced non-finite logits".into()));
            }
        }

        self.pos += n;
        self.tokens.extend_from_slice(tokens);
        self.last_call = n;
        Ok(())
    }
}
