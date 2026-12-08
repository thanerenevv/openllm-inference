//! Per-session inference state: KV caches for attention layers (full or ring
//! buffer for sliding windows) and the rolling input window of short-conv layers.

use half::f16;

use crate::model::{Mixer, Model};

pub struct KvLayer {
    /// [capacity][n_head_kv * head_dim]
    pub k: Vec<f16>,
    pub v: Vec<f16>,
    /// Number of slots; positions map to slot `pos % capacity`.
    pub capacity: usize,
    pub row: usize,
}

impl KvLayer {
    #[inline]
    pub fn slot(&self, pos: usize) -> usize {
        pos % self.capacity
    }
}

/// Short forward calls (decode, speculative verification) of at most this many
/// tokens can be rewound.
pub const REWIND_MAX: usize = 16;

pub struct ConvState {
    /// The last `kernel_len - 1` inputs, oldest first: [(kernel_len - 1) * n_embd].
    pub prev: Vec<f32>,
    /// The full input window of the most recent call (`prev` before it, then the
    /// new inputs), kept for calls of up to `REWIND_MAX` tokens so the state can
    /// be moved back to any point inside that call.
    last: Vec<f32>,
    /// Tokens in the recorded call; 0 when the last call wasn't recorded.
    last_n: usize,
    d: usize,
}

impl ConvState {
    fn new(hist: usize, d: usize) -> ConvState {
        ConvState { prev: vec![0.0; hist * d], last: vec![0.0; (hist + REWIND_MAX) * d], last_n: 0, d }
    }

    fn bytes(hist: usize, d: usize) -> usize {
        (2 * hist + REWIND_MAX).saturating_mul(d).saturating_mul(4)
    }

    /// Backends call this with the window of a call (`[hist + n_tok][d]`: the
    /// previous state followed by the new inputs) before updating `prev`.
    pub fn record(&mut self, window: &[f32], n_tok: usize) {
        if n_tok <= REWIND_MAX && window.len() <= self.last.len() {
            self.last[..window.len()].copy_from_slice(window);
            self.last_n = n_tok;
        } else {
            self.last_n = 0;
        }
    }

    /// Set the state to what it was after the first `keep` of the `n_last`
    /// tokens of the last call. False if that call wasn't recorded.
    fn rewind_to(&mut self, keep: usize, n_last: usize) -> bool {
        if self.last_n != n_last || keep > n_last {
            return false;
        }
        let h = self.prev.len();
        self.prev.copy_from_slice(&self.last[keep * self.d..keep * self.d + h]);
        self.last_n = 0;
        true
    }
}

pub enum LayerState {
    Kv(KvLayer),
    Conv(ConvState),
}

pub struct State {
    pub layers: Vec<LayerState>,
}

impl State {
    /// `ctx` is the maximum sequence length; `max_chunk` the largest number of
    /// tokens processed in one forward call (sliding rings need that much slack).
    pub fn new(model: &Model, ctx: usize, max_chunk: usize) -> State {
        let layers = model
            .layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Attention(a) => {
                    let capacity = match a.window {
                        Some(w) => (w + max_chunk).min(ctx),
                        None => ctx,
                    };
                    let row = a.n_head_kv * a.head_dim;
                    LayerState::Kv(KvLayer {
                        k: vec![f16::ZERO; capacity * row],
                        v: vec![f16::ZERO; capacity * row],
                        capacity,
                        row,
                    })
                }
                Mixer::ShortConv(c) => LayerState::Conv(ConvState::new(c.kernel_len - 1, model.n_embd)),
            })
            .collect();
        State { layers }
    }

    /// Bytes this state would need, without allocating it.
    pub fn bytes_for(model: &Model, ctx: usize, max_chunk: usize) -> usize {
        model
            .layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Attention(a) => {
                    let cap = a.window.map(|w| w.saturating_add(max_chunk).min(ctx)).unwrap_or(ctx);
                    cap.saturating_mul(a.n_head_kv * a.head_dim).saturating_mul(4)
                }
                Mixer::ShortConv(c) => ConvState::bytes(c.kernel_len.saturating_sub(1), model.n_embd),
            })
            .fold(0usize, |a, b| a.saturating_add(b))
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            match l {
                // KV slots are always written before they are read, so only conv state needs zeroing.
                LayerState::Kv(_) => {}
                LayerState::Conv(c) => {
                    c.prev.fill(0.0);
                    c.last_n = 0;
                }
            }
        }
    }

    /// Undo the tail of the last forward call of `n_last` tokens, keeping its
    /// first `keep`. Attention caches need nothing: slots past the kept position
    /// are rewritten before they're read. Short-conv windows are restored from
    /// the call's record. False if some layer can't rewind (call too long).
    pub fn rewind(&mut self, keep: usize, n_last: usize) -> bool {
        let mut ok = true;
        for l in &mut self.layers {
            if let LayerState::Conv(c) = l {
                ok &= c.rewind_to(keep, n_last);
            }
        }
        ok
    }
}
