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

pub struct ConvState {
    /// The last `kernel_len - 1` inputs, oldest first: [(kernel_len - 1) * n_embd].
    pub prev: Vec<f32>,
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
                Mixer::ShortConv(c) => {
                    LayerState::Conv(ConvState { prev: vec![0.0; (c.kernel_len - 1) * model.n_embd] })
                }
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
                Mixer::ShortConv(c) => c.kernel_len.saturating_sub(1).saturating_mul(model.n_embd * 4),
            })
            .fold(0usize, |a, b| a.saturating_add(b))
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            match l {
                // KV slots are always written before they are read, so only conv state needs zeroing.
                LayerState::Kv(_) => {}
                LayerState::Conv(c) => c.prev.fill(0.0),
            }
        }
    }
}
