//! The generation loop shared by the CLI commands (and a future server).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::engine::Session;
use crate::error::{Error, Result};
use crate::sampler::Sampler;
use crate::tokenizer::{StreamDecoder, Tokenizer};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    StopToken,
    MaxTokens,
    ContextFull,
    Cancelled,
}

impl std::fmt::Display for StopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            StopReason::StopToken => "end of turn",
            StopReason::MaxTokens => "max tokens reached",
            StopReason::ContextFull => "max context reached",
            StopReason::Cancelled => "cancelled",
        })
    }
}

#[derive(Clone, Debug)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub gen_tokens: usize,
    pub prefill: Duration,
    pub decode: Duration,
    pub stop: StopReason,
}

impl GenStats {
    pub fn prefill_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.prefill.as_secs_f64().max(1e-9)
    }
    /// Decode speed, excluding the first generated token (which comes from prefill).
    pub fn decode_tps(&self) -> f64 {
        (self.gen_tokens.saturating_sub(1)) as f64 / self.decode.as_secs_f64().max(1e-9)
    }
    pub fn summary(&self) -> String {
        format!(
            "prompt {} tok in {:.0} ms ({:.1} tok/s) · generated {} tok ({:.1} tok/s) · TTFT {:.0} ms · stopped: {}",
            self.prompt_tokens,
            self.prefill.as_secs_f64() * 1e3,
            self.prefill_tps(),
            self.gen_tokens,
            self.decode_tps(),
            self.prefill.as_secs_f64() * 1e3,
            self.stop
        )
    }
}

pub struct GenerateParams<'a> {
    pub max_tokens: usize,
    pub stop_tokens: &'a [u32],
    pub cancel: Option<&'a AtomicBool>,
}

/// Feed `prompt` and generate until a stop condition. `on_text` receives text
/// as it is produced and the token id it came from.
pub fn generate(
    sess: &mut Session,
    tok: &Tokenizer,
    sampler: &mut Sampler,
    prompt: &[u32],
    p: &GenerateParams,
    on_text: &mut dyn FnMut(&str, u32),
) -> Result<GenStats> {
    let n_valid = tok.vocab_size().min(sess.model.n_vocab);
    let t0 = Instant::now();
    let mut logits = match sess.feed(prompt) {
        Ok(l) => l.to_vec(),
        Err(e) => return Err(e),
    };
    let prefill = t0.elapsed();
    let t1 = Instant::now();
    let mut dec = StreamDecoder::default();
    let mut n_gen = 0usize;
    let cancelled = || p.cancel.is_some_and(|c| c.load(Ordering::Relaxed));

    let stop = loop {
        if cancelled() {
            break StopReason::Cancelled;
        }
        if n_gen >= p.max_tokens {
            break StopReason::MaxTokens;
        }
        let next = sampler.sample(&mut logits, n_valid, &sess.tokens);
        n_gen += 1;
        if p.stop_tokens.contains(&next) {
            break StopReason::StopToken;
        }
        let text = dec.push(tok, next);
        if !text.is_empty() {
            on_text(&text, next);
        }
        if sess.pos() >= sess.ctx() {
            break StopReason::ContextFull;
        }
        match sess.feed(&[next]) {
            Ok(l) => logits.copy_from_slice(l),
            Err(Error::ContextFull { .. }) => break StopReason::ContextFull,
            Err(e) => return Err(e),
        }
    };
    let rest = dec.flush();
    if !rest.is_empty() {
        on_text(&rest, 0);
    }
    Ok(GenStats { prompt_tokens: prompt.len(), gen_tokens: n_gen, prefill, decode: t1.elapsed(), stop })
}
