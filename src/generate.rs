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
    /// Speculative tokens proposed and accepted (0 when drafting is off).
    pub drafted: usize,
    pub accepted: usize,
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
        let spec = if self.drafted > 0 {
            format!(
                " · draft {}/{} accepted ({:.0}%)",
                self.accepted,
                self.drafted,
                100.0 * self.accepted as f64 / self.drafted as f64
            )
        } else {
            String::new()
        };
        format!(
            "prompt {} tok in {:.0} ms ({:.1} tok/s) · generated {} tok ({:.1} tok/s) · TTFT {:.0} ms{} · stopped: {}",
            self.prompt_tokens,
            self.prefill.as_secs_f64() * 1e3,
            self.prefill_tps(),
            self.gen_tokens,
            self.decode_tps(),
            self.prefill.as_secs_f64() * 1e3,
            spec,
            self.stop
        )
    }
}

pub struct GenerateParams<'a> {
    pub max_tokens: usize,
    pub stop_tokens: &'a [u32],
    pub cancel: Option<&'a AtomicBool>,
    /// Most prompt-lookup draft tokens to verify per step (0 = off).
    pub draft: usize,
}

/// Feed `prompt` and generate until a stop condition. `on_text` receives text
/// as it is produced and the token id it came from.
///
/// With `p.draft > 0`, each step drafts tokens by prompt lookup and checks them
/// in one forward pass. The check samples every position with the regular
/// sampler, in order, and keeps a draft token only when the sample equals it.
/// For a deterministic draft this is exact speculative sampling: every emitted
/// token is drawn from the same distribution, with the same random number, as
/// without drafting. (Accepting a draft token `d` with probability p(d) and
/// otherwise sampling from p restricted to tokens other than `d` gives p(d) for
/// `d` and (1 - p(d)) p(x) / (1 - p(d)) = p(x) for every other x.) Greedy output
/// is the same text; seeded sampling is the same up to floating-point
/// differences between batched and single-token forward passes.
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
    // A token already sampled (from a verification pass) but not yet emitted.
    let mut carry: Option<u32> = None;
    let mut draft = Vec::new();
    let mut batch = Vec::new();
    let (mut drafted, mut accepted) = (0usize, 0usize);
    // Draft length adapts: halve after a draft that is rejected outright,
    // double after one accepted in full.
    let mut cap = p.draft.min(sess.max_verify().saturating_sub(1));

    let stop = 'decode: loop {
        if cancelled() {
            break StopReason::Cancelled;
        }
        if n_gen >= p.max_tokens {
            break StopReason::MaxTokens;
        }
        let next = match carry.take() {
            Some(t) => t,
            None => sampler.sample(&mut logits, n_valid, &sess.tokens),
        };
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

        // Each accepted draft token is emitted, so stay inside the token budget,
        // the context and what one verify call takes.
        let room = (sess.ctx() - sess.pos() - 1).min(p.max_tokens - n_gen).min(cap);
        crate::lookup::draft(&sess.tokens, next, room, &mut draft);
        if draft.is_empty() {
            match sess.feed(&[next]) {
                Ok(l) => logits.copy_from_slice(l),
                Err(Error::ContextFull { .. }) => break StopReason::ContextFull,
                Err(e) => return Err(e),
            }
            continue;
        }

        let len = draft.len();
        drafted += len;
        batch.clear();
        batch.push(next);
        batch.extend_from_slice(&draft);
        let base = sess.pos();
        match sess.verify(&batch) {
            Ok(()) => {}
            Err(Error::ContextFull { .. }) => break StopReason::ContextFull,
            Err(e) => return Err(e),
        }
        // Row i holds the logits after batch[..=i]; draft[i] is batch[i + 1].
        let mut i = 0;
        loop {
            logits.copy_from_slice(sess.verify_row(i));
            let t = sampler.sample(&mut logits, n_valid, &sess.tokens[..base + i + 1]);
            if i == len || t != draft[i] {
                // Mismatch, or every draft token accepted: `t` comes next. Keep
                // batch[..=i] in the context, exactly as plain decoding would.
                carry = Some(t);
                sess.rewind(len - i)?;
                cap = if i == 0 { (cap / 2).max(1) } else if i == len { (cap * 2).min(p.draft).min(sess.max_verify() - 1) } else { cap };
                break;
            }
            accepted += 1;
            n_gen += 1;
            if p.stop_tokens.contains(&t) {
                sess.rewind(len - i)?;
                break 'decode StopReason::StopToken;
            }
            let text = dec.push(tok, t);
            if !text.is_empty() {
                on_text(&text, t);
            }
            i += 1;
            if n_gen >= p.max_tokens {
                // Plain decoding feeds the last token before noticing the budget.
                sess.rewind(len - i)?;
                break 'decode StopReason::MaxTokens;
            }
            if cancelled() {
                sess.rewind(len - i)?;
                break 'decode StopReason::Cancelled;
            }
        }
    };
    let rest = dec.flush();
    if !rest.is_empty() {
        on_text(&rest, 0);
    }
    Ok(GenStats {
        prompt_tokens: prompt.len(),
        gen_tokens: n_gen,
        prefill,
        decode: t1.elapsed(),
        stop,
        drafted,
        accepted,
    })
}
