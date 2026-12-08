//! Token sampling: greedy, temperature, top-k, top-p, min-p and repetition
//! penalty, with a seeded RNG for reproducible runs.

#[derive(Clone, Debug)]
pub struct SamplerConfig {
    /// 0 = greedy.
    pub temperature: f32,
    /// 0 = disabled.
    pub top_k: usize,
    /// 1.0 = disabled.
    pub top_p: f32,
    /// 0.0 = disabled.
    pub min_p: f32,
    /// 1.0 = disabled.
    pub repeat_penalty: f32,
    /// How many recent tokens the repetition penalty looks at.
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        SamplerConfig {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 0x5eed,
        }
    }
}

pub struct Sampler {
    pub cfg: SamplerConfig,
    rng: u64,
    cand: Vec<(f32, u32)>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Sampler {
        let rng = cfg.seed ^ 0x9E37_79B9_7F4A_7C15;
        Sampler { cfg, rng, cand: Vec::new() }
    }

    fn next_f32(&mut self) -> f32 {
        // splitmix64
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Pick the next token. `logits` is modified (penalties applied in place).
    /// `n_valid` limits sampling to real vocabulary entries (models pad the output).
    pub fn sample(&mut self, logits: &mut [f32], n_valid: usize, recent: &[u32]) -> u32 {
        let nv = n_valid.min(logits.len());
        let logits = &mut logits[..nv];
        let c = &self.cfg;
        if c.repeat_penalty != 1.0 && c.repeat_last_n > 0 {
            let start = recent.len().saturating_sub(c.repeat_last_n);
            let mut seen = std::collections::HashSet::new();
            for &t in &recent[start..] {
                if (t as usize) < logits.len() && seen.insert(t) {
                    let l = &mut logits[t as usize];
                    *l = if *l > 0.0 { *l / c.repeat_penalty } else { *l * c.repeat_penalty };
                }
            }
        }

        if c.temperature <= 0.0 {
            return argmax(logits);
        }

        // Candidates: top-k (or everything), sorted by logit.
        self.cand.clear();
        self.cand.extend(logits.iter().enumerate().filter(|(_, l)| l.is_finite()).map(|(i, &l)| (l, i as u32)));
        if self.cand.is_empty() {
            return 0;
        }
        let k = if c.top_k == 0 { self.cand.len() } else { c.top_k.min(self.cand.len()) };
        if k < self.cand.len() {
            self.cand.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
            self.cand.truncate(k);
        }
        self.cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        // Softmax with temperature.
        let maxl = self.cand[0].0;
        let mut sum = 0f32;
        for p in self.cand.iter_mut() {
            p.0 = ((p.0 - maxl) / c.temperature).exp();
            sum += p.0;
        }
        for p in self.cand.iter_mut() {
            p.0 /= sum;
        }

        // min-p: drop tokens far less likely than the best one.
        if c.min_p > 0.0 {
            let thresh = self.cand[0].0 * c.min_p;
            let keep = self.cand.iter().take_while(|p| p.0 >= thresh).count().max(1);
            self.cand.truncate(keep);
        }
        // top-p: smallest prefix with cumulative probability >= top_p.
        if c.top_p < 1.0 {
            let mut cum = 0f32;
            let mut keep = self.cand.len();
            for (i, p) in self.cand.iter().enumerate() {
                cum += p.0;
                if cum >= c.top_p {
                    keep = i + 1;
                    break;
                }
            }
            self.cand.truncate(keep.max(1));
        }

        let total: f32 = self.cand.iter().map(|p| p.0).sum();
        let mut r = self.next_f32() * total;
        for p in &self.cand {
            r -= p.0;
            if r <= 0.0 {
                return p.1;
            }
        }
        self.cand.last().map(|p| p.1).unwrap_or(0)
    }
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_max() {
        let mut s = Sampler::new(SamplerConfig { temperature: 0.0, ..Default::default() });
        let mut l = vec![0.1, 3.0, -1.0, 2.9];
        assert_eq!(s.sample(&mut l, 4, &[]), 1);
    }

    #[test]
    fn repetition_penalty_changes_greedy_choice() {
        let mut s = Sampler::new(SamplerConfig { temperature: 0.0, repeat_penalty: 1.5, ..Default::default() });
        let mut l = vec![0.1, 3.0, -1.0, 2.9];
        assert_eq!(s.sample(&mut l, 4, &[1]), 3);
    }

    #[test]
    fn seeded_sampling_is_reproducible_and_valid() {
        let cfg = SamplerConfig { temperature: 1.0, top_k: 3, seed: 42, ..Default::default() };
        let mut a = Sampler::new(cfg.clone());
        let mut b = Sampler::new(cfg);
        for _ in 0..100 {
            let mut la = vec![1.0, 2.0, 3.0, 0.5, f32::NEG_INFINITY];
            let mut lb = la.clone();
            let (ta, tb) = (a.sample(&mut la, 5, &[]), b.sample(&mut lb, 5, &[]));
            assert_eq!(ta, tb);
            assert!(ta <= 3 && ta != 4);
        }
    }
}
