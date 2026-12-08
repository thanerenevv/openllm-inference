//! Prompt-lookup drafting for speculative decoding.
//!
//! Generated text often repeats spans already in the context: code being
//! edited, quoted passages, names, summaries, structured output. Prompt lookup
//! decoding (Saxena, 2023; llama.cpp's `lookup` / `ngram-simple` drafts) uses
//! the context itself as the draft model: find the most recent earlier
//! occurrence of the last few tokens and propose the tokens that followed it.
//! The model then checks the whole draft in one forward pass.
//!
//! Drafting costs microseconds and needs no second model or extra memory.
//! Checking k draft tokens reads each weight once for all k+1 positions, so on
//! bandwidth-bound decode it costs little more than one token. The verifier in
//! `generate` keeps the output distribution exactly unchanged (see there).

/// Longest and shortest n-gram to match, longest first.
pub const MAX_NGRAM: usize = 4;
pub const MIN_NGRAM: usize = 2;

/// Propose up to `max_len` tokens continuing `history ++ [last]`, by matching
/// its final n-gram (n from `MAX_NGRAM` down to `MIN_NGRAM`) against earlier
/// positions, most recent first. Leaves `out` empty when nothing matches.
pub fn draft(history: &[u32], last: u32, max_len: usize, out: &mut Vec<u32>) {
    out.clear();
    if max_len == 0 {
        return;
    }
    let len = history.len() + 1;
    let at = |i: usize| if i < history.len() { history[i] } else { last };
    for n in (MIN_NGRAM..=MAX_NGRAM).rev() {
        if len <= n {
            continue;
        }
        let key = len - n;
        // Candidate starts i < key, newest first; the match must leave at least
        // one token after it.
        'scan: for i in (0..key).rev() {
            for j in 0..n {
                if at(i + j) != at(key + j) {
                    continue 'scan;
                }
            }
            let from = i + n;
            let to = (from + max_len).min(len);
            out.extend((from..to).map(at));
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continues_the_most_recent_match() {
        let mut out = Vec::new();
        // ... 1 2 3 9 ... 1 2 3 7 8 ... then "2 3" again: newest match gives 7 8.
        let h = [5, 1, 2, 3, 9, 4, 1, 2, 3, 7, 8, 6, 2];
        draft(&h, 3, 4, &mut out);
        assert_eq!(out, vec![7, 8, 6, 2]);
        draft(&h, 3, 1, &mut out);
        assert_eq!(out, vec![7]);
    }

    #[test]
    fn longer_ngrams_win_and_no_match_is_empty() {
        let mut out = Vec::new();
        // "1 2 3" matches at the start (-> 4); "2 3" alone would match later (-> 8).
        draft(&[1, 2, 3, 4, 0, 2, 3, 8, 0, 1, 2], 3, 2, &mut out);
        assert_eq!(out, vec![4, 0]);
        draft(&[1, 2, 3], 4, 3, &mut out);
        assert!(out.is_empty());
        draft(&[], 4, 3, &mut out);
        assert!(out.is_empty());
    }
}
