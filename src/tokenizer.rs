//! Byte-level BPE tokenizer built from GGUF metadata (`tokenizer.ggml.*`),
//! plus a streaming detokenizer that never splits UTF-8 characters.

use std::collections::HashMap;

use fancy_regex::Regex;

use crate::error::{Error, Result};
use crate::gguf::GgufFile;

const TOKEN_TYPE_CONTROL: i64 = 3;
const TOKEN_TYPE_USER_DEFINED: i64 = 4;

/// Pre-tokenizer split patterns, keyed by `tokenizer.ggml.pre`.
/// Adding a model with a new pattern means adding a line here.
fn pre_pattern(pre: &str) -> Option<(&'static str, bool)> {
    // (regex, ignore_merges)
    const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
    Some(match pre {
        "lfm2" | "llama-bpe" | "llama3" | "smaug-bpe" => (LLAMA3, true),
        "qwen2" | "qwen35" => (QWEN2, false),
        "gpt-2" | "gpt2" | "default" => (GPT2, false),
        _ => return None,
    })
}

/// GPT-2's reversible byte <-> printable-char mapping.
fn byte_to_char_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        table[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
    }
    table
}

pub struct Tokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    /// (left, right) -> (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special tokens matched verbatim in input text, longest first.
    specials: Vec<(String, u32)>,
    is_special: Vec<bool>,
    split: Regex,
    ignore_merges: bool,
    byte_char: [char; 256],
    char_byte: HashMap<char, u8>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub eot: Option<u32>,
    pub add_bos: bool,
    pub chat_template: Option<String>,
}

impl Tokenizer {
    pub fn from_gguf(f: &GgufFile) -> Result<Tokenizer> {
        let model = f.req_str("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(Error::Tokenizer(format!(
                "tokenizer type '{model}' is not supported yet (only byte-level BPE, 'gpt2')"
            )));
        }
        let pre = f.get_str("tokenizer.ggml.pre").unwrap_or("default");
        let (pattern, ignore_merges) =
            pre_pattern(pre).ok_or_else(|| Error::Tokenizer(format!("unknown pre-tokenizer '{pre}'")))?;
        let split = Regex::new(pattern).map_err(|e| Error::Tokenizer(e.to_string()))?;

        let tokens: Vec<String> = f
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::MissingKey("tokenizer.ggml.tokens".into()))?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let n = tokens.len();
        let types: Vec<i64> = f
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|v| v.as_i64().unwrap_or(1)).collect())
            .unwrap_or_else(|| vec![1; n]);
        if types.len() != n {
            return Err(Error::Tokenizer("token_type length differs from token count".into()));
        }

        let mut token_to_id = HashMap::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.entry(t.clone()).or_insert(i as u32);
        }

        let mut merges = HashMap::new();
        if let Some(arr) = f.get("tokenizer.ggml.merges").and_then(|v| v.as_array()) {
            for (rank, m) in arr.iter().enumerate() {
                let Some(m) = m.as_str() else { continue };
                let Some((a, b)) = m.split_once(' ') else { continue };
                let (Some(&ia), Some(&ib)) = (token_to_id.get(a), token_to_id.get(b)) else { continue };
                let Some(&im) = token_to_id.get(&format!("{a}{b}")) else { continue };
                merges.entry((ia, ib)).or_insert((rank as u32, im));
            }
        }

        let mut is_special = vec![false; n];
        let mut specials = Vec::new();
        for (i, &ty) in types.iter().enumerate() {
            if ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED {
                is_special[i] = true;
                if !tokens[i].is_empty() {
                    specials.push((tokens[i].clone(), i as u32));
                }
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let byte_char = byte_to_char_table();
        let char_byte = byte_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let id = |k: &str| f.get_u64(k).map(|v| v as u32).filter(|&v| (v as usize) < n);

        Ok(Tokenizer {
            tokens,
            token_to_id,
            merges,
            specials,
            is_special,
            split,
            ignore_merges,
            byte_char,
            char_byte,
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            eot: id("tokenizer.ggml.eot_token_id"),
            // When the file doesn't say, follow llama.cpp/HF defaults: Llama 3 adds BOS.
            add_bos: f
                .get("tokenizer.ggml.add_bos_token")
                .and_then(|v| v.as_bool())
                .unwrap_or(matches!(pre, "llama-bpe" | "llama3")),
            chat_template: f.get_str("tokenizer.chat_template").map(|s| s.to_string()),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.token_to_id.get(s).copied()
    }

    pub fn token_str(&self, id: u32) -> &str {
        self.tokens.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    /// Tokens that end generation.
    pub fn stop_tokens(&self) -> Vec<u32> {
        let mut v: Vec<u32> = [self.eos, self.eot].into_iter().flatten().collect();
        for s in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"] {
            if let Some(id) = self.token_id(s) {
                if self.is_special(id) && !v.contains(&id) {
                    v.push(id);
                }
            }
        }
        v
    }

    /// Encode a raw prompt: adds the BOS token when the model expects one, and
    /// turns special-token strings in the text into their ids.
    pub fn encode_prompt(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        if self.add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        out.extend(self.encode(text, true)?);
        Ok(out)
    }

    /// Encode text as-is (no BOS; chat templates insert their own). With
    /// `parse_special`, special-token strings (e.g. "<|im_start|>") become their ids.
    pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let next = if parse_special { self.find_special(rest) } else { None };
            match next {
                Some((at, len, id)) => {
                    self.encode_plain(&rest[..at], &mut out)?;
                    out.push(id);
                    rest = &rest[at + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out)?;
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Earliest special token in `s` (longest wins at equal position).
    fn find_special(&self, s: &str) -> Option<(usize, usize, u32)> {
        let mut best: Option<(usize, usize, u32)> = None;
        for (tok, id) in &self.specials {
            if let Some(at) = s.find(tok.as_str()) {
                if best.is_none_or(|(b, blen, _)| at < b || (at == b && tok.len() > blen)) {
                    best = Some((at, tok.len(), *id));
                }
            }
        }
        best
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        for m in self.split.find_iter(text) {
            let piece = m.map_err(|e| Error::Tokenizer(format!("pre-tokenizer failed: {e}")))?.as_str();
            let mapped: String = piece.bytes().map(|b| self.byte_char[b as usize]).collect();
            if self.ignore_merges {
                if let Some(&id) = self.token_to_id.get(&mapped) {
                    out.push(id);
                    continue;
                }
            }
            self.bpe(&mapped, out)?;
        }
        Ok(())
    }

    fn bpe(&self, mapped: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut syms: Vec<u32> = Vec::with_capacity(mapped.len());
        let mut buf = [0u8; 4];
        for c in mapped.chars() {
            let s = c.encode_utf8(&mut buf);
            match self.token_to_id.get(&*s) {
                Some(&id) => syms.push(id),
                None => return Err(Error::Tokenizer(format!("no token for byte symbol {c:?}"))),
            }
        }
        // Repeatedly merge the lowest-ranked adjacent pair.
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(syms[i], syms[i + 1])) {
                    if best.is_none_or(|(r, _, _)| rank < r) {
                        best = Some((rank, i, merged));
                    }
                }
            }
            let Some((_, i, merged)) = best else { break };
            syms[i] = merged;
            syms.remove(i + 1);
        }
        out.extend_from_slice(&syms);
        Ok(())
    }

    /// Raw bytes for a token (special tokens decode to their literal text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let s = self.token_str(id);
        if self.is_special(id) {
            return s.as_bytes().to_vec();
        }
        s.chars()
            .map(|c| match self.char_byte.get(&c) {
                Some(&b) => vec![b],
                None => c.to_string().into_bytes(),
            })
            .flatten()
            .collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Turns a token stream into text, holding back bytes of incomplete UTF-8 characters.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.pending.extend(tok.token_bytes(id));
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                s
            }
            Err(e) => {
                let valid = e.valid_up_to();
                // An invalid (not just incomplete) sequence: emit it lossily and move on.
                if e.error_len().is_some() || self.pending.len() - valid > 4 {
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    return s;
                }
                let s = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                self.pending.drain(..valid);
                s
            }
        }
    }

    pub fn flush(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
