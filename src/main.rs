use std::io::{BufRead, Write};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use clap::{Args, Parser, Subcommand};

use openllm::backend::Backend;
use openllm::backend::cpu::CpuBackend;
use openllm::backend::pool::{default_threads, physical_memory};
use openllm::chat::{ChatTemplate, Message};
use openllm::engine::{Session, SessionConfig};
use openllm::error::{Error, Result};
use openllm::generate::{GenerateParams, generate};
use openllm::gguf::GgufFile;
use openllm::model::Model;
use openllm::sampler::{Sampler, SamplerConfig};
use openllm::tokenizer::Tokenizer;

#[derive(Parser)]
#[command(name = "openllm", version, about = "A lightweight LLM inference engine for Apple Silicon")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show model metadata, tensors and a memory estimate
    Info {
        #[arg(short, long)]
        model: String,
        /// List every tensor
        #[arg(long)]
        tensors: bool,
    },
    /// Generate from a prompt (raw text, or a chat turn with --chat)
    Run {
        #[command(flatten)]
        common: Common,
        #[arg(short, long)]
        prompt: String,
        /// Wrap the prompt in the model's chat template
        #[arg(long)]
        chat: bool,
        /// Print token ids instead of text (for testing)
        #[arg(long)]
        ids: bool,
    },
    /// Interactive multi-turn chat
    Chat {
        #[command(flatten)]
        common: Common,
        /// System prompt
        #[arg(long)]
        system: Option<String>,
    },
    /// Measure prefill and decode speed
    Bench {
        #[command(flatten)]
        common: Common,
        /// Prompt length in tokens
        #[arg(long, default_value_t = 512)]
        prompt_len: usize,
        /// Tokens to generate
        #[arg(long, default_value_t = 128)]
        gen_len: usize,
        /// Repetitions (best is reported)
        #[arg(long, default_value_t = 3)]
        reps: usize,
    },
    /// Tokenize text and print the ids
    Tokenize {
        #[arg(short, long)]
        model: String,
        #[arg(short, long, required_unless_present = "file")]
        text: Option<String>,
        /// Read the text from a file (exactly, including trailing newlines)
        #[arg(short, long)]
        file: Option<String>,
    },
}

#[derive(Args, Clone)]
struct Common {
    #[arg(short, long)]
    model: String,
    /// Maximum context length in tokens
    #[arg(long, default_value_t = 8192)]
    ctx: usize,
    /// Worker threads (default: performance cores + half the efficiency cores)
    #[arg(short, long)]
    threads: Option<usize>,
    /// Prompt tokens per forward pass
    #[arg(long, default_value_t = 512)]
    chunk: usize,
    #[arg(long)]
    temp: Option<f32>,
    #[arg(long)]
    top_k: Option<usize>,
    #[arg(long)]
    top_p: Option<f32>,
    #[arg(long)]
    min_p: Option<f32>,
    #[arg(long)]
    repeat_penalty: Option<f32>,
    #[arg(long, default_value_t = 0x5eed)]
    seed: u64,
    #[arg(short = 'n', long, default_value_t = 1024)]
    max_tokens: usize,
    /// Turn reasoning ("thinking") on or off for chat templates that support it
    #[arg(long, overrides_with = "no_think")]
    think: bool,
    #[arg(long, overrides_with = "think")]
    no_think: bool,
    /// Hide <think>…</think> content in the output
    #[arg(long)]
    hide_thinking: bool,
    /// Speculative decoding by prompt lookup: verify up to N tokens copied from
    /// earlier in the context per step (0 = off). Output is unchanged; speeds up
    /// text that repeats its context (code edits, quoting, summaries).
    #[arg(long, default_value_t = 0)]
    draft: usize,
    /// Check every layer's output for NaN/Inf (slower)
    #[arg(long)]
    check_numerics: bool,
    /// Don't print the stats line
    #[arg(long)]
    quiet: bool,
}

struct Loaded {
    model: Arc<Model>,
    tok: Tokenizer,
    backend: Arc<dyn Backend>,
}

fn load(c: &Common) -> Result<Loaded> {
    let t0 = Instant::now();
    let file = GgufFile::open(&c.model)?;
    file.prefetch();
    let tok = Tokenizer::from_gguf(&file)?;
    let model = Arc::new(Model::load(file)?);
    let threads = c.threads.unwrap_or_else(default_threads);
    if threads == 0 || threads > 64 {
        return Err(Error::InvalidArg(format!("--threads must be between 1 and 64, got {threads}")));
    }
    let cfg = session_config(c);
    check_memory(&model, &cfg)?;
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new(threads));
    if !c.quiet {
        eprintln!("{} · {} · loaded in {:.0} ms", model.describe(), backend.name(), t0.elapsed().as_secs_f64() * 1e3);
    }
    Ok(Loaded { model, tok, backend })
}

fn session_config(c: &Common) -> SessionConfig {
    SessionConfig { ctx: c.ctx, chunk: c.chunk, check_numerics: c.check_numerics }
}

/// Refuse to start when weights + KV cache + scratch would not fit comfortably in RAM.
fn check_memory(model: &Model, cfg: &SessionConfig) -> Result<()> {
    let need = model.weight_bytes() + Session::estimate_bytes(model, cfg);
    if let Some(ram) = physical_memory() {
        let limit = ram / 4 * 3;
        if need > limit {
            return Err(Error::OutOfMemory { need_mb: need >> 20, limit_mb: limit >> 20 });
        }
    }
    Ok(())
}

fn sampler_config(c: &Common, m: &Model) -> SamplerConfig {
    let d = &m.sampling;
    let base = SamplerConfig::default();
    SamplerConfig {
        temperature: c.temp.or(d.temperature).unwrap_or(base.temperature),
        top_k: c.top_k.or(d.top_k).unwrap_or(base.top_k),
        top_p: c.top_p.or(d.top_p).unwrap_or(base.top_p),
        min_p: c.min_p.or(d.min_p).unwrap_or(if d.temperature.is_some() { 0.0 } else { base.min_p }),
        repeat_penalty: c.repeat_penalty.or(d.repeat_penalty).unwrap_or(base.repeat_penalty),
        seed: c.seed,
        ..base
    }
}

fn template(tok: &Tokenizer) -> Result<ChatTemplate> {
    let src = tok.chat_template.as_deref().ok_or_else(|| Error::Template("model has no chat template".into()))?;
    let name = |id: Option<u32>| id.map(|i| tok.token_str(i).to_string()).unwrap_or_default();
    ChatTemplate::new(src, &name(tok.bos), &name(tok.eos))
}

fn install_ctrlc() -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    let f = flag.clone();
    let _ = ctrlc::set_handler(move || {
        if f.swap(true, Ordering::SeqCst) {
            // Second Ctrl-C: exit immediately.
            std::process::exit(130);
        }
    });
    flag
}

/// Prints generated text, optionally hiding <think>…</think> spans.
struct Printer {
    hide_thinking: bool,
    in_think: bool,
}

impl Printer {
    fn print(&mut self, text: &str) {
        let mut out = std::io::stdout().lock();
        if !self.hide_thinking {
            let _ = out.write_all(text.as_bytes());
        } else {
            let mut rest = text;
            while !rest.is_empty() {
                if self.in_think {
                    match rest.find("</think>") {
                        Some(i) => {
                            self.in_think = false;
                            rest = &rest[i + 8..];
                        }
                        None => break,
                    }
                } else {
                    match rest.find("<think>") {
                        Some(i) => {
                            let _ = out.write_all(rest[..i].as_bytes());
                            self.in_think = true;
                            rest = &rest[i + 7..];
                        }
                        None => {
                            let _ = out.write_all(rest.as_bytes());
                            break;
                        }
                    }
                }
            }
        }
        let _ = out.flush();
    }
}

fn cmd_info(path: &str, tensors: bool) -> Result<()> {
    let f = GgufFile::open(path)?;
    println!("file: {path} (GGUF v{}, {:.2} GB)", f.version, f.file_size() as f64 / 1e9);
    for (k, v) in &f.metadata {
        if k == "tokenizer.chat_template" {
            println!("  {k} = <{} chars>", v.as_str().map(|s| s.len()).unwrap_or(0));
        } else {
            println!("  {k} = {v}");
        }
    }
    let mut by_type = std::collections::BTreeMap::<String, (usize, usize)>::new();
    for t in &f.tensors {
        let e = by_type.entry(t.ty.name()).or_default();
        e.0 += 1;
        e.1 += t.size;
        if tensors {
            println!("  {:44} {:8} {:?}", t.name, t.ty.name(), t.dims);
        }
    }
    println!("tensors: {}", f.tensors.len());
    for (ty, (n, bytes)) in &by_type {
        println!("  {ty:8} {n:5} tensors {:9.1} MB", *bytes as f64 / 1e6);
    }
    match Model::load(f.clone()) {
        Ok(m) => {
            println!("model: {}", m.describe());
            let cfg = SessionConfig::default();
            let sess = Session::estimate_bytes(&m, &cfg);
            println!(
                "memory at ctx {}: weights {:.0} MB + KV/scratch {:.0} MB",
                cfg.ctx,
                m.weight_bytes() as f64 / 1e6,
                sess as f64 / 1e6
            );
        }
        Err(e) => println!("model: cannot load: {e}"),
    }
    match Tokenizer::from_gguf(&f) {
        Ok(t) => println!("tokenizer: {} tokens, stop tokens {:?}", t.vocab_size(), t.stop_tokens()),
        Err(e) => println!("tokenizer: {e}"),
    }
    Ok(())
}

fn cmd_run(c: &Common, prompt: &str, chat: bool, ids: bool) -> Result<()> {
    let l = load(c)?;
    let text = if chat {
        template(&l.tok)?.render(&[Message::new("user", prompt)], true, !c.no_think)?
    } else {
        prompt.to_string()
    };
    let prompt_ids = if chat { l.tok.encode(&text, true)? } else { l.tok.encode_prompt(&text)? };
    let mut sess = Session::new(l.model.clone(), l.backend.clone(), session_config(c))?;
    let mut sampler = Sampler::new(sampler_config(c, &l.model));
    let cancel = install_ctrlc();
    let stops = l.tok.stop_tokens();
    let params = GenerateParams { max_tokens: c.max_tokens, stop_tokens: &stops, cancel: Some(&cancel), draft: c.draft };
    // Templates with reasoning on open "<think>" in the prompt itself.
    let mut printer = Printer { hide_thinking: c.hide_thinking, in_think: text.trim_end().ends_with("<think>") };
    let mut out_ids = Vec::new();
    let stats = generate(&mut sess, &l.tok, &mut sampler, &prompt_ids, &params, &mut |s, id| {
        if ids {
            out_ids.push(id);
        } else {
            printer.print(s);
        }
    })?;
    if ids {
        println!("{}", out_ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    } else {
        println!();
    }
    if !c.quiet {
        eprintln!("{}", stats.summary());
    }
    Ok(())
}

fn cmd_chat(c: &Common, system: Option<String>) -> Result<()> {
    let l = load(c)?;
    let tmpl = template(&l.tok)?;
    let mut sess = Session::new(l.model.clone(), l.backend.clone(), session_config(c))?;
    let mut sampler = Sampler::new(sampler_config(c, &l.model));
    let cancel = install_ctrlc();
    let stops = l.tok.stop_tokens();
    let mut history: Vec<Message> = system.iter().map(|s| Message::new("system", s)).collect();
    let thinking = c.think || !c.no_think;
    eprintln!("Type a message. /reset clears the conversation, /quit exits. Ctrl-C stops a reply.");
    let stdin = std::io::stdin();
    loop {
        eprint!("\n> ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(|e| Error::Io { path: "stdin".into(), source: e })? == 0 {
            break;
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/quit" | "/exit" => break,
            "/reset" => {
                history.retain(|m| m.role == "system");
                sess.reset();
                eprintln!("(conversation cleared)");
                continue;
            }
            _ => {}
        }
        history.push(Message::new("user", line));
        // Render the whole conversation; feed only the part the session hasn't seen.
        let text = tmpl.render(&history, true, thinking)?;
        let all = l.tok.encode(&text, true)?;
        let common = all.iter().zip(&sess.tokens).take_while(|(a, b)| a == b).count();
        if common < sess.tokens.len() {
            // The template rewrote earlier turns (e.g. stripped old reasoning): start over.
            sess.reset();
        }
        let new = all[sess.tokens.len()..].to_vec();
        cancel.store(false, Ordering::SeqCst);
        let params = GenerateParams { max_tokens: c.max_tokens, stop_tokens: &stops, cancel: Some(&cancel), draft: c.draft };
        let mut printer = Printer { hide_thinking: c.hide_thinking, in_think: text.trim_end().ends_with("<think>") };
        let mut reply = String::new();
        let res = generate(&mut sess, &l.tok, &mut sampler, &new, &params, &mut |s, _| {
            reply.push_str(s);
            printer.print(s);
        });
        println!();
        match res {
            Ok(stats) => {
                if !c.quiet {
                    eprintln!("[{}]", stats.summary());
                }
                history.push(Message::new("assistant", reply.trim_end()));
            }
            Err(Error::ContextFull { ctx }) => {
                eprintln!("(context full at {ctx} tokens: clearing the conversation)");
                history.retain(|m| m.role == "system");
                sess.reset();
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn cmd_bench(c: &Common, prompt_len: usize, gen_len: usize, reps: usize) -> Result<()> {
    let l = load(c)?;
    let mut cfg = session_config(c);
    cfg.ctx = cfg.ctx.max(prompt_len + gen_len + 1);
    let mut sess = Session::new(l.model.clone(), l.backend.clone(), cfg)?;
    // A deterministic pseudo-text prompt of ordinary tokens.
    let n_vocab = l.tok.vocab_size().min(l.model.n_vocab) as u64;
    let mut x = 12345u64;
    let prompt: Vec<u32> = (0..prompt_len)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut id = ((x >> 33) % n_vocab) as u32;
            while l.tok.is_special(id) {
                id = (id + 1) % n_vocab as u32;
            }
            id
        })
        .collect();
    let (mut best_pp, mut best_tg) = (0f64, 0f64);
    let mut ttft = f64::MAX;
    for r in 0..reps.max(1) {
        sess.reset();
        let t0 = Instant::now();
        let mut logits = sess.feed(&prompt)?.to_vec();
        let pp = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        for _ in 0..gen_len {
            let next = openllm::sampler::argmax(&logits[..n_vocab as usize]);
            logits.copy_from_slice(sess.feed(&[next])?);
        }
        let tg = t1.elapsed().as_secs_f64();
        let (pps, tgs) = (prompt_len as f64 / pp, gen_len as f64 / tg);
        eprintln!("run {}: prefill {:.1} tok/s, decode {:.1} tok/s", r + 1, pps, tgs);
        best_pp = best_pp.max(pps);
        best_tg = best_tg.max(tgs);
        ttft = ttft.min(pp);
    }
    println!(
        "{} | {} | prefill {} tok: {:.1} tok/s (TTFT {:.0} ms) | decode {} tok: {:.1} tok/s | peak RSS {:.0} MB",
        l.model.name,
        l.backend.name(),
        prompt_len,
        best_pp,
        ttft * 1e3,
        gen_len,
        best_tg,
        peak_rss_mb()
    );
    Ok(())
}

fn peak_rss_mb() -> f64 {
    // SAFETY: getrusage fills the struct we pass.
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    if cfg!(target_os = "macos") {
        ru.ru_maxrss as f64 / (1 << 20) as f64 // bytes on macOS
    } else {
        ru.ru_maxrss as f64 / (1 << 10) as f64 // kilobytes on Linux
    }
}

fn cmd_tokenize(path: &str, text: Option<&str>, file: Option<&str>) -> Result<()> {
    let text = match (text, file) {
        (_, Some(p)) => std::fs::read_to_string(p).map_err(|e| Error::Io { path: p.into(), source: e })?,
        (Some(t), None) => t.to_string(),
        (None, None) => return Err(Error::InvalidArg("give --text or --file".into())),
    };
    let text = text.as_str();
    let f = GgufFile::open(path)?;
    let tok = Tokenizer::from_gguf(&f)?;
    let ids = tok.encode_prompt(text)?;
    println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match &cli.cmd {
        Cmd::Info { model, tensors } => cmd_info(model, *tensors),
        Cmd::Run { common, prompt, chat, ids } => cmd_run(common, prompt, *chat, *ids),
        Cmd::Chat { common, system } => cmd_chat(common, system.clone()),
        Cmd::Bench { common, prompt_len, gen_len, reps } => cmd_bench(common, *prompt_len, *gen_len, *reps),
        Cmd::Tokenize { model, text, file } => cmd_tokenize(model, text.as_deref(), file.as_deref()),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
