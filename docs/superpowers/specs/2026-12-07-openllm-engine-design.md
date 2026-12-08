# OpenLLM: a lightweight Rust LLM inference engine for an M5 MacBook

Date: 2026-12-07
Status: draft, awaiting approval

## Intent

A personal, from-scratch LLM inference engine written in Rust. It is tuned for one
machine (Apple M5 with 4 performance + 6 efficiency CPU cores, 8-core GPU with Metal 4,
16 GB unified memory, macOS) and puts **performance and stability** first.
"Make it work first, then make it beautiful later": correctness and speed come before UI polish.

The engine is **model-agnostic**. LFM3-1.7B (LiquidAI) is the first model it runs and the
model it is tested against. The user will run other models with the same engine, so nothing
in the core may assume LFM3.

## Goals

1. Load GGUF model files and generate text correctly, starting with LFM3-1.7B.
2. Fast single-user local inference on the CPU first (NEON + multithreading on the P-cores),
   with an Apple GPU (Metal) backend added later behind the same interface.
3. Stability: a bad file, a full context window or an unsupported tensor type gives a clear
   error, never a crash, hang or silently wrong output.
4. A small, readable codebase with few dependencies.
5. A clean path to adding model families: shared building blocks, plus a small per-family
   definition.

### Model scope (decided by the user)

v1 supports **dense models with BPE tokenizers** (LFM, Llama-3-style, Qwen-style; practical
size up to about 8B on 16 GB). The "no core changes" rule is tested against that set. Adding a
pre-tokenizer regex for a new `tokenizer.ggml.pre` value is a normal family addition, not a
core change.

Out of v1, but the core should not block it:
- **Mixture-of-experts** (for example the Qwen4-35B-A3B already in `~/colibri-models`). The
  Backend trait and per-layer design must leave room for a future expert-routed FFN op
  (router matvec, top-k selection, gathering expert weights by index) without reshaping
  existing ops. *(Since implemented, 2026-12-08: `Backend::moe_ffn`, `model::Moe`,
  `Loader::moe`; see the README. Streaming experts from SSD for models bigger than RAM is
  still a separate future design.)*
- **SentencePiece tokenizers** (Gemma, Mistral, older Llama). The tokenizer module sits behind
  a trait so a second implementation can be added later.

## Non-goals (for this design)

- Training, fine-tuning, LoRA.
- Batched multi-user serving, continuous batching, paged attention.
- An HTTP / OpenAI-compatible server (a likely next step, not in v1).
- Vision, audio or other multimodal inputs.
- Loading safetensors directly (models come as GGUF; Liquid publishes official GGUFs).
- Windows, Linux or Intel Macs. Apple Silicon only (aarch64-apple-darwin).
- The "beautiful" layer: TUI, rich chat UI. Later work.

## Anti-goals (a failure even if it technically runs)

- LFM3-specific logic leaking into the core (loader, tensors, kernels, sampler, tokenizer).
- Output that differs from the reference implementation without anyone noticing.
- Panics or undefined behaviour reachable from a malformed GGUF file or user input.
- Pulling in a large ML framework (candle, burn, torch bindings) or wrapping llama.cpp.

## Constraints

- Rust stable (1.100 installed). Target `aarch64-apple-darwin` only, built with
  `-C target-cpu=native` (via `.cargo/config.toml`).
- 16 GB of unified memory: models are memory-mapped and used in place, never copied.
- Decode speed is limited by memory bandwidth, so quantized weights and fast quantized
  dot products matter most.
- Dependencies stay small. Planned: `memmap2` (mmap), `half` (f16/bf16), `minijinja`
  (chat templates), `fancy-regex` (tokenizer pre-splitting), `clap` (CLI), `thiserror`
  (errors). Adding anything heavier needs a reason in the plan.

## Approaches considered

1. **From scratch in Rust, GGUF, CPU first then Metal (chosen).** Full control over memory,
   threading and failure handling; lightweight; tuned to this machine. Most work.
2. **Build on candle.** Faster to a first result, but a big dependency the user doesn't
   control, untuned Metal performance, and LFM3's conv layers need custom work anyway.
3. **Wrap llama.cpp.** Already runs LFM3, but then the engine isn't really the user's. Rejected.

The user picked approach 1.

## First model: LFM3-1.7B

Source: `LiquidAI/LFM3-1.7B` (config) and `LiquidAI/LFM3-1.7B-GGUF` (weights). Facts from
`config.json`:

- 24 layers, hidden 2048, FFN intermediate 7680, vocab 128000, tied embeddings, RMSNorm eps 1e-5.
- Layer types: 13 `conv` (gated short convolution, `conv_L_cache` 7, no bias),
  5 `sliding_attention` (window 256, RoPE theta 10000),
  6 `full_attention` (RoPE theta 1e6, `partial_rotary_factor` 0.5).
  Order: conv, conv, full, then [conv, sliding, conv, full] repeated, ending in conv.
- Attention: 16 query heads, 4 KV heads (GQA), head_dim 128.
- `use_sandwich_norm: true` (norms both before and after the mixer/FFN).
- Context up to 262144 tokens. bos 124894, eos 124900, pad 124893.
- Chat template is ChatML-style with reasoning on by default (prompt ends with `<think>`).
- Recommended sampling: temperature 0.1, top_k 50, repetition_penalty 1.1.

The exact tensor names, the conv block's gating and state layout, sandwich-norm placement and
any q/k norms are **not** taken from memory. The builder reads them from the GGUF tensor list
and checks them against Liquid's `modeling_lfm3.py` / `lfm3_conv.py` and llama.cpp's LFM3 code.

Files to fetch (into `models/`, gitignored): the Q4_K_M GGUF as the main test file, and Q8_0
as a higher-precision cross-check. Exact filenames must be read from the repo's file list.

## Architecture

One Cargo package, `openllm`, with a library (`src/lib.rs`) and a binary (`src/main.rs`).

```
src/
  gguf/        GGUF v3 parser: header, metadata KV, tensor infos, alignment; mmap view
  tensor/      Tensor views over mmapped bytes (dtype, shape, strides); quant block formats
  backend/     Backend trait + cpu/ (NEON kernels, thread pool). metal/ later.
  ops/         Model-facing ops written against the Backend trait
  model/       Building blocks (RMSNorm, Attention, ShortConv, SwiGLU FFN, Embedding)
               + Architecture registry + families/{lfm3.rs, llama.rs}
  kv/          Per-layer inference state: KV caches (full + ring buffer) and conv state
  tokenizer/   BPE tokenizer built from GGUF metadata; chat template rendering
  sampler/     Greedy, temperature, top-k, top-p, min-p, repetition penalty, seeded RNG
  engine/      Session: prefill, decode loop, streaming, stop conditions, stats
  main.rs      CLI
```

### Model-agnostic design

- **Building blocks** are generic and configured, not hardcoded: Attention takes head counts,
  head_dim, RoPE config (theta, rotary fraction), an optional sliding window and optional
  q/k norms. ShortConv takes a kernel length. FFN is gated (SwiGLU).
- **Architecture registry:** each family implements a trait roughly like
  `fn build(meta: &GgufMetadata, tensors: &TensorMap) -> Result<Box<dyn Model>>`
  and is registered under its GGUF `general.architecture` string (`"lfm3"`, `"llama"`, ...).
  A family file reads hyperparameters from metadata, maps tensor names and lists its layers.
  It contains no kernels.
- **Per-layer state** is an enum (`Kv { full | ring }`, `Conv`, ...), so hybrid models mix
  layer types freely.
- **Second family to prove generality:** a plain Llama-style dense model (for example
  Llama-3.2-1B or a small Qwen GGUF), done after LFM3 works. If adding it requires touching
  the core, that is a design bug to fix, not something to work around in the family file.

### Backend

- A `Backend` trait with coarse ops: quantized matmul/matvec, RMSNorm, RoPE, attention
  (scores + softmax + weighted sum), short conv, SiLU-gate, add, embedding lookup, logits.
  Coarse ops keep a future Metal backend efficient, because it can fuse work and avoid
  round-trips.
- **CPU backend (v1):**
  - Weights stay in their GGUF quant format, read straight from the mmap.
  - Activations are quantized to 8-bit blocks at each matmul input; dot products use NEON
    integer dot instructions (`sdot`, with i8mm `smmla` for prefill if available). If the
    needed intrinsics aren't stable in Rust, use `asm!`. A scalar reference version of every
    kernel exists for tests.
  - Supported weight types in v1: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K,
    Q6_K (the legacy types are included because K-quant files fall back to them for tensors
    whose widths don't divide by 256). IQ types are out of v1. Anything unsupported fails at
    load time with an error naming the tensor and type. *(Builder-check call.)*
  - **Weight repacking is allowed** *(builder-check call)*: a kernel may rearrange a
    tensor's blocks at load time into an interleaved layout for i8mm/SME paths, the way
    llama.cpp does on ARM. Repacked tensors live in owned memory and their mmapped originals
    are never touched again, so the OS can drop those file pages. The memory estimate counts
    repacked bytes. Repacking is per-type and optional; in-place GGUF layout is always the
    working fallback.
  - **Apple-specific acceleration is allowed** *(builder-check call)*: SME2 (via `asm!`) and
    the Accelerate system framework may be used where measurements show a win. Both must sit
    behind the CPU backend with a NEON fallback and pass the same kernel tests.
  - **Prefill** processes the prompt in chunks as matrix-matrix work, so each weight block is
    loaded once per chunk instead of once per token.
  - **Thread pool:** a custom persistent pool (no rayon). It defaults to the P-core count read
    from `sysctl hw.perflevel0.physicalcpu` (4 on this Mac), sets threads to the
    user-interactive QoS class so macOS schedules them on P-cores, and syncs with a
    spin-then-park barrier. Work is split by output rows. Thread count can be overridden.
- **Metal backend (later milestone):** same trait, using unified memory to wrap the mmapped
  weights without copying. Its design is left to a later spec, once the CPU path is the
  correctness reference.

### Memory

- The GGUF file is mmapped read-only. Tensor data is accessed in place, respecting the file's
  alignment. `madvise(WILLNEED)` is applied at load time.
- KV caches are allocated up front for a configurable max context (default 8192, `--ctx` to
  change). Sliding-window layers use a 256-entry ring buffer regardless of context. The engine
  prints its expected memory use at load time and refuses to start if that exceeds a safe share
  of physical RAM.
- KV cache precision is F16 by default (F32 available for debugging).
- Scratch buffers are allocated once per session. There are no allocations in the decode loop.

### Tokenizer and chat template

- A BPE tokenizer is built from GGUF metadata (`tokenizer.ggml.*`: tokens, merges, token types,
  pre-tokenizer type). Pre-splitting regexes are chosen by the `tokenizer.ggml.pre` value; an
  unknown value is an error, not a silent fallback.
- Special/control tokens are handled during encoding (they're never split by BPE).
- Chat prompts are rendered from the GGUF's `tokenizer.chat_template` with `minijinja`.
  Thinking mode can be toggled (`--think` / `--no-think`); the CLI shows or hides `<think>`
  content.
- Decoding streams correctly across tokens that split multi-byte UTF-8 characters.

### Sampling

Greedy (for tests), temperature, top-k, top-p, min-p, repetition penalty, seeded RNG for
reproducibility. Defaults come from GGUF metadata when present, otherwise the model card's
recommended values, and the CLI can override them.

## Stability

- The library returns `Result` with typed errors and never panics on bad input. The GGUF parser
  bounds-checks every offset and size, uses checked arithmetic, and validates tensor shapes
  against the architecture before inference starts.
- `unsafe` is limited to mmap, kernels and the thread pool. Each `unsafe` block states why it is
  sound, and debug builds assert the preconditions.
- When the context is full, generation stops cleanly with a reason (`max context reached`)
  instead of overflowing or crashing.
- Ctrl-C stops generation cleanly and prints stats.
- A `--check-numerics` debug mode checks for NaN/Inf after each layer and reports the first bad
  layer.
- The GGUF parser gets a fuzz target (`cargo fuzz`) once the basics work.

## Correctness verification

- **Kernel tests:** each quantized kernel is compared against its scalar reference on random
  data, and each dequantization against the GGUF block format definition.
- **Tokenizer tests:** encode/decode round-trips, and token IDs compared with the reference
  tokenizer on a fixed set of strings (ASCII, Unicode, code, whitespace runs, special tokens).
- **End-to-end golden test:** llama.cpp (installed with Homebrew as a dev-only reference, never
  linked) produces greedy tokens and top logits for fixed prompts on the same GGUF. The engine
  must match the greedy token sequence for at least the first 32 tokens, and its logits must be
  within a stated tolerance. This runs for LFM3 and for the second family.
- **Source of truth** *(builder-check call)*: the model's own reference implementation
  (for LFM3, Liquid's `modeling_lfm3.py` / `lfm3_conv.py` via `transformers`) defines correct
  output. llama.cpp is the everyday oracle because it is quick to run on GGUF. If the engine
  and llama.cpp disagree and the cause isn't obvious, run the reference implementation
  (PyTorch + transformers in a dev-only venv under `tools/`, never a runtime dependency);
  it wins. If Homebrew's llama.cpp lacks LFM3 support (needs b11960+), build it from source
  as a dev tool.

## Performance

- Decode is bandwidth-bound. The Q4_K_M file is about 1.1 GB, so at the M5's memory bandwidth
  the theoretical ceiling is roughly 100+ tokens/s.
- **Target:** CPU decode and prefill tokens/s within about 80% of llama.cpp's CPU-only numbers on
  the same machine, model and thread count. Report the measured comparison; don't claim a target
  without numbers.
- The target is **not a gate** *(builder-check call)*: milestone 3 is done when kernels are
  correct, profiled and benchmarked against llama.cpp with the numbers written down. Any gap
  is recorded with its likely cause and revisited after milestone 4.
- `openllm bench` reports prefill tokens/s, decode tokens/s, time to first token and peak memory
  (RSS) for a fixed prompt length and generation length.
- Profile with Instruments / `cargo flamegraph` before optimizing. No speculative tuning.

## CLI (v1, plain text)

```
openllm info  -m models/X.gguf               # metadata, tensors, types, memory estimate
openllm run   -m models/X.gguf -p "prompt"   # one-shot, streams tokens
openllm chat  -m models/X.gguf               # interactive multi-turn using the chat template
openllm bench -m models/X.gguf               # prefill/decode speed, TTFT, RSS
```

Common flags: `--ctx`, `--threads`, `--temp`, `--top-k`, `--top-p`, `--min-p`,
`--repeat-penalty`, `--seed`, `--max-tokens`, `--think/--no-think`, `--check-numerics`.
Each run prints a stats line (tokens, tokens/s, TTFT).

## Milestones

1. GGUF parser + `openllm info` working on the LFM3 GGUF.
2. Scalar (slow but correct) CPU forward pass for LFM3, plus the tokenizer; greedy output matches
   llama.cpp.
3. NEON quantized kernels + thread pool + chunked prefill; still matches llama.cpp; benchmarked.
4. Sampling, chat mode, stop conditions, Ctrl-C handling, stability hardening, fuzzing.
5. Second family (Llama-style dense) with no core changes.
6. (Separate spec) Metal backend.
7. (Later) "Beautiful": TUI/UX, an OpenAI-compatible server.

## Left to the builder

- Exact module boundaries and type names within the layout above.
- Kernel tiling, chunk sizes, the spin/park thresholds in the thread pool.
- Which Llama-style GGUF to use as the second family.
- The exact logit tolerance for the golden test (pick one, justify it, write it down).
- Whether to use `std::arch` intrinsics or `asm!` for each NEON instruction.

## Results (2026-12-07)

Milestones 1–5 are done. Milestone 6 (Metal) and 7 ("beautiful") are next.

**Correctness.** The golden test changed during the build. Greedy text comparison with
llama.cpp turned out to be fragile: llama.cpp is not deterministic run to run, and
near-tied tokens flip the continuation. Each model is now checked against its Hugging Face
reference in fp32 with teacher-forced logits over ~1,200 tokens (`tools/hf_reference.py`,
`tools/compare_logits.py`). The tolerance: KL ≤ 0.005 and 99%+ top-1 agreement where the
reference margin is > 0.05, for 8-bit or unquantized files. Q4 files are recorded, not gated.

| File | KL mean | Top-1 (margin > 0.05) |
|---|---|---|
| LFM3-1.7B BF16 (prompt and token-by-token paths) | 0.000000 | 100% |
| LFM3-1.7B Q8_0 | 0.0012 | 100% |
| LFM3-1.7B Q4_K_M | 0.076 | quantization |
| Qwen3-0.6B Q8_0 | 0.0021 | 99.8% |
| Llama-3.2-1B Q4_K_M | 0.039 | 96.0% |

The second families (Qwen3, Llama 3.2) needed only their family file plus one tokenizer
fix: raw prompts now get BOS when the model expects it; chat templates add their own.

**Performance** (M5 Air, 7 threads, cool machine; llama.cpp CPU-only for comparison):
LFM3 Q4_K_M prefill ~400 vs 97 tok/s, decode ~80 vs 44. Qwen3-0.6B Q8_0 prefill ~1040 vs 492,
decode ~105–150 vs 143. Llama-3.2-1B Q4_K_M prefill ~570 vs 195, decode ~113 vs 91.
These come from:
- prefill through Accelerate `sgemm` on dequantized weight blocks;
- decode through NEON `sdot` kernels;
- q/k/v (+gate) and gate/up matmuls batched into one parallel job;
- fused f16 attention kernels.

The fanless Air throttles under sustained load (back-to-back runs vary by about 2×), so
compare runs only after the machine has cooled.

**Stability.** `cargo fuzz` needs nightly, which isn't installed. Stable-Rust tests cover
the same ground instead:
- truncation and byte corruption of the parser;
- a synthetic tiny Llama GGUF whose every metadata key and tensor entry is broken in turn
  (bad values, NaN weights, wrong shapes and types, missing entries);
- oversized contexts.

These found one bug: `Session::new` didn't check memory before allocating. It now refuses
sizes beyond physical RAM; the CLI keeps its stricter 75% limit.
