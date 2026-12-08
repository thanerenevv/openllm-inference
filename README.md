# OpenLLM

A small LLM inference engine in Rust, built for an Apple Silicon MacBook (M5, 16 GB).
It runs GGUF models on the CPU with NEON kernels, a custom thread pool and Apple's
Accelerate framework. It is not tied to one model: each model family is a single file.

## Quick start

```sh
cargo build --release
./target/release/openllm chat -m models/LFM3-1.7B-Q4_K_M.gguf
```

| Command | What it does |
|---|---|
| `openllm info -m X.gguf [--tensors]` | Metadata, tensor types and a memory estimate |
| `openllm run -m X.gguf -p "text"` | Continue raw text, streaming. Add `--chat` to send it as a chat message |
| `openllm chat -m X.gguf [--system "..."]` | Interactive chat. `/reset` clears history, `/quit` exits |
| `openllm bench -m X.gguf` | Prefill and decode speed, time to first token, peak memory |
| `openllm tokenize -m X.gguf -t "text"` (or `-f file`) | Token ids |

Common flags: `--ctx` (default 8192), `-t/--threads`, `--temp`, `--top-k`, `--top-p`,
`--min-p`, `--repeat-penalty`, `--seed`, `-n/--max-tokens`, `--think/--no-think`,
`--hide-thinking`, `--draft N`, `--check-numerics`, `--quiet`. Sampling defaults come from
the model file when it has them. Ctrl-C stops generation cleanly.

### Speculative decoding (`--draft N`)

`--draft 8` turns on prompt-lookup decoding. Each step, the engine finds the most recent
earlier occurrence of the last 2–4 tokens in the context and proposes up to N of the tokens
that followed it. It then checks the whole draft in one forward pass. Decode is
memory-bandwidth bound, and checking k tokens reads each weight once, so a pass costs little
more than a single token. Every accepted draft token is a step saved.

The output does not change. Each position is sampled with the normal sampler, in order, and
a draft token is kept only if the sample equals it. For a deterministic draft, that is exact
speculative sampling. Greedy runs give identical text, and seeded runs give identical text up
to float rounding. The gain depends on how much the output repeats its context: code edits,
quoting, summaries and structured output repeat a lot, while free-form prose repeats little.
The stats line reports the acceptance rate. The draft length adapts: it halves after an
outright rejection and doubles after a fully accepted draft.

## Supported

- **Families:** LFM2/LFM3 (attention + short-conv hybrids, sliding window), Llama 2/3,
  Qwen2, Qwen3.
- **Mixture of experts:** Qwen3-MoE (`qwen3moe`), Qwen2-MoE (`qwen2moe`, with its gated
  shared expert), Mixtral (stacked-expert `llama` GGUFs) and LFM2-MoE (`lfm2moe`: sigmoid
  routing with a selection bias, leading dense layers). Routing follows llama.cpp's
  `build_moe_ffn`: softmax or sigmoid gating, optional selection bias, top-k,
  renormalization, weight scale. Expert weights stay in the mmap as per-expert views.
  The CPU kernel groups tokens by expert, so each expert's weights are read once per
  forward pass. It runs all selected experts' gate/up projections as one parallel job and
  all their down projections as a second. Experts that get many prompt tokens go through
  the GEMM path.
- **Weight types:** F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K.
  NEON kernels cover Q4_0, Q8_0, Q4_K, Q5_K, Q6_K and the float types; the others use
  the scalar reference path.
- **Tokenizers:** byte-level BPE (`gpt2` in GGUF). SentencePiece is not supported yet.
- **Chat templates:** the model's own Jinja template, via minijinja.

## Correctness

Each model was checked against its official Hugging Face implementation running in fp32,
using teacher-forced logits over a 1,100–1,200-token text (prose plus code). The tools are
`tools/hf_reference.py` and `tools/compare_logits.py`.

| Model file | KL divergence (mean) | Top-1 agreement where the reference isn't a near-tie |
|---|---|---|
| LFM3-1.7B BF16 | 0.000000 (max 0.000004) | 100% |
| LFM3-1.7B Q8_0 | 0.0012 | 100% |
| LFM3-1.7B Q4_K_M | 0.076 | quantization loss |
| Qwen3-0.6B Q8_0 | 0.0021 | 99.8% |
| Llama-3.2-1B-Instruct Q4_K_M | 0.039 | 96.0% (quantization loss) |

The BF16 file has no quantization, so its near-zero divergence shows the engine computes
the same function as the reference. The remaining differences in the quantized files
come from the quantization itself. Tokenization matches Hugging Face and llama.cpp exactly
for all three families.

## Speed (M5 MacBook Air, CPU only, 7 threads)

| Model | Prefill 512 tok (openllm / llama.cpp) | Decode (openllm / llama.cpp) |
|---|---|---|
| LFM3-1.7B Q4_K_M | ~400 / 97 tok/s | ~80 / 44 tok/s |
| Qwen3-0.6B Q8_0 | ~1040 / 492 tok/s | ~105–150 / 143 tok/s |
| Llama-3.2-1B Q4_K_M | ~570 / 195 tok/s | ~113 / 91 tok/s |

The MacBook Air has no fan, so sustained runs throttle: back-to-back benchmarks can drop to
half these numbers. `bench` reports the best repetition. Compare runs only after the machine
has cooled down.

## Layout

```
src/gguf.rs            GGUF parser (mmap, every offset bounds-checked)
src/model/             model description + one file per family (families/*.rs)
src/engine.rs          the forward pass and Session (KV cache, conv state, chunked prefill)
src/backend/           Backend trait; CPU backend, NEON kernels, thread pool, Accelerate
src/tokenizer.rs       byte-level BPE
src/chat.rs            chat templates
src/sampler.rs         temperature, top-k, top-p, min-p, repetition penalty
src/lookup.rs          prompt-lookup drafting for speculative decoding
src/generate.rs        the generation loop (with draft verification) and stats
src/main.rs            CLI
tools/                 dev-only checks against llama.cpp and Hugging Face (never linked)
docs/superpowers/specs design document
```

**Adding a model family:** write `src/model/families/<name>.rs`. It reads the GGUF keys and
tensors into the shared `Model` structure, then registers it in `families/mod.rs`. The
engine core shouldn't need changes for a model built from attention, short-conv, RMSNorm
and SwiGLU, dense or MoE: `Loader::moe` reads the standard `ffn_*_exps` / `ffn_gate_inp` /
`*_shexp` tensors and `expert_*` keys.

## Tests

```sh
cargo test --release
```

- Kernels are tested against scalar references.
- The parser and model loader are tested against truncated and corrupted files, so bad
  input gives an error, never a crash.
- Attention paths are tested against a naive implementation.
- MoE: the grouped expert kernel is tested against a per-token reference (F32 and Q8_0
  experts, softmax/sigmoid gating, selection bias, both matmul paths). End to end, a
  synthetic MoE whose experts are copies of a dense FFN must match the dense model, and a
  shared-expert model must match its dense equivalent.
- Speculative decoding: `verify` + `rewind` must leave the same KV and short-conv state as
  feeding only the kept tokens. Generation with drafts must give the same tokens and the
  same final state as without, under greedy, seeded and repetition-penalized sampling.
- End-to-end tests run on the real LFM3 model when `models/LFM3-1.7B-Q8_0.gguf` is present.

The engine targets Apple Silicon, but it builds and its tests pass on Linux (x86-64 or
aarch64) for CI. There it uses the scalar and portable kernels, without Accelerate.

Environment knob: `OPENLLM_SPIN_US` (default 500) sets how long idle worker threads spin
before sleeping.

## License

[MIT](LICENSE)
