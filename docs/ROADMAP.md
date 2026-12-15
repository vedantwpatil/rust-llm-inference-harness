# Roadmap

AI Authored

Project build LLM stack from scratch in Rust, bottom-up: tokenizer, then inference pipeline, then coding harness on top. Each stage = layer next one stands on. This doc = plan: what each stage is, what it adds to pipeline, how verified, what still undecided.

Related: [ARCHITECTURE.md](ARCHITECTURE.md) (how code is laid out today), [DEVELOPMENT_NOTES.md](DEVELOPMENT_NOTES.md) (why), [RESEARCH.md](RESEARCH.md) (tokenizer notes).

For adding agents and subagents to the harness read stage in progress plus [Cross-stage constraints](#cross-stage-constraints). Do not pull work forward from later stages unless constraint there asks.

## Status

| Stage | What                      | Status      |
| ----- | ------------------------- | ----------- |
| 1     | Tokenizer: byte-level BPE | Done        |
| 2     | GPT-2 small on CPU        | Done        |
| 3     | Llama-style model + int8  | Done        |
| 4     | Inference harness traits  | Not started |
| 5     | GPU backends (CUDA FFI -> Metal) + 4-bit | Not started |
| 6     | Coding harness                           | Not started |
| 7     | Stretch: serving, speculative, fusion    | Undecided   |

## The stack at a glance

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ 6  Coding harness     agent loop · tools · append-only context · evals      │
├─────────────────────────────────────────────────────────────────────────────┤
│ 5  GPU + 4-bit        CUDA (C++ FFI) -> Metal port · handles · Q4 · f16 KV  │
├─────────────────────────────────────────────────────────────────────────────┤
│ 4  Inference harness  Session · LogitProcessor · Sampler · StopCondition    │
├─────────────────────────────────────────────────────────────────────────────┤
│ 3  Llama-style model  RoPE · GQA · RMSNorm · SwiGLU · int8                  │
├─────────────────────────────────────────────────────────────────────────────┤
│ 2  GPT-2 small, CPU   safetensors · forward pass · KV cache · Backend trait │
├─────────────────────────────────────────────────────────────────────────────┤
│ 1  Tokenizer          byte-level BPE: text <-> token ids                    │
└─────────────────────────────────────────────────────────────────────────────┘
```

Every stage adds one layer. Once stage 4 exists, generating text = loop below. Stage 1 sits at both ends (text in, text out), model sits inside session, traits around it decide what happens between "logits" and "next id".

```text
           prompt text
                │
                ▼
┌───────────────────────────────┐
│ Tokenizer.encode              │
│ (stage 1)                     │
└───────────────┬───────────────┘
                │  token ids
                ▼
┌───────────────────────────────┐
│ Session.prefill / decode      │
│ (stage 4: owns KV cache)      │◀──┐
│ runs Model (stages 2-3)       │   │
└───────────────┬───────────────┘   │
                │  logits           │
                ▼                   │
┌───────────────────────────────┐   │
│ LogitProcessor chain          │   │
│ (stage 4)                     │   │
└───────────────┬───────────────┘   │
                │  logits           │ not stopped: id fed back
                ▼                   │
┌───────────────────────────────┐   │
│ Sampler                       │   │
│ (stage 4)                     │   │
└───────────────┬───────────────┘   │
                │  next id          │
                ▼                   │
┌───────────────────────────────┐   │
│ StopCondition                 │───┘
│ (stage 4)                     │
└───────────────┬───────────────┘
                │  stopped: all ids
                ▼
┌───────────────────────────────┐
│ Tokenizer.decode              │
│ (stage 1, streaming-safe)     │
└───────────────┬───────────────┘
                │
                ▼
         generated text
```

Diagram legend, used in every stage below:

```text
╔═══════╗
║  new  ║   built in this stage
╚═══════╝
┌───────┐
│ older │   built in an earlier stage
└───────┘
```

## Glossary

- **Token / id:** chunk of text and its integer index in vocabulary. Model only sees ids.
- **Logits:** one raw score per vocabulary entry for what next token should be. Picking from them (argmax, sampling) yields next id.
- **Prefill / decode:** prefill runs whole prompt through model in one pass. Decode then produces one token at a time. Prefill compute-bound (matrix times matrix), decode memory-bound (matrix times vector).
- **KV cache:** attention keys and values of every past token, kept per layer so decode does not recompute.
- **Roofline:** speed ceiling set by memory bandwidth. Decode reads every weight once per token, so tokens/sec at most memory bandwidth divided by bytes read per token. Measured baselines on Apple M3 Max live in [DEVELOPMENT_NOTES.md](DEVELOPMENT_NOTES.md#speed).

## Principles for every stage

- **Verify against reference before moving on.** Tokenizer ids against tiktoken, logits against Hugging Face layer by layer. Reference libraries live in tests or scripts only, never in code path being tested.
- **Correctness first, speed second.** Simple CPU path = reference every faster path checked against.
- **Measure, do not claim.** Report tok/s, share of roofline reached, comparisons against llama.cpp and mlx-lm.

---

## Stage 1: Tokenizer, byte-level BPE

**What it is.** Model cannot read text, only integers. Tokenizer maps text to ids and back. Byte-pair encoding (BPE) learns vocabulary by repeatedly merging most frequent adjacent pair of symbols. "Byte-level" = starting alphabet is 256 byte values, so any input (emoji, any language, arbitrary bytes) representable. No unknown token, round trip lossless.

Tiny training run, each merge becomes new vocabulary entry, its position in list is its rank:

```text
words:               low x5     lower x2     newest x6
start (chars):       l o w      l o w e r    n e w e s t
merge 1  (w,e) x8:   l o w      l o we r     n e we s t
merge 2  (l,o) x7:   lo w       lo we r      n e we s t
```

```text
train (offline)
            ╔═════════╗
  corpus ─▶ ║ Trainer ║ ─▶ vocab.json + merges.txt
            ╚═════════╝

encode
          ╔═══════════╗    ╔═══════════╗    ╔═══════════╗
          ║ Pre-split ║    ║ Bytes to  ║    ║ Merge by  ║
  text ─▶ ║ (regex)   ║ ─▶ ║ unicode   ║ ─▶ ║ rank      ║ ─▶ ids
          ╚═══════════╝    ╚═══════════╝    ╚═══════════╝

decode
         ╔═══════════╗    ╔════════════╗
         ║ Ids to    ║    ║ UTF-8 hold ║
  ids ─▶ ║ bytes     ║ ─▶ ║ buffer     ║ ─▶ text
         ╚═══════════╝    ╚════════════╝
```

Complete and checked against tiktoken's `gpt2` encoding, apart from the decisions below. Structure: [ARCHITECTURE.md](ARCHITECTURE.md). Reasoning: [DEVELOPMENT_NOTES.md](DEVELOPMENT_NOTES.md).

**Feeds:** stage 2 (ids in and out), stage 4 (id-to-bytes table for grammar masks, streaming decode), stage 6 (token counting, chat-template special tokens).

**Open decisions in stage 1**

- **Encoder speed (deferred).** Current speed (~5.75 MB/s, [baseline](DEVELOPMENT_NOTES.md#benchmarks)) tokenizes a 4,000-token coding prompt in a few milliseconds, so beating tiktoken is not a goal. Revisit only if tokenization shows up in stage 6 profiling (path: integer id tables instead of `String`s, incremental adjacent-pair ranks, heap plus linked list for O(n log n)).
- **Special tokens in input.** Specials in text always become their id. tiktoken refuses them unless `allowed_special` allows them, which matters once untrusted text (file contents, command output) reaches the tokenizer in stage 6. Decide before stage 6 whether `encode` takes an allow-list.
- **Count type.** Pair counts are `u32` and overflow past about 4.29e9 occurrences of one pair. Irrelevant at toy scale, revisit before training on a real corpus. See [I32_VS_U32.md](I32_VS_U32.md).
- **Id-to-bytes table.** Needed by stage 4. `Tokenizer.vocab` holds GPT-2 symbol chars, and converting them needs `char_to_byte` (`pub(crate)`). Needs a public way to get each id's raw bytes. `inference` takes the table as data for grammar masks and stop strings ([Crate map](#crate-map)).

---

## Stage 2: GPT-2 small on CPU

**What it is.** First model. Stage 1 turns text into ids. This stage turns ids into logits with hand-written transformer forward pass, then greedy loop turns logits back into text. GPT-2 small: 12 layers, 12 heads, width 768, MLP width 3072, context 1024, vocabulary 50,257, about 124M parameters (roughly 0.5 GB at f32). Uses learned position embeddings, LayerNorm, GELU, ties output projection to token embedding (logits = final hidden state times transposed `wte`).

```text
            prompt text
                 │
                 ▼
┌─────────────────────────────────┐
│ Tokenizer.encode                │
└────────────────┬────────────────┘
                 │  token ids
                 ▼
╔═════════════════════════════════╗
║ GPT-2 forward pass              ║◀──┐
║ + KV cache                      ║   │
╚════════════════╤════════════════╝   │
                 │  logits            │ append id, run again
                 ▼                    │
╔═════════════════════════════════╗   │
║ Greedy: argmax                  ║───┘
╚════════════════╤════════════════╝
                 │  next id
                 ▼
┌─────────────────────────────────┐
│ Tokenizer.decode                │
└────────────────┬────────────────┘
                 │
                 ▼
          generated text
```

Inside forward pass, each of 12 blocks = two residual steps. `(+)` adds block's input back to its output:

```text
        ╔═══════════════════╗             ╔═════════════╗
 x ──┬─▶║ ln_1 -> attention ║──▶ (+) ──┬─▶║ ln_2 -> MLP ║──▶ (+) ──▶ x'
     │  ╚═══════════════════╝     ▲    │  ╚═════════════╝     ▲
     └────────────────────────────┘    └──────────────────────┘
```

**Scope**

- **safetensors loader:** 8-byte little-endian header length, JSON header (tensor name, dtype, shape, byte offsets), then raw tensor bytes. Read or mmap, then slice.
- **Tensor ops behind `Backend` trait from day one:** matmul, LayerNorm, GELU, softmax, causal attention. CPU implementation = correctness reference (see [Cross-stage constraints](#cross-stage-constraints)).
- **Forward pass and greedy loop,** verified layer by layer against Hugging Face.
- **KV cache and prefill/decode split.** Prefill pushes whole prompt through in one matmul-heavy pass. Decode feeds one token, reuses cached keys and values. Per token cache costs 2 x 12 layers x 768 x 4 bytes, about 72 KiB at f32.
- **Speed:** NEON matmul kernels across a thread pool, then benchmark and writeup.

**Done when**

- Logits match HF within about 1e-4 at every layer boundary for same ids.
- Greedy output equals HF `generate` with sampling off on test prompts.
- KV-cached decode gives same logits as recomputing everything.
- Benchmark reports prefill and decode tok/s and share of roofline reached.

**Watch for**

- HF stores GPT-2 weights as `Conv1D`, shape `[in, out]`. `nn.Linear` is `[out, in]`. Forgetting transpose = classic first bug.
- `c_attn` fuses Q, K, V into one `[768, 2304]` matrix, so split it.
- Attention scales by 1/sqrt(head_dim), applies causal mask before softmax.
- No separate `lm_head` tensor, it is tied `wte`.
- Decode is matvec reading every weight each token. Will not be compute-bound, that is the point of roofline.
- `Backend` and `CpuBackend` start as an `inference` module using no model code, so they can become the `backend` crate at stage 5. `Model<B: Backend>` generic: static dispatch in the hot path. See [Crate map](#crate-map).

**Needs:** stage 1. **Feeds:** stage 3 (same skeleton, new parts), stage 4 (loop split into traits).

---

## Stage 3: Llama-style model and int8

**What it is.** Modern architecture: Llama 3.2 1B or small Qwen coder model. Skeleton stays (embed, N blocks, final norm, logits) but four parts swapped, weights get quantized. Coder-capable architecture also what stage 6 needs (scaled up to `Qwen2.5-Coder-7B-Instruct` once stage 5 adds GPU backends (CUDA and Metal) and 4-bit weights).

```text
GPT-2 (stage 2)                      Llama-style (stage 3)
┌──────────────────────────────┐     ╔══════════════════════════════╗
│ wte + wpe                    │     ║ token embedding only         ║
│ (learned positions)          │     ║ (position lives in RoPE)     ║
└───────────────┬──────────────┘     ╚═══════════════╤══════════════╝
                │                                    │
                ▼                                    ▼
┌──────────────────────────────┐     ╔══════════════════════════════╗
│ LayerNorm                    │     ║ RMSNorm                      ║
└───────────────┬──────────────┘     ╚═══════════════╤══════════════╝
                │                                    │
                ▼                                    ▼
┌──────────────────────────────┐     ╔══════════════════════════════╗
│ Multi-head attention         │     ║ GQA + RoPE                   ║
│ (12 heads, no RoPE)          │     ║ (few KV heads)               ║
└───────────────┬──────────────┘     ╚═══════════════╤══════════════╝
                │                                    │
                ▼                                    ▼
┌──────────────────────────────┐     ╔══════════════════════════════╗
│ LayerNorm                    │     ║ RMSNorm                      ║
└───────────────┬──────────────┘     ╚═══════════════╤══════════════╝
                │                                    │
                ▼                                    ▼
┌──────────────────────────────┐     ╔══════════════════════════════╗
│ MLP: GELU                    │     ║ SwiGLU MLP                   ║
│ (2 matrices)                 │     ║ (3 matrices, gated)          ║
└──────────────────────────────┘     ╚══════════════════════════════╝
```

- **RMSNorm:** normalizes by root-mean-square only, no mean subtraction, no bias. Cheaper than LayerNorm.
- **RoPE:** rotates query and key vectors by position-dependent angle instead of adding learned position embeddings. Relative position falls out of dot product, context length not tied to learned table.
- **GQA (grouped-query attention):** several query heads share one key/value head. Llama 3.2 1B has 32 query heads and 8 KV heads, so KV cache 4x smaller than full multi-head attention.
- **SwiGLU:** gated MLP, `down(silu(gate(x)) * up(x))`, three matrices instead of two.

Quantization = separate pass over loaded weights. Weights stored as int8 with a scale per row, and the matmul rounds its activations to int8 too, one scale per block of 128 values, so the inner loop is an integer dot product. Decode bandwidth-bound, so 4x fewer bytes than f32 should give close to 4x faster decode.

```text
               ╔════════════╗    ╔═════════════════╗    ╔═════════════════╗
               ║ Quantize   ║    ║ int8 W          ║    ║ int8 dot (sdot) ║
f32 weights ─▶ ║ (offline)  ║ ─▶ ║ + f32 scales    ║ ─▶ ║ x rounded to i8 ║ ─▶ f32 out
               ╚════════════╝    ╚═════════════════╝    ╚═════════════════╝
```

**Scope**

- Loader for new checkpoint format and `config.json` parsing into model config.
- New `Backend` ops: `rmsnorm`, `rope`, SiLU/SwiGLU, GQA-aware attention.
- **Tokenizer generalization:** Llama 3 and Qwen ship own byte-level BPE vocabulary (about 128K entries for Llama 3), pre-tokenizer pattern, special tokens. Stage 1 code must load these as data.
- int8 quantization of the weights at load time, and of the activations inside each matmul.

**Done when**

- f32 logits match HF within tolerance, same layer-by-layer method as stage 2.
- Chat prompt gives coherent output.
- int8 versus f32: report top-1 agreement or perplexity change, plus tok/s gain. Quantization lossy, so 1e-4 bar does not apply.

**Watch for**

- RoPE pairing: HF Llama weights assume "rotate half" layout (element i pairs with i + d/2), not interleaved pairs. Mixing gives plausible but wrong text.
- Llama 3.x applies extra RoPE frequency scaling for long context. Read `rope_scaling` in `config.json`.
- GQA needs each KV head broadcast to its group of query heads.
- Read `config.json` for remaining deltas (tied embeddings, biases, norm epsilon) instead of assuming.

**Needs:** stage 2 (loader, `Backend`, KV cache), stage 1 generalized. **Feeds:** stage 4, stage 5 (CUDA/Metal kernels and 4-bit weights), stage 6 (model worth driving).

---

## Stage 4: Inference harness traits

**What it is.** Until now generation = hard-coded greedy loop. This stage splits it into small replaceable pieces so sampling, constraints, stopping, multiple users compose instead of tangled into forward pass.

```text
            prompt ids
                 │
                 ▼
╔═════════════════════════════════╗
║ Session                         ║
║ owns KV cache + position        ║◀──┐
║ prefill(prompt), decode(id)     ║   │
╚════════════════╤════════════════╝   │
                 │  logits            │
                 ▼                    │
╔═════════════════════════════════╗   │
║ LogitProcessor chain            ║   │
║ mask / penalise / constrain     ║   │
╚════════════════╤════════════════╝   │
                 │  logits            │ not stopped:
                 ▼                    │
╔═════════════════════════════════╗   │
║ Sampler                         ║   │
║ greedy · temperature · top-k/p  ║   │
╚════════════════╤════════════════╝   │
                 │  next id           │
                 ▼                    │
╔═════════════════════════════════╗   │
║ StopCondition                   ║   │
║ EOS · max tokens · stop text    ║───┘
╚════════════════╤════════════════╝
                 │  stopped
                 ▼
           generated ids
```

- **`Session`:** per-conversation state. Owns KV cache, position, and a reusable logits buffer. `prefill` takes prompt or delta ids (for multi-turn prefix reuse), `decode` takes one id, and `truncate(len)` rolls the cache back to an earlier position; forward steps return `&mut [f32]` logits so processors edit in place without a 608 KiB copy per token.
- **`LogitProcessor`:** edits logits in place before sampling: repetition penalty, banned tokens, grammar masks.
- **`Sampler`:** picks next id: greedy, temperature, top-k, top-p, with seeded RNG so tests reproducible.
- **`StopCondition`:** end of sequence, max tokens, stop strings. Stop strings can span tokens: match on a rolling buffer of recent token bytes. Needs only the id-to-bytes table, immune to characters cut between tokens.

Sessions borrow read-only weights, so many can exist at once. Cheap hook for serving layer later (see [Cross-stage constraints](#cross-stage-constraints)).

```text
╔══════════════════════════╗
║ Session A (KV A)         ║──┐
╚══════════════════════════╝  │   ┌──────────────────────┐
╔══════════════════════════╗  │   │ Model weights        │
║ Session B (KV B)         ║──┼──▶│ (read-only, shared)  │
╚══════════════════════════╝  │   └──────────────────────┘
╔══════════════════════════╗  │
║ Session C (KV C)         ║──┘
╚══════════════════════════╝
```

**One feature on top: grammar-constrained decoding.** Triggered `LogitProcessor` that stays idle during normal text/reasoning, activates on the model's tool-call start token (for example `<tool_call>`), and sets logits of every token that would break the tool schema to negative infinity until the closing tag. Implemented as a Rust finite-state machine for flat JSON tool schemas compiled once against stage 1's id-to-bytes table (byte trie into precomputed per-state bitmasks, ~19 KiB per state for Qwen's 151,936 vocabulary, microseconds per decode step), with optional jump-forward for forced boilerplate runs. In stage 6 this makes tool calls from local models reliable without the complexity of a general context-free parser.

**Done when**

- Stage 2 and 3 greedy output unchanged when run through traits.
- Two interleaved sessions produce same output as same two run separately.
- Incremental multi-turn `prefill` + `truncate` matches fresh full-prompt prefill.
- Constrained output always parses.

**Watch for**

- State belongs to session (KV cache, processor state, RNG), never shared model.
- Design question to settle here: generics versus `dyn` for traits. Per-token virtual call negligible next to forward pass, so favour whichever reads simpler. Leaning: both, by role. Generics for `Backend` (`Model<B: Backend>`, hot path). `dyn` for processors: `Vec<Box<dyn LogitProcessor>>` chains different types. Keep `LogitProcessor` object-safe (no generic methods, no `self` by value); losing that breaks every `dyn` user.
- Raise this stage's [concerns](#concerns-to-raise-during-development) first: tokenizer code vs data (`todo!()` sketch), sampling as a separate call, `Session` return types (`&mut [f32]`) and `Send`, continuous batching, `KvCache` rollback/clone, all-position logits, grammar jump-forward.

**Needs:** stages 1-3. **Feeds:** stage 5 (overlapped CPU masking during GPU forward pass), stage 6 (multi-turn coding sessions and constrained tool calls), stage 7 (serving and speculative decoding).

---

## Stage 5: GPU backends (CUDA in C++ via FFI, ported to Metal) and 4-bit quantization

**What it is.** Move the forward pass onto the GPU in two steps, plus 4-bit group quantization and a 16-bit floating-point KV cache:

1. **Primary (hand-built on a rented NVIDIA GPU): `CudaBackend` (`cuda` crate).** Write CUDA kernels in C++ (`.cu`), compile them into a static library, and call them from the Rust inference engine across an `extern "C"` FFI boundary (Rust drives the forward pass and calls into C++ via `Backend`, rather than C++ reaching back into Rust). This is the core GPU-systems artifact: discrete VRAM management, CUDA streams, Nsight Compute (`ncu`) profiling, and roofline tuning.
2. **Secondary (ported for local Apple Silicon): `MetalBackend` (`metal` crate).** Once the CUDA kernels and op-by-op `CpuBackend` tests are verified, port those kernels over to Metal (AI-assisted translation checked against the exact same `CpuBackend` test suite) so `Qwen2.5-Coder-7B-Instruct` (~4.2 GB at 4-bit) runs fast locally on Apple unified memory for stage 6's coding harness and `mlx-lm` / `llama.cpp` comparisons.

```text
┌────────────────────────────────────────────────────────────────┐
│ Model forward pass (stages 2-3)                                │
└───────────────────────────────┬────────────────────────────────┘
                                │  calls (device handles, one step scope)
                                ▼
┌────────────────────────────────────────────────────────────────┐
│ trait Backend (backend crate)                                  │
│ matmul · rmsnorm · rope · softmax · attention                  │
└───────────────┬────────────────────────────────┬───────────────┘
                ▼                                ▼
  ┌──────────────────────────┐     ╔═════════════════════════════╗
  │ CpuBackend               │     ║ CudaBackend (C++ / CUDA FFI)║
  │ (reference)              │ ◀─▶ ║   └─▶ MetalBackend (port)   ║
  └──────────────────────────┘     ╚═════════════════════════════╝
                 outputs compared op by op in tests
```

**Why `Backend` changes here.** Today's `Backend` takes host slices (`&[f32]`) and returns owned `Vec<f32>`, while `Matrix` holds CPU-packed bytes and `KvCache` appends on the CPU. Behind that host-slice signature, every op would copy across PCIe and synchronize CUDA streams (or submit ~200 Metal command buffers) per decoded token, making the GPU slower than the CPU path. Step 0 of this stage splits `backend` into its own crate and redesigns `Backend` around backend-owned handles (`type Tensor`, `type Weight`, `type Cache`), a per-step scope (`begin_step` / `finish_step`), and optional default fused methods (such as `add_rmsnorm` and fused `rope` + cache append) that `CpuBackend` inherits from its primitives while GPU backends override with single fused kernels. Explicit upload/download at step boundaries lets `CudaBackend` keep weights and KV cache resident in discrete VRAM across stream launches while `MetalBackend` shares unified memory and encodes an entire forward pass into one command buffer, all behind one `Gpt2<B>` and `Llama<B>` implementation verified op-by-op against `CpuBackend`.

**Scope**

- **Crate split and handle-based `Backend`:** move `Backend`, tensor/weight/cache handles, and `CpuBackend` into a `backend` crate so `cuda` and `metal` never depend on model code ([Crate map](#crate-map)).
- **C++ CUDA kernels + Rust FFI (`cuda` crate):** matrix-vector kernel for decode, tiled matrix-matrix kernel for prefill, fused RMSNorm/RoPE/SwiGLU, attention over GPU-resident KV cache. Compiled via `build.rs` (`nvcc`/C++), exposed through a narrow `extern "C"` C ABI (opaque device handles, explicit error codes, stream handle), and wrapped in safe Rust (`Drop` releases device allocations; never unwind panics across FFI).
- **Rollout order (CUDA first, then Metal port):** (1) bring up `CudaBackend` in 32-bit floating-point matching `CpuBackend` within `1e-4`; (2) add 8-bit integer reusing stage 3's verified weights and tune decode to the NVIDIA GPU memory-bandwidth roofline using Nsight Compute (`ncu`); (3) add 4-bit group quantization (symmetric 32-element blocks, `Q4_0`-style) with a tiny scalar CPU dequantizer for unit tests and in-kernel dequantization; (4) port the verified kernels to `MetalBackend` (`metal` crate) against the same `Backend` op-by-op tests so `Qwen2.5-Coder-7B-Instruct` (~4.2 GB) runs locally on Apple unified memory while `0.5B` stays for fast unit and regression tests.
- **Multi-shard loading and quantized weight cache:** support multi-file sharded safetensors checkpoints for `7B` and cache quantized 4-bit weights once on disk so startup stays sub-second.
- **16-bit floating-point KV cache:** halves long-context memory and attention bandwidth before stage 6 feeds multi-kilotoken repository context into a coding session.

**Done when**

- Every `CudaBackend` and `MetalBackend` op matches `CpuBackend` within float32/quantization tolerance in unit tests; full forward pass matches on GPT-2 and Qwen.
- 4-bit accuracy (top-1 agreement and perplexity on `eval_int8`-style benchmark) reported alongside f32 and int8.
- Benchmarks report CPU vs CUDA (and Metal) tok/s, share of the GPU memory-bandwidth roofline (with Nsight Compute metrics on CUDA), and head-to-head numbers against `llama.cpp` (CUDA and Metal) and `mlx-lm` (Metal) on `Qwen2.5-Coder-0.5B` and `Qwen2.5-Coder-7B-Instruct`.

**Watch for**

- Kernel correctness against `CpuBackend` before fusing or tuning block/threadgroup layouts.
- **Rust ↔ C++ FFI hazards:** panics crossing `extern "C"` (UB), mismatched `#[repr(C)]` struct padding, leaked device memory on error paths, host/device pointer mix-ups, and unchecked CUDA error returns.
- **CUDA kernel hazards:** missing stream ordering or synchronization, uncoalesced global memory reads, shared-memory bank conflicts, and silent precision loss in quantization scaling factors.
- **CUDA → Metal port differences:** discrete VRAM + streams vs unified memory + single command-buffer encoding (avoid per-op host stalls), and re-checking tile sizes / occupancy on Metal instead of assuming CUDA tuning transfers directly.

**Needs:** stages 2-4. **Feeds:** stage 6 (fast, capable local coder model), stage 7 (GPU-backed serving or speculative decoding).

---

## Stage 6: Coding harness

**What it is.** Stateful agent control loop around the local model: read task, call constrained tools, inspect verified tool output, repeat until done. Drives stage 4's `Session` and `Sampler` directly (backed by stage 5's fast 4-bit GPU model (Metal port locally, or CUDA on an NVIDIA host)). Starts only after the inference pipeline and local coder model are fast and verified.

```text
              user task
                  │
                  ▼
╔═══════════════════════════════════╗
║ Append-only context builder       ║
║ static prefix + bounded tool      ║◀──┐
║ outputs (rare explicit compact)   ║   │
╚═════════════════╤═════════════════╝   │
                  │  delta ids          │
                  ▼                     │
╔═══════════════════════════════════╗   │
║ Local model (stages 2-5)          ║   │
║ Session + Sampler + grammar mask  ║   │
╚═════════════════╤═════════════════╝   │
                  │  completion         │ result appended
                  ▼                     │
╔═══════════════════════════════════╗   │
║ Parse response                    ║   │
║ tool call or final answer         ║   │
╚═════════════════╤═════════════════╝   │
                  │  tool call          │
                  ▼                     │
╔═══════════════════════════════════╗   │
║ Tool executor + verification      ║   │
║ read · edit · grep · run          ║───┘
╚═══════════════════════════════════╝
```

**Scope**

- **Local model only.** Loop calls stage 4's `Session` and `Sampler` directly over the `Model` trait.
- **Append-only, prefix-stable context:** keep system instructions and tool definitions fixed at positions `0..P` so multi-turn steps only prefill delta tokens and reuse `Session`'s KV cache. Cap every tool result (bytes/lines, keeping head errors + tail) _before_ appending; only run an explicit summarize-and-reset compaction when nearing the context limit instead of deleting middle turns (which shifts RoPE positions and invalidates the cache).
- **Chat template and special tokens** for the local model. Format differs per model; templates live in `tokenizer` (HF ships them in `tokenizer_config.json` with the specials). Decide the stage 1 `allowed_special` policy here so file contents containing special-token strings cannot inject control tokens.
- **Grammar-constrained tool calling:** structured JSON calls enforced at the logit level by stage 4's `LogitProcessor`, rather than relying on prompt formatting instructions.
- **Tools and edit primitives:** small orthogonal set — read file, edit file (exact search-and-replace or whole-file write rather than brittle line-number patches), grep/glob, run command. Writes and shell commands require permission boundaries; malformed or failed tool calls return actionable error text back to the model instead of crashing the loop.
- **Parser-graph tools (candidate, build only after a grep baseline fails):** a standalone index, usable outside the harness, that parses source with Tree-sitter into units (function, type, line span, signature) and call edges. Exposes `find_symbol` (signatures and locations), `callers` (one hop), and `read_symbol` (one unit's lines, not the whole file). Measure first against the grep baseline on the same tasks, comparing tokens used and pass rate. Syntax only, no types, so common names (`new`, `parse`) link falsely.
- **Loop exit and recovery:** stop when the model answers without a tool call, hits a step or token budget cap, or repeats identical failing tool calls (loop detection).
- **Evaluation suite:** fixed set of small, reproducible coding tasks (for example making failing tests pass in toy Rust repos) measuring pass rate, valid tool-call rate, tokens used, and wall time so every harness change is measured rather than guessed.

**Done when**

- Passes the fixed small-task evaluation suite on the 4-bit GPU model (local Metal port), with metrics reported (pass rate, tokens, wall time).
- Multi-turn runs reuse the KV cache prefix instead of re-prefilling history from scratch.
- Never overflows the context window; malformed or failing tool calls recover cleanly in the loop.

**Watch for**

- Token counts must match the model in use (our tokenizer counts every message and tool result).
- Untrusted file/command output containing chat-template special tokens (needs stage 1's `allowed_special` handling).
- Small/medium local models still fail on brittle edit formats and unconstrained syntax — fix the tool primitive and grammar mask before adding prompt prose.

**Needs:** stages 1, 4, and 5. **Feeds:** nothing, top layer.

---

## Stage 7: Stretch options (open)

Optional systems extensions after stage 6 (or whenever wanted once stage 4 exists).

### Option A: Serving layer

axum handler sends each request over channel to one engine loop that owns model and KV caches. Each loop iteration runs one batched decode step over all active sequences, admits new requests (prefill) between steps, retires finished ones. Tokens stream back over SSE.

```text
           clients (HTTP POST)
                    │
                    ▼
┌───────────────────────────────────────┐
│ axum handler                          │
│ one task per request                  │
└───────────────────┬───────────────────┘
                    │  mpsc channel: prompt + reply handle
                    ▼
╔═══════════════════════════════════════╗
║ engine loop (owns Model + KV caches)  ║
║ 1 admit new requests (prefill)        ║◀──┐
║ 2 one batched decode step over        ║   │ next iteration
║   all active sequences                ║   │
║ 3 retire finished sequences           ║───┘
╚═══════════════════╤═══════════════════╝
                    │  per-request token channel
                    ▼
┌───────────────────────────────────────┐
│ SSE stream                            │
│ tokens back to each client            │
└───────────────────────────────────────┘
```

- **Hard parts:** per-sequence KV management (paged KV = advanced version), prefill/decode scheduling, cancellation on client disconnect, streaming-safe decode (UTF-8 character can split across tokens, already planned in stage 1).
- **Crates:** the engine loop = batching scheduler, lives in `inference` (needs KV cache internals). `server` = axum and SSE around it ([Crate map](#crate-map)).
- **Results to report:** aggregate tok/s at 1, 4, 16 concurrent requests, time to first token, p99 inter-token latency, static vs continuous batching.

### Option B: Speculative decoding

Small draft model proposes tokens, big model verifies them in one pass, roughly 1.5-2x faster with identical output. Needs two models sharing tokenizer, sits on top of `Sampler` and `Session`. Check available RAM first.

Cheaper first variant: prompt lookup decoding. No draft model: match the last few generated tokens against the prompt and propose the tokens that followed there, then verify in one pass. Code edits copy existing code verbatim, so it suits stage 6. It needs the stage 4 hooks: `KvCache` rollback and logits for all verified positions ([concerns](#concerns-to-raise-during-development)).

---

## Stage 7: Graph IR and operator fusion (optional)

**What it is.** Today each op = separate `Backend` call that writes its output to memory for next op to read back. Fusion = one kernel doing several ops. This stage describes model as graph, rewrites graph, runs result. Needs stage 5.

```text
┌────────────┐    ╔══════════╗    ╔═════════════╗    ┌──────────────┐
│ Model code │ ─▶ ║ Graph IR ║ ─▶ ║ Fusion pass ║ ─▶ │ CudaBackend  │
└────────────┘    ╚══════════╝    ╚═════════════╝    └──────────────┘
```

**Check before starting.** Profile GPU (CUDA / Metal) prefill and decode per op. Build only if non-matmul ops plus dispatch overhead take meaningful share of time. On CPU decode share is small ([Performance ceiling](DEVELOPMENT_NOTES.md#performance-ceiling)).

**Scope**

- Intermediate representation: list of ops, each value defined once (static single assignment), built from Rust model code.
- One pass first: fuse root mean square normalization, residual add and SwiGLU with their neighbours.
- Lower fused ops to CUDA kernels (only port fused ops to Metal if local profiling justifies maintaining both).

**Done when**

- Fused logits match unfused within tolerance.
- Report dispatches per token and tok/s, fused vs unfused.

**Left out**

- PyTorch FX or ONNX import: model already lives in Rust.
- 8-bit floating-point weights: out of scope for now (no hardware support on Apple M3 for the local Metal port; revisit only on Ada/Hopper NVIDIA hosts).
- Dead-code elimination, algebraic simplification: hand-built graph has little to remove. Matter for imported graphs.
- 4-bit weights: separate quantization work, needs no graph.

---

## Crate map

Workspace under `crates/`, split by side, not stage. Text side (`tokenizer`) and ids side (`inference`) meet only in crates using both. Model side (`inference`) and hardware side (`backend`, `cuda`, `metal`) meet only at the `Backend` trait. These boundaries sit where data representation changes, so they survive plan changes.

- New crate when dependencies, platform or artifact kind change, and only once a second consumer or implementation exists. Until then a module; promoting later is a `git mv`.
- Every boundary is a public API to maintain. Return types are the real commitment: arguments can loosen later (`Vec<Vec<u8>>` to `impl IntoIterator<Item = impl AsRef<[u8]>>`) without breaking callers, return types cannot.
- `inference` never depends on `tokenizer`. Stage 4 needs only tokenizer data (id-to-bytes table, end-of-sequence id), passed in at construction.

| Crate                     | Stage               | Holds                                                                                                                                                                                                                                                                                                          | Why a separate crate                                                                                                                                     |
| ------------------------- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tokenizer` (exists)      | 1, 3, 6             | Text side: trainer, encoder, decoder, specials, GPT-2 and `tokenizer.json` loaders, Qwen's ChatML prompt, baselines. Later: id-to-bytes table, other chat templates                                                                                                                                            | Foundation. Only `fancy-regex`, plus `serde_json` for `tokenizer.json`                                                                                   |
| `tokenizer-cli` (exists)  | 1                   | Demo and comparison report                                                                                                                                                                                                                                                                                     | Binary, display only                                                                                                                                     |
| `inference`               | 2, 3, 4, 7A         | Ids side: safetensors loader, GPT-2 and Llama forward passes, KV cache, int8, `Session`, `Sampler`, `LogitProcessor`, `StopCondition` (byte-matched stop strings), grammar masks, generate loop (ids in, ids out), later the batching scheduler. `Backend` and `CpuBackend` as a module until `backend` splits | No tokenizer dependency. Ids in and out is also what tok/s benchmarks measure                                                                            |
| `backend`                 | 5                   | `Backend` trait (handle-based), tensor/weight/cache types, `CpuBackend`, split from `inference` when GPU backends start                                                                                                                                                                     | `inference`, `cuda`, and `metal` depend on it, not on each other: model edits do not rebuild GPU crates, and CUDA/Metal tests compare against `CpuBackend` without model code    |
| `cuda`                    | 5                   | `CudaBackend` (C++ CUDA `.cu` kernels, `build.rs`, `extern "C"` FFI wrapper, 4-bit dequantization, f16 KV cache)                                                                                                                                                                             | `unsafe`, C++/CUDA toolchain (`nvcc`), NVIDIA hosts only. Depends on `backend` only                                                                                                |
| `metal`                   | 5                   | `MetalBackend` (Metal shaders ported from `cuda`, 4-bit dequantization, f16 KV cache)                                                                                                                                                                                                        | `unsafe`, Metal bindings, shaders, macOS only. Depends on `backend` only                                                                                                           |
| `harness`                 | 6                   | Append-only context builder, tool-call parsing, tools, evaluation suite, agent loop.                                                                                                                                                                                                                           | Uses `tokenizer` and `inference`. Agent code stays out of the inference path                                                                             |
| `server`                  | 7A                  | axum handler, request channel, SSE                                                                                                                                                                                                                                                                             | Uses `tokenizer` and `inference`. Async runtime. Batching scheduler stays in `inference` (needs KV internals)                                            |
| Grammar (unnamed)         | 4, only if it grows | Grammar compiler, token-mask engine                                                                                                                                                                                                                                                                            | Needs neither model nor tokenizer, like llguidance's separate [`toktrie`](https://docs.rs/toktrie)                                                       |
| Python bindings (unnamed) | any                 | PyO3 wrapper for benchmarking (see README)                                                                                                                                                                                                                                                                     | `cdylib` and pyo3                                                                                                                                        |

```text
                 backend   (Backend trait, tensor/cache handles, CpuBackend)
              ▲     ▲     ▲
              │     │     │
      inference   cuda   metal   (stage 5: CUDA C++ FFI -> Metal port)
              ▲
              │
tokenizer-cli · harness · server   (encode, run inference, streaming decode)
              │
              ▼
          tokenizer
```

Arrows point at the dependency. `inference` and `tokenizer` never point at each other.

Stage 2 and 3 demos and benchmarks go in `inference/examples/` with `tokenizer` as a dev-dependency: library stays tokenizer-free, bacon's `ex` job runs them.

Not planned: `engine` crate (shared text layer between `inference` and consumers). Create only if text wiring repeated in `harness` and `server` grows past a few calls. Streaming decode and chat templates live in `tokenizer`, so it should not.

**Why `inference` is tokenizer-free.** Stage 4 needs the tokenizer's data, not its code. Grammar masks come from token bytes (llguidance builds masks from a trie over vocab bytes). Stop strings match on bytes. End-of-sequence id comes from model config. Only prompt encoding and display decoding need tokenizer code, done by the consumer, as in [vLLM V1](https://docs.vllm.ai/en/latest/design/arch_overview/): engine core returns ids, API server process tokenizes and detokenizes. If that finding is wrong, the split changes: see [Concerns to raise](#concerns-to-raise-during-development).

### Concerns to raise during development

Where the crate map rests on a prediction. Raise each when its stage starts, before building on it. Delete a row once it is resolved.

| Stage       | Concern                                                                                                                                                                            | If it goes the other way                                                                                                                                            |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1           | Id-to-bytes table missing (stage 1 open decisions)                                                                                                                                 | Streaming decode, grammar masks, stop strings wait on it                                                                                                            |
| 4, at start | Does any stage 4 piece need tokenizer code, not just data? Sketch structs and signatures with `todo!()` bodies first; `cargo check` shows a missing dependency before logic exists | The tokenizer-free split breaks; revisit adding a `tokenizer` dependency or an `engine` crate                                                                       |
| 4           | Sampling stays a separate call after the forward pass, not inside a `Session` step                                                                                                 | Folding it in blocks the stage 5 overlap: [XGrammar](https://arxiv.org/abs/2411.15100) builds the mask on CPU during the GPU forward pass, waiting only at sampling |
| 4           | `Session` return types are the commitment. Logits as reusable `&mut [f32]` owned by `Session`; processors edit in place and callers can `.to_vec()`                                | Owned-to-borrowed later breaks every caller; `&[f32]` forces a 608 KiB copy per token before `LogitProcessor` runs                                                  |
| 4           | `Session` stays `Send`: compile-only `fn assert_send<T: Send>() {}` test                                                                                                           | A private `Rc` or `RefCell` drops `Send` silently; `server` breaks at stage 7A                                                                                      |
| 4, 7A       | Does `Session`'s API survive continuous batching? Stepping many sessions in one forward pass needs KV internals                                                                    | Scheduler goes in `inference`. If `Session` cannot express batching, rework before stage 6 builds on it                                                             |
| 4           | Grammar code size                                                                                                                                                                  | Own crate if large                                                                                                                                                  |
| 4           | `KvCache` rollback and cloning (`truncate(len)`, `Clone`)                                                                                                                          | Append-only cache blocks single-user prefix reuse across stage 6 coding turns, forked worker sessions, and speculative rollback without adding paged blocks         |
| 4           | `Session` returning logits for all `k` new tokens on demand, not only the last row                                                                                                 | Speculative verification (such as Prompt Lookup Decoding) needs logits at every verified position in one pass                                                       |
| 4           | Grammar jump-forward hook (optional forced byte run outside `LogitProcessor`)                                                                                                      | Mask-only `LogitProcessor` decodes fixed tool-call syntax one token at a time instead of prefilling forced runs in one shot                                         |
| 5, at start | `backend` split and handle-based `Backend` redesign (`type Tensor`, `type Weight`, `type Cache`)                                                                                   | Keeping today's `&[f32] -> Vec<f32>` trait forces per-op host/device copies and stream syncs on CUDA (~200 command-buffer stalls on Metal) per token, making GPU slower than CPU |
| 5, at start | C++/CUDA build isolation and C ABI boundary (`cuda` crate excluded/gated on macOS; opaque device handles, explicit error codes, no panics across `extern "C"`)                     | Unconditional `nvcc` build scripts break local macOS builds, and unwinding or mismatched structs across `extern "C"` cause undefined behavior                                      |
| 6, 7A       | Text wiring repeated in `harness` and `server`                                                                                                                                     | `engine` if past a few calls                                                                                                                                        |

---

## Cross-stage constraints

| Constraint                                                                                                                                       | Set in  | Pays off in     | Why                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------------------------------------ | ------- | --------------- | ---------------------------------------------------------------------------------------------------- |
| Tensor ops (matmul, RMSNorm, RoPE, softmax, attention) behind `Backend` trait. CPU path stays correctness reference (logits within ~1e-4 of HF). | Stage 2 | Stage 5 (CUDA / Metal) | GPU backend must be swappable and checkable against CPU one (trait moves to device handles in 5).    |
| `Session` supports many concurrent sessions, incremental delta prefill, and `truncate` from start.                                               | Stage 4 | Stages 6, 7     | Prefix reuse across coding turns, forked workers, serving, and speculative rollback without rewrite. |
| Tokenizer takes vocabulary, merges, pre-tokenizer pattern as data, not constants.                                                                | Stage 1 | Stage 3         | Llama 3 and Qwen ship own.                                                                           |
| Tokenizer exposes id-to-bytes table, streaming-safe decode, and `allowed_special` policy before untrusted input.                                 | Stage 1 | Stages 4, 6, 7  | Grammar masks, stop strings, SSE streaming, and safe tool-output tokenization.                       |
| Reference tokenizers and models = test oracles only, never in code path under test.                                                              | All     | All             | Keeps from-scratch rule honest.                                                                      |
| `inference` never depends on `tokenizer`; takes id-to-bytes table and end-of-sequence id as data.                                                | Stage 2 | Stages 4, 5     | Tokenizer edits never rebuild model, `cuda`, or `metal`.                                             |
| Sampling is a separate call after the forward pass.                                                                                              | Stage 4 | Stage 5         | CPU builds grammar mask during GPU forward pass.                                                     |
