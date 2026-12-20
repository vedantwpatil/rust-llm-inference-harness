# Benchmarks and Performance

Human Authored, AI cleanup/Co-author

Measured baselines, optimization progression, and hardware ceiling analysis. Design and implementation reasoning: [DEVELOPMENT_NOTES.md](DEVELOPMENT_NOTES.md). Forward plan: [ROADMAP.md](ROADMAP.md).

## Stage 1: Tokenizer benchmarks

`bench_encode_mixed_text` and `bench_encode_one_long_chunk` in `crates/tokenizer/src/tests.rs` are `#[ignore]`d and check token count and id hash against tiktoken (`String`-based `encode_chunk` baseline):

- 60 kilobytes of mixed text: 10.4 milliseconds (5.75 megabytes per second, 2.1 million tokens per second).
- One 4000-byte chunk: 137.9 milliseconds (0.03 megabytes per second), ~200× slower per byte because cost grows with chunk length squared.

## Stage 2: GPT-2 on the CPU

### From-scratch rebuild progression

Measured on 1 core via `cargo run --release -p inference --example bench` (31-token prompt, 20 decoded tokens, 494.61 megabytes of weights read per decode step):

| Stage                                                                  | Prefill (tokens/sec) | Decode (tokens/sec) | Effective decode bandwidth |
| ---------------------------------------------------------------------- | -------------------- | ------------------- | -------------------------- |
| Naive scalar `[in, out]` matmul + key-value cache (1 core)             | 15.70                | 10.86               | 5.37 GB/s                  |
| Transposed `[out, in]` matmul + key-value cache (1 core)               | 17.54                | 12.56               | 6.21 GB/s                  |
| 8-accumulator `dot` + transposed `[out, in]` matmul (1 core)           | 137.79               | 96.88               | 47.92 GB/s                 |
| 16-accumulator `dot` (inlined, half-scalar regression) (1 core)        | 106.75               | 71.31               | 35.27 GB/s                 |
| 16-accumulator `dot` (`#[inline(never)]`) + transposed matmul (1 core) | 170.09               | 109.10              | 53.96 GB/s                 |

- **Why multiple accumulators jumped ~8× on 1 core:** `.sum()` forces adding 32-bit floating-point numbers strictly one by one from left to right. The compiler multiplied 4 numbers at once, then unpacked them into 16 single-number additions all waiting on the same running total (~97% of runtime spent waiting). Keeping 8 or 16 separate running totals (`chunks_exact`) lets 1 core add 2 or 4 groups of 4 numbers at the same time (multiply and add stay separate instructions unless `f32::mul_add` is called explicitly).
- **Why 16 peaked and needed `#[inline(never)]`:** in `dot_bench` (3,072 numbers inside level-1 cache), 16 accumulators peaked near 40 billion math operations per second (~13–14× faster than `.sum()`), while 32–128 got slower once cache reads saturated and register slots filled up (each core has 32 vector registers). In `bench`, merging (inlining) `dot` into `matmul_transposed` tripped the compiler's auto-vectorizer so half of every 16-number chunk fell back to 1-at-a-time additions; adding `#[inline(never)]` compiled `dot` on its own cleanly (3-run median `170.09` prefill / `109.10` decode tokens per second; range `164.97–174.80` / `105.63–118.15`, `52.24–58.44` gigabytes per second).
- **Why decode rose ~13% over 8 accumulators (not 1.66×):** once the addition stall is gone, single-core main-memory bandwidth (`53.96` gigabytes per second toward the ~83 gigabytes per second single-thread ceiling) becomes the bottleneck.

Interactive walkthrough: [live visualizer](https://vedantwpatil.github.io/rust-llm-inference-harness/visuals/single_core_pipeline.html) ([local file](visuals/single_core_pipeline.html)) — step through clock cycles and dependency chains in a browser.

### Stage 2 speed and roofline

Decode reads every weight once per token (~2 math operations per byte), making it limited by memory speed (`tokens/sec = memory bandwidth / bytes read per token`): 494 megabytes of 32-bit floating-point weights (the word token embedding table, `wte`, counts once as the output projection) plus ~10 megabytes of key-value cache at 100 tokens.

- **Measured bandwidth vs spec sheet:** M3 Max lists 300 gigabytes per second total, but streaming through processor cores tops out at 110–127 gigabytes per second (mostly reached by 4 threads). `bench` measures this ceiling each run (best of 20 passes over 1 gigabyte using `dot`; against 300 gigabytes per second the ceiling would be an unreachable ~600 tokens per second).
- **Why `Pool` replaced rayon:** decode runs ~60 tiny parallel regions per token; an empty rayon region costs 16–19 microseconds on 4 threads, ~45 microseconds on 8, and over 100 microseconds on 14 when workers fall asleep. `Pool` spins workers ~200 microseconds after a region before sleeping, keeping back-to-back steps awake at the cost of brief idle CPU burn.
- **Thread counts (M3 Max: 10 performance cores and 4 efficiency cores, `INFERENCE_THREADS` override):** slower efficiency cores hold back the whole step (all 14 cores decode 17% slower than 8); decode runs on 8 threads (`DECODE_THREADS`, 10 is 5% slower); compute-heavy prefill runs 13% faster on all 10 (`Pool::run_width` limits narrow steps so idle spinning doesn't cost decode 2.5%).
- **Kernel (`tile<R, T, U>`):** multiplies `R` weight rows × `T` input rows with `U` independent vector accumulators (`R * T * U` out of 32 vector registers). On 1 core in cache, `4,4,1` hits ~113 of ~128 billion math operations per second, and `4,1,4` hits ~64:
  - `4,4,1` — prefill, 4 tokens at once (loaded weights and inputs are reused across a 4×4 tile).
  - `4,1,4` — decode and leftover tokens (no token reuse; 4 rows × 4 accumulators keep memory reads streaming).
  - `1,1,4` — `dot`, leftover weight rows, and attention.
- **Where a token goes & open work:** timing each step caught single-number `gelu` (~1/3 of prefill) and serial `[n_out][t] -> [t][n_out]` transpose (~1/3 of the remainder), both now parallelized. Still serial: residual adds and a fresh `Vec` allocation per call.

**Results** (103-token prompt, median run, 8 threads except last row; ceiling measured per run):

| Version                                                                          | Prefill (tokens/sec) | Decode (tokens/sec) | Decode share of ceiling |
| -------------------------------------------------------------------------------- | -------------------- | ------------------- | ----------------------- |
| rayon, 8-accumulator `dot`                                                       | 705                  | 121                 | ~50%                    |
| spinning pool, tiled vector kernels                                              | ~1200                | ~177                | 75%                     |
| plus parallel `gelu` and transpose                                               | ~2600                | ~185 to 193         | ~75%                    |
| plus the [performance-ceiling work](#performance-ceiling), prefill on 10 threads | ~3800                | ~215                | ~85%                    |

Prefill reaches ~440 billion math operations per second (17.5 billion total in ~40 milliseconds); decode matrix multiplies stream at ~107 of ~120 gigabytes per second, with `gelu` and attention at ~0.3 milliseconds each out of 5.3 milliseconds.

## Stage 3: Llama-style model and int8

Prefill pushes 101 tokens through 358 million matrix-multiplied parameters (72 billion math operations — 4× GPT-2 per token):

| 10 performance cores, decode on 8            | Prefill (tokens/sec) | Decode (tokens/sec) | Decode share of ceiling |
| -------------------------------------------- | -------------------- | ------------------- | ----------------------- |
| GPT-2, 32-bit float, 103 tokens              | ~3800                | ~215                | ~85%                    |
| Qwen2.5-Coder-0.5B, 32-bit float, 101 tokens | ~1000                | 56                  | ~86%                    |
| Qwen2.5-Coder-0.5B, 8-bit int, 101 tokens    | ~2500                | 205                 | ~80%                    |

`crates/inference/scripts/compare.py` checks 32-bit float Qwen token parity against llama.cpp and candle on CPU; 8-bit int isn't directly comparable (llama.cpp and candle scale every 32 weights via `Q8_0`, whereas this engine stores one weight scale per row and one input scale per 128 values). mlx-lm runs on GPU.

### Performance ceiling

Measured on this M3 Max (`ceilings` for bare loops and memory, `bench` for full-model breakdown):

| Hardware limit (M3 Max)                 | Measured                                                                                 |
| --------------------------------------- | ---------------------------------------------------------------------------------------- |
| Memory read (2+ threads / 1 thread)     | 125–128 GB/s / 83 GB/s                                                                   |
| 32-bit float fused multiply-add         | 120 billion ops/sec per thread, 1140 on 10 threads                                       |
| 8-bit int dot instruction (`sdot`)      | 481 billion ops/sec per thread, 4570 on 10 (95% scaling; matrix `smmla` measures same)   |
| Cold slice streamed per parallel step   | 0.8 MB: 59–78 GB/s, 1 MB: 66–100, 4.4 MB: 103–117, 8.8 MB: 110–123 (4–10 threads)        |
| Empty parallel region overhead          | 0.3 µs (4 threads), 2.8 µs (8), 3.3 µs (10)                                              |

- **Decode, Qwen 8-bit int (5.0 milliseconds vs 3.9 milliseconds ceiling — 1.1 millisecond gap):**
  - ~0.5 milliseconds from small matrices under ~4 megabytes (attention output projection 0.8 megabytes at 57 gigabytes per second; query, key, and value projection 1.0 megabyte at 74 gigabytes per second; summing per-size ceilings gives 4.35 milliseconds).
  - ~0.1 milliseconds from uneven task sizes (4.48 milliseconds measured matrix multiplies; 8.8-megabyte feed-forward matrix hits 118 gigabytes per second, 137-megabyte logits table hits 124).
  - ~0.5 milliseconds from non-matrix ops: attention 0.30 milliseconds (24 steps of 14 heads, ~12 microseconds each), plus norms, `swiglu`, `rope`, and residual adds. (32-bit float Qwen and GPT-2 follow the same split at 86% and 85%.)

- **Prefill, Qwen 8-bit int (40 milliseconds for 101 tokens; 72 billion layer math ops):**

| Step                                          | Time (layer matrix multiplies)   |
| --------------------------------------------- | -------------------------------- |
| Peak `sdot` rate (10 threads)                 | 15.8 ms                          |
| 4×4 tile in level-1 cache (10 threads)        | 25.9 ms (280B ops/sec/thread)    |
| Measured `CpuBackend::matmul`                 | 32.6 ms (2220B ops/sec total)    |

  - Peak → tile: each 128-value block runs 128 `sdot` instructions plus 64 loads and ~36 scaling/collapse instructions; loads and `sdot` alone reach 386 billion ops/sec per thread, so per-block scaling for accuracy costs 20–25%.
  - Tile → measured: large matrices hit 87–89% (2430–2480 billion ops/sec), while the two small ones hit 56–61% (1560–1720 billion ops/sec) from 3-step quantization overhead and leftover tail work.
  - Everything outside layer matrix multiplies (~7.4 milliseconds): logits projection 1.1 milliseconds (124 gigabytes per second), attention 2.6, `swiglu` 1.6 (11.8 million `exp` and divisions), `rmsnorm` 0.5, `rope` 0.7, copies and residuals 1.1. Claiming a task costs ~120 nanoseconds; 14 `(query, head)` pairs per task is optimal.

- **What helped:** fast vector `exp`; sizing decode work by bytes (~256 kilobytes hits ~105 gigabytes per second vs 80 at 14 kilobytes); writing output strips straight into `[t][n_out]`; collapsing lanes at the end of `tile_q8` (avoids spilling past 32 vector registers); prefill across all 10 performance cores.
- **Tried and dropped:** matrix instruction `smmla` (same speed plus repacking); element-wise `sdot` (needs 16 accumulators plus cleanup adds); one scale per token (-2.5 points top-1 agreement); 256-value blocks (slower at 322 vs 352 billion ops/sec per thread); manual prefetch `prfm` (stalls the miss queue); thread priority hints.
- **Remaining CPU room (~a few percent each):** background-thread weight prefetch (<=5% decode), packed 32-bit float layout (<=3% decode), fusing input quantization into the previous step (~1 millisecond prefill), prefill-only attention kernel (~0.8 milliseconds). Past this requires the GPU backend in [ROADMAP.md](ROADMAP.md).
