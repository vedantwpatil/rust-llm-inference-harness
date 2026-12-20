# Rust LLM Inference Harness

An LLM inference stack built from scratch in Rust: byte-level BPE tokenizer, GPT-2 and Llama-style models on CPU, an inference harness, and a local coding harness on top.

Stage 1 (byte-level BPE tokenizer) is complete. Currently in Stage 2 building and optimizing GPT-2 on CPU: safetensors loading, the 12-layer forward pass with a key-value cache, transposed weights, and a single-core multi-accumulator dot product are working; multi-core threading and the `Backend` trait are up next before moving to Llama-style models.

- Tokenizer analysis: [docs/RESEARCH.md](./docs/RESEARCH.md)
- Benchmarks and optimization notes (with [live single-core pipeline visualizer](https://vedantwpatil.github.io/rust-llm-inference-harness/visuals/single_core_pipeline.html)): [docs/BENCH.md](./docs/BENCH.md)
- Design notes: [docs/DEVELOPMENT_NOTES.md](./docs/DEVELOPMENT_NOTES.md)
- Development plan and next steps (AI assisted): [docs/ROADMAP.md](./docs/ROADMAP.md)

## Layout

Cargo workspace, one crate per layer of the stack. Today on `main`:

- `crates/tokenizer`: byte-level BPE trainer, encoder, decoder (including streaming UTF-8 decoding), GPT-2 merges loader, naive char/word/byte baselines, tests, and the tiktoken oracle fixture generator (`crates/tokenizer/scripts/gen_oracle.py`).
- `crates/tokenizer-cli`: demo CLI for training and encoding with the tokenizer.
- `crates/inference`: GPT-2 (124M) on a single CPU core — safetensors weight loader (`safetensors.rs`), math ops (`ops.rs`: transposed matrix multiply, cached causal attention, 16-accumulator `dot`), and 12-layer forward pass with greedy decoding (`gpt2.rs`), verified against PyTorch/transformers reference fixtures (`crates/inference/scripts/gen_reference.py`).

## Running

```sh
cargo test
cargo test --release bench_ -- --ignored --nocapture
cargo run -p tokenizer-cli -- "your prompt here"
cargo run --release -p inference --example chat -- "your prompt here"
cargo run --release -p inference --example bench
cargo run --release -p inference --example dot_bench
```

- `chat`: streams a greedy GPT-2 reply from a prompt.
- `bench`: measures GPT-2 prefill speed, decode speed, and effective decode memory bandwidth.
- `dot_bench`: single-core dot-product microbenchmark comparing `.sum()`, 4/8/16 accumulators, and `mul_add`.

## Overview

Built multiple baseline tokenizers (character, byte, word) before implementing a [BPE](./docs/RESEARCH.md#bpe-byte-pair-encoding) tokenizer from scratch.

The main goal of this is to be able to learn about how the inference pipeline works in a lot of common machine learning pipelines. The way that we'll learn this is by first creating a tokenizer, then creating the respective components around the tokenizer to feed into a model to do inference and then finally use this inference pipeline to create my own harness. Everything should be created from scratch and in rust with writing some bindings to python to be able to call some of the crates for performance testing against other inference pipelines.

Docs are AI assisted with the relevant blog posts linked
