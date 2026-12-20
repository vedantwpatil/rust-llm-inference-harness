use inference::{
    gpt2::{self, KvCache},
    ops, safetensors,
};
use std::{env, fs, path::Path, process, time::Instant};
use tokenizer::Tokenizer;

const MODEL_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/gpt2/model.safetensors");
const MERGES_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../tokenizer/data/gpt2/merges.txt"
);
const BENCH_PROMPT: &str = "The Rust programming language gives developers low-level control over memory layout and performance without sacrificing safety, making it a strong choice for systems and machine learning infrastructure.";

fn argmax(scores: &[f32]) -> usize {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

fn main() {
    let decode_tokens: usize = env::args()
        .nth(1)
        .map(|s| {
            s.parse().unwrap_or_else(|_| {
                eprintln!("invalid decode_tokens: {s}");
                process::exit(1);
            })
        })
        .unwrap_or(20);

    if decode_tokens == 0 {
        eprintln!("decode_tokens must be at least 1");
        process::exit(1);
    }

    let model_path = Path::new(MODEL_PATH);
    if !model_path.exists() {
        eprintln!("missing model weights at {MODEL_PATH}");
        process::exit(1);
    }
    let merges_txt = fs::read_to_string(MERGES_PATH).unwrap_or_else(|e| {
        eprintln!("failed to read {MERGES_PATH}: {e}");
        process::exit(1);
    });

    let tok = Tokenizer::from_gpt2_merges(&merges_txt);
    let weights = gpt2::prepare_weights(safetensors::load(model_path));
    let prompt_ids = tok.encode(BENCH_PROMPT);
    let max_ctx = weights["wpe.weight"].0[0];
    assert!(prompt_ids.len() + decode_tokens <= max_ctx);

    let (wte_shape, wte) = &weights["wte.weight"];
    let vocab = wte_shape[0];
    let width = wte_shape[1];

    // Approximate weight bytes read per decode step (exclude unused masks and full wpe table).
    let weight_bytes: usize = weights
        .iter()
        .filter(|(name, _)| !name.ends_with(".attn.bias") && name.as_str() != "wpe.weight")
        .map(|(_, (_, values))| values.len() * size_of::<f32>())
        .sum();

    let mut cache = KvCache::new(12);

    let prefill_start = Instant::now();
    let hidden = gpt2::forward_hidden(&weights, &prompt_ids, &mut cache);
    let last = &hidden[hidden.len() - width..];
    let scores = ops::matmul_transposed(last, wte, width, vocab, None);
    let mut next_id = argmax(&scores) as u32;
    let prefill_time = prefill_start.elapsed();

    let decode_start = Instant::now();
    for _ in 0..decode_tokens {
        let hidden = gpt2::forward_hidden(&weights, std::slice::from_ref(&next_id), &mut cache);
        let scores = ops::matmul_transposed(&hidden, wte, width, vocab, None);
        next_id = argmax(&scores) as u32;
    }
    let decode_time = decode_start.elapsed();

    let prefill_ms = prefill_time.as_secs_f64() * 1e3;
    let prefill_tok_s = prompt_ids.len() as f64 / prefill_time.as_secs_f64();
    let decode_ms = decode_time.as_secs_f64() * 1e3;
    let decode_tok_s = decode_tokens as f64 / decode_time.as_secs_f64();
    let weights_mb = weight_bytes as f64 / 1e6;
    let effective_gb_s = (weight_bytes as f64 * decode_tokens as f64) / decode_time.as_secs_f64() / 1e9;

    println!("prompt_tokens   {:<10}  prefill_ms      {prefill_ms:.2}", prompt_ids.len());
    println!("prefill_tok_s   {prefill_tok_s:<10.2}");
    println!("decode_tokens   {decode_tokens:<10}  decode_ms       {decode_ms:.2}");
    println!("decode_tok_s    {decode_tok_s:<10.2}");
    println!("weights_mb      {weights_mb:<10.2}  effective_gb_s  {effective_gb_s:.3}");
}
