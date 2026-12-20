use inference::{
    gpt2::{self, KvCache},
    ops, safetensors,
};
use std::{
    env, fs,
    io::{self, Write},
    path::Path,
    process,
};
use tokenizer::{ENDOFTEXT, Tokenizer};

const MODEL_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/gpt2/model.safetensors");
const MERGES_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../tokenizer/data/gpt2/merges.txt"
);

fn argmax(scores: &[f32]) -> usize {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

fn main() {
    let prompt = env::args()
        .nth(1)
        .unwrap_or_else(|| "The capital of France is".to_string());
    let max_new_tokens: usize = env::args()
        .nth(2)
        .map(|s| {
            s.parse().unwrap_or_else(|_| {
                eprintln!("invalid max_new_tokens: {s}");
                process::exit(1);
            })
        })
        .unwrap_or(30);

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

    let prompt_ids = tok.encode(&prompt);
    if prompt_ids.is_empty() {
        eprintln!("prompt must encode to at least one token");
        process::exit(1);
    }

    let max_ctx = weights["wpe.weight"].0[0];
    if prompt_ids.len() + max_new_tokens > max_ctx {
        eprintln!(
            "prompt ({}) + max_new_tokens ({max_new_tokens}) exceeds context window ({max_ctx})",
            prompt_ids.len()
        );
        process::exit(1);
    }

    print!("{prompt}");
    io::stdout().flush().unwrap();

    let (wte_shape, wte) = &weights["wte.weight"];
    let vocab = wte_shape[0];
    let width = wte_shape[1];
    let eos = tok.encode(ENDOFTEXT)[0];

    let mut cache = KvCache::new(12);
    let mut pending = Vec::new();
    let mut last_token = 0;

    for step in 0..max_new_tokens {
        let input: &[u32] = if step == 0 {
            &prompt_ids
        } else {
            std::slice::from_ref(&last_token)
        };
        let hidden = gpt2::forward_hidden(&weights, input, &mut cache);
        let last = &hidden[hidden.len() - width..];
        let scores = ops::matmul_transposed(last, wte, width, vocab, None);
        let next_id = argmax(&scores) as u32;
        if next_id == eos {
            break;
        }
        let text = tok.decode_stream(next_id, &mut pending).unwrap();
        print!("{text}");
        io::stdout().flush().unwrap();
        last_token = next_id;
    }
    println!();
}
