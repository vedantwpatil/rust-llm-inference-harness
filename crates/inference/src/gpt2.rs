use crate::{ops, safetensors::Tensors};

#[derive(Default)]
pub struct LayerCache {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

pub struct KvCache {
    layers: Vec<LayerCache>,
}

impl KvCache {
    pub fn new(n_layers: usize) -> Self {
        Self {
            layers: (0..n_layers).map(|_| LayerCache::default()).collect(),
        }
    }

    pub fn past_len(&self, width: usize) -> usize {
        assert!(!self.layers.is_empty());
        self.layers[0].keys.len() / width
    }
}

fn layer_values<'a>(weights: &'a Tensors, layer: usize, name: &str) -> &'a [f32] {
    &weights[&format!("h.{layer}.{name}")].1
}

pub fn transformer_block(
    input: &[f32],
    weights: &Tensors,
    layer: usize,
    cache: &mut LayerCache,
) -> Vec<f32> {
    let epsilon = 1e-5;
    let n_heads = 12;

    let ln_1_weight = layer_values(weights, layer, "ln_1.weight");
    let ln_1_bias = layer_values(weights, layer, "ln_1.bias");
    let width = ln_1_weight.len();
    let ln_1 = ops::normalize_layer(input, ln_1_weight, ln_1_bias, epsilon);

    let attn_weight = layer_values(weights, layer, "attn.c_attn.weight");
    let attn_bias = layer_values(weights, layer, "attn.c_attn.bias");
    let qkv = ops::matmul_transposed(&ln_1, attn_weight, width, 3 * width, Some(attn_bias));
    let attn =
        ops::causal_attention_cached(&qkv, &mut cache.keys, &mut cache.values, width, n_heads);

    let attn_proj_weight = layer_values(weights, layer, "attn.c_proj.weight");
    let attn_proj_bias = layer_values(weights, layer, "attn.c_proj.bias");
    let attn_out =
        ops::matmul_transposed(&attn, attn_proj_weight, width, width, Some(attn_proj_bias));
    let after_attn = ops::add(input, &attn_out);

    let ln_2_weight = layer_values(weights, layer, "ln_2.weight");
    let ln_2_bias = layer_values(weights, layer, "ln_2.bias");
    let ln_2 = ops::normalize_layer(&after_attn, ln_2_weight, ln_2_bias, epsilon);

    let (mlp_fc_shape, mlp_fc_weight) = &weights[&format!("h.{layer}.mlp.c_fc.weight")];
    let mlp_fc_bias = layer_values(weights, layer, "mlp.c_fc.bias");
    let hidden = mlp_fc_shape[0];
    let up = ops::matmul_transposed(&ln_2, mlp_fc_weight, width, hidden, Some(mlp_fc_bias));
    let act = ops::gelu(&up);

    let mlp_proj_weight = layer_values(weights, layer, "mlp.c_proj.weight");
    let mlp_proj_bias = layer_values(weights, layer, "mlp.c_proj.bias");
    let mlp_out =
        ops::matmul_transposed(&act, mlp_proj_weight, hidden, width, Some(mlp_proj_bias));

    ops::add(&after_attn, &mlp_out)
}

pub fn forward_hidden(weights: &Tensors, ids: &[u32], cache: &mut KvCache) -> Vec<f32> {
    assert_eq!(cache.layers.len(), 12);

    let (wte_shape, wte) = &weights["wte.weight"];
    let (_, wpe) = &weights["wpe.weight"];
    let width = wte_shape[1];
    let past_len = cache.past_len(width);
    let mut hidden = ops::embed(wte, wpe, ids, width, past_len);

    for layer in 0..12 {
        hidden = transformer_block(&hidden, weights, layer, &mut cache.layers[layer]);
    }

    let final_layer_norm = &weights["ln_f.weight"].1;
    let final_layer_bias = &weights["ln_f.bias"].1;

    ops::normalize_layer(&hidden, final_layer_norm, final_layer_bias, 1e-5)
}

pub fn forward(weights: &Tensors, ids: &[u32]) -> Vec<f32> {
    let hidden = forward_hidden(weights, ids, &mut KvCache::new(12));
    let (wte_shape, wte) = &weights["wte.weight"];

    let vocab = wte_shape[0];
    let width = wte_shape[1];

    ops::matmul_transposed(&hidden, wte, width, vocab, None)
}

pub fn generate_greedy(weights: &Tensors, prompt: &[u32], max_new_tokens: usize) -> Vec<u32> {
    assert!(!prompt.is_empty() && prompt.len() + max_new_tokens <= weights["wpe.weight"].0[0]);
    let mut tokens = prompt.to_vec();
    let (wte_shape, wte) = &weights["wte.weight"];

    let vocab = wte_shape[0];
    let width = wte_shape[1];
    let mut cache = KvCache::new(12);

    for step in 0..max_new_tokens {
        let input = if step == 0 {
            prompt
        } else {
            &tokens[tokens.len() - 1..]
        };
        let hidden = forward_hidden(weights, input, &mut cache);
        let last = &hidden[hidden.len() - width..];
        let score = ops::matmul_transposed(last, wte, width, vocab, None);
        let mut best_idx = 0;
        for (i, &val) in score.iter().enumerate() {
            if val > score[best_idx] {
                best_idx = i;
            }
        }
        tokens.push(best_idx as u32);
    }

    tokens
}

pub fn prepare_weights(mut weights: Tensors) -> Tensors {
    let names = [
        "attn.c_attn.weight",
        "attn.c_proj.weight",
        "mlp.c_fc.weight",
        "mlp.c_proj.weight",
    ];
    for layer in 0..12 {
        for name in names {
            let (shape, values) = weights.get_mut(&format!("h.{layer}.{name}")).unwrap();
            let rows = shape[0];
            let cols = shape[1];
            *values = ops::transpose(values, rows, cols);
            *shape = vec![cols, rows];
        }
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::gpt2_fixtures;

    fn prepared_fixtures() -> Option<(&'static Tensors, &'static Tensors)> {
        static PREPARED: std::sync::OnceLock<Option<(Tensors, &'static Tensors)>> =
            std::sync::OnceLock::new();
        PREPARED
            .get_or_init(|| {
                gpt2_fixtures().map(|(raw, reference)| (prepare_weights(raw.clone()), reference))
            })
            .as_ref()
            .map(|(model, reference)| (model, *reference))
    }

    fn assert_close(got: &[f32], want: &[f32], atol: f32, rtol: f32) {
        assert_eq!(got.len(), want.len());
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            let diff = (a - b).abs();
            let tol = atol + rtol * b.abs();
            assert!(
                diff <= tol,
                "index {i}: {a} vs {b} (diff {diff} > tol {tol})"
            );
        }
    }

    fn ids_from(reference: &Tensors, key: &str) -> Vec<u32> {
        reference[key].1.iter().map(|&x| x as u32).collect()
    }

    #[test]
    fn block0_matches_reference() {
        let Some((model, reference)) = prepared_fixtures() else {
            return;
        };

        let got = transformer_block(&reference["embed"].1, model, 0, &mut LayerCache::default());
        assert_close(&got, &reference["block.0"].1, 1e-4, 1e-5);
    }

    #[test]
    fn all_blocks_match_reference() {
        let Some((model, reference)) = prepared_fixtures() else {
            return;
        };

        let mut hidden = reference["embed"].1.clone();
        for layer in 0..12 {
            hidden = transformer_block(&hidden, model, layer, &mut LayerCache::default());
            let want = &reference[&format!("block.{layer}")].1;
            assert_close(&hidden, want, 1e-3, 1e-4);
        }
    }

    #[test]
    fn forward_hidden_matches_reference() {
        let Some((model, reference)) = prepared_fixtures() else {
            return;
        };

        let ids = ids_from(reference, "ids");
        let got = forward_hidden(model, &ids, &mut KvCache::new(12));
        assert_close(&got, &reference["ln_f"].1, 1e-3, 1e-4);
    }

    #[test]
    fn forward_hidden_cached_matches_full() {
        let Some((model, reference)) = prepared_fixtures() else {
            return;
        };

        let ids = ids_from(reference, "ids");
        assert!(ids.len() >= 3);
        let width = model["wte.weight"].0[1];
        let want = &reference["ln_f"].1;

        let mut cache = KvCache::new(12);
        let split = ids.len() - 2;
        let mut got = forward_hidden(model, &ids[..split], &mut cache);
        assert_eq!(cache.past_len(width), split);

        for &id in &ids[split..] {
            got.extend(forward_hidden(model, &[id], &mut cache));
        }

        assert_eq!(cache.past_len(width), ids.len());
        assert_close(&got, want, 1e-3, 1e-4);
    }

    #[test]
    fn forward_matches_reference() {
        let Some((model, reference)) = prepared_fixtures() else {
            return;
        };

        let ids = ids_from(reference, "ids");
        let (logits_shape, want) = &reference["logits"];
        let vocab = logits_shape[1];

        let got = forward(model, &ids);
        assert_close(&got, want, 1e-2, 1e-4);

        let top = |row: &[f32]| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        for pos in 0..ids.len() {
            let got_row = &got[pos * vocab..(pos + 1) * vocab];
            let want_row = &want[pos * vocab..(pos + 1) * vocab];
            assert_eq!(
                top(got_row),
                top(want_row),
                "top token mismatch at pos {pos}"
            );
        }
    }

    #[test]
    fn generate_greedy_two_tokens_matches_reference() {
        let Some((model, reference)) = prepared_fixtures() else {
            return;
        };

        let prompt = ids_from(reference, "ids");
        let want = ids_from(reference, "greedy_ids");

        assert_eq!(generate_greedy(model, &prompt, 0), prompt);
        assert_eq!(generate_greedy(model, &prompt, 2), want[..prompt.len() + 2]);
    }

    #[test]
    #[ignore = "slow in debug mode; run with: cargo test --release -p inference -- --ignored"]
    fn generate_greedy_full_matches_reference() {
        let Some((model, reference)) = prepared_fixtures() else {
            return;
        };

        let prompt = ids_from(reference, "ids");
        let want = ids_from(reference, "greedy_ids");
        let new_tokens = want.len() - prompt.len();

        assert_eq!(generate_greedy(model, &prompt, new_tokens), want);
    }
}
