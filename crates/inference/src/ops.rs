pub fn embed(wte: &[f32], wpe: &[f32], ids: &[u32], w: usize, past_len: usize) -> Vec<f32> {
    let mut final_vec: Vec<f32> = Vec::new();
    for (local_sen_pos, &id) in ids.iter().enumerate() {
        let t = id as usize;
        let token_start = t * w;
        let position_start = (local_sen_pos + past_len) * w;

        let token_row = &wte[token_start..token_start + w];
        let position_row = &wpe[position_start..position_start + w];

        final_vec.extend(
            token_row
                .iter()
                .zip(position_row.iter())
                .map(|(a, b)| a + b),
        );
    }
    final_vec
}

pub fn normalize_layer(input: &[f32], weight: &[f32], bias: &[f32], epsilon: f32) -> Vec<f32> {
    assert!(
        !weight.is_empty()
            && weight.len() == bias.len()
            && input.len().is_multiple_of(weight.len())
    );

    let mut output: Vec<f32> = Vec::new();
    let width = weight.len();

    for row in input.chunks_exact(width) {
        let mut sum = 0.0;
        for value in row {
            sum += value;
        }
        let mean = sum / width as f32;
        let mut variance = 0.0;
        for value in row {
            variance += (value - mean).powi(2);
        }
        variance /= width as f32;
        let std = (variance + epsilon).sqrt();

        for i in 0..width {
            let val = ((row[i] - mean) / std) * weight[i] + bias[i];
            output.push(val);
        }
    }

    output
}

pub fn matmul(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    input_dim: usize,
    output_dim: usize,
) -> Vec<f32> {
    assert!(
        input_dim > 0
            && output_dim > 0
            && x.len().is_multiple_of(input_dim)
            && weight.len() == input_dim * output_dim
            && bias.len() == output_dim
    );

    let mut output = Vec::new();
    for row in x.chunks_exact(input_dim) {
        for col in 0..output_dim {
            let mut acc = bias[col];
            for k in 0..input_dim {
                acc += row[k] * weight[k * output_dim + col];
            }
            output.push(acc);
        }
    }
    output
}

pub fn softmax(scores: &[f32]) -> Vec<f32> {
    assert!(!scores.is_empty());

    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
    let sum: f32 = out.iter().sum();
    for v in &mut out {
        *v /= sum;
    }
    out
}

pub fn causal_attention_cached(
    qkv: &[f32],
    cached_keys: &mut Vec<f32>,
    cached_values: &mut Vec<f32>,
    width: usize,
    n_heads: usize,
) -> Vec<f32> {
    assert!(
        width > 0
            && n_heads > 0
            && width.is_multiple_of(n_heads)
            && qkv.len().is_multiple_of(3 * width)
            && cached_keys.len() == cached_values.len()
            && cached_keys.len().is_multiple_of(width)
    );

    let row_stride = 3 * width;
    let head_width = width / n_heads;
    let token_count = qkv.len() / row_stride;
    let mut output = vec![0.0; token_count * width];
    let scale = (head_width as f32).sqrt();
    let past_len = cached_keys.len() / width;

    for row in qkv.chunks_exact(row_stride) {
        cached_keys.extend_from_slice(&row[width..2 * width]);
        cached_values.extend_from_slice(&row[2 * width..3 * width]);
    }

    for query_pos in 0..token_count {
        for head in 0..n_heads {
            let abs_pos = past_len + query_pos;
            let index = query_pos * row_stride + head * head_width;
            let query = &qkv[index..index + head_width];

            let mut scores = Vec::new();
            for key_pos in 0..=abs_pos {
                let key_start = key_pos * width + head * head_width;
                let key = &cached_keys[key_start..key_start + head_width];

                let mut dot = 0.0;
                for slot in 0..head_width {
                    dot += query[slot] * key[slot];
                }
                scores.push(dot / scale);
            }
            let weights = softmax(&scores);

            let out_start = query_pos * width + head * head_width;
            for (key_pos, &weight) in weights.iter().enumerate() {
                let value_start = key_pos * width + head * head_width;
                let value = &cached_values[value_start..value_start + head_width];
                for slot in 0..head_width {
                    output[out_start + slot] += weight * value[slot];
                }
            }
        }
    }

    output
}

pub fn gelu(input: &[f32]) -> Vec<f32> {
    let constant = (2.0_f32 / std::f32::consts::PI).sqrt();

    input
        .iter()
        .map(|&value| {
            let inner = constant * (value + 0.044715 * value.powi(3));
            0.5 * value * (1.0 + inner.tanh())
        })
        .collect()
}

pub fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());

    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

// M3 Max chip 16 accumulators is the best
#[inline(never)]
fn dot(first: &[f32], second: &[f32]) -> f32 {
    assert!(first.len() == second.len());
    const N_ACCS: usize = 16;
    let mut acc = [0.0_f32; N_ACCS];
    let first_chunks = first.chunks_exact(N_ACCS);
    let second_chunks = second.chunks_exact(N_ACCS);

    let first_remainder = first_chunks.remainder();
    let second_remainder = second_chunks.remainder();

    for (first_chunk, second_chunk) in first_chunks.zip(second_chunks) {
        for lane in 0..N_ACCS {
            acc[lane] += first_chunk[lane] * second_chunk[lane];
        }
    }

    let mut rem_sum = 0.0;
    for idx in 0..first_remainder.len() {
        rem_sum += first_remainder[idx] * second_remainder[idx];
    }

    acc.iter().sum::<f32>() + rem_sum
}

pub fn matmul_transposed(
    x: &[f32],
    weight: &[f32],
    input_dim: usize,
    output_dim: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    assert!(
        input_dim > 0
            && output_dim > 0
            && x.len().is_multiple_of(input_dim)
            && weight.len() == output_dim * input_dim
    );

    if let Some(b) = bias {
        assert_eq!(b.len(), output_dim)
    }

    let mut output = Vec::new();
    for row in x.chunks_exact(input_dim) {
        for (col, weight_row) in weight.chunks_exact(input_dim).enumerate() {
            let mut acc: f32 = dot(row, weight_row);
            if let Some(b) = bias {
                acc += b[col]
            }
            output.push(acc);
        }
    }
    output
}

pub fn transpose(matrix: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(matrix.len(), rows * cols);
    let mut output = vec![0.0; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            output[col * rows + row] = matrix[row * cols + col];
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::gpt2_fixtures;

    #[test]
    fn embed_toy() {
        // width 4, three tokens, three positions
        let wte = [
            10., 11., 12., 13., //
            20., 21., 22., 23., //
            30., 31., 32., 33.,
        ];
        let wpe = [
            1., 2., 3., 4., //
            5., 6., 7., 8., //
            9., 10., 11., 12.,
        ];
        assert_eq!(
            embed(&wte, &wpe, &[2, 0], 4, 0),
            [31., 33., 35., 37., 15., 17., 19., 21.]
        );
        assert_eq!(embed(&wte, &wpe, &[0], 4, 1), [15., 17., 19., 21.]);
        assert_eq!(
            embed(&wte, &wpe, &[0, 1], 4, 1),
            [15., 17., 19., 21., 29., 31., 33., 35.]
        );
    }

    #[test]
    fn embed_matches_reference() {
        let Some((model, reference)) = gpt2_fixtures() else {
            return;
        };

        let (shape, wte) = &model["wte.weight"];
        let (_, wpe) = &model["wpe.weight"];
        // the fixture stores ids as f32
        let ids: Vec<u32> = reference["ids"].1.iter().map(|&x| x as u32).collect();

        let got = embed(wte, wpe, &ids, shape[1], 0);
        let want = &reference["embed"].1;

        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn normalize_layer_toy() {
        let input = [1.0, 7.0, 9.0, 15.0, 15.0, 9.0, 7.0, 1.0];
        let weight = [0.5, 2.0, 1.0, 0.5];
        let bias = [0.0, 0.1, -0.2, 0.3];
        let want = [-0.7, -0.3, 0.0, 1.0, 0.7, 0.5, -0.4, -0.4];

        let got = normalize_layer(&input, &weight, &bias, 1e-5);
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn normalize_layer_matches_reference() {
        let Some((model, reference)) = gpt2_fixtures() else {
            return;
        };

        let input = &reference["embed"].1;
        let weight = &model["h.0.ln_1.weight"].1;
        let bias = &model["h.0.ln_1.bias"].1;
        let want = &reference["block0.ln_1"].1;

        let got = normalize_layer(input, weight, bias, 1e-5);
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn matmul_toy() {
        // [2, 3] * [3, 4] + [4] -> [2, 4]
        let x = [
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0,
        ];
        let weight = [
            1.0, 2.0, 3.0, 4.0, //
            5.0, 6.0, 7.0, 8.0, //
            9.0, 10.0, 11.0, 12.0,
        ];
        let bias = [0.5, -1.0, 2.0, 0.0];
        let want = [
            38.5, 43.0, 52.0, 56.0, //
            83.5, 97.0, 115.0, 128.0,
        ];

        assert_eq!(matmul(&x, &weight, &bias, 3, 4), want);
    }

    #[test]
    fn matmul_matches_reference() {
        let Some((model, reference)) = gpt2_fixtures() else {
            return;
        };

        let (ln_shape, ln_f) = &reference["ln_f"];
        let (wte_shape, wte) = &model["wte.weight"];
        let (logits_shape, logits) = &reference["logits"];

        let t = ln_shape[0];
        let in_dim = ln_shape[1];
        let vocab = wte_shape[0];
        assert_eq!(wte_shape[1], in_dim);
        assert_eq!(logits_shape, &[t, vocab]);

        // Check a 64-column slice of wte^T so debug `cargo test` stays fast.
        let out_dim = 64;
        let mut weight_t = vec![0.0; in_dim * out_dim];
        for col in 0..out_dim {
            for k in 0..in_dim {
                weight_t[k * out_dim + col] = wte[col * in_dim + k];
            }
        }
        let bias = vec![0.0; out_dim];

        let got = matmul(ln_f, &weight_t, &bias, in_dim, out_dim);
        assert_eq!(got.len(), t * out_dim);
        for row in 0..t {
            for col in 0..out_dim {
                let a = got[row * out_dim + col];
                let b = logits[row * vocab + col];
                let tol = 1e-4 + 1e-5 * b.abs();
                assert!(
                    (a - b).abs() <= tol,
                    "row {row} col {col}: {a} vs {b} (tol {tol})"
                );
            }
        }
    }

    #[test]
    fn softmax_toy() {
        let got = softmax(&[2.0, 1.0, 0.0]);
        let want = [0.66524096_f32, 0.24472847, 0.09003057];
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }

        assert_eq!(softmax(&[42.0]), [1.0]);
    }

    #[test]
    fn softmax_stability_and_masking() {
        let base = softmax(&[0.0, -1.0]);
        assert_eq!(softmax(&[1000.0, 999.0]), base);
        assert_eq!(softmax(&[-1000.0, -1001.0]), base);
        assert_eq!(softmax(&[1.0, f32::NEG_INFINITY, 1.0]), [0.5, 0.0, 0.5]);
    }

    #[test]
    fn causal_attention_toy() {
        // 2 tokens, width 4, 2 heads (head_width 2, scale sqrt(2))
        // each row is [q_h0, q_h1 | k_h0, k_h1 | v_h0, v_h1]
        let qkv = [
            1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 0.0, 10.0, 20.0, 30.0, 40.0, //
            2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 50.0, 60.0, 70.0, 80.0,
        ];
        let got = causal_attention_cached(&qkv, &mut Vec::new(), &mut Vec::new(), 4, 2);
        let want = [
            10.0, 20.0, 30.0, 40.0, //
            42.17719, 52.17719, 37.82281, 47.82281,
        ];
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn causal_attention_cached_incremental_toy() {
        let qkv = [
            1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 0.0, 10.0, 20.0, 30.0, 40.0, //
            2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 50.0, 60.0, 70.0, 80.0,
        ];
        let want = [
            10.0, 20.0, 30.0, 40.0, //
            42.17719, 52.17719, 37.82281, 47.82281,
        ];
        let mut keys = Vec::new();
        let mut values = Vec::new();

        let out0 = causal_attention_cached(&qkv[..12], &mut keys, &mut values, 4, 2);
        assert_eq!(keys.len(), 4);
        assert_eq!(values.len(), 4);
        assert_eq!(out0.len(), 4);
        for (a, b) in out0.iter().zip(&want[..4]) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }

        let out1 = causal_attention_cached(&qkv[12..], &mut keys, &mut values, 4, 2);
        assert_eq!(keys.len(), 8);
        assert_eq!(values.len(), 8);
        assert_eq!(out1.len(), 4);
        for (a, b) in out1.iter().zip(&want[4..]) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn causal_attention_matches_reference() {
        let Some((model, reference)) = gpt2_fixtures() else {
            return;
        };

        let (ln_shape, ln_1) = &reference["block0.ln_1"];
        let (_, c_attn_w) = &model["h.0.attn.c_attn.weight"];
        let (_, c_attn_b) = &model["h.0.attn.c_attn.bias"];
        let (_, c_proj_w) = &model["h.0.attn.c_proj.weight"];
        let (_, c_proj_b) = &model["h.0.attn.c_proj.bias"];
        let want = &reference["block0.attn"].1;

        let width = ln_shape[1];
        let qkv = matmul(ln_1, c_attn_w, c_attn_b, width, 3 * width);
        let attn = causal_attention_cached(&qkv, &mut Vec::new(), &mut Vec::new(), width, 12);
        let got = matmul(&attn, c_proj_w, c_proj_b, width, width);

        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn causal_attention_cached_incremental_matches_reference() {
        let Some((model, reference)) = gpt2_fixtures() else {
            return;
        };

        let (ln_shape, ln_1) = &reference["block0.ln_1"];
        let (_, c_attn_w) = &model["h.0.attn.c_attn.weight"];
        let (_, c_attn_b) = &model["h.0.attn.c_attn.bias"];
        let (_, c_proj_w) = &model["h.0.attn.c_proj.weight"];
        let (_, c_proj_b) = &model["h.0.attn.c_proj.bias"];
        let want = &reference["block0.attn"].1;

        let width = ln_shape[1];
        let row_stride = 3 * width;
        let token_count = ln_shape[0];
        assert!(token_count >= 3);

        let qkv = matmul(ln_1, c_attn_w, c_attn_b, width, 3 * width);
        let mut keys = Vec::new();
        let mut values = Vec::new();

        let split = token_count - 2;
        let mut attn = causal_attention_cached(
            &qkv[..split * row_stride],
            &mut keys,
            &mut values,
            width,
            12,
        );
        for pos in split..token_count {
            attn.extend(causal_attention_cached(
                &qkv[pos * row_stride..(pos + 1) * row_stride],
                &mut keys,
                &mut values,
                width,
                12,
            ));
        }

        assert_eq!(keys.len(), token_count * width);
        assert_eq!(values.len(), token_count * width);

        let got = matmul(&attn, c_proj_w, c_proj_b, width, width);
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn gelu_toy() {
        let got = gelu(&[-3.0, -1.0, 0.0, 1.0, 3.0]);
        let want = [-0.003637, -0.158808, 0.0, 0.841192, 2.99636];
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        assert!(gelu(&[]).is_empty());
    }

    #[test]
    fn gelu_matches_reference() {
        let Some((model, reference)) = gpt2_fixtures() else {
            return;
        };

        let (ln_shape, ln_2) = &reference["block0.ln_2"];
        let (fc_shape, c_fc_w) = &model["h.0.mlp.c_fc.weight"];
        let (_, c_fc_b) = &model["h.0.mlp.c_fc.bias"];
        let (_, c_proj_w) = &model["h.0.mlp.c_proj.weight"];
        let (_, c_proj_b) = &model["h.0.mlp.c_proj.bias"];
        let want = &reference["block0.mlp"].1;

        let width = ln_shape[1];
        let hidden = fc_shape[1];
        let up = matmul(ln_2, c_fc_w, c_fc_b, width, hidden);
        let act = gelu(&up);
        let got = matmul(&act, c_proj_w, c_proj_b, hidden, width);

        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn add_toy() {
        assert_eq!(
            add(&[1.0, -2.5, 3.0, 0.0], &[0.5, 2.5, -1.0, 4.0]),
            [1.5, 0.0, 2.0, 4.0]
        );
        assert!(add(&[], &[]).is_empty());
    }

    #[test]
    fn matmul_transposed_toy() {
        // [2, 3] @ [4, 3]^T -> [2, 4]
        let x = [
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0,
        ];
        let weight = [
            1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            1.0, 1.0, 1.0, //
            2.0, -1.0, 0.5,
        ];
        let want = [
            1.0, 2.0, 6.0, 1.5, //
            4.0, 5.0, 15.0, 6.0,
        ];

        assert_eq!(matmul_transposed(&x, &weight, 3, 4, None), want);
        let bias = [0.5, -1.0, 2.0, 0.0];
        let want_biased = [
            1.5, 1.0, 8.0, 1.5, //
            4.5, 4.0, 17.0, 6.0,
        ];
        assert_eq!(
            matmul_transposed(&x, &weight, 3, 4, Some(&bias)),
            want_biased
        );
    }

    #[test]
    fn matmul_transposed_matches_reference() {
        let Some((model, reference)) = gpt2_fixtures() else {
            return;
        };

        let (ln_shape, ln_f) = &reference["ln_f"];
        let (wte_shape, wte) = &model["wte.weight"];
        let (logits_shape, logits) = &reference["logits"];

        let t = ln_shape[0];
        let in_dim = ln_shape[1];
        let vocab = wte_shape[0];
        assert_eq!(wte_shape[1], in_dim);
        assert_eq!(logits_shape, &[t, vocab]);

        // Check a 64-row slice of wte directly without transposing.
        let out_dim = 64;
        let got = matmul_transposed(ln_f, &wte[..out_dim * in_dim], in_dim, out_dim, None);
        assert_eq!(got.len(), t * out_dim);
        for row in 0..t {
            for col in 0..out_dim {
                let a = got[row * out_dim + col];
                let b = logits[row * vocab + col];
                let tol = 1e-4 + 1e-5 * b.abs();
                assert!(
                    (a - b).abs() <= tol,
                    "row {row} col {col}: {a} vs {b} (tol {tol})"
                );
            }
        }
    }

    #[test]
    fn transpose_toy() {
        let m = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t = transpose(&m, 2, 3);
        assert_eq!(t, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(transpose(&t, 3, 2), m);
    }

    #[test]
    fn dot_toy() {
        assert_eq!(dot(&[], &[]), 0.0);
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        let a8: Vec<f32> = (1..=8).map(|x| x as f32).collect();
        let b8 = [2.0; 8];
        assert_eq!(dot(&a8, &b8), 72.0);
        let a11: Vec<f32> = (1..=11).map(|x| x as f32).collect();
        let b11 = [2.0; 11];
        assert_eq!(dot(&a11, &b11), 132.0);
    }
}
