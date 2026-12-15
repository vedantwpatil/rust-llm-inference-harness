use crate::{ops, safetensors::Tensors};

fn layer_values<'a>(weights: &'a Tensors, layer: usize, name: &str) -> &'a [f32] {
    &weights[&format!("h.{layer}.{name}")].1
}

pub fn transformer_block(input: &[f32], weights: &Tensors, layer: usize) -> Vec<f32> {
    let epsilon = 1e-5;
    let n_heads = 12;

    let ln_1_weight = layer_values(weights, layer, "ln_1.weight");
    let ln_1_bias = layer_values(weights, layer, "ln_1.bias");
    let width = ln_1_weight.len();
    let ln_1 = ops::normalize_layer(input, ln_1_weight, ln_1_bias, epsilon);

    let attn_weight = layer_values(weights, layer, "attn.c_attn.weight");
    let attn_bias = layer_values(weights, layer, "attn.c_attn.bias");
    let qkv = ops::matmul(&ln_1, attn_weight, attn_bias, width, 3 * width);
    let attn = ops::causal_attention(&qkv, width, n_heads);

    let attn_proj_weight = layer_values(weights, layer, "attn.c_proj.weight");
    let attn_proj_bias = layer_values(weights, layer, "attn.c_proj.bias");
    let attn_out = ops::matmul(&attn, attn_proj_weight, attn_proj_bias, width, width);
    let after_attn = ops::add(input, &attn_out);

    let ln_2_weight = layer_values(weights, layer, "ln_2.weight");
    let ln_2_bias = layer_values(weights, layer, "ln_2.bias");
    let ln_2 = ops::normalize_layer(&after_attn, ln_2_weight, ln_2_bias, epsilon);

    let (mlp_fc_shape, mlp_fc_weight) = &weights[&format!("h.{layer}.mlp.c_fc.weight")];
    let mlp_fc_bias = layer_values(weights, layer, "mlp.c_fc.bias");
    let hidden = mlp_fc_shape[1];
    let up = ops::matmul(&ln_2, mlp_fc_weight, mlp_fc_bias, width, hidden);
    let act = ops::gelu(&up);

    let mlp_proj_weight = layer_values(weights, layer, "mlp.c_proj.weight");
    let mlp_proj_bias = layer_values(weights, layer, "mlp.c_proj.bias");
    let mlp_out = ops::matmul(&act, mlp_proj_weight, mlp_proj_bias, hidden, width);

    ops::add(&attn_out, &mlp_out)
}
