use std::collections::HashMap;
use std::error::Error;

use serde_json::Value;
use tenferro_runtime::Tensor;

pub struct Layer {
    input_layernorm: Tensor,
    down_proj: Tensor,
    gate_proj: Tensor,
    up_proj: Tensor,
    post_attention_layernorm: Tensor,
    k_proj: Tensor,
    o_proj: Tensor,
    q_proj: Tensor,
    v_proj: Tensor,
}

pub struct Model {
    lm_head: Tensor,
    embed_tokens: Tensor,
    norm: Tensor,
    layers: Vec<Layer>,
}

pub fn get_model(
    tensors: HashMap<String, Tensor>,
    config: HashMap<String, Value>,
) -> Result<Model, Box<dyn Error>> {
    let mut layers = Vec::new();

    let num_hidden_layers = config["num_hidden_layers"].as_u64().unwrap() as usize;

    for i in 0..num_hidden_layers {
        let layer = Layer {
            input_layernorm: tensors[&format!("model.layers.{i}.input_layernorm.weight")]
                .duplicate()?,
            down_proj: tensors[&format!("model.layers.{i}.mlp.down_proj.weight")].duplicate()?,
            gate_proj: tensors[&format!("model.layers.{i}.mlp.gate_proj.weight")].duplicate()?,
            up_proj: tensors[&format!("model.layers.{i}.mlp.up_proj.weight")].duplicate()?,
            post_attention_layernorm: tensors
                [&format!("model.layers.{i}.post_attention_layernorm.weight")]
                .duplicate()?,
            k_proj: tensors[&format!("model.layers.{i}.self_attn.k_proj.weight")].duplicate()?,
            o_proj: tensors[&format!("model.layers.{i}.self_attn.o_proj.weight")].duplicate()?,
            q_proj: tensors[&format!("model.layers.{i}.self_attn.q_proj.weight")].duplicate()?,
            v_proj: tensors[&format!("model.layers.{i}.self_attn.v_proj.weight")].duplicate()?,
        };
        layers.push(layer);
    }

    let model = Model {
        lm_head: tensors["lm_head.weight"].duplicate()?,
        embed_tokens: tensors["model.embed_tokens.weight"].duplicate()?,
        norm: tensors["model.norm.weight"].duplicate()?,
        layers,
    };

    Ok(model)
}
