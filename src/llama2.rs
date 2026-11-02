use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::BufReader;

use serde_json::Value;
use tenferro_runtime::Tensor;

use safetenferro::load_safetensors_permuted;

struct Layer {
    input_layernorm: Tensor,
    q_proj: Tensor,
    k_proj: Tensor,
    v_proj: Tensor,
    o_proj: Tensor,
    post_attention_layernorm: Tensor,
    gate_proj: Tensor,
    up_proj: Tensor,
    down_proj: Tensor,
}

struct Model {
    num_h: usize,
    num_k: usize,
    num_i: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    embed_tokens: Tensor,
    norm: Tensor,
    lm_head: Tensor,
    layers: Vec<Layer>,
}

fn read_model(model_dir: &str) -> Result<Model, Box<dyn Error>> {
    // TODO: Does Rust have some kind of built-in path abstraction or whatever, like Python's pathlib?

    let config: HashMap<String, Value> = {
        let path = &format!("{}/config.json", model_dir);
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        serde_json::from_reader(reader)?
    };

    let tensors = {
        let path = &format!("{}/model.safetensors", model_dir);
        load_safetensors_permuted(path)?
    };

    let num_e = config["hidden_size"].as_u64().unwrap() as usize;
    let num_h = config["num_attention_heads"].as_u64().unwrap() as usize;
    let num_k = config["num_key_value_heads"].as_u64().unwrap() as usize;
    let num_i = num_e / num_h;

    let layers = {
        let mut layers = Vec::new();
        let num_hidden_layers = config["num_hidden_layers"].as_u64().unwrap() as usize;
        for i in 0..num_hidden_layers {
            let layer = Layer {
                down_proj: tensors[&format!("model.layers.{i}.input_layernorm.weight")]
                    .duplicate()?,
                input_layernorm: tensors[&format!("model.layers.{i}.self_attn.q_proj.weight")]
                    .duplicate()?,
                q_proj: tensors[&format!("model.layers.{i}.self_attn.k_proj.weight")]
                    .duplicate()?,
                k_proj: tensors[&format!("model.layers.{i}.self_attn.v_proj.weight")]
                    .duplicate()?,
                v_proj: tensors[&format!("model.layers.{i}.self_attn.o_proj.weight")]
                    .duplicate()?,
                o_proj: tensors[&format!("model.layers.{i}.post_attention_layernorm.weight")]
                    .duplicate()?,
                post_attention_layernorm: tensors
                    [&format!("model.layers.{i}.mlp.gate_proj.weight")]
                    .duplicate()?,
                gate_proj: tensors[&format!("model.layers.{i}.mlp.up_proj.weight")].duplicate()?,
                up_proj: tensors[&format!("model.layers.{i}.mlp.down_proj.weight")].duplicate()?,
            };
            layers.push(layer);
        }
        layers
    };

    let model = Model {
        num_h,
        num_k,
        num_i,
        rms_norm_eps: config["rms_norm_eps"].as_f64().unwrap() as f32,
        rope_theta: config["rope_theta"].as_f64().unwrap() as f32,
        embed_tokens: tensors["model.embed_tokens.weight"].duplicate()?,
        norm: tensors["model.norm.weight"].duplicate()?,
        lm_head: tensors["lm_head.weight"].duplicate()?,
        layers,
    };
    Ok(model)
}

pub fn run_llama2(_temperature: f32, _top_p: f32, model_dir: &str) -> Result<(), Box<dyn Error>> {
    let _model = read_model(model_dir)?;

    Ok(())
}
