// GPT-2 Inference with tenferro
// Copyright (C) 2026  Kurosawa Mutsumi
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

use std::collections::HashMap;
use std::error::Error;

use serde_json::Value;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::Tensor;

pub struct Layer {
    pub ln_1_weight: Tensor,
    pub ln_1_bias: Tensor,
    pub attn_c_attn_weight: Tensor,
    pub attn_c_attn_bias: Tensor,
    pub attn_c_proj_weight: Tensor,
    pub attn_c_proj_bias: Tensor,
    pub ln_2_weight: Tensor,
    pub ln_2_bias: Tensor,
    pub mlp_c_fc_weight: Tensor,
    pub mlp_c_fc_bias: Tensor,
    pub mlp_c_proj_weight: Tensor,
    pub mlp_c_proj_bias: Tensor,
}

pub struct Model {
    pub n_layer: usize,
    pub n_ctx: usize,
    pub num_e: usize,
    pub num_h: usize,
    pub num_i: usize,
    pub layer_norm_epsilon: f64,
    pub wte: Tensor,
    pub wpe: Tensor,
    pub ln_f_weight: Tensor,
    pub ln_f_bias: Tensor,
    pub layers: Vec<Layer>,
}

pub fn get_model(
    tensors: HashMap<String, Tensor>,
    config: HashMap<String, Value>,
) -> Result<Model, Box<dyn Error>> {
    let num_e = config["n_embd"].as_u64().unwrap() as usize;
    let num_h = config["n_head"].as_u64().unwrap() as usize;
    let num_i = num_e / num_h;

    let layers = {
        let mut layers = Vec::new();
        let n_layer = config["n_layer"].as_u64().unwrap() as usize;
        for i in 0..n_layer {
            let layer = Layer {
                ln_1_weight: tensors[&format!("h.{i}.ln_1.weight")].duplicate()?,
                ln_1_bias: tensors[&format!("h.{i}.ln_1.bias")].duplicate()?,
                attn_c_attn_weight: tensors[&format!("h.{i}.attn.c_attn.weight")].duplicate()?,
                attn_c_attn_bias: tensors[&format!("h.{i}.attn.c_attn.bias")].duplicate()?,
                attn_c_proj_weight: tensors[&format!("h.{i}.attn.c_proj.weight")].duplicate()?,
                attn_c_proj_bias: tensors[&format!("h.{i}.attn.c_proj.bias")].duplicate()?,
                ln_2_weight: tensors[&format!("h.{i}.ln_2.weight")].duplicate()?,
                ln_2_bias: tensors[&format!("h.{i}.ln_2.bias")].duplicate()?,
                mlp_c_fc_weight: tensors[&format!("h.{i}.mlp.c_fc.weight")].duplicate()?,
                mlp_c_fc_bias: tensors[&format!("h.{i}.mlp.c_fc.bias")].duplicate()?,
                mlp_c_proj_weight: tensors[&format!("h.{i}.mlp.c_proj.weight")].duplicate()?,
                mlp_c_proj_bias: tensors[&format!("h.{i}.mlp.c_proj.bias")].duplicate()?,
            };
            layers.push(layer);
        }
        layers
    };

    let model = Model {
        n_layer: config["n_layer"].as_u64().unwrap() as usize,
        n_ctx: config["n_ctx"].as_u64().unwrap() as usize,
        num_e,
        num_h,
        num_i,
        layer_norm_epsilon: config["layer_norm_epsilon"].as_f64().unwrap(),
        wte: tensors["wte.weight"].duplicate()?,
        wpe: tensors["wpe.weight"].duplicate()?,
        ln_f_weight: tensors["ln_f.weight"].duplicate()?,
        ln_f_bias: tensors["ln_f.bias"].duplicate()?,
        layers,
    };
    Ok(model)
}
