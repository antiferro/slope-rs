// LLM inference engine built on tenferro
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

use std::error::Error;
use std::io::Write;
use std::iter::zip;
use std::path::Path;
use std::time::Instant;

use serde_json::Value;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_runtime::{CoreOps, SliceConfig, Tensor};

use crate::sampler::Sampler;
use crate::statistics::print_statistics;
use crate::tokenizer::Tokenizer;

// TODO: argument order
pub fn run(
    temperature: f64,
    top_p: f64,
    prompt: &str,
    model_dir: &Path,
    config: &Value,
    tokenizer: &Tokenizer,
) -> Result<(), Box<dyn Error>> {
    // TODO: reduce `?`
    let model = Model::from_files(model_dir, config)?;
    let prompt_token_ids = tokenize(prompt, tokenizer, &model)?;
    generate(prompt_token_ids, tokenizer, &model, temperature, top_p)?;
    Ok(())
}

struct Layer {
    ln_1_weight: Tensor,
    ln_1_bias: Tensor,
    attn_c_attn_weight: Tensor,
    attn_c_attn_bias: Tensor,
    attn_c_proj_weight: Tensor,
    attn_c_proj_bias: Tensor,
    ln_2_weight: Tensor,
    ln_2_bias: Tensor,
    mlp_c_fc_weight: Tensor,
    mlp_c_fc_bias: Tensor,
    mlp_c_proj_weight: Tensor,
    mlp_c_proj_bias: Tensor,
}

struct Model {
    eos_token_id: usize,

    num_e: usize,
    num_h: usize,
    num_i: usize,

    n_ctx: usize,
    layer_norm_epsilon: f64,

    wte_weight: Tensor,
    wpe_weight: Tensor,
    layers: Vec<Layer>,
    ln_f_weight: Tensor,
    ln_f_bias: Tensor,
}

impl Model {
    fn from_files(model_dir: &Path, config: &Value) -> Result<Self, Box<dyn Error>> {
        let num_e = config.get("n_embd").unwrap().as_u64().unwrap() as usize;
        let num_h = config.get("n_head").unwrap().as_u64().unwrap() as usize;
        let num_i = num_e / num_h;

        let tensors = {
            let path = model_dir.join("model.safetensors");
            safetenferro::load_safetensors_permuted(path)?
        };

        let layers = {
            let mut layers = Vec::new();
            let n_layer = config.get("n_layer").unwrap().as_u64().unwrap() as usize;
            for i in 0..n_layer {
                let layer = Layer {
                    ln_1_weight: tensors[&format!("h.{i}.ln_1.weight")].duplicate()?,
                    ln_1_bias: tensors[&format!("h.{i}.ln_1.bias")].duplicate()?,
                    attn_c_attn_weight: tensors[&format!("h.{i}.attn.c_attn.weight")]
                        .duplicate()?,
                    attn_c_attn_bias: tensors[&format!("h.{i}.attn.c_attn.bias")].duplicate()?,
                    attn_c_proj_weight: tensors[&format!("h.{i}.attn.c_proj.weight")]
                        .duplicate()?,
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

        let model = Self {
            eos_token_id: config.get("eos_token_id").unwrap().as_u64().unwrap() as usize,

            num_e,
            num_h,
            num_i,

            n_ctx: config.get("n_ctx").unwrap().as_u64().unwrap() as usize,
            layer_norm_epsilon: config.get("layer_norm_epsilon").unwrap().as_f64().unwrap(),

            wte_weight: tensors["wte.weight"].duplicate()?,
            wpe_weight: tensors["wpe.weight"].duplicate()?,
            layers,
            ln_f_weight: tensors["ln_f.weight"].duplicate()?,
            ln_f_bias: tensors["ln_f.bias"].duplicate()?,
        };
        Ok(model)
    }
}

fn tokenize(
    prompt: &str,
    tokenizer: &Tokenizer,
    model: &Model,
) -> Result<Vec<usize>, Box<dyn Error>> {
    // Split `input` by "\n" and " " and get `chunks`.
    // "\n" is a `chunk` by itself.
    // " " is attached to the next word.
    let mut chunks = Vec::new();
    for (i_line, line) in prompt.split("\n").enumerate() {
        if i_line >= 1 {
            chunks.push(String::from("\n"));
        }

        for (i_word, word) in line.split(" ").enumerate() {
            if i_word == 0 && !word.is_empty() {
                chunks.push(String::from(word));
            } else if i_word >= 1 {
                chunks.push(format!(" {word}"));
            }
        }
    }

    let chunks: Vec<String> = chunks.iter().map(|chunk| encode(chunk)).collect();

    let tokens_ = tokenizer.byte_pair_encode(chunks);

    let mut token_ids = Vec::new();
    for token in tokens_ {
        token_ids.push(tokenizer.token_to_token_id[&token]);
    }

    if token_ids.is_empty() {
        return Err("Your prompt should not be empty.".into());
    } else if token_ids.len() >= model.n_ctx {
        return Err("Your prompt exceeds the context length. Try shorter prompt.".into());
    }

    Ok(token_ids)
}

// Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ
// Ġ                                                                             Ġ
// Ġ I learned that what I personally used to call "GPT-2's unique encoding"     Ġ
// Ġ is named "ByteLevel" encoding.                                              Ġ
// Ġ https://huggingface.co/docs/tokenizers/v0.23.2/en/components#pre-tokenizers Ġ
// Ġ                                                                             Ġ
// Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ Ġ

fn encode(text: &str) -> String {
    text.bytes()
        .map(|utf8_byte| {
            let encoded = match utf8_byte {
                0x00..=0x20 => (utf8_byte as u32) + 0x0100, // 0x0100..=0x0120
                0x21..=0x7E => utf8_byte as u32,            // 0x0021..=0x007E
                0x7F..=0xA0 => (utf8_byte as u32) + 0x00A2, // 0x0121..=0x0142
                0xA1..=0xAC => utf8_byte as u32,            // 0x00A1..=0x00AC
                0xAD => 0x0143,                             // 0x0143 (0xAD is SOFT HYPHEN)
                0xAE..=0xFF => utf8_byte as u32,            // 0x00AE..=0x00FF
            };
            char::from_u32(encoded).unwrap()
        })
        .collect()
}

fn decode(encoded_text: &str, utf8_buffer: &mut Vec<u8>) -> String {
    let new_buffer: Vec<u8> = encoded_text
        .chars()
        .map(|encoded| {
            let encoded = encoded as u32;
            let utf8_byte = match encoded {
                0x0100..=0x0120 => encoded - 0x0100, // 0x00..=0x20
                0x0021..=0x007E => encoded,          // 0x21..=0x7E
                0x0121..=0x0142 => encoded - 0x00A2, // 0x7F..=0xA0
                0x00A1..=0x00AC => encoded,          // 0xA1..=0xAC
                0x0143 => 0xAD,                      // 0xAD (0xAD is SOFT HYPHEN)
                0x00AE..=0x00FF => encoded,          // 0xAE..=0xFF
                _ => 0,                              // TODO: panic or error
            };
            utf8_byte as u8
        })
        .collect();

    // A token may contain only a part of UTF-8 sequence.
    // Decode it incrementally.

    let mut buffer = utf8_buffer.clone();
    buffer.extend(new_buffer);
    utf8_buffer.clear();

    let mut text = String::new();
    loop {
        match std::str::from_utf8(&buffer) {
            Ok(valid) => {
                text.push_str(valid);
                return text;
            }
            Err(err) => {
                let (valid, remaining) = buffer.split_at(err.valid_up_to());
                let valid = std::str::from_utf8(valid).unwrap();
                text.push_str(valid);

                if let Some(invalid_len) = err.error_len() {
                    text.push(char::REPLACEMENT_CHARACTER);
                    buffer = remaining[invalid_len..].to_vec();
                } else {
                    *utf8_buffer = remaining.to_vec();
                    return text;
                }
            }
        }
    }
}

struct Cache {
    k: Tensor,
    v: Tensor,
}

fn generate(
    prompt_token_ids: Vec<usize>,
    tokenizer: &Tokenizer,
    model: &Model,
    temperature: f64,
    top_p: f64,
) -> Result<(), Box<dyn Error>> {
    let mut token_id = 0usize;
    let mut utf8_buffer: Vec<u8> = Vec::new();
    let mut engine = CpuEngine::serial();

    let mut caches = Vec::new();
    for _ in &model.layers {
        let cache = Cache {
            k: Tensor::from_vec_col_major::<f32>(vec![model.num_i, 0, model.num_h], vec![])?,
            v: Tensor::from_vec_col_major::<f32>(vec![model.num_i, 0, model.num_h], vec![])?,
        };
        caches.push(cache)
    }

    let mut num_prompted_tokens = 0usize;
    let mut num_processed_tokens = 0usize;
    let mut num_generated_tokens = 0usize;
    let mut stop_reason = "stop generating because the context size is reached.";

    let performance_timer = Instant::now();
    for position in 0..model.n_ctx {
        if position < prompt_token_ids.len() {
            token_id = prompt_token_ids[position];
            num_prompted_tokens += 1;

            let decoded = decode(&tokenizer.token_id_to_token[&token_id], &mut utf8_buffer);
            print!("\x1b[1;90m{decoded}\x1b[22;39m");
            std::io::stdout().flush()?;
        }

        let x = transformer(&mut caches, token_id, position, model, &mut engine)?;
        num_processed_tokens += 1;

        if position >= prompt_token_ids.len() - 1 {
            token_id = x
                .sample_next_token_id(temperature, top_p, &mut engine)
                .unwrap();
            num_generated_tokens += 1;

            if token_id == model.eos_token_id {
                stop_reason = "Stop generating because end-of-string token is generated.";
                break;
            } else {
                let decoded = decode(&tokenizer.token_id_to_token[&token_id], &mut utf8_buffer);
                print!("\x1b[1m{decoded}\x1b[22m");
                std::io::stdout().flush()?;
            }
        }
    }
    println!();
    let performance_time = performance_timer.elapsed().as_secs_f64();

    println!("\x1b[90m{stop_reason}\x1b[39m");
    print_statistics(
        performance_time,
        num_prompted_tokens,
        num_processed_tokens,
        num_generated_tokens,
    );

    Ok(())
}

fn transformer(
    caches: &mut [Cache],
    token_id: usize,
    position: usize,
    model: &Model,
    engine: &mut CpuEngine,
) -> Result<Tensor, Box<dyn Error>> {
    let token_embedding = model.wte_weight.slice(
        SliceConfig {
            starts: vec![0, token_id],
            limits: vec![model.num_e, token_id + 1],
            strides: vec![1, 1],
        },
        engine,
    )?; // [num_e, 1]
    let token_embedding = token_embedding.reshape(&[model.num_e], engine)?; // [num_e]

    let position_embedding = model.wpe_weight.slice(
        SliceConfig {
            starts: vec![0, position],
            limits: vec![model.num_e, position + 1],
            strides: vec![1, 1],
        },
        engine,
    )?; // [num_e, 1]
    let position_embedding = position_embedding.reshape(&[model.num_e], engine)?; // [num_e]

    let mut x = token_embedding.add(&position_embedding, engine)?; // [num_e]

    for (layer, cache) in zip(&model.layers, caches) {
        let y = x.layer_norm(
            0,
            Some(&layer.ln_1_weight),
            Some(&layer.ln_1_bias),
            model.layer_norm_epsilon,
            engine,
        )?; // [num_e]

        // num_q is num_e*3.
        let y = [&y, &layer.attn_c_attn_weight].einsum("e,qe->q", engine)?; // [num_q]
        let y = y.add(&layer.attn_c_attn_bias, engine)?; // [num_q]
        let y = y.reshape(&[model.num_e, 3], engine)?; // [num_e, 3]

        let q = y.slice(
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![model.num_e, 1],
                strides: vec![1, 1],
            },
            engine,
        )?; // [num_e, 1]
        let k = y.slice(
            SliceConfig {
                starts: vec![0, 1],
                limits: vec![model.num_e, 2],
                strides: vec![1, 1],
            },
            engine,
        )?; // [num_e, 1]
        let v = y.slice(
            SliceConfig {
                starts: vec![0, 2],
                limits: vec![model.num_e, 3],
                strides: vec![1, 1],
            },
            engine,
        )?; // [num_e, 1]

        let q = q.reshape(&[model.num_i, model.num_h], engine)?; // [num_i, num_h]
        let k = k.reshape(&[model.num_i, 1, model.num_h], engine)?; // [num_i, 1, num_h]
        let v = v.reshape(&[model.num_i, 1, model.num_h], engine)?; // [num_i, 1, num_h]

        // num_p is `position + 1`.
        cache.k = Tensor::concatenate(&[&cache.k, &k], 1, engine)?; // [num_i, num_p, num_h]
        cache.v = Tensor::concatenate(&[&cache.v, &v], 1, engine)?; // [num_i, num_p, num_h]

        let y = [&q, &cache.k].einsum("ih,iph->ph", engine)?; // [num_p, num_h]
        let y = y.scale_real(1.0 / (model.num_i as f64).sqrt(), engine)?; // [num_p, num_h]
        let y = y.softmax(0, engine)?; // [num_p, num_h]
        let y = [&y, &cache.v].einsum("ph,iph->ih", engine)?; // [num_i, num_h]
        let y = y.reshape(&[model.num_e], engine)?; // [num_e]
        let y = [&y, &layer.attn_c_proj_weight].einsum("e,Ee->E", engine)?; // [num_e]
        let y = y.add(&layer.attn_c_proj_bias, engine)?; // [num_e]

        x = x.add(&y, engine)?; // [num_e]

        let y = x.layer_norm(
            0,
            Some(&layer.ln_2_weight),
            Some(&layer.ln_2_bias),
            model.layer_norm_epsilon,
            engine,
        )?; // [num_e]

        let y = [&y, &layer.mlp_c_fc_weight].einsum("e,fe->f", engine)?; // [num_f]
        let y = y.add(&layer.mlp_c_fc_bias, engine)?; // [num_f]
        let y = y.gelu_tanh(engine)?; // [num_f]
        let y = [&y, &layer.mlp_c_proj_weight].einsum("f,ef->e", engine)?; // [num_e]
        let y = y.add(&layer.mlp_c_proj_bias, engine)?; // [num_e]

        x = x.add(&y, engine)?; // [num_e]
    }

    let x = x.layer_norm(
        0,
        Some(&model.ln_f_weight),
        Some(&model.ln_f_bias),
        model.layer_norm_epsilon,
        engine,
    )?; // [num_e]

    let x = [&x, &model.wte_weight].einsum("e,ev->v", engine)?; // [num_v]

    Ok(x)
}
