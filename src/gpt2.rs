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

use std::collections::HashMap;
use std::error;
use std::io::{Write, stdin, stdout};
use std::iter::zip;

use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_runtime::{CoreOps, SliceConfig, Tensor};

use crate::decoder::IncrementalUtf8Decoder;
use crate::sampler::sample_next_token_id;
use crate::statistics::Statistics;
use crate::tokenizer::Tokenizer;

struct Cache {
    k: Tensor,
    v: Tensor,
}

fn get_tensor(
    tensors: &HashMap<String, Tensor>,
    key: &str,
) -> Result<Tensor, Box<dyn error::Error>> {
    Ok(tensors
        .get(key)
        .ok_or(format!("{key} is missing from model.safetensors"))?
        .duplicate()?)
}

fn get_f64(config: &serde_json::Value, pointer: &str) -> Result<f64, Box<dyn error::Error>> {
    Ok(config
        .pointer(pointer)
        .ok_or(format!("{pointer} is missing from config.json"))?
        .as_f64()
        .ok_or(format!("failed to obtain {pointer} from config.json"))?)
}

fn get_usize(config: &serde_json::Value, pointer: &str) -> Result<usize, Box<dyn error::Error>> {
    Ok(config
        .pointer(pointer)
        .ok_or(format!("{pointer} is missing from config.json"))?
        .as_u64()
        .ok_or(format!("failed to obtain {pointer} from config.json"))? as usize)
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

impl Layer {
    #[rustfmt::skip]
    fn new(tensors: &HashMap<String, Tensor>, i: usize) -> Result<Self, Box<dyn error::Error>> {
        Ok(Self {
            ln_1_weight:        get_tensor(tensors, &format!("h.{i}.ln_1.weight"       ))?,
            ln_1_bias:          get_tensor(tensors, &format!("h.{i}.ln_1.bias"         ))?,
            attn_c_attn_weight: get_tensor(tensors, &format!("h.{i}.attn.c_attn.weight"))?,
            attn_c_attn_bias:   get_tensor(tensors, &format!("h.{i}.attn.c_attn.bias"  ))?,
            attn_c_proj_weight: get_tensor(tensors, &format!("h.{i}.attn.c_proj.weight"))?,
            attn_c_proj_bias:   get_tensor(tensors, &format!("h.{i}.attn.c_proj.bias"  ))?,
            ln_2_weight:        get_tensor(tensors, &format!("h.{i}.ln_2.weight"       ))?,
            ln_2_bias:          get_tensor(tensors, &format!("h.{i}.ln_2.bias"         ))?,
            mlp_c_fc_weight:    get_tensor(tensors, &format!("h.{i}.mlp.c_fc.weight"   ))?,
            mlp_c_fc_bias:      get_tensor(tensors, &format!("h.{i}.mlp.c_fc.bias"     ))?,
            mlp_c_proj_weight:  get_tensor(tensors, &format!("h.{i}.mlp.c_proj.weight" ))?,
            mlp_c_proj_bias:    get_tensor(tensors, &format!("h.{i}.mlp.c_proj.bias"   ))?,
        })
    }
}

pub struct Model {
    wte_weight: Tensor,
    wpe_weight: Tensor,
    layers: Vec<Layer>,
    ln_f_weight: Tensor,
    ln_f_bias: Tensor,

    num_e: usize,
    num_h: usize,
    num_i: usize,

    eos_token_id: usize,
    layer_norm_epsilon: f64,
    n_ctx: usize,
}

impl Model {
    pub fn new(
        tensors: HashMap<String, Tensor>,
        config: serde_json::Value,
    ) -> Result<Self, Box<dyn error::Error>> {
        let mut layers = Vec::new();
        let n_layer = get_usize(&config, "/n_layer")?;
        for i in 0..n_layer {
            layers.push(Layer::new(&tensors, i)?);
        }

        let num_e = get_usize(&config, "/n_embd")?;
        let num_h = get_usize(&config, "/n_head")?;
        let num_i = num_e / num_h;

        Ok(Self {
            wte_weight: get_tensor(&tensors, "wte.weight")?,
            wpe_weight: get_tensor(&tensors, "wpe.weight")?,
            layers,
            ln_f_weight: get_tensor(&tensors, "ln_f.weight")?,
            ln_f_bias: get_tensor(&tensors, "ln_f.bias")?,

            num_e,
            num_h,
            num_i,

            eos_token_id: get_usize(&config, "/eos_token_id")?,
            layer_norm_epsilon: get_f64(&config, "/layer_norm_epsilon")?,
            n_ctx: get_usize(&config, "/n_ctx")?,
        })
    }

    pub fn run(
        &self,
        tokenizer: Tokenizer,
        temperature: f64,
        top_p: f64,
    ) -> Result<(), Box<dyn error::Error>> {
        println!(
            "\x1b[37m\
            The provided model is for text completion. \
            Please type text after \x1b[3mprompt>\x1b[23m and hit enter. \
            Control-C to quit.\
            \x1b[39m"
        );

        let mut engine = CpuEngine::serial();
        let mut decoder = IncrementalUtf8Decoder::new();

        let mut caches = Vec::new();
        for _ in &self.layers {
            let cache = Cache {
                k: Tensor::from_vec_col_major::<f32>(vec![self.num_i, 0, self.num_h], vec![])?,
                v: Tensor::from_vec_col_major::<f32>(vec![self.num_i, 0, self.num_h], vec![])?,
            };
            caches.push(cache)
        }

        print!("\x1b[37mprompt>\x1b[39m ");
        stdout().flush().unwrap();

        let mut prompt = String::new();
        stdin().read_line(&mut prompt).unwrap();
        let prompt = prompt.trim_end_matches(['\r', '\n']);

        let prompt_token_ids = tokenize(prompt, &tokenizer);
        if prompt_token_ids.is_empty() {
            eprintln!("The prompt shouldn’t be empty.");
            return Ok(());
        }

        let mut token_id = 0usize;

        let mut statistics = Statistics::new();
        let mut eos_token_generated = false;
        print!("\x1b[37moutput>\x1b[39m ");
        stdout().flush().unwrap();
        for position in 0..self.n_ctx {
            if position < prompt_token_ids.len() {
                token_id = prompt_token_ids[position];
                statistics.num_prompted_tokens += 1;

                let decoded = decode(&tokenizer.token_id_to_token[&token_id], &mut decoder);
                print!("\x1b[90m{decoded}\x1b[39m");
                stdout().flush().unwrap();
            }

            let x = self.transformer(token_id, position, &mut caches, &mut engine)?;
            statistics.num_processed_tokens += 1;

            if position >= prompt_token_ids.len() - 1 {
                token_id = sample_next_token_id(&x, temperature, top_p, &mut engine).unwrap();
                statistics.num_generated_tokens += 1;

                if token_id == self.eos_token_id {
                    eos_token_generated = true;
                    break;
                } else {
                    let decoded = decode(&tokenizer.token_id_to_token[&token_id], &mut decoder);
                    print!("{decoded}");
                    stdout().flush().unwrap();
                }
            }
        }
        println!();
        if !eos_token_generated {
            println!("\x1b[37mContext length reached. Stop generating.\x1b[39m");
        }
        statistics.print();

        Ok(())
    }

    fn transformer(
        &self,
        token_id: usize,
        position: usize,
        caches: &mut [Cache],
        engine: &mut CpuEngine,
    ) -> Result<Tensor, tenferro_tensor::Error> {
        let token_embedding = self.wte_weight.slice(
            SliceConfig {
                starts: vec![0, token_id],
                limits: vec![self.num_e, token_id + 1],
                strides: vec![1, 1],
            },
            engine,
        )?; // [num_e, 1]
        let token_embedding = token_embedding.reshape(&[self.num_e], engine)?; // [num_e]

        let position_embedding = self.wpe_weight.slice(
            SliceConfig {
                starts: vec![0, position],
                limits: vec![self.num_e, position + 1],
                strides: vec![1, 1],
            },
            engine,
        )?; // [num_e, 1]
        let position_embedding = position_embedding.reshape(&[self.num_e], engine)?; // [num_e]

        let mut x = token_embedding.add(&position_embedding, engine)?; // [num_e]

        for (layer, cache) in zip(&self.layers, caches) {
            let y = x.layer_norm(
                0,
                Some(&layer.ln_1_weight),
                Some(&layer.ln_1_bias),
                self.layer_norm_epsilon,
                engine,
            )?; // [num_e]

            // num_q is num_e*3.
            let y = [&y, &layer.attn_c_attn_weight].einsum("e,qe->q", engine)?; // [num_q]
            let y = y.add(&layer.attn_c_attn_bias, engine)?; // [num_q]
            let y = y.reshape(&[self.num_e, 3], engine)?; // [num_e, 3]

            let q = y.slice(
                SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![self.num_e, 1],
                    strides: vec![1, 1],
                },
                engine,
            )?; // [num_e, 1]
            let k = y.slice(
                SliceConfig {
                    starts: vec![0, 1],
                    limits: vec![self.num_e, 2],
                    strides: vec![1, 1],
                },
                engine,
            )?; // [num_e, 1]
            let v = y.slice(
                SliceConfig {
                    starts: vec![0, 2],
                    limits: vec![self.num_e, 3],
                    strides: vec![1, 1],
                },
                engine,
            )?; // [num_e, 1]

            let q = q.reshape(&[self.num_i, self.num_h], engine)?; // [num_i, num_h]
            let k = k.reshape(&[self.num_i, 1, self.num_h], engine)?; // [num_i, 1, num_h]
            let v = v.reshape(&[self.num_i, 1, self.num_h], engine)?; // [num_i, 1, num_h]

            // num_p is `position + 1`.
            cache.k = Tensor::concatenate(&[&cache.k, &k], 1, engine)?; // [num_i, num_p, num_h]
            cache.v = Tensor::concatenate(&[&cache.v, &v], 1, engine)?; // [num_i, num_p, num_h]

            let y = [&q, &cache.k].einsum("ih,iph->ph", engine)?; // [num_p, num_h]
            let y = y.scale_real(1.0 / (self.num_i as f64).sqrt(), engine)?; // [num_p, num_h]
            let y = y.softmax(0, engine)?; // [num_p, num_h]
            let y = [&y, &cache.v].einsum("ph,iph->ih", engine)?; // [num_i, num_h]
            let y = y.reshape(&[self.num_e], engine)?; // [num_e]
            let y = [&y, &layer.attn_c_proj_weight].einsum("e,Ee->E", engine)?; // [num_e]
            let y = y.add(&layer.attn_c_proj_bias, engine)?; // [num_e]

            x = x.add(&y, engine)?; // [num_e]

            let y = x.layer_norm(
                0,
                Some(&layer.ln_2_weight),
                Some(&layer.ln_2_bias),
                self.layer_norm_epsilon,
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
            Some(&self.ln_f_weight),
            Some(&self.ln_f_bias),
            self.layer_norm_epsilon,
            engine,
        )?; // [num_e]

        let x = [&x, &self.wte_weight].einsum("e,ev->v", engine)?; // [num_v]

        Ok(x)
    }
}

fn tokenize(prompt: &str, tokenizer: &Tokenizer) -> Vec<usize> {
    let mut chunks = Vec::new();
    for (i_line, line) in prompt.split("\n").enumerate() {
        if i_line >= 1 {
            chunks.push(String::from("\n"));
        }

        for (i_word, word) in line.split(" ").enumerate() {
            let text = if i_word == 0 && !word.is_empty() {
                String::from(word)
            } else if i_word >= 1 {
                format!(" {word}")
            } else {
                continue;
            };

            let chunk = text
                .bytes()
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
                .collect();

            chunks.push(chunk);
        }
    }

    let tokens = tokenizer.byte_pair_encode(chunks);
    tokens
        .iter()
        .map(|token| tokenizer.token_to_token_id[token])
        .collect()
}

fn decode(encoded_text: &str, decoder: &mut IncrementalUtf8Decoder) -> String {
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

    decoder.decode(new_buffer)
}
