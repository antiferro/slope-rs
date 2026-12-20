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

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::io::{Write, stdin, stdout};
use std::iter::zip;

use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_runtime::{CoreOps, Engine, SliceConfig, Tensor};

use crate::decoder::IncrementalUtf8Decoder;
use crate::loader::{get_f64, get_tensor, get_usize};
use crate::sampler::sample_next_token_id;
use crate::statistics::Statistics;
use crate::tokenizer::Tokenizer;

struct Cache {
    k: Tensor,
    v: Tensor,
}

struct Layer<'a> {
    input_layernorm: &'a Tensor,
    q_proj: &'a Tensor,
    k_proj: &'a Tensor,
    v_proj: &'a Tensor,
    o_proj: &'a Tensor,
    post_attention_layernorm: &'a Tensor,
    gate_proj: &'a Tensor,
    up_proj: &'a Tensor,
    down_proj: &'a Tensor,
}

impl<'a> Layer<'a> {
    #[rustfmt::skip]
    fn new(tensors: &'a HashMap<String, Tensor>, i: usize) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            input_layernorm:          get_tensor(tensors, &format!("model.layers.{i}.input_layernorm.weight"         ))?,
            q_proj:                   get_tensor(tensors, &format!("model.layers.{i}.self_attn.q_proj.weight"        ))?,
            k_proj:                   get_tensor(tensors, &format!("model.layers.{i}.self_attn.k_proj.weight"        ))?,
            v_proj:                   get_tensor(tensors, &format!("model.layers.{i}.self_attn.v_proj.weight"        ))?,
            o_proj:                   get_tensor(tensors, &format!("model.layers.{i}.self_attn.o_proj.weight"        ))?,
            post_attention_layernorm: get_tensor(tensors, &format!("model.layers.{i}.post_attention_layernorm.weight"))?,
            gate_proj:                get_tensor(tensors, &format!("model.layers.{i}.mlp.gate_proj.weight"           ))?,
            up_proj:                  get_tensor(tensors, &format!("model.layers.{i}.mlp.up_proj.weight"             ))?,
            down_proj:                get_tensor(tensors, &format!("model.layers.{i}.mlp.down_proj.weight"           ))?,
        })
    }
}

pub struct Model<'a> {
    embed_tokens: &'a Tensor,
    layers: Vec<Layer<'a>>,
    norm: &'a Tensor,
    lm_head: &'a Tensor,

    num_e: usize,
    num_h: usize,
    num_k: usize,
    num_i: usize,

    eos_token_id: usize,
    rms_norm_eps: f64,
    rope_theta: f64,
}

impl<'a> Model<'a> {
    pub fn new(
        tensors: &'a HashMap<String, Tensor>,
        config: serde_json::Value,
    ) -> Result<Self, Box<dyn Error>> {
        let mut layers = Vec::new();
        let num_hidden_layers = get_usize(&config, "/num_hidden_layers")?;
        for i in 0..num_hidden_layers {
            layers.push(Layer::new(tensors, i)?);
        }

        let num_e = get_usize(&config, "/hidden_size")?;
        let num_h = get_usize(&config, "/num_attention_heads")?;
        let num_k = get_usize(&config, "/num_key_value_heads")?;
        let num_i = num_e / num_h;

        Ok(Self {
            embed_tokens: get_tensor(tensors, "model.embed_tokens.weight")?,
            layers,
            norm: get_tensor(tensors, "model.norm.weight")?,
            lm_head: get_tensor(tensors, "lm_head.weight")?,

            num_e,
            num_h,
            num_k,
            num_i,

            eos_token_id: get_usize(&config, "/eos_token_id")?,
            rms_norm_eps: get_f64(&config, "/rms_norm_eps")?,
            rope_theta: get_f64(&config, "/rope_theta")?,
        })
    }

    pub fn run(
        &self,
        tokenizer: Tokenizer,
        temperature: f64,
        top_p: f64,
    ) -> Result<(), Box<dyn Error>> {
        println!(
            "\x1b[90m\
            The provided model is for chat conversation. \
            Please type text after \x1b[3mprompt>\x1b[23m and hit the enter key. \
            Control-C to quit.\
            \x1b[39m"
        );
        println!(
            "\x1b[90m\
            Model type: llama • \
            Sampling temperature: {temperature:?} • \
            Sampling top-p: {top_p:?}\
            \x1b[39m"
        );

        let mut token_id = usize::MAX;
        let mut engine = CpuEngine::serial();
        let mut decoder = IncrementalUtf8Decoder::new();

        let mut caches = Vec::new();
        for _ in &self.layers {
            let cache = Cache {
                k: Tensor::from_vec_col_major::<f32>(vec![self.num_i, 0, self.num_k], vec![])?,
                v: Tensor::from_vec_col_major::<f32>(vec![self.num_i, 0, self.num_k], vec![])?,
            };
            caches.push(cache)
        }

        let mut is_first = true;
        let mut position = 0usize;
        loop {
            print!("\x1b[90mprompt>\x1b[39m ");
            stdout().flush()?;
            let mut prompt_buffer = String::new();
            if stdin().read_line(&mut prompt_buffer).is_err() {
                println!("\x1b[90mFailed to read your input. Please type again.\x1b[39m");
                continue;
            };
            let prompt = prompt_buffer.trim_end_matches(['\r', '\n']);

            // Hardcoded chat template for TinyLlama-1.1B-Chat-v1.0
            // It may not work for the other llama models.
            let mut prompt_token_ids = Vec::new();
            if is_first {
                prompt_token_ids.extend(tokenize(&tokenizer, " <|user|>\n")?);
            } else {
                prompt_token_ids.push(self.eos_token_id);
                prompt_token_ids.extend(tokenize(&tokenizer, "\n")?);
                prompt_token_ids.extend(tokenize(&tokenizer, "<|user|>\n")?);
            }
            is_first = false;
            prompt_token_ids.extend(tokenize(&tokenizer, prompt)?);
            prompt_token_ids.push(self.eos_token_id);
            prompt_token_ids.extend(tokenize(&tokenizer, "\n")?);
            prompt_token_ids.extend(tokenize(&tokenizer, "<|assistant|>\n")?);

            let mut statistics = Statistics::new();
            for sub_position in 0.. {
                if sub_position < prompt_token_ids.len() {
                    token_id = prompt_token_ids[sub_position];
                    statistics.num_prompted_tokens += 1;

                    if sub_position == prompt_token_ids.len() - 1 {
                        print!("\x1b[K");
                    } else {
                        print!("{}\r", ['|', '/', '-', '\\'][sub_position % 4]);
                    }
                    stdout().flush()?;
                };

                let x = self.transformer(&mut caches, token_id, position, &mut engine)?;
                statistics.num_processed_tokens += 1;
                position += 1;

                if sub_position >= prompt_token_ids.len() - 1 {
                    token_id = sample_next_token_id(&x, temperature, top_p, &mut engine)?;
                    statistics.num_generated_tokens += 1;

                    if token_id == self.eos_token_id {
                        break;
                    } else {
                        let decoded = decode(&mut decoder, &tokenizer, token_id)?;
                        print!("{decoded}");
                        stdout().flush()?;
                    }
                }
            }
            println!();
            statistics.print();
        }
    }

    fn transformer(
        &self,
        caches: &mut [Cache],
        token_id: usize,
        position: usize,
        engine: &mut dyn Engine,
    ) -> Result<Tensor, tenferro_tensor::Error> {
        let x = Tensor::from_vec_col_major(
            vec![self.num_i / 2],
            (0..(self.num_i as u16 / 2)).map(f32::from).collect(),
        )?; // [num_i÷2]
        let x = x.scale_real(-2.0 / (self.num_i as f64), engine)?; // [num_i÷2]
        let x =
            Tensor::from_vec_col_major(vec![], vec![self.rope_theta as f32])?.pow(&x, engine)?; // [num_i÷2]
        let x = x.scale_real(position as f64, engine)?; // [num_i÷2]

        let cos_vec = x.cos(engine)?; // [num_i÷2]
        let sin_vec = x.sin(engine)?; // [num_i÷2]

        let cos_vec = cos_vec.broadcast_in_dim(&[self.num_i / 2, 2], &[0], engine)?; // [num_i÷2, 2]
        let sin_vec = sin_vec.broadcast_in_dim(&[self.num_i / 2, 2], &[0], engine)?; // [num_i÷2, 2]

        let cos_vec = cos_vec.reshape(&[self.num_i, 1], engine)?; // [num_i, 1]
        let sin_vec = sin_vec.reshape(&[self.num_i, 1], engine)?; // [num_i, 1]

        let x = self.embed_tokens.slice(
            SliceConfig {
                starts: vec![0, token_id],
                limits: vec![self.num_e, token_id + 1],
                strides: vec![1, 1],
            },
            engine,
        )?; // [num_e, 1]
        let mut x = x.reshape(&[self.num_e], engine)?; // [num_e]

        for (layer, cache) in zip(&self.layers, caches) {
            let y = x.rms_norm(
                0,
                Some(layer.input_layernorm),
                None,
                self.rms_norm_eps,
                engine,
            )?; // [num_e]

            // num_j is num_i*num_k.
            let q = [&y, layer.q_proj].einsum("e,eE->E", engine)?; // [num_e]
            let k = [&y, layer.k_proj].einsum("e,ej->j", engine)?; // [num_j]
            let v = [&y, layer.v_proj].einsum("e,ej->j", engine)?; // [num_j]

            let q = q.reshape(&[self.num_i, self.num_h], engine)?; // [num_i, num_h]
            let k = k.reshape(&[self.num_i, self.num_k], engine)?; // [num_i, num_k]
            let v = v.reshape(&[self.num_i, self.num_k], engine)?; // [num_i, num_k]

            let q_half_1 = q.slice(
                SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![self.num_i / 2, self.num_h],
                    strides: vec![1, 1],
                },
                engine,
            )?; // [num_i÷2, num_h]
            let k_half_1 = k.slice(
                SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![self.num_i / 2, self.num_k],
                    strides: vec![1, 1],
                },
                engine,
            )?; // [num_i÷2, num_k]

            let q_half_2 = q.slice(
                SliceConfig {
                    starts: vec![self.num_i / 2, 0],
                    limits: vec![self.num_i, self.num_h],
                    strides: vec![1, 1],
                },
                engine,
            )?; // [num_i÷2, num_h]
            let k_half_2 = k.slice(
                SliceConfig {
                    starts: vec![self.num_i / 2, 0],
                    limits: vec![self.num_i, self.num_k],
                    strides: vec![1, 1],
                },
                engine,
            )?; // [num_i÷2, num_k]

            let q_rotated = Tensor::concatenate(&[&q_half_2.neg(engine)?, &q_half_1], 0, engine)?; // [num_i, num_h]
            let k_rotated = Tensor::concatenate(&[&k_half_2.neg(engine)?, &k_half_1], 0, engine)?; // [num_i, num_k]

            // RoPE
            let q = q
                .mul(&cos_vec, engine)?
                .add(&q_rotated.mul(&sin_vec, engine)?, engine)?; // [num_i, num_h]
            let k = k
                .mul(&cos_vec, engine)?
                .add(&k_rotated.mul(&sin_vec, engine)?, engine)?; // [num_i, num_k]

            let k = k.reshape(&[self.num_i, 1, self.num_k], engine)?; // [num_i, 1, num_k]
            let v = v.reshape(&[self.num_i, 1, self.num_k], engine)?; // [num_i, 1, num_k]

            // KV-cache
            let num_p = position + 1;
            cache.k = Tensor::concatenate(&[&cache.k, &k], 1, engine)?; // [num_i, num_p, num_k]
            cache.v = Tensor::concatenate(&[&cache.v, &v], 1, engine)?; // [num_i, num_p, num_k]

            let k = cache.k.broadcast_in_dim(
                &[self.num_i, num_p, self.num_h / self.num_k, self.num_k],
                &[0, 1, 3],
                engine,
            )?; // [num_i, num_p, num_h÷num_k, num_k]
            let v = cache.v.broadcast_in_dim(
                &[self.num_i, num_p, self.num_h / self.num_k, self.num_k],
                &[0, 1, 3],
                engine,
            )?; // [num_i, num_p, num_h÷num_k, num_k]

            let k = k.reshape(&[self.num_i, num_p, self.num_h], engine)?; // [num_i, num_p, num_h]
            let v = v.reshape(&[self.num_i, num_p, self.num_h], engine)?; // [num_i, num_p, num_h]

            // Attention
            let y = [&q, &k].einsum("ih,iph->ph", engine)?; // [num_p, num_h]
            let y = y.scale_real(1.0 / (self.num_i as f64).sqrt(), engine)?; // [num_p, num_h]
            let y = y.softmax(0, engine)?; // [num_p, num_h]
            let y = [&y, &v].einsum("ph,iph->ih", engine)?; // [num_i, num_h]
            let y = y.reshape(&[self.num_e], engine)?; // [num_e]
            let y = [&y, layer.o_proj].einsum("e,eE->E", engine)?; // [num_e]
            x = x.add(&y, engine)?; // [num_e]

            let y = x.rms_norm(
                0,
                Some(layer.post_attention_layernorm),
                None,
                self.rms_norm_eps,
                engine,
            )?; // [num_e]

            // Feed forward
            let z = [&y, layer.gate_proj].einsum("e,ef->f", engine)?; // [num_f]
            let z = z.silu(engine)?; // [num_f]
            let y = [&y, layer.up_proj].einsum("e,ef->f", engine)?; // [num_f]
            let y = y.mul(&z, engine)?; // [num_f]
            let y = [&y, layer.down_proj].einsum("f,fe->e", engine)?; // [num_e]
            x = x.add(&y, engine)?; // [num_e]
        }

        let x = x.rms_norm(0, Some(self.norm), None, self.rms_norm_eps, engine)?; // [num_e]

        let x = [&x, self.lm_head].einsum("e,ev->v", engine)?; // [num_v]
        Ok(x)
    }
}

fn tokenize(tokenizer: &Tokenizer, text: &str) -> Result<Vec<usize>, Box<dyn Error>> {
    let mut chunks = Vec::new();
    let mut buffer = String::new();
    let mut prev_is_space = true;
    for a in text.chars() {
        match a {
            ' ' => {
                if !prev_is_space {
                    chunks.push(buffer.clone());
                    buffer.clear();
                };

                buffer.push('\u{2581}');
                prev_is_space = true;
            }
            a => {
                buffer.push(a);
                prev_is_space = false;
            }
        }
    }
    if !buffer.is_empty() {
        chunks.push(buffer);
    }

    let tokens = chunks
        .iter()
        .flat_map(|chunk| tokenizer.byte_pair_encode(chunk));

    let mut token_ids = Vec::new();
    for token in tokens {
        match tokenizer.token_to_token_id.get(&token) {
            None => {
                // Fall back to hex tokens.
                for utf8_byte in token.bytes() {
                    let token = format!("<0x{utf8_byte:02X}>");
                    let token_id = tokenizer
                        .token_to_token_id
                        .get(&token)
                        .ok_or("unknown token: {token:?}")?;
                    token_ids.push(*token_id);
                }
            }
            Some(token_id) => {
                token_ids.push(*token_id);
            }
        }
    }
    Ok(token_ids)
}

fn decode(
    decoder: &mut IncrementalUtf8Decoder,
    tokenizer: &Tokenizer,
    token_id: usize,
) -> Result<String, Box<dyn Error>> {
    let token = tokenizer
        .token_id_to_token
        .get(&token_id)
        .ok_or(format!("unknown token id: {token_id:?}"))?;

    let hex_digits = HashSet::from([
        Some('0'),
        Some('1'),
        Some('2'),
        Some('3'),
        Some('4'),
        Some('5'),
        Some('6'),
        Some('7'),
        Some('8'),
        Some('9'),
        Some('A'),
        Some('B'),
        Some('C'),
        Some('D'),
        Some('E'),
        Some('F'),
    ]);

    let mut chars = token.chars();
    let decoded = if chars.next() == Some('<')
        && chars.next() == Some('0')
        && chars.next() == Some('x')
        && hex_digits.contains(&chars.next())
        && hex_digits.contains(&chars.next())
        && chars.next() == Some('>')
        && chars.next().is_none()
    {
        // `token` is a hex token like "<0x0A>".
        let utf8_byte = u8::from_str_radix(&token[3..5], 16).unwrap();
        decoder.decode(&[utf8_byte])
    } else {
        format!("{}{}", decoder.flush(), token.replace("\u{2581}", " "))
    };
    let decoded = decoded.replace(|a: char| a != '\n' && a.is_control(), "");
    Ok(decoded)
}
