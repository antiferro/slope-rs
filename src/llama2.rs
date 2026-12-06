use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::File;
use std::io::{BufReader, Write};
use std::iter::zip;
use std::path::Path;
use std::time::Instant;

use safetenferro::load_safetensors_permuted;
use serde_json::Value;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_runtime::{CoreOps, SliceConfig, Tensor};

use crate::sampler::Sampler;
use crate::statistics::print_statistics;
use crate::tokenizer::read_tokenizer_json;

// TODO: temperature: f64
// TODO: model_dir as Path
pub fn run_llama2(temperature: f32, top_p: f32, model_dir: &str) -> Result<(), Box<dyn Error>> {
    let model = Model::from_files(Path::new(model_dir))?;
    generate(&model, temperature as f64, 0.0)?; // TODO: top_p
    Ok(())
}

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
    token_to_token_id: HashMap<String, usize>,
    token_id_to_token: HashMap<usize, String>,
    token_pair_to_rank: HashMap<(String, String), u32>, // TODO u32 -> usize
    eos_token_id: usize,

    num_e: usize,
    num_h: usize,
    num_k: usize,
    num_i: usize,

    rms_norm_eps: f64,
    rope_theta: f32,

    embed_tokens: Tensor,
    layers: Vec<Layer>,
    norm: Tensor,
    lm_head: Tensor,
}

impl Model {
    fn from_files(model_dir: &Path) -> Result<Self, Box<dyn Error>> {
        let (token_to_token_id, token_id_to_token, token_pair_to_rank) =
            read_tokenizer_json(&model_dir.join("tokenizer.json"))?;

        let config: HashMap<String, Value> = {
            let path = model_dir.join("config.json");
            let file = File::open(path)?;
            let reader = BufReader::new(file);
            serde_json::from_reader(reader)?
        };

        let num_e = config["hidden_size"].as_u64().unwrap() as usize;
        let num_h = config["num_attention_heads"].as_u64().unwrap() as usize;
        let num_k = config["num_key_value_heads"].as_u64().unwrap() as usize;
        let num_i = num_e / num_h;

        let tensors = {
            let path = model_dir.join("model.safetensors");
            load_safetensors_permuted(path)?
        };

        let layers = {
            let mut layers = Vec::new();
            let num_hidden_layers = config["num_hidden_layers"].as_u64().unwrap() as usize;
            for i in 0..num_hidden_layers {
                let layer = Layer {
                    input_layernorm: tensors[&format!("model.layers.{i}.input_layernorm.weight")]
                        .duplicate()?,
                    q_proj: tensors[&format!("model.layers.{i}.self_attn.q_proj.weight")]
                        .duplicate()?,
                    k_proj: tensors[&format!("model.layers.{i}.self_attn.k_proj.weight")]
                        .duplicate()?,
                    v_proj: tensors[&format!("model.layers.{i}.self_attn.v_proj.weight")]
                        .duplicate()?,
                    o_proj: tensors[&format!("model.layers.{i}.self_attn.o_proj.weight")]
                        .duplicate()?,
                    post_attention_layernorm: tensors
                        [&format!("model.layers.{i}.post_attention_layernorm.weight")]
                        .duplicate()?,
                    gate_proj: tensors[&format!("model.layers.{i}.mlp.gate_proj.weight")]
                        .duplicate()?,
                    up_proj: tensors[&format!("model.layers.{i}.mlp.up_proj.weight")]
                        .duplicate()?,
                    down_proj: tensors[&format!("model.layers.{i}.mlp.down_proj.weight")]
                        .duplicate()?,
                };
                layers.push(layer);
            }
            layers
        };

        let model = Self {
            token_to_token_id,
            token_id_to_token,
            token_pair_to_rank,
            eos_token_id: config["eos_token_id"].as_u64().unwrap() as usize,

            num_e,
            num_h,
            num_k,
            num_i,

            rms_norm_eps: config["rms_norm_eps"].as_f64().unwrap(),
            rope_theta: config["rope_theta"].as_f64().unwrap() as f32,

            embed_tokens: tensors["model.embed_tokens.weight"].duplicate()?,
            layers,
            norm: tensors["model.norm.weight"].duplicate()?,
            lm_head: tensors["lm_head.weight"].duplicate()?,
        };
        Ok(model)
    }
}

fn tokenize(input: String, model: &Model) -> Vec<usize> {
    if input.is_empty() {
        return Vec::new();
    }

    // TODO: Make it correct! For example: input "a  b" -> wrong result.

    let mut raw_tokens = Vec::new();
    for (i, word) in input.split(' ').enumerate() {
        let raw_token = if i == 0 { word } else { &format!(" {word}") };
        let raw_token = raw_token.replace(" ", "\u{2581}");
        raw_tokens.push(raw_token);
    }

    println!("{raw_tokens:?}");

    byte_pair_encode(
        raw_tokens,
        &model.token_to_token_id,
        &model.token_pair_to_rank,
    )
}

fn byte_pair_encode(
    raw_tokens: Vec<String>,
    token_to_id: &HashMap<String, usize>, // I added & 2026-11-28
    ranks: &HashMap<(String, String), u32>, // I added & 2026-11-28
) -> Vec<usize> {
    let mut ids = Vec::new();
    for raw_token in raw_tokens.iter() {
        if token_to_id.contains_key(raw_token) {
            // `raw_token` is already a valid token.
            ids.push(token_to_id[raw_token]);
        } else {
            // `raw_token` is not a valid token.
            // Split `raw_token` and get valid tokens with the merge algorithm.
            let mut tokens: Vec<String> = raw_token.chars().map(|x| x.to_string()).collect();
            while tokens.len() >= 2 {
                let pairs = {
                    let mut pairs = Vec::with_capacity(tokens.len() - 1);
                    for i_char in 0..tokens.len() - 1 {
                        let token0 = tokens[i_char].clone();
                        let token1 = tokens[i_char + 1].clone();
                        pairs.push((token0, token1));
                    }
                    pairs
                };
                let mut best_rank = u32::MAX;
                let mut best_i_pair = usize::MAX;
                for (i_pair, pair) in pairs.iter().enumerate() {
                    if ranks.contains_key(pair) && ranks[pair] < best_rank {
                        best_rank = ranks[pair];
                        best_i_pair = i_pair;
                    }
                }
                if best_i_pair == usize::MAX {
                    break;
                }

                tokens[best_i_pair] = format!("{}{}", tokens[best_i_pair], tokens[best_i_pair + 1]);
                tokens.remove(best_i_pair + 1);
            }

            for token in tokens {
                match token_to_id.get(&token) {
                    Some(token_id) => {
                        ids.push(token_to_id[&token]);
                    }
                    None => {
                        for byte in token.bytes() {
                            // Fallback to hex.
                            ids.push(token_to_id[&format!("<0x{byte:02X}>")]);
                        }
                    }
                }
            }
        }
    }
    ids
}

fn hex_token_to_byte(token: String) -> Option<u8> {
    // No regex challenge :)

    let mut chars = token.chars();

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

    if chars.next() == Some('<')
        && chars.next() == Some('0')
        && chars.next() == Some('x')
        && hex_digits.contains(&chars.next())
        && hex_digits.contains(&chars.next())
        && chars.next() == Some('>')
        && chars.next() == None
    {
        Some(u8::from_str_radix(&token[3..5], 16).unwrap())
    } else {
        None
    }
}

fn decode(encoded_text: &str, utf8_buffer: &mut Vec<u8>) -> String {
    match hex_token_to_byte(String::from(encoded_text)) {
        Some(byte) => {
            let mut buffer = utf8_buffer.clone();
            buffer.push(byte);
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
        None => {
            let mut text = String::new();

            if !utf8_buffer.is_empty() {
                text.push(char::REPLACEMENT_CHARACTER);
            }
            utf8_buffer.clear();

            text.push_str(&encoded_text.replace("\u{2581}", " "));

            text
        }
    }
}

struct Cache {
    k: Tensor,
    v: Tensor,
}

// TODO: share the stats ("n tokens generated" etc.) subroutine
// with my gpt2 inference code.
fn generate(model: &Model, temperature: f64, top_p: f32) -> Result<(), Box<dyn Error>> {
    let mut utf8_buffer = Vec::new();

    let mut engine = CpuEngine::serial();

    let mut caches = Vec::new();
    for _ in &model.layers {
        let cache = Cache {
            k: Tensor::from_vec_col_major::<f32>(vec![model.num_i, 0, model.num_k], vec![])?,
            v: Tensor::from_vec_col_major::<f32>(vec![model.num_i, 0, model.num_k], vec![])?,
        };
        caches.push(cache)
    }

    let mut pos = 0usize;
    let mut first = true;
    loop {
        print!("> ");
        std::io::stdout().flush()?;
        let mut prompt = String::new();
        std::io::stdin().read_line(&mut prompt)?;
        prompt.pop(); // Remove new line at the end of the string.
        println!("{prompt:?}");

        let newline_id = model.token_to_token_id["<0x0A>"];

        let mut ids = Vec::<usize>::new();
        if first {
            ids.extend_from_slice(&tokenize(String::from(" <|user|>"), model)[..]);
            first = false;
        } else {
            ids.push(newline_id);
            ids.extend_from_slice(&tokenize(String::from("<|user|>"), model)[..]);
        }
        ids.push(newline_id);
        ids.extend_from_slice(&tokenize(String::from(prompt), model)[..]);
        ids.push(model.eos_token_id);
        ids.push(newline_id);
        ids.extend_from_slice(&tokenize(String::from("<|assistant|>"), model)[..]);
        ids.push(newline_id);

        let mut token_id = 0usize;

        let mut num_prompted_tokens = 0usize;
        let mut num_processed_tokens = 0usize;
        let mut num_generated_tokens = 0usize;

        let performance_timer = Instant::now();
        for position_sub in 0.. {
            // 0.. Good syntax Rust!

            if position_sub < ids.len() {
                token_id = ids[position_sub];
                num_prompted_tokens += 1;

                // TODO: `decode` function
                let decoded = decode(&model.token_id_to_token[&token_id], &mut utf8_buffer);
                print!("\x1b[1;90m{decoded}\x1b[22;39m");
                std::io::stdout().flush()?;
            };

            let x = transformer(&mut caches, token_id, pos, model, &mut engine)?;
            num_processed_tokens += 1;
            pos += 1;

            if position_sub >= ids.len() - 1 {
                token_id = x.sample(temperature, top_p, &mut engine)?;
                num_generated_tokens += 1;

                if token_id == model.eos_token_id {
                    break;
                } else {
                    let decoded = decode(&model.token_id_to_token[&token_id], &mut utf8_buffer);
                    print!("\x1b[1m{decoded}\x1b[22m");
                    std::io::stdout().flush()?;
                }
            }
        }
        println!();
        let performance_time = performance_timer.elapsed().as_secs_f64();

        print_statistics(
            performance_time,
            num_prompted_tokens,
            num_processed_tokens,
            num_generated_tokens,
        );
    }

    Ok(())
}

fn transformer(
    caches: &mut Vec<Cache>,
    token_id: usize,
    position: usize,
    model: &Model,
    engine: &mut CpuEngine,
) -> Result<Tensor, Box<dyn Error>> {
    let x = Tensor::from_vec_col_major(
        vec![model.num_i / 2],
        (0..(model.num_i / 2)).map(|a| a as f32).collect(),
    )?; // [num_i÷2]
    let x = x.scale_real(-2.0 / (model.num_i as f64), engine)?; // [num_i÷2]
    let x = Tensor::from_vec_col_major(vec![1], vec![model.rope_theta])?.pow(&x, engine)?; // [num_i÷2]
    let x = x.scale_real(position as f64, engine)?; // [num_i÷2]

    let cos_vec = x.cos(engine)?; // [num_i÷2]
    let sin_vec = x.sin(engine)?; // [num_i÷2]

    let cos_vec = cos_vec.broadcast_in_dim(&[model.num_i / 2, 2], &[0], engine)?; // [num_i÷2, 2]
    let sin_vec = sin_vec.broadcast_in_dim(&[model.num_i / 2, 2], &[0], engine)?; // [num_i÷2, 2]

    let cos_vec = cos_vec.reshape(&[model.num_i, 1], engine)?; // [num_i, 1]
    let sin_vec = sin_vec.reshape(&[model.num_i, 1], engine)?; // [num_i, 1]

    let x = model.embed_tokens.slice(
        SliceConfig {
            starts: vec![0, token_id],
            limits: vec![model.num_e, token_id + 1],
            strides: vec![1, 1],
        },
        engine,
    )?; // [num_e, 1]
    let mut x = x.reshape(&[model.num_e], engine)?; // [num_e]

    for (layer, cache) in zip(&model.layers, caches) {
        let y = x.rms_norm(
            0,
            Some(&layer.input_layernorm),
            None,
            model.rms_norm_eps,
            engine,
        )?; // [num_e]

        // num_j is num_i*num_k.
        let q = [&y, &layer.q_proj].einsum("e,eE->E", engine)?; // [num_e]
        let k = [&y, &layer.k_proj].einsum("e,ej->j", engine)?; // [num_j]
        let v = [&y, &layer.v_proj].einsum("e,ej->j", engine)?; // [num_j]

        let q = q.reshape(&[model.num_i, model.num_h], engine)?; // [num_i, num_h]
        let k = k.reshape(&[model.num_i, model.num_k], engine)?; // [num_i, num_k]
        let v = v.reshape(&[model.num_i, model.num_k], engine)?; // [num_i, num_k]

        let q_half_1 = q.slice(
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![model.num_i / 2, model.num_h],
                strides: vec![1, 1],
            },
            engine,
        )?; // [num_i÷2, num_h]
        let k_half_1 = k.slice(
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![model.num_i / 2, model.num_k],
                strides: vec![1, 1],
            },
            engine,
        )?; // [num_i÷2, num_k]

        let q_half_2 = q.slice(
            SliceConfig {
                starts: vec![model.num_i / 2, 0],
                limits: vec![model.num_i, model.num_h],
                strides: vec![1, 1],
            },
            engine,
        )?; // [num_i÷2, num_h]
        let k_half_2 = k.slice(
            SliceConfig {
                starts: vec![model.num_i / 2, 0],
                limits: vec![model.num_i, model.num_k],
                strides: vec![1, 1],
            },
            engine,
        )?; // [num_i÷2, num_k]

        let q_rotated = Tensor::concatenate(&[&q_half_2.neg(engine)?, &q_half_1], 0, engine)?; // [num_i, num_h]
        let k_rotated = Tensor::concatenate(&[&k_half_2.neg(engine)?, &k_half_1], 0, engine)?; // [num_i, num_k]

        let q = q
            .mul(&cos_vec, engine)?
            .add(&q_rotated.mul(&sin_vec, engine)?, engine)?; // [num_i, num_h]
        let k = k
            .mul(&cos_vec, engine)?
            .add(&k_rotated.mul(&sin_vec, engine)?, engine)?; // [num_i, num_k]

        let k = k.reshape(&[model.num_i, 1, model.num_k], engine)?; // [num_i, 1, num_k]
        let v = v.reshape(&[model.num_i, 1, model.num_k], engine)?; // [num_i, 1, num_k]

        let num_p = position + 1;

        cache.k = Tensor::concatenate(&[&cache.k, &k], 1, engine)?; // [num_i, num_p, num_k]
        cache.v = Tensor::concatenate(&[&cache.v, &v], 1, engine)?; // [num_i, num_p, num_k]

        let k = cache.k.broadcast_in_dim(
            &[model.num_i, num_p, model.num_h / model.num_k, model.num_k],
            &[0, 1, 3],
            engine,
        )?; // [num_i, num_p, num_h÷num_k, num_k]
        let v = cache.v.broadcast_in_dim(
            &[model.num_i, num_p, model.num_h / model.num_k, model.num_k],
            &[0, 1, 3],
            engine,
        )?; // [num_i, num_p, num_h÷num_k, num_k]

        let k = k.reshape(&[model.num_i, num_p, model.num_h], engine)?; // [num_i, num_p, num_h]
        let v = v.reshape(&[model.num_i, num_p, model.num_h], engine)?; // [num_i, num_p, num_h]

        let y = [&q, &k].einsum("ih,iph->ph", engine)?; // [num_p, num_h]
        let y = y.scale_real(1.0 / (model.num_i as f64).sqrt(), engine)?; // [num_p, num_h]
        let y = y.softmax(0, engine)?; // [num_p, num_h]
        let y = [&y, &v].einsum("ph,iph->ih", engine)?; // [num_i, num_h]
        let y = y.reshape(&[model.num_e], engine)?; // [num_e]

        let y = [&y, &layer.o_proj].einsum("e,eE->E", engine)?; // [num_e]

        x = x.add(&y, engine)?; // [num_e]

        let y = x.rms_norm(
            0,
            Some(&layer.post_attention_layernorm),
            None,
            model.rms_norm_eps,
            engine,
        )?; // [num_e]

        let z = [&y, &layer.gate_proj].einsum("e,ef->f", engine)?; // [num_f]
        let z = z.silu(engine)?; // [num_f]
        let y = [&y, &layer.up_proj].einsum("e,ef->f", engine)?; // [num_f]
        let y = y.mul(&z, engine)?; // [num_f]
        let y = [&y, &layer.down_proj].einsum("f,fe->e", engine)?; // [num_e]

        x = x.add(&y, engine)?; // [num_e]
    }

    let x = x.rms_norm(0, Some(&model.norm), None, model.rms_norm_eps, engine)?; // [num_e]

    let x = [&x, &model.lm_head].einsum("e,ev->v", engine)?; // [num_v]

    Ok(x)
}
