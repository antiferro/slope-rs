use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::iter::zip;
use std::path::Path;
use std::time::Instant;

use serde_json::Value;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_runtime::{CoreOps, SliceConfig, Tensor};

use crate::sampler::Sampler;
use crate::util::byte_pair_encode;

// TODO: argument order
// TODO: top_p
// TODO: model_dir as Path
pub fn run_gpt2(temperature: f64, prompt: &str, model_dir: &str) -> Result<(), Box<dyn Error>> {
    // TODO: reduce `?`
    let model = Model::from_files(Path::new(model_dir))?;
    let prompt_token_ids = tokenize(prompt, &model)?;
    generate(prompt_token_ids, &model, temperature)?;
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
    token_to_token_id: HashMap<String, usize>,
    token_id_to_token: HashMap<usize, String>,
    token_pair_to_rank: HashMap<(String, String), u32>, // TODO: u32 -> usize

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
    fn from_files(model_dir: &Path) -> Result<Self, Box<dyn Error>> {
        // TODO: read tokenizer.json

        let token_to_token_id: HashMap<String, usize> = {
            let path = model_dir.join("vocab.json");
            let file = File::open(path)?;
            let reader = BufReader::new(file);
            serde_json::from_reader(reader)?
        };

        let token_id_to_token = token_to_token_id
            .iter()
            .map(|(token, token_id)| (*token_id, token.clone()))
            .collect();

        let token_pair_to_rank = {
            let path = model_dir.join("merges.txt");
            let file = File::open(path)?;
            let reader = BufReader::new(file);

            let mut token_pair_to_rank = HashMap::new();
            let mut rank = 0u32;
            for line in reader.lines().map_while(Result::ok) {
                // Skip a comment line.
                if line.starts_with("#") {
                    continue;
                }

                let mut split = line.split(" ");
                let token1 = split.next().unwrap().to_string();
                let token2 = split.next().unwrap().to_string();
                token_pair_to_rank.insert((token1, token2), rank);
                rank += 1;
            }
            token_pair_to_rank
        };

        let config: HashMap<String, Value> = {
            let path = model_dir.join("config.json");
            let file = File::open(path)?;
            let reader = BufReader::new(file);
            serde_json::from_reader(reader)?
        };

        let num_e = config["n_embd"].as_u64().unwrap() as usize;
        let num_h = config["n_head"].as_u64().unwrap() as usize;
        let num_i = num_e / num_h;

        let tensors = {
            let path = model_dir.join("model.safetensors");
            safetenferro::load_safetensors_permuted(path)?
        };

        let layers = {
            let mut layers = Vec::new();
            let n_layer = config["n_layer"].as_u64().unwrap() as usize;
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
            token_to_token_id,
            token_id_to_token,
            token_pair_to_rank,

            num_e,
            num_h,
            num_i,

            n_ctx: config["n_ctx"].as_u64().unwrap() as usize,
            layer_norm_epsilon: config["layer_norm_epsilon"].as_f64().unwrap(),

            wte_weight: tensors["wte.weight"].duplicate()?,
            wpe_weight: tensors["wpe.weight"].duplicate()?,
            layers,
            ln_f_weight: tensors["ln_f.weight"].duplicate()?,
            ln_f_bias: tensors["ln_f.bias"].duplicate()?,
        };
        Ok(model)
    }
}

fn tokenize(prompt: &str, model: &Model) -> Result<Vec<usize>, Box<dyn Error>> {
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

    let token_ids = byte_pair_encode(chunks, &model.token_to_token_id, &model.token_pair_to_rank);

    if token_ids.is_empty() {
        return Err("Your prompt should not be empty.".into());
    } else if token_ids.len() >= model.n_ctx {
        return Err("Your prompt exceeds the context length. Try shorter prompt.".into());
    }

    Ok(token_ids)
}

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
    model: &Model,
    temperature: f64,
) -> Result<(), Box<dyn Error>> {
    let mut num_prompted_tokens = 0usize;
    let mut num_processed_tokens = 0usize;
    let mut num_generated_tokens = 0usize;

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

    let performance_timer = Instant::now();
    for position in 0..model.n_ctx {
        if position < prompt_token_ids.len() {
            token_id = prompt_token_ids[position];
            let decoded = decode(&model.token_id_to_token[&token_id], &mut utf8_buffer);
            print!("\x1b[1;90m{decoded}\x1b[22;39m");
            std::io::stdout().flush()?;
            num_prompted_tokens += 1;
        }

        let x = transformer(&mut caches, token_id, position, model, &mut engine)?;
        num_processed_tokens += 1;

        if position >= prompt_token_ids.len() - 1 {
            token_id = x.sample(temperature, 0.0, &mut engine)?;
            let decoded = decode(&model.token_id_to_token[&token_id], &mut utf8_buffer);
            print!("\x1b[1m{decoded}\x1b[22m");
            std::io::stdout().flush()?;
            num_generated_tokens += 1;
        }
    }
    println!();
    let performance_time = performance_timer.elapsed().as_secs_f64();

    macro_rules! pluralize {
        ($a:ident) => {
            if $a == 1 { "token" } else { "tokens" }
        };
    }

    println!("\x1b[90mTook {performance_time:.3} s\x1b[39m");
    println!(
        "\x1b[90m{num_prompted_tokens} {} prompted\x1b[39m",
        pluralize!(num_prompted_tokens)
    );
    println!(
        "\x1b[90m{num_processed_tokens} {} processed by the transformer \
        ({:.3} tok/s)\x1b[39m",
        pluralize!(num_prompted_tokens),
        (num_processed_tokens as f64) / performance_time
    );
    println!(
        "\x1b[90m{num_generated_tokens} {} generated\x1b[39m",
        pluralize!(num_generated_tokens)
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
