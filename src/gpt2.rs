use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::iter::zip;
use std::path::Path;
use std::time::Instant;

use serde_json::Value;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::TensorEinsumExt;
use tenferro_runtime::{SliceConfig, Tensor, TensorSessionOpsExt};

use crate::sampler::Sampler;
use crate::util::byte_pair_encode;

// TODO: argument order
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
        let (token_to_token_id, token_id_to_token) = {
            let path = model_dir.join("vocab.json");
            let file = File::open(path)?;
            let reader = BufReader::new(file);

            let token_to_token_id: HashMap<String, usize> = serde_json::from_reader(reader)?;
            let token_id_to_token: HashMap<usize, String> = token_to_token_id
                .iter()
                .map(|(id, token)| (*token, id.clone()))
                .collect();
            (token_to_token_id, token_id_to_token)
        };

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
                let token0 = split.next().unwrap().to_string();
                let token1 = split.next().unwrap().to_string();
                token_pair_to_rank.insert((token0, token1), rank);
                rank += 1;
            }
            token_pair_to_rank
        };

        let tensors = {
            let path = model_dir.join("model.safetensors");
            safetenferro::load_safetensors_permuted(path)?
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
    // Split `input` by "\n" and " " and get `raw_tokens`.
    // "\n" is a `raw_token` by itself.
    // " " is attached to the next word.
    let raw_tokens: Vec<String> = {
        let mut raw_tokens = Vec::new();
        for (i_line, line) in prompt.split("\n").enumerate() {
            if i_line >= 1 {
                raw_tokens.push(String::from("\n"));
            }

            for (i_word, word) in line.split(" ").enumerate() {
                if i_word == 0 && !word.is_empty() {
                    raw_tokens.push(word.to_string());
                } else if i_word >= 1 {
                    raw_tokens.push(format!(" {word}"));
                }
            }
        }
        raw_tokens
            .iter()
            .map(|raw_token| encode_unique_encoding(raw_token))
            .collect()
    };
    let ids = byte_pair_encode(
        raw_tokens,
        &model.token_to_token_id,
        &model.token_pair_to_rank,
    );
    if ids.is_empty() {
        return Err("Your prompt should not be empty.".into());
    } else if ids.len() >= model.n_ctx {
        return Err("Your prompt exceeds the context length. Try shorter prompt.".into());
    }
    Ok(ids)
}

fn encode_unique_encoding(text: &str) -> String {
    text.bytes()
        .map(|x| {
            let y = x as u32;
            TryInto::<char>::try_into(match x {
                0x00..=0x20 => y + 0x0100, // 0x0100..=0x0120
                0x21..=0x7E => y,          // 0x0021..=0x007E
                0x7F..=0xA0 => y + 0x00A2, // 0x0121..=0x0142
                0xA1..=0xAC => y,          // 0x00A1..=0x00AC
                0xAD => 0x0143,            // 0x0143 (0xAD is SOFT HYPHEN)
                0xAE..=0xFF => y,          // 0x00AE..=0x00FF
            })
            .unwrap()
        })
        .collect()
}

fn decode_unique_encoding(text: &str, utf8_buffer: &mut Vec<u8>) -> String {
    let new_buffer: Vec<u8> = text
        .chars()
        .map(|x| {
            let y = x as u32;
            (match y {
                0x0100..=0x0120 => y - 0x0100, // 0x00..=0x20
                0x0021..=0x007E => y,          // 0x21..=0x7E
                0x0121..=0x0142 => y - 0x00A2, // 0x7F..=0xA0
                0x00A1..=0x00AC => y,          // 0xA1..=0xAC
                0x0143 => 0xAD,                // 0xAD (0xAD is SOFT HYPHEN)
                0x00AE..=0x00FF => y,          // 0xAE..=0xFF
                _ => 0,
            }) as u8
        })
        .collect();

    // A token may contain only a part of UTF-8 sequence.
    // Decode it incrementally.

    let mut buffer = utf8_buffer.clone();
    buffer.extend(new_buffer);
    utf8_buffer.clear();

    let mut decoded = String::new();
    loop {
        match std::str::from_utf8(&buffer) {
            Ok(valid) => {
                decoded.push_str(valid);
                return decoded;
            }
            Err(err) => {
                let (valid, remaining) = buffer.split_at(err.valid_up_to());
                decoded.push_str(std::str::from_utf8(valid).unwrap());

                if let Some(invalid_len) = err.error_len() {
                    decoded.push(char::REPLACEMENT_CHARACTER);
                    buffer = remaining[invalid_len..].to_vec();
                } else {
                    *utf8_buffer = remaining.to_vec();
                    return decoded;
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
    let mut id = 0usize;
    let mut utf8_buffer: Vec<u8> = Vec::new();

    let mut caches = Vec::new();
    for _ in &model.layers {
        let cache = Cache {
            k: Tensor::from_vec_col_major::<f32>(vec![model.num_i, 0, model.num_h], vec![])?,
            v: Tensor::from_vec_col_major::<f32>(vec![model.num_i, 0, model.num_h], vec![])?,
        };
        caches.push(cache)
    }

    let mut engine = CpuEngine::serial();

    let performance_timer = Instant::now();
    for pos in 0..model.n_ctx {
        if pos < prompt_token_ids.len() {
            id = prompt_token_ids[pos];
            let decoded = decode_unique_encoding(&model.token_id_to_token[&id], &mut utf8_buffer);
            print!("\x1b[1;90m{decoded}\x1b[22;39m");
            std::io::stdout().flush()?;
            num_prompted_tokens += 1;
        }

        let x = transformer(id, pos, model, &mut caches, &mut engine)?;
        num_processed_tokens += 1;

        if pos >= prompt_token_ids.len() - 1 {
            id = x.sample(temperature, 0.0, &mut engine)?;
            let decoded = decode_unique_encoding(&model.token_id_to_token[&id], &mut utf8_buffer);
            print!("\x1b[1m{decoded}\x1b[22m");
            std::io::stdout().flush()?;
            num_generated_tokens += 1;
        }
    }
    println!();
    let performance_time = performance_timer.elapsed().as_secs_f64();

    println!("\x1b[90mTook {performance_time:.3} s\x1b[39m");
    println!(
        "\x1b[90m{num_prompted_tokens} {} prompted\x1b[39m",
        if num_prompted_tokens == 1 {
            "token"
        } else {
            "tokens"
        }
    );
    println!(
        "\x1b[90m{num_processed_tokens} {} processed by the transformer \
        ({:.3} tok/s)\x1b[39m",
        if num_processed_tokens == 1 {
            "token"
        } else {
            "tokens"
        },
        (num_processed_tokens as f64) / performance_time
    );
    println!(
        "\x1b[90m{num_generated_tokens} {} generated\x1b[39m",
        if num_generated_tokens == 1 {
            "token"
        } else {
            "tokens"
        }
    );

    Ok(())
}

// According to my tests
// 	   vector.matmul(&matrix)   (vector is [1, a])
// and its mathematically equivalent
//     [&vector, &matrix].einsum("a,ab->b")
// and equivalent
//     [&vector, &matrix].einsum("a,ba->b")    (matrix is transposed)
// have similar performance
// and they are noticeably faster than mathematically equivalent
// 	   matrix.matmul(&vector)   (vector is [a, 1])
// or
//     [&matrix, &vector].einsum("ab,a->b")
// or
//     [&matrix, &vector].einsum("ba,a->b")    (matrix is transposed)

// The transformer of the GPT-2 architecture.
fn transformer(
    id: usize,
    pos: usize,
    model: &Model,
    caches: &mut [Cache],
    engine: &mut CpuEngine,
) -> Result<Tensor, Box<dyn Error>> {
    let token_embedding = model.wte_weight.slice(
        SliceConfig {
            starts: vec![0, id],
            limits: vec![model.num_e, id + 1],
            strides: vec![1, 1],
        },
        engine,
    )?; // [num_e, 1]
    let token_embedding = token_embedding.reshape(&[model.num_e], engine)?; // [num_e]

    let position_embedding = model.wpe_weight.slice(
        SliceConfig {
            starts: vec![0, pos],
            limits: vec![model.num_e, pos + 1],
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

        // `num_q` is `num_e*3`.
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
