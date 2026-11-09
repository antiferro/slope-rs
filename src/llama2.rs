use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufReader, Write};
use std::iter::zip;
use std::time::Instant;

use antiferro_pretty::Pretty;
use safetenferro::load_safetensors_permuted;
use serde::Deserialize;
use serde_json::Value;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::TensorEinsumExt;
use tenferro_runtime::{SliceConfig, Tensor, TensorSessionOpsExt};

use crate::util::byte_pair_encode;

#[derive(Deserialize)]
struct ModelTokenizerJson {
    r#type: Value, // First time I use a raw identifier in *real* code!
    dropout: Value,
    unk_token: Value,
    continuing_subword_prefix: Value,
    end_of_word_suffix: Value,
    fuse_unk: Value,
    byte_fallback: Value,
    vocab: HashMap<String, usize>,
    merges: Vec<String>,
}

#[derive(Deserialize)]
struct TokenizerJson {
    version: Value,
    truncation: Value,
    padding: Value,
    added_tokens: Value,
    normalizer: Value,
    pre_tokenizer: Value,
    post_processor: Value,
    decoder: Value,
    model: ModelTokenizerJson,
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
    token_to_id: HashMap<String, usize>,
    id_to_token: HashMap<usize, String>,
    ranks: HashMap<(String, String), u32>,
    num_e: usize,
    num_h: usize,
    num_k: usize,
    num_i: usize,
    rms_norm_eps: f64,
    rope_theta: f32,
    embed_tokens: Tensor,
    norm: Tensor,
    lm_head: Tensor,
    layers: Vec<Layer>,
}

fn read_model(model_dir: &str) -> Result<Model, Box<dyn Error>> {
    // TODO: Does Rust have some kind of built-in path abstraction or whatever, like Python's pathlib?

    let tokenizer: TokenizerJson = {
        let path = &format!("{model_dir}/tokenizer.json");
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        serde_json::from_reader(reader)?
    };

    let token_to_id = tokenizer.model.vocab;
    let id_to_token: HashMap<usize, String> = token_to_id
        .iter()
        .map(|(id, token)| (*token, id.clone()))
        .collect();

    let ranks = {
        let mut ranks = HashMap::new();
        for (rank, line) in tokenizer.model.merges.into_iter().enumerate() {
            let mut split = line.split(" ");
            let token1 = split.next().unwrap().to_string();
            let token2 = split.next().unwrap().to_string();
            ranks.insert((token1, token2), rank as u32);
        }
        ranks
    };

    // I realized the GPT-2 model also offers tokenizer.json.
    //
    // The structure of the json is the same. Possibly standarized by Hugging Face (Tokenizers)??
    // - version
    // - truncation
    // - padding
    // - added_tokens
    // - normalizer
    // - pre_tokenizer
    // - post_processor
    // - decoder
    // - model
    //
    // I may be able to unify the model loading!

    let config: HashMap<String, Value> = {
        let path = &format!("{model_dir}/config.json");
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        serde_json::from_reader(reader)?
    };

    let tensors = {
        let path = &format!("{model_dir}/model.safetensors");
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
                up_proj: tensors[&format!("model.layers.{i}.mlp.up_proj.weight")].duplicate()?,
                down_proj: tensors[&format!("model.layers.{i}.mlp.down_proj.weight")]
                    .duplicate()?,
            };
            layers.push(layer);
        }
        layers
    };

    let model = Model {
        token_to_id,
        id_to_token,
        ranks,
        num_e,
        num_h,
        num_k,
        num_i,
        rms_norm_eps: config["rms_norm_eps"].as_f64().unwrap(),
        rope_theta: config["rope_theta"].as_f64().unwrap() as f32,
        embed_tokens: tensors["model.embed_tokens.weight"].duplicate()?,
        norm: tensors["model.norm.weight"].duplicate()?,
        lm_head: tensors["lm_head.weight"].duplicate()?,
        layers,
    };
    Ok(model)
}

fn tokenize(input: String, model: &Model) -> Vec<usize> {
    if input.is_empty() {
        return Vec::new();
    }

    // TODO: Make it correct! For example: input "a  b" -> wrong result.

    let mut raw_tokens = Vec::new();
    for word in input.split(' ').into_iter() {
        // let raw_token = &format!(" {word}");
        let raw_token = word;
        let raw_token = raw_token.replace(" ", "\u{2581}");
        raw_tokens.push(raw_token);
    }

    println!("{raw_tokens:?}");

    byte_pair_encode(raw_tokens, model.token_to_id.clone(), model.ranks.clone())
}

fn tokenize_first(input: String, model: &Model) -> Vec<usize> {
    if input.is_empty() {
        return Vec::new();
    }

    // TODO: Make it correct! For example: input "a  b" -> wrong result.

    let mut raw_tokens = Vec::new();
    for word in input.split(' ').into_iter() {
        let raw_token = &format!(" {word}");
        let raw_token = raw_token.replace(" ", "\u{2581}");
        raw_tokens.push(raw_token);
    }

    println!("{raw_tokens:?}");

    byte_pair_encode(raw_tokens, model.token_to_id.clone(), model.ranks.clone())
}

fn transformer(
    caches: &mut Vec<Cache>,
    id: usize,
    pos: usize,
    model: &Model,
    engine: &mut CpuEngine,
) -> Result<Tensor, Box<dyn Error>> {
    let theta = {
        let colmaj = (0..model.num_i)
            .step_by(2)
            .map(|i| -(i as f32) / (model.num_i as f32))
            .collect();
        Tensor::from_vec_col_major(vec![1], vec![model.rope_theta])?.pow(
            &Tensor::from_vec_col_major(vec![model.num_i / 2], colmaj)?,
            engine,
        )?
    }; // [num_i÷2]

    let m_theta = theta.mul(
        &Tensor::from_vec_col_major(vec![1], vec![pos as f32])?,
        engine,
    )?; // [num_i÷2]

    let cos_vec = m_theta.cos(engine)?; // [num_i÷2]
    let sin_vec = m_theta.sin(engine)?; // [num_i÷2]

    let cos_vec = Tensor::concatenate(&[&cos_vec, &cos_vec], 0, engine)?; // [num_i]
    let sin_vec = Tensor::concatenate(&[&sin_vec, &sin_vec], 0, engine)?; // [num_i]

    let cos_vec = cos_vec.reshape(&[model.num_i, 1], engine)?; // [num_i, 1]
    let sin_vec = sin_vec.reshape(&[model.num_i, 1], engine)?; // [num_i, 1]

    let a = {
        let config = SliceConfig {
            starts: vec![0, id],
            limits: vec![model.num_e, id + 1],
            strides: vec![1, 1],
        };
        model.embed_tokens.slice(config, engine)?
    }; // [num_e, 1]
    let mut a = a.reshape(&[model.num_e], engine)?; // [num_e]

    for (i, (layer, cache)) in zip(&model.layers, caches).enumerate() {
        let b = a.rms_norm(
            0,
            Some(&layer.input_layernorm),
            None,
            model.rms_norm_eps,
            engine,
        )?; // [num_e]

        let q = [&b, &layer.q_proj].einsum("e,eE->E", engine)?; // [num_e]
        let k = [&b, &layer.k_proj].einsum("e,ej->j", engine)?; // [num_j]
        let v = [&b, &layer.v_proj].einsum("e,ej->j", engine)?; // [num_j]

        let q = q.reshape(&[model.num_i, model.num_h], engine)?; // [num_i, num_h]
        let k = k.reshape(&[model.num_i, model.num_k], engine)?; // [num_i, num_k]
        let v = v.reshape(&[model.num_i, model.num_k], engine)?; // [num_i, num_k]

        let q_half_1 = {
            let config = SliceConfig {
                starts: vec![0, 0],
                limits: vec![model.num_i / 2, model.num_h],
                strides: vec![1, 1],
            };
            q.slice(config, engine)?
        }; // [num_i÷2, num_h]
        let k_half_1 = {
            let config = SliceConfig {
                starts: vec![0, 0],
                limits: vec![model.num_i / 2, model.num_k],
                strides: vec![1, 1],
            };
            k.slice(config, engine)?
        }; // [num_i÷2, num_k]

        let q_half_2 = {
            let config = SliceConfig {
                starts: vec![model.num_i / 2, 0],
                limits: vec![model.num_i, model.num_h],
                strides: vec![1, 1],
            };
            q.slice(config, engine)?
        }; // [num_i÷2, num_h]
        let k_half_2 = {
            let config = SliceConfig {
                starts: vec![model.num_i / 2, 0],
                limits: vec![model.num_i, model.num_k],
                strides: vec![1, 1],
            };
            k.slice(config, engine)?
        }; // [num_i÷2, num_k]

        let q_rotated = Tensor::concatenate(&[&q_half_2.neg(engine)?, &q_half_1], 0, engine)?; // [num_i, num_h]
        let k_rotated = Tensor::concatenate(&[&k_half_2.neg(engine)?, &k_half_1], 0, engine)?; // [num_i, num_k]

        let q = q
            .mul(&cos_vec, engine)?
            .add(&q_rotated.mul(&sin_vec, engine)?, engine)?; // [num_i, num_h]
        let k = k
            .mul(&cos_vec, engine)?
            .add(&k_rotated.mul(&sin_vec, engine)?, engine)?; // [num_i, num_k]

        let num_p = pos + 1;

        let k = k.reshape(&[model.num_i, 1, model.num_k], engine)?; // [num_i, 1, num_k]
        let v = v.reshape(&[model.num_i, 1, model.num_k], engine)?; // [num_i, 1, num_k]

        cache.k = Tensor::concatenate(&[&cache.k, &k], 1, engine)?; // [num_i, num_p, num_k]
        cache.v = Tensor::concatenate(&[&cache.v, &v], 1, engine)?; // [num_i, num_p, num_k]

        /*
        if pos == 1 && i == 0 {
            cache.k.print()?;
        }
        */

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

        let b = [&k, &q].einsum("iph,ih->ph", engine)?; // [num_p, num_h]
        let b = b.scale_real(1.0 / (model.num_i as f64).sqrt(), engine)?; // [num_p, num_h]
        let b = b.softmax(0, engine)?; // [num_p, num_h]
        let b = [&v, &b].einsum("iph,ph->ih", engine)?; // [num_i, num_h]
        let b = b.reshape(&[model.num_e], engine)?; // [num_e]

        let b = [&b, &layer.o_proj].einsum("e,eE->E", engine)?; // [num_e]

        a = a.add(&b, engine)?; // [num_e]

        let b = a.rms_norm(
            0,
            Some(&layer.post_attention_layernorm),
            None,
            model.rms_norm_eps,
            engine,
        )?; // [num_e]

        let gate = [&b, &layer.gate_proj].einsum("e,ef->f", engine)?; // [num_f]
        let up = [&b, &layer.up_proj].einsum("e,ef->f", engine)?; // [num_f]
        let b = gate.silu(engine)?.mul(&up, engine)?; // [num_f]
        let b = [&b, &layer.down_proj].einsum("f,fe->e", engine)?; // [num_e]

        a = a.add(&b, engine)?; // [num_e]
    }

    let a = a.rms_norm(0, Some(&model.norm), None, model.rms_norm_eps, engine)?; // [num_e]

    let a = [&a, &model.lm_head].einsum("e,ev->v", engine)?; // [num_v]

    Ok(a)
}

struct Cache {
    k: Tensor,
    v: Tensor,
}

pub fn run_llama2(_temperature: f32, _top_p: f32, model_dir: &str) -> Result<(), Box<dyn Error>> {
    let model = read_model(model_dir)?;

    let mut id = 0usize;
    let mut buffer = Vec::<u8>::new();

    let mut caches = Vec::new();
    for _ in &model.layers {
        let cache = Cache {
            k: Tensor::from_vec_col_major::<f32>(vec![model.num_i, 0, model.num_k], vec![])?,
            v: Tensor::from_vec_col_major::<f32>(vec![model.num_i, 0, model.num_k], vec![])?,
        };
        caches.push(cache)
    }

    let mut engine = CpuEngine::serial();

    let mut pos = 0usize;
    let mut first = true;
    loop {
        print!("> ");
        std::io::stdout().flush()?;
        let mut prompt = String::new();
        std::io::stdin().read_line(&mut prompt)?;
        prompt.pop(); // Remove new line at the end of the string.
        println!("{prompt:?}");

        let eos_id = 2usize;
        let newline_id = 13usize;

        let mut ids = Vec::<usize>::new();
        if first {
            ids.extend_from_slice(&tokenize_first(String::from("<|user|>"), &model)[..]);
        } else {
            ids.extend_from_slice(&tokenize(String::from("<|user|>"), &model)[..]);
        }
        ids.push(newline_id);
        ids.extend_from_slice(&tokenize(format!("{prompt}"), &model)[..]);
        ids.push(eos_id);
        ids.push(newline_id);
        ids.extend_from_slice(&tokenize(String::from("<|assistant|>"), &model)[..]);
        ids.push(newline_id);

        let performance_timer = Instant::now();
        let mut num_processed_tokens = 0usize;

        let mut logits = Tensor::from_vec_col_major(vec![], vec![0])?; // Dummy

        for id in ids {
            let decoded = &model.id_to_token[&id];
            print!("\x1b[1;35m{decoded}\x1b[22;39m");
            std::io::stdout().flush()?;
            logits = transformer(&mut caches, id, pos, &model, &mut engine)?;
            pos += 1;
            num_processed_tokens += 1;
        }

        id = logits
            .as_slice::<f32>()?
            .iter()
            .enumerate()
            .max_by(|(_, prob0), (_, prob1)| prob0.total_cmp(prob1))
            .map(|(id, _)| id)
            .unwrap();

        while id != eos_id {
            let decoded = &model.id_to_token[&id];
            print!("\x1b[1;32m{decoded}\x1b[22;39m");
            std::io::stdout().flush()?;

            logits = transformer(&mut caches, id, pos, &model, &mut engine)?;
            pos += 1;
            num_processed_tokens += 1;

            id = logits
                .as_slice::<f32>()?
                .iter()
                .enumerate()
                .max_by(|(_, prob0), (_, prob1)| prob0.total_cmp(prob1))
                .map(|(id, _)| id)
                .unwrap();
        }
        println!();

        logits = transformer(&mut caches, newline_id, pos, &model, &mut engine)?;
        pos += 1;
        num_processed_tokens += 1;

        let performance_time = performance_timer.elapsed().as_secs_f64();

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
    }

    Ok(())
}
