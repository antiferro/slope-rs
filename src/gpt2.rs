use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::time::Instant;

use serde_json::Value;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::Tensor;

use crate::model;
use crate::sampler::Sampler;
use crate::tokenizer;
use crate::transformer;
use crate::transformer::Cache;

pub fn run_gpt2(temperature: f64, prompt: &str, model_dir: &str) -> Result<(), Box<dyn Error>> {
    let (token_to_id, id_to_token) = {
        let path = &format!("{model_dir}/vocab.json");
        let file = File::open(path)?;
        let reader = BufReader::new(file);

        let token_to_id: HashMap<String, usize> = serde_json::from_reader(reader)?;
        let id_to_token: HashMap<usize, String> = token_to_id
            .iter()
            .map(|(id, token)| (*token, id.clone()))
            .collect();
        (token_to_id, id_to_token)
    };

    let ranks = {
        let path = &format!("{model_dir}/merges.txt");
        let file = File::open(path)?;
        let reader = BufReader::new(file);

        let mut ranks = HashMap::new();
        let mut rank = 0u32;
        for line in reader.lines().map_while(Result::ok) {
            // Skip a comment line.
            if line.starts_with("#") {
                continue;
            }
            let mut split = line.split(" ");
            let token0 = split.next().unwrap().to_string();
            let token1 = split.next().unwrap().to_string();
            ranks.insert((token0, token1), rank);
            rank += 1;
        }
        ranks
    };

    let model = {
        let tensors = {
            let path = &format!("{model_dir}/model.safetensors");
            safetenferro::load_safetensors_permuted(path)?
        };
        let config: HashMap<String, Value> = {
            let path = &format!("{model_dir}/config.json");
            let file = File::open(path)?;
            let reader = BufReader::new(file);
            serde_json::from_reader(reader)?
        };
        model::get_model(tensors, config)?
    };

    // Token IDs
    let ids = tokenizer::tokenize(&token_to_id, &ranks, prompt)?;
    if ids.is_empty() {
        println!("Your prompt should not be empty.");
        return Ok(());
    } else if ids.len() >= model.n_ctx {
        println!("Your prompt exceeds the context length. Try shorter prompt.");
        return Ok(());
    }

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
        if pos < ids.len() {
            id = ids[pos];
            let decoded = tokenizer::decode_unique_encoding(&id_to_token[&id], &mut utf8_buffer);
            print!("\x1b[1;90m{decoded}\x1b[22;39m");
            std::io::stdout().flush()?;
            num_prompted_tokens += 1;
        }

        let x = transformer::transformer(id, pos, &model, &mut caches, &mut engine)?;
        num_processed_tokens += 1;

        if pos >= ids.len() - 1 {
            id = x.sample(temperature, 0.0, &mut engine)?;
            let decoded = tokenizer::decode_unique_encoding(&id_to_token[&id], &mut utf8_buffer);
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
