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
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::time::Instant;

use serde_json::Value;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, TensorSessionOpsExt};

pub mod gpt2;
pub mod model;
pub mod nn;
pub mod sampler;
pub mod tokenizer;
pub mod transformer;

use crate::gpt2::run_gpt2;
use crate::sampler::Sampler;
use crate::transformer::Cache;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        println!("GPT-2 Inference with tenferro");
        println!(
            "Usage: \x1b[1m{} <path to model repository> <sampling temperature> <your prompt>\x1b[22m",
            &args[0]
        );
        println!("You may have to enclose 'your prompt' with quotes.");
        return Ok(());
    }

    let (token_to_id, id_to_token) = {
        let path = &format!("{}/vocab.json", &args[1]);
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
        let path = &format!("{}/merges.txt", &args[1]);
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
            let path = &format!("{}/model.safetensors", &args[1]);
            safetenferro::load_safetensors_permuted(path)?
        };
        let config: HashMap<String, Value> = {
            let path = &format!("{}/config.json", &args[1]);
            let file = File::open(path)?;
            let reader = BufReader::new(file);
            serde_json::from_reader(reader)?
        };
        model::get_model(tensors, config)?
    };

    let temperature = {
        let temperature: f64 = args[2].parse()?;
        if temperature < 0.0 {
            println!("Temperature must be ≥ 0.0.");
            return Ok(());
        }
        temperature
    };

    // ==== Tokenization ====

    // Token IDs
    let ids = tokenizer::tokenize(&token_to_id, &ranks, &args[3])?;
    if ids.is_empty() {
        println!("Your prompt should not be empty.");
        return Ok(());
    } else if ids.len() >= model.n_ctx {
        println!("Your prompt exceeds the context length. Try shorter prompt.");
        return Ok(());
    }

    // ==== Inference ====

    run_gpt2(model, temperature, ids, id_to_token)?;

    Ok(())
}

/*
pub mod llama2;
pub mod util;

use std::error::Error;

use crate::llama2::run_llama2;

#[derive(Debug)]
struct ArgsError;

fn get_arg(args: &Vec<String>, i: usize) -> Result<String, ArgsError> {
    args.get(i).ok_or(ArgsError).cloned()
}

fn get_arg_as_f32(_args: &Vec<String>, _i: usize) -> Result<f32, ArgsError> {
    Ok(0.8f32)
}

fn get_args() -> Result<(f32, f32, String, String, String), ArgsError> {
    let args: Vec<String> = std::env::args().collect();

    let mut i = 0;

    let temperature = if get_arg(&args, i)? == String::from("--temperature") {
        i += 1;

        let temperature = get_arg_as_f32(&args, i)?;
        i += 1;

        if temperature < 0.0 {
            panic!("Please try temperature ≥ 0.");
        }

        temperature
    } else {
        1.0f32
    };

    let top_p = 0.9f32;
    let architecture = String::from("llama2");
    let model_dir = args[1].clone();
    let prompt = String::new();

    Ok((temperature, top_p, architecture, model_dir, prompt))
}

fn main() -> Result<(), Box<dyn Error>> {
    let (temperature, top_p, _architecture, model_dir, _prompt) = get_args().unwrap();

    run_llama2(temperature, top_p, &model_dir)?;

    Ok(())
}
*/
