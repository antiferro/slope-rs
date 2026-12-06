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

use std::error::Error;

// TODO: remove pub
pub mod gpt2;
pub mod llama2;
pub mod sampler;
pub mod statistics;
pub mod tokenizer;

use crate::gpt2::run_gpt2;
use crate::llama2::run_llama2;
use serde_json::Value;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    /*
    if args.len() != 5 {
        println!("GPT-2 Inference with tenferro");
        println!(
            "Usage: \x1b[1m{} gpt2|llama2 <path to model repository> <sampling temperature> [<your prompt>]\x1b[22m",
            args[0]
        );
        println!("You may have to enclose 'your prompt' with quotes.");
        return Ok(());
    }
    */

    let temperature = {
        let temperature: f64 = args[2].parse()?;
        if temperature < 0.0 {
            println!("Temperature must be ≥ 0.0.");
            return Ok(());
        }
        temperature
    };

    let model_dir = Path::new(&args[1]);

    let top_p = 0.9;

    let config: Value = {
        let path = model_dir.join("config.json");
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        serde_json::from_reader(reader)?
    };

    let architecture = config.get("model_type").unwrap().as_str().unwrap();
    match architecture {
        "gpt2" => {
            let prompt = &args[3];
            run_gpt2(temperature, top_p, prompt, model_dir, &config)?;
        }
        "llama" => {
            run_llama2(temperature as f32, top_p, model_dir, &config)?;
        }
        architecture => panic!("unrecognized architecture {architecture}"),
    }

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
