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

mod decoder;
mod gpt2;
mod llama;
mod loader;
mod sampler;
mod statistics;
mod tokenizer;

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::process::exit;

use tokenizer::Tokenizer;

// I've avoided learning about Rust lifetime...
//  I'll change that!
struct Arguments<'a> {
    temperature: f64,
    top_p: f64,
    model_dir: &'a Path,
}

// <path/to/binary>
//   [--temperature <temperature>]
//   [--top-p <top-p>]
//   <path/to/model> [<prompt>]

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut i = 0;

    let executable_name = args.get(i).unwrap();
    i += 1;

    let temperature: f64 = if args.get(i) == Some(&String::from("--temperature")) {
        i += 1;

        let temperature = args.get(i).unwrap().parse().unwrap();
        i += 1;

        if temperature < 0.0 {
            panic!("Please try temperature ≥ 0.");
        }

        temperature
    } else {
        1.0
    };

    let top_p: f64 = if args.get(i) == Some(&String::from("--top-p")) {
        i += 1;

        let top_p = args.get(i).unwrap().parse().unwrap();
        i += 1;

        if !(0.0..=1.0).contains(&top_p) {
            panic!("Please try 0 ≤ top-p ≤ 1.");
        }

        top_p
    } else {
        0.9
    };

    let model_dir = Path::new(args.get(i).unwrap());
    i += 1;

    if i != args.len() {
        println!("wrong length");
    }

    println!("{executable_name:?}");
    println!("{temperature:?}");
    println!("{top_p:?}");
    println!("{model_dir:?}");

    let arguments = Arguments {
        temperature,
        top_p,
        model_dir,
    };

    // -+-+-+-+-

    let tensors = {
        let path = arguments.model_dir.join("model.safetensors");
        match safetenferro::load_safetensors_permuted(path) {
            Ok(tensors) => tensors,
            Err(err) => {
                eprintln!("Sorry, an error occured while loading model.safetensors.");
                eprintln!("{err:?}");
                exit(1);
            }
        }
    };

    let config: serde_json::Value = {
        let path = arguments.model_dir.join("config.json");
        let file = match File::open(path) {
            Ok(config) => config,
            Err(err) => {
                eprintln!("Sorry, an error occured while loading config.json.");
                eprintln!("{err:?}");
                exit(1);
            }
        };
        let reader = BufReader::new(file);
        match serde_json::from_reader(reader) {
            Ok(config) => config,
            Err(err) => {
                eprintln!("Sorry, an error occured while loading config.json.");
                eprintln!("{err:?}");
                exit(1);
            }
        }
    };

    let tokenizer = match Tokenizer::new(&arguments.model_dir.join("tokenizer.json")) {
        Ok(tokenizer) => tokenizer,
        Err(err) => {
            eprintln!("Sorry, an error occured while loading tokenizer.json.");
            eprintln!("{err:?}");
            exit(1);
        }
    };

    let model_type = match config.pointer("/model_type") {
        Some(model_type) => model_type,
        None => {
            eprintln!("Sorry, this inference engine doesn’t recognize the provided model.");
            eprintln!("/model_type is missing from config.json");
            exit(1);
        }
    };
    match model_type.as_str() {
        Some("gpt2") => {
            let model = match gpt2::Model::new(tensors, config) {
                Ok(model) => model,
                Err(err) => {
                    eprintln!("Sorry, an error occured while loading the model.");
                    eprintln!("{err:?}");
                    exit(1);
                }
            };
            if let Err(err) = model.run(tokenizer, arguments.temperature, arguments.top_p) {
                eprintln!("Sorry, an error occured while running inference.");
                eprintln!("{err:?}");
                exit(1);
            };
        }
        Some("llama") => {
            let model = match llama::Model::new(tensors, config) {
                Ok(model) => model,
                Err(err) => {
                    eprintln!("Sorry, an error occured while loading the model.");
                    eprintln!("{err:?}");
                    exit(1);
                }
            };
            if let Err(err) = model.run(tokenizer, arguments.temperature, arguments.top_p) {
                eprintln!("Sorry, an error occured while running inference.");
                eprintln!("{err:?}");
                exit(1);
            };
        }
        Some(model_type) => {
            eprintln!("Sorry, this inference engine doesn’t recognize the provided model.");
            eprintln!("model_type: {model_type:?}");
            exit(1);
        }
        None => {
            eprintln!("Sorry, this inference engine doesn’t recognize the provided model.");
            eprintln!("failed to obtain /model_type from config.json");
            exit(1);
        }
    }
}
