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

use std::error::Error;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::process::exit;

use tokenizer::Tokenizer;

struct Arguments<'a> {
    temperature: f64,
    top_p: f64,
    model_dir: &'a Path,
}

impl<'a> Arguments<'a> {
    fn new(args: &'a [String]) -> Result<Self, Box<dyn Error>> {
        let mut i = 1;

        let mut temperature = None;
        let mut top_p = None;
        loop {
            if args.get(i) == Some(&String::from("--temperature")) {
                i += 1;

                if temperature.is_some() {
                    return Err("".into());
                }
                temperature = Some(args.get(i).ok_or("")?);
                i += 1;
            } else if args.get(i) == Some(&String::from("--top-p")) {
                i += 1;

                if temperature.is_some() {
                    return Err("".into());
                }
                top_p = Some(args.get(i).ok_or("")?);
                i += 1;
            } else {
                break;
            }
        }

        let model_dir: &'a str = args.get(i).ok_or("")?;
        i += 1;

        if i != args.len() {
            return Err("".into());
        }

        let temperature = match temperature {
            None => 1.0,
            Some(temperature) => temperature.parse()?,
        };
        if temperature < 0.0 {
            return Err("".into());
        }

        let top_p = match top_p {
            None => 0.75,
            Some(top_p) => top_p.parse()?,
        };
        if !(0.0..=1.0).contains(&top_p) {
            return Err("".into());
        }

        Ok(Self {
            temperature,
            top_p,
            model_dir: Path::new(model_dir),
        })
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let arguments = match Arguments::new(&args) {
        Ok(arguments) => arguments,
        Err(_) => {
            eprintln!("LLM inference engine built on tenferro");
            eprintln!();
            eprintln!("Usage: cargo run --release -- [OPTIONS] MODEL");
            eprintln!();
            eprintln!("MODEL is the path to the model directory.");
            eprintln!(
                "This inference engine reads the following files from the directory: \
                model.safetensors, config.json, and tokenizer.json."
            );
            eprintln!();
            eprintln!("Options:");
            eprintln!(
                "  --temperature <VALUE>  \
                Sampling temperature (0.0 ≤ VALUE) (default: 1.0)"
            );
            eprintln!(
                "  --top-p <VALUE>        \
                Sampling top-p (0.0 ≤ VALUE ≤ 1.0) (default: 0.75)"
            );
            exit(1);
        }
    };

    let tensors = {
        let path = arguments.model_dir.join("model.safetensors");
        match antiferro_safetensors::load_safetensors_permuted(path) {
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
            let model = match gpt2::Model::new(&tensors, &config) {
                Ok(model) => model,
                Err(err) => {
                    eprintln!("Sorry, an error occured while loading the model.");
                    eprintln!("{err:?}");
                    exit(1);
                }
            };
            if let Err(err) = model.run(&tokenizer, arguments.temperature, arguments.top_p) {
                eprintln!("Sorry, an error occured while running inference.");
                eprintln!("{err:?}");
                exit(1);
            };
        }
        Some("llama") => {
            let model = match llama::Model::new(&tensors, &config) {
                Ok(model) => model,
                Err(err) => {
                    eprintln!("Sorry, an error occured while loading the model.");
                    eprintln!("{err:?}");
                    exit(1);
                }
            };
            if let Err(err) = model.run(&tokenizer, arguments.temperature, arguments.top_p) {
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
