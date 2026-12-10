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
mod sampler;
mod statistics;
mod tokenizer;

use std::error::Error;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde_json::Value;

use crate::tokenizer::Tokenizer;

// I've avoided learning about Rust lifetime...
//  I'll change that!
struct Arguments<'a> {
    temperature: f64,
    top_p: f64,
    model_dir: &'a Path,
    prompt: Option<&'a String>,
}

// <path/to/binary>
//   [--temperature <temperature>]
//   [--top-p <top-p>]
//   <path/to/model> [<prompt>]

fn main() -> Result<(), Box<dyn Error>> {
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

    let prompt = match args.get(i) {
        Some(prompt) => {
            i += 1;
            Some(prompt)
        }
        None => None,
    };

    if i != args.len() {
        println!("wrong length");
    }

    println!("{executable_name:?}");
    println!("{temperature:?}");
    println!("{top_p:?}");
    println!("{model_dir:?}");
    println!("{prompt:?}");

    let arguments = Arguments {
        temperature,
        top_p,
        model_dir,
        prompt,
    };

    let config: Value = {
        let path = arguments.model_dir.join("config.json");
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        serde_json::from_reader(reader)?
    };

    let tokenizer =
        Tokenizer::from_tokenizer_json(&arguments.model_dir.join("tokenizer.json")).unwrap();

    let architecture = config.get("model_type").unwrap().as_str().unwrap();
    match architecture {
        "gpt2" => {
            let prompt = arguments.prompt.unwrap();
            crate::gpt2::run(
                arguments.temperature,
                arguments.top_p,
                prompt,
                arguments.model_dir,
                &config,
                &tokenizer,
            )?;
        }
        "llama" => {
            if prompt.is_some() {
                panic!("prompt should be blank!");
            }
            crate::llama::run(
                arguments.temperature,
                arguments.top_p,
                arguments.model_dir,
                &config,
                &tokenizer,
            )?;
        }
        architecture => panic!("unrecognized architecture {architecture}"),
    }

    Ok(())
}
