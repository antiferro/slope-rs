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

use std::collections::HashMap;
use std::error;

use tenferro_runtime::Tensor;

use crate::tokenizer::Tokenizer;

pub trait Model: Sized {
    fn new(
        tensors: HashMap<String, Tensor>,
        config: serde_json::Value,
    ) -> Result<Self, Box<dyn error::Error>>;

    fn run(
        &self,
        tokenizer: Tokenizer,
        temperature: f64,
        top_p: f64,
    ) -> Result<(), Box<dyn error::Error>>;
}

pub fn get_tensor(
    tensors: &HashMap<String, Tensor>,
    key: &str,
) -> Result<Tensor, Box<dyn error::Error>> {
    Ok(tensors
        .get(key)
        .ok_or(format!("{key} is missing from model.safetensors"))?
        .duplicate()?)
}

pub fn get_f64(config: &serde_json::Value, pointer: &str) -> Result<f64, Box<dyn error::Error>> {
    Ok(config
        .pointer(pointer)
        .ok_or(format!("{pointer} is missing from config.json"))?
        .as_f64()
        .ok_or(format!("failed to obtain {pointer} from config.json"))?)
}

pub fn get_usize(
    config: &serde_json::Value,
    pointer: &str,
) -> Result<usize, Box<dyn error::Error>> {
    Ok(config
        .pointer(pointer)
        .ok_or(format!("{pointer} is missing from config.json"))?
        .as_u64()
        .ok_or(format!("failed to obtain {pointer} from config.json"))? as usize)
}
