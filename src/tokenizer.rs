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
use std::error::Error;
use std::fs::File;
use std::io::BufReader;
use std::iter::zip;
use std::path::Path;

use serde_json::Value;

pub struct Tokenizer {
    pub token_to_token_id: HashMap<String, usize>,
    pub token_id_to_token: HashMap<usize, String>,
    merge_to_rank: HashMap<String, usize>,
}

impl Tokenizer {
    pub fn from_tokenizer_json(json_path: &Path) -> Result<Self, Box<dyn Error>> {
        let tokenizer_json: Value = {
            let file = File::open(json_path)?;
            let reader = BufReader::new(file);
            serde_json::from_reader(reader)?
        };

        let tokenizer_json_model = tokenizer_json.get("model").unwrap();

        let tokenizer_json_model_vocab = tokenizer_json_model.get("vocab").unwrap();
        let tokenizer_json_model_merges = tokenizer_json_model.get("merges").unwrap();

        let token_to_token_id: HashMap<String, usize> =
            serde_json::from_value(tokenizer_json_model_vocab.clone()).unwrap();
        let token_id_to_token: HashMap<usize, String> = token_to_token_id
            .iter()
            .map(|(id, token)| (*token, id.clone()))
            .collect();

        let merge_to_rank = {
            let mut merge_to_rank = HashMap::new();
            let merges: Vec<String> =
                serde_json::from_value(tokenizer_json_model_merges.clone()).unwrap();
            for (rank, line) in merges.into_iter().enumerate() {
                merge_to_rank.insert(line, rank);
            }
            merge_to_rank
        };

        let tokenizer = Self {
            token_to_token_id,
            token_id_to_token,
            merge_to_rank,
        };
        Ok(tokenizer)
    }

    pub fn byte_pair_encode(&self, chunks: Vec<String>) -> Vec<String> {
        let mut tokens_ = Vec::new();
        for chunk in chunks {
            if self.token_to_token_id.contains_key(&chunk) {
                // `chunk` is already a valid token.
                tokens_.push(chunk);
            } else {
                // `chunk` is not a valid token.
                // Split `chunk` and get valid tokens with the merge algorithm.
                let mut tokens: Vec<String> = chunk.chars().map(|x| x.to_string()).collect();
                while tokens.len() >= 2 {
                    /*
                    let pairs = {
                        let mut pairs = Vec::with_capacity(tokens.len() - 1);
                        for i_char in 0..tokens.len() - 1 {
                            let token0 = tokens[i_char].clone();
                            let token1 = tokens[i_char + 1].clone();
                            pairs.push(format!("{token0} {token1}"));
                        }
                        pairs
                    };
                    */

                    let mut best_rank = usize::MAX;
                    // let mut best_i_pair = None;
                    let mut best_pair = None;
                    // for (i_pair, pair) in pairs.iter().enumerate() {
                    for (i, (token0, token1)) in zip(tokens.iter(), tokens[1..].iter()).enumerate()
                    {
                        let pair = format!("{token0} {token1}");
                        if let Some(rank) = self.merge_to_rank.get(&pair)
                            && *rank < best_rank
                        {
                            best_rank = *rank;
                            // best_i_pair = Some(i_pair);
                            best_pair = Some((i, token0, token1));
                        }
                    }
                    // if best_i_pair.is_none() {
                    if best_pair.is_none() {
                        break;
                    }

                    let (i, token0, token1) = best_pair.unwrap();
                    // tokens[best_i_pair] =
                    tokens[i] =
                    //     format!("{}{}", tokens[best_i_pair], tokens[best_i_pair + 1]);
                        format!("{token0}{token1}");
                    // tokens.remove(best_i_pair + 1);
                    tokens.remove(i + 1);
                }

                for token in tokens {
                    tokens_.push(token);
                }
            }
        }

        println!("{tokens_:?}");

        tokens_
    }
}
