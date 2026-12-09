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
            .map(|(token_id, token)| (*token, token_id.clone()))
            .collect();

        let merge_to_rank: HashMap<String, usize> = {
            // let mut merge_to_rank = HashMap::new();
            let merges: Vec<String> =
                serde_json::from_value(tokenizer_json_model_merges.clone()).unwrap();
            // for (rank, line) in merges.into_iter().enumerate() {
            //     merge_to_rank.insert(line, rank);
            // }
            // merge_to_rank
            merges
                .iter()
                .enumerate()
                .map(|(rank, merge)| (merge.clone(), rank))
                .collect()
        };

        let tokenizer = Self {
            token_to_token_id,
            token_id_to_token,
            merge_to_rank,
        };
        Ok(tokenizer)
    }

    pub fn byte_pair_encode(&self, chunks: Vec<String>) -> Vec<String> {
        let mut tokens = Vec::new();
        for chunk in chunks {
            if self.token_to_token_id.contains_key(&chunk) {
                // `chunk` itself is a valid token.
                tokens.push(chunk);
            } else {
                // `chunk` itself is not a valid token.
                // Split `chunk` with the merge algorithm.

                // String fragments
                let mut fs: Vec<_> = chunk.chars().map(String::from).collect();

                while fs.len() >= 2 {
                    let mut best_rank = usize::MAX;
                    let mut best_pair = None;

                    for (i, (f1, f2)) in zip(fs.iter(), fs[1..].iter()).enumerate() {
                        if let Some(rank) = self.merge_to_rank.get(&format!("{f1} {f2}"))
                            && *rank < best_rank
                        {
                            best_rank = *rank;
                            best_pair = Some((i, (f1, f2)));
                        }
                    }

                    if let Some((i, (f1, f2))) = best_pair {
                        // Merge fragments.
                        fs[i] = format!("{f1}{f2}");
                        fs.remove(i + 1); // = f2
                    } else {
                        // Nothing is left to be merged further.
                        break;
                    }
                }

                // Every element of `fs` is a valid token at this point.
                tokens.append(&mut fs);
            }
        }
        println!("{tokens:?}");
        tokens
    }
}
