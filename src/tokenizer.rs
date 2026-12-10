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
use std::fs::File;
use std::io::{self, BufReader};
use std::iter::zip;
use std::path::Path;

pub struct Tokenizer {
    pub token_to_token_id: HashMap<String, usize>,
    pub token_id_to_token: HashMap<usize, String>,
    merge_to_rank: HashMap<String, usize>,
}

impl Tokenizer {
    pub fn from_tokenizer_json(json_path: &Path) -> Result<Self, io::Error> {
        let file = File::open(json_path)?;
        let reader = BufReader::new(file);
        let json: serde_json::Value = serde_json::from_reader(reader).unwrap();
        let json_model = json.get("model").unwrap();
        let json_model_vocab = json_model.get("vocab").unwrap();
        let json_model_merges = json_model.get("merges").unwrap();

        let token_to_token_id: HashMap<String, usize> =
            serde_json::from_value(json_model_vocab.clone()).unwrap();

        let token_id_to_token: HashMap<usize, String> = token_to_token_id
            .iter()
            .map(|(token_id, token)| (*token, token_id.clone()))
            .collect();

        // `merge` is made of two strings (fragments) joined by a space.
        let merges: Vec<String> = serde_json::from_value(json_model_merges.clone()).unwrap();

        let merge_to_rank: HashMap<String, usize> = merges
            .iter()
            .enumerate()
            .map(|(rank, merge)| (merge.clone(), rank))
            .collect();

        Ok(Self {
            token_to_token_id,
            token_id_to_token,
            merge_to_rank,
        })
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
                        fs.remove(i + 1);
                    } else {
                        // Nothing is left to be merged further.
                        break;
                    }
                }

                // Every element of `fs` is a valid token at this point.
                tokens.append(&mut fs);
            }
        }
        tokens
    }
}

pub struct IncrementalUtf8Decoder {
    unfinished_utf8_bytes: Vec<u8>,
}

impl IncrementalUtf8Decoder {
    pub fn new() -> Self {
        Self {
            unfinished_utf8_bytes: Vec::new(),
        }
    }

    pub fn decode(&mut self, new_bytes: Vec<u8>) -> String {
        let mut bytes = self.unfinished_utf8_bytes.clone();
        bytes.extend(new_bytes);

        let mut decoded = String::new();
        loop {
            match str::from_utf8(&bytes) {
                Ok(valid_str) => {
                    decoded.push_str(valid_str);

                    self.unfinished_utf8_bytes.clear();
                    return decoded;
                }
                Err(err) => {
                    let (valid_bytes, remaining_bytes) = bytes.split_at(err.valid_up_to());

                    let valid_str = str::from_utf8(valid_bytes).unwrap();
                    decoded.push_str(valid_str);

                    if let Some(invalid_len) = err.error_len() {
                        decoded.push(char::REPLACEMENT_CHARACTER);
                        bytes = remaining_bytes[invalid_len..].to_vec();
                    } else {
                        self.unfinished_utf8_bytes = remaining_bytes.to_vec();
                        return decoded;
                    }
                }
            }
        }
    }

    pub fn flush(&mut self) -> String {
        if !self.unfinished_utf8_bytes.is_empty() {
            self.unfinished_utf8_bytes.clear();
            String::from(char::REPLACEMENT_CHARACTER)
        } else {
            String::from("")
        }
    }
}
