use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde_json::Value;

pub struct Tokenizer {
    pub token_to_token_id: HashMap<String, usize>,
    pub token_id_to_token: HashMap<usize, String>,
    pub token_pair_to_rank: HashMap<(String, String), u32>,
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

        let ranks = {
            let mut ranks = HashMap::new();
            let merges: Vec<String> =
                serde_json::from_value(tokenizer_json_model_merges.clone()).unwrap();
            for (rank, line) in merges.into_iter().enumerate() {
                let mut split = line.split(" ");
                let token1 = split.next().unwrap().to_string();
                let token2 = split.next().unwrap().to_string();
                ranks.insert((token1, token2), rank as u32);
            }
            ranks
        };

        let tokenizer = Self {
            token_to_token_id,
            token_id_to_token,
            token_pair_to_rank: ranks,
        };
        Ok(tokenizer)
    }
}

pub fn byte_pair_encode(
    chunks: Vec<String>,
    token_to_token_id: &HashMap<String, usize>,
    ranks: &HashMap<(String, String), u32>,
) -> Vec<String> {
    let mut tokens_ = Vec::new();
    for chunk in chunks {
        if token_to_token_id.contains_key(&chunk) {
            // `chunk` is already a valid token.
            tokens_.push(chunk);
        } else {
            // `chunk` is not a valid token.
            // Split `chunk` and get valid tokens with the merge algorithm.
            let mut tokens: Vec<String> = chunk.chars().map(|x| x.to_string()).collect();
            while tokens.len() >= 2 {
                let pairs = {
                    let mut pairs = Vec::with_capacity(tokens.len() - 1);
                    for i_char in 0..tokens.len() - 1 {
                        let token0 = tokens[i_char].clone();
                        let token1 = tokens[i_char + 1].clone();
                        pairs.push((token0, token1));
                    }
                    pairs
                };
                let mut best_rank = u32::MAX;
                let mut best_i_pair = usize::MAX;
                for (i_pair, pair) in pairs.iter().enumerate() {
                    if ranks.contains_key(pair) && ranks[pair] < best_rank {
                        best_rank = ranks[pair];
                        best_i_pair = i_pair;
                    }
                }
                if best_i_pair == usize::MAX {
                    break;
                }

                tokens[best_i_pair] = format!("{}{}", tokens[best_i_pair], tokens[best_i_pair + 1]);
                tokens.remove(best_i_pair + 1);
            }

            for token in tokens {
                tokens_.push(token);
            }
        }
    }
    tokens_
}
