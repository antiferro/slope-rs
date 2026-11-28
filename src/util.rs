use std::collections::HashMap;

pub fn byte_pair_encode(
    raw_tokens: Vec<String>,
    token_to_id: &HashMap<String, usize>, // I added & 2026-11-28
    ranks: &HashMap<(String, String), u32>, // I added & 2026-11-28
) -> Vec<usize> {
    let mut ids = Vec::new();
    for raw_token in raw_tokens.iter() {
        if token_to_id.contains_key(raw_token) {
            // `raw_token` is already a valid token.
            ids.push(token_to_id[raw_token]);
        } else {
            // `raw_token` is not a valid token.
            // Split `raw_token` and get valid tokens with the merge algorithm.
            let mut tokens: Vec<String> = raw_token.chars().map(|x| x.to_string()).collect();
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
                ids.push(token_to_id[&token]);
            }
        }
    }
    ids
}
