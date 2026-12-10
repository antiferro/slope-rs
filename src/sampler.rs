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

use rand::random_range;
use tenferro_runtime::{CoreOps, Engine, Tensor};
use tenferro_tensor::Error;

pub fn sample_next_token_id(
    x: &Tensor,
    temperature: f64,
    top_p: f64,
    engine: &mut dyn Engine,
) -> Result<usize, Error> {
    assert_eq!(x.shape().len(), 1);
    assert!(temperature >= 0.0);
    assert!((0.0..=1.0).contains(&top_p));

    if temperature == 0.0 {
        // Greedy sampling
        // It needs a special handling because `1.0 / temperature == inf`.

        // Argmax
        let (next_token_id, _) = x
            .iter::<f32>()?
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        Ok(next_token_id)
    } else {
        // Stochastic sampling

        let x = x.scale_real(1.0 / temperature, engine)?; // [num_v]
        let x = x.softmax(0, engine)?; // [num_v]

        // Probabilities
        // Mathematically, the sum of `ps` is 1.
        let mut ps: Vec<_> = x.iter::<f32>()?.enumerate().collect();

        // High to low probability
        ps.sort_by(|(_, a), (_, b)| b.total_cmp(a));

        let random_p = random_range(0.0..1.0) * (top_p as f32);

        let mut next_token_id = None;
        let mut cumulative_p = 0.0;
        for (token_id, p) in ps.iter() {
            cumulative_p += *p;
            if cumulative_p >= random_p {
                next_token_id = Some(*token_id);
                break;
            }
        }

        // Although it rarely happens, `next_token_id` might still be `None`
        // here because of floating-point error of addition.
        // In fact, I haven’t encountered this situation at the time of
        // writing.
        let next_token_id = next_token_id.unwrap_or_else(|| {
            let (next_token_id, _) = ps.last().unwrap();
            *next_token_id
        });

        Ok(next_token_id)
    }
}
