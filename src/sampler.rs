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

use tenferro_runtime::{CoreOps, Engine, Tensor};

pub trait Sampler {
    fn sample_next_token_id(&self, temperature: f64, top_p: f64, engine: &mut dyn Engine) -> usize;
}

impl Sampler for Tensor {
    fn sample_next_token_id(&self, temperature: f64, top_p: f64, engine: &mut dyn Engine) -> usize {
        if temperature == 0.0 {
            // Argmax
            let (id, _) = self
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap();

            id
        } else {
            let x = self.scale_real(1.0 / temperature, engine).unwrap(); // [num_v]
            let x = x.softmax(0, engine).unwrap(); // [num_v]

            let mut probs: Vec<_> = x.as_slice::<f32>().unwrap().iter().enumerate().collect();

            probs.sort_by(|(_, a), (_, b)| b.total_cmp(a));

            let mut rand_prob = rand::random_range(0.0f32..1.0f32);
            rand_prob *= top_p as f32;
            let mut id = 10000usize;
            let mut total_prob = 0.0f32;
            for (x_id, prob) in probs.iter() {
                total_prob += *prob;
                if rand_prob < total_prob {
                    id = *x_id;
                    break;
                }
            }

            id
        }
    }
}
