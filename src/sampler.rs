use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Engine, Tensor, TensorSessionOpsExt};
use tenferro_tensor::Error;

pub trait Sampler {
    fn sample(
        &self,
        temperature: f64,
        top_p: f32,
        engine: &mut dyn Engine,
    ) -> Result<usize, Box<Error>>;
}

impl Sampler for Tensor {
    fn sample(
        &self,
        temperature: f64,
        top_p: f32,
        engine: &mut dyn Engine,
    ) -> Result<usize, Box<Error>> {
        let mut id = 100000usize;

        if temperature == 0.0 {
            // Argmax
            let (id, _) = self
                .as_slice::<f32>()?
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap();

            return Ok(id);
        } else {
            let x = self.scale_real(1.0 / temperature, engine)?; // [num_v]
            let x = x.softmax(0, engine)?; // [num_v]

            let mut probs: Vec<_> = x.as_slice::<f32>()?.iter().enumerate().collect();

            probs.sort_by(|(_, a), (_, b)| b.total_cmp(a));

            let mut rand_prob = rand::random_range(0.0f32..1.0f32);
            rand_prob *= top_p;
            let mut total_prob = 0.0f32;
            for (x_id, prob) in probs.iter() {
                total_prob += *prob;
                if rand_prob < total_prob {
                    id = *x_id;
                    break;
                }
            }
        }

        Ok(id)
    }
}
