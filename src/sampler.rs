use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Engine, Tensor, TensorSessionOpsExt};
use tenferro_tensor::Error;

pub trait Sampler {
    fn sample(&self, temperature: f64, engine: &mut dyn Engine) -> Result<usize, Box<Error>>;
}

impl Sampler for Tensor {
    fn sample(&self, temperature: f64, engine: &mut dyn Engine) -> Result<usize, Box<Error>> {
        let mut id = 100000usize;

        if temperature == 0.0 {
            id = self
                .as_slice::<f32>()?
                .iter()
                .enumerate()
                .max_by(|(_, prob0), (_, prob1)| prob0.total_cmp(prob1))
                .map(|(id, _)| id)
                .unwrap();
        } else {
            let x = self.scale_real(1.0 / temperature, engine)?;
            let x = x.softmax(0, engine)?;

            let rand_prob = rand::random_range(0.0f32..1.0f32);
            let mut total_prob = 0.0f32;
            for (x_id, prob) in x.as_slice::<f32>()?.iter().enumerate() {
                total_prob += prob;
                if rand_prob < total_prob {
                    id = x_id;
                    break;
                }
            }
        }

        Ok(id)
    }
}
