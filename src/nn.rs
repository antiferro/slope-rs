// Neural networks!
// Llama 2 architecture!

// silu
// softmax
// rns_norm

use tenferro_runtime::{BackendSession, DType, Tensor, TensorSessionOpsExt};
use tenferro_tensor::Result;

pub trait NnSessionOpsExt: Sized {
    fn silu_f32(&self, session: &mut dyn BackendSession) -> Result<Self>;
    fn softmax_f32(&self, session: &mut dyn BackendSession) -> Result<Self>;
    fn rns_norm_f32(
        &self,
        weight: &Self,
        epsilon: &Self,
        session: &mut dyn BackendSession,
    ) -> Result<Self>;
}

impl NnSessionOpsExt for Tensor {
    fn silu_f32(&self, session: &mut dyn BackendSession) -> Result<Self> {
        assert_eq!(self.dtype(), DType::F32);

        // tensor ./ (exp.(.-tensor) .+ 1)
        let tensor = self.div(
            &self
                .neg(session)?
                .exp(session)?
                .add(&Tensor::from_vec_col_major(vec![], vec![1.0f32])?, session)?,
            session,
        )?;
        Ok(tensor)
    }

    fn softmax_f32(&self, session: &mut dyn BackendSession) -> Result<Self> {
        /*
        let num_x = tensor.shape()[2];
        let num_y = tensor.shape()[3];
        let num_n = tensor.shape()[4];
        let num_h = tensor.shape()[5];

        // TODO: Use views or slices instead.
        let maximum = {
            let colmaj: Vec<f32> = tensor
                .host_data()?
                .chunks(num_x * num_y) // as if [x, y, n, h][X, Y]
                .map(|chunk| *chunk.iter().max_by(|a, b| a.total_cmp(b)).unwrap())
                .collect();
            TypedTensor::<f32>::from_vec_col_major(vec![1, 1, num_x, num_y, num_n, num_h], colmaj)?
        }; // [1, 1, x, y, n, h]

        let numerator = tensor.sub(&maximum, backend)?.exp(backend)?; // [X, Y, x, y, n, h]
        let denominator = numerator
            .reduce_sum(&[0, 1], backend)?
            .reshape(&[1, 1, num_x, num_y, num_n, num_h], backend)?; // [1, 1, x, y, n, h]

        let tensor = numerator.div(&denominator, backend)?; // [X, Y, x, y, n, h]
        */

        assert_eq!(self.dtype(), DType::F32);
        assert_eq!(self.shape().len(), 2);
        let num_a = self.shape()[0];
        let num_b = self.shape()[1];

        // factor = exp.(tensor .- maximum(tensor, dims = 1))
        // factor ./ sum(factor, dims = 1)
        let maximum = {
            let colmaj: Vec<f32> = self
                .as_slice()?
                .chunks(num_a)
                .map(|chunk: &[f32]| *chunk.iter().max_by(|v1, v2| v1.total_cmp(v2)).unwrap())
                .collect();
            Tensor::from_vec_col_major(vec![1, num_b], colmaj)?
        };
        let factor = self.sub(&maximum, session)?.exp(session)?;
        let tensor = factor.div(
            &factor
                .reduce_sum(&[0], session)?
                .reshape(&[1, num_b], session)?,
            session,
        )?;

        Ok(tensor)
    }

    fn rns_norm_f32(
        &self,
        _weight: &Self,
        _epsilon: &Self,
        _session: &mut dyn BackendSession,
    ) -> Result<Self> {
        Tensor::from_vec_col_major(vec![], vec![0.0])
    }
}
