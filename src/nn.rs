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
    /// ### Operation
    ///
    /// ```text
    /// tensor ./ (exp.(.-tensor) .+ 1)
    /// ```
    ///
    /// Apply SiLU for each element.
    fn silu_f32(&self, session: &mut dyn BackendSession) -> Result<Self> {
        assert_eq!(self.dtype(), DType::F32);

        let tensor = self.div(
            &self
                .neg(session)?
                .exp(session)?
                .add(&Tensor::from_vec_col_major(vec![], vec![1.0f32])?, session)?,
            session,
        )?;

        Ok(tensor)
    }

    /// ### Dimensions
    ///
    /// ```text
    /// self:   [a, b]
    /// return: [a, b]
    /// ```
    ///
    /// ### Operation
    ///
    /// ```text
    /// factor = exp.(tensor .- maximum(tensor, dims = 1))
    /// factor ./ sum(factor, dims = 1)
    /// ```
    ///
    /// Apply softmax along the dimension `a`.
    fn softmax_f32(&self, session: &mut dyn BackendSession) -> Result<Self> {
        assert_eq!(self.dtype(), DType::F32);
        assert_eq!(self.shape().len(), 2);
        let num_a = self.shape()[0];
        let num_b = self.shape()[1];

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

    /// ### Dimensions
    ///
    /// ```text
    /// self:   [a, b]
    /// return: [a, b]
    /// ```
    ///
    /// ### Operation
    ///
    /// ```text
    /// ms = sum(tensor .^ 2, dims = 1) / size(tensor, 1)
    /// weight .* tensor ./ .√(ms .+ epsilon)
    /// ```
    ///
    /// Apply RNSNorm along the dimension [a]
    fn rns_norm_f32(
        &self,
        weight: &Self,
        epsilon: &Self,
        session: &mut dyn BackendSession,
    ) -> Result<Self> {
        assert_eq!(self.dtype(), DType::F32);
        assert_eq!(self.shape().len(), 2);
        let num_a = self.shape()[0];
        let num_b = self.shape()[1];

        let ms = self
            .mul(&self, session)?
            .reduce_sum(&[0], session)?
            .reshape(&[1, num_b], session)?
            .div(
                &Tensor::from_vec_col_major(vec![], vec![num_a as f32])?,
                session,
            )?;
        let tensor = weight
            .mul(&self, session)?
            .div(&ms.add(&epsilon, session)?.sqrt(session)?, session)?;

        Ok(tensor)
    }
}
