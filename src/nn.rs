// Neural networks!
// Llama 2 architecture!

// silu
// softmax
// rns_norm

use tenferro_runtime::{BackendSession, Tensor, TensorSessionOpsExt};
use tenferro_tensor::Result;

pub trait NnSessionOpsExt: Sized {
    fn silu(&self, session: &mut dyn BackendSession) -> Result<Self>;
    fn softmax(&self, session: &mut dyn BackendSession) -> Result<Self>;
    fn rns_norm(
        &self,
        weight: &Self,
        epsilon: &Self,
        session: &mut dyn BackendSession,
    ) -> Result<Self>;
}

impl NnSessionOpsExt for Tensor {
    fn silu(&self, session: &mut dyn BackendSession) -> Result<Self> {
        // tensor ./ (exp.(.-tensor) .+ 1)
        let tensor = self.div(
            &self
                .neg(session)?
                .exp(session)?
                .add(&Tensor::from_vec_col_major(vec![], vec![1.0f32])?, session)?,
            session,
        )?;
        Ok(tensor)

        // TODO: What if I write:
        // ```
        // let a = Tensor::from_vec_col_major(vec![], vec![1.0])?;
        // let b = Tensor::from_vec_col_major(vec![], vec![1.0f32])?;
        // let c = a.add(&b, session)?;
        // ```
    }

    fn softmax(&self, _session: &mut dyn BackendSession) -> Result<Self> {
        Tensor::from_vec_col_major(vec![], vec![0.0])
    }

    fn rns_norm(
        &self,
        _weight: &Self,
        _epsilon: &Self,
        _session: &mut dyn BackendSession,
    ) -> Result<Self> {
        Tensor::from_vec_col_major(vec![], vec![0.0])
    }
}
