// GPT-2 Inference with tenferro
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

use std::error::Error;
use std::iter::zip;

use antiferro_pretty::Pretty;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::TensorEinsumExt;
use tenferro_runtime::{SliceConfig, Tensor, TensorSessionOpsExt};

use crate::model::{Layer, Model};

pub struct Cache {
    pub k: Tensor,
    pub v: Tensor,
}

// According to my tests
// 	   vector.matmul(&matrix)   (vector is [1, a])
// and its mathematically equivalent
//     [&vector, &matrix].einsum("a,ab->b")
// and equivalent
//     [&vector, &matrix].einsum("a,ba->b")    (matrix is transposed)
// have similar performance
// and they are noticeably faster than mathematically equivalent
// 	   matrix.matmul(&vector)   (vector is [a, 1])
// or
//     [&matrix, &vector].einsum("ab,a->b")
// or
//     [&matrix, &vector].einsum("ba,a->b")    (matrix is transposed)

// The transformer of the GPT-2 architecture.
pub fn transformer(
    id: usize,
    pos: usize,
    model: &Model,
    caches: &mut [Cache],
    engine: &mut CpuEngine,
) -> Result<Tensor, Box<dyn Error>> {
    let token_embedding = model.wte.slice(
        SliceConfig {
            starts: vec![0, id],
            limits: vec![model.num_e, id + 1],
            strides: vec![1, 1],
        },
        engine,
    )?; // [num_e, 1]
    let token_embedding = token_embedding.reshape(&[model.num_e], engine)?; // [num_e]

    let position_embedding = model.wpe.slice(
        SliceConfig {
            starts: vec![0, pos],
            limits: vec![model.num_e, pos + 1],
            strides: vec![1, 1],
        },
        engine,
    )?; // [num_e, 1]
    let position_embedding = position_embedding.reshape(&[model.num_e], engine)?; // [num_e]

    let mut x = token_embedding.add(&position_embedding, engine)?; // [num_e]

    for (layer, cache) in zip(&model.layers, caches) {
        let y = x.layer_norm(
            0,
            Some(&layer.ln_1_weight),
            Some(&layer.ln_1_bias),
            model.layer_norm_epsilon,
            engine,
        )?; // [num_e]

        // `num_q` is `num_e*3`.
        let y = [&y, &layer.attn_attn_weight].einsum("e,qe->q", engine)?; // [num_q]
        let y = y.add(&layer.attn_attn_bias, engine)?; // [num_q]
        let y = y.reshape(&[model.num_i, model.num_h, 3], engine)?; // [num_i, num_h, 3]

        let q = y.slice(
            SliceConfig {
                starts: vec![0, 0, 0],
                limits: vec![model.num_i, model.num_h, 1],
                strides: vec![1, 1, 1],
            },
            engine,
        )?; // [num_i, num_h, 1]
        let k = y.slice(
            SliceConfig {
                starts: vec![0, 0, 1],
                limits: vec![model.num_i, model.num_h, 2],
                strides: vec![1, 1, 1],
            },
            engine,
        )?; // [num_i, num_h, 1]
        let v = y.slice(
            SliceConfig {
                starts: vec![0, 0, 2],
                limits: vec![model.num_i, model.num_h, 3],
                strides: vec![1, 1, 1],
            },
            engine,
        )?; // [num_i, num_h, 1]

        let q = q.reshape(&[model.num_i, model.num_h], engine)?; // [num_i, num_h]
        let k = k.reshape(&[model.num_i, 1, model.num_h], engine)?; // [num_i, 1, num_h]
        let v = v.reshape(&[model.num_i, 1, model.num_h], engine)?; // [num_i, 1, num_h]

        cache.k = Tensor::concatenate(&[&cache.k, &k], 1, engine)?; // [num_i, num_p, num_h]
        cache.v = Tensor::concatenate(&[&cache.v, &v], 1, engine)?; // [num_i, num_p, num_h]

        let y = [&q, &cache.k].einsum("ih,iph->ph", engine)?; // [num_p, num_h]
        let y = y.scale_real(1.0 / (model.num_i as f64).sqrt(), engine)?; // [num_p, num_h]
        let y = y.softmax(0, engine)?; // [num_p, num_h]
        let y = [&y, &cache.v].einsum("ph,iph->ih", engine)?; // [num_i, num_h]
        let y = y.reshape(&[model.num_e], engine)?; // [num_e]
        let y = [&y, &layer.attn_proj_weight].einsum("e,Ee->E", engine)?; // [num_e]
        let y = y.add(&layer.attn_proj_bias, engine)?; // [num_e]

        x = x.add(&y, engine)?; // [num_e]

        let y = x.layer_norm(
            0,
            Some(&layer.ln_2_weight),
            Some(&layer.ln_2_bias),
            model.layer_norm_epsilon,
            engine,
        )?; // [num_e]

        let y = [&y, &layer.mlp_fc_weight].einsum("e,fe->f", engine)?; // [num_f]
        let y = y.add(&layer.mlp_fc_bias, engine)?; // [num_f]
        let y = y.gelu_tanh(engine)?; // [num_f]
        let y = [&y, &layer.mlp_proj_weight].einsum("f,ef->e", engine)?; // [num_e]
        let y = y.add(&layer.mlp_proj_bias, engine)?; // [num_e]

        x = x.add(&y, engine)?; // [num_e]
    }

    let x = x.layer_norm(
        0,
        Some(&model.ln_f_weight),
        Some(&model.ln_f_bias),
        model.layer_norm_epsilon,
        engine,
    )?; // [num_e]

    let x = [&x, &model.wte].einsum("e,ev->v", engine)?; // [num_v]

    Ok(x)
}
