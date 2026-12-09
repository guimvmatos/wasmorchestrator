// ops_gpu (08/12): operadores "leves" da via residente, num componente só.
// Helpers comuns em ../../gpu_common/common.rs (fonte única); tamanho de
// workgroup e split do MatMul vêm do perfil da placa (set-device-profile).
// 08/12: Relu (unary op 2) e Add de resíduo (binop op 0) também vêm daqui; os
// crates relu_gpu e add_gpu foram aposentados.
wit_bindgen::generate!({
    world: "opsgpuworld-gpu",
    path: "wit",
    generate_all,
});

use exports::planner::opsgpuworld::plan::Guest;
use wasi::webgpu::webgpu;
#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::HashMap;

include!("../../gpu_common/common.rs");

const UNARY: &str = include_str!("unary.wgsl");
const BINOP: &str = include_str!("binop.wgsl");
const COPY: &str = include_str!("copy.wgsl");
const GATHER: &str = include_str!("gather.wgsl");
const RESIZE: &str = include_str!("resize.wgsl");
const SOFTMAX: &str = include_str!("softmax.wgsl");
const MATMUL: &str = include_str!("matmul.wgsl");
const MATMUL_REDUCE: &str = include_str!("matmul_reduce.wgsl");

struct Component;

fn strides(shape: &[usize]) -> Vec<usize> {
    let r = shape.len();
    let mut s = vec![1usize; r];
    for i in (1..r).rev() {
        s[i - 1] = s[i] * shape[i];
    }
    s
}

/// Gather genérico (Transpose/Slice): out[i] = in[base + sum coord_d * step_d].
fn gather(dev: &webgpu::GpuDevice, out_shape: &[usize], base: i64, in_step: &[i64], input: &webgpu::GpuBuffer) -> (webgpu::GpuBuffer, u32) {
    let rank = out_shape.len();
    assert!(rank >= 1 && rank <= 6, "opsgpu gather: rank {} fora de 1..6", rank);
    let total: usize = out_shape.iter().product();
    let os = strides(out_shape);
    let mut p = vec![0u32; 15];
    p[0] = total as u32;
    p[1] = rank as u32;
    p[2] = (base as i32) as u32;
    for d in 0..rank {
        p[3 + d] = os[d].max(1) as u32;
        p[9 + d] = (in_step[d] as i32) as u32;
    }
    let out = obuf(dev, total);
    if total > 0 {
        let pb = pbuf(dev, &p);
        let wg = wg_1d();
        run1(dev, "gather", GATHER, "main", wg, &[&pb, input, &out], grid1(total, wg));
    }
    (out, total as u32)
}

impl Guest for Component {
    fn set_device_profile(profile: Vec<u32>) {
        perfil_set(&profile);
    }

    fn unary_r(dev: &webgpu::GpuDevice, op: u32, n: u32, input: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
        let out = obuf(dev, n as usize);
        let pb = pbuf(dev, &[n, op]);
        let wg = wg_1d();
        run1(dev, "unary", UNARY, "main", wg, &[&pb, input, &out], grid1(n as usize, wg));
        out
    }

    fn binop_r(dev: &webgpu::GpuDevice, op: u32, len_a: u32, len_b: u32, a: &webgpu::GpuBuffer, b: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
        let out = obuf(dev, len_a as usize);
        let pb = pbuf(dev, &[len_a, len_b.max(1), op]);
        let wg = wg_1d();
        run1(dev, "binop", BINOP, "main", wg, &[&pb, a, b, &out], grid1(len_a as usize, wg));
        out
    }

    fn copy_strided(dev: &webgpu::GpuDevice, outer: u32, chunk: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32, src: &webgpu::GpuBuffer, dst: &webgpu::GpuBuffer) {
        let n = (outer as usize) * (chunk as usize);
        if n == 0 {
            return;
        }
        let pb = pbuf(dev, &[outer, chunk, src_stride, src_off, dst_stride, dst_off]);
        let wg = wg_1d();
        run1(dev, "copy", COPY, "main", wg, &[&pb, src, dst], grid1(n, wg));
    }

    fn concat_r(dev: &webgpu::GpuDevice, outer: u32, inner: u32, axis_lens: Vec<u32>, s0: &webgpu::GpuBuffer, s1: &webgpu::GpuBuffer, s2: &webgpu::GpuBuffer, s3: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
        assert!(axis_lens.len() >= 1 && axis_lens.len() <= 4, "opsgpu concat: 1 a 4 entradas");
        let all = [s0, s1, s2, s3];
        let srcs = &all[..axis_lens.len()];
        let total_axis: u32 = axis_lens.iter().sum();
        let out = obuf(dev, (outer as usize) * (total_axis as usize) * (inner as usize));
        let wg = wg_1d();
        let mut run_ax = 0u32;
        let mut pbs = Vec::new();
        let mut grids = Vec::new();
        for &l in axis_lens.iter() {
            let chunk = l * inner;
            pbs.push(pbuf(dev, &[outer, chunk, chunk, 0, total_axis * inner, run_ax * inner]));
            grids.push(grid1((outer as usize) * (chunk as usize), wg));
            run_ax += l;
        }
        let steps: Vec<Step> = (0..srcs.len())
            .filter(|&i| axis_lens[i] > 0 && outer > 0 && inner > 0)
            .map(|i| Step { name: "copy", code: COPY, entry: "main", wg, bufs: vec![&*pbs[i], srcs[i], &out], grid: grids[i] })
            .collect();
        if !steps.is_empty() {
            run(dev, &steps);
        }
        out
    }

    fn transpose_r(dev: &webgpu::GpuDevice, shape: Vec<u32>, perm: Vec<u32>, input: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
        let sh: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let ins = strides(&sh);
        let out_shape: Vec<usize> = perm.iter().map(|&p| sh[p as usize]).collect();
        let step: Vec<i64> = perm.iter().map(|&p| ins[p as usize] as i64).collect();
        gather(dev, &out_shape, 0, &step, input).0
    }

    fn slice_r(dev: &webgpu::GpuDevice, shape: Vec<u32>, starts: Vec<i32>, ends: Vec<i32>, axes: Vec<u32>, steps: Vec<i32>, input: &webgpu::GpuBuffer) -> (webgpu::GpuBuffer, u32) {
        // Mesma normalização do slice.c.
        let rank = shape.len();
        let mut begin: Vec<i64> = vec![0; rank];
        let mut end: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        let mut stp: Vec<i64> = vec![1; rank];
        for k in 0..axes.len() {
            let axis = axes[k] as usize;
            let dim = shape[axis] as i64;
            let mut s = starts[k] as i64;
            let mut e = ends[k] as i64;
            let mut st = if k < steps.len() { steps[k] as i64 } else { 1 };
            if st == 0 {
                st = 1;
            }
            if st > 0 {
                if s < 0 { s += dim; }
                s = s.clamp(0, dim);
                if e < 0 { e += dim; }
                e = e.clamp(0, dim);
            } else {
                if s < 0 { s += dim; }
                s = s.clamp(-1, dim - 1);
                if e < 0 { e += dim; }
                e = e.clamp(-1, dim - 1);
            }
            begin[axis] = s;
            end[axis] = e;
            stp[axis] = st;
        }
        let mut out_shape = vec![0usize; rank];
        for i in 0..rank {
            let diff = if stp[i] > 0 { end[i] - begin[i] } else { begin[i] - end[i] };
            let sa = stp[i].abs();
            out_shape[i] = if diff > 0 { ((diff + sa - 1) / sa) as usize } else { 0 };
        }
        let sh: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let ins = strides(&sh);
        let base: i64 = (0..rank).map(|i| begin[i] * ins[i] as i64).sum();
        let step: Vec<i64> = (0..rank).map(|i| stp[i] * ins[i] as i64).collect();
        gather(dev, &out_shape, base, &step, input)
    }

    fn resize_r(dev: &webgpu::GpuDevice, channels: u32, h_in: u32, w_in: u32, scale_h: f32, scale_w: f32, input: &webgpu::GpuBuffer) -> (webgpu::GpuBuffer, u32) {
        let h_out = ((h_in as f32 * scale_h + 0.5f32) as u32).max(1);
        let w_out = ((w_in as f32 * scale_w + 0.5f32) as u32).max(1);
        let total = (channels * h_out * w_out) as usize;
        let out = obuf(dev, total);
        let pb = pbuf(dev, &[channels, h_in, w_in, h_out, w_out, scale_h.to_bits(), scale_w.to_bits()]);
        let wg = wg_1d();
        run1(dev, "resize", RESIZE, "main", wg, &[&pb, input, &out], grid1(total, wg));
        (out, total as u32)
    }

    fn softmax_r(dev: &webgpu::GpuDevice, shape: Vec<u32>, axis: u32, input: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
        let a = axis as usize;
        let outer: usize = shape[..a].iter().map(|&d| d as usize).product();
        let ax = shape[a] as usize;
        let inner: usize = shape[a + 1..].iter().map(|&d| d as usize).product();
        let out = obuf(dev, outer * ax * inner);
        let pb = pbuf(dev, &[outer as u32, ax as u32, inner as u32]);
        let wg = wg_1d();
        run1(dev, "softmax", SOFTMAX, "main", wg, &[&pb, input, &out], grid1(outer * inner, wg));
        out
    }

    fn matmul_r(dev: &webgpu::GpuDevice, lhs_shape: Vec<u32>, rhs_shape: Vec<u32>, lhs: &webgpu::GpuBuffer, rhs: &webgpu::GpuBuffer) -> (webgpu::GpuBuffer, u32) {
        // Mesmo broadcast de lotes do matmul.c.
        let lr = lhs_shape.len();
        let rr = rhs_shape.len();
        let lb = lr - 2;
        let rb = rr - 2;
        let br = lb.max(rb);
        let dim_l = |i: usize| -> usize { let li = lb as i64 - br as i64 + i as i64; if li >= 0 { lhs_shape[li as usize] as usize } else { 1 } };
        let dim_r = |i: usize| -> usize { let ri = rb as i64 - br as i64 + i as i64; if ri >= 0 { rhs_shape[ri as usize] as usize } else { 1 } };
        let bshape: Vec<usize> = (0..br).map(|i| dim_l(i).max(dim_r(i))).collect();
        let total_batch: usize = bshape.iter().product();
        let m = lhs_shape[lr - 2] as usize;
        let k = lhs_shape[lr - 1] as usize;
        let n = rhs_shape[rr - 1] as usize;
        let mut lst = vec![0usize; br];
        let mut rst = vec![0usize; br];
        let (mut lrun, mut rrun) = (m * k, k * n);
        for i in (0..br).rev() {
            let (ld, rd) = (dim_l(i), dim_r(i));
            lst[i] = if ld == 1 { 0 } else { lrun };
            rst[i] = if rd == 1 { 0 } else { rrun };
            if ld != 1 { lrun *= ld; }
            if rd != 1 { rrun *= rd; }
        }
        let mut offs: Vec<u32> = Vec::with_capacity(total_batch * 2);
        for b in 0..total_batch {
            let mut rem = b;
            let (mut lo, mut ro) = (0usize, 0usize);
            for i in (0..br).rev() {
                let c = rem % bshape[i];
                rem /= bshape[i];
                lo += c * lst[i];
                ro += c * rst[i];
            }
            offs.push(lo as u32);
            offs.push(ro as u32);
        }
        let total = total_batch * m * n;
        let out = obuf(dev, total);
        let ob = pbuf(dev, &offs);
        // 08/12: split-K quando há menos workgroups do que a placa executa ao mesmo
        // tempo (perfil) e K é longo o bastante (>= 4 blocos de 16 por faixa).
        let wgs = (((n + 15) / 16) * ((m + 15) / 16) * total_batch) as u32;
        let nt = ((k + 15) / 16) as u32;
        let target = wg_conc();
        let mut ksplit = 1u32;
        let mut ktper = nt;
        if wgs < target && nt >= 8 {
            ksplit = ((target + wgs - 1) / wgs).min(nt / 4).max(1);
            ktper = (nt + ksplit - 1) / ksplit;
            ksplit = (nt + ktper - 1) / ktper;
        }
        let pb = pbuf(dev, &[m as u32, k as u32, n as u32, total_batch as u32, ksplit, ktper]);
        let grid = (((n + 15) / 16) as u32, ((m + 15) / 16) as u32, total_batch as u32);
        if ksplit <= 1 {
            run1(dev, "matmul", MATMUL, "main", 0, &[&pb, &ob, lhs, rhs, &out], grid);
        } else {
            let part = obuf(dev, (ksplit as usize) * total);
            let wg = wg_1d();
            run(dev, &[
                Step { name: "matmul", code: MATMUL, entry: "main_split", wg: 0, bufs: vec![&pb, &ob, lhs, rhs, &part], grid: (grid.0, grid.1, grid.2 * ksplit) },
                Step { name: "matmul_reduce", code: MATMUL_REDUCE, entry: "main", wg, bufs: vec![&pb, &part, &out], grid: grid1(total, wg) },
            ]);
        }
        (out, total as u32)
    }
}

export!(Component);
