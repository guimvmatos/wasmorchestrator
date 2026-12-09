// maxpool_gpu (08/12): helpers comuns em ../../gpu_common/common.rs (fonte única);
// tamanho de workgroup vem do perfil da placa (set-device-profile).
wit_bindgen::generate!({
    world: "maxpoolworld-gpu",
    path: "wit",
    generate_all,
});

use exports::planner::maxpoolworld::plan::Guest;
use wasi::webgpu::webgpu;
#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::HashMap;

include!("../../gpu_common/common.rs");

const SHADER: &str = include_str!("maxpool.wgsl");

struct Component;

impl Guest for Component {
    fn set_device_profile(profile: Vec<u32>) {
        perfil_set(&profile);
    }
    fn maxpool_r(dev: &webgpu::GpuDevice, channels: u32, h_in: u32, w_in: u32, kh: u32, kw: u32, stride: u32, padding: u32, input: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
        let out_h = ((h_in + 2 * padding - kh) / stride) + 1;
        let out_w = ((w_in + 2 * padding - kw) / stride) + 1;
        let n = (channels * out_h * out_w) as usize;
        let out = obuf(dev, n);
        let pr = ubuf(dev, &[channels, h_in, w_in, kh, kw, stride, padding, out_h, out_w]);
        let wg = wg_1d();
        run1(dev, "maxpool", SHADER, "main", wg, &[&pr, input, &out], grid1(n, wg));
        out
    }
}

export!(Component);
